"""Supervise a workload and collect service-specific kernel/application I/O stats."""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


OUTPUT = Path("/app/ci_artifacts/io")
TABLE = "eathlete_io"


def atomic_json(path, value):
    """Write JSON via an atomic replacement so readers see a complete report."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def nft(*args, script=None):
    return subprocess.run(["nft", *args], input=script, text=True,
                          capture_output=True, check=True, timeout=5).stdout


def setup_counters(db_port):
    if not 0 < db_port < 65536 or db_port in {139, 445}:
        raise ValueError("Invalid or overlapping DB port")
    rules = [f"add table inet {TABLE}"]
    for direction, hook, port_field in (("rx", "input", "sport"), ("tx", "output", "dport")):
        rules.append(f"add chain inet {TABLE} {direction} {{ type filter hook {hook} priority -150; }}")
        for service, ports in (("smb", "{ 139, 445 }"), ("db", str(db_port))):
            name = f"{service}_{direction}"
            rules.extend([f"add counter inet {TABLE} {name}",
                          f"add rule inet {TABLE} {direction} tcp {port_field} {ports} counter name {name}"])
    nft("-f", "-", script="\n".join(rules) + "\n")


def read_counters():
    objects = json.loads(nft("-j", "list", "table", "inet", TABLE))["nftables"]
    counters = {item["counter"]["name"]: item["counter"] for item in objects if "counter" in item}
    return {f"{service}_{direction}_{unit}": counters[f"{service}_{direction}"][unit]
            for service in ("smb", "db") for direction in ("rx", "tx") for unit in ("bytes", "packets")}


def network_row(current, previous, elapsed, previous_elapsed):
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(), elapsed_seconds=elapsed, **current)
    delta = elapsed - previous_elapsed
    for key, value in current.items():
        if key.endswith("_bytes"):
            row[key + "_per_second"] = max(0, value - previous.get(key, 0)) / delta if delta > 0 else 0
    return row


class Operations:
    """Track measured operations while supervising a CI workload."""
    def __init__(self):
        self.offsets = {}
        self.groups = {}

    def collect(self, directory):
        for path in directory.glob("operations-*.jsonl"):
            with path.open(encoding="utf-8") as stream:
                stream.seek(self.offsets.get(path, 0))
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line.endswith("\n"):
                        self.offsets[path] = position
                        break
                    event = json.loads(line)
                    key = (event["service"], event["operation"], event.get("query"))
                    group = self.groups.setdefault(key, dict(service=key[0], operation=key[1], query=key[2],
                                                             max_seconds=0.0))
                    group["max_seconds"] = max(group["max_seconds"], event["seconds"])
                    for metric, value in event.items():
                        if metric not in {"service", "operation", "query"}:
                            group[metric] = group.get(metric, 0) + value
        return sorted(self.groups.values(), key=lambda group: group["seconds"], reverse=True)


def service_totals(groups):
    """Sum within disjoint categories only; call/connection/execute timings overlap."""
    def total(service, categories, metric):
        return sum(group.get(metric, 0) for group in groups
                   if group["service"] == service and group["operation"] in categories)
    smb_commands = {"download", "upload", "acl", "mkdir", "check", "list", "cleanup"}
    return {
        "smb": {"command_calls": total("smb", smb_commands, "calls"),
                "nonzero_or_failed_commands": total("smb", smb_commands, "failures"),
                "command_seconds": total("smb", smb_commands, "seconds"),
                "retries": total("smb", {"retry_sleep"}, "retries"),
                "retry_sleep_seconds": total("smb", {"retry_sleep"}, "seconds")},
        "db": {"read_calls": total("db", {"read_call"}, "calls"),
               "cache_hits": total("db", {"read_call"}, "cache_hits"),
               "read_executions": total("db", {"read_execute"}, "calls"),
               "write_executions": total("db", {"write_execute", "statement_execute"}, "calls"),
               "rows_read": total("db", {"read_execute"}, "rows_read"),
               "rows_written": total("db", {"write_call", "replace_call"}, "rows_written"),
               "connection_calls": total("db", {"connection"}, "calls"),
               "connection_seconds": total("db", {"connection"}, "seconds"),
               "read_fetch_seconds": total("db", {"read_fetch"}, "seconds"),
               "write_execute_seconds": total("db", {"write_execute", "statement_execute"}, "seconds"),
               "retries": total("db", {"retry_sleep"}, "retries"),
               "retry_sleep_seconds": total("db", {"retry_sleep"}, "seconds")}}


def main(command=None, output=None):
    command = sys.argv[1:] if command is None else command
    output = OUTPUT if output is None else output
    interval = float(os.getenv("RESOURCE_SAMPLE_INTERVAL_SECONDS", "5"))
    if not command or not 0 < interval < float("inf"):
        raise ValueError("A command and positive finite sample interval are required")
    report = dict(network_status="unavailable", application_status="collecting", monitoring_errors=[],
                  attribution="TCP service ports: SMB 139/445; DB DB_PORT (default 5432)",
                  byte_metric="Kernel-observed IP bytes including protocol overhead and retransmissions",
                  timing_note="Nested operation categories overlap; do not sum as job time")
    ready = False
    try:
        output.mkdir(parents=True, exist_ok=True)
        os.environ["IO_METRICS_DIR"] = str(output)
        ready = True
    except OSError as exc:
        os.environ.pop("IO_METRICS_DIR", None)
        print(f"I/O report directory unavailable: {type(exc).__name__}", file=sys.stderr)

    active = False
    if ready:
        try:
            setup_counters(int(os.getenv("DB_PORT") or "5432"))
            active = True
            report["network_status"] = "collecting"
        except Exception as exc:
            report["monitoring_errors"].append("Network counter setup: " + type(exc).__name__)

    operations = Operations()
    installed = active
    previous, previous_elapsed = {}, 0.0
    started = time.monotonic()
    samples = 0
    stream = None
    writer = None

    def snapshot(final=False):
        nonlocal active, previous, previous_elapsed, samples, stream, writer
        elapsed = time.monotonic() - started
        if active:
            try:
                current = read_counters()
                row = network_row(current, previous, elapsed, previous_elapsed)
                if stream is None:
                    stream = (output / "io_samples.csv").open("w", newline="", encoding="utf-8")
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                previous, previous_elapsed = current, elapsed
                samples += 1
                report["network_totals"] = current
                report["network_average_bytes_per_second"] = {
                    key: value / elapsed if elapsed > 0 else 0
                    for key, value in current.items() if key.endswith("_bytes")}
                if final:
                    report["network_status"] = "complete"
            except Exception as exc:
                active = False
                report["network_status"] = "partial" if samples else "unavailable"
                report["monitoring_errors"].append("Network sampling: " + type(exc).__name__)
        try:
            report["operations"] = operations.collect(output)
            report["service_totals"] = service_totals(report["operations"])
            if any(output.glob("error-*")):
                report["application_status"] = "partial"
                if "Application metrics write failure" not in report["monitoring_errors"]:
                    report["monitoring_errors"].append("Application metrics write failure")
            report["duration_seconds"] = elapsed
            report["network_samples"] = samples
            atomic_json(output / "io_summary.json", report)
        except Exception as exc:
            report["application_status"] = "partial"
            report["monitoring_errors"].append("Application report: " + type(exc).__name__)
            print(f"I/O reporting error: {type(exc).__name__}", file=sys.stderr)

    process = subprocess.Popen(command, start_new_session=True)

    def forward(signum, frame):
        if process.poll() is None:
            os.killpg(process.pid, signum)

    handlers = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        if ready:
            snapshot()
        while process.poll() is None:
            try:
                process.wait(timeout=interval)
            except subprocess.TimeoutExpired:
                if ready:
                    snapshot()
        exit_code = process.returncode if process.returncode >= 0 else 128 - process.returncode
        report["exit_code"] = exit_code
        if report["application_status"] != "partial":
            report["application_status"] = "complete" if exit_code == 0 else "partial"
        if ready:
            snapshot(final=True)
        print("I/O summary: " + json.dumps({
            "network_status": report["network_status"], "traffic": report.get("network_totals"),
            "service_totals": report.get("service_totals"),
            "slowest_operations": report.get("operations", [])[:5],
            "monitoring_errors": report["monitoring_errors"]}), flush=True)
        return exit_code
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if stream is not None:
            stream.close()
        if installed:
            try:
                nft("delete", "table", "inet", TABLE)
            except (OSError, subprocess.SubprocessError):
                pass


if __name__ == "__main__":
    raise SystemExit(main())
