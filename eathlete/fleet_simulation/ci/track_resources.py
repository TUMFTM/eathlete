"""Run a Docker workload with optional CI resource reports (no Python dependencies)."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time


def docker(*args, timeout=30):
    return subprocess.check_output(["docker", *args], text=True, timeout=timeout).strip()


def create_container(name, args):
    for attempt in range(1, 4):
        try:
            return docker("create", "--name", name, *args, timeout=300)
        except subprocess.TimeoutExpired:
            if attempt < 3:
                print(f"Docker create timed out (attempt {attempt}/3); checking again in 5 seconds.",
                      file=sys.stderr, flush=True)
                time.sleep(5)
            # The daemon may finish creating the container after the CLI times out.
            existing = docker("ps", "--all", "--quiet", "--no-trunc", "--filter", f"name=^/{name}$")
            if existing:
                return existing
            if attempt == 3:
                raise


def byte_count(value):
    number, unit = re.fullmatch(r"([\d.]+)\s*([A-Za-z]+)", value.strip()).groups()
    units = {"B": 1, **{f"{prefix}B": 1000 ** i for i, prefix in enumerate("kMGTPE", 1)},
             **{f"{prefix}iB": 1024 ** i for i, prefix in enumerate("KMGTPE", 1)}}
    return round(float(number) * units[unit])


def sample(stats, elapsed):
    memory, limit = map(byte_count, stats["MemUsage"].split("/"))
    net_in, net_out = map(byte_count, stats["NetIO"].split("/"))
    read, written = map(byte_count, stats["BlockIO"].split("/"))
    cpu = float(stats["CPUPerc"].rstrip("%"))
    return dict(timestamp=datetime.now(timezone.utc).isoformat(), elapsed_seconds=elapsed,
                memory_bytes=memory, memory_limit_bytes=limit, cpu_percent=cpu,
                cpu_cores=cpu / 100, processes_and_threads=int(stats["PIDs"]),
                network_rx_bytes=net_in, network_tx_bytes=net_out,
                block_read_bytes=read, block_write_bytes=written)


def copy_io_reports(container, output):
    """Best-effort export, also for failed/OOM workloads; never change their exit code."""
    status = {"status": "unavailable", "summary": "io_summary.json", "samples": "io_samples.csv"}
    try:
        subprocess.run(["docker", "cp", f"{container}:/app/ci_artifacts/io/io_summary.json",
                        str(output / "io_summary.json")], check=True, capture_output=True, timeout=30)
        report = json.loads((output / "io_summary.json").read_text(encoding="utf-8"))
        for metric in ("network_status", "application_status"):
            if report[metric] == "collecting":
                report[metric] = "partial"
        (output / "io_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        status.update(status="available", network_status=report["network_status"],
                      application_status=report["application_status"])
        if report.get("network_samples", 0):
            subprocess.run(["docker", "cp", f"{container}:/app/ci_artifacts/io/io_samples.csv",
                            str(output / "io_samples.csv")], check=True, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        status.update(status="partial" if (output / "io_summary.json").exists() else "unavailable",
                      error=type(exc).__name__)
    return status


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--copy-output", nargs=2, metavar=("SOURCE", "DESTINATION"))
    parser.add_argument("--name", default=f"fleet-job-{os.environ['CI_JOB_ID']}")
    options, docker_args = parser.parse_known_args()
    interval = float(os.getenv("RESOURCE_SAMPLE_INTERVAL_SECONDS", "5"))
    if not 0 < interval < float("inf"):
        raise ValueError("RESOURCE_SAMPLE_INTERVAL_SECONDS must be positive and finite")
    output = Path("ci_artifacts/resources") / os.environ["CI_JOB_ID"]
    output.mkdir(parents=True, exist_ok=True)
    summary = {key.lower(): os.getenv(key) for key in (
        "CI_JOB_ID", "CI_JOB_NAME", "CI_PIPELINE_ID", "CI_RUNNER_ID", "CI_RUNNER_DESCRIPTION"
    )}
    summary.update(command=docker_args, sample_interval_seconds=interval,
                   memory_metric="Docker Linux usage minus cache; peaks are sampled",
                   monitoring_errors=[])
    # Arguments contain environment variable names, never their secret values.
    container = create_container(options.name, docker_args)
    done = threading.Event()
    started = time.monotonic()
    totals = {"samples": 0, "peak_memory_bytes": None, "peak_cpu_percent": None}
    cpu_sum = 0.0

    def monitor():
        nonlocal cpu_sum
        try:
            info = json.loads(docker("info", "--format", "{{json .}}"))
            summary["docker_daemon_capacity"] = {"cpus": info["NCPU"], "memory_bytes": info["MemTotal"]}
            with (output / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = None
                while not done.is_set():
                    raw = docker("stats", "--no-stream", "--format", "{{json .}}", container)
                    if raw:
                        row = sample(json.loads(raw), time.monotonic() - started)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        totals["samples"] += 1
                        totals["peak_memory_bytes"] = max(totals["peak_memory_bytes"] or 0, row["memory_bytes"])
                        totals["peak_cpu_percent"] = max(totals["peak_cpu_percent"] or 0, row["cpu_percent"])
                        cpu_sum += row["cpu_percent"]
                    done.wait(interval)
        except (subprocess.SubprocessError, OSError, ValueError, KeyError, AttributeError) as exc:
            summary["monitoring_errors"].append(str(exc))
            print(f"Resource tracking error: {exc}", file=sys.stderr, flush=True)

    def stop(signum, frame):
        subprocess.run(["docker", "stop", "--time", "10", container], timeout=20, check=False)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    collector = threading.Thread(target=monitor)
    try:
        process = subprocess.Popen(["docker", "start", "--attach", container])
        collector.start()
        attach_code = process.wait()
        duration = time.monotonic() - started
        done.set()
        collector.join()
        state = json.loads(docker("inspect", "--format", "{{json .State}}", container))
        exit_code = state["ExitCode"] if state["Status"] == "exited" else attach_code
        summary.update(totals, duration_seconds=duration,
                       exit_code=exit_code, oom_killed=state["OOMKilled"],
                       average_cpu_percent=cpu_sum / totals["samples"] if totals["samples"] else None)
        summary["average_cpu_cores"] = (
            summary["average_cpu_percent"] / 100 if totals["samples"] else None
        )
        summary["peak_cpu_cores"] = totals["peak_cpu_percent"] / 100 if totals["samples"] else None
        if "eathlete.fleet_simulation.ci.track_io" in docker_args:
            summary["io_reports"] = copy_io_reports(container, output)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("Resource summary: " + json.dumps({**totals, "duration_seconds": duration,
              "average_cpu_cores": summary["average_cpu_cores"],
              "exit_code": exit_code, "oom_killed": state["OOMKilled"]}), flush=True)
        if exit_code == 0 and options.copy_output:
            source, destination = options.copy_output
            subprocess.run(["docker", "cp", f"{container}:{source}", destination], check=True)
        return exit_code
    finally:
        done.set()
        if collector.ident is not None:
            collector.join()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        subprocess.run(["docker", "rm", "--force", container], timeout=30, check=False,
                       stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    raise SystemExit(main())
