"""Optional application I/O measurements omit arguments and error messages."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import sys
import time


_query = ContextVar("io_query", default=None)
_reported_error = False


def enabled():
    return bool(os.getenv("IO_METRICS_DIR"))


def record(service, operation, seconds=0.0, **metrics):
    """
    Append one operation to the current process's metrics file when enabled.

    :param service: Service category such as db or smb.
    :param operation: Operation category.
    :param seconds: Elapsed time in seconds.
    :param metrics: Additional counters to serialize with the event.
    """
    global _reported_error
    directory = os.getenv("IO_METRICS_DIR")
    if not directory:
        return
    event = dict(service=service, operation=operation, seconds=seconds, **metrics)
    query = _query.get()
    if query is not None:
        event["query"] = query["name"]
    try:
        # A separate append-only stream per process supports parallel workers.
        path = Path(directory, f"operations-{os.getpid()}.jsonl")
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
    except Exception as exc:
        # Record the exception type because messages can contain credentials.
        if not _reported_error:
            _reported_error = True
            print(f"I/O metrics unavailable: {type(exc).__name__}", file=sys.stderr)
        try:
            Path(directory, f"error-{os.getpid()}").write_text(type(exc).__name__, encoding="utf-8")
        except OSError:
            pass


@contextmanager
def measure(service, operation):
    """
    Record elapsed time and failure status for an operation.

    :param service: Service category.
    :param operation: Operation category.
    :return: Context manager yielding a mutable dictionary for operation counters.
    """
    metrics = {}
    if not enabled():
        yield metrics
        return
    started = time.monotonic()
    try:
        yield metrics
    except BaseException:
        metrics["failures"] = 1
        raise
    finally:
        record(service, operation, time.monotonic() - started, calls=1, **metrics)


def track_db(operation, *, named=False, rows_arg=None):
    """
    Instrument database helper calls, executions, and cache hits.

    :param operation: Database operation category.
    :param named: Use the query filename as the metric label.
    :param rows_arg: Optional positional index of the input DataFrame used for write counts.
    :return: Decorator for the database helper.
    """
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if not enabled():
                return function(*args, **kwargs)
            token = None
            if named:
                name = args[0] if args else kwargs.get("filename", function.__name__)
                token = _query.set({"name": str(name), "executed": False})
            elif _query.get() is None:
                token = _query.set({"name": function.__name__, "executed": False})
            try:
                with measure("db", operation) as metrics:
                    if operation == "read_execute":
                        _query.get()["executed"] = True
                    result = function(*args, **kwargs)
                    if operation in {"read_call", "read_execute"} and hasattr(result, "shape"):
                        metrics["rows_read"] = len(result)
                    if operation == "read_call":
                        metrics["cache_hits"] = int(not _query.get()["executed"])
                    if rows_arg is not None:
                        frame = args[rows_arg] if len(args) > rows_arg else kwargs.get("df")
                        metrics["rows_written"] = len(frame)
                    return result
            finally:
                if token is not None:
                    _query.reset(token)
        return wrapped
    return decorate


def smb_operation(command):
    # Use only command verbs to classify the operation.
    import re
    verbs = re.findall(r'(?:^|;)\s*([a-z]+)', command.lower())
    for verb, category in (("mget", "download"), ("get", "download"),
                           ("mput", "upload"), ("put", "upload"),
                           ("del", "cleanup"), ("rmdir", "cleanup"),
                           ("mkdir", "mkdir"), ("allinfo", "check"), ("ls", "list")):
        if verb in verbs:
            return category
    return "check"


def track_smb(*, acl=False):
    """
    Record SMB operation timings and unsuccessful return codes.

    :param acl: Classify the operation as an ACL command when true.
    :return: Decorator for the SMB helper.
    """
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if not enabled():
                return function(*args, **kwargs)
            command = args[1] if len(args) > 1 else kwargs.get("command", "")
            with measure("smb", "acl" if acl else smb_operation(command)) as metrics:
                result = function(*args, **kwargs)
                if result.returncode != 0:
                    metrics["failures"] = 1
                return result
        return wrapped
    return decorate
