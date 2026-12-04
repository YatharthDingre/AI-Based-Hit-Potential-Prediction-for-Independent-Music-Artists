"""Shared, standard-library-only instrumentation (compatible with Python 3.6).

Worker stdout remains reserved for CSV notices / machine-readable JSON.
Timings go to stderr and never become API response fields.
"""
import json
import os
import sys
from contextlib import contextmanager
from time import perf_counter

TIMING_PREFIX = "FMA_TIMING "


@contextmanager
def timed_stage(stage):
    """Measure wall time in milliseconds, including failed operations."""
    started = perf_counter()
    status = "error"
    try:
        yield
        status = "success"
    finally:
        record = {
            "stage": stage,
            "elapsed_ms": round((perf_counter() - started) * 1000.0, 3),
            "status": status,
            "pid": os.getpid(),
        }
        try:
            sys.stderr.write(TIMING_PREFIX + json.dumps(record) + "\n")
            sys.stderr.flush()
        except Exception:
            # Observability must never replace an inference result or error.
            pass


def forward_worker_timings(stderr):
    """Relay only timing records from captured subprocess stderr."""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    for line in (stderr or "").splitlines():
        if line.startswith(TIMING_PREFIX):
            try:
                sys.stderr.write(line + "\n")
                sys.stderr.flush()
            except Exception:
                pass
