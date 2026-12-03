"""Peak memory of the current process.

Two numbers are reported, with their scope:
- `peak_rss_during`: highest resident set size (psutil RSS) sampled every 10 ms inside a block,
  e.g. during inference only. Sampling can miss a spike shorter than 10 ms.
- `process_max_rss`: getrusage ru_maxrss, the process-wide peak since start (load included).
  On macOS ru_maxrss is in bytes (on Linux it is in KiB).
"""
from __future__ import annotations

import resource
import sys
import threading

import psutil


def process_max_rss() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class PeakRSS:
    """with PeakRSS() as m: ...; m.peak -> bytes. `pid` samples another process (llama-server)."""

    def __init__(self, interval: float = 0.01, pid: int | None = None):
        self.interval = interval
        self.peak = 0
        self._proc = psutil.Process(pid)
        self._stop = threading.Event()

    def _sample(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakRSS":
        self.peak = self._proc.memory_info().rss
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._proc.memory_info().rss)
