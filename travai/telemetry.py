"""Run-level latency, memory and expert I/O telemetry for TravAI."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from statistics import median
from typing import Any, Callable

import torch

try:
    import psutil
except ImportError:
    psutil = None


_MIB = 1024**2


def _memory_reader() -> Callable[[], tuple[int, int]]:
    """Return current RSS and, where available, the process high-water mark."""
    if psutil is not None:
        process = psutil.Process()

        def read_psutil() -> tuple[int, int]:
            info = process.memory_info()
            return info.rss, getattr(info, "peak_wset", 0)

        return read_psutil

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            # PROCESS_MEMORY_COUNTERS has two DWORDs followed by eight SIZE_Ts.
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("page_faults", wintypes.DWORD),
                ("peak_rss", ctypes.c_size_t),
                ("rss", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 6),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel.GetCurrentProcess()
        get_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)

        def read_windows() -> tuple[int, int]:
            if not get_info(handle, ctypes.byref(counters), counters.cb):
                raise ctypes.WinError(ctypes.get_last_error())
            return counters.rss, counters.peak_rss

        return read_windows

    if sys.platform.startswith("linux"):
        page_size = os.sysconf("SC_PAGE_SIZE")

        def read_linux() -> tuple[int, int]:
            return int(Path("/proc/self/statm").read_text().split()[1]) * page_size, 0

        return read_linux

    import resource

    def read_resource() -> tuple[int, int]:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024, 0

    return read_resource


def save_report(report: dict[str, Any], path: str | Path) -> None:
    """Serialize a run as strict UTF-8 JSON, including paths and torch types."""

    def encode(value: Any) -> str:
        if isinstance(value, (Path, torch.device, torch.dtype)):
            return str(value)
        raise TypeError(f"Cannot serialize {type(value).__name__} in telemetry report")

    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False, default=encode)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


class TelemetryTracker:
    """Track a run explicitly or with `with tracker.start_run(name, config):`.

    Record one synchronized latency per token, including prefill in the first
    sample. Throughput uses the sum of these intervals. elapsed_ms measures the
    entire run, including gaps between calls. Memory and file MB use 2**20 bytes.
    RAM is sampled at run boundaries and each token, augmented on Windows by
    any new process high-water mark. On other Unix platforms lacking psutil
    and /proc, only the process lifetime peak is available. CUDA peak counters
    cover all allocations by this process on the selected device.
    """

    save_report = staticmethod(save_report)

    def __init__(self, device: str | torch.device | None = None):
        self.device = device
        self.report: dict[str, Any] | None = None
        self._active = False
        self._read_ram = _memory_reader()

    def __enter__(self) -> TelemetryTracker:
        return self if self._active else self.start_run("run", {})

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is not None:
            self._active = False
        elif self._active:
            self.finish_run()

    def start_run(self, name: str, config_dict: dict[str, Any]) -> TelemetryTracker:
        if self._active:
            raise RuntimeError("Finish the active telemetry run first")
        self._name = name
        self._config = deepcopy(config_dict)
        self._latencies: list[float] = []
        self._cuda = None
        target = torch.device(self.device or config_dict.get("device") or "cuda")
        if target.type == "cuda" and torch.cuda.is_available():
            if target.index is None:
                target = torch.device("cuda", torch.cuda.current_device())
            self._cuda = target
            torch.cuda.synchronize(target)
            torch.cuda.reset_peak_memory_stats(target)
        self._peak_ram, self._initial_high = self._read_ram()
        self.report = None
        self._active = True
        self._start_ns = time.perf_counter_ns()
        return self

    def _sample_ram(self) -> None:
        rss, high = self._read_ram()
        self._peak_ram = max(self._peak_ram, rss)
        if high > self._initial_high:
            self._peak_ram = max(self._peak_ram, high)

    def record_token_latency(self, ms: float) -> None:
        if not self._active:
            raise RuntimeError("Call start_run before recording a token")
        ms = float(ms)
        if not math.isfinite(ms) or ms < 0:
            raise ValueError("Token latency must be finite and nonnegative")
        self._latencies.append(ms)
        self._sample_ram()

    def finish_run(
        self,
        store_stats: dict[str, Any] | None = None,
        accuracy: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._active:
            raise RuntimeError("No active telemetry run")
        if self._cuda is not None:
            torch.cuda.synchronize(self._cuda)
        elapsed_ms = (time.perf_counter_ns() - self._start_ns) / 1e6
        self._sample_ram()
        peak_vram = torch.cuda.max_memory_allocated(self._cuda) if self._cuda is not None else 0
        self._active = False

        samples = sorted(self._latencies)
        count = len(samples)
        duration = math.fsum(samples)
        p95 = 0.0
        if count:
            # Linear interpolation matches numpy.percentile, including small runs.
            pos = 0.95 * (count - 1)
            lower, upper = samples[math.floor(pos)], samples[math.ceil(pos)]
            p95 = lower + (upper - lower) * (pos - math.floor(pos))
        stats = deepcopy(store_stats or {})
        read_bytes = stats.get("nvme_bytes_read", 0)
        self.report = {
            "name": self._name,
            "config": self._config,
            "elapsed_ms": elapsed_ms,
            "ttft_ms": self._latencies[0] if count else 0.0,
            "median_token_ms": median(samples) if count else 0.0,
            "p95_token_ms": p95,
            "tokens_per_sec": count * 1000 / duration if duration else 0.0,
            "total_tokens": count,
            "nvme_bytes_per_token": read_bytes / count if count else 0.0,
            "nvme_mb_total": read_bytes / _MIB,
            "cache_hit_rate": stats.get("hit_rate", 0.0),
            "byte_hit_rate": stats.get("byte_hit_rate", 0.0),
            "peak_vram_mb": peak_vram / _MIB,
            "peak_ram_mb": self._peak_ram / _MIB,
            "store_stats": stats,
            "accuracy": accuracy,
            "extra": deepcopy(extra or {}),
        }
        return self.report
