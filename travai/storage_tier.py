"""Disk-backed FFN experts with a shared, device-aware hot cache.

I/O statistics count raw file reads, including reads served by the OS page
cache. Device transfers and waits for the staging buffer are timed separately
from file I/O by the caller's end-to-end benchmark.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .config import StorageConfig


_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
_Key = tuple[int, int]
_TRACE_FIELDS = ("step_id", "layer_idx", "expert_idx", "is_hit", "byte_size", "io_ms")


@dataclass
class ExpertWeights:
    w1: torch.Tensor  # [d_model, d_ff]
    w2: torch.Tensor  # [d_ff, d_model]


@dataclass(frozen=True)
class _Metadata:
    w1_shape: tuple[int, int]
    w2_shape: tuple[int, int]
    dtype: str
    byte_size: int

    def __post_init__(self) -> None:
        if (
            self.dtype not in _DTYPES
            or len(self.w1_shape) != 2
            or min(self.w1_shape) <= 0
            or self.w2_shape != self.w1_shape[::-1]
            or self.byte_size
            != 2 * self.w1_shape[0] * self.w1_shape[1] * _DTYPES[self.dtype].itemsize
        ):
            raise ValueError(f"Invalid expert layout: {self}")


@dataclass
class _Entry:
    weights: ExpertWeights
    ready: torch.cuda.Event | None
    frequency: int = 1


class NVMeExpertStore:
    """Single-writer store. Treat returned weights as read-only shared tensors.

    Each binary contains just w1 followed by w2 in StorageConfig.dtype. A
    sidecar preserves the layout across processes without adding header bytes.
    Use one host thread per store. CUDA consumers may switch streams. On CPU,
    the hot cache simulates the same VRAM slots for policy benchmarks.
    """

    def __init__(self, config: StorageConfig):
        if config.dtype not in _DTYPES:
            raise ValueError(f"Unsupported storage dtype: {config.dtype}")
        if config.eviction_policy not in ("lru", "lfu"):
            raise ValueError(f"Unsupported eviction policy: {config.eviction_policy}")
        if config.max_vram_experts < 0:
            raise ValueError("max_vram_experts must be nonnegative")
        self.config = config
        self.store_dir = Path(config.store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.metadata: dict[_Key, _Metadata] = {}
        for path in self.store_dir.glob("L*_E*.bin.json"):
            layer, expert = path.name.split(".", 1)[0][1:].split("_E")
            data = json.loads(path.read_text(encoding="utf-8"))
            self.metadata[int(layer), int(expert)] = _Metadata(
                tuple(data["w1_shape"]), tuple(data["w2_shape"]), data["dtype"], data["byte_size"]
            )

        self._cache: OrderedDict[_Key, _Entry] = OrderedDict()
        self._buffer: torch.Tensor | None = None
        self._pending: torch.cuda.Event | None = None
        self.io_trace: list[tuple[int, int, int, bool, int, float]] = []
        self.reset_stats()

    def _path(self, layer_idx: int, expert_idx: int) -> Path:
        return self.store_dir / f"L{layer_idx:02d}_E{expert_idx:03d}.bin"

    def save_expert(
        self, layer_idx: int, expert_idx: int, w1: torch.Tensor, w2: torch.Tensor
    ) -> None:
        dtype = _DTYPES[self.config.dtype]
        meta = _Metadata(
            tuple(w1.shape), tuple(w2.shape), self.config.dtype, 2 * w1.numel() * dtype.itemsize
        )
        key = (layer_idx, expert_idx)
        path = self._path(layer_idx, expert_idx)
        sidecar = path.with_suffix(".bin.json")
        with TemporaryDirectory(dir=self.store_dir) as temp:
            binary = Path(temp) / path.name
            layout = Path(temp) / sidecar.name
            with binary.open("wb") as out:
                for weight in (w1, w2):
                    # Canonical strides matter even for contiguous singleton dimensions.
                    cpu = weight.detach().to(
                        device="cpu", dtype=dtype, copy=True, memory_format=torch.contiguous_format
                    )
                    # A byte view also works for BF16, which NumPy cannot represent directly.
                    out.write(memoryview(cpu.view(torch.uint8).numpy()))
            changed = self.metadata.get(key) != meta
            if changed:
                layout.write_text(json.dumps(asdict(meta)), encoding="utf-8")
                # Unpublish the old layout first. An interrupted shape/dtype
                # change must never pair new bytes with a stale sidecar.
                sidecar.unlink(missing_ok=True)
                self.metadata.pop(key, None)
            binary.replace(path)
            self._cache.pop(key, None)
            if changed:
                layout.replace(sidecar)
            self.metadata[key] = meta

    def clear_vram_cache(self) -> None:
        """Drop all resident entries and their eviction history, retaining statistics."""
        self._cache.clear()

    def cached_experts_for_layer(self, layer_idx: int) -> frozenset[int]:
        """Snapshot resident expert IDs without fetching or changing eviction order."""
        return frozenset(expert for layer, expert in self._cache if layer == layer_idx)

    def reset_stats(self) -> None:
        """Start a new measurement interval without flushing warm entries."""
        self.hit_count = self.hit_bytes = self.miss_count = self.evictions = 0
        self.nvme_bytes_read = 0
        self.nvme_io_ms = 0.0
        self.io_trace.clear()

    def _read(self, path: Path, size: int) -> tuple[torch.Tensor, float]:
        # Do not overwrite pinned memory while another stream is copying it.
        if self._pending is not None:
            self._pending.synchronize()
            self._pending = None
        if self._buffer is None or self._buffer.numel() < size:
            pin = self.config.pinned_buffer and torch.cuda.is_available()
            self._buffer = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
        raw = self._buffer[:size]
        remaining = memoryview(raw.numpy())
        start = time.perf_counter_ns()
        with path.open("rb", buffering=0) as source:
            if os.fstat(source.fileno()).st_size != size:
                raise ValueError(f"Incorrect expert file size for {path}, expected {size} bytes")
            while remaining:
                n = source.readinto(remaining)
                if not n:
                    raise EOFError(f"Incomplete read of {path}")
                remaining = remaining[n:]
        return raw, (time.perf_counter_ns() - start) / 1e6

    def _evict(self) -> None:
        if self.config.eviction_policy == "lru":
            self._cache.popitem(last=False)
        else:
            # OrderedDict iteration breaks frequency ties in least-recent order.
            victim = min(self._cache, key=lambda key: self._cache[key].frequency)
            del self._cache[victim]
        self.evictions += 1

    def fetch_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        device: str | torch.device,
        *,
        step_id: int | None = None,
    ) -> ExpertWeights:
        """Fetch an expert. Trace steps default to the zero-based access index."""
        key = (layer_idx, expert_idx)
        meta = self.metadata[key]
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        elif target.type == "cpu":
            target = torch.device("cpu")

        entry = self._cache.get(key)
        if entry is not None and entry.weights.w1.device == target:
            weights = entry.weights
            if entry.ready is not None:
                stream = torch.cuda.current_stream(target)
                stream.wait_event(entry.ready)
                weights.w1.record_stream(stream)  # Both views share a single allocation.
            self._cache.move_to_end(key)
            entry.frequency += 1
            self.hit_count += 1
            self.hit_bytes += meta.byte_size
            hit, io_ms = True, 0.0
        else:
            raw, io_ms = self._read(self._path(*key), meta.byte_size)
            capacity = self.config.max_vram_experts
            self._cache.pop(key, None)
            if capacity and len(self._cache) >= capacity:
                self._evict()
            # Force a copy even on CPU so later reads cannot mutate returned weights.
            flat = raw.view(_DTYPES[meta.dtype]).to(target, non_blocking=True, copy=True)
            if target.type == "cuda":
                self._pending = torch.cuda.current_stream(target).record_event()
            first, second = flat.chunk(2)
            weights = ExpertWeights(first.view(meta.w1_shape), second.view(meta.w2_shape))
            if capacity:
                self._cache[key] = _Entry(weights, self._pending)
            self.miss_count += 1
            self.nvme_bytes_read += meta.byte_size
            self.nvme_io_ms += io_ms
            hit = False

        if self.config.record_io_trace:
            if step_id is None:
                step_id = self.hit_count + self.miss_count - 1
            self.io_trace.append((step_id, layer_idx, expert_idx, hit, meta.byte_size, io_ms))
        return weights

    def get_stats(self) -> dict[str, int | float]:
        accesses = self.hit_count + self.miss_count
        requested = self.hit_bytes + self.nvme_bytes_read
        return {
            "hits": self.hit_count,
            "misses": self.miss_count,
            "hit_rate": self.hit_count / accesses if accesses else 0.0,
            "byte_hit_rate": self.hit_bytes / requested if requested else 0.0,
            "nvme_bytes_read": self.nvme_bytes_read,
            "nvme_io_ms": self.nvme_io_ms,
            "evictions": self.evictions,
            "vram_cached_experts": len(self._cache),
            "max_vram_experts": self.config.max_vram_experts,
            "total_store_bytes": sum(meta.byte_size for meta in self.metadata.values()),
        }

    def export_io_trace(self, path: str | Path) -> None:
        """Write named records as a JSON array for .json, otherwise as JSONL."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        array = path.suffix.lower() == ".json"
        with path.open("w", encoding="utf-8") as out:
            if array:
                out.write("[")
            for index, row in enumerate(self.io_trace):
                if array and index:
                    out.write(",")
                out.write(json.dumps(dict(zip(_TRACE_FIELDS, row))) + "\n")
            if array:
                out.write("]\n")
