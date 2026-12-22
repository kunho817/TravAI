"""Phase 7: Co-activation Predictor, Packed Contiguous NVMe Store, and Async CUDA-Stream Prefetcher."""
from __future__ import annotations

import threading
import time
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from typing import Any, BinaryIO

import torch

from .config import StorageConfig
from .storage_tier import ExpertWeights


class CoactivationPredictor:
    """Learns inter-layer expert co-activation transition probabilities P(e_{l+1} | e_l) from Wake I/O traces."""

    def __init__(self, n_layers: int, num_experts: int) -> None:
        self.n_layers = n_layers
        self.num_experts = num_experts
        # transitions[layer_idx][expert_idx] -> Counter(next_layer_expert_idx)
        self.transitions: dict[int, dict[int, Counter[int]]] = {
            l: defaultdict(Counter) for l in range(n_layers - 1)
        }
        self.layer_freq: dict[int, Counter[int]] = {l: Counter() for l in range(n_layers)}

    def fit_from_trace(self, io_trace: list[Any]) -> dict[str, Any]:
        """Extract consecutive-layer transitions from recorded I/O trace entries."""
        prev_layer: int | None = None
        prev_experts: list[int] = []
        edge_count = 0

        for ev in io_trace:
            if isinstance(ev, dict):
                l = int(ev.get("layer_idx", -1))
                e = int(ev.get("expert_idx", -1))
            elif isinstance(ev, (list, tuple)) and len(ev) >= 3:
                l = int(ev[1])
                e = int(ev[2])
            else:
                continue
            if not (0 <= l < self.n_layers and 0 <= e < self.num_experts):
                continue

            self.layer_freq[l][e] += 1
            if prev_layer is not None and l == prev_layer + 1:
                for pe in prev_experts[-4:]:
                    self.transitions[prev_layer][pe][e] += 1
                    edge_count += 1
                prev_experts = [e]
                prev_layer = l
            elif prev_layer == l:
                prev_experts.append(e)
            else:
                prev_layer = l
                prev_experts = [e]

        return {"trace_events": len(io_trace), "transition_edges": edge_count}

    def predict_next(self, layer_idx: int, active_experts: list[int], top_n: int = 2) -> list[int]:
        """Predict top-N most likely experts in `layer_idx + 1` given active experts in `layer_idx`."""
        next_l = layer_idx + 1
        if next_l >= self.n_layers:
            return []
        trans_l = self.transitions.get(layer_idx, {})
        if len(active_experts) == 1:
            # The first routed ID can use its learned histogram directly.
            scores = trans_l.get(active_experts[0])
        else:
            scores = Counter()
            for e in active_experts:
                scores.update(trans_l.get(e, {}))
        scores = scores or self.layer_freq[next_l]
        return [e for e, _ in scores.most_common(top_n)]

    def build_contiguous_order(self) -> list[tuple[int, int]]:
        """Order (layer, expert) pairs by frequency & co-activation locality for contiguous disk packing."""
        order: list[tuple[int, int]] = []
        for l in range(self.n_layers):
            ranked = [e for e, _ in self.layer_freq[l].most_common()]
            for e in range(self.num_experts):
                if e not in ranked:
                    ranked.append(e)
            for e in ranked:
                order.append((l, e))
        return order


_Key = tuple[int, int]


@dataclass
class _Slot:
    buffer: torch.Tensor
    view: memoryview
    ready: torch.cuda.Event | None = None


@dataclass(slots=True)
class _Transfer:
    weights: ExpertWeights
    ready: torch.cuda.Event | None
    slot_idx: int
    last_stream: torch.cuda.Stream | None


class PackedAsyncNVMeStore:
    """One inference caller and one ordered prefetch worker, each with its own file cursor.

    Pass expert_bytes to allocate the pool immediately. Otherwise finalize_pack
    determines the largest expert size before the first read.
    """

    def __init__(
        self,
        config: StorageConfig,
        *,
        predictor: CoactivationPredictor | None = None,
        enable_async_prefetch: bool = True,
        prefetch_top_n: int = 2,
        pool_size: int = 16,
        expert_bytes: int | None = None,
    ) -> None:
        if pool_size < 1 or (expert_bytes is not None and expert_bytes < 1):
            raise ValueError("pool_size and expert_bytes must be positive")
        if config.max_vram_experts < 0:
            raise ValueError("max_vram_experts must be nonnegative")
        self.config = config
        self.store_dir = Path(config.store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.pack_path = self.store_dir / "packed_experts.bin"
        self.predictor = predictor
        self.enable_async_prefetch = enable_async_prefetch
        self.prefetch_top_n = prefetch_top_n

        self._dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[config.dtype]

        # Metadata: (layer, expert) -> (offset, byte_size, w1_shape, w2_shape)
        self._index: dict[_Key, tuple[int, int, tuple[int, int], tuple[int, int]]] = {}
        self._pending_save: dict[_Key, tuple[torch.Tensor, torch.Tensor]] = {}
        self._total_store_bytes = 0

        self._fh: BinaryIO | None = None
        self._prefetch_fh: BinaryIO | None = None
        self._pool_size = pool_size
        self._slots: list[_Slot] = []
        self._available: SimpleQueue[int] = SimpleQueue()
        if expert_bytes is not None:
            self._allocate_pool(expert_bytes)

        self._cache: OrderedDict[_Key, _Transfer] = OrderedDict()
        self._device: torch.device | None = None
        self._last_layer: int | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nvme-prefetch")
        self._last_batch: Future[None] | None = None
        self._prefetch_stream: torch.cuda.Stream | None = None
        self._published = threading.Condition()
        # None reserves a key until the worker publishes its individual transfer.
        self._inflight: OrderedDict[_Key, _Transfer | BaseException | None] = OrderedDict()
        self._inflight_limit = max(pool_size, 2 * prefetch_top_n)

        self.reset_stats()

    def _allocate_pool(self, size: int) -> None:
        if self._slots and self._slots[0].buffer.numel() >= size:
            return
        self._release_pool()
        pin = self.config.pinned_buffer and torch.cuda.is_available()
        for i in range(self._pool_size):
            buf = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=pin)
            self._slots.append(_Slot(buf, memoryview(buf.numpy())))
            self._available.put(i)

    def _release_pool(self) -> None:
        for slot in self._slots:
            if slot.ready is not None and not slot.ready.query():
                slot.ready.synchronize()
        self._slots.clear()
        self._available = SimpleQueue()

    def _drain(self) -> None:
        # FIFO worker, so the last batch covers all earlier submissions.
        if self._last_batch is not None:
            self._last_batch.result()
            self._last_batch = None

    def reset_stats(self) -> None:
        self._drain()
        # Keep the LRU warm, but don't count earlier predictions as new hits.
        self._inflight.clear()
        self._last_layer = None
        self.hit_count = 0
        self.miss_count = 0
        self.prefetch_issued = 0
        self.prefetch_hits = 0
        self.evictions = 0
        self.hit_bytes = 0
        self.requested_bytes = 0
        self.nvme_bytes_read = 0
        self.nvme_io_ms = 0.0
        self.io_trace: list[dict[str, Any]] = []

    def clear_vram_cache(self) -> None:
        self._drain()
        self._inflight.clear()
        self._cache.clear()
        self._last_layer = None

    def _close_files(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._prefetch_fh is not None:
            self._prefetch_fh.close()
            self._prefetch_fh = None

    def close(self) -> None:
        self.clear_vram_cache()
        self._executor.shutdown(wait=True)
        self._close_files()
        self._release_pool()
        self._prefetch_stream = None

    def save_expert(self, layer_idx: int, expert_idx: int, w1: torch.Tensor, w2: torch.Tensor) -> None:
        """Stage experts in CPU memory; call `finalize_pack()` (or auto-pack on first fetch) to write contiguously."""
        self._pending_save[(layer_idx, expert_idx)] = (
            w1.detach().to(device="cpu", dtype=self._dtype).contiguous(),
            w2.detach().to(device="cpu", dtype=self._dtype).contiguous(),
        )

    def finalize_pack(self) -> int:
        """Write all staged experts into one contiguous file ordered by Co-activation locality."""
        if not self._pending_save:
            return self._total_store_bytes

        self.clear_vram_cache()
        self._close_files()
        if self.predictor is not None:
            ordered_keys = [k for k in self.predictor.build_contiguous_order() if k in self._pending_save]
            ordered_keys.extend(sorted(self._pending_save.keys() - set(ordered_keys)))
        else:
            ordered_keys = sorted(self._pending_save)

        self._index.clear()
        offset = 0
        with self.pack_path.open("wb") as out:
            for key in ordered_keys:
                w1, w2 = self._pending_save[key]
                size = 0
                for weight in (w1, w2):
                    size += out.write(memoryview(weight.reshape(-1).view(torch.uint8).numpy()))
                self._index[key] = (offset, size, tuple(w1.shape), tuple(w2.shape))
                offset += size

        self._allocate_pool(max(meta[1] for meta in self._index.values()))
        self._fh = self.pack_path.open("rb", buffering=0)
        if self.enable_async_prefetch:
            self._prefetch_fh = self.pack_path.open("rb", buffering=0)
        self._total_store_bytes = offset
        self._pending_save.clear()
        return offset

    def _read_from_disk_to_device(
        self, key: _Key, device: torch.device, fh: BinaryIO
    ) -> tuple[_Transfer, float]:
        offset, size, shape1, shape2 = self._index[key]
        # A slot is exclusively leased through event recording. Its next owner
        # must also wait for DMA, even if the old prediction was never used.
        idx = self._available.get()
        slot = self._slots[idx]
        try:
            if slot.ready is not None and not slot.ready.query():
                slot.ready.synchronize()
            remaining = slot.view[:size]
            start = time.perf_counter_ns()
            fh.seek(offset)
            while remaining:
                n = fh.readinto(remaining)
                if not n:
                    raise EOFError(f"Incomplete packed expert {key} at offset {offset}")
                remaining = remaining[n:]
            io_ms = (time.perf_counter_ns() - start) / 1e6

            # A single allocation and transfer backs both matrices. CPU callers
            # need independent storage too, since the ring wraps on later reads.
            raw = slot.buffer[:size].view(self._dtype)
            stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
            ready = torch.cuda.Event() if stream is not None else None
            flat = raw.to(device, non_blocking=True, copy=True)
            if ready is not None:
                ready.record(stream)
            slot.ready = ready
        finally:
            self._available.put(idx)

        split = shape1[0] * shape1[1]
        weights = ExpertWeights(flat[:split].view(shape1), flat[split:].view(shape2))
        return _Transfer(weights, ready, idx, stream), io_ms

    def _prefetch_batch(self, keys: list[_Key], device: torch.device) -> None:
        try:
            with torch.cuda.stream(self._prefetch_stream):
                for key in keys:
                    assert self._prefetch_fh is not None
                    transfer, io_ms = self._read_from_disk_to_device(key, device, self._prefetch_fh)
                    with self._published:
                        self.nvme_bytes_read += self._index[key][1]
                        self.nvme_io_ms += io_ms
                        self._inflight[key] = transfer
                        self._published.notify()
        except BaseException as exc:
            # Wake a demand read even if stream setup or an earlier read failed.
            with self._published:
                for key in keys:
                    if self._inflight.get(key) is None and key in self._inflight:
                        self._inflight[key] = exc
                self._published.notify_all()

    def _select_device(self, device: str | torch.device) -> torch.device:
        if isinstance(device, str):
            device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device != self._device:
            self.clear_vram_cache()
            self._device = device
            self._prefetch_stream = (
                torch.cuda.Stream(device=device)
                if self.enable_async_prefetch and device.type == "cuda" else None
            )
        return device

    def prefetch_next_layer(
        self, layer_idx: int, active_experts: list[int], device: str | torch.device
    ) -> None:
        """Submit one batch, publishing each expert as soon as its H2D is queued."""
        if not self.enable_async_prefetch or self.predictor is None:
            return
        if self._pending_save:
            self.finalize_pack()
        device = self._select_device(device)
        preds = self.predictor.predict_next(layer_idx, active_experts, top_n=self.prefetch_top_n)
        keys = []
        with self._published:
            for expert in preds:
                key = (layer_idx + 1, expert)
                if key not in self._index or key in self._cache or key in self._inflight:
                    continue
                if len(self._inflight) >= self._inflight_limit:
                    # Drop stale speculation only. Never steal a worker's reservation.
                    oldest = next(iter(self._inflight))
                    if self._inflight[oldest] is None or oldest[0] == layer_idx:
                        break
                    self._inflight.popitem(last=False)
                self._inflight[key] = None
                keys.append(key)
        if keys:
            self.prefetch_issued += len(keys)
            self._last_batch = self._executor.submit(self._prefetch_batch, keys, device)

    @staticmethod
    def _consume(transfer: _Transfer, device: torch.device) -> ExpertWeights:
        if transfer.ready is not None:
            stream = torch.cuda.current_stream(device)
            if stream != transfer.last_stream:
                stream.wait_event(transfer.ready)
                # Both views share the allocation. One record protects it against
                # eviction, and later uses on this stream are already ordered.
                transfer.weights.w1.record_stream(stream)
                transfer.last_stream = stream
        return transfer.weights

    def fetch_expert(
        self, layer_idx: int, expert_idx: int, device: str | torch.device
    ) -> ExpertWeights:
        if self._pending_save:
            self.finalize_pack()
        device = self._select_device(device)
        key = (layer_idx, expert_idx)
        size = self._index[key][1]

        # TieredMoELayer already materializes the routed IDs. Start lookahead
        # on the first actual request (including cache hits) for maximum overlap.
        if self.enable_async_prefetch and layer_idx != self._last_layer:
            self._last_layer = layer_idx
            if self.predictor is not None and layer_idx + 1 < self.predictor.n_layers:
                self.prefetch_next_layer(layer_idx, [expert_idx], device)

        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self.hit_count += 1
            self.hit_bytes += size
            self.requested_bytes += size
            return self._consume(cached, device)

        transfer = None
        if key in self._inflight:
            with self._published:
                # Only wait for this file read and enqueue, never GPU completion.
                while self._inflight[key] is None:
                    self._published.wait()
                transfer = self._inflight.pop(key)
            if isinstance(transfer, BaseException):
                raise transfer

        if transfer is None:
            if self._fh is None:
                raise RuntimeError("Packed expert store is closed")
            transfer, io_ms = self._read_from_disk_to_device(key, device, self._fh)
            with self._published:
                self.nvme_bytes_read += size
                self.nvme_io_ms += io_ms
            self.miss_count += 1
            weights = transfer.weights  # Already on the caller's stream.
        else:
            self.prefetch_hits += 1
            self.hit_count += 1
            weights = self._consume(transfer, device)

        self.requested_bytes += size
        capacity = self.config.max_vram_experts
        if capacity:
            if len(self._cache) >= capacity:
                self._cache.popitem(last=False)
                self.evictions += 1
            self._cache[key] = transfer
        return weights

    def get_stats(self) -> dict[str, Any]:
        self._drain()
        total_req = self.hit_count + self.miss_count
        return {
            "hits": self.hit_count,
            "misses": self.miss_count,
            "hit_rate": self.hit_count / total_req if total_req > 0 else 0.0,
            # Unused predictions count as file I/O, not as demand requests.
            "byte_hit_rate": self.hit_bytes / max(1, self.requested_bytes),
            "prefetch_issued": self.prefetch_issued,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_precision": self.prefetch_hits / max(1, self.prefetch_issued),
            "nvme_bytes_read": self.nvme_bytes_read,
            "nvme_io_ms": round(self.nvme_io_ms, 2),
            "evictions": self.evictions,
            "vram_cached_experts": len(self._cache),
            "max_vram_experts": self.config.max_vram_experts,
            "inflight_experts": len(self._inflight),
            "max_inflight_experts": self._inflight_limit if self.enable_async_prefetch else 0,
            "total_store_bytes": self._total_store_bytes,
        }
