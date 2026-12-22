"""Packed OLMoE experts for a single inference caller and concurrent I/O workers.

Each row holds gate/up/down nibbles followed by their FP16 scales, all in
row-major order. No group crosses a projection row. Only the active expert
is expanded, on the caller's compute stream.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from threading import Lock, local
from time import perf_counter

import torch
from torch import Tensor

from .pretrained_moe import TieredPretrainedExpertStore, Transfers, _bytes, _direct_reader

GROUP_SIZE = 128
RING_SIZE = 16
SLEEP = "travai_sleep_persistent"


@torch.no_grad()
def quantize_int4(weight: Tensor, group_size: int = GROUP_SIZE) -> tuple[Tensor, Tensor]:
    """Symmetric absmax quantization. The even column goes in the low nibble."""
    if (weight.ndim != 2 or not weight.numel() or not weight.is_floating_point() or group_size <= 0
            or group_size % 2 or weight.size(1) % group_size):
        raise ValueError("Expected a floating matrix with whole, even-sized groups")
    groups = weight.detach().reshape(weight.size(0), -1, group_size).float()
    scales = groups.abs().amax(-1).div_(7)
    # Store a representable positive divisor even for all-zero groups.
    scales.clamp_min_(2 ** -24)
    q = (groups / scales.unsqueeze(-1)).round_().clamp_(-7, 7).add_(8).to(torch.uint8)
    packed = q[..., ::2] | (q[..., 1::2] << 4)
    return packed.flatten(1), scales.half()


def unpack_and_dequant_bf16(packed_u8: Tensor, scales_f16: Tensor) -> Tensor:
    """Expand all groups at once. Reinterpret as signed *before* subtracting."""
    if (packed_u8.dtype != torch.uint8 or scales_f16.dtype != torch.float16
            or packed_u8.ndim != 2 or scales_f16.ndim != 2
            or packed_u8.size(0) != scales_f16.size(0) or not scales_f16.numel() or not packed_u8.numel()
            or packed_u8.size(1) % scales_f16.size(1)):
        raise ValueError("Incompatible packed matrix and scales")
    pairs = torch.stack((packed_u8 & 15, packed_u8 >> 4), dim=-1)
    signed = pairs.view(torch.int8).sub_(8).view(*scales_f16.shape, -1)
    return (signed * scales_f16.unsqueeze(-1)).flatten(1).bfloat16()


class RoutingTrace:
    """Keep token-aligned top-k selections, separately from physical fetch counts."""

    def __init__(self, layers: int, experts: int):
        self.experts = experts
        self.routes: list[list[Tensor]] = [[] for _ in range(layers)]
        self.counts: Counter[int] = Counter()

    def record(self, layer: int, ids: Tensor) -> None:
        self.routes[layer].append(ids.detach().to("cpu", torch.long, copy=True))
        self.counts.update(layer * self.experts + e for e in set(ids.flatten().tolist()))

    def fit(self) -> list[Tensor]:
        """One conditional inclusion probability per (layer, source, destination)."""
        if not self.routes[0] or any(len(r) != len(self.routes[0]) for r in self.routes):
            raise ValueError("Need complete, aligned routing passes")
        result = []
        previous = None
        for passes in self.routes:
            if any(a.shape != b.shape for a, b in zip(passes, self.routes[0])):
                raise ValueError("Layer token counts disagree")
            ids = torch.cat(passes)
            active = torch.zeros(len(ids), self.experts).scatter_(1, ids, 1.0)
            if previous is not None:
                pairs = previous.T @ active
                result.append(pairs / previous.sum(0).clamp_min_(1)[:, None])
            previous = active
        return result


class Int4ExpertStore(TieredPretrainedExpertStore):
    """Reuse Phase 12's cache allocation, aligned file packing and Sleep ranking.

    Only the inference thread mutates cache metadata. I/O workers own separate
    file cursors. A slot future resolves after DMA submission, not completion.
    The compute stream waits on its event, and the copy stream waits for the
    last consumer before overwriting a slot. Ring reuse waits on the host.
    """

    def __init__(self, hidden: int, intermediate: int, experts: int = 64):
        if min(hidden, intermediate, experts) < 1 or hidden % GROUP_SIZE or intermediate % GROUP_SIZE:
            raise ValueError("Both projection dimensions must be multiples of 128")
        super().__init__(hidden, intermediate, torch.uint8)
        self.experts = experts
        self.packed_bytes = self.width // 2
        self.width = self.row_bytes = self.packed_bytes + 2 * (self.width // GROUP_SIZE)
        self.pool = None
        self.path = None

    @property
    def tier(self) -> str:
        return "nvme_int4" if self.file else "ram_int4"

    @torch.no_grad()
    def add_rows(self, weights: Tensor) -> None:
        """Quantize a batch of flattened BF16 experts without per-group loops."""
        if self.file or self.slots is not None:
            raise RuntimeError("Cannot append to a live store")
        if weights.ndim != 2 or weights.size(1) != 2 * self.packed_bytes:
            raise ValueError("Unexpected flattened expert width")
        packed, scales = quantize_int4(weights)
        rows = torch.cat((packed, scales.view(torch.uint8)), dim=1).cpu()
        self.rows.extend(rows.unbind())
        self.count += len(rows)

    def append(self, *weights: Tensor) -> None:
        self.add_rows(torch.cat([w.detach().reshape(-1) for w in weights])[None])

    @classmethod
    def from_bf16(cls, source: TieredPretrainedExpertStore, device="cpu", experts=64):
        if source.dtype != torch.bfloat16 or not source.count or len(source.rows) != source.count:
            raise ValueError("Expected an extracted BF16 RAM checkpoint")
        store = cls(source.hidden, source.intermediate, experts)
        # Reuse one host batch. add_rows synchronously returns packed data to
        # the CPU, so the staging memory is free before the next stack.
        batch = torch.empty((min(8, source.count), source.width), dtype=source.dtype,
                            pin_memory=torch.device(device).type == "cuda")
        for start in range(0, source.count, 8):
            src = source.rows[start:start + 8]
            torch.stack(src, out=batch[:len(src)])
            store.add_rows(batch[:len(src)].to(device, non_blocking=True))
        return store

    def pack_nvme(self, path: Path, *, direct: bool = False) -> None:
        super().pack_nvme(path, direct=direct)
        self.path = Path(path)

    def configure(self, capacity, policy, device, *, prefetch=0, record=False,
                  confidence_threshold: float = 0.0):
        if prefetch < 0 or prefetch > self.experts:
            raise ValueError("Invalid prefetch width")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        super().configure(capacity, policy, device)
        self.prefetch = prefetch
        self.confidence_threshold = confidence_threshold
        self.recording = RoutingTrace(self.count // self.experts, self.experts) if record else None
        self.transitions = []
        self._batch = {}
        self._reserved = set()
        self._predicted = set()
        self._pending: dict[int, Future] = {}
        self._handles = []
        self._local = local()
        self._lock = Lock()
        self._free = SimpleQueue()
        self._dma = [None] * RING_SIZE
        if self.ring is not None:
            self._views = [_bytes(row) for row in self.ring]
            for i in range(RING_SIZE):
                self._free.put(i)
        if self.cuda:
            self._stream = torch.cuda.Stream(device=self.device)
            self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self.pool = ThreadPoolExecutor(max_workers=8 if self.file else 4, thread_name_prefix="int4")

    def _reset_metrics(self):
        super()._reset_metrics()
        self.prefetch_issued = self.prefetch_hits = self.prefetch_ready_hits = 0
        self.prefetch_skipped_low_conf = 0

    @property
    def prefetch_precision(self):
        return self.prefetch_hits / self.prefetch_issued if self.prefetch_issued else 0.0

    def begin_session(self, domain: str, history: RoutingTrace | None = None):
        if self.prefetch and (self.policy != SLEEP or not history):
            raise ValueError("Prefetch requires Sleep with a completed routing trace")
        if history and (history.experts != self.experts or len(history.routes) * self.experts != self.count):
            raise ValueError("Incompatible routing trace")
        self._batch.clear()
        self._reserved.clear()
        self._predicted.clear()
        super().begin_session(domain, [(domain, history.counts)] if history else ())
        if self.prefetch:
            start = perf_counter()
            self.transitions = history.fit()
            self.sleep_ms += (perf_counter() - start) * 1000

    def _read(self, key, index, io):
        if not hasattr(self._local, "file"):
            fh = _direct_reader(self.path) if self.direct else self.path.open("rb", buffering=0)
            self._handles.append(fh)
            self._local.file = fh
        fh, buf = self._local.file, self._views[index]
        start = perf_counter()
        fh.seek(key * self.row_bytes)
        while buf:
            n = fh.readinto(buf)
            if not n:
                raise EOFError(f"Short read for expert {key}")
            buf = buf[n:]
        elapsed = (perf_counter() - start) * 1000
        with self._lock:
            io.nvme_ms += elapsed
            io.nvme_bytes += self.row_bytes

    def _retire_dma(self, index):
        pending = self._dma[index]
        if pending is not None:
            before, after, io = pending
            after.synchronize()
            elapsed = before.elapsed_time(after)
            with self._lock:
                io.h2d_ms += elapsed
            self._dma[index] = None

    @torch.inference_mode()
    def _transfer(self, key, slot, io, consumed):
        index = self._free.get()
        try:
            self._retire_dma(index)
            host = self.ring[index]
            if self.file:
                self._read(key, index, io)
            else:
                host.copy_(self.rows[key])
            if not self.cuda:
                self.slots[slot].copy_(host)
                return None
            # Use fresh events: a cache slot can outlive many wraps of the ring.
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)
            with self._lock, torch.cuda.stream(self._stream):
                if consumed is not None:
                    self._stream.wait_event(consumed)
                before.record(self._stream)
                self.slots[slot].copy_(host, non_blocking=True)
                after.record(self._stream)
                self._dma[index] = (before, after, io)
                io.h2d_bytes += self.row_bytes
            return after
        finally:
            self._free.put(index)

    def _load(self, key: int, slot: int, io: Transfers):
        # A speculative transfer may have no consumer. Ensure its write was
        # enqueued on the shared copy stream before scheduling a replacement.
        if slot in self._pending:
            self._pending[slot].result()
        consumed = None
        if self.cuda and len(self.resident) == self.capacity:
            consumed = torch.cuda.current_stream(self.device).record_event()
        if self.ring is None:  # CPU RAM tests
            self.slots[slot].copy_(self.rows[key])
        else:
            self._pending[slot] = self.pool.submit(self._transfer, key, slot, io, consumed)
        io.loads += 1

    def flush(self):
        for future in self._pending.values():
            future.result()
        for index in range(RING_SIZE):
            self._retire_dma(index)
        if self.cuda:
            torch.cuda.synchronize(self.device)
        self._pending.clear()

    def release_cache(self):
        if self.pool is None:
            return
        try:
            self.flush()
        finally:
            self.pool.shutdown(wait=True)
            self.pool = None
            if self.cuda:
                torch.cuda.synchronize(self.device)
            for fh in self._handles:
                fh.close()
            self._views = []
            self._pending.clear()
            self.slots = self.ring = None
            self.events.clear()
            if self.cuda:
                torch.cuda.empty_cache()

    def close(self):
        try:
            self.release_cache()
        finally:
            if self.file:
                self.file.close()
                self.file = None
            self.rows.clear()

    def _victim(self):
        candidates = (k for k in self.resident if k not in self._reserved)
        if self.policy == "lru":
            return next(candidates)
        return min(candidates, key=lambda k: self.freq[k] + 2 * (k in self.protected))

    def _access(self, key):
        if key in self.resident:
            slot = self.resident[key]
            self.resident.move_to_end(key)
            self.hits += 1
            if key in self._predicted:
                self._predicted.remove(key)
                self.prefetch_hits += 1
                future = self._pending.get(slot)
                if future is None or (future.done() and (not self.cuda or future.result().query())):
                    self.prefetch_ready_hits += 1
        else:
            self.misses += 1
            slot = self._insert(key, self.wake_io)
        # Mirror Phase 12's demand-only reuse distances, ignoring speculative I/O.
        if key in self.last:
            pos = bisect_left(self.stamps, self.last[key])
            self.reuse_lt_c += int(len(self.stamps) - pos - 1 < self.capacity)
            self.stamps.pop(pos)
        self.clock += 1
        self.stamps.append(self.clock)
        self.last[key] = self.clock
        self.trace[key] += 1
        self.freq[key] += 1
        return slot

    def route(self, layer: int, ids: Tensor):
        """Submit current demand in expert order, then predict the very next layer."""
        ids = ids.detach().reshape(-1, ids.shape[-1]).to("cpu", torch.long)
        if self.recording is not None:
            self.recording.record(layer, ids)
        active = sorted(set(ids.flatten().tolist()))
        offset = layer * self.experts
        self._batch.clear()
        self._reserved.clear()
        # Very small caches can still execute the original sequential fetch path.
        if len(active) > self.capacity:
            self._predicted.intersection_update(offset + e for e in active)
            return
        if self.policy != "lru":
            # Preserve resident predictions throughout this batch. Plain LRU
            # keeps the exact sequential eviction order of the BF16 reference.
            self._reserved.update(offset + e for e in active if offset + e in self.resident)
        for expert in active:
            key = offset + expert
            self._batch[key] = self._access(key)
            self._reserved.add(key)
        self._predicted.clear()
        if not self.prefetch or layer >= len(self.transitions):
            return
        probabilities = self.transitions[layer][active]
        scores, ranking = probabilities.sum(0).sort(descending=True, stable=True)
        # Keep Phase 12B's ranking, but a sum of weak transitions isn't a
        # conditional probability. Compare in tensor dtype at the boundary.
        eligible = ((probabilities >= self.confidence_threshold).any(0).tolist()
                    if self.confidence_threshold else None)
        budget = min(self.prefetch, self.capacity - len(self._reserved))
        for score, expert in zip(scores.tolist(), ranking.tolist()):
            if budget <= 0 or score <= 0:
                break
            key = offset + self.experts + expert
            if key not in self.resident:
                # Gate the first m nonresident candidates as encountered. No backfill
                # so each skip represents one suppressed transfer opportunity.
                budget -= 1
                if eligible is not None and not eligible[expert]:
                    self.prefetch_skipped_low_conf += 1
                    continue
                self._insert(key, self.wake_io)
                self._predicted.add(key)
                self._reserved.add(key)
                self.prefetch_issued += 1

    def fetch(self, key: int) -> tuple[Tensor, Tensor]:
        if not 0 <= key < self.count:
            raise IndexError(key)
        slot = self._batch.pop(key, None)
        if slot is None:
            self._reserved.clear()
            slot = self._access(key)
        future = self._pending.get(slot)
        if future is not None:
            # Keep failed futures attached so no retry can see stale slot data.
            ready = future.result()
            if self.cuda:
                torch.cuda.current_stream(self.device).wait_event(ready)
            del self._pending[slot]
        row = self.slots[slot]
        packed = row[:self.packed_bytes].view(-1, self.hidden // 2)
        scales = row[self.packed_bytes:].view(torch.float16).view(-1, self.hidden // GROUP_SIZE)
        weights = unpack_and_dequant_bf16(packed, scales)
        gu, down = weights.split((2 * self.intermediate, self.intermediate))
        return gu, down.view(self.hidden, self.intermediate)


def _fused_route(store, layer, module, args, kwargs):
    store.route(layer, args[1] if len(args) > 1 else kwargs["top_k_index"])


def _legacy_route(store, layer, top_k, module, args, logits):
    store.route(layer, logits.float().softmax(-1).topk(top_k, dim=-1).indices)


@contextmanager
def bind_int4(model, store: Int4ExpertStore):
    """Temporarily rebind the Phase 12 proxies, preserving the native block and gate."""
    handles, saved = [], []
    try:
        for layer, wrapper in enumerate(model.model.layers):
            mlp = wrapper.mlp
            experts = mlp.block.experts
            if mlp.layout == "fused":
                hook = partial(_fused_route, store, layer)
                handles.append(experts.register_forward_pre_hook(hook, with_kwargs=True))
                proxies = (experts,)
            else:
                hook = partial(_legacy_route, store, layer, model.config.num_experts_per_tok)
                handles.append(mlp.gate.register_forward_hook(hook))
                proxies = experts
            for proxy in proxies:
                saved.append((proxy, proxy.store))
                proxy.store = store
        yield
    finally:
        for handle in handles:
            handle.remove()
        for proxy, original in saved:
            proxy.store = original
