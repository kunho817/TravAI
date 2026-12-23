"""Exclusive INT4 expert caches for one OLMoE inference owner and compute stream.

Only the metadata planner is needed for CPU tests. The 16 transient DMA rows
are never lookup targets. All expert misses outside the two caches use direct
I/O, even if a stale copy happens to remain in a staging row.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from time import perf_counter

from .nvme_direct import (
    DIRECT_FLAGS, EXPERTS, FILE_FLAG_NO_BUFFERING, MIB, PACKED, PACKED_BYTES,
    ROW_BYTES, WinDirectNVMeReader, aligned_pinned, verify_nvme_volume,
)

L1_SLOTS, MAX_L2, MAX_RESIDENT, QD = 320, 256, 576, 8
SLEEP = "travai_sleep_o1"


class _Tier:
    """Slot numbers are permanent. Priority changes only at session boundaries."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.cold = OrderedDict()
        self.hot = OrderedDict()
        self.protected = set()

    def prioritize(self, ranked):
        self.protected = set(ranked)
        rows = [*self.cold.items(), *self.hot.items()]
        self.cold.clear()
        self.hot.clear()
        for key, slot in rows:
            self.put(key, slot)

    def put(self, key, slot):
        (self.hot if key in self.protected else self.cold)[key] = slot

    def detach(self, key):
        return (self.hot if key in self.protected else self.cold).pop(key, None)

    def allocate(self):
        if self.used < self.capacity:
            self.used += 1
            return None, self.used - 1
        return (self.cold or self.hot).popitem(last=False)


class TieredCache:
    """O(1) work per distinct routed expert, with no expert payloads or preloads."""

    def __init__(self, c_l1=320, c_l2=256, policy="lru"):
        if (type(c_l1) is not int or type(c_l2) is not int or c_l1 != L1_SLOTS
                or not 0 <= c_l2 <= MAX_L2 or c_l1 + c_l2 > MAX_RESIDENT):
            raise ValueError("Require L1=320, 0 <= L2 <= 256 and L1 + L2 <= 576")
        if policy not in ("lru", "sleep", SLEEP):
            raise ValueError("Expected LRU or Persistent Sleep")
        self.policy = SLEEP if policy == "sleep" else policy
        self.l1, self.l2 = _Tier(c_l1), _Tier(c_l2)
        self.domain = None
        self.trace = Counter()
        self.affinity = {}
        self.l1_hits = self.l2_ram_hits = self.l3_nvme_reads = 0

    def begin_session(self, domain):
        # Phase 14A's EMA and domain weighting, learned from completed visits.
        # Keep both tiers in place. No speculative reads or uncharged warmup.
        if self.policy == SLEEP and self.trace:
            total = sum(self.trace.values())
            for name in (None, self.domain):
                old = self.affinity.get(name, {})
                self.affinity[name] = {
                    k: 0.6 * old.get(k, 0) + 0.4 * self.trace[k] / total
                    for k in old.keys() | self.trace.keys()
                }
            common, local = self.affinity[None], self.affinity.get(domain, {})
            ranked = sorted(common, key=lambda k: (-common[k] - 3 * local.get(k, 0), k))
            self.l1.prioritize(ranked[:3 * self.l1.capacity // 4])
            self.l2.prioritize(ranked[:3 * (self.l1.capacity + self.l2.capacity) // 4])
        self.domain = domain
        self.trace.clear()
        self.l1_hits = self.l2_ram_hits = self.l3_nvme_reads = 0

    def resolve(self, keys):
        """Return L1 slots in route order, RAM swaps, then disk fills.

        A swap (gpu, ram) exchanges the two rows. A fill (key, gpu, ram)
        saves the old GPU row to ram if specified before replacing it.
        Execute swaps first, including when a subsequent fill reuses ram.
        """
        if (len(keys) > self.l1.capacity or len(set(keys)) != len(keys)
                or any(type(k) is not int or not 0 <= k < EXPERTS for k in keys)):
            raise ValueError("Expected unique global expert IDs fitting L1")
        if self.policy == SLEEP:
            self.trace.update(keys)
        active, promote, fetch = {}, [], []
        # Reserve every hit before selecting victims in either tier.
        for key in keys:
            if (slot := self.l1.detach(key)) is not None:
                active[key] = slot
            elif (ram := self.l2.detach(key)) is not None:
                promote.append((key, ram))
            else:
                fetch.append(key)
        self.l1_hits += len(active)
        self.l2_ram_hits += len(promote)
        self.l3_nvme_reads += len(fetch)
        swaps, fills = [], []
        for key, ram in promote:
            # L2 becomes populated only after L1 has filled completely.
            victim, gpu = self.l1.allocate()
            self.l2.put(victim, ram)
            active[key] = gpu
            swaps.append((gpu, ram))
        for key in fetch:
            victim, gpu = self.l1.allocate()
            ram = None
            if victim is not None and self.l2.capacity:
                _, ram = self.l2.allocate()
                self.l2.put(victim, ram)
            active[key] = gpu
            fills.append((key, gpu, ram))
        for key in keys:
            self.l1.put(key, active[key])
        return [active[k] for k in keys], swaps, fills


def _pool_views(slots):
    """Phase 20B interleaved slot strides, with no gathers or unpack buffers."""
    import torch

    n, h, d = len(slots), 2048, 1024
    gu, dn, gs, ds = slots.split((h * d, h * d // 2, 4 * h * d // 128, 2 * h * d // 128), 1)
    return (gu.view(n, 2 * d, h // 2), gs.view(torch.float16).view(n, 2 * d, h // 128),
            dn.view(n, h, d // 2), ds.view(torch.float16).view(n, h, d // 128))


def verify_source():
    volume = verify_nvme_volume(PACKED, require_nvme=True)
    if (volume["drive"] != "C:" or not DIRECT_FLAGS & FILE_FLAG_NO_BUFFERING
            or PACKED.stat().st_size != PACKED_BYTES):
        raise RuntimeError(f"Invalid C: direct NVMe source {volume}")
    return volume


class Tiered3Engine:
    """RecurrentOLMoE-compatible pool. Only reset() starts a cold arm."""

    def __init__(self, device="cuda", *, c_l1=320, c_l2=256, policy="lru"):
        cache = TieredCache(c_l1, c_l2, policy)
        import torch
        from .int4_expert_store import Int4ExpertStore
        from .w4a16_ext import fused_w4a16_moe_forward

        self._torch, self._fused = torch, fused_w4a16_moe_forward
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("W4A16 requires CUDA")
        self.volume = verify_source()
        self.store = Int4ExpertStore(2048, 1024, 64)  # Geometry only.
        self.store.count = EXPERTS
        if self.store.row_bytes != ROW_BYTES:
            raise RuntimeError("Incompatible packed INT4 layout")
        self.capacity = c_l1
        self.stream = torch.cuda.current_stream(self.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.slots = torch.empty((c_l1, ROW_BYTES), dtype=torch.uint8, device=self.device)
        self.fields = _pool_views(self.slots)
        self.ram = self.banks = None
        self._pending = deque()
        self._failed = self._ready = False
        self._resources = ExitStack()
        try:
            self.reader = self._resources.enter_context(WinDirectNVMeReader(PACKED, QD))
            if self.reader.size != PACKED_BYTES:
                raise ValueError("Expected exactly 1024 packed experts")
            self.workers = self._resources.enter_context(ThreadPoolExecutor(QD, "nvme"))
            self._install(cache)
        except BaseException:
            self._resources.close()
            raise

    def _install(self, cache):
        self._ready = False
        self.cache = cache
        n = cache.l2.capacity
        if self.ram is None or len(self.ram) != n:
            # Release all old row views before resizing the pinned allocation.
            self.ram = self.banks = None
            rows = list(aligned_pinned(n + 2 * QD).unbind())
            self.ram = rows[:n]
            self.banks = [rows[n:n + QD], rows[n + QD:]]
        self._fences = [None, None]
        self._cursor = 0

    def _check_stream(self):
        if self._failed or self.slots is None:
            raise RuntimeError("Recreate failed or closed tiered engine")
        if self._torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Use the original compute stream")

    def reset(self, c_l2, policy):
        self._check_stream()
        self.flush()
        self._install(TieredCache(self.capacity, c_l2, policy))

    def begin_session(self, domain):
        self._check_stream()
        self.flush()
        self.cache.begin_session(domain)
        self._initial_l1 = self.cache.l1.used
        self.nvme_ms = self.h2d_ms = 0.0
        self.physical_nvme_bytes_read = self.h2d_bytes = self.d2h_bytes = 0
        self._ready = True

    def _read(self, key, row, fence):
        # Only a disk worker recycling an in-flight bank can need a host
        # fence. A GPU wait alone cannot protect a CPU ReadFile destination.
        if fence is not None:
            fence.synchronize()
        start = perf_counter()
        size = self.reader.read_into(key * ROW_BYTES, row)
        return start, perf_counter(), size

    def _upload(self, copies, bank):
        cuda = self._torch.cuda
        start, ready = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
        start.record(self.copy_stream)
        for gpu, source in copies:
            self.slots[gpu].copy_(source, non_blocking=True)
        ready.record(self.copy_stream)
        self._fences[bank] = ready
        self._pending.append((start, ready))
        self.h2d_bytes += len(copies) * ROW_BYTES
        return ready

    def _stage(self, swaps, fills):
        if not swaps and not fills:
            return None
        # Complete earlier slot consumers before writing any of their rows.
        self.copy_stream.wait_stream(self.stream)
        with self._torch.cuda.stream(self.copy_stream):
            for i in range(0, len(swaps), QD):
                bank = self._cursor
                self._cursor ^= 1
                rows = self.banks[bank]
                copies = []
                for j, (gpu, ram) in enumerate(swaps[i:i + QD]):
                    # Exchange row ownership without a CPU copy. All previous
                    # users of these pinned rows are on this same DMA stream.
                    rows[j].copy_(self.slots[gpu], non_blocking=True)
                    rows[j], self.ram[ram] = self.ram[ram], rows[j]
                    copies.append((gpu, rows[j]))
                self.d2h_bytes += len(copies) * ROW_BYTES
                ready = self._upload(copies, bank)
            for i in range(0, len(fills), QD):
                bank = self._cursor
                self._cursor ^= 1
                rows = self.banks[bank]
                batch = fills[i:i + QD]
                fence = self._fences[bank]
                if fence is not None and fence.query():
                    fence = None
                jobs = [self.workers.submit(self._read, key, rows[j], fence)
                        for j, (key, _, _) in enumerate(batch)]
                # Demote victims while the read workers fill the other rows.
                for _, gpu, ram in batch:
                    if ram is not None:
                        self.ram[ram].copy_(self.slots[gpu], non_blocking=True)
                        self.d2h_bytes += ROW_BYTES
                spans = [job.result() for job in jobs]
                self.nvme_ms += 1000 * (max(s[1] for s in spans) - min(s[0] for s in spans))
                self.physical_nvme_bytes_read += sum(s[2] for s in spans)
                ready = self._upload([(gpu, rows[j]) for j, (_, gpu, _) in enumerate(batch)], bank)
        return ready

    def _collect(self):
        while self._pending and self._pending[0][1].query():
            start, ready = self._pending.popleft()
            self.h2d_ms += start.elapsed_time(ready)

    def forward(self, layer, hidden_states, top_k_index, top_k_weights):
        self._check_stream()
        if not self._ready:
            raise RuntimeError("Call begin_session before inference")
        torch = self._torch
        x = hidden_states.reshape(-1, self.store.hidden)
        ids, order = top_k_index.reshape(len(x), 8).sort(dim=1)
        weights = top_k_weights.reshape_as(ids).gather(1, order)
        active = ids.cpu()
        if len(x) == 1:
            active, inverse = active[0], None
        else:
            active, inverse = torch.unique(active, sorted=True, return_inverse=True)
        keys = (active + layer * self.store.experts).tolist()
        self._collect()
        try:
            slots, swaps, fills = self.cache.resolve(keys)
            ready = self._stage(swaps, fills)
            index = torch.tensor(slots, dtype=torch.int32, device="cpu")
            if inverse is not None:
                index = index[inverse]
            index = index.to(self.device, non_blocking=True)
            if ready is not None:
                self.stream.wait_event(ready)
            return self._fused(x, index, weights, *self.fields).view_as(hidden_states)
        except BaseException:
            # Slot metadata commits before DMA. Never serve a partially loaded hit.
            self._failed = True
            raise

    def flush(self):
        self.stream.synchronize()
        self.copy_stream.synchronize()
        self._collect()

    def metrics(self):
        self._check_stream()
        if not self._ready:
            raise RuntimeError("No active session")
        self.flush()
        c = self.cache
        uploads = c.l2_ram_hits + c.l3_nvme_reads
        victims = uploads - (c.l1.used - self._initial_l1) if c.l2.capacity else 0
        if (self.physical_nvme_bytes_read != c.l3_nvme_reads * ROW_BYTES
                or self.h2d_bytes != uploads * ROW_BYTES or self.d2h_bytes != victims * ROW_BYTES
                or self.store.rows or self._pending or len(self.ram) != c.l2.capacity
                or self.slots.nbytes != L1_SLOTS * ROW_BYTES):
            raise RuntimeError("Transfer accounting or cache residency mismatch")
        return dict(l1_hits=c.l1_hits, l2_ram_hits=c.l2_ram_hits, l3_nvme_reads=c.l3_nvme_reads,
                    physical_nvme_bytes_read=self.physical_nvme_bytes_read,
                    h2d_bytes=self.h2d_bytes, d2h_bytes=self.d2h_bytes,
                    nvme_ms=self.nvme_ms, h2d_ms=self.h2d_ms,
                    l1_used=c.l1.used, l2_used=c.l2.used, l2_ram_mib=len(self.ram) * ROW_BYTES / MIB,
                    peak_vram_mb=self._torch.cuda.max_memory_allocated(self.device) / MIB)

    def close(self):
        if self.slots is None:
            return
        self._ready = False
        try:
            self.flush()
        finally:
            self._resources.close()
            self.fields = self.slots = self.ram = self.banks = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
