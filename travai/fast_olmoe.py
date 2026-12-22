"""Batched OLMoE inference over a Phase 12B RAM checkpoint.

Use FastOLMoE as a context manager around an extracted, device-resident
backbone. The checkpoint stays on the host. One caller owns the engine and
uses the same compute stream throughout its lifetime.
"""
from __future__ import annotations

import inspect
import warnings
from collections import Counter, OrderedDict
from itertools import filterfalse, repeat
from operator import itemgetter
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .int4_expert_store import GROUP_SIZE, Int4ExpertStore

ALL_VRAM = "all_vram_int4"
TIERED = "ram_tiered_int4_o1"
SLEEP = "travai_sleep_o1"


def dequant_int4_batch(packed: Tensor, scales: Tensor,
                       dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Expand [..., columns/2] low-nibble-first, matching Phase 12B FP16 scaling."""
    if (packed.dtype != torch.uint8 or scales.dtype != torch.float16
            or packed.shape[:-1] != scales.shape[:-1] or not scales.numel()
            or packed.size(-1) != scales.size(-1) * (GROUP_SIZE // 2)):
        raise ValueError("Invalid grouped INT4 weights or scales")
    pairs = torch.stack((packed & 15, packed >> 4), dim=-1)
    signed = pairs.view(torch.int8).sub_(8).view(*scales.shape, GROUP_SIZE)
    return (signed * scales.unsqueeze(-1)).flatten(-2).to(dtype)


def _project(rows: Tensor, x: Tensor, intermediate: int) -> Tensor:
    """One fused expansion and two batched products. x is [experts, tokens, H]."""
    n, _, h = x.shape
    cut = 2 * intermediate * h
    q, s = rows.split((3 * cut // 4, rows.size(1) - 3 * cut // 4), dim=1)
    weights = dequant_int4_batch(q, s.view(torch.float16), x.dtype)
    gu = weights[:, :cut].view(n, 2 * intermediate, h)
    down = weights[:, cut:].view(n, h, intermediate)
    gate, up = torch.bmm(x, gu.transpose(1, 2)).chunk(2, dim=-1)
    return torch.bmm(F.silu(gate) * up, down.transpose(1, 2))


def _combine(y: Tensor, weights: Tensor) -> Tensor:
    # Phase 12B index_add_ rounds after EACH expert in ascending ID order.
    # sum(dim=1) promotes the accumulator and can change downstream routes.
    terms = (y * weights.unsqueeze(-1)).to(y.dtype)
    if terms.size(1) == 8:
        a, b, c, d, e, f, g, h = terms.unbind(1)
        return a + b + c + d + e + f + g + h
    return sum(terms.unbind(1))


class SlotCache:
    """Two ordered queues. Only the boundary operation ranks the history.

    A demand is a batch of distinct global keys. Hits are detached before
    popping victims, so even a full-capacity batch cannot evict itself.
    Cold LRU is exhausted before hot LRU. The latter is only needed for
    batches larger than the unprotected region of a small cache.
    """

    def __init__(self, capacity: int, policy: str):
        if capacity < 1 or policy not in ("lru", SLEEP):
            raise ValueError("Invalid capacity or cache policy")
        self.capacity, self.policy = capacity, policy
        self.cold: OrderedDict[int, int] = OrderedDict()
        self.hot: OrderedDict[int, int] = OrderedDict()
        self.pinned: set[int] = set()
        self.used = 0
        self.trace: Counter[int] = Counter()
        self.affinity: dict[str, dict[int, float]] = {}
        self.domain = None
        self.hits = self.misses = 0

    def _allocate(self, count: int) -> list[int]:
        free = min(count, self.capacity - self.used)
        slots = list(range(self.used, self.used + free))
        self.used += free
        # OrderedDict.popitem(False) is O(1). Dispatch the batch via builtins.
        cold = min(count - free, len(self.cold))
        slots.extend(map(itemgetter(1), map(self.cold.popitem, repeat(False, cold))))
        slots.extend(map(itemgetter(1), map(self.hot.popitem, repeat(False, count - free - cold))))
        return slots

    def resolve(self, keys: list[int]) -> tuple[list[int], list[int], list[int]]:
        """Return slots in demand order, missing keys, and their destinations."""
        if len(keys) > self.capacity or len(set(keys)) != len(keys):
            raise ValueError("Demand must be unique and fit in the slot pool")
        if self.policy == SLEEP:
            self.trace.update(keys)
        warm = list(filter(self.hot.__contains__, keys)) if self.hot else []
        normal = list(filter(self.cold.__contains__, keys))
        active = dict(zip(normal, map(self.cold.pop, normal)))
        active.update(zip(warm, map(self.hot.pop, warm)))
        self.hits += len(active)
        missing = list(filterfalse(active.__contains__, keys))
        self.misses += len(missing)
        dest = self._allocate(len(missing)) if missing else []
        active.update(zip(missing, dest))
        slots = list(map(active.__getitem__, keys))
        if self.pinned:
            warm = list(filter(self.pinned.__contains__, keys))
            normal = list(filterfalse(self.pinned.__contains__, keys))
            self.hot.update(zip(warm, map(active.__getitem__, warm)))
            self.cold.update(zip(normal, map(active.__getitem__, normal)))
        else:
            self.cold.update(zip(keys, slots))
        return slots, missing, dest

    def _learn(self, domain, counts):
        total = sum(counts.values())
        if total:
            for name in ("*", domain):
                old = self.affinity.get(name, {})
                self.affinity[name] = {
                    k: 0.6 * old.get(k, 0.0) + 0.4 * counts.get(k, 0) / total
                    for k in old.keys() | counts.keys()
                }

    def begin_session(self, domain: str, history=(), warm_limit: int = 32):
        """Learn only completed visits. Reserve a quarter for unprofiled demand."""
        if warm_limit < 0:
            raise ValueError("Negative warm limit")
        if self.policy == SLEEP:
            for name, counts in history:
                self._learn(name, counts)
            if self.domain is not None:
                self._learn(self.domain, self.trace)
        self.domain, self.trace = domain, Counter()
        self.hits = self.misses = 0
        if not self.affinity:
            return [], []
        common = self.affinity["*"]
        local = self.affinity.get(domain, {})
        ranked = sorted(common, key=lambda k: (-common[k] - 3 * local.get(k, 0), k))
        target = ranked[:self.capacity]
        self.pinned = set(target[:3 * self.capacity // 4])
        self.cold.update(self.hot)
        self.hot.clear()
        # Preserve every resident top-C key during the bounded installation.
        keep = {k: self.cold.pop(k) for k in target if k in self.cold}
        load = [k for k in target if k not in keep][:warm_limit]
        dest = self._allocate(len(load))
        keep.update(zip(load, dest))
        for key in reversed(target):
            if key in keep:
                (self.hot if key in self.pinned else self.cold)[key] = keep[key]
        return load, dest


class ExpertPool:
    """Layer-major packed slots with one index_select for all four fields.

    Each contiguous slot holds both projections followed by both scale
    matrices. Typed views have a shared slot stride and contiguous matrices.
    This keeps each miss to one DMA and avoids four separate GPU gathers.
    """

    def __init__(self, store: Int4ExpertStore, device, *, mode=ALL_VRAM,
                 capacity=None, policy="lru", use_compile=False):
        if mode not in (ALL_VRAM, TIERED) or policy not in ("lru", SLEEP):
            raise ValueError("Invalid FastOLMoE mode or policy")
        if not store.count or len(store.rows) != store.count or store.count % store.experts:
            raise ValueError("Expected full layers of Phase 12B INT4 experts in RAM")
        if capacity is None:
            capacity = store.count if mode == ALL_VRAM else min(384, store.count)
        if not 1 <= capacity <= store.count or (mode == ALL_VRAM and capacity != store.count):
            raise ValueError("Capacity disagrees with mode or checkpoint")
        self.store, self.capacity, self.mode = store, capacity, mode
        self.cache = None if mode == ALL_VRAM else SlotCache(capacity, policy)
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.slots = torch.empty((capacity, store.row_bytes), dtype=torch.uint8, device=device)
        h, d = store.hidden, store.intermediate
        q, s = self.slots.split((store.packed_bytes, store.row_bytes - store.packed_bytes), dim=1)
        s = s.view(torch.float16)
        self.gate_up_q = q[:, :h*d].view(capacity, 2*d, h//2)
        self.down_q = q[:, h*d:].view(capacity, h, d//2)
        self.gate_up_s = s[:, :2*h*d//GROUP_SIZE].view(capacity, 2*d, h//GROUP_SIZE)
        self.down_s = s[:, 2*h*d//GROUP_SIZE:].view(capacity, h, d//GROUP_SIZE)
        self.chunk = min(8, capacity)
        self.cursor = 0
        self.sleep_ms = self.warm_loads = 0
        if self.cuda:
            self.ring = torch.empty((2, self.chunk, store.row_bytes), dtype=torch.uint8,
                                    pin_memory=True)
            self.indices = torch.empty((2, self.chunk), dtype=torch.long, pin_memory=True)
            self.events = [torch.cuda.Event(), torch.cuda.Event()]
            self.copy_stream = torch.cuda.Stream(device=device)
            self.staging = torch.empty_like(self.ring[0], device=device)
            self.dest = torch.empty_like(self.indices[0], device=device)
        if self.cache is None:
            self._load(range(capacity), range(capacity))
            self.flush()
        self.compiled = None
        if use_compile:
            try:
                self.compiled = torch.compile(_project, fullgraph=True)
            except Exception as exc:
                self._fallback(exc)

    def _fallback(self, exc):
        self.compiled = None
        warnings.warn(f"FastOLMoE using eager bmm after compile failure: {exc}", RuntimeWarning)

    def _load(self, keys, slots):
        if not keys:
            return
        if self.cuda:
            compute = torch.cuda.current_stream(self.device)
            # Finish earlier readers before recycling any slot. All writes
            # and scratch reuse are serialized on the transfer stream.
            self.copy_stream.wait_stream(compute)
        for start in range(0, len(keys), self.chunk):
            span = slice(start, start + self.chunk)
            batch = tuple(map(self.store.rows.__getitem__, keys[span]))
            ids = torch.tensor(slots[span], dtype=torch.long)
            if not self.cuda:
                self.slots.index_copy_(0, ids, torch.stack(batch))
                continue
            i, n = self.cursor, len(batch)
            self.cursor = 1 - i
            self.events[i].synchronize()  # Host must not refill a DMA source early.
            host = self.ring[i, :n]
            torch.stack(batch, out=host)
            self.indices[i, :n].copy_(ids)
            with torch.cuda.stream(self.copy_stream):
                data = self.staging[:n].copy_(host, non_blocking=True)
                dest = self.dest[:n].copy_(self.indices[i, :n], non_blocking=True)
                self.events[i].record(self.copy_stream)
                self.slots.index_copy_(0, dest, data)
        if self.cuda:
            compute.wait_stream(self.copy_stream)

    def flush(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def begin_session(self, domain: str, history=(), warm_limit: int = 32):
        if self.cache is None:
            return
        start = perf_counter()
        keys, dest = self.cache.begin_session(domain, history, warm_limit)
        self._load(keys, dest)
        if keys:
            self.flush()
        self.sleep_ms = (perf_counter() - start) * 1000 if self.cache.policy == SLEEP else 0
        self.warm_loads = len(keys)

    def _resolve(self, offset, ids):
        """GPU-only direct addressing when resident. One host route read otherwise."""
        experts = self.store.experts
        if self.cache is None:
            layer = self.slots.narrow(0, offset, experts)
            if ids.size(0) == 1:
                return layer.index_select(0, ids[0]), None
            if ids.numel() < experts:
                return layer.index_select(0, ids.flatten()), None
            # Long prefill uses each weight once, independent of sequence length.
            return layer, ids

        cpu = ids.cpu()
        inverse = None
        if len(cpu) == 1:
            active = cpu[0]
        else:
            active, inverse = torch.unique(cpu, sorted=True, return_inverse=True)
        keys = (active + offset).tolist()
        slots, missing, dest = self.cache.resolve(keys)
        self._load(missing, dest)
        index = torch.tensor(slots, dtype=torch.long).to(self.device, non_blocking=True)
        if inverse is not None:
            inverse = inverse.to(self.device, non_blocking=True)
        return self.slots.index_select(0, index), inverse

    def forward(self, layer: int, hidden_states: Tensor, top_k_index: Tensor,
                top_k_weights: Tensor) -> Tensor:
        x = hidden_states.reshape(-1, self.store.hidden)
        ids, order = top_k_index.reshape(len(x), -1).sort(dim=-1)
        weights = top_k_weights.reshape_as(ids).gather(1, order)
        rows, routes = self._resolve(layer * self.store.experts, ids)
        if routes is None:
            # T=1 uses a broadcast view, short verification can use T*K rows.
            inputs = x[:, None, :].expand(-1, ids.size(1), -1).reshape(len(rows), 1, -1)
        else:
            inputs = x.expand(len(rows), -1, -1)
        if self.compiled is not None:
            try:
                y = self.compiled(rows, inputs, self.store.intermediate)
            except Exception as exc:  # Inductor may only fail on first invocation.
                self._fallback(exc)
        if self.compiled is None:
            y = _project(rows, inputs, self.store.intermediate)
        if routes is None:
            y = y.view(*ids.shape, -1)
        else:
            y = y.transpose(0, 1).gather(1, routes[..., None].expand(-1, -1, x.size(1)))
        return _combine(y, weights).view_as(hidden_states)


class _Experts(nn.Module):
    def __init__(self, pool, layer):
        super().__init__()
        self.pool, self.layer = pool, layer
        self.num_experts = pool.store.experts

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return self.pool.forward(self.layer, hidden_states, top_k_index, top_k_weights)


class _LegacyBlock(_Experts):
    def __init__(self, pool, layer, gate, config):
        super().__init__(pool, layer)
        self.gate = gate
        self.k = config.num_experts_per_tok
        self.normalize = config.norm_topk_prob

    def forward(self, hidden_states):
        logits = self.gate(hidden_states.flatten(0, 1))
        weights, ids = logits.float().softmax(-1).topk(self.k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(-1, keepdim=True)
        return super().forward(hidden_states, ids, weights.to(hidden_states.dtype)), logits


class FastOLMoE(nn.Module):
    """Temporarily accelerate an extracted Phase 12B model on its current device.

    The normal call returns the original causal LM output. With
    return_last_hidden=True it returns (output, final_normalized_hidden)
    for all input positions, even when logits_to_keep=1.
    """

    def __init__(self, model: nn.Module, store: Int4ExpertStore, *, mode=ALL_VRAM,
                 capacity=None, policy="lru", use_compile=False):
        super().__init__()
        self.model = model
        self.config = cfg = model.config
        layers = model.model.layers
        if ((cfg.hidden_size, cfg.intermediate_size, cfg.num_experts) !=
                (store.hidden, store.intermediate, store.experts)
                or len(layers) * store.experts != store.count
                or getattr(cfg, "hidden_act", "silu") != "silu"):
            raise ValueError("Incompatible OLMoE checkpoint")
        params = inspect.signature(model.forward).parameters
        self.keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
        self.cache_kw = "cache" if "cache" in params else "past_key_values"
        self.pool = ExpertPool(store, next(model.parameters()).device, mode=mode,
                               capacity=capacity, policy=policy, use_compile=use_compile)
        self._saved = []
        try:
            for i, layer in enumerate(layers):
                mlp = layer.mlp
                if mlp.layout == "fused":
                    parent, attr, replacement = mlp.block, "experts", _Experts(self.pool, i)
                elif mlp.layout == "module_list":
                    parent, attr = layer, "mlp"
                    replacement = _LegacyBlock(self.pool, i, mlp.gate, cfg)
                else:
                    raise ValueError("Extract the OLMoE experts before binding")
                self._saved.append((parent, attr, getattr(parent, attr)))
                setattr(parent, attr, replacement)
            self.eval()
        except BaseException:
            self.close()
            raise

    @torch.inference_mode()
    def forward(self, input_ids=None, *, past_key_values=None, logits_to_keep=0,
                return_last_hidden: bool = False, **kwargs):
        if self.pool is None:
            raise RuntimeError("FastOLMoE is closed")
        if past_key_values is not None:
            kwargs[self.cache_kw] = past_key_values
        if self.keep_kw:
            kwargs[self.keep_kw] = logits_to_keep
        if not return_last_hidden:
            return self.model(input_ids=input_ids, **kwargs)
        captured = []
        handle = self.model.model.norm.register_forward_hook(
            lambda module, args, result: captured.append(result))
        try:
            output = self.model(input_ids=input_ids, **kwargs)
            return output, captured[0]
        finally:
            handle.remove()

    def close(self):
        try:
            if self.pool is not None:
                self.pool.flush()
        finally:
            for parent, attr, original in reversed(self._saved):
                setattr(parent, attr, original)
            self._saved.clear()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
