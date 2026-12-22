"""Frozen OLMoE expert paging and batch-one greedy decoding.

The store is deliberately not an nn.Module. Moving the backbone cannot move
host weights. A store is for one sequential inference stream, with a slot
valid until the next fetch (consumers and copies use the same CUDA stream).
"""
from __future__ import annotations

import inspect
import os
from bisect import bisect_left
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _bytes(row: Tensor) -> memoryview:
    # numpy cannot represent bf16 directly. The uint8 view shares storage.
    return memoryview(row.view(torch.uint8).numpy())


def _direct_reader(path: Path):
    """Windows FileIO with OS data caching disabled for aligned expert reads."""
    import _winapi
    import msvcrt

    file_share_read, file_flag_no_buffering = 1, 0x20000000
    handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, file_share_read,
                                0, _winapi.OPEN_EXISTING, file_flag_no_buffering, 0)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        _winapi.CloseHandle(handle)
        raise
    return os.fdopen(fd, "rb", buffering=0)


@dataclass
class Transfers:
    loads: int = 0
    h2d_bytes: int = 0
    h2d_ms: float = 0.0
    nvme_bytes: int = 0
    nvme_ms: float = 0.0


class TieredPretrainedExpertStore:
    """Global layer-major cache. One packed row = gate, up, down in C order."""

    def __init__(self, hidden: int, intermediate: int, dtype: torch.dtype):
        self.hidden, self.intermediate, self.dtype = hidden, intermediate, dtype
        self.width = 3 * hidden * intermediate
        self.row_bytes = self.width * dtype.itemsize
        self.rows: list[Tensor] = []
        self.count = 0
        self.file = None
        self.direct = False
        self.slots = None
        self.ring = None
        self.events = []
        self.device = torch.device("cpu")

    @property
    def tier(self) -> str:
        return "nvme_tiered" if self.file is not None else "ram_tiered"

    def append(self, *weights: Tensor) -> None:
        if self.file or self.slots is not None:
            raise RuntimeError("Cannot append to a live store")
        if any(w.device.type != "cpu" or w.dtype != self.dtype for w in weights):
            raise ValueError("Extract a homogeneous CPU checkpoint before moving to CUDA")
        self.rows.append(torch.cat([w.detach().reshape(-1) for w in weights]))
        self.count += 1

    def pack_nvme(self, path: Path, *, direct: bool = False) -> None:
        """Publish a freshly packed checkpoint atomically, then release RAM."""
        if self.file or len(self.rows) != self.count or not self.count:
            raise RuntimeError("No RAM checkpoint to pack")
        if direct and (os.name != "nt" or self.row_bytes % 4096):
            raise ValueError("Direct reads require Windows and 4 KiB aligned expert rows")
        self.release_cache()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            with temp_path.open("wb", buffering=0) as out:
                for row in self.rows:
                    if out.write(_bytes(row)) != self.row_bytes:
                        raise OSError("Short expert write")
                os.fsync(out.fileno())
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        self.file = _direct_reader(path) if direct else path.open("rb", buffering=0)
        self.direct = direct
        self.rows.clear()

    def configure(self, capacity: int, policy: str, device: torch.device | str) -> None:
        """Start a cold independent run, retaining the physical backing only."""
        if policy not in ("lru", "lfu", "travai_sleep_persistent"):
            raise ValueError(policy)
        if not 1 <= capacity <= self.count:
            raise ValueError("Invalid expert capacity")
        self.release_cache()
        self.capacity, self.policy = capacity, policy
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.slots = torch.empty((capacity, self.width), dtype=self.dtype, device=self.device)
        if self.cuda or self.file:
            # Align the first address as well as row sizes for unbuffered I/O.
            padding = 4096 // self.dtype.itemsize if self.direct else 0
            buf = torch.empty(16 * self.width + padding, dtype=self.dtype, pin_memory=self.cuda)
            offset = (-buf.data_ptr() % 4096) // self.dtype.itemsize if self.direct else 0
            self.ring = buf[offset:offset + 16 * self.width].view(16, self.width)
        self.cursor = 0
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(16)] if self.cuda else []
        self.pending: dict[int, Transfers] = {}
        self.resident: OrderedDict[int, int] = OrderedDict()
        self.freq: Counter[int] = Counter()
        self.protected: set[int] = set()
        self.affinity: dict[str, dict[int, float]] = {}
        self.last: dict[int, int] = {}
        self.stamps: list[int] = []
        self.clock = 0
        self.domain = None
        self._reset_metrics()

    def _reset_metrics(self) -> None:
        self.hits = self.misses = self.reuse_lt_c = 0
        self.trace: Counter[int] = Counter()
        self.wake_io, self.sleep_io = Transfers(), Transfers()
        self.sleep_ms = 0.0

    def _retire(self, index: int) -> None:
        # Do not let readinto or a host copy overwrite an in-flight DMA source.
        if index in self.pending:
            start, end = self.events[index]
            end.synchronize()
            self.pending.pop(index).h2d_ms += start.elapsed_time(end)

    def flush(self) -> None:
        for index in list(self.pending):
            self._retire(index)
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def release_cache(self) -> None:
        if self.slots is not None:
            self.flush()
            self.slots = self.ring = None
            self.events.clear()
            if self.cuda:
                torch.cuda.empty_cache()

    def close(self) -> None:
        self.release_cache()
        if self.file:
            self.file.close()
            self.file = None
        self.rows.clear()

    def _load(self, key: int, slot: int, io: Transfers) -> None:
        i = self.cursor
        self.cursor = (i + 1) % 16
        self._retire(i)
        if self.file:
            host = self.ring[i]
            buf = _bytes(host)
            start = perf_counter()
            self.file.seek(key * self.row_bytes)
            while buf:
                n = self.file.readinto(buf)
                if not n:
                    raise EOFError(f"Short read for expert {key}")
                io.nvme_bytes += n
                buf = buf[n:]
            io.nvme_ms += (perf_counter() - start) * 1000
        elif self.cuda:
            host = self.ring[i]
            host.copy_(self.rows[key])
        else:
            host = self.rows[key]
        dest = self.slots[slot]
        if self.cuda:
            stream = torch.cuda.current_stream(self.device)
            before, after = self.events[i]
            before.record(stream)
            dest.copy_(host, non_blocking=True)
            after.record(stream)
            self.pending[i] = io
            io.h2d_bytes += self.row_bytes
        else:
            dest.copy_(host)
        io.loads += 1

    def _victim(self) -> int:
        if self.policy == "lru":
            return next(iter(self.resident))
        # OrderedDict iteration gives LRU tie-breaking. A hot expert needs
        # two extra competing references to be displaced during Wake.
        if self.protected:
            return min(self.resident, key=lambda k: self.freq[k] + 2 * (k in self.protected))
        return min(self.resident, key=self.freq.__getitem__)

    def _insert(self, key: int, io: Transfers, victim: int | None = None) -> int:
        slot = len(self.resident)
        if slot == self.capacity:
            victim = self._victim() if victim is None else victim
            slot = self.resident[victim]
        # A short file read leaves the old slot intact. Commit only on success.
        self._load(key, slot, io)
        if victim is not None:
            del self.resident[victim]
        self.resident[key] = slot
        return slot

    def fetch(self, key: int) -> tuple[Tensor, Tensor]:
        if not 0 <= key < self.count:
            raise IndexError(key)
        if key in self.resident:
            self.hits += 1
            self.resident.move_to_end(key)
            slot = self.resident[key]
        else:
            slot = self._insert(key, self.wake_io)
            self.misses += 1
        # Sorted last occurrences hold exactly one timestamp per distinct
        # expert, globally across layers and sessions. Cold = infinite distance.
        if key in self.last:
            pos = bisect_left(self.stamps, self.last[key])
            distance = len(self.stamps) - pos - 1
            self.reuse_lt_c += int(distance < self.capacity)
            self.stamps.pop(pos)
        self.clock += 1
        self.stamps.append(self.clock)
        self.last[key] = self.clock
        self.trace[key] += 1
        self.freq[key] += 1
        row = self.slots[slot]
        cut = 2 * self.hidden * self.intermediate
        return row[:cut].view(-1, self.hidden), row[cut:].view(self.hidden, -1)

    def learn(self, domain: str, trace: Counter[int]) -> None:
        """Update global and domain EMA from a completed session only."""
        total = sum(trace.values())
        if total:
            for name in ("*", domain):
                old = self.affinity.get(name, {})
                self.affinity[name] = {
                    k: 0.6 * old.get(k, 0.0) + 0.4 * trace[k] / total
                    for k in old.keys() | trace.keys()
                }

    def begin_session(self, domain: str, history=()) -> None:
        """Retain residency. Optional history seeds a cold S4-only replay."""
        self.flush()
        previous, previous_domain = self.trace, self.domain
        self._reset_metrics()
        self.domain = domain
        if self.policy != "travai_sleep_persistent":
            return
        start = perf_counter()
        for name, counts in history:
            self.learn(name, counts)
        if previous_domain is not None:
            self.learn(previous_domain, previous)
        global_scores = self.affinity.get("*", {})
        local = self.affinity.get(domain, {})
        ranked = sorted(global_scores, key=lambda k: (-global_scores[k] - 3 * local.get(k, 0), k))
        target = ranked[:self.capacity]
        self.protected = set(target)
        victims = iter([k for k in self.resident if k not in self.protected])
        self.freq.clear()
        for key in target:
            if key not in self.resident:
                victim = next(victims) if len(self.resident) == self.capacity else None
                self._insert(key, self.sleep_io, victim)
        self.flush()
        self.sleep_ms = (perf_counter() - start) * 1000


class _PagedMLP(nn.Module):
    """Legacy ModuleList blocks retain their native routing and accumulation."""

    def __init__(self, store, key, act):
        super().__init__()
        self.store, self.key, self.act = store, key, act

    def forward(self, x):
        if not x.numel():
            return x
        gu, down = self.store.fetch(self.key)
        gate, up = gu.chunk(2)
        return F.linear(self.act(F.linear(x, gate)) * F.linear(x, up), down)


class _PagedFused(nn.Module):
    """Match OLMoE eager expert order, top-k rank order and dtype conversions."""

    def __init__(self, store, offset, count, act):
        super().__init__()
        self.store, self.offset, self.num_experts, self.act = store, offset, count, act

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        # One routing sync per layer. Flatten rank-major to reproduce
        # where(one_hot(indices).permute(2, 1, 0)[expert]).
        flat = top_k_index.T.reshape(-1)
        order = flat.argsort(stable=True)
        counts = flat.int().cpu().bincount(minlength=self.num_experts).tolist()
        if len(counts) > self.num_experts + 1:
            raise IndexError("Invalid OLMoE expert index")
        tokens = order % hidden_states.size(0)
        weights = top_k_weights.T.reshape(-1)[order, None]
        start = 0
        for expert, n in enumerate(counts[:self.num_experts]):
            if not n:
                continue
            span = slice(start, start + n)
            idx = tokens[span]
            gu, down = self.store.fetch(self.offset + expert)
            gate, up = F.linear(hidden_states[idx], gu).chunk(2, dim=-1)
            y = F.linear(self.act(gate) * up, down) * weights[span]
            out.index_add_(0, idx, y.to(out.dtype))
            start += n
        return out


class TieredOlmoeSparseMoeBlock(nn.Module):
    """Delegate to the actual block, including its gate and return convention."""

    def __init__(self, block: nn.Module, store: TieredPretrainedExpertStore):
        super().__init__()
        experts = block.experts
        h, d = store.hidden, store.intermediate
        offset = store.count
        if isinstance(experts, nn.ModuleList):
            proxies = nn.ModuleList()
            for expert in experts:
                projs = (expert.gate_proj, expert.up_proj, expert.down_proj)
                if any(p.bias is not None for p in projs) or [tuple(p.weight.shape) for p in projs] != [
                    (d, h), (d, h), (h, d)
                ]:
                    raise ValueError("Expected bias-free OLMoE gate/up/down projections")
                proxies.append(_PagedMLP(store, store.count, getattr(expert, "act_fn", F.silu)))
                store.append(*(p.weight for p in projs))
            block.experts = proxies
            self.layout = "module_list"
        else:
            gu, down = experts.gate_up_proj, experts.down_proj
            if gu.ndim != 3 or gu.shape[1:] != (2 * d, h) or down.shape != (len(gu), h, d):
                raise ValueError(f"Unsupported fused expert shapes {gu.shape}, {down.shape}")
            for a, b in zip(gu, down):
                store.append(a, b)
            block.experts = _PagedFused(store, offset, len(gu), getattr(experts, "act_fn", F.silu))
            self.layout = "fused"
        self.block = block

    @property
    def gate(self):
        return self.block.gate

    def forward(self, hidden_states, *args, **kwargs):
        return self.block(hidden_states, *args, **kwargs)


def extract_experts(model: nn.Module) -> TieredPretrainedExpertStore:
    """Destructively replace the CPU model's experts, one layer at a time."""
    model.eval().requires_grad_(False)
    cfg = model.config
    layers = model.model.layers
    store = TieredPretrainedExpertStore(cfg.hidden_size, cfg.intermediate_size,
                                       layers[0].mlp.gate.weight.dtype)
    for layer in layers:
        before = store.count
        layer.mlp = TieredOlmoeSparseMoeBlock(layer.mlp, store)
        if store.count - before != cfg.num_experts:
            raise ValueError("Expert count disagrees with model config")
    model.eval()
    return store


def prompt_lookup(prefix: list[int], k: int) -> list[int]:
    """Copy up to k tokens after the longest, most recent repeated suffix."""
    if k <= 0:
        return []
    for width in range(min(8, len(prefix) - 1), 0, -1):
        suffix = prefix[-width:]
        for end in range(len(prefix) - 1, width - 1, -1):
            if prefix[end - width:end] == suffix:
                return prefix[end:end + k]
    return []


@dataclass
class Generation:
    ids: list[int]
    elapsed_ms: float
    ttft_ms: float
    itl_ms: list[float]
    proposed: int
    accepted: int
    rollbacks: int
    forward_calls: int


class GreedyDecoder:
    """Fixed token budget including any EOS tokens, for comparable workloads."""

    def __init__(self, model: nn.Module, cache_factory: Callable | None = None):
        self.model = model
        self.device = next(model.parameters()).device
        if cache_factory is None:
            from transformers import DynamicCache
            cache_factory = DynamicCache
        self.cache_factory = cache_factory
        params = inspect.signature(model.forward).parameters
        self.cache_kw = "cache" if "cache" in params else "past_key_values"
        self.keep_kw = next((s for s in ("logits_to_keep", "num_logits_to_keep") if s in params), None)

    @torch.inference_mode()
    def generate(self, prompt: list[int], tokens: int = 48, k: int = 0) -> Generation:
        if tokens < 1 or k < 0 or not prompt:
            raise ValueError("Need a prompt, positive token budget and nonnegative k")
        start = perf_counter()
        prefix = list(prompt)
        cache = self.cache_factory()
        kwargs = {self.cache_kw: cache, "use_cache": True, "return_dict": True}
        if self.keep_kw:
            kwargs[self.keep_kw] = 1
        ids = torch.tensor([prefix], device=self.device)
        first = self.model(input_ids=ids, **kwargs).logits[0, -1].argmax().item()
        if cache.get_seq_length() != len(prefix):
            raise RuntimeError("Model did not populate the supplied KV cache")
        prefix.append(first)
        last = perf_counter()
        ttft = (last - start) * 1000
        itl = []
        proposed = accepted = rollbacks = 0
        calls = 1
        limit = len(prompt) + tokens
        while len(prefix) < limit:
            # KV covers prefix[:-1]. Reserve one output for correction/bonus.
            draft = prompt_lookup(prefix, min(k, limit - len(prefix) - 1))
            proposed += len(draft)
            ids = torch.tensor([[prefix[-1], *draft]], device=self.device)
            if self.keep_kw:
                kwargs[self.keep_kw] = ids.size(1)
            predictions = self.model(input_ids=ids, **kwargs).logits[0].argmax(-1).tolist()
            calls += 1
            matched = 0
            while matched < len(draft) and predictions[matched] == draft[matched]:
                matched += 1
            accepted += matched
            if matched < len(draft):
                target_len = len(prefix) + matched
                to_remove = cache.get_seq_length() - target_len
                if to_remove > 0:
                    try:
                        cache.crop(-to_remove)
                    except ValueError:
                        cache.crop(target_len)
                rollbacks += 1
            prefix.extend(predictions[:matched + 1])
            if cache.get_seq_length() != len(prefix) - 1:
                raise RuntimeError("KV cache length disagrees with committed prefix")
            now = perf_counter()
            # Tokens returned by the same verification become visible together.
            itl.extend([(now - last) * 1000] + [0.0] * matched)
            last = now
        return Generation(prefix[len(prompt):], (last - start) * 1000, ttft, itl,
                          proposed, accepted, rollbacks, calls)
