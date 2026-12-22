"""Frozen OLMoE inference with resident INT8 experts and a static FP16 Sleep cache.

Conversion consumes an extracted Phase 12 backbone. The caller can release the
BF16 store immediately afterwards. Use one inference stream and change the cache
only between requests.
"""
from __future__ import annotations

import inspect

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .fast_olmoe import _combine
from .pretrained_moe import TieredPretrainedExpertStore, extract_experts


def quantize_int8(weights: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric quantization along the input axis, one scale per output row."""
    x = weights.float()
    scale = x.abs().amax(-1, keepdim=True).div_(127)
    # Zero rows map to zero. Keep even subnormal nonzero scales representable.
    scale.clamp_min_(2.0 ** -24)
    q = (x / scale).round_().clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), scale.half().contiguous()


def _weights(q: Tensor, scale: Tensor, cached: Tensor, misses: Tensor, hits: Tensor) -> Tensor:
    """Assemble misses then hits directly into one contiguous BMM operand."""
    m, n = misses.numel(), hits.numel()
    if not m:
        return cached.index_select(0, hits)
    out = cached.new_empty((m + n, *q.shape[1:]))
    # Mixed INT8 * FP16 promotes to FP16 without a full-sized cast temporary.
    torch.mul(q.index_select(0, misses), scale.index_select(0, misses), out=out[:m])
    if n:
        torch.index_select(cached, 0, hits, out=out[m:])
    return out


class TurboExperts(nn.Module):
    """One layer's two projections. Activation rows are flattened batch-major."""

    def __init__(self, rows: list[Tensor], hidden: int, intermediate: int, device):
        super().__init__()
        self.num_experts = e = len(rows)
        self.hidden = h = hidden
        d = intermediate
        for name, width, inputs in (("gu", 2*d, h), ("dn", h, d)):
            self.register_buffer(name + "_q", torch.empty(
                e, width, inputs, dtype=torch.int8, device=device))
            self.register_buffer(name + "_s", torch.empty(
                e, width, 1, dtype=torch.float16, device=device))
        # Keep the conversion working set bounded even for the final layer.
        for start in range(0, e, 4):
            span = slice(start, start + 4)
            raw = torch.stack(rows[span]).to(device)
            gu, dn = raw.split((2*d*h, h*d), dim=1)
            for source, q, s in ((gu, self.gu_q, self.gu_s), (dn, self.dn_q, self.dn_s)):
                quant, scale = quantize_int8(source.view_as(q[span]))
                q[span].copy_(quant)
                s[span].copy_(scale)
        self.register_buffer("l1_slot_map", torch.full((e,), -1, device=device, dtype=torch.int32))
        self.register_buffer("l1_gu_fp16", self.gu_s.new_empty((0, 2*d, h)))
        self.register_buffer("l1_dn_fp16", self.dn_s.new_empty((0, h, d)))
        self.register_buffer("frequency", torch.zeros(e, device=device, dtype=torch.long),
                             persistent=False)
        self.record = False
        self.trace_mask = None
        self.hits = self.misses = 0

    @torch.no_grad()
    def sleep(self, capacity: int) -> Tensor:
        """Install the most frequent experts, resolving frequency ties by ID."""
        if not 0 <= capacity <= self.num_experts:
            raise ValueError("L1 capacity must fit the layer")
        ids = self.frequency.argsort(descending=True, stable=True)[:capacity]
        empty = ids[:0]
        gu = _weights(self.gu_q, self.gu_s, self.l1_gu_fp16, ids, empty)
        dn = _weights(self.dn_q, self.dn_s, self.l1_dn_fp16, ids, empty)
        self.l1_gu_fp16, self.l1_dn_fp16 = gu, dn
        self.l1_slot_map.fill_(-1)
        self.l1_slot_map[ids] = torch.arange(capacity, device=ids.device, dtype=torch.int32)
        return ids

    def _partition(self, active: Tensor):
        if not len(self.l1_gu_fp16):
            return active, active[:0], None
        slots = self.l1_slot_map.index_select(0, active)
        # One variable-length selection for both partitions. Stable sorting
        # preserves the mask's order among equal (-1) slots. Only reorder the
        # small BMM outputs, never scatter multi-MiB weight matrices.
        misses = active[slots < 0]
        if len(misses) == len(active):
            return misses, slots[:0], None
        if not len(misses):
            return misses, slots, None
        ordered, permutation = slots.sort(stable=True)
        return misses, ordered[len(misses):], permutation

    @torch.no_grad()
    def forward(self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        x = hidden_states.reshape(-1, self.hidden)
        ids, order = top_k_index.reshape(len(x), -1).long().sort(dim=1)
        weights = top_k_weights.reshape_as(ids).gather(1, order)
        if self.record:
            counts = (torch.ones_like(ids) if self.trace_mask is None
                      else self.trace_mask.expand_as(ids))
            self.frequency.scatter_add_(0, ids.flatten(), counts.flatten())

        if len(x) == 1:  # Router top-k is already distinct.
            active, inverse = ids[0], None
        else:
            active, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        misses, hits, permutation = self._partition(active)
        self.hits += len(hits)
        self.misses += len(misses)
        inputs = x.expand(len(active), -1, -1)
        gu = _weights(self.gu_q, self.gu_s, self.l1_gu_fp16, misses, hits)
        gate, up = torch.bmm(inputs, gu.transpose(1, 2)).chunk(2, dim=-1)
        del gu
        down = _weights(self.dn_q, self.dn_s, self.l1_dn_fp16, misses, hits)
        y = torch.bmm(F.silu(gate) * up, down.transpose(1, 2))
        if permutation is not None:
            y = torch.empty_like(y).index_copy_(0, permutation, y)
        y = y.transpose(0, 1)
        if inverse is not None:
            y = y.gather(1, inverse[..., None].expand(-1, -1, self.hidden))
        return _combine(y, weights).view_as(hidden_states)


class _LegacyMLP(nn.Module):
    """Preserve the router and tuple convention of ModuleList OLMoE blocks."""

    def __init__(self, gate, experts, config):
        super().__init__()
        self.gate, self.experts = gate, experts
        self.k, self.normalize = config.num_experts_per_tok, config.norm_topk_prob

    def forward(self, hidden_states):
        logits = self.gate(hidden_states.flatten(0, 1))
        weights, ids = logits.float().softmax(-1).topk(self.k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(-1, keepdim=True)
        return self.experts(hidden_states, ids, weights.to(hidden_states.dtype)), logits


class TurboExpertPool:
    """Trace token routes during training, count unique weight loads during Wake."""

    def __init__(self, layers: list[TurboExperts]):
        self.layers = layers
        self.record = False
        self.c_l1_per_layer = 0

    def flush(self):
        device = self.layers[0].gu_q.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def trace(self, enabled: bool):
        self.record = enabled
        for layer in self.layers:
            if enabled:
                layer.frequency.zero_()
            layer.record, layer.trace_mask = enabled, None

    def sleep(self, c_l1_per_layer: int = 12) -> Tensor:
        self.trace(False)
        selected = torch.stack([layer.sleep(c_l1_per_layer) for layer in self.layers])
        self.c_l1_per_layer = c_l1_per_layer
        self.reset_stats()
        return selected

    def reset_stats(self):
        for layer in self.layers:
            layer.hits = layer.misses = 0

    def accesses(self) -> tuple[int, int]:
        return sum(l.hits for l in self.layers), sum(l.misses for l in self.layers)


class TurboOLMoE(nn.Module):
    """Convert a CPU HF OLMoE or a Phase 12 extracted backbone in place.

    Load the checkpoint with attn_implementation="sdpa". The optional BF16
    store remains caller-owned so it can also be used for reconstruction tests.
    Start with no L1 slots, then call pool.trace(True) and pool.sleep(12).
    """

    def __init__(self, model: nn.Module, store: TieredPretrainedExpertStore | None = None,
                 *, device=None, c_l1_per_layer: int = 0):
        super().__init__()
        self.model, self.config = model, model.config
        cfg = self.config
        layers = model.model.layers
        if device is None:
            device = next(model.parameters()).device
        if store is None:
            store = extract_experts(model)
        e = cfg.num_experts
        if ((cfg.hidden_size, cfg.intermediate_size, len(layers) * e) !=
                (store.hidden, store.intermediate, len(store.rows))
                or getattr(cfg, "hidden_act", "silu") != "silu"
                or not 0 <= c_l1_per_layer <= e):
            raise ValueError("Incompatible OLMoE expert store or capacity")
        model.eval().requires_grad_(False).to(device=device, dtype=torch.float16)
        resident = []
        for i, layer in enumerate(layers):
            block = layer.mlp
            experts = TurboExperts(store.rows[i*e:(i+1)*e], store.hidden, store.intermediate, device)
            if block.layout == "fused":
                block.block.experts = experts
                layer.mlp = block.block
            elif block.layout == "module_list":
                layer.mlp = _LegacyMLP(block.gate, experts, cfg)
            else:
                raise ValueError("Unsupported OLMoE expert layout")
            resident.append(experts)
        self.pool = TurboExpertPool(resident)
        if c_l1_per_layer:
            self.pool.sleep(c_l1_per_layer)
        params = inspect.signature(model.forward).parameters
        self.keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
        self.cache_kw = "cache" if "cache" in params else "past_key_values"
        self.eval()

    @torch.inference_mode()
    def forward(self, input_ids=None, *, past_key_values=None, logits_to_keep=0,
                return_last_hidden: bool = False, **kwargs):
        if self.pool.record:
            mask = kwargs.get("attention_mask")
            # Batched training trajectories use left padding and a growing KV mask.
            valid = None if mask is None else mask[:, -input_ids.size(1):].reshape(-1, 1).long()
            for layer in self.pool.layers:
                layer.trace_mask = valid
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
