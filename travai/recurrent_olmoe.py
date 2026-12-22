"""Local, weight-tied OLMoE recurrence over a single direct-I/O expert pool.

Construct after Phase 12 extraction and release of the host store. The caller
owns the pool, including begin_session() and close(), through backward.
Inputs are unpadded. A model and pool have one owner on one compute stream.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .fast_olmoe import _Experts, _LegacyBlock
from .nvme_direct import DirectNVMeExpertPool
from .sleep_consolidation import LoRALinear


RECURRENT_LAYERS = range(4, 12)
LOGICAL_LAYERS = tuple(
    (i, r) for i in range(16) for r in range(2 if i in RECURRENT_LAYERS else 1)
)


class RecurrentGate(nn.Module):
    """One scalar per token. Only R2 uses the two learned input offsets."""

    def __init__(self, d_model: int, *, device=None):
        super().__init__()
        self.proj = nn.Linear(d_model, 1, bias=False, device=device, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, std=0.01 / d_model**0.5)
        self.bias = nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32))
        self.loop_emb = nn.Parameter(torch.zeros(2, d_model, device=device, dtype=torch.float32))

    def forward(self, h: Tensor) -> Tensor:
        return torch.tanh(self.proj(h.to(self.proj.weight.dtype)) + self.bias)


class LogicalLayerKVCache:
    """KV histories in [batch, heads, time, width] layout.

    An integer denotes a position in LOGICAL_LAYERS, including in R1 mode.
    Tuple keys always use the original physical layer number.
    """

    def __init__(self):
        self.entries: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        self.mode: tuple[bool, bool] | None = None

    @staticmethod
    def _key(idx):
        if isinstance(idx, int) and 0 <= idx < len(LOGICAL_LAYERS):
            return LOGICAL_LAYERS[idx]
        if idx not in LOGICAL_LAYERS:
            raise IndexError(f"Invalid logical layer {idx}")
        return idx

    def update(self, key: Tensor, value: Tensor, logical_idx) -> tuple[Tensor, Tensor]:
        idx = self._key(logical_idx)
        if key.ndim != 4 or key.shape != value.shape or key.device != value.device:
            raise ValueError("Expected matching OLMoE key and value tensors")
        if idx in self.entries:
            old_k, old_v = self.entries[idx]
            key = torch.cat((old_k, key), dim=-2)
            value = torch.cat((old_v, value), dim=-2)
        self.entries[idx] = key, value
        return key, value

    def get_seq_length(self, logical_idx=0) -> int:
        entry = self.entries.get(self._key(logical_idx))
        return 0 if entry is None else entry[0].size(-2)

    def crop(self, target_len: int) -> None:
        if target_len < 0:
            target_len = max(0, self.get_seq_length() + target_len)
        if target_len == 0:
            self.entries.clear()
            self.mode = None
            return
        for idx, (k, v) in self.entries.items():
            self.entries[idx] = k[..., :target_len, :], v[..., :target_len, :]


@dataclass
class _LoopCache:
    """Translate native attention's physical index without mutating layer_idx."""

    cache: LogicalLayerKVCache
    loop: int

    def update(self, key, value, layer_idx, *args, **kwargs):
        return self.cache.update(key, value, (layer_idx, self.loop))

    def get_seq_length(self, layer_idx=0):
        return self.cache.get_seq_length((layer_idx, self.loop))


class _AttentionLoRA(LoRALinear):
    enabled = True

    def forward(self, x):
        return super().forward(x) if self.enabled else self.base(x)


class _PagedDispatch:
    """Gradient-enabled counterpart of the inference-only pool.bind()."""

    def __init__(self, pool: DirectNVMeExpertPool):
        self.pool = pool
        self.store = pool.store
        self.last_ids = None

    def forward(self, layer, hidden_states, top_k_index, top_k_weights):
        self.last_ids = top_k_index.detach()
        args = layer, hidden_states, top_k_index, top_k_weights
        if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
            # Checkpoint *before* lookup. Save IDs, never slot numbers, packed
            # rows or expanded matrices. Backward can evict and reread freely.
            return checkpoint(self.pool.forward, *args, use_reentrant=False, preserve_rng_state=False)
        return self.pool.forward(*args)


@dataclass
class RecurrentOutput:
    logits: Tensor
    past_key_values: LogicalLayerKVCache | None
    gate_rms_magnitude: Tensor


class RecurrentOLMoE(nn.Module):
    """Consume a Phase 12 extracted OlmoeForCausalLM, adapting attention in place."""

    def __init__(self, model: nn.Module, pool: DirectNVMeExpertPool):
        super().__init__()
        self.model, self.config, self.pool = model, model.config, pool
        layers, cfg, store = model.model.layers, model.config, pool.store
        geometry = cfg.hidden_size, cfg.intermediate_size, cfg.num_experts
        if (len(layers) != 16 or cfg.hidden_act != "silu"
                or geometry != (store.hidden, store.intermediate, store.experts)
                or not store.experts <= pool.capacity <= 320 or pool.cache is None
                or store.rows or store.count != 16 * store.experts):
            raise ValueError("Expected an extracted 16-layer OLMoE and bounded disk-only pool")
        if any(getattr(layer.mlp, "layout", None) not in ("fused", "module_list") for layer in layers):
            raise ValueError("Extract and release the original expert banks before wrapping")
        device = model.model.embed_tokens.weight.device
        model.requires_grad_(False)
        self.gates = nn.ModuleDict({
            str(i): RecurrentGate(cfg.hidden_size, device=device) for i in RECURRENT_LAYERS
        })
        self._dispatch = _PagedDispatch(pool)
        self._adapters = []
        for i, layer in enumerate(layers):
            mlp = layer.mlp
            if mlp.layout == "fused":
                mlp.block.experts = _Experts(self._dispatch, i)
                layer.mlp = mlp.block
            else:
                layer.mlp = _LegacyBlock(self._dispatch, i, mlp.gate, cfg)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                adapter = _AttentionLoRA(getattr(layer.self_attn, name), rank=16, alpha=32)
                setattr(layer.self_attn, name, adapter)
                self._adapters.append(adapter)
        params = inspect.signature(layers[0].forward).parameters
        self._cache_kw = next((k for k in ("cache", "past_key_values", "past_key_value")
                               if k in params), "past_key_values")
        self._cache_position = "cache_position" in params
        self.register_buffer("_overlap", torch.zeros(2, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("_gate_sq", torch.zeros((), device=device), persistent=False)
        self.reset_metrics()
        self.eval()

    def reset_metrics(self):
        self._overlap.zero_()
        self._gate_sq.zero_()
        self._gate_count = 0

    @property
    def r1_r2_overlap_rate(self) -> float:
        """Share of distinct loop-2 layer demands also selected in loop 1."""
        shared, total = self._overlap.tolist()
        return shared / max(1, total)

    @property
    def gate_rms_magnitude(self) -> float:
        return (self._gate_sq.item() / max(1, self._gate_count)) ** 0.5

    def adapter_state_dict(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters() if p.requires_grad}

    def _record_overlap(self, first: Tensor, second: Tensor):
        # Each prefill resolves a given expert only once for the whole chunk.
        active = first.new_zeros((2, self.config.num_experts), dtype=torch.bool)
        active.scatter_(1, torch.stack((first.flatten(), second.flatten())).long(), True)
        self._overlap.add_(torch.stack(((active[0] & active[1]).sum(), active[1].sum())))

    def forward(
        self, input_ids: Tensor, *, use_second_loop: bool = True, lora_enabled: bool = True,
        past_key_values: LogicalLayerKVCache | None = None, use_cache: bool = False,
        logits_to_keep: int = 0,
    ) -> RecurrentOutput:
        if input_ids.ndim != 2 or not input_ids.numel() or logits_to_keep < 0:
            raise ValueError("Expected nonempty [batch, time] IDs and nonnegative logits_to_keep")
        self.pool._check_stream()
        cache = past_key_values
        if use_cache and cache is None:
            cache = LogicalLayerKVCache()
        prefix = cache.get_seq_length() if cache is not None else 0
        if cache is not None:
            mode = use_second_loop, lora_enabled
            if cache.mode is not None and cache.mode != mode:
                raise ValueError("Clear the KV cache before switching recurrence or adapters")
        backbone = self.model.model
        h = backbone.embed_tokens(input_ids)
        length = h.size(1)
        pos = torch.arange(prefix, prefix + length, device=h.device)
        mask = h.new_full((length, prefix + length), torch.finfo(h.dtype).min).triu(prefix + 1)
        kwargs = dict(attention_mask=mask[None, None], position_ids=pos[None],
                      position_embeddings=backbone.rotary_emb(h, pos[None]), use_cache=cache is not None)
        if self._cache_position:
            kwargs["cache_position"] = pos
        views = [None, None] if cache is None else [_LoopCache(cache, r) for r in (0, 1)]

        def run_layer(layer, x, loop):
            kwargs[self._cache_kw] = views[loop]
            result = layer(x, **kwargs)
            return result[0] if isinstance(result, tuple) else result

        gate_squares = []
        if not lora_enabled:
            for adapter in self._adapters:
                adapter.enabled = False
        try:
            for i, layer in enumerate(backbone.layers):
                if not use_second_loop or i not in RECURRENT_LAYERS:
                    h = run_layer(layer, h, 0)
                    continue
                gate = self.gates[str(i)]
                emb = gate.loop_emb.to(h.dtype)
                h = run_layer(layer, h + emb[0], 0)
                first = self._dispatch.last_ids
                conditioned = h + emb[1]
                g = gate(conditioned)
                proposal = run_layer(layer, conditioned, 1)
                h = h + (g * (proposal - h)).to(h.dtype)
                gate_squares.append(g.float().square().sum())
                self._record_overlap(first, self._dispatch.last_ids)
            logits = self.model.lm_head(backbone.norm(h[:, -logits_to_keep:]))
            if cache is not None:
                cache.mode = mode
        except BaseException:
            if cache is not None:
                cache.crop(prefix)
            raise
        finally:
            self._dispatch.last_ids = None
            if not lora_enabled:
                for adapter in self._adapters:
                    adapter.enabled = True
        rms = h.new_zeros((), dtype=torch.float32)
        if gate_squares:
            squares = torch.stack(gate_squares).sum()
            count = input_ids.numel() * len(gate_squares)
            self._gate_sq.add_(squares.detach())
            self._gate_count += count
            rms = (squares / count + 1e-12).sqrt()
        return RecurrentOutput(logits, cache, rms)
