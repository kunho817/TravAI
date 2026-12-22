"""Causal, weight-tied MoE transformer with resident or streamed experts."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig

if TYPE_CHECKING:
    from .storage_tier import NVMeExpertStore


KVCache = tuple[Tensor, Tensor]  # Each tensor is [batch, heads, time, head_dim].


@dataclass
class ModelOutput:
    """Caches follow execution order (loop, layer). Counts sum over loops.

    logits: [batch, time, vocab_size] for the input tokens only.
    kv_caches: one pair per block invocation, or None when use_cache=False.
    aux_loss: scalar FP32 load-balancing loss averaged over block invocations.
    routing_counts: [n_layers, num_experts] assignments in this call.
    """

    logits: Tensor
    kv_caches: list[KVCache] | None
    aux_loss: Tensor
    routing_counts: Tensor


def _dtype(config: ModelConfig) -> torch.dtype:
    if config.dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"Unsupported model dtype: {config.dtype}")
    return getattr(torch, config.dtype)


class TieredMoELayer(nn.Module):
    """Top-k routing with trainable resident experts or inference-only storage."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        if not 1 <= config.top_k <= config.num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.layer_idx = layer_idx
        self.top_k = config.top_k
        self.num_experts = config.num_experts
        self.mode = "vram_all"
        self.store: NVMeExpertStore | None = None

        dtype = _dtype(config)
        d, f = config.d_model, config.d_ff
        self.router = nn.Linear(d, self.num_experts, bias=False, dtype=dtype)
        self.w1 = nn.Parameter(torch.empty(self.num_experts, d, f, dtype=dtype))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, f, d, dtype=dtype))
        nn.init.normal_(self.w1, std=d**-0.5)
        nn.init.normal_(self.w2, std=f**-0.5)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self.mode == "nvme_tiered" and self.training and torch.is_grad_enabled():
            raise RuntimeError("Tiered experts are inference-only. Use set_vram_mode() to train.")
        flat = x.reshape(-1, x.size(-1))
        scores = self.router(flat).float()
        selected, indices = scores.topk(self.top_k, dim=-1)
        probs = scores.softmax(dim=-1)
        # A one-element softmax would block task gradients to the router.
        gates = probs.gather(1, indices) if self.top_k == 1 else selected.softmax(dim=-1)

        ids = indices.flatten()
        counts = ids.new_zeros(self.num_experts)
        counts.scatter_add_(0, ids, torch.ones_like(ids))
        load = counts.float() / ids.numel()
        aux_loss = self.num_experts * (probs.mean(0) * load).sum()

        # A single decoding token already has distinct experts in rank order.
        order = None
        if flat.size(0) == 1:
            assignments = ((i, flat) for i in ids.tolist())
        else:
            order = ids.argsort()
            grouped = flat.index_select(0, order // self.top_k)
            assignments = enumerate(grouped.split(counts.tolist()))

        if self.mode == "vram_all":
            # One unbind backward per bank instead of a full-sized gradient
            # allocation for each separately indexed expert.
            if torch.is_grad_enabled():
                bank1, bank2 = self.w1.unbind(), self.w2.unbind()
            else:
                bank1, bank2 = self.w1, self.w2
        elif self.mode != "nvme_tiered" or self.store is None:
            raise RuntimeError("Expected resident experts or an attached NVMe store")

        outputs = []
        for expert_idx, x_sel in assignments:
            if not x_sel.size(0):
                continue
            if self.mode == "vram_all":
                w1, w2 = bank1[expert_idx], bank2[expert_idx]
            else:
                expert = self.store.fetch_expert(self.layer_idx, expert_idx, x.device)
                w1, w2 = expert.w1.to(x.dtype), expert.w2.to(x.dtype)
            outputs.append(F.silu(x_sel @ w1) @ w2)

        # Restore token/rank order before reduction so both backends accumulate
        # contributions in exactly the same order, including in half precision.
        routed = torch.cat(outputs)
        if order is not None:
            routed = torch.empty_like(routed).index_copy_(0, order, routed)
        routed = routed.view(flat.size(0), self.top_k, -1)
        mixed = (routed * gates.to(routed.dtype).unsqueeze(-1)).sum(dim=1)
        return mixed.view_as(x), aux_loss, counts


class TravAIBlock(nn.Module):
    """Pre-normalized causal self-attention and sparse feed-forward block."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        d, dtype = config.d_model, _dtype(config)
        if config.n_heads <= 0 or d % config.n_heads:
            raise ValueError("n_heads must be positive and divide d_model")
        self.n_heads = config.n_heads
        self.head_dim = d // self.n_heads
        self.attn_norm = nn.LayerNorm(d, dtype=dtype)
        self.qkv = nn.Linear(d, 3 * d, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(d, d, bias=False, dtype=dtype)
        self.moe_norm = nn.LayerNorm(d, dtype=dtype)
        self.moe = TieredMoELayer(config, layer_idx)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: Tensor, kv_cache: KVCache | None = None, use_cache: bool = False
    ) -> tuple[Tensor, KVCache | None, Tensor, Tensor]:
        batch, length, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        mask = None
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
            # SDPA's causal mask starts at column zero. Cached queries start
            # after the prefix, and a single new query can attend to every key.
            if length > 1:
                mask = torch.ones(length, k.size(2), device=x.device, dtype=torch.bool)
                mask.tril_(diagonal=past_k.size(2))

        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=kv_cache is None and length > 1,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        x = x + self.dropout(self.out_proj(attn.transpose(1, 2).reshape(batch, length, d)))
        mixed, aux, counts = self.moe(self.moe_norm(x))
        return x + self.dropout(mixed), (k, v) if use_cache else None, aux, counts


class TravAIMoEModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.n_layers < 1 or config.default_loops < 1:
            raise ValueError("n_layers and default_loops must be positive")
        self.config = config
        d, dtype = config.d_model, _dtype(config)
        self.token_emb = nn.Embedding(config.vocab_size, d, dtype=dtype)
        self.pos_emb = nn.Embedding(config.max_seq_len, d, dtype=dtype)
        self.blocks = nn.ModuleList(TravAIBlock(config, i) for i in range(config.n_layers))
        self.norm = nn.LayerNorm(d, dtype=dtype)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False, dtype=dtype)

    def forward(
        self,
        input_ids: Tensor,
        kv_caches: Sequence[KVCache] | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        return_aux: bool = False,
    ) -> ModelOutput:
        """Process a [batch, time] suffix, optionally continuing a cached prefix.

        Auxiliary statistics are always included, regardless of return_aux.
        Only use_cache controls whether updated caches are returned.
        """
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("input_ids must be a nonempty [batch, time] tensor")
        batch, length = input_ids.shape
        loops = self.config.default_loops if num_loops is None else num_loops
        if loops < 1:
            raise ValueError("num_loops must be positive")
        depth = len(self.blocks) * loops
        offset = 0
        if kv_caches is not None:
            if len(kv_caches) != depth:
                raise ValueError(f"Expected {depth} KV caches for {loops} loops")
            offset = kv_caches[0][0].size(2)
            heads = self.config.n_heads
            expected = (batch, heads, offset, self.config.d_model // heads)
            if any(k.shape != expected or v.shape != expected for k, v in kv_caches):
                raise ValueError(f"Expected each cached key and value to have shape {expected}")
        if offset + length > self.config.max_seq_len:
            raise ValueError("Input plus cached prefix exceeds max_seq_len")

        positions = torch.arange(offset, offset + length, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        next_caches = [] if use_cache else None
        losses, counts = [], []
        for loop in range(loops):
            for i, block in enumerate(self.blocks):
                idx = loop * len(self.blocks) + i
                cache = kv_caches[idx] if kv_caches is not None else None
                x, updated, aux, routed = block(x, cache, use_cache)
                if next_caches is not None:
                    next_caches.append(updated)
                losses.append(aux)
                counts.append(routed)
        routing = torch.stack(counts).view(loops, len(self.blocks), -1).sum(0)
        return ModelOutput(
            logits=self.lm_head(self.norm(x)),
            kv_caches=next_caches,
            aux_loss=torch.stack(losses).mean(),
            routing_counts=routing,
        )

    def _require_resident_experts(self) -> None:
        if any(b.moe.w1 is None or b.moe.w2 is None for b in self.blocks):
            raise RuntimeError("Expert parameters were freed. Reload a resident checkpoint first.")

    @torch.no_grad()
    def export_experts_to_store(self, store: NVMeExpertStore, free_vram: bool = True) -> None:
        """Save every expert, switch to tiered inference and enter eval mode.

        Use the same storage and parameter dtype for exact round trips.
        To reclaim all memory, also release external references such as training
        optimizers and live autograd graphs before inference.
        """
        self._require_resident_experts()
        for block in self.blocks:
            moe = block.moe
            for i in range(moe.num_experts):
                store.save_expert(moe.layer_idx, i, moe.w1[i].detach(), moe.w2[i].detach())
        for block in self.blocks:
            moe = block.moe
            moe.store = store
            moe.mode = "nvme_tiered"
            if free_vram:
                moe.w1 = moe.w2 = None
        self.eval()

    def set_vram_mode(self) -> None:
        """Resume using resident weights retained by free_vram=False."""
        self._require_resident_experts()
        for block in self.blocks:
            block.moe.mode = "vram_all"
            block.moe.store = None

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 16,
        eos_id: int | None = 2,
        on_token_callback: Callable[[int, float], None] | None = None,
    ) -> Tensor:
        """Return prompt plus greedy tokens. Step zero includes prompt prefill.

        Finished rows repeat EOS until all rows finish. Stop when the next
        prediction would require an input beyond the position embedding table.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        if (input_ids.ndim != 2 or not input_ids.numel()
                or input_ids.size(1) > self.config.max_seq_len):
            raise ValueError("Expected a nonempty [batch, time] prompt within max_seq_len")
        was_training = self.training
        self.eval()
        try:
            device = input_ids.device
            finished = torch.zeros(input_ids.size(0), 1, device=device, dtype=torch.bool)
            tokens = [input_ids]
            caches = None
            steps = min(max_new_tokens, self.config.max_seq_len - input_ids.size(1) + 1)
            for step in range(steps):
                if on_token_callback is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = perf_counter()
                out = self(tokens[-1], kv_caches=caches, use_cache=True)
                caches = out.kv_caches
                token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                if eos_id is not None:
                    token.masked_fill_(finished, eos_id)
                    finished |= token.eq(eos_id)
                tokens.append(token)
                if on_token_callback is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    on_token_callback(step, (perf_counter() - start) * 1000)
                if eos_id is not None and finished.all():
                    break
            return torch.cat(tokens, dim=1)
        finally:
            self.train(was_training)
