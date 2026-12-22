"""Weight-tied masked block diffusion and cached autoregressive decoding."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig
from .dataset import SpecialTokens
from .model import KVCache, TravAIBlock, _dtype

if TYPE_CHECKING:
    from .storage_tier import NVMeExpertStore


@dataclass
class DiffusionOutput:
    """Unshifted logits, mean router loss and physical expert IDs across all loops."""

    logits: Tensor
    aux_loss: Tensor
    active_experts_per_layer: dict[int, set[int]]


class _Block(TravAIBlock):
    """Use the original causal path and the same TieredMoELayer for both modes."""

    def forward(
        self,
        x: Tensor,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
        *,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, KVCache | None, Tensor, Tensor]:
        if mask is None:
            return super().forward(x, kv_cache, use_cache)

        batch, length, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout.p if self.training else 0.0,
        )
        x = x + self.dropout(self.out_proj(attn.transpose(1, 2).reshape(batch, length, d)))
        mixed, aux, counts = self.moe(self.moe_norm(x))
        return x + self.dropout(mixed), None, aux, counts


def _block_positions(ids: Tensor, prompt_len: int | Tensor) -> Tensor:
    """Return [1, T] or [B, T] block membership for scalar or batched lengths."""
    batch, length = ids.shape
    if isinstance(prompt_len, Tensor):
        if prompt_len.ndim > 1 or prompt_len.numel() not in (1, batch):
            raise ValueError("Expected a scalar prompt_len or one length per row")
        if prompt_len.dtype not in (torch.int32, torch.int64):
            raise ValueError("prompt_len must contain integers")
        prompt_len = prompt_len.to(ids.device).reshape(-1, 1)
        if ((prompt_len < 0) | (prompt_len > length)).any():
            raise ValueError("prompt_len must be within the sequence")
    elif not isinstance(prompt_len, int) or not 0 <= prompt_len <= length:
        raise ValueError("prompt_len must be an integer within the sequence")
    return torch.arange(length, device=ids.device)[None, :] >= prompt_len


def _clock(device: torch.device) -> float:
    # Wall time includes host routing and any synchronous reads from the store.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


class _StepStats:
    def __init__(self, callback: Callable[[int, float], None] | None) -> None:
        self.callback = callback
        self.latencies: list[float] = []
        self.previous: set[tuple[int, int]] = set()
        self.unique = 0
        self.overlap = 0.0

    def record(self, start: float, output: DiffusionOutput) -> None:
        ms = (_clock(output.logits.device) - start) * 1000
        step = len(self.latencies)
        self.latencies.append(ms)
        active = {
            (layer, expert)
            for layer, experts in output.active_experts_per_layer.items()
            for expert in experts
        }
        self.unique += len(active)
        if step and (active or self.previous):
            self.overlap += len(active & self.previous) / len(active | self.previous)
        self.previous = active
        if self.callback is not None:
            self.callback(step, ms)

    def summary(self, tokens: int) -> dict:
        steps = len(self.latencies)
        return {
            "mean_unique_experts_per_step": self.unique / steps if steps else 0.0,
            "mean_step_overlap_rate": self.overlap / (steps - 1) if steps > 1 else 0.0,
            "total_tokens_committed": tokens,
            "step_latencies_ms": self.latencies,
        }


class LoopedBlockDiffusionMoE(nn.Module):
    """A shared stack with a learned depth signal for each recurrent pass."""

    max_loops = 8

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        if config.n_layers < 1:
            raise ValueError("n_layers must be positive")
        self._loops(config.default_loops)
        d, dtype = config.d_model, _dtype(config)
        self.token_emb = nn.Embedding(config.vocab_size, d, dtype=dtype)
        self.pos_emb = nn.Embedding(config.max_seq_len, d, dtype=dtype)
        self.loop_emb = nn.Embedding(self.max_loops, d, dtype=dtype)
        self.blocks = nn.ModuleList(_Block(config, i) for i in range(config.n_layers))
        self.norm = nn.LayerNorm(d, dtype=dtype)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False, dtype=dtype)

    def _loops(self, num_loops: int | None) -> int:
        loops = self.config.default_loops if num_loops is None else num_loops
        if not isinstance(loops, int) or not 1 <= loops <= self.max_loops:
            raise ValueError(f"num_loops must be between 1 and {self.max_loops}")
        return loops

    def _check_ids(self, ids: Tensor, extra: int = 0) -> None:
        if ids.ndim != 2 or not ids.numel():
            raise ValueError("Expected a nonempty [batch, time] tensor")
        if ids.size(1) + extra > self.config.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len")

    def _run(
        self,
        ids: Tensor,
        loops: int,
        mask: Tensor | None = None,
        caches: list[KVCache] | None = None,
    ) -> DiffusionOutput:
        """An empty cache list starts AR prefill. Update it in execution order."""
        offset = caches[0][0].size(2) if caches else 0
        positions = torch.arange(offset, offset + ids.size(1), device=ids.device)
        x = self.token_emb(ids) + self.pos_emb(positions)
        losses, counts = [], []
        next_caches = []
        for loop in range(loops):
            x = x + self.loop_emb.weight[loop]
            for block in self.blocks:
                cache = caches[len(next_caches)] if caches else None
                x, updated, aux, routed = block(x, cache, caches is not None, mask=mask)
                if updated is not None:
                    next_caches.append(updated)
                losses.append(aux)
                counts.append(routed)
        if caches is not None:
            caches[:] = next_caches
        logits = self.lm_head(self.norm(x))
        active = torch.stack(counts).view(loops, len(self.blocks), -1).any(dim=0)
        return DiffusionOutput(
            logits=logits,
            aux_loss=torch.stack(losses).mean(),
            active_experts_per_layer={
                i: {e for e, used in enumerate(row) if used}
                for i, row in enumerate(active.tolist())
            },
        )

    def forward(
        self,
        input_ids: Tensor,
        prompt_len: int | Tensor | None = None,
        num_loops: int | None = None,
        mode: str = "diffusion",
        return_aux: bool = False,
    ) -> DiffusionOutput:
        """Always include routing statistics. An omitted diffusion prefix has length zero."""
        self._check_ids(input_ids)
        mask = None
        if mode in ("diffusion", "block_bidirectional"):
            suffix = _block_positions(input_ids, 0 if prompt_len is None else prompt_len)
            length = input_ids.size(1)
            causal = torch.ones(length, length, device=input_ids.device, dtype=torch.bool).tril_()
            # SDPA True means visible. Only suffix queries can see future keys.
            mask = causal | suffix[:, None, :, None]
        elif mode not in ("ar", "causal"):
            raise ValueError(f"Unknown attention mode: {mode}")
        return self._run(input_ids, self._loops(num_loops), mask)

    def compute_diffusion_loss(
        self,
        input_ids: Tensor,
        prompt_len: int | Tensor,
        mask_id: int = SpecialTokens.MASK,
        num_loops: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return same-position masked CE and router loss separately for caller weighting."""
        self._check_ids(input_ids)
        if not 0 <= mask_id < self.config.vocab_size:
            raise ValueError("mask_id must be in the vocabulary")
        target = _block_positions(input_ids, prompt_len) & input_ids.ne(SpecialTokens.PAD)
        if not target.any(dim=1).all():
            raise ValueError("Each row needs at least one non-padding target")
        t = torch.empty(input_ids.size(0), 1, device=input_ids.device).uniform_(0.2, 1.0)
        noise = torch.rand(input_ids.shape, device=input_ids.device).masked_fill_(~target, 2.0)
        masked = noise < t
        # The minimum is already selected unless every Bernoulli trial failed.
        masked.scatter_(1, noise.argmin(dim=1, keepdim=True), True)
        corrupted = input_ids.masked_fill(masked, mask_id)
        out = self(corrupted, prompt_len, num_loops, mode="diffusion", return_aux=True)
        ce = F.cross_entropy(out.logits[masked].float(), input_ids[masked].long())
        return ce, out.aux_loss

    def _require_resident_experts(self) -> None:
        if any(b.moe.w1 is None or b.moe.w2 is None for b in self.blocks):
            raise RuntimeError("Expert parameters have already been freed")

    @torch.no_grad()
    def export_experts_to_store(self, store: NVMeExpertStore, free_vram: bool = True) -> None:
        """Export each physical expert once before switching the stack to inference."""
        self._require_resident_experts()
        for block in self.blocks:
            moe = block.moe
            for i in range(moe.num_experts):
                store.save_expert(moe.layer_idx, i, moe.w1[i].detach(), moe.w2[i].detach())
        for block in self.blocks:
            block.moe.store = store
            block.moe.mode = "nvme_tiered"
            if free_vram:
                block.moe.w1 = block.moe.w2 = None
        self.eval()

    def set_vram_mode(self) -> None:
        """Resume using the resident expert parameters retained by free_vram=False."""
        self._require_resident_experts()
        for block in self.blocks:
            block.moe.mode = "vram_all"
            block.moe.store = None

    @torch.no_grad()
    def generate_block_diffusion(
        self,
        prompt_ids: Tensor,
        block_size: int = 16,
        denoise_steps: int = 4,
        num_loops: int | None = None,
        mask_id: int = SpecialTokens.MASK,
        on_step_callback: Callable[[int, float], None] | None = None,
    ) -> tuple[Tensor, dict]:
        """Return prompt plus one block. Report each zero-based step in milliseconds."""
        if block_size < 1 or denoise_steps < 1:
            raise ValueError("block_size and denoise_steps must be positive")
        if self.config.vocab_size < 2 or not 0 <= mask_id < self.config.vocab_size:
            raise ValueError("Expected a valid mask_id and at least one non-mask token")
        self._check_ids(prompt_ids, block_size)
        batch, prefix = prompt_ids.shape
        ids = torch.cat((prompt_ids, prompt_ids.new_full((batch, block_size), mask_id)), dim=1)
        block = ids[:, prefix:]
        stats = _StepStats(on_step_callback)
        was_training = self.training
        self.eval()
        try:
            committed = 0
            for step in range(denoise_steps):
                start = _clock(ids.device)
                out = self(ids, prefix, num_loops, mode="diffusion")
                # Round cumulative progress so the final step fills every row exactly.
                goal = (step + 1) * block_size // denoise_steps
                if goal > committed:
                    scores = out.logits[:, prefix:].to(dtype=torch.float32, copy=True)
                    scores[..., mask_id] = -torch.inf
                    confidence, tokens = scores.softmax(dim=-1).max(dim=-1)
                    confidence.masked_fill_(block.ne(mask_id), -torch.inf)
                    chosen = confidence.topk(goal - committed, dim=1).indices
                    block.scatter_(1, chosen, tokens.gather(1, chosen).to(block.dtype))
                    committed = goal
                stats.record(start, out)
            return ids, stats.summary(batch * committed)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate_ar(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int = 16,
        num_loops: int | None = None,
        on_token_callback: Callable[[int, float], None] | None = None,
    ) -> tuple[Tensor, dict]:
        """Greedy fixed-budget AR. Step zero includes prefill, later steps use KV caches."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        self._check_ids(prompt_ids)
        loops = self._loops(num_loops)
        steps = min(max_new_tokens, self.config.max_seq_len - prompt_ids.size(1) + 1)
        stats = _StepStats(on_token_callback)
        tokens = [prompt_ids]
        caches: list[KVCache] = []
        was_training = self.training
        self.eval()
        try:
            for _ in range(steps):
                start = _clock(prompt_ids.device)
                out = self._run(tokens[-1], loops, caches=caches)
                tokens.append(out.logits[:, -1].argmax(dim=-1, keepdim=True).to(prompt_ids.dtype))
                stats.record(start, out)
            return torch.cat(tokens, dim=1), stats.summary(prompt_ids.size(0) * steps)
        finally:
            self.train(was_training)
