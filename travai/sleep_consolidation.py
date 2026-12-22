"""Phase 2 replay, low-rank adaptation and trace-guided MoE routing."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from .dataset import Sample, SpecialTokens, TravAIDataset
from .model import TravAIMoEModel


@dataclass
class SleepConfig:
    lora_rank: int = 16
    lora_alpha: float = 32.0
    sleep_steps: int = 120
    batch_size: int = 32
    lr: float = 2e-3
    replay_ratio: float = 0.5
    enable_lora: bool = True
    enable_router_opt: bool = True
    lambda_io: float = 0.15
    hot_experts_per_layer: int = 8
    max_forgetting_drop: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LoRALinear(nn.Module):
    """Frozen linear projection with an initially zero, FP32 low-rank update."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        if rank <= 0 or not math.isfinite(alpha):
            raise ValueError("LoRA requires positive rank and finite alpha")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        device = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        self.merged = False
        self.register_buffer("_merged_delta", None, persistent=False)
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.train(base.training)

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the adapter into the frozen projection once for inference."""
        if self.merged:
            return
        weight = self.base.weight
        with torch.autocast(weight.device.type, enabled=False):
            delta = (self.B @ self.A) * self.scale
        self._merged_delta = delta.to(weight)
        weight.add_(self._merged_delta)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        # Use the applied update even if the adapter parameters have changed.
        self.base.weight.sub_(self._merged_delta)
        self._merged_delta = None
        self.merged = False

    def forward(self, x: Tensor) -> Tensor:
        if self.merged:
            return self.base(x)
        y = self.base(x)
        delta = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B)
        return y + (delta * self.scale).to(y.dtype)


def merge_sleep_lora(model: nn.Module) -> int:
    """Merge all unmerged sleep projections and count the transitions."""
    count = 0
    for layer in model.modules():
        if isinstance(layer, LoRALinear) and not layer.merged:
            layer.merge()
            count += 1
    return count


def unmerge_sleep_lora(model: nn.Module) -> int:
    """Return merged sleep projections to adapter mode and count the transitions."""
    count = 0
    for layer in model.modules():
        if isinstance(layer, LoRALinear) and layer.merged:
            layer.unmerge()
            count += 1
    return count


def _projections(model: TravAIMoEModel) -> Iterator[tuple[nn.Module, str]]:
    for block in model.blocks:
        yield block, "qkv"
        yield block, "out_proj"
    yield model, "lm_head"


def inject_sleep_lora(
    model: TravAIMoEModel, rank: int = 16, alpha: float = 32.0
) -> tuple[int, int]:
    """Freeze the base and install or reuse adapters. Return parameter and byte counts."""
    if rank <= 0 or not math.isfinite(alpha):
        raise ValueError("LoRA requires positive rank and finite alpha")
    for owner, name in _projections(model):
        layer = getattr(owner, name)
        if isinstance(layer, LoRALinear) and (layer.A.size(0) != rank or layer.scale != alpha / rank):
            raise ValueError("Existing sleep adapters have a different rank or alpha")

    model.requires_grad_(False)
    count = size = 0
    for owner, name in _projections(model):
        layer = getattr(owner, name)
        if not isinstance(layer, LoRALinear):
            layer = LoRALinear(layer, rank, alpha)
            setattr(owner, name, layer)
        else:
            # A caller may have cast the entire model to half for Wake inference.
            for key in ("A", "B"):
                p = getattr(layer, key)
                if p.dtype != torch.float32:
                    setattr(layer, key, nn.Parameter(p.float()))
        for p in (layer.A, layer.B):
            p.requires_grad_(True)
            count += p.numel()
            size += p.numel() * p.element_size()
    return count, size


@dataclass
class _SleepState:
    projections: list[tuple[nn.Module, str, nn.Module]]
    weights: list[tuple[nn.Module, str, nn.Parameter, Tensor]]
    trainable: dict[nn.Parameter, bool]
    training: dict[nn.Module, bool]
    merged: list[LoRALinear]


def snapshot_sleep_state(model: TravAIMoEModel) -> _SleepState:
    """In-memory undo state for this model. Never copy the frozen expert banks."""
    projections = [(owner, name, getattr(owner, name)) for owner, name in _projections(model)]
    mutable: list[nn.Module] = [block.moe.router for block in model.blocks]
    mutable.extend(layer for _, _, layer in projections if isinstance(layer, LoRALinear))
    return _SleepState(
        projections,
        [(m, name, p, p.detach().clone()) for m in mutable
         for name, p in m.named_parameters(recurse=False)],
        {p: p.requires_grad for p in model.parameters()},
        {m: m.training for m in model.modules()},
        [m for m in model.modules() if isinstance(m, LoRALinear) and m.merged],
    )


@torch.no_grad()
def restore_sleep_state(model: TravAIMoEModel, snap: _SleepState) -> None:
    """Restore pre-existing adapters, remove new wrappers and undo router updates."""
    if model not in snap.training:
        raise ValueError("Sleep snapshot belongs to a different model")
    unmerge_sleep_lora(model)
    for owner, name, layer in snap.projections:
        setattr(owner, name, layer)
    for module, name, param, value in snap.weights:
        setattr(module, name, param)
        param.copy_(value)
        param.grad = None
    for param, trainable in snap.trainable.items():
        param.requires_grad_(trainable)
    for module, training in snap.training.items():
        module.training = training
    for layer in snap.merged:
        layer.merge()


_Trace = Iterable[Mapping[str, Any] | tuple[Any, ...]]


def select_hot_experts_from_trace(
    io_trace: _Trace, n_layers: int, num_experts: int, hot_per_layer: int = 8
) -> dict[int, list[int]]:
    """Count hits and misses. Lower IDs win ties, including unobserved slots."""
    if n_layers < 1 or num_experts < 1 or hot_per_layer < 0:
        raise ValueError("Invalid layer, expert or hot slot count")
    counts = [[0] * num_experts for _ in range(n_layers)]
    for row in io_trace:
        if isinstance(row, Mapping):
            layer, expert = row["layer_idx"], row["expert_idx"]
        elif len(row) == 2:
            layer, expert = row
        else:
            # NVMeExpertStore records (step, layer, expert, hit, bytes, ms).
            layer, expert = row[1:3]
        if 0 <= layer < n_layers and 0 <= expert < num_experts:
            counts[layer][expert] += 1
    return {
        i: sorted(range(num_experts), key=row.__getitem__, reverse=True)[:hot_per_layer]
        for i, row in enumerate(counts)
    }


def select_hot_experts_ema(
    io_trace: _Trace,
    prev_ema_scores: Mapping[tuple[int, int], float] | None,
    n_layers: int,
    num_experts: int,
    hot_per_layer: int,
    decay: float = 0.65,
    hysteresis_bonus: float = 1.15,
    *,
    prev_hot: set[tuple[int, int]] | None = None,
) -> tuple[dict[int, list[int]], dict[tuple[int, int], float]]:
    """Smooth per-layer access fractions, applying hysteresis only during ranking.

    Use the actual previous hot set when available, otherwise infer it from
    positive prior scores. Missing scores and unobserved layers contribute zero.
    """
    if n_layers < 1 or num_experts < 1 or hot_per_layer < 0:
        raise ValueError("Invalid layer, expert or hot slot count")
    if not 0 <= decay <= 1 or not math.isfinite(hysteresis_bonus) or hysteresis_bonus < 1:
        raise ValueError("Expected decay in [0, 1] and a finite hysteresis bonus >= 1")
    counts = [[0] * num_experts for _ in range(n_layers)]
    for row in io_trace:
        if isinstance(row, Mapping):
            layer, expert = row["layer_idx"], row["expert_idx"]
        else:
            layer, expert = row if len(row) == 2 else row[1:3]
        if 0 <= layer < n_layers and 0 <= expert < num_experts:
            counts[layer][expert] += 1

    previous = prev_ema_scores or {}
    scores: dict[tuple[int, int], float] = {}
    hot: dict[int, list[int]] = {}
    for layer, hits in enumerate(counts):
        total = sum(hits) or 1
        prior = [previous.get((layer, e), 0.0) for e in range(num_experts)]
        if prev_hot is None:
            previous_order = sorted(range(num_experts), key=prior.__getitem__, reverse=True)
            incumbents = {e for e in previous_order[:hot_per_layer] if prior[e] > 0}
        else:
            incumbents = {e for layer_id, e in prev_hot if layer_id == layer}
        ranked = []
        for e, count in enumerate(hits):
            score = decay * prior[e] + (1 - decay) * (count / total)
            scores[layer, e] = score
            ranked.append(score * hysteresis_bonus if e in incumbents else score)
        hot[layer] = sorted(range(num_experts), key=ranked.__getitem__, reverse=True)[:hot_per_layer]
    return hot, scores


def _hot_indices(
    targets: dict[int, list[int]], device: torch.device, num_experts: int
) -> dict[int, Tensor]:
    if any(not 0 <= i < num_experts for ids in targets.values() for i in ids):
        raise ValueError("Hot expert index outside the router's expert range")
    return {
        layer: torch.tensor(sorted(set(ids)), device=device, dtype=torch.long)
        for layer, ids in targets.items() if ids
    }


def _forward_with_affinity(
    model: TravAIMoEModel, input_ids: Tensor, hot: dict[int, Tensor]
) -> tuple[Tensor, Tensor]:
    """Capture live logits once per router invocation, including recurrent passes."""
    if not hot:
        logits = model(input_ids).logits
        return logits, logits[0, 0, 0].float() * 0.0
    valid = input_ids.flatten().ne(SpecialTokens.PAD).float()
    weights = valid / valid.sum().clamp_min(1)
    losses: list[Tensor] = []

    def capture(router: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
        scores = output.float()
        selected = scores.index_select(-1, indices[router])
        # -log P(hot) stays well conditioned even when the initial mass is tiny.
        locality = ((scores.logsumexp(-1) - selected.logsumexp(-1)) * weights).sum()
        # Balance aggregate use within the hot set, allowing per-token specialization.
        deviation = selected.softmax(-1) - 1.0 / selected.size(-1)
        balance = selected.size(-1) * (deviation * weights[:, None]).sum(0).square().sum()
        losses.append(locality + 0.01 * balance)

    indices = {
        block.moe.router: hot[block.moe.layer_idx] for block in model.blocks
        if block.moe.layer_idx in hot
    }
    with ExitStack() as hooks:
        for router in indices:
            hooks.enter_context(router.register_forward_hook(capture))
        logits = model(input_ids).logits
    return logits, torch.stack(losses).mean()


def compute_io_affinity_loss(
    model: TravAIMoEModel, input_ids: Tensor, target_hot_experts: dict[int, list[int]]
) -> Tensor:
    """Mean routing loss over layers with nonempty target sets."""
    if any(not 0 <= i < len(model.blocks) for i in target_hot_experts):
        raise ValueError("Hot expert targets refer to a nonexistent layer")
    hot = _hot_indices(target_hot_experts, input_ids.device, model.config.num_experts)
    return _forward_with_affinity(model, input_ids, hot)[1]


def _mixed_batches(
    wake: Sequence[Sample], replay: Sequence[Sample], device: torch.device, cfg: SleepConfig
) -> Iterator[tuple[Tensor, Tensor]]:
    """Sample with replacement, preserving the exact replay quota in each batch."""
    n_replay = round(cfg.batch_size * cfg.replay_ratio)
    sources = [(wake, cfg.batch_size - n_replay), (replay, n_replay)]
    if any(count and not rows for rows, count in sources):
        raise ValueError("Each source with a nonzero batch quota must contain samples")
    length = max(len(s["tokens"]) for rows, count in sources if count for s in rows)
    pools = [(TravAIDataset(rows, length), count) for rows, count in sources if count]
    for _ in range(cfg.sleep_steps):
        batch = default_collate([
            dataset[i] for dataset, count in pools
            for i in torch.randint(len(dataset), (count,)).tolist()
        ])
        # Labels are unshifted and already mask the prompt and right padding.
        yield batch["input_ids"][:, :-1].to(device), batch["labels"][:, 1:].to(device)


def _train(
    model: TravAIMoEModel,
    wake: Sequence[Sample],
    replay: Sequence[Sample],
    device: torch.device,
    cfg: SleepConfig,
    hot_experts: dict[int, list[int]],
) -> tuple[float, float]:
    model.train()
    targets = hot_experts if cfg.enable_router_opt else {}
    hot = _hot_indices(targets, device, model.config.num_experts)
    with ExitStack() as stack:
        if cfg.enable_router_opt:
            for block in model.blocks:
                router = block.moe.router
                dtype = router.weight.dtype
                if dtype != torch.float32:
                    # Evaluate and deploy in the original routing precision.
                    stack.callback(router.to, dtype=dtype)
                    router.float()
                    if device.type != "cuda":
                        stack.enter_context(router.register_forward_pre_hook(
                            lambda module, args: (args[0].float(),)
                        ))
                router.requires_grad_(True)

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01)
        for inputs, labels in _mixed_batches(wake, replay, device, cfg):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, io = _forward_with_affinity(model, inputs, hot)
                ce = F.cross_entropy(logits.float().flatten(0, 1), labels.reshape(-1), ignore_index=-100)
                loss = ce + cfg.lambda_io * io
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return ce.item(), io.item()


@torch.enable_grad()
def run_sleep_phase(
    model: TravAIMoEModel,
    wake_experiences: Sequence[Sample],
    base_replay: Sequence[Sample],
    base_val: Sequence[Sample],
    io_trace: _Trace,
    device: str | torch.device,
    cfg: SleepConfig,
    eval_fn: Callable[[TravAIMoEModel, Sequence[Sample], torch.device], float],
) -> dict[str, Any]:
    """Adapt a resident model in-place and gate the candidate on base exact match.

    The evaluator takes (model, base_val, device) and returns a fraction. Report
    candidate scores even after rollback. Sleep time includes both validations.
    """
    if cfg.sleep_steps < 0 or cfg.batch_size < 1 or not 0 <= cfg.replay_ratio <= 1:
        raise ValueError("Invalid sleep step count, batch size or replay ratio")
    if not 0 <= cfg.max_forgetting_drop <= 1:
        raise ValueError("Forgetting threshold must be in [0, 1]")
    if any(not math.isfinite(x) or x < 0 for x in (cfg.lr, cfg.lambda_io)):
        raise ValueError("Learning rate and locality loss weight must be finite and nonnegative")
    device = torch.device(device)

    @torch.no_grad()
    def accuracy() -> float:
        model.eval()
        value = float(eval_fn(model, base_val, device))
        if not 0 <= value <= 1:
            raise ValueError("Expected a finite exact-match fraction in [0, 1]")
        return value

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    hot = select_hot_experts_from_trace(
        io_trace, model.config.n_layers, model.config.num_experts, cfg.hot_experts_per_layer
    )
    snap = snapshot_sleep_state(model)
    backends = [(b.moe, b.moe.mode, b.moe.store) for b in model.blocks]
    passed = False
    count = size = 0
    ce = io = 0.0
    try:
        # The tiered backend is inference-only. This also checks that Wake
        # hasn't released the banks via export_experts_to_store(free_vram=True).
        model.set_vram_mode()
        pre = accuracy()
        if cfg.sleep_steps and (cfg.enable_lora or cfg.enable_router_opt):
            unmerge_sleep_lora(model)
            if cfg.enable_lora:
                count, size = inject_sleep_lora(model, cfg.lora_rank, cfg.lora_alpha)
            else:
                model.requires_grad_(False)
            ce, io = _train(model, wake_experiences, base_replay, device, cfg, hot)
        post = accuracy()
        drop = pre - post
        passed = drop <= cfg.max_forgetting_drop or math.isclose(
            drop, cfg.max_forgetting_drop, rel_tol=0, abs_tol=1e-12
        )
    finally:
        for moe, mode, store in backends:
            moe.mode, moe.store = mode, store
        if passed:
            model.train(snap.training[model])
        else:
            restore_sleep_state(model, snap)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "gate_passed": passed,
        "pre_base_acc": pre,
        "post_base_acc": post,
        "forgetting_drop": drop,
        "adapter_params": count,
        "adapter_bytes": size,
        "sleep_sec": perf_counter() - start,
        "hot_experts": hot,
        "final_ce_loss": ce,
        "final_io_loss": io,
    }


def compute_breakeven_queries(
    adapter_bytes: int,
    sleep_sec: float,
    wake1_nvme_bytes_per_tok: float,
    wake2_nvme_bytes_per_tok: float,
    tokens_per_query: int = 6,
) -> dict[str, int | float | None]:
    """Queries needed to offset one adapter write in NVMe bytes.

    Nonpositive savings have no finite break-even. Wall time is reported
    separately because no I/O throughput or cost per second is assumed.
    """
    costs = (adapter_bytes, sleep_sec, wake1_nvme_bytes_per_tok, wake2_nvme_bytes_per_tok)
    if tokens_per_query <= 0 or any(not math.isfinite(x) or x < 0 for x in costs):
        raise ValueError("Expected nonnegative finite costs and positive tokens per query")
    saved = (wake1_nvme_bytes_per_tok - wake2_nvme_bytes_per_tok) * tokens_per_query
    return {
        "adapter_bytes": adapter_bytes,
        "sleep_sec": sleep_sec,
        "saved_bytes_per_query": saved,
        "breakeven_queries": math.ceil(adapter_bytes / saved) if saved > 0 else None,
    }
