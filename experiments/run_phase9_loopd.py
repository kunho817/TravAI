"""Phase 9: shallow block drafts and exact greedy verification on one tied MoE."""
from __future__ import annotations

import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Iterator

import torch
from torch import Tensor

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from travai.block_diffusion import LoopedBlockDiffusionMoE
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.sleep_consolidation import (
    LoRALinear, inject_sleep_lora, merge_sleep_lora, select_hot_experts_from_trace,
)
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import save_report

SEED, VOCAB_SIZE = 2026, 4096
PROMPT_LEN, TARGET_LEN, K = 64, 32, 4
SEQ_LEN = PROMPT_LEN + TARGET_LEN
FIRST_ALLOWED = 5
BATCH_SIZE, BENCH_PROMPTS = 32, 16
CACHE_SLOTS, HOT_PER_LAYER = 32, 10
LAMBDA_IO = 0.1
CONDITIONS = (
    "1_AR_2Loop_PreSleep_NVMe", "2_LoopD_PreSleep_NVMe",
    "3_AR_2Loop_SleepMerged_NVMe", "4_LoopD_SleepMerged_NVMe",
)


def clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def greedy(logits: Tensor) -> Tensor:
    """Shared vocabulary restriction for the baseline, drafts and verifier."""
    return logits[..., FIRST_ALLOWED:].argmax(-1) + FIRST_ALLOWED


@dataclass
class DecodeStats:
    proposed: int = 0
    accepted: int = 0
    draft_steps: int = 0
    verify_steps: int = 0
    token_ms: list[float] = field(default_factory=list)
    unique: list[int] = field(default_factory=list)


@torch.no_grad()
def _generate(
    model: LoopedBlockDiffusionMoE, prompt: Tensor, target_len: int,
    mask_token_id: int | None, stats: DecodeStats | None,
) -> Tensor:
    """Decode one request. Return only its continuation, with shape [1, target_len]."""
    if prompt.ndim != 2 or prompt.size(0) != 1 or not prompt.numel() or target_len < 0:
        raise ValueError("Expected a nonempty [1, time] prompt and nonnegative target_len")
    if model.training:
        raise ValueError("Decoding requires model.eval()")
    limit = model.config.max_seq_len
    ids = prompt
    remaining = target_len
    while remaining:
        start = clock(ids.device) if stats is not None else 0.0
        prefix = ids[:, -limit:]
        length = prefix.size(1)
        # Never shift the context window within a speculative commit. At capacity
        # both methods take one ordinary AR step and slide on the next iteration.
        width = 0 if mask_token_id is None else min(K, remaining, limit - length)
        inputs = prefix
        if width:
            masked = torch.cat((prefix, ids.new_full((1, width), mask_token_id)), dim=1)
            shallow = model(masked, prompt_len=length, num_loops=1, mode="diffusion")
            draft = greedy(shallow.logits[:, length:])
            inputs = torch.cat((prefix, draft), dim=1)
            draft_active = shallow.active_experts_per_layer
            del shallow

        full = model(inputs, num_loops=2, mode="causal")
        exact = greedy(full.logits[:, length - 1:])
        matched = 0
        if width:
            # cumprod stops at the first mismatch even if later IDs agree.
            matched = int(draft.eq(exact[:, :-1]).cumprod(dim=1).sum().item())
        count = min(remaining, matched + 1)
        # exact[:matched] is identical to the accepted draft prefix. The
        # following prediction is the correction, or the all-matched bonus.
        ids = torch.cat((ids, exact[:, :count]), dim=1)
        remaining -= count
        if stats is not None:
            stats.verify_steps += 1
            stats.draft_steps += int(width > 0)
            stats.proposed += width
            stats.accepted += matched
            active = full.active_experts_per_layer
            stats.unique.append(sum(
                len(experts | draft_active[layer]) if width else len(experts)
                for layer, experts in active.items()
            ))
            ms = (clock(ids.device) - start) * 1000
            stats.token_ms.extend([ms / count] * count)
        del full
    return ids[:, prompt.size(1):]


def ar_generate(
    model: LoopedBlockDiffusionMoE, prompt: Tensor, target_len: int = TARGET_LEN,
    *, stats: DecodeStats | None = None,
) -> Tensor:
    return _generate(model, prompt, target_len, None, stats)


def loopd_generate(
    model: LoopedBlockDiffusionMoE, prompt: Tensor, target_len: int = TARGET_LEN,
    *, mask_token_id: int = 3, stats: DecodeStats | None = None,
) -> Tensor:
    return _generate(model, prompt, target_len, mask_token_id, stats)


def alignment_loss(
    model: LoopedBlockDiffusionMoE, batch: Tensor, teacher: Tensor,
    mask_token_id: int, *, multiblock: bool,
) -> tuple[Tensor, Tensor]:
    """Distill shifted, stop-gradient teacher predictions onto unshifted masks."""
    size, length = batch.shape
    device = batch.device
    # Randomly truncate each example after a four-token suffix. On dense
    # steps, add three disjoint blocks at earlier positions in the same row.
    last = torch.randint(PROMPT_LEN, length - K + 1, (size, 1), device=device)
    offsets = torch.arange(4 if multiblock else 1, device=device) * (PROMPT_LEN // 4)
    starts = last - offsets
    pos = (starts[..., None] + torch.arange(K, device=device)).flatten(1)
    masked = batch.scatter(1, pos, mask_token_id)

    # The public diffusion mask describes a single suffix. Use the same stack
    # with a per-query last visible key to pack independent block boundaries.
    keys = torch.arange(length, device=device)
    ends = keys.expand(size, -1).scatter(1, pos, (starts + K - 1).repeat_interleave(K, 1))
    visible = keys <= ends[:, None, :, None]
    shallow = model._run(masked, loops=1, mask=visible)
    rows = torch.arange(size, device=device)[:, None]
    student = shallow.logits[rows, pos, FIRST_ALLOWED:].float()
    scores = teacher.detach()[rows, pos - 1, FIRST_ALLOWED:].float()
    # Sharpen the teacher while retaining uncertainty beyond the first token.
    soft = (scores / 0.7).softmax(-1)
    logp = student.log_softmax(-1)
    soft_ce = -(soft * logp).sum(-1)
    hard_ce = -logp.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
    # Later positions contribute to acceptance only after earlier matches.
    weights = scores.new_tensor([4, 2, 1, 1])
    ce = (0.8 * soft_ce + 0.2 * hard_ce).reshape(-1, K)
    return ((ce * weights).sum(-1) / weights.sum()).mean(), shallow.aux_loss


def train(
    model: LoopedBlockDiffusionMoE, data: dict[str, Tensor], *,
    stage: str, steps: int, lr: float, hot: dict[int, list[int]] | None = None,
) -> dict[str, Any]:
    from experiments.run_phase5b_nlp_dloop import MASK_ID, affinity_hook, causal_ce

    device = data["base_train"].device
    torch.manual_seed(SEED + {"ar": 0, "align": 1, "sleep": 2}[stage])
    model.train()
    sleep = stage == "sleep"
    info: dict[str, Any] = {"steps": steps, "lr": lr, "batch_size": BATCH_SIZE}
    if sleep:
        if not hot:
            raise ValueError("Sleep requires a Wake training trace")
        count, size = inject_sleep_lora(model, rank=16, alpha=32.0)
        info.update(adapter_params=count, adapter_bytes=size, replay_ratio=0.5,
                    lambda_io=LAMBDA_IO, hot_experts=hot)
        for block in model.blocks:
            block.moe.router.requires_grad_(True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01 if sleep else 0.02,
                            fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)

    def draw(key: str, n: int) -> Tensor:
        pool = data[key]
        return pool[torch.randint(len(pool), (n,), device=device)]

    history = []
    io_terms: list[Tensor] = []
    start = clock(device)
    with ExitStack() as hooks:
        if sleep:
            for i, block in enumerate(model.blocks):
                hook = affinity_hook(torch.tensor(hot[i], device=device), io_terms)
                hooks.enter_context(block.moe.router.register_forward_hook(hook))
        for step in range(1, steps + 1):
            if sleep:
                half = BATCH_SIZE // 2
                batch = torch.cat((draw("wake_new_train", half), draw("base_train", half)))
            else:
                batch = draw("base_train", BATCH_SIZE)
            opt.zero_grad(set_to_none=True)
            io_terms.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                full = model(batch, num_loops=2, mode="causal", return_aux=True)
                ar = causal_ce(full.logits, batch)
                draft = io = ar.new_zeros(())
                aux = full.aux_loss
                if stage != "ar":
                    draft, draft_aux = alignment_loss(
                        model, batch, full.logits, MASK_ID, multiblock=step % 4 != 0,
                    )
                    aux = (2 * aux + draft_aux) / 3
                if sleep:
                    io = torch.stack(io_terms).mean()
                    loss = ar + draft + LAMBDA_IO * io
                else:
                    loss = (0.3 if stage == "align" else 1.0) * ar + draft + 0.01 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            history.append(torch.stack((ar.detach(), draft.detach(), io.detach())))
            if step % 50 == 0 or step == steps:
                avg = torch.stack(history[-20:]).mean(0).tolist()
                print(f"  {stage} {step}/{steps}  AR CE {avg[0]:.4f}  "
                      f"draft CE {avg[1]:.4f}  I/O {avg[2]:.4f}", flush=True)
    opt.zero_grad(set_to_none=True)
    info.update(final_ar_ce=avg[0], final_draft_ce=avg[1], final_io_loss=avg[2],
                train_sec=clock(device) - start)
    return info


def finalize_sleep(model: LoopedBlockDiffusionMoE) -> int:
    """Keep only the merged projections, freeing adapters and their undo buffers."""
    merged = merge_sleep_lora(model)
    if merged != 2 * model.config.n_layers + 1:
        raise RuntimeError(f"Unexpected merged LoRA projection count {merged}")
    for owner in [*model.blocks, model]:
        for name, layer in list(owner.named_children()):
            if isinstance(layer, LoRALinear) and layer.merged:
                setattr(owner, name, layer.base)
    return merged


@contextmanager
def nvme_inference(
    model: LoopedBlockDiffusionMoE, device: torch.device,
) -> Iterator[NVMeExpertStore]:
    """Park the FP32 master on CPU and use only the shared LRU for GPU experts."""
    store = NVMeExpertStore(StorageConfig(
        store_dir=str(DATA_DIR / "experts" / "phase9_loopd"),
        max_vram_experts=CACHE_SLOTS, eviction_policy="lru", dtype="float16",
        pinned_buffer=True, record_io_trace=True,
    ))
    model.cpu()
    banks = [(b.moe, b.moe.w1, b.moe.w2) for b in model.blocks]
    model.export_experts_to_store(store, free_vram=True)
    # Detached state entries keep the original FP32 storage across .half().
    dense = model.state_dict()
    try:
        model.half().to(device).eval()
        yield store
    finally:
        store.clear_vram_cache()
        model.cpu().float().load_state_dict(dense)
        for moe, w1, w2 in banks:
            moe.w1, moe.w2 = w1, w2
        model.set_vram_mode()


@torch.no_grad()
def wake_trace(
    model: LoopedBlockDiffusionMoE, store: NVMeExpertStore, rows: Tensor, mask_id: int,
) -> dict[int, list[int]]:
    # Exercise both paths on training data only. Each LoopD cycle invokes the
    # target AR model as well as the shallow model.
    store.clear_vram_cache()
    store.reset_stats()
    for prompt in rows[:8, :PROMPT_LEN].split(1):
        loopd_generate(model, prompt, target_len=K, mask_token_id=mask_id)
    if not store.io_trace:
        raise RuntimeError("Empty Wake training trace")
    return select_hot_experts_from_trace(
        store.io_trace, model.config.n_layers, model.config.num_experts, HOT_PER_LAYER,
    )


@torch.no_grad()
def benchmark(
    model: LoopedBlockDiffusionMoE, store: NVMeExpertStore,
    data: dict[str, Tensor], tok: Any, ppl: dict[str, float],
    *, reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from experiments.run_phase5b_nlp_dloop import MASK_ID, diversity, p95

    prompts = data["wake_new_eval"][:BENCH_PROMPTS, :PROMPT_LEN]
    if prompts.shape != (BENCH_PROMPTS, PROMPT_LEN):
        raise ValueError("Incomplete Wake evaluation split")
    device = prompts.device
    speculative = reference is not None

    def decode(prompt: Tensor, stats: DecodeStats | None = None) -> Tensor:
        if speculative:
            return loopd_generate(model, prompt, mask_token_id=MASK_ID, stats=stats)
        return ar_generate(model, prompt, stats=stats)

    store.clear_vram_cache()
    store.reset_stats()
    stats = DecodeStats()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = clock(device)
    blocks = [decode(prompt, stats) for prompt in prompts.split(1)]
    elapsed = clock(device) - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    io = store.get_stats()
    generated = torch.cat(blocks).cpu()
    tokens = BENCH_PROMPTS * TARGET_LEN
    if generated.shape != (BENCH_PROMPTS, TARGET_LEN) or len(stats.token_ms) != tokens:
        raise AssertionError("Incomplete continuation or timing trace")

    # Compare independently generated IDs only after freezing timing and I/O.
    expected = torch.tensor(reference["continuation_ids"]) if speculative else generated
    mismatches = generated.ne(expected).nonzero()
    matched = tokens - len(mismatches)
    sequences = generated.tolist()
    result = dict(
        **ppl, exact_match_vs_ar=100.0 * matched / tokens, matched_tokens=matched,
        total_tokens=tokens, acceptance_rate=stats.accepted / stats.proposed if stats.proposed else 0.0,
        accepted_tokens=stats.accepted, proposed_tokens=stats.proposed,
        mean_tokens_per_verify=tokens / stats.verify_steps,
        draft_steps=stats.draft_steps, verify_steps=stats.verify_steps,
        hit_rate=io["hit_rate"], nvme_mib_per_tok=io["nvme_bytes_read"] / (1024**2 * tokens),
        tok_s=tokens / elapsed, elapsed_sec=elapsed, p95_ms=p95(stats.token_ms),
        mean_unique_experts=fmean(stats.unique), peak_vram_mb=peak / 1024**2,
        store_stats=io, **diversity(sequences), continuation_ids=sequences,
    )
    if len(mismatches):
        i, j = mismatches[0].tolist()
        result["first_mismatch"] = dict(prompt=i, position=j, ar=expected[i, j].item(),
                                         loopd=generated[i, j].item())

    def sample(prompt: Tensor, continuation: Tensor) -> dict[str, str]:
        return {
            "prompt": tok.decode(prompt.tolist(), skip_special_tokens=False),
            "continuation": tok.decode(continuation.tolist(), skip_special_tokens=False),
        }

    base = data["base_val"][:1, :PROMPT_LEN]
    result["sample_text"] = {
        "base": sample(base[0], decode(base)[0]),
        "wake": sample(prompts[0], generated[0]),
    }
    return result


def summarize(conditions: dict[str, dict[str, Any]]) -> None:
    print(f"\n{'Condition':34} {'Base':>7} {'New':>9} {'Holdout':>8} {'Exact':>7} "
          f"{'Accept':>7} {'Tok/V':>6} {'Hit':>7} {'MiB/tok':>8} {'tok/s':>7} {'p95 ms':>7}")
    for label, row in conditions.items():
        accept = f"{row['acceptance_rate']:.1%}" if row["draft_steps"] else "-"
        print(f"{label:34} {row['base_ppl']:7.1f} {row['new_ppl']:9.1f} "
              f"{row['holdout_ppl']:8.1f} {row['exact_match_vs_ar']:6.1f}% "
              f"{accept:>7} {row['mean_tokens_per_verify']:6.2f} {row['hit_rate']:7.1%} "
              f"{row['nvme_mib_per_tok']:8.2f} {row['tok_s']:7.1f} {row['p95_ms']:7.2f}",
              flush=True)


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 9 requires a BF16-capable CUDA GPU")
    # Reuse the pinned TinyShakespeare/WikiText-2 loader and causal PPL protocol.
    from experiments import run_phase5b_nlp_dloop as nlp

    device = torch.device("cuda")
    start = time.perf_counter()
    torch.manual_seed(SEED)
    # Reduce shape-dependent rounding across different causal prefix lengths.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    cfg = ModelConfig(
        vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN, d_model=512, n_heads=8,
        n_layers=2, num_experts=32, top_k=2, d_ff=2048, default_loops=2, dtype="float32",
    )
    tok, data = nlp.load_data(device)
    gpu = torch.cuda.get_device_name(device)
    print(f"Phase 9 LoopD | {gpu} | K={K} | FP16 LRU 32/64", flush=True)
    model = LoopedBlockDiffusionMoE(cfg).to(device)
    training: dict[str, Any] = {
        "precision": "FP32 with BF16 autocast", "schedule": "cosine to 10% of initial LR",
        "alignment": "0.3 AR + draft CE, 75% four blocks and 25% random suffix only",
        "draft": "80% teacher soft CE at T=0.7 + 20% hard CE, position weights 4/2/1/1",
        "sleep_objective": "AR + draft CE + 0.1 router affinity, LoRA rank 16 alpha 32",
    }
    training["ar"] = train(model, data, stage="ar", steps=500, lr=1e-3)
    # Track changes in verifier quality across alignment in the same precision.
    def resident_base_ppl() -> float:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return nlp.evaluate(model.eval(), data["base_val"], diffusion=False)["causal_ppl"]

    training["ar"]["resident_bf16_base_ppl"] = resident_base_ppl()
    training["align"] = train(model, data, stage="align", steps=250, lr=1.5e-4)
    training["align"]["resident_bf16_base_ppl"] = resident_base_ppl()
    conditions = {}
    hot = None
    for offset in (0, 2):
        with nvme_inference(model, device) as store:
            # Both decoders use this identical full-depth next-token distribution.
            ppl = {
                f"{name}_ppl": nlp.evaluate(model, data[key], diffusion=False)["causal_ppl"]
                for name, key in nlp.TEST_SPLITS.items()
            }
            if offset == 0:
                hot = wake_trace(model, store, data["wake_new_train"], nlp.MASK_ID)
                training["wake_train_accesses"] = len(store.io_trace)
            ar_label, loopd_label = CONDITIONS[offset:offset + 2]
            print(f"  Measuring {ar_label}", flush=True)
            reference = benchmark(model, store, data, tok, ppl)
            conditions[ar_label] = reference
            print(f"  Measuring {loopd_label}", flush=True)
            conditions[loopd_label] = benchmark(model, store, data, tok, ppl, reference=reference)

        if offset == 0:
            training["sleep"] = train(model.to(device), data, stage="sleep",
                                      steps=180, lr=2e-3, hot=hot)
            training["merged_projections"] = finalize_sleep(model)

    report = {
        "gpu": gpu, "seed": SEED, "model": cfg.to_dict(), "training": training,
        "corpora": {"base": "TinyShakespeare", "wake": "WikiText-2 valid + test"},
        "split_sizes": {name: len(rows) for name, rows in data.items()},
        "test_splits": nlp.TEST_SPLITS, "conditions": conditions,
        "benchmark": {
            "prompt_len": PROMPT_LEN, "target_len": TARGET_LEN, "wake_prompts": BENCH_PROMPTS,
            "batch_size": 1, "k": K, "draft_loops": 1, "verify_loops": 2,
            "decoding": "Full prefix greedy, excluding IDs 0-4. No KV cache.",
            "inference_dtype": "float16", "storage": store.config.to_dict(),
            "io": "Cold shared LRU per condition. File bytes include OS cache hits.",
            "ppl": "Two-loop causal perplexity over the last 32 tokens of each evaluation row.",
            "exact_match_vs_ar": "Percentage of Wake output IDs equal to the paired AR baseline.",
            "acceptance_rate": "Matched draft prefix tokens / proposed tokens. Zero for AR.",
            "verify_steps": "Full causal passes, including ordinary AR steps.",
            "p95_ms": "Token-weighted p95 of synchronized cycle ms / tokens committed.",
            "mean_unique_experts": "Mean physical expert union per cycle across both passes.",
            "peak_vram_mb": "Peak allocated CUDA MiB during timed generation.",
            "diversity": "Per-continuation unique bigram and most frequent ID fractions, averaged.",
        },
        "elapsed_sec": time.perf_counter() - start,
    }
    summarize(conditions)
    path = RESULTS_DIR / "phase9_loopd_report.json"
    save_report(report, path)
    print(f"Saved {path} in {report['elapsed_sec']:.1f}s", flush=True)
    for name, row in conditions.items():
        if row["exact_match_vs_ar"] != 100.0:
            raise AssertionError(f"{name} matched {row['exact_match_vs_ar']:.6f}% of AR IDs, "
                                 f"first mismatch {row['first_mismatch']}")


if __name__ == "__main__":
    main()
