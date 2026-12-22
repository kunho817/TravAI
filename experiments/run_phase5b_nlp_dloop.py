"""Phase 5B: warm-start English block diffusion and measure the Sleep I/O frontier."""
from __future__ import annotations

import copy
import math
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
from typing import Any
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import Tensor

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from travai import nlp_dataset
from travai.block_diffusion import LoopedBlockDiffusionMoE
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.nlp_dataset import MASK_ID
from travai.sleep_consolidation import inject_sleep_lora, select_hot_experts_from_trace
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import save_report

SEED = 2026
VOCAB_SIZE = 4096
PROMPT_LEN, TARGET_LEN = 64, 32
SEQ_LEN = PROMPT_LEN + TARGET_LEN
BATCH_SIZE = 32
AR_STEPS, ADAPT_STEPS, SLEEP_STEPS = 550, 500, 180
LAMBDAS = (0.0, 0.1, 0.3, 0.6)
CACHE_SLOTS, HOT_PER_LAYER = 32, 10
TEMPERATURE, TOP_P = 0.8, 0.9
DENOISE_STEPS = 8
BENCH_PROMPTS = 16
TEST_SPLITS = {"base": "base_val", "new": "wake_new_eval", "holdout": "holdout_base"}


def load_data(device: torch.device) -> tuple[Any, dict[str, Tensor]]:
    # Phase 5 optionally downloads a second base corpus. Pin the actual Phase 5
    # inputs even if Gutenberg becomes reachable on a subsequent run.
    base = [s for s in nlp_dataset.BASE_SOURCES if s[0] == "tiny_shakespeare.txt"]
    files = [name for name, _ in base + nlp_dataset.NEW_DOMAIN_SOURCES]
    for name in [*files, f"bpe_{VOCAB_SIZE}.json"]:
        path = nlp_dataset.NLP_DIR / name
        if not path.is_file() or path.stat().st_size <= 10_000:
            raise FileNotFoundError(f"Missing or incomplete Phase 5 input {path}")
    with patch.object(nlp_dataset, "BASE_SOURCES", base):
        tok, rows = nlp_dataset.build_phase5_nlp_splits(
            vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN, seed=SEED
        )
    special = ["<pad>", "<bos>", "<eos>", "<mask>", "<unk>"]
    if tok.get_vocab_size() != VOCAB_SIZE or [tok.token_to_id(t) for t in special] != [0, 1, 2, MASK_ID, 4]:
        raise ValueError("Unexpected Phase 5 BPE vocabulary or special token layout")
    return tok, {key: torch.tensor(data, device=device) for key, data in rows.items()}


def corrupt(batch: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Stratify cosine noise levels across the batch, with exact per-row counts."""
    size, length = batch.shape
    device = batch.device
    t = (torch.randperm(size, device=device) + torch.rand(size, device=device)) / size
    rates = 0.45 - 0.25 * torch.cos(math.pi * t)
    counts = (length * rates).round().long().clamp(math.ceil(0.2 * length), int(0.7 * length))
    ranks = torch.rand(batch.shape, device=device).argsort(1).argsort(1)
    # Near 1/3 corruption, train the exact first denoising step with a clean
    # causal prefix. Other rows use all 96 positions bidirectionally.
    aligned = (counts - TARGET_LEN).abs() <= 4
    suffix = torch.arange(length, device=device) >= PROMPT_LEN
    masked = torch.where(aligned[:, None], suffix, ranks < counts[:, None])
    return batch.masked_fill(masked, MASK_ID), masked, aligned.long() * PROMPT_LEN


def causal_ce(logits: Tensor, batch: Tensor) -> Tensor:
    return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), batch[:, 1:].flatten())


def diffusion_loss(
    model: LoopedBlockDiffusionMoE, batch: Tensor, *, auxiliary_ar: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    ids, masked, prefix = corrupt(batch)
    size = len(batch)
    if auxiliary_ar:
        # A prefix length of 96 makes these extra clean rows entirely causal.
        # Reuse one MoE dispatch for both objectives.
        clean = batch[: size // 4]
        ids = torch.cat((ids, clean))
        prefix = torch.cat((prefix, prefix.new_full((len(clean),), SEQ_LEN)))
    out = model(ids, prompt_len=prefix, mode="diffusion", return_aux=True)
    ce = F.cross_entropy(out.logits[:size][masked].float(), batch[masked])
    objective = ce
    if auxiliary_ar:
        objective = 0.8 * ce + 0.2 * causal_ce(out.logits[size:], clean)
    return objective, ce, out.aux_loss, masked.sum() / size


def affinity_hook(hot: Tensor, losses: list[Tensor]):
    """Measure -log P(hot) on live masked router calls, including both loops."""
    def capture(_router, _args, output: Tensor) -> None:
        scores = output.float()
        selected = scores.index_select(-1, hot)
        locality = (scores.logsumexp(-1) - selected.logsumexp(-1)).mean()
        imbalance = selected.softmax(-1).mean(0) - 1 / hot.numel()
        losses.append(locality + 0.01 * hot.numel() * imbalance.square().sum())

    return capture


def train(
    model: LoopedBlockDiffusionMoE,
    data: dict[str, Tensor],
    *,
    stage: str,
    steps: int,
    lr: float,
    hot: dict[int, list[int]] | None = None,
    lambda_io: float = 0.0,
) -> dict[str, Any]:
    """Train resident FP32 weights. Each Sleep point replays the same random draws."""
    device = data["base_train"].device
    sleep = stage == "sleep"
    torch.manual_seed(SEED + {"ar": 0, "adapt": 1, "sleep": 2}[stage])
    model.train()
    info = {"steps": steps, "lr": lr, "batch_size": BATCH_SIZE}
    if sleep:
        count, size = inject_sleep_lora(model, rank=16, alpha=32.0)
        info.update(adapter_params=count, adapter_bytes=size, replay_ratio=0.5)
        # Hold the trainable parameter set fixed, including at lambda=0.
        for block in model.blocks:
            block.moe.router.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01 if sleep else 0.02,
                            fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.1 * lr)

    def draw(key: str, n: int) -> Tensor:
        pool = data[key]
        return pool[torch.randint(len(pool), (n,), device=device)]

    history = []
    io_terms: list[Tensor] = []
    start = time.perf_counter()
    with ExitStack() as hooks:
        if sleep:
            if not hot:
                raise ValueError("Sleep requires a Wake training trace")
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
                if stage == "ar":
                    out = model(batch, mode="causal", return_aux=True)
                    objective = ce = causal_ce(out.logits, batch)
                    aux, n_masked = out.aux_loss, ce.new_zeros(())
                else:
                    objective, ce, aux, n_masked = diffusion_loss(model, batch, auxiliary_ar=not sleep)
                io = torch.stack(io_terms).mean() if sleep else ce.new_zeros(())
                loss = objective + (lambda_io * io if sleep else 0.01 * aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            history.append(torch.stack((ce.detach(), io.detach(), n_masked)))
            if step % 100 == 0 or step == steps:
                avg = torch.stack(history[-20:]).mean(0).tolist()
                print(f"  {stage} {step}/{steps} CE={avg[0]:.4f} masked={avg[2]:.1f} "
                      f"io={avg[1]:.4f}", flush=True)
    opt.zero_grad(set_to_none=True)
    stats = torch.stack(history)
    info.update(initial_ce=stats[0, 0].item(), final_ce=avg[0], final_ppl=math.exp(avg[0]),
                mean_masked_tokens=stats[:, 2].mean().item(), train_sec=time.perf_counter() - start)
    if sleep:
        info["final_io_loss"] = avg[1]
    return info


@torch.no_grad()
def evaluate(model: LoopedBlockDiffusionMoE, rows: Tensor, diffusion: bool) -> dict[str, float]:
    """Score each target exactly once per protocol, with a common causal control."""
    totals = []
    for batch in rows.split(16):
        target = batch[:, PROMPT_LEN:]
        if diffusion:
            # One dispatch for the clean causal control, two complementary
            # checkerboards and the fully hidden continuation.
            variants = batch.repeat(4, 1)
            causal, even, odd, full = variants.chunk(4)
            even[:, PROMPT_LEN::2] = MASK_ID
            odd[:, PROMPT_LEN + 1::2] = MASK_ID
            full[:, PROMPT_LEN:] = MASK_ID
            lengths = batch.new_full((len(variants),), PROMPT_LEN)
            lengths[:len(causal)] = SEQ_LEN
            logits = model(variants, prompt_len=lengths, mode="diffusion").logits
            ar, even_logits, odd_logits, full_logits = logits.chunk(4)
            checker = even_logits[:, PROMPT_LEN:].clone()
            checker[:, 1::2] = odd_logits[:, PROMPT_LEN + 1::2]
            scores = [ar[:, PROMPT_LEN - 1:-1], checker, full_logits[:, PROMPT_LEN:]]
        else:
            scores = [model(batch, mode="causal").logits[:, PROMPT_LEN - 1:-1]]
        totals.append(torch.stack([
            F.cross_entropy(s.float().flatten(0, 1), target.flatten(), reduction="sum")
            for s in scores
        ]))
    nll = torch.stack(totals).sum(0) / (len(rows) * TARGET_LEN)
    keys = ("causal_ppl", "checkerboard_ppl", "full_mask_ppl")
    return dict(zip(keys, nll.exp().tolist()))


def nucleus(logits: Tensor, rng: torch.Generator) -> Tensor:
    """Retain the first token crossing top_p, even for a dominant single token."""
    probs, order = (logits / TEMPERATURE).softmax(-1).sort(descending=True)
    probs.masked_fill_(probs.cumsum(-1) - probs >= TOP_P, 0)
    index = torch.multinomial(probs.flatten(0, 1), 1, generator=rng)
    return order.gather(-1, index.view(*order.shape[:2], 1)).squeeze(-1)


def clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def generate(
    model: LoopedBlockDiffusionMoE,
    prompt: Tensor,
    diffusion: bool,
    rng: torch.Generator | None,
    *,
    allow_unk: bool = False,
) -> tuple[Tensor, list[float], list[int]]:
    """Decode a fixed budget. None selects greedy decoding."""
    steps = DENOISE_STEPS if diffusion else TARGET_LEN
    ids = torch.cat((prompt, prompt.new_full((len(prompt), TARGET_LEN), MASK_ID)), dim=1)
    block = ids[:, PROMPT_LEN:]
    cache = []
    latencies, unique = [], []
    start = clock(prompt.device)
    for step in range(steps):
        if diffusion:
            out = model(ids, prompt_len=PROMPT_LEN, mode="diffusion")
            logits = out.logits[:, PROMPT_LEN:].float()
        else:
            # The public generate_ar helper only supports greedy decoding.
            inputs = prompt if step == 0 else block[:, step - 1:step]
            out = model._run(inputs, model.config.default_loops, caches=cache)
            logits = out.logits[:, -1:].float()
        logits[..., :4 if allow_unk else 5] = -torch.inf
        if diffusion:
            # Choose positions before sampling, so high-probability draws of a
            # frequent token do not get preferentially committed across the block.
            confidence = logits.softmax(-1).amax(-1).masked_fill_(block.ne(MASK_ID), -torch.inf)
            take = (step + 1) * TARGET_LEN // steps - step * TARGET_LEN // steps
            pos = confidence.topk(take, dim=1).indices
            logits = logits.gather(1, pos[..., None].expand(-1, -1, logits.size(-1)))
        tokens = logits.argmax(-1) if rng is None else nucleus(logits, rng)
        if diffusion:
            block.scatter_(1, pos, tokens)
        else:
            block[:, step:step + 1] = tokens
        unique.append(sum(map(len, out.active_experts_per_layer.values())))
        end = clock(prompt.device)
        latencies.append((end - start) * 1000)
        start = end
    return block, latencies, unique


def diversity(sequences: list[list[int]]) -> dict[str, float]:
    """Average over continuations alone. Never form bigrams across prompts."""
    return {
        "distinct_2": fmean(len(set(zip(row, row[1:]))) / (len(row) - 1) for row in sequences),
        "top1_repeat_ratio": fmean(max(Counter(row).values()) / len(row) for row in sequences),
    }


def quality(tok: Any, prompts: Tensor, **outputs: Tensor) -> dict[str, Any]:
    result = {"prompt": tok.decode(prompts[0].tolist(), skip_special_tokens=False)}
    for method, blocks in outputs.items():
        rows = blocks.tolist()
        result[method] = {
            **diversity(rows),
            "sample_text": tok.decode(rows[0], skip_special_tokens=False),
            "continuation_ids": rows,
        }
    return result


def p95(values: list[float]) -> float:
    return torch.tensor(values, dtype=torch.float64).quantile(0.95).item()


@torch.no_grad()
def benchmark(
    resident_cpu: LoopedBlockDiffusionMoE,
    data: dict[str, Tensor],
    tok: Any,
    *,
    diffusion: bool,
    collect_wake: bool = False,
) -> tuple[dict[str, Any], dict[int, list[int]]]:
    device = data["base_val"].device
    model = copy.deepcopy(resident_cpu).half().to(device).eval()
    store = NVMeExpertStore(StorageConfig(
        store_dir=str(DATA_DIR / "experts" / "phase5b_nlp"),
        max_vram_experts=CACHE_SLOTS, eviction_policy="lru", dtype="float16",
        pinned_buffer=True, record_io_trace=True,
    ))
    model.export_experts_to_store(store, free_vram=True)
    scores = {name: evaluate(model, data[key], diffusion) for name, key in TEST_SPLITS.items()}
    primary = "checkerboard_ppl" if diffusion else "causal_ppl"
    result = {f"{name}_ppl": metrics[primary] for name, metrics in scores.items()}
    result.update(ppl_protocol=primary, evaluation=scores)

    hot = {}
    if collect_wake:
        # Learn locality only from Wake training prompts. Evaluation has its own
        # cold cache and trace, and cannot change the target hot set.
        store.clear_vram_cache()
        store.reset_stats()
        rng = torch.Generator(device=device).manual_seed(SEED + 3)
        for row in data["wake_new_train"][:8]:
            generate(model, row[None, :PROMPT_LEN], diffusion, rng)
        if not store.io_trace:
            raise RuntimeError("Empty Wake trace from NVMeExpertStore")
        hot = select_hot_experts_from_trace(
            store.io_trace, model.config.n_layers, model.config.num_experts, HOT_PER_LAYER
        )
        result["wake_train_accesses"] = len(store.io_trace)

    prompts = data["wake_new_eval"][:BENCH_PROMPTS, :PROMPT_LEN]
    rng = torch.Generator(device=device).manual_seed(SEED + 4)
    store.clear_vram_cache()
    store.reset_stats()
    samples, step_ms, request_ms, experts = [], [], [], []
    begin = clock(device)
    for prompt in prompts.split(1):
        request_start = clock(device)
        block, ms, active = generate(model, prompt, diffusion, rng)
        request_ms.append((clock(device) - request_start) * 1000)
        samples.append(block)
        step_ms.extend(ms)
        experts.extend(active)
    elapsed = clock(device) - begin
    stats = store.get_stats()
    tokens = len(prompts) * TARGET_LEN
    result.update(
        hit_rate=stats["hit_rate"], nvme_mib_per_tok=stats["nvme_bytes_read"] / (1024**2 * tokens),
        tok_s=tokens / elapsed, p95_ms=p95(step_ms) * len(step_ms) / tokens,
        p95_step_ms=p95(step_ms), p95_request_ms=p95(request_ms),
        mean_unique_experts=fmean(experts), total_tokens=tokens, elapsed_sec=elapsed,
        store_stats=stats,
    )

    # Extra batched diagnostics are excluded from both timing and byte counts.
    greedy, _, _ = generate(model, prompts, diffusion, None)
    # WikiText contains literal <unk>. Expose collapse onto it separately.
    with_unk, _, _ = generate(model, prompts, diffusion, None, allow_unk=True)
    wake = quality(tok, prompts, sampled=torch.cat(samples), greedy=greedy, greedy_with_unk=with_unk)
    base_prompts = data["base_val"][:BENCH_PROMPTS, :PROMPT_LEN]
    base_sampled, _, _ = generate(model, base_prompts, diffusion, rng)
    base_greedy, _, _ = generate(model, base_prompts, diffusion, None)
    result["generation"] = {
        "wake": wake, "base": quality(tok, base_prompts, sampled=base_sampled, greedy=base_greedy)
    }
    for key in ("distinct_2", "top1_repeat_ratio", "sample_text"):
        result[key] = wake["sampled"][key]
    return result, hot


def summarize(label: str, row: dict[str, Any]) -> None:
    greedy = row["generation"]["wake"]["greedy"]
    causal = "/".join(f"{row['evaluation'][key]['causal_ppl']:.1f}" for key in TEST_SPLITS)
    masked = ""
    if row["ppl_protocol"] == "checkerboard_ppl":
        masked = f" | checkerboard {row['base_ppl']:.1f}/{row['new_ppl']:.1f}/{row['holdout_ppl']:.1f}"
    print(f"{label} | causal Base/New/Holdout {causal}{masked} | hit {row['hit_rate']:.1%} | "
          f"{row['nvme_mib_per_tok']:.2f} MiB/tok | {row['tok_s']:.1f} tok/s | "
          f"top1 sampled/greedy {row['top1_repeat_ratio']:.1%}/{greedy['top1_repeat_ratio']:.1%}",
          flush=True)


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 5B requires a BF16-capable CUDA GPU")
    device = torch.device("cuda")
    start = time.perf_counter()
    torch.manual_seed(SEED)
    cfg = ModelConfig(
        vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN, d_model=512, n_heads=8,
        n_layers=2, num_experts=32, top_k=2, d_ff=2048, default_loops=2, dtype="float32",
    )
    tok, data = load_data(device)
    print(f"Phase 5B | {torch.cuda.get_device_name(device)} | 2L x 2 loops | LRU 32/64", flush=True)
    ar = LoopedBlockDiffusionMoE(cfg).to(device)
    ar_info = train(ar, data, stage="ar", steps=AR_STEPS, lr=1e-3)
    ar.cpu()
    baseline, _ = benchmark(ar, data, tok, diffusion=False)
    summarize("AR_2L_2Loop", baseline)

    dloop = copy.deepcopy(ar).to(device)
    del ar
    adapt_info = train(dloop, data, stage="adapt", steps=ADAPT_STEPS, lr=5e-4)
    dloop.cpu()
    before, hot = benchmark(dloop, data, tok, diffusion=True, collect_wake=True)
    summarize("dLoop_2L_2Loop pre-Sleep", before)

    sweep = []
    for lam in LAMBDAS:
        print(f"Sleep lambda_io={lam:.1f}", flush=True)
        candidate = copy.deepcopy(dloop).to(device)
        sleep_info = train(candidate, data, stage="sleep", steps=SLEEP_STEPS,
                           lr=2e-3, hot=hot, lambda_io=lam)
        row, _ = benchmark(candidate.cpu(), data, tok, diffusion=True)
        del candidate
        summarize(f"lambda_io={lam:.1f}", row)
        sweep.append({"lambda_io": lam, "sleep_info": sleep_info, **row})

    report = {
        "gpu": torch.cuda.get_device_name(device), "seed": SEED, "model": cfg.to_dict(),
        "vocab_size": VOCAB_SIZE, "prompt_len": PROMPT_LEN, "target_len": TARGET_LEN,
        "corpora": {"base": "TinyShakespeare", "wake": "WikiText-2 valid + test"},
        "split_sizes": {name: len(rows) for name, rows in data.items()},
        "test_splits": TEST_SPLITS,
        "training": {
            "autocast": "bfloat16", "lr_schedule": "cosine to 10%",
            "masking": "20-70% cosine across 96 positions, counts 28-36 use full target suffix",
            "adapt_ar_weight": 0.2, "lora_rank": 16, "lora_alpha": 32,
            "hot_experts_from_wake_train": hot,
        },
        "benchmark": {
            "backend": "NVMeExpertStore", "cache_slots": CACHE_SLOTS, "policy": "lru",
            "inference_dtype": "float16", "temperature": TEMPERATURE, "top_p": TOP_P,
            "denoise_steps": DENOISE_STEPS, "wake_prompts": BENCH_PROMPTS, "batch_size": 1,
            "io": "Cold LRU at start of sampled Wake run. File bytes include OS cache hits.",
            "p95_ms": "p95 synchronized step duration divided by tokens committed per step",
            "ppl": "AR causal, diffusion checkerboard. Compare causal_ppl across modes.",
            "distinct_2": "Mean fraction of unique BPE bigrams per continuation",
            "top1_repeat_ratio": "Mean frequency share of most common BPE ID per continuation",
            "sampling": "Sampled and greedy exclude IDs 0-4. greedy_with_unk allows ID 4. No repetition penalty.",
        },
        "pretrain": {"ar": ar_info, "dloop": adapt_info},
        "ar_baseline": baseline, "dloop_pre_sleep": before, "pareto_sweep": sweep,
        "elapsed_sec": time.perf_counter() - start,
    }
    path = RESULTS_DIR / "phase5b_nlp_dloop_report.json"
    save_report(report, path)
    print(f"Saved {path} in {report['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
