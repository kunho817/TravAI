"""Phase 10B. Cross independent verifier and draft checkpoints on WikiText-2.

Run with --self-test for a small CPU-only parity and isolation test. The default
run trains three seeds and measures synchronous batched GPU generation.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Iterator
from unittest.mock import patch

import torch
from torch import Tensor, nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import run_phase9_loopd as phase9
from travai.block_diffusion import LoopedBlockDiffusionMoE
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.sleep_consolidation import inject_sleep_lora
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import save_report

SEEDS = (2026, 2027, 2028)
AR_STEPS, ALIGN_STEPS, ADAPT_STEPS = 350, 180, 120
PROMPT_LEN, TARGET_LEN, K = phase9.PROMPT_LEN, phase9.TARGET_LEN, phase9.K
N_PROMPTS, MASK_ID = 16, 3  # Pinned English BPE layout, checked by load_data.
AR, LOOKUP, REPEAT, LOOPD = "AR_Baseline", "PromptLookup_Draft", "Repeat2_Draft", "LoopD_Draft"
A, B = "A_FrozenV_FrozenD", "B_FrozenV_AdaptedD"
C, D = "C_AdaptedV_FrozenD", "D_AdaptedV_AdaptedD"
TIED = "Phase9_SleepTied_LoopD"
METRICS = (
    "exact_match_pct", "distinct_2", "top1_repeat_ratio", "unique_continuations",
    "acceptance_rate", "mean_tokens_per_verify", "verify_calls", "verify_batches",
    "hit_rate", "nvme_mib_per_tok", "tok_s", "ttft_ms", "itl_p95_ms", "speedup_vs_ar",
)
Model = LoopedBlockDiffusionMoE


def fork_dense(base: Model) -> Model:
    """Copy all mutable modules, sharing only the read-only physical FFNs."""
    banks = [w for b in base.blocks for w in (b.moe.w1, b.moe.w2)]
    if any(w is None or w.requires_grad for w in banks):
        raise ValueError("Fork a frozen resident checkpoint")
    return copy.deepcopy(base, {id(w): w for w in banks})


@torch.no_grad()
def verifier_probe(model: Model, rows: Tensor) -> Tensor:
    return model(rows, mode="causal", num_loops=2).logits.detach().clone()


def check_frozen(before: Tensor, after: Tensor) -> float:
    diff = (before - after).abs().max().item()
    if diff != 0.0 or not torch.equal(before.view(torch.uint8), after.view(torch.uint8)):
        raise AssertionError(f"Frozen verifier logits changed, max_diff={diff}")
    return diff


def adapt_drafter(
    teacher: Model, wake: Tensor, seed: int, *, steps: int = ADAPT_STEPS,
    batch_size: int = phase9.BATCH_SIZE, lr: float = 2e-3,
) -> tuple[Model, dict[str, Any]]:
    """Wake-only distillation. No adapter, optimizer or router update touches V."""
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("The aligned teacher must be frozen and in eval mode")
    device = wake.device
    torch.manual_seed(seed)
    probe = wake[:2, :PROMPT_LEN]
    before = verifier_probe(teacher, probe)
    student = fork_dense(teacher)
    count, size = inject_sleep_lora(student, rank=16, alpha=32.0)
    params = [p for p in student.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != count:
        raise AssertionError("Draft optimizer must contain only LoRA parameters")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.1 * lr)
    start = phase9.clock(device)
    losses = []
    for step in range(1, steps + 1):
        batch = wake[torch.randint(len(wake), (batch_size,), device=device)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            with torch.no_grad():
                scores = teacher(batch, num_loops=2, mode="causal").logits
            # A single block preserves the same clean prefix for both paths.
            loss, _ = phase9.alignment_loss(student, batch, scores, MASK_ID, multiblock=False)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        losses.append(loss.detach())
    merged = phase9.finalize_sleep(student)
    student.eval().requires_grad_(False)
    info = dict(seed=seed, steps=steps, lr=lr, batch_size=batch_size, adapter_params=count,
                adapter_bytes=size, merged_projections=merged, train_sec=phase9.clock(device) - start,
                final_draft_ce=torch.stack(losses[-20:]).mean().item(),
                verifier_max_diff=check_frozen(before, verifier_probe(teacher, probe)))
    return student, info


def repeat2(prefix: list[int], width: int) -> list[int]:
    return (prefix[-2:] * width)[:width]


def prompt_lookup(prefix: list[int], width: int) -> list[int]:
    """Copy the most recent complete continuation of the suffix bigram."""
    if len(prefix) >= 2:
        for i in range(len(prefix) - width - 2, -1, -1):
            if prefix[i] == prefix[-2] and prefix[i + 1] == prefix[-1]:
                return prefix[i + 2:i + 2 + width]
    return repeat2(prefix, width)


@contextmanager
def valid_expert_rows(model: Model, lengths: list[int], size: int) -> Iterator[None]:
    """Pack real positions before routing, then restore the rectangular residual.

    Right padding keeps attention and projection shapes stable. It must never
    trigger expert fetches, change eviction order or inflate hit statistics.
    """
    if min(lengths) == size:
        yield
        return
    indices = torch.tensor(
        [i * size + t for i, n in enumerate(lengths) for t in range(n)],
        device=model.token_emb.weight.device,
    )

    def pack(_module, args):
        return (args[0].flatten(0, 1).index_select(0, indices).unsqueeze(0),)

    def unpack(_module, _args, output):
        y, aux, counts = output
        dense = y.new_zeros(len(lengths) * size, y.size(-1))
        dense.index_copy_(0, indices, y[0])
        return dense.view(len(lengths), size, -1), aux, counts

    with ExitStack() as hooks:
        for block in model.blocks:
            hooks.enter_context(block.moe.register_forward_pre_hook(pack))
            hooks.enter_context(block.moe.register_forward_hook(unpack))
        yield


def predictions(
    model: Model, prefixes: list[list[int]], suffixes: list[list[int]], size: int, *, draft: bool,
) -> list[list[int]]:
    """One batched pass. Teacher predictions are shifted, draft masks are not."""
    device = model.token_emb.weight.device
    lengths = [len(p) + len(s) for p, s in zip(prefixes, suffixes)]
    ids = torch.tensor([p + s + [0] * (size - n) for p, s, n in zip(prefixes, suffixes, lengths)],
                       device=device)
    starts = torch.tensor([len(p) for p in prefixes], device=device)[:, None]
    with valid_expert_rows(model, lengths, size):
        if draft:
            # Equivalent to the public diffusion suffix mask, with a different
            # end per row. Prefix queries cannot see the masks or right padding.
            pos = torch.arange(size, device=device)
            ends = torch.tensor(lengths, device=device)[:, None]
            visible_to = torch.where(pos < starts, pos + 1, ends)
            mask = pos < visible_to[:, None, :, None]
            out = model._run(ids, loops=1, mask=mask)
        else:
            out = model(ids, num_loops=2, mode="causal")
    width = max(map(len, suffixes)) + int(not draft)
    positions = starts - int(not draft) + torch.arange(width, device=device)
    rows = torch.arange(len(prefixes), device=device)[:, None]
    scores = out.logits[rows, positions.clamp_max(size - 1)]
    return phase9.greedy(scores).tolist()


@dataclass
class DecodeStats:
    proposed: int = 0
    accepted: int = 0
    verify_calls: int = 0
    verify_batches: int = 0
    ttft_ms: list[float] = field(default_factory=list)
    itl_ms: list[float] = field(default_factory=list)
    elapsed_sec: float = 0.0


@torch.no_grad()
def generate(
    verifier: Model, prompts: Tensor, method: str, drafter: Model | None = None,
    target_len: int = TARGET_LEN,
) -> tuple[list[list[int]], DecodeStats]:
    """Decode each row independently, batching the still-active requests."""
    if method not in (AR, LOOKUP, REPEAT, LOOPD) or (method == LOOPD) != (drafter is not None):
        raise ValueError("Only LoopD takes a neural drafter")
    if verifier.training or (drafter is not None and drafter.training):
        raise ValueError("Decoding requires eval mode")
    if prompts.ndim != 2 or not prompts.numel() or target_len < 0:
        raise ValueError("Expected nonempty [batch,time] prompts and a nonnegative token budget")
    prompt_len = prompts.size(1)
    size = prompt_len + target_len
    if size > verifier.config.max_seq_len:
        raise ValueError("Prompt and generation exceed the context window")
    stats = DecodeStats()
    device = verifier.token_emb.weight.device
    start = phase9.clock(device)
    sequences = prompts.tolist()
    previous = [start] * len(sequences)
    while live := [i for i, row in enumerate(sequences) if len(row) < size]:
        prefixes = [sequences[i] for i in live]
        widths = [min(K, size - len(p)) if method != AR else 0 for p in prefixes]
        if method == LOOPD:
            guesses = predictions(drafter, prefixes, [[MASK_ID] * w for w in widths],
                                  size, draft=True)
            guesses = [g[:w] for g, w in zip(guesses, widths)]
        elif method == AR:
            guesses = [[] for _ in live]
        else:
            propose = prompt_lookup if method == LOOKUP else repeat2
            guesses = [propose(p, w) for p, w in zip(prefixes, widths)]
        exact = predictions(verifier, prefixes, guesses, size, draft=False)
        stats.verify_batches += 1
        stats.verify_calls += len(live)
        committed = []
        for p, guess, tokens in zip(prefixes, guesses, exact):
            matched = 0
            for x, y in zip(guess, tokens):
                if x != y:
                    break
                matched += 1
            stats.proposed += len(guess)
            stats.accepted += matched
            # Add the correction at the first mismatch, or one bonus on a
            # full match. Never commit past the request's own output budget.
            count = min(matched + 1, size - len(p))
            p.extend(tokens[:count])
            committed.append(count)
        now = phase9.clock(device)
        for i, count in zip(live, committed):
            gap = (now - previous[i]) * 1000
            (stats.ttft_ms if stats.verify_batches == 1 else stats.itl_ms).append(gap)
            stats.itl_ms.extend([0.0] * (count - 1))
            previous[i] = now
    stats.elapsed_sec = phase9.clock(device) - start
    return [row[prompt_len:] for row in sequences], stats


def measure(
    verifier: Model, drafter: Model | None, method: str, prompts: Tensor, store: NVMeExpertStore,
) -> dict[str, Any]:
    store.clear_vram_cache()
    store.reset_stats()
    rows, stats = generate(verifier, prompts, method, drafter)
    io = store.get_stats()
    tokens = len(rows) * TARGET_LEN
    if (len(rows) != N_PROMPTS or any(len(r) != TARGET_LEN for r in rows)
            or len(stats.ttft_ms) != N_PROMPTS or len(stats.itl_ms) != tokens - N_PROMPTS):
        raise AssertionError("Incomplete continuation or timing trace")
    return dict(
        method=method, k=0 if method == AR else K, continuation_ids=rows,
        distinct_2=fmean(len(set(zip(r, r[1:]))) / (TARGET_LEN - 1) for r in rows),
        top1_repeat_ratio=fmean(max(Counter(r).values()) / TARGET_LEN for r in rows),
        unique_continuations=len(set(map(tuple, rows))),
        total_tokens=tokens, accepted_tokens=stats.accepted, proposed_tokens=stats.proposed,
        acceptance_rate=stats.accepted / stats.proposed if stats.proposed else 0.0,
        mean_tokens_per_verify=tokens / stats.verify_calls, verify_calls=stats.verify_calls,
        verify_batches=stats.verify_batches, store_stats=io, hit_rate=io["hit_rate"],
        nvme_mib_per_tok=io["nvme_bytes_read"] / (1024**2 * tokens),
        elapsed_sec=stats.elapsed_sec, tok_s=tokens / stats.elapsed_sec,
        ttft_ms=fmean(stats.ttft_ms),
        itl_p95_ms=torch.tensor(stats.itl_ms, dtype=torch.float64).quantile(0.95).item(),
    )


def compare(label: str, row: dict[str, Any], ar: dict[str, Any]) -> None:
    expected, actual = ar["continuation_ids"], row["continuation_ids"]
    if len(expected) != len(actual) or any(len(x) != len(y) for x, y in zip(expected, actual)):
        raise AssertionError(f"{label} continuation lengths differ")
    total = sum(len(x) for x in expected)
    mismatches = []
    for i, (x, y) in enumerate(zip(expected, actual)):
        for j, (a, b) in enumerate(zip(x, y)):
            if a != b:
                mismatches.append({"prompt": i, "token": j, "ar": a, "decoded": b})
    exact_pct = 100.0 * (total - len(mismatches)) / total if total else 100.0
    if exact_pct < 98.0:
        first = mismatches[0]
        raise AssertionError(
            f"{label} parity too low ({exact_pct:.2f}%): prompt {first['prompt']} token {first['token']} AR={first['ar']} decoded={first['decoded']}"
        )
    if mismatches:
        print(f"  [note] {label}: {len(mismatches)}/{total} FP16 tie mismatch(es) (exact={exact_pct:.2f}%)", flush=True)
    row.update(
        exact_match_pct=exact_pct,
        mismatch_count=len(mismatches),
        speedup_vs_ar=row["tok_s"] / ar["tok_s"],
    )


def attach_store(model: Model, store: NVMeExpertStore) -> Model:
    """Drop the resident bank references before casting the branch to FP16."""
    for block in model.blocks:
        moe = block.moe
        moe.w1 = moe.w2 = None
        moe.mode, moe.store = "nvme_tiered", store
    return model.half().eval().requires_grad_(False)


def benchmark(
    frozen: Model, adapted: Model, student: Model, prompts: Tensor,
    store: NVMeExpertStore, seed: int,
) -> tuple[dict[str, Any], float]:
    # A/C share one drafter and B/D another. The tied control separately
    # reproduces Phase 9's joint change of both routers and projections.
    conditions = {}
    probe = prompts[:2]
    before = verifier_probe(frozen, probe)
    for name, verifier, first, second in (
        ("FrozenV", frozen, A, B), ("AdaptedV", adapted, C, D),
    ):
        jobs = [(f"{name}_{m}", m, None) for m in (AR, LOOKUP, REPEAT)]
        jobs.extend([(first, LOOPD, frozen), (second, LOOPD, student)])
        if verifier is adapted:
            jobs.append((TIED, LOOPD, adapted))
        # Rotate timing order across seeds. References never enter decoding.
        offset = 2 * SEEDS.index(seed)
        for label, method, drafter in jobs[offset:] + jobs[:offset]:
            print(f"  Measuring {label}", flush=True)
            row = measure(verifier, drafter, method, prompts, store)
            row.update(verifier=name, reference=f"{name}_{AR}")
            conditions[label] = row
        for label, _, _ in jobs:
            compare(f"seed {seed} {label}", conditions[label], conditions[f"{name}_{AR}"])
    return conditions, check_frozen(before, verifier_probe(frozen, probe))


def run_seed(
    seed: int, config: ModelConfig, storage: StorageConfig, data: dict[str, Tensor], prompts: Tensor,
) -> dict[str, Any]:
    device = prompts.device
    start = phase9.clock(device)
    torch.manual_seed(seed)
    base = Model(config).to(device)
    # Phase 9 reseeds internally at each stage. Give each run disjoint stage
    # streams while preserving its objectives, replay mix and LR schedules.
    training = {"stage_seed_base": seed * 10}
    with patch.object(phase9, "SEED", seed * 10):
        training["ar"] = phase9.train(base, data, stage="ar", steps=AR_STEPS, lr=1e-3)
        training["align"] = phase9.train(base, data, stage="align", steps=ALIGN_STEPS, lr=1.5e-4)
    base.eval().requires_grad_(False)
    student, training["draft_only"] = adapt_drafter(base, data["wake_new_train"], seed * 10 + 3)

    # Export exactly once. Keep FP32 masters resident only through Sleep.
    frozen = fork_dense(base)
    store = NVMeExpertStore(storage)
    frozen.export_experts_to_store(store, free_vram=True)
    frozen.half()
    hot = phase9.wake_trace(frozen, store, data["wake_new_train"], MASK_ID)
    training["wake_train_accesses"] = len(store.io_trace)
    store.clear_vram_cache()
    store.reset_stats()
    with patch.object(phase9, "SEED", seed * 10):
        training["sleep"] = phase9.train(
            base, data, stage="sleep", steps=ADAPT_STEPS, lr=2e-3, hot=hot,
        )
    training["sleep"]["merged_projections"] = phase9.finalize_sleep(base)
    adapted = attach_store(base, store)
    attach_store(student, store)
    conditions, diff = benchmark(frozen, adapted, student, prompts, store, seed)
    return dict(seed=seed, training=training, conditions=conditions, frozen_nvme_max_diff=diff,
                elapsed_sec=phase9.clock(device) - start)


def estimate(values: list[float]) -> dict[str, Any]:
    """Two-sided t interval over independent training seeds, df=2."""
    if len(values) != 3:
        raise ValueError("The t critical value requires exactly three independent runs")
    mean, std = fmean(values), stdev(values)
    radius = 4.30265272975 * std / math.sqrt(3)
    return dict(mean=mean, std=std, ci95=[mean - radius, mean + radius])


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    cells = [run["conditions"] for run in runs]
    return {
        label: {key: estimate([c[label][key] for c in cells]) for key in METRICS}
        for label in cells[0]
    }


def summarize(summary: dict[str, Any]) -> None:
    print("\nMean +/- sample SD across seeds (ratios are fractions, exact in %)")
    for columns in (
        ("exact_match_pct", "distinct_2", "top1_repeat_ratio", "unique_continuations",
         "acceptance_rate", "mean_tokens_per_verify", "verify_calls"),
        ("verify_batches", "hit_rate", "nvme_mib_per_tok", "tok_s", "ttft_ms",
         "itl_p95_ms", "speedup_vs_ar"),
    ):
        widths = [max(16, len(k)) for k in columns]
        print(f"\n{'Condition':31} " + " ".join(f"{k:>{w}}" for k, w in zip(columns, widths)))
        for label, row in summary.items():
            fields = []
            for k, w in zip(columns, widths):
                precision = 3 if k in ("distinct_2", "top1_repeat_ratio", "acceptance_rate",
                                       "hit_rate", "nvme_mib_per_tok") else 2
                value = f"{row[k]['mean']:.{precision}f}+/-{row[k]['std']:.{precision}f}"
                fields.append(value.rjust(w))
            print(f"{label:31} " + " ".join(fields))


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 10B needs BF16-capable CUDA. Use --self-test for CPU checks.")
    from experiments import run_phase5b_nlp_dloop as nlp

    start = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    config = ModelConfig(
        vocab_size=4096, max_seq_len=PROMPT_LEN + TARGET_LEN, d_model=512, n_heads=8,
        n_layers=2, num_experts=32, top_k=2, d_ff=2048, default_loops=2, dtype="float32",
    )
    storage = StorageConfig(
        store_dir=str(DATA_DIR / "experts" / "phase10_validation"), max_vram_experts=32,
        eviction_policy="lru", dtype="float16", pinned_buffer=True, record_io_trace=True,
    )
    tok, data = nlp.load_data(device)
    prompts = data["wake_new_eval"][:N_PROMPTS, :PROMPT_LEN]
    if prompts.shape != (N_PROMPTS, PROMPT_LEN) or nlp.MASK_ID != MASK_ID:
        raise ValueError("Incomplete Wake evaluation or incompatible tokenizer")
    gpu = torch.cuda.get_device_name(device)
    runs = []
    for seed in SEEDS:
        print(f"Phase 10B | {gpu} | seed {seed} | FP16 NVMe LRU 32/64", flush=True)
        run = run_seed(seed, config, storage, data, prompts)
        for row in run["conditions"].values():
            row["sample_text"] = tok.decode(row["continuation_ids"][0], skip_special_tokens=False)
        runs.append(run)
    summary = aggregate(runs)
    report = dict(
        gpu=gpu, torch_version=str(torch.__version__), seeds=SEEDS, model=config.to_dict(),
        storage=storage.to_dict(), split_sizes={k: len(v) for k, v in data.items()},
        corpora=dict(base="TinyShakespeare", wake="WikiText-2 valid + test", tokenizer="BPE-4096",
                     split_seed=nlp.SEED), prompt_ids=prompts.tolist(),
        protocol=dict(
            prompt_len=PROMPT_LEN, target_len=TARGET_LEN, batch_size=N_PROMPTS, k=K,
            training="Phase 9 FP32/BF16 AR, alignment and joint Sleep with replay and router affinity.",
            draft="Rank 16 alpha 32 LoRA on the aligned copy, Wake-only Phase 9 distillation "
                  "from frozen two-loop logits. Merged solely into the one-loop drafter.",
            matrix="A/C use the aligned drafter, B/D use the same Wake-adapted drafter. "
                   "A/B verify with aligned weights, C/D and the tied Phase 9 control with Sleep.",
            decoding="FP16 full-prefix greedy, IDs >= 5, two-loop causal verifier, no KV cache. "
                     "One batch with independent commits and removal of finished requests.",
            io="Cold shared LRU per method. File reads include OS cache hits. Padding never routes.",
            verify_calls="Sum of active requests over passes. verify_batches counts GPU forwards.",
            mean_tokens_per_verify="Output tokens divided by request-level verify_calls.",
            acceptance_rate="Accepted prefix IDs / proposed IDs, zero for AR.",
            timing="Synchronized wall time including proposals, host transfers and I/O. "
                   "tok_s is batch throughput. TTFT averages first delivery per request. "
                   "ITL p95 pools subsequent per-request gaps with zeros within a burst.",
            diversity="Mean within-continuation unique bigram and most frequent ID fractions. "
                      "unique_continuations counts distinct full ID sequences out of 16.",
            statistics="Three seed means, sample SD and two-sided Student t 95% CI (df=2). "
                       "Speedups use each seed's paired AR baseline.",
        ),
        runs=runs, summary=summary, elapsed_sec=time.perf_counter() - start,
    )
    path = RESULTS_DIR / "phase10_validation_report.json"
    save_report(report, path)
    summarize(summary)
    print(f"Saved {path} in {report['elapsed_sec']:.1f}s", flush=True)


def self_test() -> None:
    """Exercise real model branches and irregular commits without data or disk I/O."""
    torch.set_num_threads(1)
    torch.manual_seed(10)
    cfg = ModelConfig(vocab_size=16, max_seq_len=80, d_model=16, n_heads=2, n_layers=2,
                      d_ff=32, num_experts=4, default_loops=2, dtype="float32")
    frozen = Model(cfg).eval().requires_grad_(False)
    wake = torch.randint(5, cfg.vocab_size, (6, cfg.max_seq_len))
    prompts = wake[:, :10]
    before = verifier_probe(frozen, prompts)
    original = copy.deepcopy(frozen.state_dict())
    student, info = adapt_drafter(frozen, wake, 42, steps=2, batch_size=3)
    if torch.equal(student.lm_head.weight, frozen.lm_head.weight):
        raise AssertionError("The draft adapter did not change the student")
    if any(not torch.equal(v, original[k]) for k, v in frozen.state_dict().items()):
        raise AssertionError("A frozen parameter changed")
    if prompt_lookup([5, 6, 7, 8, 9, 10, 5, 6], 4) != [7, 8, 9, 10]:
        raise AssertionError("Bigram lookup failed")
    if prompt_lookup([5, 6], 4) != [5, 6, 5, 6] or repeat2([7], 3) != [7, 7, 7]:
        raise AssertionError("Repetition fallback failed")

    # Cross-check the batched baseline against independent unpadded AR.
    ar, _ = generate(frozen, prompts, AR, target_len=9)
    oracle = [phase9.ar_generate(frozen, p, 9)[0].tolist() for p in prompts.split(1)]
    if ar != oracle:
        raise AssertionError("Batched AR differs from independent greedy AR")
    for label, method, drafter in (
        (LOOKUP, LOOKUP, None), (REPEAT, REPEAT, None), (A, LOOPD, frozen), (B, LOOPD, student),
    ):
        rows, stats = generate(frozen, prompts, method, drafter, target_len=9)
        if rows != ar or len(stats.ttft_ms) != len(prompts) or len(stats.itl_ms) != 8 * len(prompts):
            raise AssertionError(f"{label} parity or timing failed")
        print(f"{label} 100.0% ({len(prompts) * 9} IDs)")
    diff = check_frozen(before, verifier_probe(frozen, prompts))
    print(f"Frozen verifier max_diff={diff} (training probe {info['verifier_max_diff']})")

    # Tied logits force ID 5. One row accepts 4+bonus then a short tail,
    # the other rejects token zero before settling into the same sequence.
    constant = fork_dense(frozen)
    constant.lm_head.weight.zero_()
    mixed = torch.tensor([[5, 5], [6, 5]])
    out, stats = generate(constant, mixed, REPEAT, target_len=8)
    if (out != [[5] * 8] * 2 or stats.verify_calls != 5 or stats.verify_batches != 3
            or stats.accepted != 13 or stats.proposed != 17):
        raise AssertionError("Incorrect prefix acceptance, correction, bonus or tail")
    print("CPU self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run fast CPU checks only")
    if parser.parse_args().self_test:
        self_test()
    else:
        main()
