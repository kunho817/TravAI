"""Phase 2: retention, acquisition and expert I/O before and after Sleep."""
from __future__ import annotations

import gc
import math
import random
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travai.config import DATA_DIR, EXPERT_STORE_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.dataset import Sample, SpecialTokens as T
from travai.model import TravAIMoEModel
from travai.sleep_consolidation import SleepConfig, compute_breakeven_queries, run_sleep_phase
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import TelemetryTracker, save_report


SEED = 2026
PROMPT_LEN = 6
SEQ_LEN = 11
GEN_TOKENS = SEQ_LEN - PROMPT_LEN  # Four answer symbols and EOS.
MIN_BASE_ACC = 0.85
HIGH = "wake_new_high_reuse"
LOW = "wake_new_low_reuse"
EVAL_SPLITS = ("base_val", HIGH, LOW, "holdout_novel")
POLICIES = ("lru", "lfu")
STAGES = ("Wake 1 Baseline", "Sleep LoRA Only", "Sleep LoRA + I/O-Aware Router")
TRACE_PATH = DATA_DIR / "io_trace_phase2_high_reuse_c32_lru.json"
CHECKPOINT = DATA_DIR / "checkpoints" / "phase2_base.pt"
REPORT_PATH = RESULTS_DIR / "phase2_sleep_report.json"


def build_phase2_datasets(seed: int = SEED) -> dict[str, list[Sample]]:
    """Build symbolic records with a lookup, a class rule and a domain-specific tag.

    The key token is a synonym for the same request. Validation holds out one
    synonym per base query. Novel queries withhold entire domain/entity pairs
    but reuse known dictionaries, so generalization can change after Sleep.
    """
    rng = random.Random(seed)
    splits: dict[str, list[Sample]] = {name: [] for name in ("base_train", *EVAL_SPLITS)}
    # Two families of domains have different entity-to-value permutations.
    dictionaries = [rng.sample(range(20), 20) for _ in range(2)]
    tags = rng.sample(range(96, 112), 16)

    def sample(d: int, entity: int, task: int, alias: int, value: int) -> Sample:
        group = value % 4
        # Chain queries follow the successor edge before looking up the result.
        result = (group + task) % 4
        return Sample(
            tokens=[
                T.BOS, (T.Q_FACT, T.Q_CHAIN)[task], 16 + d, 264 + entity, 24 + alias, T.ANS,
                48 + value, 80 + group, 88 + result, tags[2 * d + task], T.EOS,
            ],
            prompt_len=PROMPT_LEN, domain_id=16 + d, task_type=("fact", "chain")[task],
        )

    hot: list[Sample] = []
    for d in range(8):
        for entity, value in enumerate(dictionaries[d % 2]):
            for task in range(2):
                reserved = rng.randrange(9)
                query = sample(d, entity, task, reserved, value)
                if entity % 5 == d % 5:
                    splits["holdout_novel"].append(query)
                    continue
                splits["base_val"].append(query)
                splits["base_train"].extend(
                    sample(d, entity, task, alias, value) for alias in range(9) if alias != reserved
                )

        # New entities have fresh value symbols, never positive targets during
        # pretraining. The remaining three symbols still obey the base rules.
        for entity_start, value_start, target in ((20, 20, hot), (68, 26, splits[LOW])):
            for i, value in enumerate(rng.sample(range(6), 6)):
                entity = entity_start + 6 * d + i
                target.append(sample(d, entity, i % 2, rng.randrange(9), value_start + value))

    # Guarantee coverage of the tail, then draw the other 144 queries by rank.
    rng.shuffle(hot)
    weights = [1 / rank for rank in range(1, len(hot) + 1)]
    splits[HIGH] = hot + rng.choices(hot, weights=weights, k=192 - len(hot))
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


@torch.no_grad()
def eval_exact_match(model: TravAIMoEModel, samples: list[Sample], device: torch.device) -> float:
    """Fast resident validation for training and the Sleep retention gate only.

    By causality, every greedy prediction matches iff every target-conditioned
    prediction matches, including the final EOS.
    """
    was_training = model.training
    model.eval()
    try:
        rows = torch.tensor([s["tokens"] for s in samples], device=device)
        correct = 0
        for batch in rows.split(64):
            logits = model(batch[:, :-1]).logits[:, PROMPT_LEN - 1:]
            correct += (logits.argmax(-1) == batch[:, PROMPT_LEN:]).all(1).sum().item()
        return correct / len(samples)
    finally:
        model.train(was_training)


def train_base_model(
    model: TravAIMoEModel, splits: dict[str, list[Sample]], device: torch.device,
    steps: int = 400, batch_size: int = 64, lr: float = 8e-4,
) -> dict[str, Any]:
    """Use dense FP32 master weights and BF16 compute on Ampere."""
    train = torch.tensor([s["tokens"] for s in splits["base_train"]], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    model.train()
    history = []
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    batches = iter(())
    for step in range(1, steps + 1):
        if (idx := next(batches, None)) is None:
            batches = iter(torch.randperm(len(train), device=device).split(batch_size))
            idx = next(batches)
        batch = train.index_select(0, idx)
        scale = min(step / 15, 1.0) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = lr * scale
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch[:, :-1])
            logits = out.logits[:, PROMPT_LEN - 1:]
            ce = F.cross_entropy(logits.flatten(0, 1), batch[:, PROMPT_LEN:].reshape(-1))
            loss = ce + 0.01 * out.aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == steps:
            acc = eval_exact_match(model, splits["base_val"], device)
            history.append({"step": step, "ce_loss": ce.item(), "base_acc": acc})
            print(f"[Pretrain] {step:3d}/{steps}  CE {ce.item():.4f}  base EM {acc:.2%}", flush=True)
            if acc >= 0.98:
                break

    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if acc < MIN_BASE_ACC:
        raise RuntimeError(f"Base EM {acc:.2%} below {MIN_BASE_ACC:.0%} after {step} steps")
    return {"steps": step, "batch_size": batch_size, "lr": lr, "train_sec": elapsed,
            "base_acc": acc, "history": history}


@torch.inference_mode()
def benchmark_split(
    model: TravAIMoEModel, samples: list[Sample], device: torch.device,
    store: NVMeExpertStore, stage: str, split: str,
) -> dict[str, Any]:
    """Cold expert cache per split, warm across queries. Count prefill once."""
    model.eval()
    store.clear_vram_cache()
    store.reset_stats()
    prompts = torch.tensor([s["tokens"][:PROMPT_LEN] for s in samples], device=device)
    tracker = TelemetryTracker(device)
    policy = store.config.eviction_policy
    tracker.start_run(f"{stage} / {policy} / {split}", {
        "stage": stage, "split": split, "storage": store.config.to_dict(),
        "num_queries": len(samples), "tokens_per_query": GEN_TOKENS,
    })
    ttft = []
    query_ms = []
    correct = 0
    unique = {}

    def on_token(step: int, ms: float) -> None:
        tracker.record_token_latency(ms)
        if step == 0:
            ttft.append(ms)
            query_ms.append(0.0)
        query_ms[-1] += ms

    for prompt, sample in zip(prompts.split(1), samples):
        # A fixed budget prevents early EOS errors from reducing the I/O bill.
        generated = model.generate(
            prompt, max_new_tokens=GEN_TOKENS, eos_id=None, on_token_callback=on_token,
        )
        tokens = sample["tokens"]
        match = generated[0, PROMPT_LEN:].tolist() == tokens[PROMPT_LEN:]
        correct += match
        unique[tuple(tokens[:PROMPT_LEN])] = match

    stats = store.get_stats()
    report = tracker.finish_run(stats, accuracy=correct / len(samples), extra={
        "unique_queries": len(unique), "unique_acc": sum(unique.values()) / len(unique),
        "median_ttft_ms": median(ttft),
        "p95_query_ms": sorted(query_ms)[math.ceil(0.95 * len(query_ms)) - 1],
        "nvme_bytes_per_query": stats["nvme_bytes_read"] / len(samples),
    })
    if (report["total_tokens"] != GEN_TOKENS * len(samples)
            or len(store.io_trace) != stats["hits"] + stats["misses"]
            or sum(row[4] for row in store.io_trace if not row[3]) != stats["nvme_bytes_read"]
            or not stats["misses"]):
        raise RuntimeError(f"Inconsistent token or expert I/O accounting in {report['name']}")
    report["nvme_mb_per_tok"] = report["nvme_bytes_per_token"] / 2**20
    print(f"[{stage} / {policy.upper()}] {split:20s}  EM {report['accuracy']:6.2%}  "
          f"hit {report['cache_hit_rate']:6.2%}  {report['nvme_mb_per_tok']:5.2f} MiB/tok  "
          f"{report['tokens_per_sec']:5.1f} tok/s", flush=True)
    return report


def benchmark_wake(
    model: TravAIMoEModel, splits: dict[str, list[Sample]], device: torch.device, stage: str,
) -> tuple[dict[str, Any], list[tuple]]:
    """Export once per arm, then replay the same query order under both policies."""
    model.zero_grad(set_to_none=True)
    model.half().eval()
    runs = {}
    trace = []
    for policy in POLICIES:
        store = NVMeExpertStore(StorageConfig(
            store_dir=str(EXPERT_STORE_DIR / "phase2"), max_vram_experts=32,
            eviction_policy=policy, dtype="float16", pinned_buffer=True, record_io_trace=True,
        ))
        if policy == POLICIES[0]:
            model.export_experts_to_store(store, free_vram=True)
            if len(store.metadata) != 128 or store.get_stats()["total_store_bytes"] != 512 * 2**20:
                raise RuntimeError("Expected 128 FP16 experts totaling 512 MiB")
        else:
            for block in model.blocks:
                block.moe.store = store
        gc.collect()
        torch.cuda.empty_cache()
        runs[policy] = {}
        for split in EVAL_SPLITS:
            runs[policy][split] = benchmark_split(model, splits[split], device, store, stage, split)
            if stage == STAGES[0] and policy == "lru" and split == HIGH:
                # Copy before reset_stats() and never expose evaluation-only traffic to Sleep.
                trace = store.io_trace.copy()
                store.export_io_trace(TRACE_PATH)
        store.clear_vram_cache()
    return runs, trace


def compare(
    baseline: dict[str, Any], current: dict[str, Any], sleep: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare only like-for-like high-reuse workloads under the same policy."""
    hot = current[HIGH]
    drop = baseline["base_val"]["accuracy"] - current["base_val"]["accuracy"]
    gate = breakeven = None
    if sleep is not None:
        gate = sleep["gate_passed"] and drop <= sleep["config"]["max_forgetting_drop"]
        breakeven = compute_breakeven_queries(
            sleep["adapter_bytes"], sleep["sleep_sec"],
            baseline[HIGH]["nvme_bytes_per_token"], hot["nvme_bytes_per_token"],
            tokens_per_query=GEN_TOKENS,
        )
    return {
        "base_acc": current["base_val"]["accuracy"], "base_drop": drop,
        "new_high_acc": hot["accuracy"], "new_high_unique_acc": hot["extra"]["unique_acc"],
        "new_low_acc": current[LOW]["accuracy"], "holdout_acc": current["holdout_novel"]["accuracy"],
        "cache_hit_rate": hot["cache_hit_rate"], "nvme_mb_per_tok": hot["nvme_mb_per_tok"],
        "tokens_per_sec": hot["tokens_per_sec"], "p95_ms": hot["p95_token_ms"],
        "peak_vram_mb": hot["peak_vram_mb"], "gate_passed": gate, "breakeven": breakeven,
    }


def print_comparison(comparison: dict[str, Any]) -> None:
    for policy, columns in comparison.items():
        print(f"\n{policy.upper()} c=32/128 | High-reuse performance | MiB | N* in queries")
        print(f"{'Metric':<21}" + "".join(f"{stage:>31}" for stage in STAGES))
        print("-" * (21 + 31 * len(STAGES)))
        for key, label, fmt in (
            ("base_acc", "base_acc", ".2%"), ("new_high_acc", "new_high_acc", ".2%"),
            ("new_high_unique_acc", "high EM (unique)", ".2%"),
            ("new_low_acc", "new_low_acc", ".2%"), ("holdout_acc", "holdout_acc", ".2%"),
            ("cache_hit_rate", "cache_hit_rate", ".2%"), ("nvme_mb_per_tok", "nvme_mb_per_tok", ".3f"),
            ("tokens_per_sec", "tok/s", ".1f"), ("p95_ms", "p95_ms", ".2f"),
            ("peak_vram_mb", "peak VRAM (MiB)", ".1f"),
            ("gate_passed", "gate_passed", ""), ("breakeven", "N* (adapter I/O)", ""),
        ):
            cells = []
            for stage in STAGES:
                value = columns[stage][key]
                if value is None:
                    cell = "-"
                elif key == "breakeven":
                    n = value["breakeven_queries"]
                    cell = str(n) if n is not None else "no savings"
                else:
                    cell = format(value, fmt)
                cells.append(f"{cell:>31}")
            print(f"{label:<21}" + "".join(cells))


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 2 requires CUDA with BF16 support")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    splits = build_phase2_datasets(SEED)
    config = ModelConfig(
        vocab_size=512, max_seq_len=SEQ_LEN, d_model=512, n_heads=8, n_layers=4,
        num_experts=32, top_k=2, d_ff=2048, dtype="float32",
    )
    gpu = torch.cuda.get_device_name(device)
    print(f"TravAI Phase 2 | {gpu} | FP16 experts | {EXPERT_STORE_DIR / 'phase2'}", flush=True)
    model = TravAIMoEModel(config).to(device)
    train_info = train_base_model(model, splits, device)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": config.to_dict(), "state_dict": model.state_dict(),
                "seed": SEED, "train_info": train_info}, CHECKPOINT)
    print(f"Base trained in {train_info['train_sec']:.1f}s. Saved {CHECKPOINT}", flush=True)

    baseline, trace = benchmark_wake(model, splits, device, STAGES[0])
    del model
    for policy in POLICIES:
        if baseline[policy]["base_val"]["accuracy"] < MIN_BASE_ACC:
            raise RuntimeError(f"{policy} FP16 Wake 1 base accuracy below {MIN_BASE_ACC:.0%}")
        if baseline[policy][HIGH]["accuracy"] != 0:
            raise RuntimeError(f"{policy} Wake 1 already answers some new high-reuse facts")

    runs = {STAGES[0]: baseline}
    sleep_results = {}
    for stage, router in zip(STAGES[1:], (False, True)):
        # Materialize a fresh model directly from the same unmodified FP32 checkpoint.
        state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
        with torch.device("meta"):
            model = TravAIMoEModel(ModelConfig(**state["model_config"]))
        model.load_state_dict(state["state_dict"], assign=True)
        del state
        torch.manual_seed(SEED)  # Identical adapter initialization and replay samples.
        cfg = SleepConfig(enable_lora=True, enable_router_opt=router, lambda_io=0.06)
        result = run_sleep_phase(
            model=model, wake_experiences=splits[HIGH], base_replay=splits["base_train"],
            base_val=splits["base_val"], io_trace=trace, device=device, cfg=cfg,
            eval_fn=eval_exact_match,
        )
        sleep_results[stage] = {**result, "config": cfg.to_dict()}
        print(f"[{stage}] {result['sleep_sec']:.1f}s  candidate base EM "
              f"{result['post_base_acc']:.2%}  gate_passed={result['gate_passed']}", flush=True)
        runs[stage], _ = benchmark_wake(model, splits, device, stage)
        del model

    comparison = {
        policy: {stage: compare(baseline[policy], runs[stage][policy], sleep_results.get(stage))
                 for stage in STAGES}
        for policy in POLICIES
    }
    print_comparison(comparison)
    save_report({
        "seed": SEED, "gpu_name": gpu, "torch_version": torch.__version__,
        "model_config": config.to_dict(), "checkpoint": CHECKPOINT, "train_info": train_info,
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "wake1_trace": {"path": TRACE_PATH, "policy": "lru", "split": HIGH, "accesses": len(trace)},
        "protocol": {
            "comparison_workload": HIGH, "inference_dtype": "float16",
            "exact_match": "Greedy, four answer tokens plus EOS",
            "cache": "Cold expert cache per split. OS page cache is uncontrolled.",
            "io": "Expert file payload reads, including OS-cached reads. MB fields use MiB.",
            "latency": "Synchronized per generated token, including prompt prefill in token one.",
            "gate": "Sleep retention gate and deployed FP16 base drop within threshold",
            "breakeven": "Queries to offset adapter bytes only. Null count means no savings.",
        },
        "sleep": sleep_results, "runs": runs, "comparison": comparison,
    }, REPORT_PATH)
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
