"""TravAI Phase 4: Full 2^3=8 Factorial Integration (Sleep x NVMe Tiering x Looped Block Diffusion)."""
from __future__ import annotations

import copy
import gc
import json
import random
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travai.block_diffusion import LoopedBlockDiffusionMoE
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.dataset import SpecialTokens
from travai.sleep_consolidation import (
    compute_io_affinity_loss,
    inject_sleep_lora,
    restore_sleep_state,
    select_hot_experts_from_trace,
    snapshot_sleep_state,
)
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import TelemetryTracker, save_report

PROMPT_LEN = 6
TARGET_LEN = 16
SEQ_LEN = PROMPT_LEN + TARGET_LEN
CACHE_SLOTS = 32
EVAL_SPLITS = ("base_val", "wake_new_high", "holdout_novel")


def _make_sequence(task_code: int, domain: int, pair: int) -> list[int]:
    """4-round compositional state machine (16 target tokens).

    task_code 0 (Q_FACT) and 1 (Q_CHAIN) are base rules trained in Pretrain.
    task_code 2 (Q_COPY) is a brand-new Wake-phase rule (0% EM before Sleep).
    """
    a, b = divmod(pair, 12)
    tok_task = (int(SpecialTokens.Q_FACT), int(SpecialTokens.Q_CHAIN), int(SpecialTokens.Q_COPY))[task_code]
    tokens = [int(SpecialTokens.BOS), tok_task, 16 + domain, 24 + a, 36 + b, int(SpecialTokens.ANS)]
    cursor = domain
    for base in range(48, 240, 48):
        if task_code < 2:
            cursor = (cursor + 1 + task_code) % 8
            a, b = (a + 1) % 12, (b + 5) % 12
        else:
            cursor = (cursor + 3) % 8
            a, b = (a + 7) % 12, (b + 3) % 12
        tag = 4 * (a % 4) + (b % 4)
        tokens.extend((base + cursor, base + 8 + a, base + 20 + b, base + 32 + tag))
    return tokens


def build_phase4_datasets(seed: int = 2026) -> dict[str, list[list[int]]]:
    rng = random.Random(seed)
    base_train: list[list[int]] = []
    base_val: list[list[int]] = []
    holdout_novel: list[list[int]] = []

    for domain in range(8):
        for task_code in (0, 1):
            pairs = rng.sample(range(144), 134)
            base_train.extend(_make_sequence(task_code, domain, p) for p in pairs[:128])
            base_val.extend(_make_sequence(task_code, domain, p) for p in pairs[128:131])
            holdout_novel.extend(_make_sequence(task_code, domain, p) for p in pairs[131:134])

    # Wake new high-reuse: 16 unique novel-rule prompts repeated in bursts (48 queries)
    wake_new_train: list[list[int]] = []
    wake_new_eval_unique: list[list[int]] = []
    for domain in range(8):
        pairs = rng.sample(range(144), 24)
        wake_new_train.extend(_make_sequence(2, domain, p) for p in pairs[:22])
        wake_new_eval_unique.extend(_make_sequence(2, domain, p) for p in pairs[22:24])
    rng.shuffle(wake_new_eval_unique)
    wake_new_high = [s for s in wake_new_eval_unique for _ in range(3)]  # 48 burst queries

    rng.shuffle(base_train)
    rng.shuffle(base_val)
    rng.shuffle(holdout_novel)
    rng.shuffle(wake_new_train)
    return {
        "base_train": base_train,
        "base_val": base_val[:48],
        "wake_new_train": wake_new_train,
        "wake_new_high": wake_new_high[:48],
        "holdout_novel": holdout_novel[:48],
    }


def pretrain_model(
    model: LoopedBlockDiffusionMoE,
    train_seqs: list[list[int]],
    device: torch.device,
    *,
    is_diffusion: bool,
    steps: int = 220,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = random.Random(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(1, steps + 1):
        batch = torch.tensor(rng.choices(train_seqs, k=batch_size), dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_diffusion:
                ce, aux = model.compute_diffusion_loss(
                    batch, prompt_len=PROMPT_LEN, mask_id=int(SpecialTokens.MASK)
                )
            else:
                out = model(batch, mode="causal", return_aux=True)
                shift_logits = out.logits[:, PROMPT_LEN - 1 : -1, :].contiguous()
                shift_labels = batch[:, PROMPT_LEN:].contiguous()
                ce = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                aux = out.aux_loss if out.aux_loss is not None else torch.tensor(0.0, device=device)
            loss = ce + 0.02 * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(ce.item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "steps": steps,
        "initial_ce": round(losses[0], 4),
        "final_ce": round(sum(losses[-10:]) / 10, 4),
        "train_sec": round(time.perf_counter() - t0, 2),
    }


def _p_reuse_lt_c(accesses: Iterable[tuple[int, int]], c: int = CACHE_SLOTS) -> float:
    """The zero-based position in the global MRU stack is the exact reuse distance."""
    stack: list[tuple[int, int]] = []
    below = total = 0
    for key in accesses:
        total += 1
        try:
            distance = stack.index(key)
        except ValueError:
            pass  # Cold access: infinite distance, still counted in total.
        else:
            below += distance < c
            stack.pop(distance)
        stack.insert(0, key)
    return below / total if total else 0.0


def _resident_accesses(
    routes: list[tuple[int, torch.Tensor]], top_k: int,
) -> Iterator[tuple[int, int]]:
    """Mirror TieredMoELayer dispatch for each invocation, including shared loops."""
    for layer, scores in routes:
        ids = scores.float().topk(top_k, dim=-1).indices.flatten().tolist()
        # Single-token AR preserves rank. Prefill and diffusion group by expert ID.
        if scores.size(0) > 1:
            ids = sorted(set(ids))
        for expert in ids:
            yield layer, expert


def evaluate_suite(
    *,
    label: str,
    model: LoopedBlockDiffusionMoE,
    datasets: dict[str, list[list[int]]],
    device: torch.device,
    is_diffusion: bool,
    denoise_steps: int = 2,
    store: NVMeExpertStore | None = None,
    config_meta: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    split_results: dict[str, dict[str, Any]] = {}

    for split_name in EVAL_SPLITS:
        seqs = datasets[split_name]
        if store is not None:
            store.clear_vram_cache()
            store.reset_stats()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        tracker = TelemetryTracker()
        tracker.start_run(f"{label}__{split_name}", {**config_meta, "split": split_name})

        exact_hits = 0
        tok_hits = 0
        tok_total = 0
        eu_list: list[float] = []
        ov_list: list[float] = []

        # Keep raw resident router outputs in execution order. Defer top-k and
        # host transfers until after timing, without merging recurrent passes.
        routes: list[tuple[int, torch.Tensor]] = []

        def capture(router: torch.nn.Module, _args: tuple, scores: torch.Tensor) -> None:
            routes.append((layers[router], scores))

        with torch.no_grad(), ExitStack() as hooks:
            if store is None:
                layers = {block.moe.router: block.moe.layer_idx for block in model.blocks}
                for router in layers:
                    hooks.enter_context(router.register_forward_hook(capture))
            for seq in seqs:
                prompt = torch.tensor([seq[:PROMPT_LEN]], dtype=torch.long, device=device)
                target = seq[PROMPT_LEN:]
                if is_diffusion:
                    full_ids, diag = model.generate_block_diffusion(
                        prompt,
                        block_size=TARGET_LEN,
                        denoise_steps=denoise_steps,
                        mask_id=int(SpecialTokens.MASK),
                    )
                    # Record per-committed-token amortized latency
                    step_lats = diag.get("step_latencies_ms") or []
                    total_ms = sum(step_lats)
                    per_tok = total_ms / max(1, TARGET_LEN)
                    for _ in range(TARGET_LEN):
                        tracker.record_token_latency(per_tok)
                else:
                    def _on_tok(_idx: int, step_ms: float) -> None:
                        tracker.record_token_latency(step_ms)

                    full_ids, diag = model.generate_ar(
                        prompt,
                        max_new_tokens=TARGET_LEN,
                        on_token_callback=_on_tok,
                    )

                pred = full_ids[0, PROMPT_LEN : PROMPT_LEN + TARGET_LEN].tolist()
                if pred == target:
                    exact_hits += 1
                tok_hits += sum(1 for p, t in zip(pred, target) if p == t)
                tok_total += len(target)
                eu_list.append(float(diag.get("mean_unique_experts_per_step", 0.0)))
                ov_list.append(float(diag.get("mean_step_overlap_rate", 0.0)))

        em = exact_hits / max(1, len(seqs))
        tok_acc = tok_hits / max(1, tok_total)
        store_stats = store.get_stats() if store is not None else None
        rep = tracker.finish_run(
            store_stats=store_stats,
            accuracy=em,
            extra={
                "token_acc": round(tok_acc, 4),
                "mean_unique_experts_per_step": round(sum(eu_list) / max(1, len(eu_list)), 2),
                "mean_step_overlap_rate": round(sum(ov_list) / max(1, len(ov_list)), 4),
            },
        )
        if store is None:
            if seqs and not routes:
                raise RuntimeError(f"Empty resident routing trace for {label}/{split_name}")
            accesses = _resident_accesses(routes, model.config.top_k)
        else:
            if (seqs and not store.io_trace) or len(store.io_trace) != store.hit_count + store.miss_count:
                raise RuntimeError(f"Incomplete expert trace for {label}/{split_name}")
            accesses = ((row[1], row[2]) for row in store.io_trace)
        rep["extra"]["p_reuse_lt_c"] = _p_reuse_lt_c(accesses)
        routes.clear()
        split_results[split_name] = rep

    return split_results


@torch.no_grad()
def _wake_train_hot_experts(
    model: LoopedBlockDiffusionMoE,
    store: NVMeExpertStore,
    wake_train: list[list[int]],
    device: torch.device,
    *,
    is_diffusion: bool,
    hot_per_layer: int,
) -> dict[int, list[int]]:
    """Freeze Sleep targets from a dedicated cold pass before any split evaluation."""
    model.eval()
    store.clear_vram_cache()
    store.reset_stats()
    for seq in wake_train:
        prompt = torch.tensor([seq[:PROMPT_LEN]], dtype=torch.long, device=device)
        if is_diffusion:
            model.generate_block_diffusion(
                prompt, block_size=TARGET_LEN, denoise_steps=2, mask_id=int(SpecialTokens.MASK)
            )
        else:
            model.generate_ar(prompt, max_new_tokens=TARGET_LEN)
    if not store.io_trace or len(store.io_trace) != store.hit_count + store.miss_count:
        raise RuntimeError("Empty or incomplete wake_train routing trace")
    return select_hot_experts_from_trace(
        store.io_trace,
        n_layers=len(model.blocks),
        num_experts=model.config.num_experts,
        hot_per_layer=hot_per_layer,
    )


def run_sleep_consolidation_p4(
    model: LoopedBlockDiffusionMoE,
    datasets: dict[str, list[list[int]]],
    hot_experts: dict[int, list[int]],
    device: torch.device,
    *,
    is_diffusion: bool,
    steps: int = 160,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    lambda_io: float = 0.25,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = random.Random(seed + 77)
    # Must train in resident FP32 master weights for LoRA + Router
    model = model.float().to(device)
    adapter_params, adapter_bytes = inject_sleep_lora(model, rank=16, alpha=32.0)

    # Unfreeze routers for I/O-Aware Router optimization
    for blk in model.blocks:
        for p in blk.moe.router.parameters():
            p.requires_grad = True

    pre_snap = snapshot_sleep_state(model)
    hot_per_layer = len(hot_experts[0])

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    model.train()
    t0 = time.perf_counter()
    ce_hist: list[float] = []
    io_hist: list[float] = []

    half = batch_size // 2
    for _ in range(steps):
        batch_seqs = rng.choices(datasets["wake_new_train"], k=half) + rng.choices(
            datasets["base_train"], k=batch_size - half
        )
        batch = torch.tensor(batch_seqs, dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_diffusion:
                ce, _aux = model.compute_diffusion_loss(
                    batch, prompt_len=PROMPT_LEN, mask_id=int(SpecialTokens.MASK)
                )
            else:
                out = model(batch, mode="causal", return_aux=False)
                shift_logits = out.logits[:, PROMPT_LEN - 1 : -1, :].contiguous()
                shift_labels = batch[:, PROMPT_LEN:].contiguous()
                ce = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            io_loss = compute_io_affinity_loss(model, batch, hot_experts)
            loss = ce + lambda_io * io_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        ce_hist.append(float(ce.item()))
        io_hist.append(float(io_loss.item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    sleep_sec = round(time.perf_counter() - t0, 2)

    # Validation & Rollback Gate on base_val
    model.eval()
    base_hits = 0
    with torch.no_grad():
        for seq in datasets["base_val"]:
            prompt = torch.tensor([seq[:PROMPT_LEN]], dtype=torch.long, device=device)
            if is_diffusion:
                full_ids, _ = model.generate_block_diffusion(
                    prompt, block_size=TARGET_LEN, denoise_steps=2, mask_id=int(SpecialTokens.MASK)
                )
            else:
                full_ids, _ = model.generate_ar(prompt, max_new_tokens=TARGET_LEN)
            if full_ids[0, PROMPT_LEN : PROMPT_LEN + TARGET_LEN].tolist() == seq[PROMPT_LEN:]:
                base_hits += 1
    post_base_em = base_hits / len(datasets["base_val"])
    gate_passed = post_base_em >= 0.95
    if not gate_passed:
        restore_sleep_state(model, pre_snap)

    return {
        "sleep_sec": sleep_sec,
        "adapter_params": adapter_params,
        "adapter_bytes": adapter_bytes,
        "hot_per_layer": hot_per_layer,
        "total_hot_budget": hot_per_layer * len(model.blocks),
        "final_ce": round(sum(ce_hist[-10:]) / 10, 4),
        "final_io_loss": round(sum(io_hist[-10:]) / 10, 4),
        "post_base_em": round(post_base_em, 4),
        "gate_passed": gate_passed,
    }


def make_nvme_copy(
    base_model: LoopedBlockDiffusionMoE,
    store_subdir: Path,
    device: torch.device,
    cache_slots: int = CACHE_SLOTS,
) -> tuple[LoopedBlockDiffusionMoE, NVMeExpertStore]:
    m = copy.deepcopy(base_model).half().to(device)
    scfg = StorageConfig(
        store_dir=str(store_subdir),
        max_vram_experts=cache_slots,
        eviction_policy="lru",
        dtype="float16",
        pinned_buffer=True,
        record_io_trace=True,
    )
    store = NVMeExpertStore(scfg)
    m.export_experts_to_store(store, free_vram=True)
    return m, store


def main() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TravAI Phase 4: 2^3=8 Factorial Experiment | {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | c=32 LRU ===", flush=True)

    datasets = build_phase4_datasets(seed=2026)
    wake_train = datasets["wake_new_train"]
    train_prompts = {tuple(seq[:PROMPT_LEN]) for seq in wake_train}
    for split in EVAL_SPLITS:
        if not train_prompts.isdisjoint(tuple(seq[:PROMPT_LEN]) for seq in datasets[split]):
            raise ValueError(f"wake_train overlaps evaluation split {split}")

    # 1. Pretrain Base AR_4L_1Loop (128 experts = 512 MiB) & Base dLoop_2L_2Loop (64 experts = 256 MiB)
    ar_cfg = ModelConfig(
        vocab_size=512, max_seq_len=64, d_model=512, n_heads=8,
        n_layers=4, num_experts=32, top_k=2, d_ff=2048, default_loops=1, dtype="float16",
    )
    dloop_cfg = ModelConfig(
        vocab_size=512, max_seq_len=64, d_model=512, n_heads=8,
        n_layers=2, num_experts=32, top_k=2, d_ff=2048, default_loops=2, dtype="float16",
    )

    ar_base = LoopedBlockDiffusionMoE(ar_cfg).float().to(device)
    ar_train = pretrain_model(ar_base, datasets["base_train"], device, is_diffusion=False, steps=200, batch_size=64, lr=8e-4)
    print(f"[Pretrain AR_4L_1Loop]    {ar_train}", flush=True)
    ar_base = ar_base.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dloop_base = LoopedBlockDiffusionMoE(dloop_cfg).float().to(device)
    dloop_train = pretrain_model(dloop_base, datasets["base_train"], device, is_diffusion=True, steps=200, batch_size=64, lr=8e-4)
    print(f"[Pretrain dLoop_2L_2Loop] {dloop_train}", flush=True)
    dloop_base = dloop_base.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results: dict[str, Any] = {}

    # A: No Sleep | All-VRAM | AR_4L
    m_a = copy.deepcopy(ar_base).half().to(device)
    results["A"] = evaluate_suite(
        label="A_AR_VRAM_NoSleep", model=m_a, datasets=datasets, device=device,
        is_diffusion=False, store=None,
        config_meta={"exp": "A", "sleep": False, "ssd": False, "dloop": False},
    )
    del m_a

    # C: No Sleep | NVMe c=32/128 | AR_4L
    m_c, store_c = make_nvme_copy(ar_base, DATA_DIR / "experts" / "p4_ar_c", device)
    ar_hot = _wake_train_hot_experts(
        m_c, store_c, wake_train, device, is_diffusion=False, hot_per_layer=6
    )
    results["C"] = evaluate_suite(
        label="C_AR_NVMe_NoSleep", model=m_c, datasets=datasets, device=device,
        is_diffusion=False, store=store_c,
        config_meta={"exp": "C", "sleep": False, "ssd": True, "dloop": False},
    )
    del m_c, store_c

    # D: No Sleep | All-VRAM | dLoop_2L_2Loop
    m_d = copy.deepcopy(dloop_base).half().to(device)
    results["D"] = evaluate_suite(
        label="D_dLoop_VRAM_NoSleep", model=m_d, datasets=datasets, device=device,
        is_diffusion=True, denoise_steps=2, store=None,
        config_meta={"exp": "D", "sleep": False, "ssd": False, "dloop": True},
    )
    del m_d

    # G: No Sleep | NVMe c=32/64 | dLoop_2L_2Loop
    m_g, store_g = make_nvme_copy(dloop_base, DATA_DIR / "experts" / "p4_dloop_g", device)
    dloop_hot = _wake_train_hot_experts(
        m_g, store_g, wake_train, device, is_diffusion=True, hot_per_layer=10
    )
    results["G"] = evaluate_suite(
        label="G_dLoop_NVMe_NoSleep", model=m_g, datasets=datasets, device=device,
        is_diffusion=True, denoise_steps=2, store=store_g,
        config_meta={"exp": "G", "sleep": False, "ssd": True, "dloop": True},
    )
    del m_g, store_g

    # Sleep Phase for AR (4 layers x 6 hot = 24 <= 32 slots)
    ar_slept = copy.deepcopy(ar_base)
    ar_sleep_info = run_sleep_consolidation_p4(
        ar_slept, datasets, ar_hot, device, is_diffusion=False, steps=220, batch_size=64, lr=2e-3, lambda_io=0.35
    )
    print(f"[Sleep AR_4L_1Loop]    {ar_sleep_info}", flush=True)
    ar_slept = ar_slept.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Sleep Phase for dLoop (2 shared layers x 10 hot = 20 <= 32 slots -> breaks E[U]=55 thrashing!)
    dloop_slept = copy.deepcopy(dloop_base)
    dloop_sleep_info = run_sleep_consolidation_p4(
        dloop_slept, datasets, dloop_hot, device, is_diffusion=True, steps=220, batch_size=64, lr=2e-3, lambda_io=0.45
    )
    print(f"[Sleep dLoop_2L_2Loop] {dloop_sleep_info}", flush=True)
    dloop_slept = dloop_slept.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # B: Sleep | All-VRAM | AR_4L
    m_b = copy.deepcopy(ar_slept).half().to(device)
    results["B"] = evaluate_suite(
        label="B_AR_VRAM_Sleep", model=m_b, datasets=datasets, device=device,
        is_diffusion=False, store=None,
        config_meta={"exp": "B", "sleep": True, "ssd": False, "dloop": False},
    )
    del m_b

    # E: Sleep | NVMe c=32/128 | AR_4L
    m_e, store_e = make_nvme_copy(ar_slept, DATA_DIR / "experts" / "p4_ar_e", device)
    results["E"] = evaluate_suite(
        label="E_AR_NVMe_Sleep", model=m_e, datasets=datasets, device=device,
        is_diffusion=False, store=store_e,
        config_meta={"exp": "E", "sleep": True, "ssd": True, "dloop": False},
    )
    del m_e, store_e

    # F: Sleep | All-VRAM | dLoop_2L_2Loop
    m_f = copy.deepcopy(dloop_slept).half().to(device)
    results["F"] = evaluate_suite(
        label="F_dLoop_VRAM_Sleep", model=m_f, datasets=datasets, device=device,
        is_diffusion=True, denoise_steps=2, store=None,
        config_meta={"exp": "F", "sleep": True, "ssd": False, "dloop": True},
    )
    del m_f

    # H: Sleep | NVMe c=32/64 | dLoop_2L_2Loop  <-- FULL 3-PILLAR INTEGRATED SYSTEM
    m_h, store_h = make_nvme_copy(dloop_slept, DATA_DIR / "experts" / "p4_dloop_h", device)
    results["H"] = evaluate_suite(
        label="H_dLoop_NVMe_Sleep", model=m_h, datasets=datasets, device=device,
        is_diffusion=True, denoise_steps=2, store=store_h,
        config_meta={"exp": "H", "sleep": True, "ssd": True, "dloop": True},
    )
    del m_h, store_h

    # Print clean 2^3=8 factorial table on `wake_new_high` + `base_val` + `holdout_novel`
    flags = {
        "A": ("-", "-", "-"),
        "B": ("Y", "-", "-"),
        "C": ("-", "Y", "-"),
        "D": ("-", "-", "Y"),
        "E": ("Y", "Y", "-"),
        "F": ("Y", "-", "Y"),
        "G": ("-", "Y", "Y"),
        "H": ("Y", "Y", "Y"),
    }
    print("\n=== 2^3=8 FACTORIAL RESULTS (wake_new_high | c=32 LRU for SSD runs) ===", flush=True)
    header = (
        f"{'Exp':3s} {'Slp':3s} {'SSD':3s} {'dLp':3s} | "
        f"{'BaseEM':6s} {'NewEM':6s} {'HoldEM':6s} | "
        f"{'E[U]':6s} {'Ovlp%':6s} {'D<32%':6s} {'Hit%':6s} | "
        f"{'MiB/tok':8s} {'tok/s':7s} {'p95ms':6s} {'VRAM':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for k in ("A", "B", "C", "D", "E", "F", "G", "H"):
        slp, ssd, dlp = flags[k]
        w = results[k]["wake_new_high"]
        b = results[k]["base_val"]
        h = results[k]["holdout_novel"]
        nvme_mib = (w.get("nvme_bytes_per_token") or 0) / (1024**2)
        hit = (w.get("cache_hit_rate") or 0) * 100
        ext = w.get("extra") or {}
        print(
            f"{k:3s} {slp:3s} {ssd:3s} {dlp:3s} | "
            f"{b.get('accuracy',0)*100:5.1f}% {w.get('accuracy',0)*100:5.1f}% {h.get('accuracy',0)*100:5.1f}% | "
            f"{ext.get('mean_unique_experts_per_step',0):6.2f} {ext.get('mean_step_overlap_rate',0)*100:5.1f}% "
            f"{ext['p_reuse_lt_c']*100:5.1f}% {hit:5.1f}% | "
            f"{nvme_mib:8.2f} {w.get('tokens_per_sec',0):7.1f} {w.get('p95_token_ms',0):6.2f} {w.get('peak_vram_mb',0):6.1f}",
            flush=True,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase4_factorial_report.json"
    save_report(
        {
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "trace_source": "wake_train_only",
            "holdout_isolated": True,
            "pretrain": {"ar": ar_train, "dloop": dloop_train},
            "sleep": {"ar": ar_sleep_info, "dloop": dloop_sleep_info},
            "experiments": results,
        },
        out_path,
    )
    print(f"\nSaved Phase 4 2^3=8 factorial report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
