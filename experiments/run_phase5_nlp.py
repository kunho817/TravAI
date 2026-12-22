"""TravAI Phase 5: Real Natural-Language Stress Test (Perplexity vs NVMe Bandwidth Pareto Curve)."""
from __future__ import annotations

import copy
import gc
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travai.block_diffusion import LoopedBlockDiffusionMoE
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.nlp_dataset import MASK_ID, build_phase5_nlp_splits
from travai.sleep_consolidation import (
    compute_io_affinity_loss,
    inject_sleep_lora,
    select_hot_experts_from_trace,
)
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import TelemetryTracker, save_report

VOCAB_SIZE = 4096
PROMPT_LEN = 64
TARGET_LEN = 32
SEQ_LEN = PROMPT_LEN + TARGET_LEN


def pretrain_nlp(
    model: LoopedBlockDiffusionMoE,
    train_seqs: list[list[int]],
    device: torch.device,
    *,
    is_diffusion: bool,
    steps: int = 450,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = random.Random(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(1, steps + 1):
        batch = torch.tensor(rng.choices(train_seqs, k=batch_size), dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_diffusion:
                ce, aux = model.compute_diffusion_loss(batch, prompt_len=PROMPT_LEN, mask_id=MASK_ID)
            else:
                out = model(batch, mode="causal", return_aux=True)
                shift_logits = out.logits[:, :-1, :].contiguous()
                shift_labels = batch[:, 1:].contiguous()
                ce = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                aux = out.aux_loss if out.aux_loss is not None else torch.tensor(0.0, device=device)
            loss = ce + 0.01 * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(ce.item()))
        if step % 150 == 0 or step == steps:
            avg = sum(losses[-20:]) / min(20, len(losses))
            print(f"  [{'dLoop' if is_diffusion else 'AR':5s} pretrain] step {step:3d}/{steps} | ce={avg:.4f} (ppl={math.exp(min(20, avg)):.1f})", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    final_ce = sum(losses[-20:]) / 20
    return {
        "steps": steps,
        "initial_ce": round(losses[0], 4),
        "final_ce": round(final_ce, 4),
        "final_ppl": round(math.exp(min(20, final_ce)), 2),
        "train_sec": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def compute_eval_ppl(
    model: LoopedBlockDiffusionMoE,
    seqs: list[list[int]],
    device: torch.device,
    *,
    is_diffusion: bool,
) -> float:
    """Compute perplexity on target tokens (causal NLL for AR; deterministic multi-mask NLL for Diffusion)."""
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for i in range(0, len(seqs), 16):
        batch = torch.tensor(seqs[i : i + 16], dtype=torch.long, device=device)
        if not is_diffusion:
            out = model(batch, mode="causal", return_aux=False)
            logits = out.logits[:, PROMPT_LEN - 1 : -1, :].float()
            targets = batch[:, PROMPT_LEN:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_tok += int(targets.numel())
        else:
            # Evaluate deterministic masked-block NLL (masking target block at 50% checkerboard & 100%)
            for mask_mode in ("even", "odd"):
                masked = batch.clone()
                mask_pos = torch.zeros_like(batch, dtype=torch.bool)
                offset = 0 if mask_mode == "even" else 1
                mask_pos[:, PROMPT_LEN + offset :: 2] = True
                masked[mask_pos] = MASK_ID
                out = model(masked, prompt_len=PROMPT_LEN, mode="diffusion", return_aux=False)
                logits = out.logits[mask_pos].float()
                targets = batch[mask_pos]
                loss = F.cross_entropy(logits, targets, reduction="sum")
                total_nll += float(loss.item())
                total_tok += int(targets.numel())
    avg_nll = total_nll / max(1, total_tok)
    return round(math.exp(min(20.0, avg_nll)), 2)


def benchmark_nlp_config(
    *,
    label: str,
    model_cpu: LoopedBlockDiffusionMoE,
    splits: dict[str, list[list[int]]],
    device: torch.device,
    is_diffusion: bool,
    use_nvme: bool,
    store_subdir: Path,
    cache_slots: int = 32,
    denoise_steps: int = 4,
    gen_samples: int = 24,
) -> tuple[dict[str, Any], list[Any]]:
    m = copy.deepcopy(model_cpu).half().to(device)
    store: NVMeExpertStore | None = None
    if use_nvme:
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

    # 1. Measure real natural-language Perplexity on Base, New Wake Domain, and Holdout
    base_ppl = compute_eval_ppl(m, splits["base_val"], device, is_diffusion=is_diffusion)
    new_ppl = compute_eval_ppl(m, splits["wake_new_eval"], device, is_diffusion=is_diffusion)
    hold_ppl = compute_eval_ppl(m, splits["holdout_base"], device, is_diffusion=is_diffusion)

    # 2. Measure actual NVMe I/O + generation throughput on New Wake Domain prompts
    if store is not None:
        store.clear_vram_cache()
        store.reset_stats()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    tracker = TelemetryTracker()
    tracker.start_run(label, {"is_diffusion": is_diffusion, "use_nvme": use_nvme, "cache_slots": cache_slots})

    eu_list: list[float] = []
    ov_list: list[float] = []
    sample_gen_ids: list[int] = []

    with torch.no_grad():
        for idx, seq in enumerate(splits["wake_new_eval"][:gen_samples]):
            prompt = torch.tensor([seq[:PROMPT_LEN]], dtype=torch.long, device=device)
            if is_diffusion:
                full_ids, diag = m.generate_block_diffusion(
                    prompt, block_size=TARGET_LEN, denoise_steps=denoise_steps, mask_id=MASK_ID
                )
                per_tok = sum(diag.get("step_latencies_ms") or []) / max(1, TARGET_LEN)
                for _ in range(TARGET_LEN):
                    tracker.record_token_latency(per_tok)
            else:
                def _cb(_s: int, ms: float) -> None:
                    tracker.record_token_latency(ms)

                full_ids, diag = m.generate_ar(prompt, max_new_tokens=TARGET_LEN, on_token_callback=_cb)

            if idx == 0:
                sample_gen_ids = full_ids[0].tolist()
            eu_list.append(float(diag.get("mean_unique_experts_per_step", 0.0)))
            ov_list.append(float(diag.get("mean_step_overlap_rate", 0.0)))

    store_stats = store.get_stats() if store is not None else None
    io_trace = list(getattr(store, "io_trace", [])) if store is not None else []
    rep = tracker.finish_run(
        store_stats=store_stats,
        accuracy=None,
        extra={
            "base_ppl": base_ppl,
            "new_ppl": new_ppl,
            "hold_ppl": hold_ppl,
            "mean_unique_experts_per_step": round(sum(eu_list) / max(1, len(eu_list)), 2),
            "mean_step_overlap_rate": round(sum(ov_list) / max(1, len(ov_list)), 4),
            "sample_ids": sample_gen_ids,
        },
    )

    del m, store
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rep, io_trace


def run_nlp_sleep(
    base_model_cpu: LoopedBlockDiffusionMoE,
    splits: dict[str, list[list[int]]],
    io_trace: list[Any],
    device: torch.device,
    *,
    is_diffusion: bool,
    hot_per_layer: int,
    lambda_io: float,
    steps: int = 200,
    batch_size: int = 32,
    lr: float = 2.0e-3,
    seed: int = 2026,
) -> tuple[LoopedBlockDiffusionMoE, dict[str, Any]]:
    rng = random.Random(seed + 101)
    m = copy.deepcopy(base_model_cpu).float().to(device)
    adapter_params, adapter_bytes = inject_sleep_lora(m, rank=16, alpha=32.0)

    if lambda_io > 0:
        for blk in m.blocks:
            for p in blk.moe.router.parameters():
                p.requires_grad = True

    hot_experts = select_hot_experts_from_trace(
        io_trace,
        n_layers=len(m.blocks),
        num_experts=m.config.num_experts,
        hot_per_layer=hot_per_layer,
    )

    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    m.train()
    t0 = time.perf_counter()
    half = batch_size // 2
    ce_hist: list[float] = []
    io_hist: list[float] = []

    for _ in range(steps):
        batch_seqs = rng.choices(splits["wake_new_train"], k=half) + rng.choices(
            splits["base_train"], k=batch_size - half
        )
        batch = torch.tensor(batch_seqs, dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_diffusion:
                ce, _ = m.compute_diffusion_loss(batch, prompt_len=PROMPT_LEN, mask_id=MASK_ID)
            else:
                out = m(batch, mode="causal", return_aux=False)
                shift_logits = out.logits[:, :-1, :].contiguous()
                shift_labels = batch[:, 1:].contiguous()
                ce = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            io_loss = (
                compute_io_affinity_loss(m, batch, hot_experts)
                if lambda_io > 0
                else torch.tensor(0.0, device=device)
            )
            loss = ce + lambda_io * io_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        ce_hist.append(float(ce.item()))
        io_hist.append(float(io_loss.item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    info = {
        "sleep_sec": round(time.perf_counter() - t0, 2),
        "lambda_io": lambda_io,
        "hot_per_layer": hot_per_layer,
        "adapter_params": adapter_params,
        "adapter_bytes": adapter_bytes,
        "final_ce": round(sum(ce_hist[-10:]) / 10, 4),
        "final_io_loss": round(sum(io_hist[-10:]) / 10, 4),
    }
    m = m.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return m, info


def _fmt_row(name: str, rep: dict[str, Any]) -> str:
    ext = rep.get("extra") or {}
    nvme_mib = (rep.get("nvme_bytes_per_token") or 0) / (1024**2)
    hit = (rep.get("cache_hit_rate") or 0) * 100
    return (
        f"{name:24s} | "
        f"{ext.get('base_ppl', 0):6.1f} {ext.get('new_ppl', 0):6.1f} {ext.get('hold_ppl', 0):6.1f} | "
        f"{ext.get('mean_unique_experts_per_step', 0):5.1f} {ext.get('mean_step_overlap_rate', 0)*100:5.1f}% {hit:5.1f}% | "
        f"{nvme_mib:7.2f} {rep.get('tokens_per_sec', 0):6.1f} {rep.get('p95_token_ms', 0):6.2f} {rep.get('peak_vram_mb', 0):6.1f}"
    )


def main() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TravAI Phase 5: Real Natural-Language Stress Test | {torch.cuda.get_device_name(0)} | BPE vocab={VOCAB_SIZE} ===", flush=True)

    tok, splits = build_phase5_nlp_splits(vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN, seed=2026)
    print("NLP Splits:", {k: len(v) for k, v in splits.items()}, flush=True)

    ar_cfg = ModelConfig(
        vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN, d_model=512, n_heads=8,
        n_layers=4, num_experts=32, top_k=2, d_ff=2048, default_loops=1, dtype="float16",
    )
    dloop_cfg = ModelConfig(
        vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN, d_model=512, n_heads=8,
        n_layers=2, num_experts=32, top_k=2, d_ff=2048, default_loops=2, dtype="float16",
    )

    # 1. Pretrain both models on real English Base narrative corpus
    ar_base = LoopedBlockDiffusionMoE(ar_cfg).float().to(device)
    ar_pre = pretrain_nlp(ar_base, splits["base_train"], device, is_diffusion=False, steps=450)
    ar_base = ar_base.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    dloop_base = LoopedBlockDiffusionMoE(dloop_cfg).float().to(device)
    dloop_pre = pretrain_nlp(dloop_base, splits["base_train"], device, is_diffusion=True, steps=450)
    dloop_base = dloop_base.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Core comparisons: A, C, E, G
    rows: dict[str, dict[str, Any]] = {}
    rows["A_AR_VRAM"], _ = benchmark_nlp_config(
        label="A_AR_VRAM", model_cpu=ar_base, splits=splits, device=device,
        is_diffusion=False, use_nvme=False, store_subdir=DATA_DIR / "experts" / "p5_a",
    )
    rows["C_AR_NVMe"], ar_trace = benchmark_nlp_config(
        label="C_AR_NVMe", model_cpu=ar_base, splits=splits, device=device,
        is_diffusion=False, use_nvme=True, store_subdir=DATA_DIR / "experts" / "p5_c", cache_slots=32,
    )
    ar_slept, ar_sleep_info = run_nlp_sleep(
        ar_base, splits, ar_trace, device, is_diffusion=False, hot_per_layer=6, lambda_io=0.35, steps=200
    )
    rows["E_AR_NVMe_Sleep"], _ = benchmark_nlp_config(
        label="E_AR_NVMe_Sleep", model_cpu=ar_slept, splits=splits, device=device,
        is_diffusion=False, use_nvme=True, store_subdir=DATA_DIR / "experts" / "p5_e", cache_slots=32,
    )
    del ar_slept

    rows["G_dLoop_NVMe"], dloop_trace = benchmark_nlp_config(
        label="G_dLoop_NVMe", model_cpu=dloop_base, splits=splits, device=device,
        is_diffusion=True, use_nvme=True, store_subdir=DATA_DIR / "experts" / "p5_g", cache_slots=32, denoise_steps=4,
    )

    # 3. Pareto Sweep on H (dLoop + NVMe c=32 + Sleep): lambda_io in [0.0, 0.05, 0.15, 0.35, 0.80]
    pareto_runs: list[dict[str, Any]] = []
    for lam in (0.0, 0.05, 0.15, 0.35, 0.80):
        m_h, s_info = run_nlp_sleep(
            dloop_base, splits, dloop_trace, device, is_diffusion=True, hot_per_layer=10, lambda_io=lam, steps=200
        )
        key = f"H_dLoop_lam={lam:.2f}"
        rep, _ = benchmark_nlp_config(
            label=key, model_cpu=m_h, splits=splits, device=device,
            is_diffusion=True, use_nvme=True, store_subdir=DATA_DIR / "experts" / f"p5_h_{int(lam*100)}",
            cache_slots=32, denoise_steps=4,
        )
        rep["sleep_info"] = s_info
        rows[key] = rep
        pareto_runs.append({"lambda_io": lam, "report": rep, "sleep_info": s_info})
        del m_h

    print("\n=== PHASE 5 NATURAL-LANGUAGE RESULTS (BPE 4096 · WikiText-2 Wake · NVMe c=32 LRU) ===", flush=True)
    hdr = f"{'Config':24s} | {'BasePPL':6s} {'NewPPL':6s} {'HoldPPL':6s} | {'E[U]':5s} {'Ovlp%':6s} {'Hit%':6s} | {'MiB/tok':7s} {'tok/s':6s} {'p95ms':6s} {'VRAM':6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k, rep in rows.items():
        print(_fmt_row(k, rep), flush=True)

    # Show 1 qualitative English generation snippet from H (lam=0.35)
    sample_ids = (rows.get("H_dLoop_lam=0.35", {}).get("extra") or {}).get("sample_ids") or []
    if sample_ids:
        print("\n[Qualitative Sample — H_dLoop_lam=0.35 (64 prompt + 32 generated tokens)]", flush=True)
        print("PROMPT:", tok.decode(sample_ids[:PROMPT_LEN])[:240], flush=True)
        print("GEN   :", tok.decode(sample_ids[PROMPT_LEN:])[:240], flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase5_nlp_report.json"
    save_report(
        {
            "gpu": torch.cuda.get_device_name(0),
            "vocab_size": VOCAB_SIZE,
            "prompt_len": PROMPT_LEN,
            "target_len": TARGET_LEN,
            "pretrain": {"ar": ar_pre, "dloop": dloop_pre},
            "ar_sleep_info": ar_sleep_info,
            "rows": rows,
            "pareto_sweep": pareto_runs,
        },
        out_path,
    )
    print(f"\nSaved Phase 5 NLP stress-test report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
