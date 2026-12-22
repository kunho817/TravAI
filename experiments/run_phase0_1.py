"""TravAI Phase 0 (Resident VRAM Baseline) & Phase 1 (Real NVMe Tiered MoE Offloading) Benchmark."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travai.config import DATA_DIR, EXPERT_STORE_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.dataset import (
    SpecialTokens,
    build_splits,
    evaluate_exact_match,
    make_dataloader,
)
from travai.model import TravAIMoEModel
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import TelemetryTracker, save_report


def train_base_model(
    model: TravAIMoEModel,
    train_samples: list[dict[str, Any]],
    device: torch.device,
    steps: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> dict[str, Any]:
    model.train()
    loader = make_dataloader(train_samples, max_seq_len=16, batch_size=batch_size, shuffle=True, seed=2026)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    losses: list[float] = []
    step = 0
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(input_ids, return_aux=True)
                shift_logits = out.logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                ce_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                aux_loss = out.aux_loss if out.aux_loss is not None else torch.tensor(0.0, device=device)
                loss = ce_loss + 0.02 * aux_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            losses.append(float(ce_loss.item()))
            step += 1
            if step % 50 == 0 or step == steps:
                avg_recent = sum(losses[-20:]) / min(20, len(losses))
                print(f"[Phase 0 Train] step {step:3d}/{steps} | ce_loss={avg_recent:.4f}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "steps": steps,
        "initial_loss": round(losses[0], 4),
        "final_loss": round(sum(losses[-20:]) / min(20, len(losses)), 4),
        "train_sec": elapsed,
    }


def benchmark_generation(
    *,
    name: str,
    model: TravAIMoEModel,
    samples: list[dict[str, Any]],
    device: torch.device,
    config_meta: dict[str, Any],
    store: NVMeExpertStore | None = None,
    max_samples: int = 48,
    max_new_tokens: int = 6,
) -> dict[str, Any]:
    model.eval()
    subset = samples[:max_samples]
    if store is not None:
        store.clear_vram_cache()
        store.reset_stats()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    tracker = TelemetryTracker()
    tracker.start_run(name, config_meta)

    pred_rows: list[list[int]] = []
    target_rows: list[list[int]] = []

    with torch.no_grad():
        for s in subset:
            tokens = list(s["tokens"])
            plen = int(s["prompt_len"])
            prompt = torch.tensor([tokens[:plen]], dtype=torch.long, device=device)
            target = tokens[plen:]

            def _on_tok(_step_idx: int, step_ms: float) -> None:
                tracker.record_token_latency(step_ms)

            gen = model.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                eos_id=int(SpecialTokens.EOS),
                on_token_callback=_on_tok,
            )
            gen_new = gen[0, plen:].tolist()
            pred_rows.append(gen_new)
            target_rows.append(target)

    acc = evaluate_exact_match(pred_rows, target_rows, eos_id=int(SpecialTokens.EOS))
    store_stats = store.get_stats() if store is not None else None
    report = tracker.finish_run(store_stats=store_stats, accuracy=acc, extra={"num_samples": len(subset)})
    return report


def main() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TravAI Phase 0 & Phase 1 Experiment | device={device} ===", flush=True)

    splits = build_splits(vocab_size=512, seed=2026)
    print("Splits:", {k: len(v) for k, v in splits.items()}, flush=True)

    mcfg = ModelConfig(
        vocab_size=512,
        max_seq_len=64,
        d_model=512,
        n_heads=8,
        n_layers=4,
        num_experts=32,
        top_k=2,
        d_ff=2048,
        default_loops=1,
        dtype="float16",
    )
    model = TravAIMoEModel(mcfg).float().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params / 1e6:.2f}M (4 layers x 32 experts = 128 experts)", flush=True)

    # 1. Phase 0: Train base model (FP32 master weights + AMP FP16)
    train_info = train_base_model(model, splits["base_train"], device, steps=200, batch_size=32, lr=1.2e-3)
    print("Train summary:", train_info, flush=True)

    ckpt_dir = DATA_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "phase0_base.pt"
    torch.save({"model_config": mcfg.to_dict(), "state_dict": model.state_dict()}, ckpt_path)

    # Convert to FP16 for inference parity between VRAM baseline and NVMe FP16 store
    model = model.half()
    reports: list[dict[str, Any]] = []

    # 2. Phase 0 Baseline Benchmarks (All experts resident in VRAM)
    for split_name in ("wake_high_reuse", "wake_low_reuse", "holdout_novel"):
        rep = benchmark_generation(
            name=f"phase0_vram_all__{split_name}",
            model=model,
            samples=splits[split_name],
            device=device,
            config_meta={"phase": 0, "mode": "vram_all", "split": split_name, "max_vram_experts": 128},
            store=None,
            max_samples=48,
        )
        reports.append(rep)
        print(
            f"[Phase 0 VRAM] {split_name:16s} | acc={rep.get('accuracy', 0):.3f} | "
            f"tok/s={rep.get('tokens_per_sec', 0):6.1f} | p95={rep.get('p95_token_ms', 0):5.2f}ms | "
            f"vram={rep.get('peak_vram_mb', 0):6.1f}MB",
            flush=True,
        )

    # 3. Export all 128 experts to real NVMe SSD & free VRAM expert weights
    scfg_init = StorageConfig(
        store_dir=str(EXPERT_STORE_DIR),
        max_vram_experts=32,
        eviction_policy="lru",
        dtype="float16",
        pinned_buffer=True,
        record_io_trace=True,
    )
    store_export = NVMeExpertStore(scfg_init)
    t_exp = time.perf_counter()
    model.export_experts_to_store(store_export, free_vram=True)
    exp_stats = store_export.get_stats()
    print(
        f"\n[Phase 1 Export] Exported 128 experts to NVMe ({EXPERT_STORE_DIR}) "
        f"size={exp_stats.get('total_store_bytes', 0) / (1024**2):.1f}MB in {time.perf_counter() - t_exp:.2f}s",
        flush=True,
    )

    # 4. Phase 1 Sweep: cache capacity (16, 32, 64, 128) & policy (LRU vs LFU) on High-Reuse vs Low-Reuse
    sweep_plan = [
        ("wake_high_reuse", 16, "lru"),
        ("wake_high_reuse", 32, "lru"),
        ("wake_high_reuse", 32, "lfu"),
        ("wake_high_reuse", 64, "lru"),
        ("wake_high_reuse", 128, "lru"),
        ("wake_low_reuse", 16, "lru"),
        ("wake_low_reuse", 32, "lru"),
        ("wake_low_reuse", 32, "lfu"),
        ("wake_low_reuse", 64, "lru"),
        ("wake_low_reuse", 128, "lru"),
    ]

    trace_saved = False
    for split_name, cache_slots, policy in sweep_plan:
        scfg = StorageConfig(
            store_dir=str(EXPERT_STORE_DIR),
            max_vram_experts=cache_slots,
            eviction_policy=policy,
            dtype="float16",
            pinned_buffer=True,
            record_io_trace=(not trace_saved and split_name == "wake_high_reuse" and cache_slots == 32 and policy == "lru"),
        )
        store = NVMeExpertStore(scfg)
        # Attach store to every TieredMoELayer (store files already exist on disk)
        for blk in model.blocks:
            blk.moe.store = store
            blk.moe.mode = "nvme_tiered"

        rep = benchmark_generation(
            name=f"phase1_nvme_{policy}_c{cache_slots}__{split_name}",
            model=model,
            samples=splits[split_name],
            device=device,
            config_meta={
                "phase": 1,
                "mode": "nvme_tiered",
                "split": split_name,
                "max_vram_experts": cache_slots,
                "cache_ratio": round(cache_slots / 128.0, 3),
                "eviction_policy": policy,
            },
            store=store,
            max_samples=48,
        )
        reports.append(rep)

        if scfg.record_io_trace and not trace_saved:
            trace_path = DATA_DIR / "io_trace_phase1_high_reuse_c32.json"
            store.export_io_trace(trace_path)
            trace_saved = True

        nvme_mb_tok = (rep.get("nvme_bytes_per_token") or 0) / (1024**2)
        print(
            f"[Phase 1 NVMe] {split_name:16s} | {policy.upper():3s} c={cache_slots:3d}/128 | "
            f"hit={rep.get('cache_hit_rate', 0)*100:5.1f}% | "
            f"nvme/tok={nvme_mb_tok:6.2f}MB | tok/s={rep.get('tokens_per_sec', 0):6.1f} | "
            f"p95={rep.get('p95_token_ms', 0):6.2f}ms | vram={rep.get('peak_vram_mb', 0):5.1f}MB | "
            f"acc={rep.get('accuracy', 0):.3f}",
            flush=True,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase0_1_report.json"
    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "model_config": mcfg.to_dict(),
        "total_params": total_params,
        "train_info": train_info,
        "runs": reports,
    }
    save_report(summary, out_path)
    print(f"\nSaved full Phase 0-1 benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
