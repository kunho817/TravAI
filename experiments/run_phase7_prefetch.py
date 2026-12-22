"""TravAI Phase 7: Asynchronous NVMe Prefetch + Co-activation Contiguous Packing Benchmark."""
from __future__ import annotations

import copy
import gc
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travai.async_prefetch import CoactivationPredictor, PackedAsyncNVMeStore
from travai.block_diffusion import LoopedBlockDiffusionMoE
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.dataset import SpecialTokens
from travai.sleep_consolidation import (
    compute_io_affinity_loss,
    inject_sleep_lora,
    select_hot_experts_from_trace,
)
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import TelemetryTracker, save_report

PROMPT_LEN = 6
TARGET_LEN = 16


def _make_seq(task: int, domain: int, pair: int) -> list[int]:
    a, b = divmod(pair, 12)
    tokens = [int(SpecialTokens.BOS), (int(SpecialTokens.Q_FACT), int(SpecialTokens.Q_CHAIN))[task], 16 + domain, 24 + a, 36 + b, int(SpecialTokens.ANS)]
    cursor = domain
    for base in range(48, 240, 48):
        cursor = (cursor + 1 + task) % 8
        a, b = (a + 1) % 12, (b + 5) % 12
        tag = 4 * (a % 4) + (b % 4)
        tokens.extend((base + cursor, base + 8 + a, base + 20 + b, base + 32 + tag))
    return tokens


def build_data(seed: int = 2026) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    rng = random.Random(seed)
    train: list[list[int]] = []
    eval_high: list[list[int]] = []
    eval_low: list[list[int]] = []
    hot = []
    for d in range(8):
        for t in (0, 1):
            pairs = rng.sample(range(144), 134)
            train.extend(_make_seq(t, d, p) for p in pairs[:128])
            hot.append((t, d, pairs[128]))
            eval_low.extend(_make_seq(t, d, p) for p in pairs[129:132])
    rng.shuffle(train)
    rng.shuffle(eval_low)
    eval_high = [_make_seq(*args) for args in hot for _ in range(3)]  # 48 queries
    return train, eval_high[:48], eval_low[:48]


def run_eval(
    *,
    name: str,
    model_cpu: LoopedBlockDiffusionMoE,
    seqs: list[list[int]],
    device: torch.device,
    store: NVMeExpertStore | PackedAsyncNVMeStore,
) -> tuple[dict[str, Any], list[Any]]:
    m = copy.deepcopy(model_cpu).half().to(device)
    m.export_experts_to_store(store, free_vram=True)
    if isinstance(store, PackedAsyncNVMeStore):
        store.finalize_pack()

    store.clear_vram_cache()
    store.reset_stats()
    gc.collect()
    torch.cuda.empty_cache()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    tracker = TelemetryTracker(device)
    use_prefetch = isinstance(store, PackedAsyncNVMeStore) and store.enable_async_prefetch
    tracker.start_run(name, {"use_prefetch": use_prefetch})
    hits = 0
    m.eval()
    with torch.no_grad():
        for seq in seqs:
            prompt = torch.tensor([seq[:PROMPT_LEN]], dtype=torch.long, device=device)

            def _cb(_idx: int, ms: float) -> None:
                tracker.record_token_latency(ms)

            full_ids, _ = m.generate_ar(prompt, max_new_tokens=TARGET_LEN, on_token_callback=_cb)
            if full_ids[0, PROMPT_LEN : PROMPT_LEN + TARGET_LEN].tolist() == seq[PROMPT_LEN:]:
                hits += 1

    st_stats = store.get_stats()
    trace = list(getattr(store, "io_trace", []))
    rep = tracker.finish_run(
        store_stats=st_stats,
        accuracy=hits / max(1, len(seqs)),
        extra={
            "prefetch_issued": st_stats.get("prefetch_issued", 0),
            "prefetch_hits": st_stats.get("prefetch_hits", 0),
            "prefetch_precision": round(st_stats.get("prefetch_precision", 0.0), 4),
            "nvme_io_ms": st_stats.get("nvme_io_ms", 0.0),
        },
    )
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return rep, trace


def main() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TravAI Phase 7: Async NVMe Prefetch + Co-activation Packing | {torch.cuda.get_device_name(0)} | c=32 LRU ===", flush=True)

    train_seqs, eval_high, eval_low = build_data(2026)
    cfg = ModelConfig(
        vocab_size=512, max_seq_len=32, d_model=512, n_heads=8,
        n_layers=4, num_experts=32, top_k=2, d_ff=2048, default_loops=1, dtype="float16",
    )
    model = LoopedBlockDiffusionMoE(cfg).float().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
    rng = random.Random(2026)
    model.train()
    for _ in range(180):
        batch = torch.tensor(rng.choices(train_seqs, k=64), dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch, mode="causal", return_aux=True)
            logits = out.logits[:, PROMPT_LEN - 1 : -1, :].contiguous()
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), batch[:, PROMPT_LEN:].reshape(-1))
            loss = ce + 0.01 * (out.aux_loss or 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    model_cpu = model.cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    results: dict[str, dict[str, Any]] = {}

    # 1. Baseline Sync Individual Files (captures Wake 1 I/O trace)
    scfg1 = StorageConfig(store_dir=str(DATA_DIR / "experts" / "p7_sync"), max_vram_experts=32, eviction_policy="lru", dtype="float16")
    rep1, trace1 = run_eval(name="1_Sync_Individual_Files", model_cpu=model_cpu, seqs=eval_high, device=device, store=NVMeExpertStore(scfg1))
    results["1_Sync_Individual_Files"] = rep1

    # Fit Co-activation Predictor from Wake 1 I/O trace
    predictor = CoactivationPredictor(n_layers=4, num_experts=32)
    fit_info = predictor.fit_from_trace(trace1)
    print(f"[Co-activation Predictor] {fit_info}", flush=True)

    # 2. Packed Contiguous File (Sync, no prefetch)
    def run_packed(
        name: str, directory: str, source: LoopedBlockDiffusionMoE, *, prefetch: bool
    ) -> None:
        storage = StorageConfig(
            store_dir=str(DATA_DIR / "experts" / directory),
            max_vram_experts=32, eviction_policy="lru", dtype=cfg.dtype,
        )
        store = PackedAsyncNVMeStore(
            storage, predictor=predictor, enable_async_prefetch=prefetch, prefetch_top_n=2,
            pool_size=16, expert_bytes=2 * cfg.d_model * cfg.d_ff * getattr(torch, cfg.dtype).itemsize,
        )
        try:
            results[name], _ = run_eval(
                name=name, model_cpu=source, seqs=eval_high, device=device, store=store
            )
        finally:
            store.close()

    run_packed("2_Packed_Sync_NoPrefetch", "p7_packed_sync", model_cpu, prefetch=False)

    # 3. Packed Contiguous + Async Prefetch (Co-activation top-2)
    run_packed("3_Packed_Async_Prefetch", "p7_packed_async", model_cpu, prefetch=True)

    # 4. Sleep I/O-Aware Router + Packed + Async Prefetch
    slept = copy.deepcopy(model_cpu).float().to(device)
    inject_sleep_lora(slept, rank=16, alpha=32.0)
    for blk in slept.blocks:
        for p in blk.moe.router.parameters():
            p.requires_grad = True
    hot_map = select_hot_experts_from_trace(trace1, n_layers=4, num_experts=32, hot_per_layer=6)
    opt_s = torch.optim.AdamW([p for p in slept.parameters() if p.requires_grad], lr=2e-3)
    slept.train()
    for _ in range(100):
        batch = torch.tensor(rng.choices(train_seqs, k=64), dtype=torch.long, device=device)
        opt_s.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = slept(batch, mode="causal", return_aux=False)
            logits = out.logits[:, PROMPT_LEN - 1 : -1, :].contiguous()
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), batch[:, PROMPT_LEN:].reshape(-1))
            io_l = compute_io_affinity_loss(slept, batch, hot_map)
            loss = ce + 0.35 * io_l
        loss.backward()
        opt_s.step()
    torch.cuda.synchronize()
    slept_cpu = slept.cpu()
    del slept
    gc.collect()
    torch.cuda.empty_cache()

    run_packed("4_SleepRouter_AsyncPrefetch", "p7_sleep_async", slept_cpu, prefetch=True)

    print("\n=== PHASE 7 RESULTS (NVMe c=32/128 LRU · eval_high_reuse) ===", flush=True)
    hdr = f"{'Config':28s} | {'EM':6s} | {'Hit%':6s} {'PrefPrec':8s} | {'MiB/tok':7s} {'tok/s':6s} {'med ms':6s} {'p95 ms':6s} {'VRAM':6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k, r in results.items():
        ext = r.get("extra") or {}
        nvme_mib = (r.get("nvme_bytes_per_token") or 0) / (1024**2)
        print(
            f"{k:28s} | {r.get('accuracy',0)*100:5.1f}% | "
            f"{(r.get('cache_hit_rate') or 0)*100:5.1f}% {ext.get('prefetch_precision',0)*100:7.1f}% | "
            f"{nvme_mib:7.2f} {r.get('tokens_per_sec',0):6.1f} {r.get('median_token_ms',0):6.2f} "
            f"{r.get('p95_token_ms',0):6.2f} {r.get('peak_vram_mb',0):6.1f}",
            flush=True,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase7_prefetch_report.json"
    save_report({
        "gpu": torch.cuda.get_device_name(0),
        "zero_copy_ring_pool": True,
        "coactivation_fit": fit_info,
        "results": results,
    }, out_path)
    print(f"\nSaved Phase 7 prefetch report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
