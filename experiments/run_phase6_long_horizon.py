"""TravAI Phase 6: 10-Cycle Continuous Wake-Sleep Stability, Domain Shift Re-routing & Model Collapse Test."""
from __future__ import annotations

import copy
import gc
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
from travai.dataset import SpecialTokens
from travai.sleep_consolidation import (
    compute_io_affinity_loss,
    inject_sleep_lora,
    restore_sleep_state,
    select_hot_experts_ema,
    select_hot_experts_from_trace,
    snapshot_sleep_state,
)
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import TelemetryTracker, save_report

PROMPT_LEN = 6
TARGET_LEN = 8  # Compact 8-token targets so 10 cycles x 2 tracks run fast & cleanly
SEQ_LEN = PROMPT_LEN + TARGET_LEN
NUM_CYCLES = 10


def _make_cycle_seq(cycle_id: int, domain: int, a: int, b: int) -> list[int]:
    """Deterministic multi-cycle knowledge rule fully determined by prompt tokens (domain, cycle_id, a):
    - cycle_id == 0: base pretrain rule (Q_FACT=4)
    - cycle_id 1..10: distinct episodic knowledge batch per cycle (Q_CHAIN=5, tagged by cycle token)
    """
    tok_type = int(SpecialTokens.Q_FACT) if cycle_id == 0 else int(SpecialTokens.Q_CHAIN)
    cyc_tok = 40 + cycle_id  # 40..50
    prompt = [int(SpecialTokens.BOS), tok_type, 16 + domain, cyc_tok, 64 + a, int(SpecialTokens.ANS)]
    out: list[int] = []
    cursor = domain
    x = a % 12
    y = (a * 3 + domain + cycle_id * 2) % 12
    for step_off in (96, 144):
        cursor = (cursor + 1 + (cycle_id % 3)) % 8
        x = (x + 1 + (cycle_id % 5)) % 12
        y = (y + 5 + cycle_id) % 12
        tag = 4 * (x % 4) + (y % 4)
        out.extend((step_off + cursor, step_off + 8 + x, step_off + 20 + y, step_off + 32 + tag))
    return prompt + out


def build_phase6_cycles(seed: int = 2026) -> dict[str, Any]:
    rng = random.Random(seed)
    base_train: list[list[int]] = []
    base_val: list[list[int]] = []
    for d in range(8):
        vals = rng.sample(range(60), 60)
        for a in vals[:52]:
            base_train.append(_make_cycle_seq(0, d, a, 0))
        for a in vals[52:60]:
            base_val.append(_make_cycle_seq(0, d, a, 0))
    rng.shuffle(base_train)
    rng.shuffle(base_val)

    # Cycles 1..5 -> Regime A (domains 0..3); Cycles 6..10 -> Regime B (domains 4..7, domain shift!)
    cycles: dict[int, dict[str, Any]] = {}
    for c in range(1, NUM_CYCLES + 1):
        regime = "A (dom 0-3)" if c <= 5 else "B (dom 4-7)"
        doms = [0, 1, 2, 3] if c <= 5 else [4, 5, 6, 7]
        c_train: list[list[int]] = []
        c_eval: list[list[int]] = []
        for d in doms:
            vals = rng.sample(range(60), 28)
            for a in vals[:24]:
                c_train.append(_make_cycle_seq(c, d, a, 0))
            for a in vals[24:28]:
                c_eval.append(_make_cycle_seq(c, d, a, 0))
        rng.shuffle(c_train)
        rng.shuffle(c_eval)
        cycles[c] = {"regime": regime, "domains": doms, "train": c_train, "eval": c_eval}

    return {"base_train": base_train, "base_val": base_val[:32], "cycles": cycles}


def pretrain_base(model: LoopedBlockDiffusionMoE, train_seqs: list[list[int]], device: torch.device, steps: int = 180) -> dict[str, Any]:
    rng = random.Random(2026)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    t0 = time.perf_counter()
    losses: list[float] = []
    for _ in range(steps):
        batch = torch.tensor(rng.choices(train_seqs, k=64), dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(batch, mode="causal", return_aux=True)
            logits = out.logits[:, PROMPT_LEN - 1 : -1, :].contiguous()
            labels = batch[:, PROMPT_LEN:].contiguous()
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
            aux = out.aux_loss if out.aux_loss is not None else torch.tensor(0.0, device=device)
            loss = ce + 0.01 * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(ce.item()))
    torch.cuda.synchronize()
    return {"steps": steps, "final_ce": round(sum(losses[-10:]) / 10, 4), "train_sec": round(time.perf_counter() - t0, 2)}


@torch.no_grad()
def eval_em_fast(model: LoopedBlockDiffusionMoE, seqs: list[list[int]], device: torch.device) -> float:
    if not seqs:
        return 0.0
    model.eval()
    hits = 0
    for seq in seqs:
        prompt = torch.tensor([seq[:PROMPT_LEN]], dtype=torch.long, device=device)
        full_ids, _ = model.generate_ar(prompt, max_new_tokens=TARGET_LEN)
        if full_ids[0, PROMPT_LEN : PROMPT_LEN + TARGET_LEN].tolist() == seq[PROMPT_LEN:]:
            hits += 1
    return hits / len(seqs)


def measure_wake_nvme(
    model_cpu: LoopedBlockDiffusionMoE,
    seqs: list[list[int]],
    store_dir: Path,
    device: torch.device,
    cache_slots: int = 32,
) -> tuple[dict[str, Any], list[Any], list[list[int]]]:
    """Run Wake inference on real NVMe c=32 LRU, returning telemetry, I/O trace, and self-generated sequences."""
    m = copy.deepcopy(model_cpu).half().to(device)
    scfg = StorageConfig(
        store_dir=str(store_dir),
        max_vram_experts=cache_slots,
        eviction_policy="lru",
        dtype="float16",
        pinned_buffer=True,
        record_io_trace=True,
    )
    store = NVMeExpertStore(scfg)
    m.export_experts_to_store(store, free_vram=True)
    store.clear_vram_cache()
    store.reset_stats()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    tracker = TelemetryTracker()
    tracker.start_run("wake", {"cache_slots": cache_slots})
    hits = 0
    generated_seqs: list[list[int]] = []

    m.eval()
    with torch.no_grad():
        for seq in seqs:
            prompt = torch.tensor([seq[:PROMPT_LEN]], dtype=torch.long, device=device)

            def _cb(_idx: int, ms: float) -> None:
                tracker.record_token_latency(ms)

            full_ids, _ = m.generate_ar(prompt, max_new_tokens=TARGET_LEN, on_token_callback=_cb)
            row = full_ids[0, :SEQ_LEN].tolist()
            generated_seqs.append(row)
            if row[PROMPT_LEN:] == seq[PROMPT_LEN:]:
                hits += 1

    em = hits / max(1, len(seqs))
    rep = tracker.finish_run(store_stats=store.get_stats(), accuracy=em)
    io_trace = list(getattr(store, "io_trace", []))
    del m, store
    gc.collect()
    torch.cuda.empty_cache()
    return rep, io_trace, generated_seqs


def run_track(
    *,
    track_name: str,
    base_model_cpu: LoopedBlockDiffusionMoE,
    data: dict[str, Any],
    device: torch.device,
    self_replay_only: bool,
) -> list[dict[str, Any]]:
    print(f"\n=== Track: {track_name} (self_replay_only={self_replay_only}) ===", flush=True)
    model = copy.deepcopy(base_model_cpu).float().to(device)
    inject_sleep_lora(model, rank=16, alpha=32.0)
    for blk in model.blocks:
        for p in blk.moe.router.parameters():
            p.requires_grad = True
    model = model.cpu()

    grounded_past_buffer: list[list[int]] = []
    self_gen_buffer: list[list[int]] = []
    prev_hot_set: set[tuple[int, int]] = set()
    ema_scores: dict[tuple[int, int], float] = {}
    history: list[dict[str, Any]] = []
    rng = random.Random(2026 + (99 if self_replay_only else 1))

    for c in range(1, NUM_CYCLES + 1):
        c_info = data["cycles"][c]
        wake_eval_burst = [s for s in c_info["eval"] for _ in range(2)]  # 32 queries in current regime

        # 1. Pre-sleep Wake measurement on current cycle's regime (captures domain-shift spike at Cycle 6!)
        pre_rep, io_trace, self_gen = measure_wake_nvme(
            model, wake_eval_burst, DATA_DIR / "experts" / f"p6_{track_name}_pre_{c}", device, cache_slots=32
        )

        # 2. Sleep consolidation
        model = model.float().to(device)
        pre_snap = snapshot_sleep_state(model)
        if self_replay_only:
            hot_map = select_hot_experts_from_trace(
                io_trace, model.config.n_layers, model.config.num_experts, hot_per_layer=6
            )
        else:
            hot_map, ema_scores = select_hot_experts_ema(
                io_trace, ema_scores, model.config.n_layers, model.config.num_experts,
                hot_per_layer=6, prev_hot=prev_hot_set,
            )
        cur_hot_set = {(l, e) for l, es in hot_map.items() for e in es}
        hot_jaccard = (
            len(prev_hot_set & cur_hot_set) / max(1, len(prev_hot_set | cur_hot_set))
            if prev_hot_set
            else 1.0
        )
        prev_hot_set = cur_hot_set

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=2.0e-3, weight_decay=0.0)
        sleep_steps = 80
        model.train()

        # Prepare sleep sources
        if not self_replay_only:
            # Grounded: current cycle raw data + past cycles grounded replay + base replay
            past_pool = grounded_past_buffer if grounded_past_buffer else data["base_train"]
        else:
            # Unverified self-replay: mix noisy self-generated outputs into replay (tests model collapse)
            self_gen_buffer.extend(self_gen)
            past_pool = self_gen_buffer if self_gen_buffer else data["base_train"]

        for _ in range(sleep_steps):
            if not self_replay_only:
                batch_seqs = (
                    rng.choices(c_info["train"], k=24)
                    + rng.choices(past_pool, k=20)
                    + rng.choices(data["base_train"], k=20)
                )
            else:
                # 50% unverified self-generated replay + 50% current cycle raw
                batch_seqs = rng.choices(c_info["train"], k=24) + rng.choices(past_pool, k=40)

            batch = torch.tensor(batch_seqs, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(batch, mode="causal", return_aux=False)
                logits = out.logits[:, PROMPT_LEN - 1 : -1, :].contiguous()
                labels = batch[:, PROMPT_LEN:].contiguous()
                ce = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
                io_loss = compute_io_affinity_loss(model, batch, hot_map)
                loss = ce + 0.35 * io_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        # Validation & Rollback Gate (active for Grounded; bypassed for unverified Self-Replay to expose collapse)
        base_em = eval_em_fast(model, data["base_val"], device)
        gate_passed = True
        if not self_replay_only and base_em < 0.90:
            restore_sleep_state(model, pre_snap)
            base_em = eval_em_fast(model, data["base_val"], device)
            gate_passed = False

        # Measure cumulative retention across all cycles 1..c
        past_ems = [eval_em_fast(model, data["cycles"][k]["eval"], device) for k in range(1, c + 1)]
        cur_em = past_ems[-1]
        cum_em = sum(past_ems) / len(past_ems)

        model = model.cpu()
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Post-sleep Wake measurement on current cycle's regime
        post_rep, _, _ = measure_wake_nvme(
            model, wake_eval_burst, DATA_DIR / "experts" / f"p6_{track_name}_post_{c}", device, cache_slots=32
        )
        grounded_past_buffer.extend(c_info["train"])

        pre_nvme = (pre_rep.get("nvme_bytes_per_token") or 0) / (1024**2)
        post_nvme = (post_rep.get("nvme_bytes_per_token") or 0) / (1024**2)
        rec = {
            "cycle": c,
            "regime": c_info["regime"],
            "base_em": round(base_em, 4),
            "cur_cycle_em": round(cur_em, 4),
            "cum_past_em": round(cum_em, 4),
            "pre_hit": round((pre_rep.get("cache_hit_rate") or 0), 4),
            "post_hit": round((post_rep.get("cache_hit_rate") or 0), 4),
            "pre_nvme_mib": round(pre_nvme, 2),
            "post_nvme_mib": round(post_nvme, 2),
            "post_toks": round(post_rep.get("tokens_per_sec") or 0, 1),
            "hot_jaccard_prev": round(hot_jaccard, 3),
            "ema_hot_experts": not self_replay_only,
            "gate_passed": gate_passed,
        }
        history.append(rec)
        print(
            f"  C{c:02d} [{c_info['regime']}] | Base={base_em*100:5.1f}% Cur={cur_em*100:5.1f}% Cum={cum_em*100:5.1f}% | "
            f"Hit {rec['pre_hit']*100:4.1f}%->{rec['post_hit']*100:4.1f}% | "
            f"NVMe {pre_nvme:5.2f}->{post_nvme:5.2f} MiB/tok | {rec['post_toks']:5.1f} t/s | "
            f"HotJac={hot_jaccard:.2f} | Gate={gate_passed}",
            flush=True,
        )
    return history


def main() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TravAI Phase 6: 10-Cycle Stability & Domain Shift | {torch.cuda.get_device_name(0)} ===", flush=True)

    data = build_phase6_cycles(seed=2026)
    cfg = ModelConfig(
        vocab_size=512, max_seq_len=32, d_model=512, n_heads=8,
        n_layers=4, num_experts=32, top_k=2, d_ff=2048, default_loops=1, dtype="float16",
    )
    base_model = LoopedBlockDiffusionMoE(cfg).float().to(device)
    pre_info = pretrain_base(base_model, data["base_train"], device, steps=180)
    base_em0 = eval_em_fast(base_model, data["base_val"], device)
    print(f"[Base Pretrain] {pre_info} | initial base_val EM={base_em0*100:.1f}%", flush=True)
    base_model = base_model.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    grounded_hist = run_track(
        track_name="grounded", base_model_cpu=base_model, data=data, device=device, self_replay_only=False
    )
    collapse_hist = run_track(
        track_name="self_replay", base_model_cpu=base_model, data=data, device=device, self_replay_only=True
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase6_long_horizon_report.json"
    save_report(
        {
            "gpu": torch.cuda.get_device_name(0),
            "base_pretrain": {**pre_info, "base_val_em": base_em0},
            "ema_hot_experts": True,
            "grounded_replay": grounded_hist,
            "unverified_self_replay": collapse_hist,
        },
        out_path,
    )
    print(f"\nSaved Phase 6 10-cycle report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
