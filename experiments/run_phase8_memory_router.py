"""TravAI Phase 8: All-RAG vs All-Sleep vs Hybrid Economic Memory Router Benchmark."""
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
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig
from travai.dataset import SpecialTokens
from travai.memory_router import (
    EconomicMemoryRouter,
    EconomicPolicyConfig,
    MemoryRecord,
    SSDRAGStore,
)
from travai.sleep_consolidation import SleepConfig, inject_sleep_lora, merge_sleep_lora
from travai.telemetry import save_report

QUERY_LEN = 6   # [BOS, Q_FACT, cat_tok, id_hi, id_lo, ANS]
VAL_LEN = 4     # 4-token answer
RAG_CTX_PAD = 40  # Realistic retrieved context chunk length prepended in RAG mode


def _make_fact(cat_id: int, idx: int, rng: random.Random) -> tuple[list[int], list[int]]:
    prompt = [int(SpecialTokens.BOS), int(SpecialTokens.Q_FACT), 16 + cat_id, 32 + (idx // 32), 64 + (idx % 32), int(SpecialTokens.ANS)]
    val = [128 + rng.randint(0, 127) for _ in range(VAL_LEN)]
    return prompt, val


def _make_rag_prompt(query_prompt: list[int], retrieved_val: list[int]) -> list[int]:
    """Simulate realistic in-context RAG: retrieved context chunk + [SEP] + retrieved_val + [SEP] + query."""
    filler = [260 + (i % 64) for i in range(RAG_CTX_PAD)]
    # Model learns to copy the 4-token value right after SEP when RAG context is present
    return [int(SpecialTokens.BOS)] + filler + [int(SpecialTokens.SEP)] + retrieved_val + query_prompt[1:]


def build_phase8_workload(seed: int = 2026) -> dict[str, Any]:
    rng = random.Random(seed)
    records: list[MemoryRecord] = []

    # 1. Stable High-Reuse (8 items x 25 queries = 200 queries)
    for i in range(8):
        p, v = _make_fact(0, i, rng)
        records.append(MemoryRecord(key=f"stable_{i}", category="stable_high", prompt_tokens=p, value_tokens=v, is_volatile=False))

    # 2. One-Off Episodic (60 items x 1 query = 60 queries)
    for i in range(60):
        p, v = _make_fact(1, i, rng)
        records.append(MemoryRecord(key=f"oneoff_{i}", category="oneoff", prompt_tokens=p, value_tokens=v, is_volatile=False))

    # 3. Volatile Facts (10 items x 4 queries = 40 queries; values mutate midway!)
    volatile_updates: dict[str, list[int]] = {}
    for i in range(10):
        p, v = _make_fact(2, i, rng)
        records.append(MemoryRecord(key=f"volatile_{i}", category="volatile", prompt_tokens=p, value_tokens=v, is_volatile=True))
        # Mutated ground truth after mid-stream update
        volatile_updates[f"volatile_{i}"] = [128 + ((x - 128 + 37) % 128) for x in v]

    expected_queries = {}
    for r in records:
        if r.category == "stable_high":
            expected_queries[r.key] = 25
        elif r.category == "oneoff":
            expected_queries[r.key] = 1
        else:
            expected_queries[r.key] = 4

    # Build 300-query chronological stream (first half before volatile mutation, second half after)
    first_half: list[tuple[str, bool]] = []   # (key, is_post_mutation)
    second_half: list[tuple[str, bool]] = []
    for i in range(8):
        first_half.extend([(f"stable_{i}", False)] * 12)
        second_half.extend([(f"stable_{i}", True)] * 13)
    for i in range(30):
        first_half.append((f"oneoff_{i}", False))
    for i in range(30, 60):
        second_half.append((f"oneoff_{i}", True))
    for i in range(10):
        first_half.extend([(f"volatile_{i}", False)] * 2)
        second_half.extend([(f"volatile_{i}", True)] * 2)

    rng.shuffle(first_half)
    rng.shuffle(second_half)
    return {
        "records": records,
        "volatile_updates": volatile_updates,
        "expected_queries": expected_queries,
        "first_half": first_half,
        "second_half": second_half,
    }


def pretrain_rag_reader(model: LoopedBlockDiffusionMoE, device: torch.device, steps: int = 180) -> float:
    """Train the base model to reliably extract & copy values from in-context RAG prompts."""
    rng = random.Random(2026)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    for _ in range(steps):
        seqs = []
        for _ in range(32):
            p, v = _make_fact(rng.randint(0, 2), rng.randint(0, 99), rng)
            rag_p = _make_rag_prompt(p, v)
            seqs.append(rag_p + v)
        batch = torch.tensor(seqs, dtype=torch.long, device=device)
        prompt_len = len(seqs[0]) - VAL_LEN
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch, mode="causal", return_aux=False)
            logits = out.logits[:, prompt_len - 1 : -1, :].contiguous()
            labels = batch[:, prompt_len:].contiguous()
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    return round(time.perf_counter() - t0, 2)


@torch.no_grad()
def _rag_em(model: LoopedBlockDiffusionMoE, batch: torch.Tensor) -> float:
    """Check all four causal next-token predictions on held-out RAG sequences."""
    model.eval()
    logits = model(batch[:, :-1], mode="causal").logits
    predictions = logits[:, -VAL_LEN:].argmax(dim=-1)
    return predictions.eq(batch[:, -VAL_LEN:]).all(dim=1).float().mean().item()


@torch.no_grad()
def _merge_and_verify(model: LoopedBlockDiffusionMoE, prompts: torch.Tensor) -> float:
    """Check FP32 logits before the separate FP16 deployment conversion."""
    model.eval()
    reference = model(prompts, mode="causal").logits
    if not merge_sleep_lora(model):
        raise RuntimeError("Expected unmerged sleep adapters")
    merged = model(prompts, mode="causal").logits
    max_diff = (merged - reference).abs().max().item()
    if not max_diff < 1e-3:
        raise RuntimeError(f"LoRA merge changed FP32 logits by {max_diff} (limit 1e-3)")
    return max_diff


def sleep_consolidate_records(
    base_model_cpu: LoopedBlockDiffusionMoE,
    records_to_learn: list[MemoryRecord],
    device: torch.device,
    steps_per_item: int = 8,
) -> tuple[LoopedBlockDiffusionMoE, dict[str, Any]]:
    """Train a Sleep LoRA adapter on promoted records + RAG-reading replay so RAG capability is preserved."""
    m = copy.deepcopy(base_model_cpu).float().to(device)
    # Keep the validation stream independent of pretraining and Sleep replay.
    val_rng = random.Random(2027)
    validation = []
    for i in range(32):
        prompt, value = _make_fact(i % 3, i, val_rng)
        validation.append(_make_rag_prompt(prompt, value) + value)
    val_batch = torch.tensor(validation, dtype=torch.long, device=device)
    t0 = time.perf_counter()
    pre_em = _rag_em(m, val_batch)
    inject_sleep_lora(m, rank=16, alpha=32.0)
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3.0e-3)
    rng = random.Random(2026)

    total_steps = max(40, min(320, len(records_to_learn) * steps_per_item))
    m.train()
    for _ in range(total_steps):
        # 1. Direct query -> value (no RAG context needed!)
        direct_recs = rng.choices(records_to_learn, k=16)
        direct_batch = torch.tensor([r.prompt_tokens + r.value_tokens for r in direct_recs], dtype=torch.long, device=device)

        # 2. RAG replay batch (preserves ability to read SSD RAG context for non-promoted items)
        rag_seqs = []
        for _ in range(16):
            p, v = _make_fact(rng.randint(0, 2), rng.randint(0, 99), rng)
            rag_seqs.append(_make_rag_prompt(p, v) + v)
        rag_batch = torch.tensor(rag_seqs, dtype=torch.long, device=device)
        rag_plen = len(rag_seqs[0]) - VAL_LEN

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out1 = m(direct_batch, mode="causal", return_aux=False)
            l1 = F.cross_entropy(
                out1.logits[:, QUERY_LEN - 1 : -1, :].reshape(-1, out1.logits.size(-1)),
                direct_batch[:, QUERY_LEN:].reshape(-1),
            )
            out2 = m(rag_batch, mode="causal", return_aux=False)
            l2 = F.cross_entropy(
                out2.logits[:, rag_plen - 1 : -1, :].reshape(-1, out2.logits.size(-1)),
                rag_batch[:, rag_plen:].reshape(-1),
            )
            loss = l1 + 0.5 * l2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
    post_em = _rag_em(m, val_batch)
    gate_passed = pre_em - post_em <= SleepConfig().max_forgetting_drop
    merge_max_diff = None
    if gate_passed:
        prompts = torch.tensor([r.prompt_tokens for r in records_to_learn[:8]], device=device)
        merge_max_diff = _merge_and_verify(m, prompts)
    else:
        # The untouched base is the rollback checkpoint. Route every key to RAG.
        m = copy.deepcopy(base_model_cpu).to(device)
    m = m.eval().half()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sleep_ms = (time.perf_counter() - t0) * 1000.0
    return m, {
        "sleep_ms": round(sleep_ms, 1),
        "gate_passed": gate_passed,
        "pre_rag_em": pre_em,
        "post_rag_em": post_em,
        "lora_merged": merge_max_diff is not None,
        "merge_max_diff": merge_max_diff,
    }


@torch.no_grad()
def evaluate_strategy(
    *,
    name: str,
    model: LoopedBlockDiffusionMoE,
    workload: dict[str, Any],
    promoted_keys: set[str],
    rag_store: SSDRAGStore,
    sleep_stats: dict[str, Any] | None = None,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    if sleep_stats is None:
        sleep_stats = {"sleep_ms": 0.0, "lora_merged": False, "merge_max_diff": None}
    elif not sleep_stats["gate_passed"]:
        promoted_keys = set()
    rag_store.reset_stats()
    records_by_key = {r.key: copy.deepcopy(r) for r in workload["records"]}
    rag_store.save_all(list(records_by_key.values()))

    cat_hits = {"stable_high": 0, "oneoff": 0, "volatile_pre": 0, "volatile_post": 0}
    cat_tot = {"stable_high": 0, "oneoff": 0, "volatile_pre": 0, "volatile_post": 0}
    total_prompt_toks = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    def _run_half(stream: list[tuple[str, bool]]) -> None:
        nonlocal total_prompt_toks
        for key, is_post in stream:
            rec = records_by_key[key]
            truth = workload["volatile_updates"][key] if (is_post and rec.is_volatile) else rec.value_tokens
            if key in promoted_keys:
                prompt_toks = rec.prompt_tokens
            else:
                retrieved = rag_store.retrieve(key)
                prompt_toks = _make_rag_prompt(rec.prompt_tokens, retrieved)

            total_prompt_toks += len(prompt_toks)
            p_tensor = torch.tensor([prompt_toks], dtype=torch.long, device=device)
            full_ids, _ = model.generate_ar(p_tensor, max_new_tokens=VAL_LEN)
            pred = full_ids[0, len(prompt_toks) : len(prompt_toks) + VAL_LEN].tolist()

            bucket = "volatile_post" if (rec.is_volatile and is_post) else ("volatile_pre" if rec.is_volatile else rec.category)
            cat_tot[bucket] += 1
            if pred == truth:
                cat_hits[bucket] += 1

    _run_half(workload["first_half"])

    # Mid-stream: volatile facts change! Update SSD RAG store immediately (0 sleep cost).
    for vkey, new_val in workload["volatile_updates"].items():
        rag_store.update_record(vkey, new_val)

    _run_half(workload["second_half"])

    torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0
    total_q = sum(cat_tot.values())
    overall_em = sum(cat_hits.values()) / max(1, total_q)
    rag_stats = rag_store.get_stats()

    return {
        "strategy": name,
        "promoted_items": len(promoted_keys),
        "rag_items": len(records_by_key) - len(promoted_keys),
        "overall_em": round(overall_em, 4),
        "stable_em": round(cat_hits["stable_high"] / max(1, cat_tot["stable_high"]), 4),
        "oneoff_em": round(cat_hits["oneoff"] / max(1, cat_tot["oneoff"]), 4),
        "volatile_pre_em": round(cat_hits["volatile_pre"] / max(1, cat_tot["volatile_pre"]), 4),
        "volatile_post_em": round(cat_hits["volatile_post"] / max(1, cat_tot["volatile_post"]), 4),
        "avg_prompt_tokens": round(total_prompt_toks / max(1, total_q), 1),
        "infer_ms": round(infer_ms, 1),
        **sleep_stats,
        "total_cost_ms": round(infer_ms + sleep_stats["sleep_ms"], 1),
        **rag_stats,
    }


def main() -> None:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TravAI Phase 8: RAG vs Sleep Adapter Economic Memory Router | {torch.cuda.get_device_name(0)} ===", flush=True)

    workload = build_phase8_workload(seed=2026)
    cfg = ModelConfig(
        vocab_size=512, max_seq_len=96, d_model=256, n_heads=8,
        n_layers=2, num_experts=8, top_k=2, d_ff=1024, default_loops=1, dtype="float16",
    )
    base_model = LoopedBlockDiffusionMoE(cfg).float().to(device)
    pre_sec = pretrain_rag_reader(base_model, device, steps=220)
    print(f"[Base RAG-Reader Pretrain] {pre_sec}s", flush=True)
    base_cpu = base_model.cpu()
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    rag_store = SSDRAGStore(DATA_DIR / "phase8_rag_store.jsonl")
    results: list[dict[str, Any]] = []

    # 1. All-RAG (no sleep promotion)
    m_rag = copy.deepcopy(base_cpu).half().to(device)
    r_rag = evaluate_strategy(
        name="1_All_RAG", model=m_rag, workload=workload, promoted_keys=set(),
        rag_store=rag_store, device=device,
    )
    results.append(r_rag)
    del m_rag

    # 2. All-Sleep (indiscriminately promote ALL 78 records into Sleep LoRA)
    m_all_sleep, sleep_all_stats = sleep_consolidate_records(base_cpu, workload["records"], device, steps_per_item=4)
    r_all_sleep = evaluate_strategy(
        name="2_All_Sleep", model=m_all_sleep, workload=workload,
        promoted_keys={r.key for r in workload["records"]},
        rag_store=rag_store, sleep_stats=sleep_all_stats, device=device,
    )
    results.append(r_all_sleep)
    del m_all_sleep

    # 3. Hybrid Economic Router (promote ONLY N > N* & non-volatile)
    router = EconomicMemoryRouter(EconomicPolicyConfig(c_retrieval_ms=3.5, c_adapted_ms=0.2, c_sleep_per_item_ms=40.0, min_expected_queries=8))
    promoted_recs, kept_rag_recs = router.partition(workload["records"], workload["expected_queries"])
    print(f"[Economic Router] N*={router.breakeven_n():.1f} | promoted={len(promoted_recs)} (stable) | kept_in_RAG={len(kept_rag_recs)} (oneoff+volatile)", flush=True)

    m_hyb, sleep_hyb_stats = sleep_consolidate_records(base_cpu, promoted_recs, device, steps_per_item=10)
    r_hyb = evaluate_strategy(
        name="3_Hybrid_Economic", model=m_hyb, workload=workload,
        promoted_keys={r.key for r in promoted_recs},
        rag_store=rag_store, sleep_stats=sleep_hyb_stats, device=device,
    )
    results.append(r_hyb)
    del m_hyb

    print("\n=== PHASE 8 RESULTS (300 Mixed Queries: 200 Stable + 60 One-Off + 40 Volatile) ===", flush=True)
    hdr = f"{'Strategy':18s} | {'Prom/RAG':8s} | {'AllEM':6s} {'StabEM':6s} {'1OffEM':6s} {'VolPost':7s} | {'AvgTok':6s} {'InferMs':8s} {'SleepMs':8s} {'TotalMs':8s} {'RAG_KB':6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in results:
        print(
            f"{r['strategy']:18s} | {r['promoted_items']:3d}/{r['rag_items']:<4d} | "
            f"{r['overall_em']*100:5.1f}% {r['stable_em']*100:5.1f}% {r['oneoff_em']*100:5.1f}% {r['volatile_post_em']*100:6.1f}% | "
            f"{r['avg_prompt_tokens']:6.1f} {r['infer_ms']:8.1f} {r['sleep_ms']:8.1f} {r['total_cost_ms']:8.1f} {r['rag_kb_read']:6.1f}",
            flush=True,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase8_memory_router_report.json"
    save_report({"gpu": torch.cuda.get_device_name(0), "breakeven_n": router.breakeven_n(), "results": results}, out_path)
    print(f"\nSaved Phase 8 report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
