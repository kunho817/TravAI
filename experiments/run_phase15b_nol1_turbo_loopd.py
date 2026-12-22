"""Phase 15B — Hybrid Parallel LoopD directly on 25–28 tok/s TurboOLMoE INT8 (NoL1, 7.85 GB VRAM).

Combines Phase 15's two breakthroughs:
1. `TurboOLMoE INT8 NoL1` (zero L1 split syncs, 7.85 GB VRAM, 25.69–28.16 tok/s base AR, 0.99996 weight cosine).
2. `HybridParallelDrafter` (AbstainingPromptLookup + ParallelDiffusionDraftHead) running directly on NoL1!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_phase14b_fast_loopd as phase14
from experiments import run_phase15_turbo_loopd as p15
from travai.parallel_drafter import AbstainingPromptLookup, HybridParallelDrafter

REPORT = ROOT / "results" / "phase15b_nol1_turbo_loopd_report.json"


def main() -> None:
    start = perf_counter()
    torch.manual_seed(phase14.SEED)
    device = torch.device("cuda", torch.cuda.current_device())
    report = dict(
        model=str(p15.MODEL),
        engine="TurboOLMoE INT8 L2 (NoL1, FP16 shared, SDPA, 7.85 GB VRAM)",
        seed=phase14.SEED,
        gpu=torch.cuda.get_device_name(device),
        tokens_per_request=p15.TOKENS,
        max_k=p15.K,
        runs={},
    )
    turbo, tokenizer = p15.load(device, report)
    train, tests = phase14.workloads(tokenizer)
    report["tests"] = tests
    head = p15.distill(turbo, tokenizer, train, report)

    # Disable L1 split syncs -> pure 25–28 tok/s INT8 L2 path in 7.85 GB VRAM!
    turbo.pool.sleep(0)
    torch.cuda.empty_cache()

    drafters = {
        "1_TurboAR_INT8_NoL1": None,
        "2_NoL1_Abstaining_PromptLookup": AbstainingPromptLookup(max_k=p15.K),
        "3_NoL1_ParallelHead_tau045": phase14.GatedHead(head, tau_conf=0.45),
        "4_NoL1_ParallelHead_tau055": phase14.GatedHead(head, tau_conf=0.55),
        "5_NoL1_Hybrid_LoopD_tau045": HybridParallelDrafter(head, tau_conf=0.45, max_k=p15.K),
        "6_NoL1_Hybrid_LoopD_tau055": HybridParallelDrafter(head, tau_conf=0.55, max_k=p15.K),
    }

    runs = report["runs"]
    ar_ref = None
    print("Stage 3 | Held-out greedy decoding on TurboOLMoE INT8 NoL1 (7.85 GB VRAM)", flush=True)
    for name, drafter in drafters.items():
        head.to(device if drafter is not None and name != "2_NoL1_Abstaining_PromptLookup" else "cpu")
        print(f"  {name}", flush=True)
        requests = p15.measure(turbo, tokenizer, tests, train[0], name, drafter)
        base_reqs = ar_ref["requests"] if ar_ref else requests
        for q, r in zip(requests, base_reqs, strict=True):
            diff = [i for i, (a, b) in enumerate(zip(q["ids"], r["ids"], strict=True)) if a != b]
            q.update(mismatch_positions=diff, exact_match_pct=100.0 * (1 - len(diff) / len(q["ids"])))
        overall = p15.summarize(requests, ar_ref["overall"]["tok_s"] if ar_ref else None)
        by_cat = {}
        for cat in ("Code Editing", "Coding", "Prose"):
            c_reqs = [r for r in requests if r["category"] == cat]
            c_speed = ar_ref["by_category"][cat]["tok_s"] if ar_ref else None
            by_cat[cat] = p15.summarize(c_reqs, c_speed)
        runs[name] = dict(overall=overall, by_category=by_cat, requests=requests)
        if ar_ref is None:
            ar_ref = runs[name]

    for title, cat in (("Overall", None), ("Code Editing", "Code Editing"), ("Coding", "Coding"), ("Prose", "Prose")):
        print(f"\n=== {title} (NoL1 7.85 GB VRAM) ===")
        print(f"{'Method':32}  tok/s    12A    14A   vsAR     match  accept  tok/pass abstain  TTFT ms  p95 ms   MiB")
        for name in drafters:
            m = runs[name]["by_category"][cat] if cat else runs[name]["overall"]
            print(
                f"{name:32} {m['tok_s']:6.2f} {m['speedup_vs_phase12a']:5.2f}x"
                f" {m['speedup_vs_phase14a']:5.2f}x {m['speedup_vs_turbo_ar']:5.2f}x"
                f" {m['exact_match_pct']:8.2f}% {m['acceptance_rate']:6.1%}"
                f" {m['mean_tokens_per_verify']:9.3f} {m['abstain_pct']:6.1f}%"
                f" {m['ttft_ms']:8.1f} {m['itl_p95_ms']:7.1f} {m['peak_vram_mb']:5.0f}"
            )

    report["runtime_s"] = perf_counter() - start
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {REPORT} in {report['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
