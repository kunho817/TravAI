"""Phase 15. Resident INT8 OLMoE, Sleep FP16 cache and greedy speculation.

Pass --self-test for a synthetic CPU check without Transformers or model files.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments import run_phase14b_fast_loopd as phase14
from experiments.run_phase12_pretrained_moe import MIB, MODEL, SESSIONS, check_and_extract
from travai.parallel_drafter import (
    AbstainingPromptLookup, HybridParallelDrafter, ParallelDiffusionDraftHead,
    train_parallel_draft_head,
)
from travai.pretrained_moe import GreedyDecoder
from travai.turbo_olmoe import TurboExperts, TurboOLMoE

REPORT = ROOT / "results/phase15_turbo_loopd_report.json"
K, CAPACITY, TAU, TOKENS = 4, 12, 0.45, 64
PHASE12A, PHASE14A = 4.90, 22.35
COSINE_TARGET = 0.9995
NO_L1 = "1_TurboAR_INT8_NoL1"
AR = "2_TurboAR_L1FP16_Sleep"
LOOKUP = "3_Turbo_Abstaining_PromptLookup"
AUTO = "4_Turbo_ParallelHead_AutoK"
HYBRID = "5_Turbo_Hybrid_LoopD"
METHODS = (NO_L1, AR, LOOKUP, AUTO, HYBRID)


@torch.inference_mode()
def weight_quality(turbo, store):
    """Compare both projections of every expert to its original BF16 row."""
    scores = []
    for i, layer in enumerate(turbo.pool.layers):
        e = layer.num_experts
        for start in range(0, e, 4):
            span = slice(start, min(start + 4, e))
            originals = store.rows[i*e + start:i*e + span.stop]
            raw = torch.stack(originals).to(layer.gu_q.device).float()
            gu = layer.gu_q[span].half() * layer.gu_s[span]
            dn = layer.dn_q[span].half() * layer.dn_s[span]
            restored = torch.cat((gu.flatten(1), dn.flatten(1)), 1).float()
            scores.append(F.cosine_similarity(raw, restored, dim=1))
    cosine = torch.cat(scores).cpu()
    if not torch.isfinite(cosine).all():
        raise FloatingPointError("Non-finite reconstructed expert weights")
    minimum = cosine.min().item()
    print(f"BF16 vs INT8 weights | {len(cosine)} experts | min cosine {minimum:.7f}"
          f" | mean {cosine.mean().item():.7f}", flush=True)
    return dict(experts=len(cosine), min_cosine=minimum, mean_cosine=cosine.mean().item(),
                worst_expert=cosine.argmin().item(), threshold=COSINE_TARGET,
                passed=minimum > COSINE_TARGET)


@torch.inference_mode()
def probe(model, prompt, reference=None):
    """Generate freely, then compare next-token logits on the same BF16 prefix."""
    decoder = GreedyDecoder(model)
    ids = decoder.generate(prompt, TOKENS).ids
    prefix = prompt + (ids if reference is None else reference)[:-1]
    inputs = torch.tensor([prefix], device=decoder.device)
    logits = model(input_ids=inputs, use_cache=False, return_dict=True).logits[0, -TOKENS:]
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite quality probe logits")
    return ids, logits.float().cpu()


def load(device, report):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {MODEL} once on CPU", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    options = {"experts_implementation": "eager"} if hasattr(
        transformers.PreTrainedModel, "set_experts_implementation") else {}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True,
        attn_implementation="sdpa", **options)
    cfg = model.config
    if (len(model.model.layers), cfg.num_experts, cfg.num_experts_per_tok,
            cfg.hidden_size, cfg.intermediate_size, cfg._attn_implementation) != (
            16, 64, 8, 2048, 1024, "sdpa"):
        raise ValueError("Expected OLMoE-1B-7B-0125-Instruct with SDPA")
    store, diff = check_and_extract(model)
    report.update(transformers=transformers.__version__, attention=cfg._attn_implementation,
                  first_block_cpu_max_diff=diff, expert_count=store.count)
    quality = report["quality"] = dict(cosine_target=COSINE_TARGET)
    # Separate Phase 12 probes. Neither probe contributes to the Sleep trace.
    prompts = {label: phase14.chat_ids(tokenizer, SESSIONS[key][1][0])
               for label, key in (("Python", "S4"), ("English", "S2"))}
    try:
        if store.dtype != torch.bfloat16 or store.count != 1024:
            raise ValueError("Expected 1,024 BF16 experts")
        model.to(device)
        store.configure(256, "lru", device)
        reference = {label: probe(model, prompt) for label, prompt in prompts.items()}
        store.release_cache()
        turbo = TurboOLMoE(model, store, device=device)
        quality["weights"] = weight_quality(turbo, store)
    finally:
        store.close()
    for label, prompt in prompts.items():
        ref_ids, ref_logits = reference[label]
        ids, logits = probe(turbo, prompt, ref_ids)
        cos = F.cosine_similarity(ref_logits, logits, dim=-1)
        top1 = (ref_logits.argmax(-1) == logits.argmax(-1)).float().mean().item()
        sample = quality[label] = dict(
            prompt_ids=prompt, bf16_ids=ref_ids, int8_ids=ids,
            bf16_text=tokenizer.decode(ref_ids, skip_special_tokens=True),
            int8_text=tokenizer.decode(ids, skip_special_tokens=True),
            mean_logit_cosine=cos.mean().item(), min_logit_cosine=cos.min().item(),
            mean_logit_cosine_passed=cos.mean().item() > COSINE_TARGET,
            teacher_forced_top1_agreement=top1,
            greedy_match_pct=100 * sum(a == b for a, b in zip(ref_ids, ids, strict=True)) / TOKENS)
        print(f"\n{label} | mean logit cosine {cos.mean().item():.7f} | top-1 {top1:.2%}"
              f"\nBF16\n{sample['bf16_text']}\nTurbo INT8\n{sample['int8_text']}", flush=True)
    quality["cosine_checks_passed"] = quality["weights"]["passed"] and all(
        quality[label]["mean_logit_cosine_passed"] for label in prompts)
    if not quality["cosine_checks_passed"]:
        print(f"WARNING | Minimum weight or mean probe logit cosine did not exceed {COSINE_TARGET}",
              flush=True)
    return turbo, tokenizer


def distill(turbo, tokenizer, train, report):
    print("Stage 1 | Collecting frozen FP16 features and unpadded expert routes", flush=True)
    pool = turbo.pool
    pool.trace(True)
    try:
        data, corpus = phase14.collect(turbo, tokenizer, train)
    finally:
        pool.trace(False)
    report["corpus"] = corpus
    freq = torch.stack([layer.frequency for layer in pool.layers]).cpu()
    traced_tokens = (sum(map(len, train)) + corpus["generated_tokens"] - len(train)
                     + len(corpus["source_windows"]) * corpus["window_length"])
    if not (freq.sum(1) == traced_tokens * turbo.config.num_experts_per_tok).all():
        raise RuntimeError("Unexpected per-layer training route count")
    if len(data[0]) < 20000 or data[0].dtype != torch.float16 or data[1].dtype != torch.float16:
        raise RuntimeError("Expected at least 20,000 FP16 feature pairs")

    print("Stage 2 | Training the parallel head and installing the Sleep cache", flush=True)
    start = perf_counter()
    config = dict(d_model=turbo.config.hidden_size, d_draft=512, n_heads=8, d_ff=1024, k=K)
    head = ParallelDiffusionDraftHead(**config)
    device = turbo.model.lm_head.weight.device
    fit = dict(epochs=20, batch_size=256, lr=1e-3)
    metrics = train_parallel_draft_head(head, turbo.model.lm_head, *data, device=device, **fit)
    if any(p.requires_grad or p.grad is not None for p in turbo.model.parameters()):
        raise RuntimeError("Verifier changed during distillation")
    if not all(math.isfinite(row["loss"]) for row in metrics["history"]):
        raise FloatingPointError("Non-finite draft head loss")
    head.eval().requires_grad_(False).to("cpu", dtype=torch.float16)
    report["training"] = dict(config=config, **fit, **metrics, seconds=perf_counter() - start,
                              amp_dtype="bfloat16", inference_dtype="float16",
                              validation_pairs=len(data[0]) // 10, target_offsets=[2, 3, 4, 5])
    del data
    torch.cuda.empty_cache()
    start = perf_counter()
    hot = pool.sleep(CAPACITY).cpu()
    pool.flush()
    l1_bytes = sum(layer.l1_gu_fp16.nbytes + layer.l1_dn_fp16.nbytes for layer in pool.layers)
    l2_bytes = sum(t.nbytes for layer in pool.layers
                   for t in (layer.gu_q, layer.gu_s, layer.dn_q, layer.dn_s))
    report["sleep"] = dict(seconds=perf_counter()-start, c_l1_per_layer=CAPACITY,
                           hot_experts=hot.numel(), expert_ids=hot.tolist(),
                           traced_tokens=traced_tokens, frequencies=freq.tolist(),
                           l1_weights_mib=l1_bytes/MIB, l2_weights_mib=l2_bytes/MIB)
    print("  Validation  " + "  ".join(f"acc_k{i}={metrics[f'acc_k{i}']:.3%}"
                                      for i in range(1, K + 1)))
    print(f"  {hot.numel()} cached experts | L1 {l1_bytes/MIB:.0f} MiB"
          f" | L2 {l2_bytes/MIB:.0f} MiB", flush=True)
    return head


def measure(turbo, tokenizer, tests, warmup, name, drafter):
    pool = turbo.pool
    device = turbo.model.lm_head.weight.device
    phase14.generate(turbo, warmup, drafter, budget=8)
    requests = []
    for index, test in enumerate(tests):
        pool.reset_stats()
        pool.flush()
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        ids, stats = phase14.generate(turbo, test["prompt_ids"], drafter, budget=TOKENS)
        pool.flush()
        elapsed = (perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(device) / MIB
        hits, misses = pool.accesses()
        if (len(ids) != TOKENS or len(stats["itl_ms"]) != TOKENS - 1
                or stats["accepted"] + stats["verify_calls"] != TOKENS
                or not hits + misses or (name == NO_L1 and hits)):
            raise RuntimeError(f"Invalid counters for {name} prompt {index}")
        requests.append(dict(prompt_index=index, category=test["category"], ids=ids, stats=stats,
                             text=tokenizer.decode(ids, skip_special_tokens=True),
                             elapsed_ms=elapsed, peak_vram_mb=peak, hits=hits, misses=misses))
    return requests


def summarize(requests, baseline=None):
    metrics = phase14.summarize(requests, baseline)
    hits = sum(q["hits"] for q in requests)
    misses = sum(q["misses"] for q in requests)
    metrics.update(speedup_vs_phase12a=metrics["tok_s"] / PHASE12A,
                   speedup_vs_phase14a=metrics["tok_s"] / PHASE14A,
                   speedup_vs_turbo_ar=metrics.pop("speedup_vs_fast_ar"),
                   hits=hits, misses=misses, l1_hit_rate=hits / (hits + misses),
                   exact_sequences=sum(not q["mismatch_positions"] for q in requests))
    return metrics


def add_result(runs, name, requests, capacity):
    reference = None if name == AR else runs[AR]
    base = reference["requests"] if reference else requests
    for q, r in zip(requests, base, strict=True):
        if (q["prompt_index"], q["category"]) != (r["prompt_index"], r["category"]):
            raise RuntimeError("Unaligned benchmark requests")
        diff = [i for i, (a, b) in enumerate(zip(q["ids"], r["ids"], strict=True)) if a != b]
        q.update(mismatch_positions=diff, exact_match_pct=100 * (1 - len(diff) / len(q["ids"])))
        if diff:
            print(f"  {name} prompt {q['prompt_index']} | {len(diff)} mismatches"
                  f" | first at {diff[0]} | AR {r['ids'][diff[0]]} vs {q['ids'][diff[0]]}")
    overall = summarize(requests, reference["overall"]["tok_s"] if reference else None)
    categories = {}
    for cat in phase14.TEST_PROMPTS:
        speed = reference["by_category"][cat]["tok_s"] if reference else None
        categories[cat] = summarize([q for q in requests if q["category"] == cat], speed)
    runs[name] = dict(c_l1_per_layer=capacity, overall=overall, by_category=categories,
                      requests=requests)
    print(f"  {overall['tok_s']:.2f} tok/s | {overall['matching_tokens']}/{overall['tokens']}"
          f" matched ({overall['exact_match_pct']:.4f}%)", flush=True)


def print_results(runs, tests):
    for category in (None, *phase14.TEST_PROMPTS):
        print(f"\n{category or 'Overall'} | speed ratios vs Phase 12A, Phase 14A and Turbo AR")
        print(f"{'Method':32}  tok/s    12A    14A     AR     match      L1  accept  tok/pass"
              " abstain  TTFT ms  ITL p95 ms    MiB")
        for name in METHODS:
            run = runs[name]
            m = run["by_category"][category] if category else run["overall"]
            print(f"{name:32} {m['tok_s']:6.2f} {m['speedup_vs_phase12a']:5.2f}x"
                  f" {m['speedup_vs_phase14a']:5.2f}x {m['speedup_vs_turbo_ar']:5.2f}x"
                  f" {m['exact_match_pct']:8.4f}% {m['l1_hit_rate']:7.2%} {m['acceptance_rate']:7.2%}"
                  f" {m['mean_tokens_per_verify']:9.3f} {m['abstain_pct']:6.2f}%"
                  f" {m['ttft_ms']:8.1f} {m['itl_p95_ms']:11.2f} {m['peak_vram_mb']:6.0f}")
    for name, category in ((AR, "Code Editing"), (HYBRID, "Coding")):
        q = next(r for r in runs[name]["requests"] if r["category"] == category)
        print(f"\nPython sample | {name}\n{tests[q['prompt_index']]['prompt']}\n{q['text']}")


def save(report, start):
    report["runtime_s"] = perf_counter() - start
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    phase14.write_atomic(REPORT, lambda path: path.write_text(payload, encoding="utf-8"))


def benchmark():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 15 requires CUDA and BF16 support. Use --self-test for CPU.")
    start = perf_counter()
    torch.manual_seed(phase14.SEED)
    device = torch.device("cuda", torch.cuda.current_device())
    report = dict(model=str(MODEL), seed=phase14.SEED, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(device), frozen=True, shared_dtype="float16",
                  tokens_per_request=TOKENS, max_k=K, tau_conf=TAU, runs={}, complete=False,
                  baselines_tok_s=dict(phase12a=PHASE12A, phase14a=PHASE14A),
                  protocol=[
                      "Same 12 Phase 14B prompts. Fixed budgets include EOS, prefill and drain.",
                      "Exact match compares aligned token IDs with Sleep AR in the same category.",
                      "L1 hit rate counts distinct expert loads per layer per forward, including prefill.",
                      "Acceptance is accepted/proposed. Abstention excludes forced zero-width passes.",
                      "Tokens per verify includes prefill. AR has zero draft attempts.",
                      "Mean TTFT and pooled p95 ITL in ms. Peak allocated VRAM in MiB.",
                      "Weight cosine compares reconstructed experts. Logits use shared BF16 prefixes.",
                  ])
    turbo, tokenizer = load(device, report)
    train, tests = phase14.workloads(tokenizer)
    report["tests"] = tests
    head = distill(turbo, tokenizer, train, report)
    save(report, start)
    # Run Sleep AR first for immediate parity auditing. Free L1 for the last
    # method so its reported peak excludes all cached FP16 experts.
    drafters = {AR: None, LOOKUP: AbstainingPromptLookup(max_k=K),
                AUTO: phase14.GatedHead(head, tau_conf=TAU),
                HYBRID: HybridParallelDrafter(head, tau_conf=TAU, max_k=K), NO_L1: None}
    report["execution_order"] = list(drafters)
    runs = report["runs"]
    print("Stage 3 | Held-out greedy decoding", flush=True)
    for name, drafter in drafters.items():
        head.to(device if name in (AUTO, HYBRID) else "cpu")
        if name == NO_L1:
            turbo.pool.sleep(0)
            torch.cuda.empty_cache()
        print(f"  {name}", flush=True)
        requests = measure(turbo, tokenizer, tests, train[0], name, drafter)
        add_result(runs, name, requests, turbo.pool.c_l1_per_layer)
        save(report, start)
    report["runs"] = {name: runs[name] for name in METHODS}
    report["complete"] = True
    save(report, start)
    print_results(runs, tests)
    print(f"\nSaved {REPORT}", flush=True)


@torch.no_grad()
def self_test():
    """Exercise mixed, all-hit and all-miss routes, repeated IDs and empty rows."""
    torch.set_num_threads(1)
    torch.manual_seed(15)
    h, d, e = 32, 24, 64
    rows = (torch.randn(e, 3*h*d) * 0.1).bfloat16()
    rows[0, :h] = 0
    layer = TurboExperts(list(rows), h, d, "cpu")
    layer.frequency.copy_(torch.arange(e).roll(12))
    cases = []
    for t in (1, 2, 3, 4, 5, 128):
        x = torch.randn(1, t, h).half()
        weights, ids = torch.randn(t, e).softmax(-1).topk(8)
        ids[:, :2] = torch.tensor([0, 63])
        # Keep top-k unique within a token while sharing routes across tokens.
        ids[:, 2:] = torch.rand(t, e-2).topk(6).indices + 1
        cases.append((x, ids, weights))
    for start in (0, 32):
        cases.append((cases[0][0], torch.arange(start, start+8)[None], cases[0][2]))
    baseline = [layer(*case) for case in cases]
    # Cross-check dispatch independently of both BMM paths.
    x, ids, weights = cases[4]
    reference = torch.zeros_like(x[0])
    for expert in range(e):
        token, rank = torch.where(ids == expert)
        if not len(token):
            continue
        gu = layer.gu_q[expert].half() * layer.gu_s[expert]
        dn = layer.dn_q[expert].half() * layer.dn_s[expert]
        gate, up = F.linear(x[0, token], gu).chunk(2, -1)
        reference[token] += (F.linear(F.silu(gate) * up, dn) * weights[token, rank, None]).half()
    torch.testing.assert_close(baseline[4][0], reference, rtol=1e-3, atol=1e-4)
    selected = layer.sleep(CAPACITY)
    assert selected.tolist() == list(reversed(range(CAPACITY)))
    assert layer.l1_slot_map.dtype == torch.int32
    assert (layer.l1_slot_map[CAPACITY:] == -1).all()
    assert not layer.gu_q[0, 0].any()
    snapshot = [t.clone() for t in (layer.l1_slot_map, layer.l1_gu_fp16, layer.l1_dn_fp16)]
    worst = 0.0
    for case, expected in zip(cases, baseline, strict=True):
        layer.hits = layer.misses = 0
        result = layer(*case)
        unique = case[1].unique()
        assert layer.hits == (unique < CAPACITY).sum().item()
        assert layer.hits + layer.misses == len(unique)
        worst = max(worst, (result - expected).abs().max().item())
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    for saved, current in zip(snapshot, (layer.l1_slot_map, layer.l1_gu_fp16, layer.l1_dn_fp16)):
        assert torch.equal(saved, current)
    layer.sleep(0)
    assert torch.equal(layer(*cases[0]), baseline[0])
    print(f"CPU INT8 L2 vs FP16 Sleep L1 | c_l1=0 vs 12 | max_diff={worst:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run synthetic CPU checks only")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if parser.parse_args().self_test:
        self_test()
    else:
        benchmark()
