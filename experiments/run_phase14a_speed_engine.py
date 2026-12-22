"""Phase 14A OLMoE INT4 BMM parity and speed. Use --self-test for CPU only."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.run_phase12_pretrained_moe import MIB, MODEL, SESSIONS, TOKENS
from experiments.run_phase12b_int4_async import PROBE_TOKENS, load
from experiments.run_phase13_multisession import SESSIONS as VISITS, TOKENS as VISIT_TOKENS, WARM_LIMIT
from travai.fast_olmoe import ALL_VRAM, SLEEP, TIERED, ExpertPool, FastOLMoE, SlotCache
from travai.int4_expert_store import GROUP_SIZE, Int4ExpertStore, bind_int4
from travai.pretrained_moe import GreedyDecoder, extract_experts

REPORT = ROOT / "results/phase14a_speed_engine_report.json"
BASELINES = {"chronological": 6.42, "S4": 7.39}
CONDITIONS = (
    ("1_AllVRAM_INT4_FastBMM", ALL_VRAM, 1024, "lru"),
    ("2_Tiered_c768_O1_LRU", TIERED, 768, "lru"),
    ("3_Tiered_c768_O1_TravAI_Sleep", TIERED, 768, SLEEP),
    ("4_Tiered_c384_O1_LRU", TIERED, 384, "lru"),
    ("5_Tiered_c384_O1_TravAI_Sleep", TIERED, 384, SLEEP),
)


def workloads(tokenizer, inputs):
    visits = []
    for name, (domain, prompts) in VISITS.items():
        chats = [tokenizer.apply_chat_template([dict(role="user", content=p)],
                                               tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        encoded = [tokenizer.encode(chat, add_special_tokens=False) for chat in chats]
        visits.append((name, domain, encoded, VISIT_TOKENS))
    return {"chronological": visits, "S4": [("S4", "python", inputs["S4"], TOKENS)]}


@torch.inference_mode()
def probe(model, inputs, tokenizer):
    """Collect the full vocabulary at prefill, decode and eight-position verification."""
    decoder = GreedyDecoder(model)
    results = {}
    for name in ("S4", "S2"):
        prompt = inputs[name][0]
        cache = decoder.cache_factory()
        kwargs = {decoder.cache_kw: cache, "use_cache": True, "return_dict": True}
        tokens, logits = [], []
        ids = torch.tensor([prompt], device=decoder.device)
        for step in range(PROBE_TOKENS + 1):
            verify = step == PROBE_TOKENS
            if verify:
                ids = torch.tensor([prompt[-8:]], device=decoder.device)
            if decoder.keep_kw:
                kwargs[decoder.keep_kw] = 8 if verify else 1
            if isinstance(model, FastOLMoE) and (step == 0 or verify):
                output, hidden = model(input_ids=ids, return_last_hidden=True, **kwargs)
                if hidden.shape != (*ids.shape, model.config.hidden_size):
                    raise RuntimeError("Incomplete final hidden state")
            else:
                output = model(input_ids=ids, **kwargs)
            scores = output.logits[0, -8 if verify else -1:]
            logits.append(scores.cpu())
            if not verify:
                ids = scores.argmax(-1).view(1, 1)
                tokens.append(ids.item())
        results[name] = dict(logits=torch.cat(logits).float(), ids=tokens,
                             text=tokenizer.decode(tokens, skip_special_tokens=True))
    return results


def reference(model, store, tokenizer, inputs):
    """Use Phase 12B directly. S1 alone seeds the standalone S4 Sleep replay."""
    with bind_int4(model, store):
        store.configure(store.count, "lru", next(model.parameters()).device)
        try:
            decoder = GreedyDecoder(model)
            for ids in inputs["S1"]:
                decoder.generate(ids, TOKENS)
            history = store.trace.copy()
            store.begin_session("probe")
            expected = probe(model, inputs, tokenizer)
        finally:
            store.release_cache()
    return history, expected


def parity(fast, expected, tokenizer, inputs):
    actual = probe(fast, inputs, tokenizer)
    checks = {}
    for name, result in actual.items():
        diff = (result["logits"] - expected[name]["logits"]).abs()
        peak = diff.max().item()
        equal = result["ids"] == expected[name]["ids"]
        checks[name] = dict(max_diff=peak, decode_max_diff=diff[:-8].max().item(),
                            verify_max_diff=diff[-8:].max().item(), token_parity=equal,
                            passed=peak < 1e-2 and equal, reference_ids=expected[name]["ids"],
                            ids=result["ids"], text=result["text"])
        print(f"  {name} BF16 logits max_diff={peak:.6g}  greedy parity={equal}", flush=True)
    return checks


def measure(fast, tokenizer, workload, visits, history, baseline):
    decoder, pool = GreedyDecoder(fast), fast.pool
    sessions = []
    pool.flush()
    torch.cuda.reset_peak_memory_stats(decoder.device)
    for name, domain, prompts, budget in visits:
        standalone = workload == "S4"
        pool.begin_session(domain, [(domain, history)] if standalone else (),
                           warm_limit=pool.capacity if standalone else WARM_LIMIT)
        start = perf_counter()
        outputs = [decoder.generate(ids, budget) for ids in prompts]
        pool.flush()
        infer_ms = (perf_counter() - start) * 1000
        cache = pool.cache
        requests = []
        for prompt, generation in zip(prompts, outputs, strict=True):
            if len(generation.ids) != budget:
                raise RuntimeError("Incomplete greedy generation")
            requests.append(dict(**asdict(generation), prompt_tokens=len(prompt),
                                 text=tokenizer.decode(generation.ids, skip_special_tokens=True)))
        sessions.append(dict(session=name, domain=domain, requests=requests, infer_ms=infer_ms,
                             sleep_ms=pool.sleep_ms, warm_loads=pool.warm_loads,
                             hits=cache.hits if cache else None, misses=cache.misses if cache else 0))
        print(f"  {name}/{domain}  {len(outputs)*budget*1000/infer_ms:.2f} tok/s", flush=True)
    requests = [q for visit in sessions for q in visit["requests"]]
    generated = [tok for q in requests for tok in q["ids"]]
    tokens = len(generated)
    if tokens != (512 if workload == "chronological" else 192):
        raise RuntimeError("Workload token budget changed")
    times = sorted(t for q in requests for t in q["itl_ms"])
    hits = sum(v["hits"] or 0 for v in sessions)
    misses = sum(v["misses"] for v in sessions)
    warm = sum(v["warm_loads"] for v in sessions)
    infer = sum(v["infer_ms"] for v in sessions)
    sleep = sum(v["sleep_ms"] for v in sessions)
    speed = tokens * 1000 / infer
    matched = tokens if baseline is None else sum(a == b for a, b in zip(generated, baseline, strict=True))
    metrics = dict(tokens=tokens, tok_s=speed, effective_tok_s=tokens * 1000 / (infer + sleep),
                   speedup=speed / BASELINES[workload], hit_rate=hits / (hits + misses) if pool.cache else 1.0,
                   hits=hits if pool.cache else None, misses=misses, warm_loads=warm,
                   h2d_mib_per_tok=(misses + warm) * pool.store.row_bytes / MIB / tokens,
                   infer_ms=infer, sleep_ms=sleep, ttft_ms=sum(q["ttft_ms"] for q in requests) / len(requests),
                   itl_p95_ms=times[math.ceil(0.95 * len(times)) - 1],
                   peak_vram_mb=torch.cuda.max_memory_allocated(decoder.device) / MIB,
                   token_parity=matched / tokens, compiled=pool.compiled is not None)
    return dict(metrics=metrics, sessions=sessions), generated


def print_table(runs):
    comparisons = {}
    for workload, speed in BASELINES.items():
        print(f"\n{workload} vs {speed:.2f} tok/s   VRAM in MiB   Sleep in ms")
        print(f"{'Condition':32}  tok/s   gain  effective    hit    VRAM   Sleep   parity")
        scores = {}
        for run in runs:
            m = run[workload]["metrics"]
            scores[run["capacity"], run["policy"]] = m["effective_tok_s"]
            print(f"{run['name']:32} {m['tok_s']:6.2f} {m['speedup']:5.2f}x"
                  f" {m['effective_tok_s']:9.2f} {m['hit_rate']:7.1%} {m['peak_vram_mb']:7.0f}"
                  f" {m['sleep_ms']:7.1f} {m['token_parity']:8.1%}")
        ratios = {str(c): scores[c, SLEEP] / scores[c, "lru"] for c in (768, 384)}
        comparisons[workload] = ratios
        print("Sleep/LRU including warmup   " + "   ".join(f"c{c} {r:.3f}x" for c, r in ratios.items()))
    return comparisons


def save(report, start):
    report["runtime_s"] = perf_counter() - start
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    with NamedTemporaryFile("w", dir=REPORT.parent, encoding="utf-8", delete=False) as fp:
        temporary = Path(fp.name)
        fp.write(payload)
    try:
        os.replace(temporary, REPORT)
    finally:
        temporary.unlink(missing_ok=True)


def benchmark(use_compile=False):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required. Use --self-test for CPU checks.")
    start = perf_counter()
    device = torch.device("cuda", torch.cuda.current_device())
    print(f"Loading {MODEL} once", flush=True)
    model, bf16, tokenizer, inputs, version, diff = load()
    try:
        model.to(device)
        before = perf_counter()
        store = Int4ExpertStore.from_bf16(bf16, device)
        quant_ms = (perf_counter() - before) * 1000
    finally:
        bf16.close()
    try:
        if (store.count, store.row_bytes) != (1024, 3_244_032):
            raise RuntimeError("Incompatible Phase 12B expert layout")
        jobs = workloads(tokenizer, inputs)
        print("Collecting Phase 12B S1 history and reference logits", flush=True)
        history, expected = reference(model, store, tokenizer, inputs)
        runs, baseline = [], {}
        report = dict(model=str(MODEL), transformers=version, torch=torch.__version__,
                      gpu=torch.cuda.get_device_name(device), group_size=GROUP_SIZE,
                      expert_count=store.count, int4_expert_bytes=store.row_bytes,
                      first_block_cpu_max_diff=diff, quant_ms=quant_ms, use_compile=use_compile,
                      historical_tok_s=BASELINES, runs=runs, protocol=[
                          "Independent capacity and workload runs. All-VRAM preload excluded.",
                          "Phase 13 retains slots between visits and warms at most 32 rows per visit.",
                          "Standalone S4 Sleep uses only completed Phase 12B S1 demand history.",
                          "Throughput includes prefill and drain. Effective throughput includes Sleep.",
                          "Parity probes compare Phase 12B. Timed generations compare all-VRAM.",
                          "Fixed budgets include EOS. Inspect generated samples for quality.",
                      ])
        for name, mode, capacity, policy in CONDITIONS:
            print(f"\n{name}", flush=True)
            options = dict(mode=mode, capacity=capacity, policy=policy, use_compile=use_compile)
            run = dict(name=name, **options, cache_mib=capacity * store.row_bytes / MIB)
            with FastOLMoE(model, store, **options) as fast:
                run["parity"] = parity(fast, expected, tokenizer, inputs)
            for workload, visits in jobs.items():
                print(f"  {workload}", flush=True)
                with FastOLMoE(model, store, **options) as fast:
                    run[workload], ids = measure(fast, tokenizer, workload, visits, history,
                                                  baseline.get(workload))
                baseline.setdefault(workload, ids)
            if mode == ALL_VRAM:
                print("\nPython sample\n" + run["S4"]["sessions"][0]["requests"][0]["text"])
                print("\nEnglish sample\n" + run["chronological"]["sessions"][2]["requests"][0]["text"])
            runs.append(run)
            save(report, start)
        report["sleep_vs_lru_effective"] = print_table(runs)
        report["passed"] = all(
            all(q["passed"] for q in run["parity"].values())
            and all(run[w]["metrics"]["token_parity"] == 1 for w in jobs) for run in runs)
        save(report, start)
        print(f"\nSaved {REPORT}")
        if not report["passed"]:
            raise RuntimeError("INT4 logit or greedy token parity failed. See the saved report.")
    finally:
        store.close()


def check_eviction():
    lru = SlotCache(3, "lru")
    assert lru.resolve([0, 1, 2]) == ([0, 1, 2], [0, 1, 2], [0, 1, 2])
    assert lru.resolve([0])[0] == [0]
    assert lru.resolve([3])[0] == [1]
    # The oldest key is the last demand. Reserve it before the first miss.
    assert lru.resolve([4, 5, 2]) == ([0, 1, 2], [4, 5], [0, 1])
    assert (lru.hits, lru.misses) == (2, 6)
    sleep = SlotCache(4, SLEEP)
    sleep.begin_session("python")
    sleep.resolve([0, 1, 2, 3])
    sleep.resolve([1, 2, 3])
    sleep.resolve([4, 5, 6, 7])
    loaded, _ = sleep.begin_session("python", warm_limit=2)
    assert loaded == [1, 2] and set(sleep.hot) == {1, 2}
    sleep.resolve([3])
    sleep.resolve([9])
    assert set(sleep.hot) == {1, 2, 3} and list(sleep.cold) == [9]
    slots, _, _ = sleep.resolve([8, 10, 1, 9])
    assert len(set(slots)) == 4 and 1 in sleep.hot and 9 in sleep.cold
    for invalid in ([1, 1], list(range(5))):
        try:
            sleep.resolve(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid cache demand accepted")


@torch.inference_mode()
def self_test():
    """Synthetic, unequal projection dimensions. No transformers or checkpoint."""
    torch.set_num_threads(1)
    torch.manual_seed(14)
    check_eviction()
    h, d, e = 256, 128, 24
    store = Int4ExpertStore(h, d, e)
    store.add_rows((torch.randn(2 * e, 3 * h * d) * 0.04).bfloat16())
    pools = [ExpertPool(store, "cpu"),
             ExpertPool(store, "cpu", mode=TIERED, capacity=e, policy="lru"),
             ExpertPool(store, "cpu", mode=TIERED, capacity=e, policy=SLEEP)]
    rows = torch.stack(store.rows)
    q = rows[:, :store.packed_bytes].long()
    scales = rows[:, store.packed_bytes:].view(torch.float16)
    # Independent low/high unpack and Phase 12B FP16 scale multiplication.
    values = torch.stack((q % 16, q // 16), -1).flatten(1) - 8
    full = (values.half() * scales.repeat_interleave(GROUP_SIZE, 1)).float()
    gu = full[:, :2*h*d].view(-1, 2*d, h)
    down = full[:, 2*h*d:].view(-1, h, d)
    worst = 0.0
    for t in (1, 2, 8, 37):
        x = torch.randn(t, h)
        scores, ids = torch.randn(t, e).softmax(-1).topk(8)
        for layer in (0, 1, 0):
            ref = torch.zeros_like(x)
            for expert in range(e):
                token, rank = torch.where(ids == expert)
                key = layer * e + expert
                gate, up = F.linear(x[token], gu[key]).chunk(2, -1)
                ref[token] += F.linear(F.silu(gate) * up, down[key]) * scores[token, rank, None]
            for pool in pools:
                pool.begin_session("python", warm_limit=4)
                actual = pool.forward(layer, x[None], ids, scores)
                worst = max(worst, (ref - actual[0]).abs().max().item())
                torch.testing.assert_close(actual[0], ref, rtol=0, atol=1e-4)
    assert worst < 1e-4
    print(f"CPU INT4 BMM vs sequential FP32 F.linear max_diff={worst:.8g}")
    print("O(1) LRU, Sleep pinning, bounded warmup and batch reservation passed")
    check_binding()


def check_binding():
    """Compare the real Phase 12B proxy against both modes on a tiny fused block."""
    h, d, e = 128, 128, 12

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(h, e, bias=False)
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.randn(e, 2*d, h) * 0.05)
            self.experts.down_proj = nn.Parameter(torch.randn(e, h, d) * 0.05)

        def forward(self, x):
            flat = x.flatten(0, 1)
            weights, ids = self.gate(flat).float().softmax(-1).topk(8)
            return self.experts(flat, ids, weights.to(x.dtype)).view_as(x)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=h, intermediate_size=d, num_experts=e)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module()])
            self.model.layers[0].mlp = Block()
            self.model.norm = nn.LayerNorm(h)
            self.lm_head = nn.Linear(h, 32, bias=False)
            self.calls = 0

        def forward(self, input_ids, logits_to_keep=0):
            self.calls += 1
            hidden = self.model.norm(self.model.layers[0].mlp(input_ids))
            return self.lm_head(hidden[:, -logits_to_keep:])

    model = Tiny().bfloat16()
    bf16 = extract_experts(model)
    store = Int4ExpertStore.from_bf16(bf16, experts=e)
    bf16.close()
    original = model.model.layers[0].mlp.block.experts
    xs = [torch.randn(1, t, h).bfloat16() for t in (1, 8, 29)]
    with bind_int4(model, store):
        store.configure(e, "lru", "cpu")
        try:
            refs = [model(x) for x in xs]
        finally:
            store.release_cache()
    for mode in (ALL_VRAM, TIERED):
        with FastOLMoE(model, store, mode=mode) as fast:
            for x, ref in zip(xs, refs, strict=True):
                calls = model.calls
                logits, hidden = fast(x, return_last_hidden=True, logits_to_keep=1)
                assert model.calls == calls + 1 and hidden.shape == x.shape
                assert torch.equal(logits, ref[:, -1:]) and torch.equal(model.lm_head(hidden), ref)
        assert model.model.layers[0].mlp.block.experts is original
    store.close()
    print("Tiny BF16 Phase 12B proxy parity, single-pass hidden state and restoration passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run synthetic CPU checks only")
    parser.add_argument("--compile", action="store_true", help="try torch.compile with eager fallback")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="backslashreplace")
        benchmark(args.compile)
