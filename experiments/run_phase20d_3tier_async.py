"""Phase 20D. Run --self-test for model-free CPU checks of the cache planner."""
from __future__ import annotations

import argparse
import json
import math
import sys
from functools import partial
from pathlib import Path
from statistics import fmean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from travai.nvme_direct import DIRECT_FLAGS, EXPERTS, MIB, PACKED, ROW_BYTES
from travai.tiered3_engine import L1_SLOTS, QD, SLEEP, Tiered3Engine, TieredCache, verify_source

REPORT = ROOT / "results/phase20d_3tier_async_report.json"
QUALITY = ROOT / "data/checkpoints/olmoe_r2d_quality.pt"
TOKENS = 32
CONTROL = "1_2Tier_VRAM320_NVMe_LRU"
LRU = "2_3Tier_VRAM320_RAM256_NVMe_LRU"
PERSISTENT = "3_3Tier_VRAM320_RAM256_NVMe_Sleep"
B4 = "4_3Tier_R2D_B4_Sleep"
ARMS = ((CONTROL, 0, "lru"), (LRU, 256, "lru"), (PERSISTENT, 256, SLEEP))
SCIENCE = (
    "Why does the Moon show almost the same face to Earth? Explain the physics to a high school student.",
    "How does a spectrometer reveal which elements are present in a distant star?",
    "Explain why water expands as it freezes and how this affects life in a lake in winter.",
    "Why do astronauts appear weightless in orbit even though Earth's gravity still acts on them?",
)


def self_test():
    """Use key-valued rows to exercise the exact swap and fill order without CUDA."""
    for a, b in ((320, 257), (321, 256), (319, 257), (320, -1), (320, 256.0)):
        try:
            TieredCache(a, b)
        except ValueError:
            continue
        raise AssertionError(f"Accepted illegal capacities {(a, b)}")
    for size in (0, 1, 256):
        cache = TieredCache(320, size)
        cache.begin_session("coding")
        gpu, ram = [None] * 320, [None] * size

        def demand(keys):
            slots, swaps, fills = cache.resolve(keys)
            for g, r in swaps:
                gpu[g], ram[r] = ram[r], gpu[g]
            for key, g, r in fills:
                if r is not None:
                    ram[r] = gpu[g]
                gpu[g] = key
            assert [gpu[s] for s in slots] == list(keys)
            assert len(set(gpu + ram) - {None}) == cache.l1.used + cache.l2.used <= 576
            for tier, rows in ((cache.l1, gpu), (cache.l2, ram)):
                assert all(rows[s] == k for k, s in (tier.hot | tier.cold).items())
            return swaps, fills

        demand(range(320))
        demand([320, 0])  # Protect the oldest L1 hit, evict expert 1.
        assert (1 in ram) == bool(size)
        swaps, fills = demand([321, 1, 0])  # One-row L2 must promote before reuse.
        assert len(swaps) == bool(size) and len(fills) == 2 - bool(size)
        demand(range(322, 642))
        assert cache.l2.used == size and 2 not in ram
        if size:
            before = cache.l3_nvme_reads
            demand([next(iter(cache.l2.cold))])
            assert cache.l3_nvme_reads == before
        assert cache.l2_ram_hits == 2 * bool(size)
    sleep = TieredCache(policy=SLEEP)
    sleep.begin_session("coding")
    sleep.resolve(range(320))
    sleep.begin_session("systems")
    sleep.resolve([320])
    # Rank 241 falls outside L1 protection but inside the larger L2 set.
    assert 0 in sleep.l1.hot and 240 in sleep.l2.hot
    assert sleep.l3_nvme_reads == 1 and sleep.l1_hits == 0
    print("PASS  L1/L2 caps, exclusive eviction, protected hits, RAM swaps, LRU and Sleep")


def prompts(tokenizer, device):
    import torch
    from experiments.run_phase12_pretrained_moe import SESSIONS

    workload = {}
    for name, domain in (("S1", "coding"), ("S2", "systems"), ("S3", "science"), ("S4", "coding")):
        texts = SCIENCE if name == "S3" else SESSIONS[name][1]
        if len(texts) != 4:
            raise ValueError(f"Expected four prompts in {name}")
        requests = []
        for text in texts:
            chat = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                                 add_generation_prompt=True)
            ids = tokenizer.encode(chat, add_special_tokens=False)
            requests.append((text, torch.tensor([ids], device=device)))
        workload[name] = domain, requests
    return workload


def generate(model, prompt, decode=None, tokens=TOKENS):
    from travai.recurrent_olmoe import LogicalLayerKVCache

    kv = LogicalLayerKVCache()
    second = decode is not None
    block = 4 if second else 1
    kwargs = dict(use_second_loop=second, lora_enabled=second, past_key_values=kv, logits_to_keep=1)
    ids, times = [], []
    start = perf_counter()
    logits = model.net(prompt, **kwargs).logits
    chunk = prompt
    for i in range(0, tokens, block):
        if second:
            chunk = decode(kv, chunk[:, -1])
        else:
            if i:
                logits = model.net(chunk, **kwargs).logits
            chunk = logits[:, -1].argmax(-1, keepdim=True)
        # Time actual delivery on the host. All four B4 tokens arrive together.
        ids.extend(chunk[0].tolist())
        times.extend([(perf_counter() - start) * 1000] * block)
    expected = prompt.size(1) + tokens - int(not second)
    if (len(ids) != tokens or len(kv.entries) != (24 if second else 16)
            or any(kv.get_seq_length(k) != expected for k in kv.entries)):
        raise RuntimeError("Incomplete generation or KV history")
    return dict(ids=ids, prompt_tokens=prompt.size(1), ttft_ms=times[0], elapsed_ms=times[-1],
                itl_ms=[b - a for a, b in zip(times, times[1:])])


def summarize(counters, requests):
    """Aggregate counts and raw latencies, including prefill traffic once."""
    totals = {k: sum(c[k] for c in counters) for k in (
        "l1_hits", "l2_ram_hits", "l3_nvme_reads", "physical_nvme_bytes_read",
        "h2d_bytes", "d2h_bytes", "nvme_ms", "h2d_ms", "boundary_ms", "elapsed_ms")}
    n = sum(len(q["ids"]) for q in requests)
    itl = sorted(t for q in requests for t in q["itl_ms"])
    lookups = totals["l1_hits"] + totals["l2_ram_hits"] + totals["l3_nvme_reads"]
    return dict(**totals, tokens=n, lookups=lookups,
                l1_hit_rate=totals["l1_hits"] / lookups, l2_hit_rate=totals["l2_ram_hits"] / lookups,
                l3_miss_rate=totals["l3_nvme_reads"] / lookups,
                physical_nvme_mib_per_tok=totals["physical_nvme_bytes_read"] / MIB / n,
                h2d_mib_per_tok=totals["h2d_bytes"] / MIB / n,
                tok_s=1000 * n / totals["elapsed_ms"], ttft_ms=fmean(q["ttft_ms"] for q in requests),
                itl_p95_ms=itl[math.ceil(.95 * len(itl)) - 1],
                peak_vram_mb=max(c["peak_vram_mb"] for c in counters),
                l2_ram_mib=counters[-1]["l2_ram_mib"],
                l1_used=counters[-1]["l1_used"], l2_used=counters[-1]["l2_used"])


def evaluate(model, workload, name, c_l2, policy, decode=None):
    import torch

    pool = model.net.pool
    block = 4 if decode is not None else 1
    print(f"\n{name}", flush=True)
    pool.reset(c_l2, policy)
    pool.begin_session("warmup")
    generate(model, torch.zeros((1, 3), dtype=torch.long, device=pool.device), decode, 2 * block)
    pool.reset(c_l2, policy)
    model.net.reset_metrics()
    sessions, counts, samples = {}, [], []
    for label, (domain, batch) in workload.items():
        torch.cuda.reset_peak_memory_stats(pool.device)
        start = perf_counter()
        pool.begin_session(domain)
        boundary = (perf_counter() - start) * 1000
        requests = [dict(prompt=text, **generate(model, prompt, decode)) for text, prompt in batch]
        elapsed = (perf_counter() - start) * 1000
        counter = dict(**pool.metrics(), boundary_ms=boundary, elapsed_ms=elapsed)
        result = summarize([counter], requests)
        sessions[label] = dict(domain=domain, **result, requests=requests)
        samples.extend(requests)
        counts.append(counter)
        print(f"  {label} {domain:8} {result['tokens']} tokens  {result['tok_s']:.3f} tok/s  "
              f"{result['physical_nvme_mib_per_tok']:.2f} NVMe MiB/tok", flush=True)
    total = summarize(counts, samples)
    if total["tokens"] != 512 or (not c_l2 and total["l2_ram_hits"]):
        raise RuntimeError("Workload size or control residency mismatch")
    return dict(c_l1=L1_SLOTS, c_l2=c_l2, policy=policy, block=block,
                resident_fraction=(L1_SLOTS + c_l2) / EXPERTS, **total, sessions=sessions)


def compare(base, run):
    differences = []
    for label, session in base["sessions"].items():
        other = run["sessions"][label]
        for i, (a, b) in enumerate(zip(session["requests"], other["requests"], strict=True)):
            if a["prompt"] != b["prompt"]:
                raise AssertionError("Workload mismatch")
            for j, (u, v) in enumerate(zip(a["ids"], b["ids"], strict=True)):
                if u != v:
                    differences.append(dict(session=label, prompt=i, token=j, control=u, actual=v))
    return dict(exact_token_parity=not differences, token_mismatches=differences,
                matched_tokens=base["tokens"] - len(differences),
                token_parity=1 - len(differences) / base["tokens"])


def comparison_table(runs):
    base = runs[CONTROL]
    print("\nRelative to 2-tier LRU, all sessions including prefill")
    print("Condition                        L1%   L2%   L3%  NVMe MiB/tok   saved   p95 ms   saved  tok/s  speedup  parity")
    for name, r in runs.items():
        nvme = 1 - r["physical_nvme_mib_per_tok"] / base["physical_nvme_mib_per_tok"]
        p95 = 1 - r["itl_p95_ms"] / base["itl_p95_ms"]
        speedup = r["tok_s"] / base["tok_s"]
        r.update(nvme_reduction_pct=100 * nvme, itl_p95_reduction_pct=100 * p95, tok_s_speedup=speedup)
        parity = f"{r['token_parity']:.1%}" if "token_parity" in r else "n/a"
        print(f"{name:32} {100*r['l1_hit_rate']:5.1f} {100*r['l2_hit_rate']:5.1f} "
              f"{100*r['l3_miss_rate']:5.1f} {r['physical_nvme_mib_per_tok']:13.2f} "
              f"{nvme:7.1%} {r['itl_p95_ms']:8.2f} {p95:7.1%} {r['tok_s']:6.2f} "
              f"{speedup:7.3f}x {parity:>7}")


def b4_decoder(model, profile, report):
    # Restore trained routers only after all three identical AR backbones ran.
    if QUALITY.is_file():
        from experiments.run_phase20c_r2d_quality_sleep import decode_block, load_quality

        options = load_quality(model, QUALITY)
        report.update(r2d_checkpoint=str(QUALITY), r2d_decoder=options)
        return partial(decode_block, model, **options)
    if profile.load_adapters(model.net, profile.CHECKPOINT, profile.MODEL):
        report.update(r2d_checkpoint=str(profile.CHECKPOINT),
                      r2d_decoder="Phase 18/19 two rounds with seeded initial mask and offsets")
        return lambda kv, previous: model.decode_block(kv, 4)
    report["r2d_checkpoint"] = None
    print("Skipping B4 because neither checkpoint exists")
    return None


def benchmark(report):
    import torch
    from experiments import run_phase20a_profiler as profile
    from travai.w4a16_ext import load_extension

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    volume = verify_source()
    if "SAMSUNG SSD 980 PRO" not in volume["friendly_name"].upper():
        raise RuntimeError(f"Expected C: Samsung SSD 980 PRO, found {volume}")
    torch.manual_seed(profile.SEED)
    extension = load_extension()
    backbone, tokenizer, version = profile.load_backbone(device)
    workload = prompts(tokenizer, device)
    runs = report["runs"] = {}
    report.update(backbone=str(profile.MODEL), seed=profile.SEED, torch=str(torch.__version__),
                  transformers=version, gpu=torch.cuda.get_device_name(device), extension=extension.__file__,
                  packed_path=str(PACKED), nvme_volume=volume, direct_flags=DIRECT_FLAGS, qd=QD,
                  l1_vram_mib=L1_SLOTS * ROW_BYTES / MIB, staging_mib=2 * QD * ROW_BYTES / MIB,
                  tokens_per_prompt=TOKENS, protocol=[
                      "Cold caches per arm after synthetic warmup. Both tiers persist across S1-S4. "
                      "Sleep learns only completed sessions, without prefetch. Fresh KV per prompt.",
                      "AR R1 greedy, fixed budget including EOS. B4 changes the decoder and is outside AR parity.",
                      "Rates share a denominator of distinct demands per layer call. Traffic includes prefill. "
                      "Unbuffered bytes measure ReadFile traffic. Controller caching is unobservable.",
                      "NVMe ms sums first-to-last read spans per batch. H2D ms uses copy-stream events. "
                      "Transfers may overlap. Staging is transient and excluded from resident capacity.",
                      "Throughput includes session boundaries. TTFT and nearest-rank p95 ITL use host delivery. "
                      "B4 has three zero intervals per block. Peak VRAM is PyTorch allocated MiB."])
    with Tiered3Engine(device, c_l2=0) as pool:
        net = profile.RecurrentOLMoE(backbone, pool)
        model = profile.R2D(net).eval()
        for name, size, policy in ARMS:
            with torch.inference_mode():
                runs[name] = evaluate(model, workload, name, size, policy)
            if name != CONTROL:
                runs[name].update(compare(runs[CONTROL], runs[name]))
        report["exact_token_parity"] = all(runs[k]["exact_token_parity"] for k in (LRU, PERSISTENT))
        decode = b4_decoder(model, profile, report)
        if decode is not None:
            with torch.inference_mode():
                runs[B4] = evaluate(model, workload, B4, 256, SLEEP, decode)
    comparison_table(runs)
    if not report["exact_token_parity"]:
        raise AssertionError("AR token mismatch. See token_mismatches in the report.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
        return
    report = {"passed": False}
    start = perf_counter()
    try:
        benchmark(report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["elapsed_seconds"] = perf_counter() - start
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"Saved {REPORT}", flush=True)


if __name__ == "__main__":
    main()
