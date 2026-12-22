"""Phase 16 Samsung 980 PRO unbuffered I/O and OLMoE INT4 replay.

Run --self-test for a model-free Win32 round-trip. The full benchmark needs
BF16 CUDA, the local Phase 12 checkpoint and room for the resident control.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Barrier
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from travai.nvme_direct import (
    ALIGNMENT, EXPERTS, MIB, PACKED, PACKED_BYTES, ROW_BYTES, VRAM_LIMIT,
    AllVRAMReference, DirectNVMeExpertPool, WinDirectNVMeReader, aligned_pinned,
    direct_io_self_test, prepare_packed, verify_nvme_volume,
)

HDD = ROOT / "data/experts/olmoe_int4_packed.bin"
REPORT = ROOT / "results/phase16_true_nvme_report.json"
HDD_TOK_S = 0.34
TOKENS = 32
SLEEP = "travai_sleep_o1"
CONDITIONS = ((128, "lru"), (256, "lru"), (256, SLEEP), (320, "lru"), (320, SLEEP))


def raw_reads(path, keys, qd):
    """Keep QD independent workers busy, each with its own pinned row."""
    host = aligned_pinned(qd)
    host.zero_()
    start = []
    ready = Barrier(qd + 1, action=lambda: start.append(perf_counter()), timeout=30)

    def run(i):
        row = host[i]
        offsets = [key * ROW_BYTES for key in keys[i::qd]]
        durations = []
        ready.wait()
        for offset in offsets:
            before = perf_counter()
            reader.read_into(offset, row)
            durations.append((perf_counter() - before) * 1000)
        return durations

    with WinDirectNVMeReader(path, qd) as reader, ThreadPoolExecutor(qd) as workers:
        if reader.size != PACKED_BYTES:
            raise RuntimeError(f"Unexpected INT4 file length on {path}")
        jobs = [workers.submit(run, i) for i in range(qd)]
        ready.wait()
        times = [t for job in jobs for t in job.result()]
        elapsed = perf_counter() - start[0]
    n = len(times)
    result = dict(path=str(path), qd=qd, reads=n, bytes=n * ROW_BYTES, elapsed_ms=elapsed * 1000,
                  mib_s=n * ROW_BYTES / MIB / elapsed, ms_per_expert=elapsed * 1000 / n,
                  mean_read_ms=sum(times) / n, p95_read_ms=sorted(times)[math.ceil(.95 * n) - 1])
    print(f"{path.drive}  QD={qd}  {n:3d} reads  {result['mib_s']:8.1f} MiB/s"
          f"  {result['ms_per_expert']:7.3f} ms/expert  mean read {result['mean_read_ms']:.3f} ms",
          flush=True)
    return result


def microbenchmark():
    print("\nRandom unbuffered reads (ms/expert is wall time per completed row)")
    keys = random.Random(16).sample(range(EXPERTS), 256)
    runs = [raw_reads(PACKED, keys, qd) for qd in (1, 2, 4, 8)]
    comparison = None
    if HDD.exists():
        comparison = verify_nvme_volume(HDD, require_nvme=False)
        print(comparison)
        runs.append(raw_reads(HDD, keys[:32], 1))
    return dict(random_keys=keys, runs=runs, comparison_volume=comparison)


def collect_history(pool, decoder, prompts, tokens):
    """Collect unique-per-layer accesses on completed S1 generations only."""
    history = Counter()
    pool.trace = history
    try:
        for prompt in prompts:
            decoder.generate(prompt, tokens)
        pool.flush()
    finally:
        pool.trace = None
    if not history or min(history) < 0 or max(history) >= EXPERTS:
        raise RuntimeError("Incomplete S1 trace")
    return history


def measure(pool, decoder, tokenizer, prompts, preload, reference=None):
    start = perf_counter()
    generations = [decoder.generate(prompt, TOKENS) for prompt in prompts]
    pool.stream.synchronize()
    infer_ms = (perf_counter() - start) * 1000
    metrics = pool.metrics()
    if len(generations) != 4 or any(len(g.ids) != TOKENS for g in generations):
        raise RuntimeError("Expected four complete 32-token S4 generations")
    ids = [token for g in generations for token in g.ids]
    itl = sorted(t for g in generations for t in g.itl_ms)
    tokens = len(ids)
    matches = tokens if reference is None else sum(a == b for a, b in zip(ids, reference, strict=True))
    tok_s = tokens * 1000 / infer_ms
    metrics.update(
        tokens=tokens, matched_tokens=matches, token_parity=matches / tokens,
        infer_ms=infer_ms, tok_s=tok_s, vs_hdd=tok_s / HDD_TOK_S,
        effective_tok_s=tokens * 1000 / (infer_ms + preload["elapsed_ms"]),
        ttft_ms=sum(g.ttft_ms for g in generations) / len(generations),
        itl_p95_ms=itl[math.ceil(.95 * len(itl)) - 1],
        physical_nvme_mib_per_tok=metrics["physical_nvme_bytes_read"] / MIB / tokens,
        exposed_ssd_stall_pct=100 * metrics["nvme_read_ms"] / infer_ms,
    )
    requests = [dict(**asdict(g), prompt_ids=p, text=tokenizer.decode(g.ids, skip_special_tokens=True))
                for p, g in zip(prompts, generations, strict=True)]
    return dict(capacity=pool.capacity, cache_mib=pool.capacity * ROW_BYTES / MIB,
                cache_fraction=pool.capacity / EXPERTS, qd=pool.qd,
                policy=pool.cache.policy if pool.cache else "all_vram_int4",
                reference_only=pool.cache is None, preload=preload, metrics=metrics,
                requests=requests), ids


def print_table(runs):
    print("\nS4  4 x 32 tokens   TTFT and p95 ITL in ms   peak allocated VRAM in MiB")
    print("Condition           tok/s    Res%  vs D:0.34    Hit%  NVMe MiB/tok   Stall%    TTFT"
          "     p95    Peak   Parity")
    for r in runs:
        m = r["metrics"]
        label = "All-VRAM ref" if r["reference_only"] else (
            f"c{r['capacity']} " + ("Sleep warm" if r["policy"] == SLEEP else "LRU cold"))
        print(f"{label:18} {m['tok_s']:6.2f} {m['resident_pct']:6.1f}% {m['vs_hdd']:8.2f}x"
              f" {m['hit_rate']:7.1%} {m['physical_nvme_mib_per_tok']:13.2f}"
              f" {m['exposed_ssd_stall_pct']:7.1f}% {m['ttft_ms']:7.1f} {m['itl_p95_ms']:7.1f}"
              f" {m['peak_vram_mb']:7.1f} {m['token_parity']:8.1%}")


def save(report):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=REPORT.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(path, REPORT)
    finally:
        path.unlink(missing_ok=True)


def benchmark(qd):
    import torch
    from experiments.run_phase12_pretrained_moe import MODEL, TOKENS as S1_TOKENS
    from experiments.run_phase12b_int4_async import load
    from travai.pretrained_moe import GreedyDecoder

    start = perf_counter()
    volume = verify_nvme_volume(PACKED)
    print(volume, flush=True)
    if volume["drive"] != "C:" or volume["friendly_name"].casefold() != "samsung ssd 980 pro 1tb":
        raise RuntimeError(f"Expected Samsung SSD 980 PRO 1TB on C:, found {volume}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required for the full benchmark")
    # Fail before loading the large checkpoint if this user cannot create the directory.
    PACKED.parent.mkdir(parents=True, exist_ok=True)
    if PACKED.exists() and PACKED.stat().st_size != PACKED_BYTES:
        raise RuntimeError(f"Invalid packed checkpoint size at {PACKED}")
    device = torch.device("cuda", torch.cuda.current_device())
    limit = min(1.0, VRAM_LIMIT / torch.cuda.get_device_properties(device).total_memory)
    torch.cuda.set_per_process_memory_fraction(limit, device)
    print(f"Loading {MODEL} and releasing all CPU expert weights", flush=True)
    model, bf16, tokenizer, inputs, version, diff = load()
    before = perf_counter()
    packed = prepare_packed(bf16, device)
    if bf16.rows or bf16.slots is not None or bf16.ring is not None:
        raise RuntimeError("BF16 expert storage retained")
    del bf16
    gc.collect()
    torch.cuda.empty_cache()
    prepare_ms = (perf_counter() - before) * 1000
    raw = microbenchmark()
    report = dict(
        model=str(MODEL), torch=torch.__version__, transformers=version,
        gpu=torch.cuda.get_device_name(device), first_block_cpu_max_diff=diff,
        nvme_volume=volume, packed_path=str(PACKED), created_packed_file=packed,
        prepare_ms=prepare_ms, expert_count=EXPERTS,
        row_bytes=ROW_BYTES, packed_bytes=PACKED_BYTES, alignment=ALIGNMENT,
        group_size=128, row_fields=["gate_up_q", "down_q", "gate_up_s", "down_s"],
        max_tiered_vram_bytes=VRAM_LIMIT, hdd_baseline_tok_s=HDD_TOK_S,
        s1_tokens_per_prompt=S1_TOKENS, s4_tokens_per_prompt=TOKENS,
        protocol=[
            "FILE_FLAG_NO_BUFFERING direct bytes bypass Windows file data caching. Device cache is unobserved.",
            "Cold LRU and S1-warmed Sleep start with independent caches. Fixed greedy budgets include EOS.",
            "tok/s includes prefill and final drain. effective_tok_s includes preload but excludes S1 training.",
            "Stall is blocking read-batch wall time divided by inference time. Preload is separate.",
            "CUDA events time H2D and forward stream intervals excluding read and H2D spans, including launch gaps.",
            "VRAM is PyTorch peak allocated and reserved, excluding CUDA context and external allocations.",
            "Only the resident reference is exempt from the tiered slot and allocator limits.",
            "D: inference speed is historical. The optional D: raw QD1 measurement uses the first 32 C: keys.",
        ],
        microbenchmark=raw, runs=[],
    )
    model.to(device).eval()
    decoder = GreedyDecoder(model)
    print("\nIsolated all-VRAM control and S1 routing history", flush=True)
    torch.cuda.set_per_process_memory_fraction(1.0, device)
    try:
        with AllVRAMReference(PACKED, device, qd=qd) as pool, pool.bind(model):
            preload = pool.begin_session("python")
            history = collect_history(pool, decoder, inputs["S1"], S1_TOKENS)
            report["s1_access_counts"] = dict(history)
            pool.reset_reference_timing()
            torch.cuda.reset_peak_memory_stats(device)
            control, reference = measure(pool, decoder, tokenizer, inputs["S4"], preload)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(limit, device)
    resident = control["metrics"]["tok_s"]
    control["metrics"]["resident_pct"] = 100.0
    print(f"Resident {resident:.2f} tok/s", flush=True)

    for capacity, policy in CONDITIONS:
        print(f"c={capacity} {policy} QD={qd}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with DirectNVMeExpertPool(PACKED, device, capacity=capacity, policy=policy, qd=qd) as pool:
            with pool.bind(model):
                prior = [("python", history)] if policy == SLEEP else ()
                preload = pool.begin_session("python", prior, warm_limit=capacity)
                run, _ = measure(pool, decoder, tokenizer, inputs["S4"], preload, reference)
        run["metrics"]["resident_pct"] = 100 * run["metrics"]["tok_s"] / resident
        report["runs"].append(run)
    report["runs"].append(control)
    report["passed"] = all(r["metrics"]["token_parity"] == 1 for r in report["runs"])
    report["runtime_s"] = perf_counter() - start
    print_table(report["runs"])
    save(report)
    print(f"Saved {REPORT}")
    if not report["passed"]:
        raise RuntimeError("S4 token mismatch against the resident control. See the report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qd", choices=(4, 8), default=8, type=int, help="inference queue depth")
    parser.add_argument("--self-test", action="store_true", help="CPU direct I/O test only")
    parser.add_argument("--test-dir", type=Path, default=PACKED.parent, help="NVMe self-test directory")
    args = parser.parse_args()
    if args.self_test:
        print(direct_io_self_test(args.test_dir))
    else:
        benchmark(args.qd)
