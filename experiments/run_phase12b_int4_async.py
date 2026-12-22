"""Phase 12B OLMoE INT4 paging benchmark. Use --self-test for CPU checks only."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.run_phase12_pretrained_moe import (
    MIB, MODEL, SESSIONS, SLEEP, TOKENS, check_and_extract,
)
from travai.int4_expert_store import (
    GROUP_SIZE, Int4ExpertStore, RoutingTrace, bind_int4, quantize_int4,
    unpack_and_dequant_bf16,
)
from travai.pretrained_moe import GreedyDecoder

PACKED = ROOT / "data/experts/olmoe_int4_packed.bin"
REPORT = ROOT / "results/phase12b_int4_async_report.json"
NVME_REFERENCE = 0.19
PROBE_TOKENS = 16
CONDITIONS = (
    ("1_BF16_RAM_c256_LRU", 256, "lru", 0),
    ("2_INT4_RAM_c256_LRU", 256, "lru", 0),
    ("3_INT4_RAM_c256_SleepPrefetch", 256, SLEEP, 4),
    ("4_INT4_RAM_c768_SameVRAM", 768, SLEEP, 0),
    ("5_INT4_NVMe_c384_LRU", 384, "lru", 0),
    ("6_INT4_NVMe_c384_SleepPrefetch", 384, SLEEP, 4),
)


def load():
    """Same local checkpoint, eager kernels and chat formatting as Phase 12."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    inputs = {}
    for name in ("S1", "S4", "S2"):
        prompts = SESSIONS[name][1]
        if name == "S2":  # A separate English probe, excluded from Sleep.
            prompts = prompts[:1]
        chats = [tokenizer.apply_chat_template([dict(role="user", content=text)],
                                               tokenize=False, add_generation_prompt=True)
                 for text in prompts]
        inputs[name] = [tokenizer.encode(chat, add_special_tokens=False) for chat in chats]
    options = {"experts_implementation": "eager"} if hasattr(
        transformers.PreTrainedModel, "set_experts_implementation") else {}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True,
        attn_implementation="eager", **options,
    )
    store, diff = check_and_extract(model)
    cfg = model.config
    if (len(model.model.layers), cfg.num_experts, cfg.num_experts_per_tok,
            store.hidden, store.intermediate, store.count, store.dtype, store.row_bytes) != (
            16, 64, 8, 2048, 1024, 1024, torch.bfloat16, 12 * MIB):
        raise ValueError("Unexpected OLMoE checkpoint geometry or dtype")
    return model, store, tokenizer, inputs, transformers.__version__, diff


def agreement(a, b):
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


@torch.inference_mode()
def weight_quality(bf16, int4, device):
    """Report reconstruction on expert zero of every layer, without assuming a distribution."""
    samples = []
    for key in range(0, int4.count, int4.experts):
        original = bf16.rows[key].to(device).float()
        row = int4.rows[key].to(device)
        restored = unpack_and_dequant_bf16(
            row[:int4.packed_bytes][None], row[int4.packed_bytes:].view(torch.float16)[None]
        ).flatten().float()
        samples.append(dict(key=key, relative_l2=((restored - original).norm() / original.norm()).item(),
                            cosine=F.cosine_similarity(original, restored, dim=0).item()))
    print(f"Weight reconstruction on {len(samples)} experts   "
          f"max relative L2 {max(s['relative_l2'] for s in samples):.5f}   "
          f"min cosine {min(s['cosine'] for s in samples):.5f}")
    return samples


def quality(decoder, tokenizer, inputs, bf16, int4):
    """Free-running greedy prefixes. Record only the INT4 S1 session for Sleep."""
    print("Checking BF16 vs INT4 greedy generations...", flush=True)
    bf16.configure(512, "lru", decoder.device)
    reference = {name: [decoder.generate(ids, PROBE_TOKENS).ids for ids in prompts]
                 for name, prompts in inputs.items()}
    bf16.release_cache()
    comparisons = []
    with bind_int4(decoder.model, int4):
        int4.configure(int4.count, "lru", decoder.device, record=True)
        training = [decoder.generate(ids, TOKENS) for ids in inputs["S1"]]
        history = int4.recording
        int4.recording = None
        if not history.counts or history.counts != int4.trace:
            raise RuntimeError("S1 routes disagree with expert fetches")
        for name, prompts in inputs.items():
            for i, prompt in enumerate(prompts):
                bf = reference[name][i]
                low = (training[i].ids[:PROBE_TOKENS] if name == "S1" else
                       decoder.generate(prompt, PROBE_TOKENS).ids)
                match = agreement(bf, low)
                bf_text = tokenizer.decode(bf, skip_special_tokens=True)
                low_text = tokenizer.decode(low, skip_special_tokens=True)
                comparisons.append(dict(session=name, prompt=SESSIONS[name][1][i],
                                        bf16_ids=bf, int4_ids=low, bf16_text=bf_text,
                                        int4_text=low_text, token_agreement=match))
                if i == 0:
                    print(f"\n{name} sample ({match:.1%} positional agreement)"
                          f"\nBF16\n{bf_text}\nINT4\n{low_text}", flush=True)
        int4.release_cache()
    mean = sum(q["token_agreement"] for q in comparisons) / len(comparisons)
    print(f"Greedy token agreement across {len(comparisons)} probes = {mean:.2%}")
    return history, dict(tokens_per_probe=PROBE_TOKENS, token_agreement=mean, probes=comparisons,
                         s1_int4_ids=[g.ids for g in training], s1_access_counts=dict(history.counts))


def measure(condition, store, decoder, tokenizer, prompts, history, runs):
    name, capacity, policy, prefetch = condition
    print(f"\n{name}  S4  {len(prompts)} x {TOKENS} tokens", flush=True)
    is_int4 = isinstance(store, Int4ExpertStore)
    store.configure(capacity, policy, decoder.device, **({"prefetch": prefetch} if is_int4 else {}))
    torch.cuda.reset_peak_memory_stats(decoder.device)
    if policy == SLEEP:
        store.begin_session(SESSIONS["S4"][0], history)
    else:
        store.begin_session(SESSIONS["S4"][0])
    start = perf_counter()
    outputs = [decoder.generate(ids, TOKENS) for ids in prompts]
    store.flush()
    wake = (perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(decoder.device) / MIB
    issued = getattr(store, "prefetch_issued", 0)
    useful = getattr(store, "prefetch_hits", 0)
    if store.wake_io.loads != store.misses + issued or not 0 <= useful <= issued:
        raise RuntimeError("Inconsistent cache accounting")
    if policy == "lru" and store.hits != store.reuse_lt_c:
        raise RuntimeError("LRU hits disagree with demand reuse distances")
    for io in (store.wake_io, store.sleep_io):
        size = io.loads * store.row_bytes
        if io.h2d_bytes != size or io.nvme_bytes != (size if store.file else 0):
            raise RuntimeError("Inconsistent transfer accounting")
    requests = []
    for i, output in enumerate(outputs):
        baseline = runs[0]["requests"][i]["ids"] if runs else output.ids
        canonical = runs[1]["requests"][i]["ids"] if len(runs) > 1 else output.ids
        requests.append(dict(**asdict(output), prompt=SESSIONS["S4"][1][i],
                             prompt_tokens=len(prompts[i]),
                             text=tokenizer.decode(output.ids, skip_special_tokens=True),
                             bf16_agreement=agreement(output.ids, baseline),
                             int4_parity=output.ids == canonical if is_int4 else None))
    tokens = sum(len(g.ids) for g in outputs)
    itl = sorted(t for g in outputs for t in g.itl_ms)
    speed = tokens * 1000 / wake
    metrics = dict(
        tokens=tokens, hits=store.hits, misses=store.misses,
        hit_rate=store.hits / (store.hits + store.misses),
        prefetch_issued=issued, prefetch_hits=useful,
        prefetch_ready_hits=getattr(store, "prefetch_ready_hits", 0),
        prefetch_precision=useful / issued if issued else None,
        h2d_mib_per_tok=(store.wake_io.h2d_bytes + store.sleep_io.h2d_bytes) / MIB / tokens,
        nvme_mib_per_tok=(store.wake_io.nvme_bytes + store.sleep_io.nvme_bytes) / MIB / tokens,
        tok_s=speed, effective_tok_s=tokens * 1000 / (wake + store.sleep_ms),
        ttft_ms=sum(g.ttft_ms for g in outputs) / len(outputs),
        itl_p95_ms=itl[math.ceil(0.95 * len(itl)) - 1], peak_vram_mb=peak,
        sleep_ms=store.sleep_ms, wake_ms=wake,
        vs_bf16_ram=speed / runs[0]["metrics"]["tok_s"] if runs else 1.0,
        vs_bf16_nvme=speed / NVME_REFERENCE,
        bf16_agreement=sum(q["bf16_agreement"] for q in requests) / len(requests),
        int4_parity=all(q["int4_parity"] for q in requests) if is_int4 else None,
    )
    runs.append(dict(name=name, tier=store.tier, capacity=capacity, policy=policy,
                     prefetch_top_m=prefetch, cache_mib=capacity * store.row_bytes / MIB,
                     metrics=metrics, requests=requests, wake_io=asdict(store.wake_io),
                     sleep_io=asdict(store.sleep_io), access_counts=dict(store.trace)))
    store.release_cache()
    print(f"{speed:.2f} tok/s   hit {metrics['hit_rate']:.1%}   "
          f"BF16 agreement {metrics['bf16_agreement']:.1%}   peak {peak:.0f} MiB", flush=True)
    if len(runs) == 2:
        for q in requests:
            print(f"\nINT4 S4 Python sample\n{q['text']}", flush=True)


def print_table(runs):
    print("\nS4  Speedups vs measured BF16 RAM and historical BF16 NVMe (0.19 tok/s)"
          "\nTransfer sizes in MiB/token, VRAM in MiB, latencies in ms")
    print(f"{'Condition':32} tok/s   RAMx  NVMex    hit    PF hit/issued   prec   H2D   SSD"
          "   TTFT    p95   VRAM  Sleep")
    for run in runs:
        m = run["metrics"]
        ratio = f"{m['prefetch_hits']}/{m['prefetch_issued']}"
        prec = f"{m['prefetch_precision']:.1%}" if m["prefetch_issued"] else "-"
        print(f"{run['name']:32} {m['tok_s']:5.2f} {m['vs_bf16_ram']:6.2f} {m['vs_bf16_nvme']:6.1f}"
              f" {m['hit_rate']:6.1%} {ratio:16} {prec:>6} {m['h2d_mib_per_tok']:5.0f}"
              f" {m['nvme_mib_per_tok']:5.0f} {m['ttft_ms']:6.0f} {m['itl_p95_ms']:6.1f}"
              f" {m['peak_vram_mb']:6.0f} {m['sleep_ms']:6.0f}")


def save(report, start):
    report["runtime_s"] = perf_counter() - start
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=REPORT.parent, delete=False) as out:
        temporary = Path(out.name)
    try:
        temporary.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                             encoding="utf-8")
        os.replace(temporary, REPORT)
    finally:
        temporary.unlink(missing_ok=True)


def benchmark():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required. Use --self-test for CPU checks.")
    start = perf_counter()
    device = torch.device("cuda", torch.cuda.current_device())
    available = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(8.5 * 1024**3 / available, 1.0), device)
    print(f"Loading {MODEL} once on CPU", flush=True)
    model, bf16, tokenizer, inputs, version, diff = load()
    model.to(device)
    decoder = GreedyDecoder(model)
    before = perf_counter()
    int4 = Int4ExpertStore.from_bf16(bf16, device)
    quant_ms = (perf_counter() - before) * 1000
    if int4.row_bytes != 3_244_032 or int4.count != bf16.count:
        raise RuntimeError("Packed expert geometry mismatch")
    ratio = bf16.row_bytes / int4.row_bytes
    total = int4.count * int4.row_bytes
    print(f"INT4 in {quant_ms / 1000:.2f}s   12 -> {int4.row_bytes / MIB:.5f} MiB/expert"
          f"   {ratio:.3f}x   {bf16.count * bf16.row_bytes / 1e9:.3f} -> {total / 1e9:.3f} GB"
          f"   c768 cache {768 * int4.row_bytes / MIB:.0f} MiB", flush=True)
    runs = []
    report = dict(model=str(MODEL), transformers=version, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(device), expert_count=int4.count,
                  expert_layout=model.model.layers[0].mlp.layout, first_block_cpu_max_diff=diff,
                  group_size=GROUP_SIZE, bf16_expert_bytes=bf16.row_bytes,
                  int4_expert_bytes=int4.row_bytes, compression=ratio, packed_bytes=total,
                  packed_path=str(PACKED), quant_ms=quant_ms, tokens_per_prompt=TOKENS,
                  historical_bf16_nvme_tok_s=NVME_REFERENCE, runs=runs,
                  protocol=[
                      "Greedy positional agreement includes EOS and does not measure code correctness.",
                      "Independent cold runs. Sleep fits only INT4 S1. S4 retains residency across requests.",
                      "Wake includes prefill and final drain. Effective throughput and MiB/token include Sleep.",
                      "Hit counts include in-flight prefetch matches. Ready hits require completed DMA.",
                      "Prefetch hits count first use in the immediately predicted layer only.",
                      "Transfer times sum worker service times and can overlap. Peak VRAM is allocated MiB.",
                  ])
    try:
        report["weight_samples"] = weight_quality(bf16, int4, device)
        history, report["quality"] = quality(decoder, tokenizer, inputs, bf16, int4)
        save(report, start)
        measure(CONDITIONS[0], bf16, decoder, tokenizer, inputs["S4"], history, runs)
        bf16.close()
        save(report, start)
        with bind_int4(model, int4):
            for index, condition in enumerate(CONDITIONS[1:], 1):
                if index == 4:
                    print(f"Packing {PACKED}", flush=True)
                    before = perf_counter()
                    int4.pack_nvme(PACKED, direct=os.name == "nt")
                    report["pack_ms"] = (perf_counter() - before) * 1000
                    report["direct_file_io"] = int4.direct
                    if PACKED.stat().st_size != total or int4.rows:
                        raise RuntimeError("Incomplete NVMe checkpoint or retained RAM backing")
                    if not int4.direct:
                        print("WARNING: OS file caching is possible on this platform.")
                measure(condition, int4, decoder, tokenizer, inputs["S4"], history, runs)
                save(report, start)
                if runs[-1]["metrics"]["int4_parity"] is False:
                    raise RuntimeError(f"INT4 greedy output changed across cache policies. See {REPORT}")
    finally:
        bf16.close()
        int4.close()
    print_table(runs)
    print(f"\nSaved {REPORT} in {report['runtime_s']:.1f}s")


def self_test():
    """CPU-only format, error, disk, cache and next-layer prediction checks."""
    torch.manual_seed(12)
    torch.set_num_threads(1)
    geometry = Int4ExpertStore(2048, 1024)
    assert geometry.row_bytes == 3_244_032 and geometry.row_bytes * 1024 == 3_321_888_768
    values = torch.tensor([-7., 7., 0., -1.] * 32)[None]
    matrix = torch.cat([values, values * 0.25, torch.zeros_like(values)], 1)
    packed, scales = quantize_int4(matrix)
    assert packed.shape == (1, 192) and packed.dtype == torch.uint8
    assert scales.shape == (1, 3) and scales.dtype == torch.float16
    assert packed[0, :2].tolist() == [0xF1, 0x78] and packed[0, -1] == 0x88
    assert torch.equal(unpack_and_dequant_bf16(packed, scales), matrix.bfloat16())
    # Absmax INT4 error depends on the distribution. Report an unbounded
    # Gaussian stress case alongside the bounded, non-grid accuracy fixture.
    noise = torch.randn(128, 1024)
    for name, x in (("bounded sinusoid", (noise * 5).sin()), ("Gaussian", noise)):
        original = x.bfloat16()
        packed, scales = quantize_int4(original)
        actual = unpack_and_dequant_bf16(packed, scales)
        assert actual.dtype == torch.bfloat16 and torch.isfinite(actual).all()
        a, b = original.float().flatten(), actual.float().flatten()
        error = ((a - b).norm() / a.norm()).item()
        cosine = F.cosine_similarity(a, b, dim=0).item()
        print(f"{name}  relative L2={error:.6f}  cosine={cosine:.6f}")
        if name == "bounded sinusoid":
            assert error < 0.06 and cosine > 0.998
        else:
            assert error < 0.13 and cosine > 0.99

    h, d, experts = 1024, 256, 12
    store = Int4ExpertStore(h, d, experts)
    for _ in range(3):
        store.add_rows(torch.randn(8, 3 * h * d).bfloat16())
    raw = torch.stack(store.rows)
    trace = RoutingTrace(2, experts)
    # Two tokens, disjoint assignments. The prediction for [0,1] must not
    # include destinations activated only by the second token.
    trace.record(0, torch.tensor([[0, 1], [2, 3]]))
    trace.record(1, torch.tensor([[6, 7], [8, 9]]))
    assert trace.fit()[0][0].nonzero().flatten().tolist() == [6, 7]
    assert len(trace.counts) == 8
    with TemporaryDirectory() as directory:
        path = Path(directory) / "int4.bin"
        try:
            for disk in (False, True):
                if disk:
                    store.pack_nvme(path, direct=os.name == "nt")
                    assert not store.rows and path.stat().st_size == raw.numel()
                store.configure(3, "lru", "cpu")
                store.begin_session("python")
                max_diff = 0.0
                for key in list(range(store.count)) * 2:
                    gu, down = store.fetch(key)
                    assert gu.shape == (2 * d, h) and down.shape == (h, d)
                    assert torch.equal(store.slots[store.resident[key]], raw[key])
                    row = raw[key]
                    reference = unpack_and_dequant_bf16(
                        row[:store.packed_bytes][None], row[store.packed_bytes:].view(torch.float16)[None])
                    returned = torch.cat((gu.flatten(), down.flatten()))
                    max_diff = max(max_diff, (returned - reference.flatten()).abs().max().item())
                store.flush()
                assert max_diff == 0.0 and store.misses == 48
                assert store.wake_io.nvme_bytes == (48 * store.row_bytes if disk else 0)
                assert store.wake_io.h2d_bytes == 0
                print(f"{store.tier}  byte parity OK  max_diff={max_diff}  direct={store.direct}")
                store.configure(4, SLEEP, "cpu", prefetch=2)
                store.begin_session("python", trace)
                assert set(store.resident) == {0, 1, 2, 3} and store.sleep_io.loads == 4
                store.route(0, torch.tensor([[0, 1]]))
                for key in (0, 1):
                    store.fetch(key)
                assert store.prefetch_issued == 2 and store.prefetch_hits == 0
                store.route(1, torch.tensor([[6, 10]]))
                for key in (18, 22):
                    store.fetch(key)
                    assert torch.equal(store.slots[store.resident[key]], raw[key])
                store.flush()
                assert store.prefetch_hits == 1 and store.prefetch_precision == 0.5
                assert store.hits == 3 and store.misses == 1 and store.wake_io.loads == 3
                assert store.wake_io.nvme_bytes == (3 * store.row_bytes if disk else 0)
                print(f"{store.tier}  prefetch hits/issued=1/2  precision=50%  hit_rate=75%")
        finally:
            store.close()

        # A failed asynchronous read must never publish the previous slot.
        broken = Int4ExpertStore(128, 128, 2)
        broken.add_rows(torch.ones(2, 3 * 128 * 128))
        broken.pack_nvme(path)
        with path.open("r+b") as out:
            out.truncate(broken.row_bytes)
        broken.configure(1, "lru", "cpu")
        try:
            broken.fetch(0)
            for _ in range(2):
                try:
                    broken.fetch(1)
                except EOFError:
                    continue
                raise AssertionError("A failed read exposed stale weights")
        finally:
            try:
                broken.close()
            except EOFError:  # flush propagates the outstanding I/O failure
                pass
    print("INT4 CPU self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="synthetic CPU checks without model files")
    if parser.parse_args().self_test:
        self_test()
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="backslashreplace")
        benchmark()
