"""Capture the Phase 20D workload, then run independent native Phase 20E replays.

Run with python experiments/run_phase20e_cpp_poc.py. Use --reuse-trace to
revalidate an existing capture or --self-test for CPU-only format checks.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments import run_phase20d_3tier_async as previous
from travai.nvme_direct import EXPERTS, MIB, PACKED, PACKED_BYTES, ROW_BYTES
from travai.tiered3_engine import TieredCache, verify_source

POC = ROOT / "travai/cpp_poc"
TRACE = ROOT / "data/experts/phase20e_trace.bin"
REPORT = ROOT / "results/phase20e_cpp_poc_report.json"
MAGIC = b"TRV20E01"
SECTIONS = (0, 2, 4)
SESSIONS = ("coding", "systems", "science", "coding")
# Phase 20D used four rounds. Preserve that comparison alongside the requested B4.
ARMS = {
    "1_Cpp_2Tier_AR_R1": (0, 320, 0, previous.CONTROL),
    "2_Cpp_3Tier_AR_R1": (0, 320, 256, previous.PERSISTENT),
    "3_Cpp_3Tier_R2D_B4": (2, 320, 256, None),
    "4_Cpp_AllVRAM_Ref": (0, 1024, 0, None),
    "3b_Cpp_3Tier_R2D_B4_Phase20D": (4, 320, 256, previous.B4),
}


def reference():
    data = json.loads(previous.REPORT.read_text(encoding="utf-8"))
    if (not data["passed"] or not data["exact_token_parity"] or data["tokens_per_prompt"] != 32
            or data["r2d_decoder"]["rounds"] != 4 or Path(data["packed_path"]) != PACKED):
        raise ValueError("Expected the verified Phase 20D S1-S4 report with four B4 rounds")
    return data


class CapturePool:
    """Offline capture only. Each of the 16 resident banks has 64 local slots."""

    capacity = 64

    def __init__(self, device):
        import torch
        from travai.int4_expert_store import Int4ExpertStore
        from travai.tiered3_engine import _pool_views
        from travai.w4a16_ext import load_extension

        self.launch = load_extension().forward
        self.stream = torch.cuda.current_stream(device)
        self.device = device
        self.store = Int4ExpertStore(2048, 1024, self.capacity)
        self.store.count = EXPERTS
        if self.store.row_bytes != ROW_BYTES or PACKED.stat().st_size != PACKED_BYTES:
            raise ValueError("Packed store geometry mismatch")
        # A private file view is used only for offline GPU capture. Measured
        # processes reopen the source with FILE_FLAG_NO_BUFFERING.
        packed = torch.from_file(str(PACKED), shared=False, size=PACKED_BYTES, dtype=torch.uint8)
        banks = packed.view(EXPERTS, ROW_BYTES).to(device).split(self.capacity)
        self.cache = [_pool_views(bank) for bank in banks]
        self.calls = []

    def _check_stream(self):
        import torch
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Unexpected capture stream")

    def forward(self, layer, hidden_states, top_k_index, top_k_weights):
        x = hidden_states.reshape(-1, 2048)
        ids, order = top_k_index.reshape(len(x), 8).sort(dim=1)
        weights = top_k_weights.reshape_as(ids).gather(1, order).float()
        ids = ids.int()
        self.calls.append((layer, ids, weights))
        return self.launch(x, ids, weights, *self.cache[layer]).view_as(hidden_states)

    def write_request(self, stream, response):
        import torch

        # Two D2H transfers per request. Preserve dispatch boundaries for
        # prefill deduplication, repeated layers, noisy passes and commits.
        stream.write(struct.pack("<33I", response["prompt_tokens"], *response["ids"]))
        ids = torch.cat([c[1] for c in self.calls]).byte().cpu().numpy()
        weights = torch.cat([c[2] for c in self.calls]).cpu().numpy()
        pos = 0
        for layer, rows, _ in self.calls:
            end = pos + len(rows)
            stream.write(struct.pack("<II", layer, len(rows)))
            stream.write(ids[pos:end].tobytes())
            stream.write(weights[pos:end].tobytes())
            pos = end
        self.calls.clear()


def capture():
    import torch
    from experiments import run_phase20a_profiler as profile
    from experiments.run_phase20c_r2d_quality_sleep import decode_block, load_quality

    ref = reference()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required for capture")
    torch.manual_seed(ref["seed"])
    device = torch.device("cuda", torch.cuda.current_device())
    backbone, tokenizer, version = profile.load_backbone(device)
    workload = previous.prompts(tokenizer, device)
    pool = CapturePool(device)
    model = profile.R2D(profile.RecurrentOLMoE(backbone, pool)).eval()
    stream = io.BytesIO(MAGIC)
    stream.seek(0, io.SEEK_END)
    print(f"Capture with {profile.MODEL}, torch {torch.__version__}, transformers {version}", flush=True)
    for rounds in SECTIONS:
        if rounds == 2:  # Never mutate the AR routers before the AR capture.
            options = load_quality(model, previous.QUALITY)
            if options != ref["r2d_decoder"]:
                raise ValueError("R2D decoder differs from the recorded quality checkpoint")
        decode = partial(decode_block, model, **{**options, "rounds": rounds}) if rounds else None
        stream.write(struct.pack("<I", rounds))
        with torch.inference_mode():
            for label, (_, batch) in workload.items():
                for text, prompt in batch:
                    response = previous.generate(model, prompt, decode, tokens=32)
                    pool.write_request(stream, response)
                print(f"Captured {label}, rounds={rounds}", flush=True)
    payload = stream.getvalue()
    validate_trace(payload, ref)
    TRACE.write_bytes(payload)


def schedule(rounds, width):
    layers = [i for i in range(16) for _ in range(2 if rounds and 4 <= i <= 11 else 1)]
    widths = [width] + ([4] * (8 * (rounds + 1)) if rounds else [1] * 31)
    for n in widths:
        for layer in layers:
            yield layer, n


def validate_trace(payload, ref):
    """Independently replay the serialized demands with Phase 20D's CPU planner."""
    stream = io.BytesIO(payload)
    if stream.read(8) != MAGIC:
        raise ValueError("Unknown trace magic")

    def unpack(fmt):
        raw = stream.read(struct.calcsize(fmt))
        if len(raw) != struct.calcsize(fmt):
            raise ValueError("Truncated trace")
        return struct.unpack(fmt, raw)

    expected = {}
    for rounds in SECTIONS:
        if unpack("<I") != (rounds,):
            raise ValueError("Trace section order mismatch")
        counters = {name: [0, 0, 0] for name, arm in ARMS.items() if arm[0] == rounds}
        planners = {name: TieredCache(320, arm[2], "sleep" if arm[2] else "lru")
                    for name, arm in ARMS.items() if arm[0] == rounds and arm[1] == 320}
        calls = 0
        for session, domain in enumerate(SESSIONS, 1):
            label = f"S{session}"
            source = ref["runs"][previous.B4 if rounds else previous.CONTROL]["sessions"][label]
            if source["domain"] != domain or len(source["requests"]) != 4:
                raise ValueError("Unexpected Phase 20D session layout")
            for planner in planners.values():
                planner.begin_session(domain)
            for req in source["requests"]:
                width, *outputs = unpack("<33I")
                if width != req["prompt_tokens"] or not 1 <= width <= 480:
                    raise ValueError(f"Prompt width mismatch in {label}")
                if rounds != 2 and outputs != req["ids"]:
                    raise ValueError(f"Generated tokens differ from Phase 20D in {label}, rounds={rounds}")
                for layer, n in schedule(rounds, width):
                    if unpack("<II") != (layer, n):
                        raise ValueError("Invalid layer or dispatch width")
                    ids = stream.read(n * 8)
                    weights = unpack(f"<{n * 8}f")
                    if (len(ids) != n * 8 or max(ids) >= 64
                            or any(i % 8 and e <= ids[i - 1] for i, e in enumerate(ids))
                            or any(not 0 <= w <= 1 for w in weights)):
                        raise ValueError("Invalid sorted top-8 or weight")
                    keys = [64 * layer + e for e in sorted(set(ids))]
                    for planner in planners.values():
                        planner.resolve(keys)
                    calls += 1
            for name, planner in planners.items():
                values = [planner.l1_hits, planner.l2_ram_hits, planner.l3_nvme_reads]
                baseline = ARMS[name][3]
                if baseline:
                    s = ref["runs"][baseline]["sessions"][label]
                    if values != [s["l1_hits"], s["l2_ram_hits"], s["l3_nvme_reads"]]:
                        raise ValueError(f"Routing counters differ from Phase 20D in {name}, {label}")
                counters[name] = [x+y for x, y in zip(counters[name], values)]
        for name, values in counters.items():
            if ARMS[name][1] == EXPERTS:
                values = [sum(counters["1_Cpp_2Tier_AR_R1"]), 0, 0]
            expected[name] = (calls, *values)
    if stream.read(1):
        raise ValueError("Extra data after final trace section")
    return expected


def run_native(name, mode, expected):
    rounds, a, b, _ = ARMS[name]
    process = subprocess.run(
        [str(POC / "travai_poc.exe"), str(TRACE), str(rounds), str(a), str(b), mode],
        cwd=POC, stdout=subprocess.PIPE, check=True)
    stats = json.loads(process.stdout)
    counts = tuple(stats[k] for k in ("layer_calls", "l1_hits", "l2_hits", "l3_nvme_reads"))
    if counts != expected:
        raise RuntimeError(f"{name} {mode} disagrees with Phase 20D planner: {counts} != {expected}")
    _, _, hits, reads = counts
    if (stats["mode"] != mode or stats["rounds"] != rounds or stats["tokens"] != 512
            or (stats["c_l1"], stats["c_l2"]) != (a, b)
            or stats["h2d_bytes"] != (hits + reads) * ROW_BYTES
            or stats["d2h_bytes"] != (hits + reads - a if b else 0) * ROW_BYTES
            or not math.isclose(stats["nvme_mib_per_tok"], reads * ROW_BYTES / MIB / 512)
            or not math.isclose(stats["total_ms"] * stats["tok_s"], 512000)
            or not all(math.isfinite(v) and v >= 0 for k, v in stats.items() if k != "mode")
            or stats["w4a16_ms"] <= 0 or stats["vram_mib"] < a * ROW_BYTES / MIB
            or any((stats[k] > 0) != (mode == "projected") for k in ("attn_cublas_ms", "lm_head_ms"))):
        raise RuntimeError(f"Invalid native transfer or compute accounting for {name} {mode}")
    return stats


def benchmark(reuse):
    ref = reference()
    volume = verify_source()
    subprocess.run(["cmd.exe", "/d", "/c", "build_poc.bat"], cwd=POC, check=True)
    if not reuse:
        # Exit the capture process and release the entire Torch CUDA context
        # before starting any native measurement.
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--capture-only"],
                       cwd=ROOT, check=True)
    payload = TRACE.read_bytes()
    expected = validate_trace(payload, ref)
    report = {
        "passed": False, "trace": str(TRACE), "trace_sha256": hashlib.sha256(payload).hexdigest(),
        "trace_reused": reuse, "backbone": ref["backbone"], "r2d_checkpoint": ref["r2d_checkpoint"],
        "phase20d_decoder": ref["r2d_decoder"], "packed_path": str(PACKED),
        "volume": volume, "qd": 8, "staging_mib": 16 * ROW_BYTES / MIB,
        "python_tok_s": {n: ref["runs"][n]["tok_s"]
                         for n in (previous.CONTROL, previous.PERSISTENT, previous.B4)},
        "protocol": [
            "512 output tokens per replay, S1-S4 including prefill, cold tiered caches, persistent sessions.",
            "Native timing excludes model capture, initialization and the all-VRAM reference preload.",
            "Projected mode uses synthetic BF16 shared weights and recorded routes. It does not generate text.",
            "Phase 20D B4 used four rounds plus commit. Only the four-round replay has a matched B4 baseline.",
            "p95_ms is nearest-rank host ITL excluding TTFT, with three zero gaps per B4 delivery.",
            "nvme_ms sums QD batch spans. GPU event spans can overlap. H2D bytes cover packed rows only.",
            "vram_mib counts explicit device allocations, excluding CUDA context and library workspaces.",
        ],
        "runs": {},
    }
    for name, (rounds, a, b, baseline) in ARMS.items():
        run = {"rounds": rounds, "logical_layers": 24 if rounds else 16,
               "block": 4 if rounds else 1, "c_l1": a, "c_l2": b,
               "policy": "resident" if a == EXPERTS else ("sleep" if b else "lru")}
        for mode in ("moe_only", "projected"):
            print(f"Running {name} {mode}", flush=True)
            run[mode] = run_native(name, mode, expected[name])
        if baseline:
            rate = report["python_tok_s"][baseline]
            run.update(python_reference=baseline, python_tok_s=rate,
                       projected_vs_python=run["projected"]["tok_s"] / rate)
        report["runs"][name] = run
        print(f"  MoE {run['moe_only']['tok_s']:.3f} tok/s, "
              f"projected {run['projected']['tok_s']:.3f} tok/s", flush=True)
    report["passed"] = True
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {REPORT}")


def self_test():
    """CPU only. Build an in-memory fixture with all three dispatch schedules."""
    ref = reference()
    fixture = io.BytesIO()
    fixture.write(MAGIC)
    row = bytes(range(8))
    weights = struct.pack("<8f", *([0.125] * 8))
    for rounds in SECTIONS:
        fixture.write(struct.pack("<I", rounds))
        for i in range(1, 5):
            label = f"S{i}"
            source = ref["runs"][previous.B4 if rounds else previous.CONTROL]["sessions"][label]
            demands = 0
            for req in source["requests"]:
                width = req["prompt_tokens"]
                fixture.write(struct.pack("<33I", width, *req["ids"]))
                for layer, n in schedule(rounds, width):
                    fixture.write(struct.pack("<II", layer, n) + row * n + weights * n)
                    demands += 8
            if rounds != 2:
                for key in ((previous.B4,) if rounds else (previous.CONTROL, previous.PERSISTENT)):
                    reads = 128 if i == 1 else 0
                    ref["runs"][key]["sessions"][label].update(
                        l1_hits=demands-reads, l2_ram_hits=0, l3_nvme_reads=reads)
    data = fixture.getvalue()
    counts = validate_trace(data, ref)
    for name, (rounds, a, _, _) in ARMS.items():
        calls = {0: 8192, 2: 9600, 4: 15744}[rounds]
        misses = 0 if a == 1024 else 128
        if counts[name] != (calls, calls * 8 - misses, 0, misses):
            raise AssertionError(name)
    for bad in (data[:10], data[:144] + bytes([64]) + data[145:]):
        try:
            validate_trace(bad, ref)
        except ValueError:
            continue
        raise AssertionError("Accepted invalid trace")
    print("PASS  Phase 20E trace schedules, replay counts and malformed input")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--capture-only", action="store_true")
    modes.add_argument("--reuse-trace", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    cuda = Path(os.environ.get("CUDA_PATH_V12_9", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"))
    os.environ["PATH"] = str(cuda / "bin") + os.pathsep + os.environ["PATH"]
    if args.capture_only:
        capture()
    else:
        benchmark(args.reuse_trace)


if __name__ == "__main__":
    main()
