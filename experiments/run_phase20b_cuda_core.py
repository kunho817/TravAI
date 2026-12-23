"""Phase 20B. Run with --kernels-only to skip the C: direct-NVMe comparison."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments import run_phase20a_profiler as profile
from travai.fast_olmoe import _combine, _project
from travai.nvme_direct import MIB, PACKED, PACKED_BYTES, ROW_BYTES, verify_nvme_volume
from travai.w4a16_ext import fused_w4a16_moe_forward, load_extension

REPORT = ROOT / "results/phase20b_cuda_core_report.json"
H, D, K = 2048, 1024, 8
UNPACK = "int4_unpack_dequant_ms"


def pool_views(slots):
    """Typed zero-copy views into [gate_up_q, down_q, gate_up_s, down_s] slots."""
    n = slots.size(0)
    gu, dn, gs, ds = slots.split((H * D, H * D // 2, 4 * H * D // 128, 2 * H * D // 128), 1)
    return (gu.view(n, 2 * D, H // 2), gs.view(torch.float16).view(n, 2 * D, H // 128),
            dn.view(n, H, D // 2), ds.view(torch.float16).view(n, H, D // 128))


def reference(x, rows, router):
    # _project runs the original dequant_int4_batch and both bmm calls.
    inputs = x[:, None, :].expand(-1, K, -1).reshape(-1, 1, H)
    y = _project(rows, inputs, D)
    return _combine(y.view(len(x), K, H), router)


def elapsed_ms(fn, repeats=5, steps=10):
    for _ in range(3):
        fn()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(repeats):
        start.record()
        for _ in range(steps):
            fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / steps)
    return median(samples)


@torch.inference_mode()
def synthetic(device, report):
    # Include every nibble value, independently varying scales and shared slots.
    slots = torch.randint(256, (64, ROW_BYTES), device=device, dtype=torch.uint8)
    views = pool_views(slots)
    for scale in views[1::2]:
        scale.uniform_(0.001, 0.009)
    tests = report["numerical_parity"] = []
    print("Test 1   Group-128 parity against PyTorch INT4 unpack + BMM", flush=True)
    for dtype in (torch.bfloat16, torch.float16):
        for t in (1, 2, 4, 8, 16):
            x = torch.randn(t, H, device=device, dtype=dtype)
            router, ids = torch.randn(t, len(slots), device=device).topk(K)
            router = router.softmax(1)
            if t % 4 == 0:
                router = router.to(dtype)
            rows = slots.index_select(0, ids.flatten())
            expected = reference(x, rows, router).float()
            del rows
            if t == 2:
                # Also exercise fully independent, densely allocated pool tensors.
                fields = tuple(v.contiguous() for v in views)
            else:
                fields = views
            if t in (1, 8):
                ids, router = ids.int().flatten(), router.flatten()
            got = fused_w4a16_moe_forward(x, ids, router, *fields)
            if got.shape != x.shape or got.dtype != dtype:
                raise AssertionError("Incorrect output shape or dtype")
            if not torch.equal(got, fused_w4a16_moe_forward(x, ids, router, *fields)):
                raise AssertionError("Non-deterministic or non-finite output")
            delta = got.float() - expected
            cosine = F.cosine_similarity(got.float(), expected, dim=1).min().item()
            diff = delta.abs().max().item()
            rel = (delta.norm() / expected.norm()).item()
            tests.append(dict(dtype=str(dtype), T=t, cosine=cosine, max_abs_diff=diff, rel_l2=rel))
            print(f"{str(dtype):15} T={t:2}  min cosine={cosine:.8f}  "
                  f"max_abs_diff={diff:.6g}  rel_l2={rel:.6g}", flush=True)
            if not cosine > 0.9999:
                raise AssertionError(f"Cosine threshold failed for {dtype} T={t}")

    print("\nTest 2   PyTorch INT4 Unpack + BMM vs TravAI Fused W4A16 CUDA Core", flush=True)
    report["microbenchmark_protocol"] = (
        "BF16, 8 pairs/token. PyTorch gets preselected packed rows, excluding gather. "
        "Median of 5 CUDA event intervals of 10 forwards after 3 warmups. "
        "Equivalent 16-layer ms/token = forward ms * 16 / T.")
    micro = report["microbenchmark"] = []
    for t in (1, 2, 4, 8):
        x = torch.randn(t, H, device=device, dtype=torch.bfloat16)
        router, ids = torch.randn(t, len(slots), device=device).topk(K)
        router, ids = router.softmax(1), ids.int()
        rows = slots.index_select(0, ids.flatten())
        before = elapsed_ms(lambda: reference(x, rows, router))
        after = elapsed_ms(lambda: fused_w4a16_moe_forward(x, ids, router, *views))
        micro.append(dict(T=t, pytorch_ms=before, fused_ms=after, speedup=before / after,
                          pytorch_16_layers_ms_tok=before * 16 / t,
                          fused_16_layers_ms_tok=after * 16 / t))
        print(f"T={t:2}  16 layers  {before*16/t:.4f} -> {after*16/t:.4f} ms/tok  "
              f"{before/after:.2f}x", flush=True)


class ComparisonPool(profile.ProfilePool):
    """Keep Phase 20A cache, timers, unbuffered reads and DMA in both arms."""

    fused = False

    def forward(self, layer, hidden_states, top_k_index, top_k_weights):
        if not self.fused:
            return super().forward(layer, hidden_states, top_k_index, top_k_weights)
        if not self._ready or self._failed:
            raise RuntimeError("Invalid direct pool session")
        x = hidden_states.reshape(-1, H)
        ids, order = top_k_index.reshape(len(x), K).sort(dim=1)
        weights = top_k_weights.reshape_as(ids).gather(1, order)
        active = ids.cpu()
        if len(x) == 1:
            active, inverse = active[0], None
        else:
            active, inverse = torch.unique(active, sorted=True, return_inverse=True)
        keys = (active + layer * self.store.experts).tolist()
        slots, missing, dest = self.cache.resolve(keys)
        self._load(missing, dest)
        index = torch.tensor(slots, dtype=torch.int32)
        if inverse is not None:
            index = index[inverse]
        index = index.to(self.device, non_blocking=True)
        start = self.mark()
        out = fused_w4a16_moe_forward(x, index, weights, *self.fields)
        # ProfilePool checks totals under its original keys. Relabel after evaluation.
        self.pending.append(("expert_bmm_ms", start, self.mark()))
        return out.view_as(hidden_states)


def compare_tokens(before, after):
    if before.keys() != after.keys():
        raise AssertionError("Mismatched prompt sets")
    mismatches = {}
    for key, sample in before.items():
        a, b = sample["ids"], after[key]["ids"]
        different = [i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v]
        if different:
            i = different[0]
            mismatches[key] = dict(count=len(different), first_index=i, before=a[i], after=b[i])
    return mismatches


def nvme(device, report):
    print("\nTest 3   OLMoE-1B-7B direct NVMe, 320 slots, QD 8", flush=True)
    volume = verify_nvme_volume(PACKED, require_nvme=True)
    if (volume["drive"] != "C:" or "SAMSUNG SSD 980 PRO" not in volume["friendly_name"].upper()
            or PACKED.stat().st_size != PACKED_BYTES or profile.CAPACITY != 320
            or not profile.DIRECT_FLAGS & profile.FILE_FLAG_NO_BUFFERING):
        raise RuntimeError(f"Unexpected Phase 20A NVMe configuration {volume}")
    if not profile.CHECKPOINT.is_file():
        raise FileNotFoundError(profile.CHECKPOINT)
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(profile.SEED)
    backbone, tokenizer, version = profile.load_backbone(device)
    prompts = {}
    for key, text in profile.PROMPTS.items():
        chat = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                             add_generation_prompt=True)
        prompts[key] = torch.tensor([tokenizer.encode(chat, add_special_tokens=False)], device=device)
    runs = report["runs"] = {}
    report.update(nvme_volume=volume, packed_path=str(PACKED), backbone=str(profile.MODEL),
                  checkpoint=str(profile.CHECKPOINT), transformers=version, capacity=320,
                  cache_mib=320 * ROW_BYTES / MIB, qd=8, tokens_per_prompt=profile.TOKENS,
                  prompt_order=list(prompts), direct_flags=profile.DIRECT_FLAGS,
                  protocol="Phase 20A warmup, fresh cold LRU per arm, greedy fixed-length "
                  "generation with fresh KV per prompt. Decode excludes first token. "
                  "Fused projection time includes register dequantization and ordered combine. "
                  "Unpack measures only standalone weight expansion.")
    with ComparisonPool(device) as pool, ExitStack() as hooks:
        if pool.slots.nbytes != 990 * MIB or pool.volume != volume or pool.store.rows:
            raise RuntimeError("Unexpected packed expert residency")
        pool.fields = pool_views(pool.slots)
        net = profile.RecurrentOLMoE(backbone, pool)
        if not profile.load_adapters(net, profile.CHECKPOINT, profile.MODEL):
            raise RuntimeError("Missing R2 adapters")
        model = profile.R2D(net).eval().requires_grad_(False)
        for layer in backbone.model.layers:
            hooks.callback(layer.mlp.register_forward_pre_hook(pool.before_mlp).remove)
        for name, second in (("1_AR_R1", False), ("2_AR_R2", True)):
            pair = runs[name] = {}
            for arm in ("before", "after"):
                pool.fused = arm == "after"
                print(f"{name} {arm} ...", flush=True)
                profile.warm_up(model, second, 1)
                result = profile.evaluate(model, tokenizer, prompts, second, 1)
                if pool.fused:
                    for phase in ("prefill", "decode", "end_to_end"):
                        parts = result[phase]["components"]
                        parts["fused_w4a16_ms"] = parts.pop("expert_bmm_ms")
                        if parts[UNPACK]["total_ms"] or not parts["fused_w4a16_ms"]["total_ms"]:
                            raise AssertionError("Invalid fused projection timings")
                pair[arm] = result
                unpack = result["decode"]["components"][UNPACK]["total_ms"]
                print(f"  {result['decode_tok_s']:.3f} decode tok/s  {UNPACK}={unpack:.3f}  "
                      f"peak allocated={result['max_memory_allocated_bytes']/MIB:.1f} MiB", flush=True)
            a, b = pair["before"], pair["after"]
            mismatch = compare_tokens(a["samples"], b["samples"])
            pair.update(exact_token_parity=not mismatch, token_mismatches=mismatch,
                        decode_speedup=b["decode_tok_s"] / a["decode_tok_s"],
                        same_io=all(a[k] == b[k] for k in ("hits", "misses", "physical_nvme_bytes_read")))
            print(f"{name}  {pair['decode_speedup']:.3f}x  exact token parity={not mismatch}  "
                  f"same I/O={pair['same_io']}  {mismatch}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA-enabled PyTorch and an SM86 BF16 GPU are required")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(profile.SEED)
    start = perf_counter()
    ext = load_extension()
    load_ms = (perf_counter() - start) * 1000
    print(f"Loaded {ext.__file__} in {load_ms:.2f} ms", flush=True)
    report = dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                  cuda=torch.version.cuda, seed=profile.SEED, extension=ext.__file__,
                  load_ms=load_ms, kernels_only=args.kernels_only)
    try:
        synthetic(device, report)
        if not args.kernels_only:
            nvme(device, report)
            if not all(run["exact_token_parity"] for run in report["runs"].values()):
                raise AssertionError("Greedy token mismatch. See token_mismatches in the report.")
        report["passed"] = True
    except Exception as exc:
        report.update(passed=False, error=str(exc))
        raise
    finally:
        report["elapsed_seconds"] = perf_counter() - start
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                          encoding="utf-8")
        print(f"Saved {REPORT}", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    main()
