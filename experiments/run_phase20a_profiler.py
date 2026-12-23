"""Phase 20A. Single-stream, cold-LRU OLMoE profiling on Windows direct NVMe.

Run with python experiments/run_phase20a_profiler.py. No training or packing.
The R2 checkpoint supplies attention LoRA and recurrence. Phase 18/19's
decode_block runs with its initial mask and offsets, shared by B2 and B4.
"""
from __future__ import annotations

import gc
import json
import math
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.run_phase12_pretrained_moe import MODEL
from experiments.run_phase18_19_r2d_3pillar import CHECKPOINT, R2D, SEED, load_adapters
from travai.fast_olmoe import SlotCache, _combine, dequant_int4_batch
from travai.nvme_direct import (
    DIRECT_FLAGS, FILE_FLAG_NO_BUFFERING, MIB, PACKED, PACKED_BYTES, ROW_BYTES,
    DirectNVMeExpertPool, verify_nvme_volume,
)
from travai.recurrent_olmoe import LogicalLayerKVCache, RecurrentOLMoE

REPORT = ROOT / "results/phase20a_profiler_report.json"
CAPACITY, TOKENS = 320, 48
CONDITIONS = (
    ("1_AR_R1", False, 1),
    ("2_AR_R2", True, 1),
    ("3_R2D_B2", True, 2),
    ("4_R2D_B4", True, 4),
)
PROMPTS = {
    "python_runs": "Write Python code only. Define runs(s) to count runs of equal consecutive characters in a string.",
    "python_groups": "Write a Python function group_words(words) grouping nonempty words by first letter. Code only.",
    "python_rotate": "Implement rotate(xs, k) in Python. Rotate a list left by k without mutation. Handle empty lists.",
    "english_dns": "Why might a DNS change take time to reach users? Explain in two plain English sentences.",
    "english_camera": "Why does a long camera exposure blur moving objects? Explain to a beginner in English.",
    "english_retry": "Why should clients add random jitter to retries after a server outage? Give a brief example.",
}
COMPONENTS = (
    "nvme_blocking_read_ms", "h2d_transfer_ms", "int4_unpack_dequant_ms",
    "expert_bmm_ms", "router_and_sync_ms", "attention_kv_other_ms",
)


def load_backbone(device):
    """Allocate no BF16 expert bank, even during startup. Read dense tensors only."""
    import transformers
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cfg = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    if (cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok,
            cfg.hidden_size, cfg.intermediate_size) != (16, 64, 8, 2048, 1024):
        raise ValueError("Unexpected OLMoE checkpoint geometry")
    options = {"experts_implementation": "eager"} if hasattr(
        transformers.PreTrainedModel, "set_experts_implementation") else {}
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager", **options)
    core = model.model
    # RoPE frequencies are nonpersistent buffers, absent from the weight index.
    core.rotary_emb = type(core.rotary_emb)(model.config).to(device)
    for layer in core.layers:
        block = layer.mlp
        block.layout = "module_list" if isinstance(block.experts, nn.ModuleList) else "fused"
        del block.experts
    index = json.loads((MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = defaultdict(list)
    for name, shard in index["weight_map"].items():
        if ".mlp.experts." not in name:
            shards[shard].append(name)
    weights = {}
    for shard, names in shards.items():
        with safe_open(str(MODEL / shard), framework="pt", device="cpu") as source:
            for name in names:
                weights[name] = source.get_tensor(name).to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(weights, strict=True, assign=True)
    if any(t.is_meta for t in model.buffers()):
        raise RuntimeError("Uninitialized backbone buffers")
    # RecurrentOLMoE consumes the same layout/block or layout/gate interface
    # as the Phase 12 extractor, replacing each wrapper during construction.
    for layer in core.layers:
        block = layer.mlp
        layer.mlp = nn.Module()
        layer.mlp.layout = block.layout
        if block.layout == "fused":
            layer.mlp.block = block
        else:
            layer.mlp.gate = block.gate
    return model.eval(), tokenizer, transformers.__version__


class ProfilePool(DirectNVMeExpertPool):
    """Use the production dispatch, resolver, ReadFile batches and DMA timers."""

    def __init__(self, device):
        super().__init__(PACKED, device, capacity=CAPACITY, qd=8)
        self._project = self.timed_project
        self._combine = self.timed_combine
        self.router_start = None
        self.events = []
        self.pending = []
        self.used = 0

    def mark(self):
        # Reuse events after the next stream drain. At most one layer's
        # markers are outstanding, even on long prefills.
        if self.used == len(self.events):
            self.events.append(torch.cuda.Event(enable_timing=True))
        event = self.events[self.used]
        self.used += 1
        event.record(self.stream)
        return event

    def drain(self):
        self.stream.synchronize()
        for name, start, end in self.pending:
            self.times[name] += start.elapsed_time(end)
        self.pending.clear()
        self.used = 0

    def before_mlp(self, module, args):
        # Previous expert work + this layer's attention may still be queued.
        # Drain before timing the router so ids.cpu() cannot count them again.
        self.drain()
        if self.router_start is not None:
            raise RuntimeError("Missing route resolution")
        self.router_start = perf_counter()

    def _load(self, keys, slots):
        # ExpertPool._resolve always calls this after ids.cpu(), unique,
        # tolist and LRU lookup, including on a complete cache hit.
        if self.router_start is not None:
            self.times["router_and_sync_ms"] += (perf_counter() - self.router_start) * 1000
            self.router_start = None
            self.times["router_calls"] += 1
        super()._load(keys, slots)

    def timed_project(self, rows, x, intermediate):
        # Split fast_olmoe._project at the actual BF16 materialization.
        n, _, h = x.shape
        cut = 2 * intermediate * h
        q, s = rows.split((3 * cut // 4, rows.size(1) - 3 * cut // 4), dim=1)
        start = self.mark()
        expanded = dequant_int4_batch(q, s.view(torch.float16), x.dtype)
        middle = self.mark()
        gu = expanded[:, :cut].view(n, 2 * intermediate, h)
        down = expanded[:, cut:].view(n, h, intermediate)
        gate, up = torch.bmm(x, gu.transpose(1, 2)).chunk(2, dim=-1)
        y = torch.bmm(F.silu(gate) * up, down.transpose(1, 2))
        end = self.mark()
        self.pending.extend((("int4_unpack_dequant_ms", start, middle),
                             ("expert_bmm_ms", middle, end)))
        return y

    def timed_combine(self, y, weights):
        start = self.mark()
        result = _combine(y, weights)
        self.pending.append(("expert_bmm_ms", start, self.mark()))
        return result

    @contextmanager
    def measure(self, expected_calls):
        self.times = data = Counter()
        before = self.nvme_read_ms, self.h2d_ms, self.physical_nvme_bytes_read
        self.stream.synchronize()
        start = perf_counter()
        yield data
        self.stream.synchronize()
        data["wall_ms"] = (perf_counter() - start) * 1000
        self.drain()
        if self.router_start is not None or data["router_calls"] != expected_calls:
            raise RuntimeError(f"Expected {expected_calls} routes, measured {data['router_calls']}")
        data["nvme_blocking_read_ms"] = self.nvme_read_ms - before[0]
        data["h2d_transfer_ms"] = self.h2d_ms - before[1]
        data["physical_nvme_bytes_read"] = self.physical_nvme_bytes_read - before[2]
        other = data["wall_ms"] - math.fsum(data[k] for k in COMPONENTS[:-1])
        if other < 0:
            raise RuntimeError(f"Overlapping component timers: {data}")
        data["attention_kv_other_ms"] = other


def diagnostics(rows):
    """Count boundaries inside each continuation only. Preserve EOS and whitespace."""
    boundaries = duplicates = distinct = most_common = tokens = 0
    for row in rows:
        pairs = list(zip(row, row[1:]))
        boundaries += len(pairs)
        duplicates += sum(a == b for a, b in pairs)
        distinct += len(set(pairs))
        most_common += max(Counter(row).values())
        tokens += len(row)
    return dict(adjacent_duplicates=duplicates, adjacent_boundaries=boundaries,
                adjacent_dup_rate=duplicates / boundaries, distinct_2=distinct / boundaries,
                top1_repeat_ratio=most_common / tokens)


def breakdown(data, tokens):
    wall = data["wall_ms"]
    if not math.isclose(math.fsum(data[k] for k in COMPONENTS), wall, abs_tol=1e-6):
        raise RuntimeError("Component totals do not reconcile to wall time")
    return dict(tokens=tokens, wall_ms=wall, ms_per_token=wall / tokens,
                tok_s=1000 * tokens / wall, router_calls=data["router_calls"],
                physical_nvme_bytes_read=data["physical_nvme_bytes_read"],
                components={k: dict(total_ms=data[k], ms_per_token=data[k] / tokens,
                                    pct_of_total=100 * data[k] / wall) for k in COMPONENTS})


def device_used(device):
    free, total = torch.cuda.mem_get_info(device)
    return total - free


@torch.inference_mode()
def warm_up(model, second, block):
    """Pay lazy initialization costs outside the measured cold session."""
    pool = model.net.pool
    pool.cache = SlotCache(CAPACITY, "lru")
    pool.begin_session("warmup")
    kv = LogicalLayerKVCache()
    ids = torch.zeros((1, 3), dtype=torch.long, device=pool.device)
    kwargs = dict(use_second_loop=second, lora_enabled=second, past_key_values=kv, logits_to_keep=1)
    with pool.measure((24 if second else 16) * (4 if block > 1 else 2)):
        out = model.net(ids, **kwargs)
        if block > 1:
            model.decode_block(kv, block)
        else:
            model.net(out.logits[:, -1].argmax(-1, keepdim=True), **kwargs)


def generate(model, prompt, second, block):
    pool = model.net.pool
    kv = LogicalLayerKVCache()
    layers = 24 if second else 16
    kwargs = dict(use_second_loop=second, lora_enabled=second, past_key_values=kv, logits_to_keep=1)
    chunks = []
    with pool.measure(layers) as prefill:
        out = model.net(prompt, **kwargs)
        if block == 1:
            chunks.append(out.logits[:, -1].argmax(-1, keepdim=True))
        del out
    ttft = prefill["wall_ms"]
    decode = Counter()
    if block > 1:
        with pool.measure(3 * layers) as first:
            chunks.append(model.decode_block(kv, block))
        ttft += first["wall_ms"]
        decode.update(first)
    remaining = TOKENS // block - 1
    with pool.measure(remaining * layers * (3 if block > 1 else 1)) as tail:
        for _ in range(remaining):
            if block == 1:
                logits = model.net(chunks[-1], **kwargs).logits
                chunks.append(logits[:, -1].argmax(-1, keepdim=True))
            else:
                chunks.append(model.decode_block(kv, block))
    decode.update(tail)
    ids = torch.cat(chunks, 1)[0].tolist()
    expected = prompt.size(1) + TOKENS - int(block == 1)
    if (len(ids) != TOKENS or len(kv.entries) != layers or
            any(kv.get_seq_length(key) != expected for key in kv.entries)):
        raise RuntimeError("Incomplete continuation or logical KV history")
    return ids, prefill, decode, ttft


@torch.inference_mode()
def evaluate(model, tokenizer, prompts, second, block):
    pool = model.net.pool
    pool.flush()
    gc.collect()
    torch.cuda.empty_cache()
    # SlotCache.begin_session resets counters but retains its LRU contents.
    pool.cache = SlotCache(CAPACITY, "lru")
    if pool.begin_session("phase20a")["loads"] or pool.cache.used:
        raise RuntimeError("Expected an empty LRU with no preload")
    model.net.reset_metrics()
    torch.cuda.reset_peak_memory_stats(pool.device)
    usage = [device_used(pool.device)]
    samples = {}
    prefill, decode = Counter(), Counter()
    for name, prompt in prompts.items():
        ids, p, d, ttft = generate(model, prompt, second, block)
        usage.append(device_used(pool.device))
        prefill.update(p)
        decode.update(d)
        samples[name] = dict(prompt=PROMPTS[name], prompt_tokens=prompt.size(1), ids=ids,
                             text=tokenizer.decode(ids, skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False),
                             prefill_ms=p["wall_ms"], ttft_ms=ttft, decode_ms=d["wall_ms"],
                             **diagnostics([ids]))

    hits, misses = pool.cache.hits, pool.cache.misses
    total = prefill.copy()
    total.update(decode)
    if (pool.store.rows or pool.physical_nvme_bytes_read != misses * ROW_BYTES
            or total["physical_nvme_bytes_read"] != pool.physical_nvme_bytes_read):
        raise RuntimeError("Expert residency or direct byte accounting violation")
    n = len(samples)
    tokens = n * TOKENS
    prompt_tokens = sum(s["prompt_tokens"] for s in samples.values())
    decode_tokens = tokens - n * int(block == 1)
    ttfts = [s["ttft_ms"] for s in samples.values()]
    post_ttft_ms = total["wall_ms"] - math.fsum(ttfts)
    return dict(tokens=tokens, block=block, logical_layers=24 if second else 16,
                use_second_loop=second, lora_enabled=second, denoising_rounds=2 if block > 1 else 0,
                prefill_ms=prefill["wall_ms"] / n, ttft_ms=fmean(ttfts),
                decode_tok_s=1000 * decode_tokens / decode["wall_ms"],
                post_ttft_tok_s=1000 * (tokens - n * block) / post_ttft_ms,
                end_to_end=breakdown(total, tokens), prefill=breakdown(prefill, prompt_tokens),
                decode=breakdown(decode, decode_tokens), hits=hits, misses=misses,
                hit_rate=hits / (hits + misses), physical_nvme_bytes_read=misses * ROW_BYTES,
                max_memory_allocated_bytes=torch.cuda.max_memory_allocated(pool.device),
                max_memory_reserved_bytes=torch.cuda.max_memory_reserved(pool.device),
                device_used_bytes_samples=usage, max_sampled_device_used_bytes=max(usage),
                **diagnostics(s["ids"] for s in samples.values()), samples=samples)


def print_run(name, run):
    print(f"\n{name}  {run['tokens']} tokens  mean prefill {run['prefill_ms']:.2f} ms  "
          f"TTFT {run['ttft_ms']:.2f} ms  decode {run['decode_tok_s']:.3f} tok/s  "
          f"end-to-end {run['end_to_end']['tok_s']:.3f} tok/s")
    print(f"{'Component':27} {'E2E ms/tok':>12} {'E2E %':>8} {'Decode ms/tok':>15} {'Decode %':>10}")
    for key in COMPONENTS:
        e, d = (run[phase]["components"][key] for phase in ("end_to_end", "decode"))
        print(f"{key:27} {e['ms_per_token']:12.4f} {e['pct_of_total']:8.2f} "
              f"{d['ms_per_token']:15.4f} {d['pct_of_total']:10.2f}")
    print(f"adjacent_dup_rate={run['adjacent_dup_rate']:.4f}  distinct_2={run['distinct_2']:.4f}  "
          f"top1_repeat_ratio={run['top1_repeat_ratio']:.4f}  hit_rate={run['hit_rate']:.2%}\n"
          f"PyTorch peak allocated {run['max_memory_allocated_bytes'] / MIB:.1f} MiB  "
          f"device used (sampled max) {run['max_sampled_device_used_bytes'] / MIB:.1f} MiB")
    for key in ("python_runs", "english_dns"):
        sample = run["samples"][key]
        print(f"\n[{key}] {sample['prompt']}\n{sample['text']}", flush=True)


def benchmark():
    start = perf_counter()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires CUDA with BF16 support")
    device = torch.device("cuda", torch.cuda.current_device())
    gpu = torch.cuda.get_device_name(device)
    if "RTX 3080 TI" not in gpu.upper():
        raise RuntimeError(f"Expected RTX 3080 Ti, got {gpu}")
    volume = verify_nvme_volume(PACKED, require_nvme=True)
    if (volume["drive"] != "C:" or PACKED != Path(r"C:\Users\kunho\TravAI_NVMe\olmoe_int4_packed.bin")
            or PACKED.stat().st_size != PACKED_BYTES or not DIRECT_FLAGS & FILE_FLAG_NO_BUFFERING):
        raise RuntimeError(f"Invalid Phase 16 direct NVMe source: {volume}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    torch.manual_seed(SEED)
    print(f"Loading dense OLMoE weights and {CHECKPOINT.name} on {gpu}", flush=True)
    backbone, tokenizer, version = load_backbone(device)
    prompts = {}
    for key, text in PROMPTS.items():
        chat = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                             add_generation_prompt=True)
        prompts[key] = torch.tensor([tokenizer.encode(chat, add_special_tokens=False)], device=device)
    report = dict(
        backbone=str(MODEL), checkpoint=str(CHECKPOINT), seed=SEED, gpu=gpu,
        diffusion_weights="Phase 17 adapters with initial Phase 18/19 mask and offsets",
        torch=str(torch.__version__), transformers=version, nvme_volume=volume,
        packed_path=str(PACKED), direct_flags=DIRECT_FLAGS, file_flag_no_buffering=True,
        capacity=CAPACITY, cache_mib=CAPACITY * ROW_BYTES / MIB, qd=8, ram_expert_mirror=False,
        tokens_per_prompt=TOKENS, prompt_order=list(prompts), runs={},
        protocol=[
            "One untimed synthetic prefill and decode step per condition, then a fresh LRU per model "
            "and fresh logical KV per prompt. Greedy fixed budget including EOS.",
            "Phase 17 R2 adapters shared across R2 runs. Phase 18/19 decode_block uses the seeded "
            "initial mask and offsets. No trained diffusion or Sleep state is stored in this checkpoint.",
            "TTFT includes first greedy selection or first clean block. Decode excludes prompt prefill "
            "and counts 47 AR or 48 diffusion tokens per prompt. Post-TTFT excludes the first output unit.",
            "End-to-end uses 288 output tokens. Prefill uses input tokens. Timings exclude tokenization, "
            "input placement, report processing and text decoding.",
            "NVMe is blocking wall time for batches of unbuffered ReadFile calls including dispatch. "
            "Concurrent reads count once. Device firmware caching is unobservable.",
            "Router wall time runs from drained MLP entry through CPU route sync and LRU lookup. "
            "H2D, INT4 expansion, expert products and ordered combine use same-stream CUDA events.",
            "Other is synchronized wall time less the five measured components. It includes attention, "
            "KV, norms, RoPE, LM head, slot gathers, diffusion decisions, Python and profiling overhead.",
            "Quality pools counts within prompts only. Distinct bigrams and most frequent IDs are "
            "computed separately per prompt, matching Phase 18/19.",
            "mem_get_info total minus free is device-wide including context and other users. "
            "Samples before generation and after each request are outside timed intervals.",
        ],
    )
    with ProfilePool(device) as pool, ExitStack() as hooks:
        if (pool.slots.nbytes != 990 * MIB or pool.volume != volume or pool.store.rows
                or not pool.host.is_pinned() or pool.host.nbytes != 8 * ROW_BYTES):
            raise RuntimeError("Unexpected direct pool geometry, staging or backend")
        net = RecurrentOLMoE(backbone, pool)
        if not load_adapters(net, CHECKPOINT, MODEL):
            raise RuntimeError("Missing Phase 17 adapters")
        model = R2D(net).eval().requires_grad_(False)
        for layer in backbone.model.layers:
            hooks.callback(layer.mlp.register_forward_pre_hook(pool.before_mlp).remove)
        for name, second, block in CONDITIONS:
            print(f"Profiling {name} ...", flush=True)
            warm_up(model, second, block)
            run = evaluate(model, tokenizer, prompts, second, block)
            report["runs"][name] = run
            print_run(name, run)
    report["elapsed_seconds"] = perf_counter() - start
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Saved {REPORT} in {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    benchmark()
