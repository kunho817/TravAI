"""Run the frozen OLMoE benchmark, or use --self-test for CPU-only checks."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from travai.pretrained_moe import GreedyDecoder, TieredPretrainedExpertStore, extract_experts

MODEL = ROOT / "data/hf_models/OLMoE-1B-7B-0125-Instruct"
PACKED = ROOT / "data/experts/olmoe_packed.bin"
REPORT = ROOT / "results/phase12_pretrained_moe_report.json"
MIB = 1024**2
TOKENS = 48
SLEEP = "travai_sleep_persistent"
SESSIONS = {
    "S1": ("python", [
        """Fix the CUDA device bug in this PyTorch function. Return the full corrected function only.
def mix_experts(x, indices, weights):
    out = torch.zeros(x.shape)
    out.index_add_(0, indices, x * weights[:, None])
    return out""",
        """Rewrite this helper to use pinned CPU memory and nonblocking copies. Keep the name and signature. Output only Python.
def stage_expert(weights, device):
    staging = torch.empty_like(weights, device='cpu')
    staging.copy_(weights)
    return staging.to(device)""",
        """Complete the missing LRU update on hit. Return the whole Python function using OrderedDict.
def lookup_expert(cache, key, loader, capacity):
    if key in cache:
        # refresh key here
        return cache[key]
    if len(cache) >= capacity:
        cache.popitem(last=False)
    cache[key] = loader(key)
    return cache[key]""",
        """This top-k router underflows in half precision. Rewrite it with float32 softmax and cast the scores back. Return code only.
def route_tokens(hidden_states, gate, k):
    logits = gate(hidden_states)
    scores = torch.softmax(logits, dim=-1)
    return torch.topk(scores, k, dim=-1)""",
    ]),
    "S2": ("systems", [
        "Why might a GPU with enough FLOPs for sparse inference still spend most of its time waiting for PCIe transfers? Give a concrete example.",
        "How do pinned host buffers enable asynchronous DMA, and when can a CPU thread safely refill one after a CUDA copy?",
        "Compare the memory costs of grouped-query attention and multi-head attention in the KV cache of an autoregressive decoder.",
        "A CUDA profiler shows many small kernels and idle gaps during single-token inference. How would you distinguish CPU launch overhead from HBM bandwidth limits?",
    ]),
    "S3": ("general", [
        "Why does the Moon show almost the same face to Earth? Explain the physics to a high school student.",
        "Two trains leave cities 300 km apart at the same time and approach each other at 80 and 70 km/h. Explain when they meet.",
        "What changed in European book production after the spread of movable type? Give two concrete effects on readers.",
        "A gardener has clay soil that stays wet for days after rain. Explain two practical ways to improve drainage and why they help.",
    ]),
    "S4": ("python", [
        """Fix this PyTorch attention helper so softmax operates over keys. Preserve the function name and rewrite the whole function without commentary.
def attention(query, key, value):
    scores = query @ key.transpose(-2, -1)
    probs = torch.softmax(scores, dim=-2)
    return probs @ value""",
        """Add torch.inference_mode as a decorator. Repeat the entire Python function with no other edits.
def decode_step(model, input_ids, past_key_values):
    outputs = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)
    return outputs.logits[:, -1].argmax(-1), outputs.past_key_values""",
        """Fix the reversed eviction direction in this OrderedDict LRU cache. Return only the full corrected Python function.
def insert_expert(cache, key, tensor, capacity):
    cache[key] = tensor
    cache.move_to_end(key)
    if len(cache) > capacity:
        cache.popitem(last=True)""",
        """This PyTorch function accidentally concatenates on the batch axis. Both input tensors have layout [batch, heads, seq, dim]. Return the fixed function only.
def append_keys(cached_keys, new_keys):
    if cached_keys is None:
        return new_keys
    return torch.cat([cached_keys, new_keys], dim=0)""",
    ]),
}


def summarize(sessions):
    """Recompute ratios and latency percentiles from raw observations."""
    requests = [q for s in sessions for q in s["requests"]]
    itl = sorted(t for q in requests for t in q["itl_ms"])
    tokens = sum(len(q["ids"]) for q in requests)
    wake_ms = sum(s["wake_ms"] for s in sessions)
    sleep_ms = sum(s["sleep_ms"] for s in sessions)
    hits = sum(s["hits"] for s in sessions)
    misses = sum(s["misses"] for s in sessions)
    accesses = hits + misses
    io = Counter()
    for s in sessions:
        io.update(s["wake_io"])
        io.update(s["sleep_io"])
    proposed = sum(q["proposed"] for q in requests)
    accepted = sum(q["accepted"] for q in requests)
    return dict(
        tokens=tokens, hits=hits, misses=misses, hit_rate=hits / accesses,
        p_reuse_lt_c=sum(s["reuse_lt_c"] for s in sessions) / accesses,
        h2d_mib_per_tok=io["h2d_bytes"] / MIB / tokens,
        nvme_mib_per_tok=io["nvme_bytes"] / MIB / tokens,
        h2d_ms=io["h2d_ms"], nvme_ms=io["nvme_ms"],
        warm_loads=sum(s["sleep_io"]["loads"] for s in sessions),
        tok_s=tokens * 1000 / wake_ms, effective_tok_s=tokens * 1000 / (wake_ms + sleep_ms),
        ttft_ms=sum(q["ttft_ms"] for q in requests) / len(requests),
        itl_p95_ms=itl[math.ceil(0.95 * len(itl)) - 1] if itl else None,
        peak_vram_mb=max(s["peak_vram_mb"] for s in sessions),
        wake_ms=wake_ms, sleep_ms=sleep_ms, total_cost_ms=wake_ms + sleep_ms,
        proposed=proposed, accepted=accepted, acceptance_rate=accepted / proposed if proposed else None,
        greedy_parity=all(q["greedy_parity"] for q in requests),
    )


def print_row(label, m, cumulative_ms):
    rate = m["acceptance_rate"]
    acceptance = f"{rate:6.1%}" if rate is not None else "     -"
    print(f"{label:5} {m['tokens']:4} {m['hit_rate']:6.1%} {m['p_reuse_lt_c']:6.1%} "
          f"{m['h2d_mib_per_tok']:7.1f} {m['nvme_mib_per_tok']:7.1f} "
          f"{m['tok_s']:6.2f} {m['ttft_ms']:7.1f} {m['itl_p95_ms']:7.1f} "
          f"{m['peak_vram_mb']:6.0f} {m['sleep_ms']:8.1f} {m['total_cost_ms']:10.1f} "
          f"{cumulative_ms:10.1f} {acceptance} {'yes' if m['greedy_parity'] else 'FAIL'}", flush=True)


def run_track(track, store, decoder, tokenizer, inputs, baseline, capacity, policy, names,
              k=0, history=()):
    store.configure(capacity, policy, decoder.device)
    method = f"PromptLookup K={k}" if k else "AR"
    print(f"\nTrack {track}  {store.tier}  c={capacity}/{store.count}  {policy}  {method}")
    print("       tok    hit  reuse H2D/tok SSD/tok  tok/s    TTFT ITL-p95   VRAM    sleep   total ms "
          " cum. ms   accept AR match")
    sessions = []
    for name in names:
        domain, prompts = SESSIONS[name]
        torch.cuda.reset_peak_memory_stats(decoder.device)
        store.begin_session(domain, history if not sessions else ())
        start = perf_counter()
        outputs = [decoder.generate(ids, TOKENS, k) for ids in inputs[name]]
        store.flush()
        wake_ms = (perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(decoder.device) / MIB
        if store.wake_io.loads != store.misses or (policy == "lru" and store.hits != store.reuse_lt_c):
            raise RuntimeError("Inconsistent cache counters")
        for io in (store.sleep_io, store.wake_io):
            size = io.loads * store.row_bytes
            if io.h2d_bytes != size or io.nvme_bytes != (size if store.file else 0):
                raise RuntimeError("Inconsistent expert transfer counters")
        requests = []
        for i, output in enumerate(outputs):
            reference = (name, i)
            if not k:
                baseline.setdefault(reference, output.ids)
                if track == "C":
                    baseline["C", name, i] = output.ids
            expected = baseline["C", name, i] if k else baseline[reference]
            mismatch = next((j for j, (a, b) in enumerate(zip(output.ids, expected)) if a != b), None)
            requests.append(dict(**asdict(output), prompt=prompts[i], prompt_tokens=len(inputs[name][i]),
                                 text=tokenizer.decode(output.ids, skip_special_tokens=True),
                                 greedy_parity=output.ids == expected, first_mismatch=mismatch))
        session = dict(name=name, domain=domain, requests=requests, hits=store.hits, misses=store.misses,
                       reuse_lt_c=store.reuse_lt_c, wake_io=asdict(store.wake_io),
                       sleep_io=asdict(store.sleep_io), sleep_ms=store.sleep_ms, wake_ms=wake_ms,
                       peak_vram_mb=peak, access_counts=dict(store.trace))
        sessions.append(session)
        session["metrics"] = summarize([session])
        session["cumulative"] = summarize(sessions)
        print_row(name, session["metrics"], session["cumulative"]["total_cost_ms"])
    total = summarize(sessions)
    print_row("ALL", total, total["total_cost_ms"])
    store.release_cache()
    return dict(track=track, tier=store.tier, capacity=capacity, policy=policy, decoder=method,
                sessions=sessions, total=total)


@torch.no_grad()
def check_and_extract(model):
    """Run a small native BF16 reference before the original experts are freed."""
    model.eval()
    layer = model.model.layers[0]
    probe = torch.randn(1, 3, model.config.hidden_size, dtype=torch.bfloat16,
                        generator=torch.Generator().manual_seed(12))

    def output():
        y = layer.mlp(probe)
        return y[0] if isinstance(y, tuple) else y

    expected = output()
    store = extract_experts(model)
    store.configure(2, "lru", "cpu")
    diff = (expected.float() - output().float()).abs().max().item()
    store.release_cache()
    if not diff < 1e-3:
        raise RuntimeError(f"First block BF16 parity failed: max_diff={diff}")
    print(f"First block BF16 CPU max_diff={diff}")
    return store, diff


def benchmark():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 12 needs CUDA with BF16 support. Use --self-test for CPU checks.")
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda", torch.cuda.current_device())
    limit = int(8.5 * 1024**3)
    available = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(limit / available, 1.0), device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    inputs = {}
    for name, (_, prompts) in SESSIONS.items():
        chats = [tokenizer.apply_chat_template([dict(role="user", content=text)],
                                               tokenize=False, add_generation_prompt=True) for text in prompts]
        inputs[name] = [tokenizer.encode(chat, add_special_tokens=False) for chat in chats]
    print("Loading frozen OLMoE on CPU", flush=True)
    options = {"experts_implementation": "eager"} if hasattr(
        transformers.PreTrainedModel, "set_experts_implementation") else {}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True,
        attn_implementation="eager", **options,
    )
    store, diff = check_and_extract(model)
    if store.count != 1024 or store.dtype != torch.bfloat16 or store.row_bytes != 12 * MIB:
        raise ValueError("Expected 1,024 BF16 OLMoE experts of 12 MiB each")
    model.to(device)
    decoder = GreedyDecoder(model)
    runs, baseline = [], {}
    report = dict(model=str(MODEL), transformers=transformers.__version__, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(device), expert_count=store.count,
                  first_block_cpu_max_diff=diff,
                  expert_layout=model.model.layers[0].mlp.layout, expert_bytes=store.row_bytes,
                  shared_parameters=sum(p.numel() for p in model.parameters()),
                  tokens_per_prompt=TOKENS, packed_path=str(PACKED), runs=runs,
                  protocol=[
                      "Fixed token budgets include EOS. Sessions retain cache state within each run.",
                      "One access per active expert per layer forward. Reuse excludes prewarming. Cold distance is infinite.",
                      "Wake includes prefill. TTFT is a mean. ITL uses per-token delivery timestamps.",
                      "MiB per token includes Sleep. H2D uses CUDA events. Windows reads bypass the OS file cache.",
                      "PromptLookup cache accesses include rejected drafts. Tokens emitted together have zero intervening ITL.",
                      "VRAM is peak PyTorch allocation in MiB. The allocator is capped at 8.5 GiB.",
                      "Total cost includes Wake and Sleep, excluding model loading, packing and tokenization.",
                      "Track B starts cold. Sleep learns only from the first Track A run's S1-S3 counts.",
                      "Track C compares cold-start RAM LRU runs on S1 then S4. Any token mismatch invalidates parity.",
                  ])

    def run(track, capacity, policy, names, **kwargs):
        result = run_track(track, store, decoder, tokenizer, inputs, baseline,
                           capacity, policy, names, **kwargs)
        runs.append(result)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        if not result["total"]["greedy_parity"]:
            print("WARNING: greedy mismatch. See first_mismatch in the report.", flush=True)
        return result

    try:
        # Exercise library initialization before timing. Discard all warm-up residency.
        store.configure(16, "lru", device)
        decoder.generate(inputs["S1"][0], 2)
        store.release_cache()
        for c in (256, 512):
            for policy in ("lru", "lfu", SLEEP):
                run("A", c, policy, list(SESSIONS))
        for s in runs[0]["sessions"]:
            print(f"\n{s['name']} generated sample\n{s['requests'][0]['text']}")
        history = [(s["domain"], Counter(s["access_counts"])) for s in runs[0]["sessions"][:3]]
        # Finish RAM experiments before releasing the host copy for SSD tests.
        for k in (0, 4):
            run("C", 384, "lru", ["S1", "S4"], k=k)
        print(f"\nPacking {store.count} experts to {PACKED}", flush=True)
        start = perf_counter()
        store.pack_nvme(PACKED, direct=os.name == "nt")
        report["direct_file_io"] = store.direct
        report["pack_ms"] = (perf_counter() - start) * 1000
        for policy in ("lru", SLEEP):
            run("B", 384, policy, ["S4"], history=history)
    finally:
        store.close()
    print(f"\nReport saved to {REPORT}")
    if not all(r["total"]["greedy_parity"] for r in runs):
        raise RuntimeError("Token parity failed. Do not claim a lossless speedup from this run.")


def self_test():
    """Independent tiny reference blocks. No transformers or model files needed."""
    torch.manual_seed(12)
    torch.set_num_threads(1)
    h, d, e = 8, 5, 5

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(h, d, bias=False)
            self.up_proj = nn.Linear(h, d, bias=False)
            self.down_proj = nn.Linear(d, h, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def combine(x, ids, weights, apply):
        result = torch.zeros_like(x)
        for i in range(e):
            rank, token = torch.where(ids.T == i)
            if len(token):
                y = apply(i, x[token]) * weights[token, rank, None]
                result.index_add_(0, token, y)
        return result

    class Fused(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(e, 2 * d, h) * 0.3)
            self.down_proj = nn.Parameter(torch.randn(e, h, d) * 0.3)

        def forward(self, x, ids, weights):
            def expert(i, inputs):
                g, u = F.linear(inputs, self.gate_up_proj[i]).chunk(2, -1)
                return F.linear(F.silu(g) * u, self.down_proj[i])
            return combine(x, ids, weights, expert)

    class Router(nn.Linear):
        def forward(self, x):
            logits = super().forward(x)
            weights, ids = logits.float().softmax(-1).topk(2)
            return logits, weights.to(x.dtype), ids

    class Block(nn.Module):
        def __init__(self, fused):
            super().__init__()
            self.fused = fused
            self.gate = (Router if fused else nn.Linear)(h, e, bias=False)
            self.experts = Fused() if fused else nn.ModuleList([MLP() for _ in range(e)])

        def forward(self, states):
            x = states.reshape(-1, h)
            if self.fused:
                _, weights, ids = self.gate(x)
                return self.experts(x, ids, weights).view_as(states)
            logits = self.gate(x)
            weights, ids = logits.float().softmax(-1).topk(2)
            weights = (weights / weights.sum(-1, keepdim=True)).to(x.dtype)
            y = combine(x, ids, weights, lambda i, t: self.experts[i](t))
            return y.view_as(states), logits

    class Tiny(nn.Module):
        def __init__(self, fused):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=h, intermediate_size=d, num_experts=e)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
            for layer in self.model.layers:
                layer.mlp = Block(fused)

        def forward(self, states):
            outputs = []
            for layer in self.model.layers:
                y = layer.mlp(states)
                if isinstance(y, tuple):
                    y, logits = y
                    outputs.append(logits)
                outputs.append(y)
                states = states + y
            return outputs

    for fused in (False, True):
        for dtype in (torch.float32, torch.bfloat16):
            model = Tiny(fused).to(dtype).eval()
            x = torch.randn(2, 7, h, dtype=dtype)
            expected = [t.detach() for t in model(x)]
            if dtype == torch.bfloat16:
                store, _ = check_and_extract(model)
            else:
                store = extract_experts(model)
            assert sum(p.numel() for p in model.parameters()) == 2 * e * h
            assert all(not p.requires_grad for p in model.parameters())
            rows = torch.stack(store.rows)
            with TemporaryDirectory() as directory:
                try:
                    for tier in ("ram_tiered", "nvme_tiered"):
                        if tier == "nvme_tiered":
                            path = Path(directory) / "experts.bin"
                            store.pack_nvme(path)
                            assert path.stat().st_size == rows.numel() * rows.element_size()
                            assert not store.rows
                        store.configure(2, "lru", "cpu")
                        assert store.tier == tier
                        for _ in range(2):  # wrap the staging ring
                            for i, row in enumerate(rows):
                                gu, down = store.fetch(i)
                                packed = torch.cat([gu.flatten(), down.flatten()])
                                assert torch.equal(packed.view(torch.uint8), row.view(torch.uint8))
                        actual = model(x)
                        diff = max((a - b).abs().max().item() for a, b in zip(actual, expected, strict=True))
                        assert diff < 1e-4 and store.hits == store.reuse_lt_c
                        assert store.wake_io.h2d_bytes == 0
                        assert store.wake_io.nvme_bytes == (store.misses * store.row_bytes if store.file else 0)
                        print(f"{'fused' if fused else 'ModuleList'} {dtype} {tier} max_diff={diff} round_trip=0.0")
                    for policy in ("lru", "lfu", SLEEP):
                        store.configure(2, policy, "cpu")
                        store.begin_session("python")
                        for key in (0, 0, 1, 2, 0):
                            store.fetch(key)
                        assert store.reuse_lt_c == 1 and store.hits == (1 if policy == "lru" else 2)
                        if policy == SLEEP:
                            store.begin_session("systems")
                            assert set(store.resident) == {0, 1}
                            assert store.sleep_io.loads == 1 and not store.trace
                            assert store.sleep_io.nvme_bytes == store.row_bytes
                            for key in (4, 5, 4, 5):
                                store.fetch(key)
                            store.begin_session("python")
                            assert 0 in store.resident and store.hits == store.misses == 0
                finally:
                    store.close()

    with TemporaryDirectory() as directory:
        store = TieredPretrainedExpertStore(32, 32, torch.float32)
        aligned = torch.randn(20, store.width)
        for row in aligned:
            store.append(row)
        try:
            store.pack_nvme(Path(directory) / "direct.bin", direct=os.name == "nt")
            store.configure(3, SLEEP, "cpu")
            store.begin_session("python", [("python", Counter({1: 3, 2: 2, 3: 1}))])
            assert store.sleep_io.loads == 3 and store.wake_io.loads == 0
            for i, row in enumerate(aligned):
                gu, down = store.fetch(i)
                assert torch.equal(torch.cat([gu.flatten(), down.flatten()]), row)
            print(f"Aligned ring round trip passed, direct_file_io={store.direct}")
        finally:
            store.close()

    class Cache:
        def __init__(self):
            self.ids = []

        def crop(self, n):
            assert n < len(self.ids)
            del self.ids[n:]

        def get_seq_length(self):
            return len(self.ids)

    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, past_key_values, use_cache, return_dict, logits_to_keep):
            assert use_cache and return_dict
            predictions = []
            for token in input_ids[0].tolist():
                past_key_values.ids.append(token)
                # A repeated phrase with periodic changes forces partial matches.
                n = len(past_key_values.ids)
                predictions.append((token % 9 + 1) if n % 13 else 6)
            logits = F.one_hot(torch.tensor([predictions[-logits_to_keep:]]), 10).float()
            return SimpleNamespace(logits=logits)

    decoder = GreedyDecoder(ToyLM(), Cache)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    for length in (1, 2, 3, 5, 6, 17, 48):
        ar = decoder.generate(prompt, length)
        spec = decoder.generate(prompt, length, k=4)
        assert len(ar.ids) == length and ar.ids == spec.ids and len(spec.itl_ms) == length - 1
        assert ar.forward_calls == length and spec.forward_calls + spec.accepted == length
    assert spec.rollbacks and 0 < spec.accepted < spec.proposed
    print(f"KV greedy parity 100%, accepted {spec.accepted}/{spec.proposed}, rollbacks {spec.rollbacks}")

    session = dict(requests=[dict(**asdict(spec), greedy_parity=True)], wake_ms=100, sleep_ms=20,
                   hits=3, misses=1, reuse_lt_c=2, peak_vram_mb=12,
                   wake_io=dict(h2d_bytes=12 * MIB, nvme_bytes=12 * MIB),
                   sleep_io=dict(loads=3, h2d_bytes=36 * MIB, nvme_bytes=36 * MIB))
    summary = summarize([session, session])
    assert summary["total_cost_ms"] == 240 and summary["effective_tok_s"] == 400
    assert summary["h2d_mib_per_tok"] == summary["nvme_mib_per_tok"] == 1.0
    assert summary["hit_rate"] == 0.75 and summary["p_reuse_lt_c"] == 0.5
    json.dumps(summary, allow_nan=False)
    print("Cumulative Sleep and transfer accounting passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run small synthetic CPU checks only")
    if parser.parse_args().self_test:
        self_test()
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="backslashreplace")
        benchmark()
