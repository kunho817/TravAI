"""Train TravAI-OLMoE-R2 and compare three ablations. --self-test needs only CPU PyTorch."""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from travai.nvme_direct import (
    DirectNVMeExpertPool, MIB, PACKED, PACKED_BYTES, ROW_BYTES, prepare_packed, verify_nvme_volume,
)
from travai.recurrent_olmoe import LogicalLayerKVCache, RecurrentOLMoE

CHECKPOINT = ROOT / "data/checkpoints/olmoe_r2_adapters.pt"
REPORT = ROOT / "results/phase17_recurrent_olmoe_report.json"
CAPACITY = 320
VRAM_LIMIT = 10_000_000_000
SEED = 1701
CONDITIONS = (
    ("0_Base_Pretrained_R1", False, False),
    ("1_Recurrent_OLMoE_R2_Loop2_OFF", False, True),
    ("2_Recurrent_OLMoE_R2_Loop2_ON", True, True),
)
PROMPTS = {
    "python": "Write a short Python function that merges two sorted lists. Return only Python code.",
    "english": "Explain in plain English why a database index can speed up reads but slow down writes.",
}
TECHNICAL = (
    "Why use a generator in Python? Yielding one record at a time bounds memory even for large files.",
    "How does a hash table resolve collisions? Separate chaining stores multiple entries in each bucket.",
    "When is a transaction durable? Its committed changes survive a restart, usually through a log on disk.",
    "Why scale attention scores? Dividing by the square root of head width keeps softmax inputs well scaled.",
    "How does a queue implement backpressure? A bounded queue makes producers wait when consumers fall behind.",
    "What does a TCP acknowledgement mean? It identifies the next byte the receiver expects in the stream.",
    "Why use a validation split? It estimates how a model performs on examples excluded from optimization.",
    "What is a race condition? The result depends on the order in which concurrent operations execute.",
    "How can a profiler reveal a bottleneck? Compare time spent waiting for data with time spent computing.",
    "Why clip gradients? Bounding the update norm can stabilize training after a batch with unusually high loss.",
    "How does binary search work? Compare the target to the middle element and discard half the sorted range.",
    "What is a cache miss? The requested item must be fetched from a slower level of the memory hierarchy.",
)
HELD_OUT = (
    "A compiler can remove an unused expression when it knows that evaluating it has no observable side effects.",
    "A filesystem uses metadata to record the length of a file and the locations of its data blocks on disk.",
)


def corpus(tokenizer, steps, length):
    """Split by source file before chunking. Never score across document boundaries."""
    rng = random.Random(SEED)
    held_files = {"memory_router.py", "async_prefetch.py"}
    code, validation = [], []
    for path in sorted((ROOT / "travai").glob("*.py")):
        ids = tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False)
        chunks = [ids[i:i + length + 1] for i in range(0, len(ids) - length, length + 1)]
        if path.name in held_files:
            validation.extend(rng.sample(chunks, min(4, len(chunks))))
        else:
            code.extend(chunks)
    if not code or not validation:
        raise ValueError("Need both training and held-out Python chunks")
    rng.shuffle(code)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)[:length + 1]

    validation.extend(map(encode, HELD_OUT))
    technical = list(map(encode, TECHNICAL))
    train = [technical[(i // 5) % len(technical)] if i % 5 == 4 else code[i % len(code)]
             for i in range(steps)]
    return train, validation, sorted(held_files)


def begin_measurement(net):
    # begin_session alone preserves LRU residency across sessions in Phase 16.
    from travai.fast_olmoe import SlotCache

    pool = net.pool
    pool.flush()
    pool.cache = SlotCache(pool.capacity, "lru")
    pool.begin_session("phase17")
    net.reset_metrics()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(pool.device)
    return perf_counter()


def finish_measurement(net, start, tokens):
    pool = net.pool
    pool.flush()
    elapsed = perf_counter() - start
    hits, misses = pool.cache.hits, pool.cache.misses
    # Phase 16 pool.metrics() enforces its own 4 GB inference-only ceiling.
    peak = torch.cuda.max_memory_allocated(pool.device)
    reserved = torch.cuda.max_memory_reserved(pool.device)
    if max(peak, reserved) > VRAM_LIMIT:
        raise RuntimeError("Phase 17 exceeded the 10 GB PyTorch allocator budget")
    if pool.store.rows or pool.physical_nvme_bytes_read != misses * ROW_BYTES:
        raise RuntimeError("RAM expert rows retained or direct byte count inconsistent with misses")
    return dict(tokens=tokens, seconds=elapsed, tok_s=tokens / elapsed,
                physical_nvme_bytes_read=pool.physical_nvme_bytes_read,
                physical_nvme_mib_per_tok=pool.physical_nvme_bytes_read / MIB / tokens,
                hits=hits, misses=misses, hit_rate=hits / max(1, hits + misses),
                nvme_read_ms=pool.nvme_read_ms, h2d_ms=pool.h2d_ms,
                peak_vram_mb=peak / MIB, peak_reserved_mib=reserved / MIB,
                r1_r2_expert_overlap=net.r1_r2_overlap_rate, gate_rms_magnitude=net.gate_rms_magnitude)


def objective(net, row):
    x, target = row[:, :-1], row[:, 1:].reshape(-1)
    with torch.no_grad():
        teacher = net(x, use_second_loop=False, lora_enabled=False).logits.flatten(0, 1)
        probs = teacher.float().softmax(-1)
    student = net(x, use_second_loop=True)
    log_probs = student.logits.flatten(0, 1).float().log_softmax(-1)
    ce = F.nll_loss(log_probs, target)
    kl = F.kl_div(log_probs, probs, reduction="batchmean")
    # Stop rewarding larger gates once a small residual is active.
    encouragement = F.relu(0.05 - student.gate_rms_magnitude)
    return 0.35 * ce + 0.65 * kl + 0.05 * encouragement, ce.detach(), kl.detach()


def train(net, rows, accumulation, lr):
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    if hasattr(net.model, "set_use_kernels"):
        net.model.set_use_kernels = lambda *a, **k: None
    net.train()
    # Keep the frozen backbone deterministic for both sides of the KL term.
    # The adapters have no dropout and still participate in autograd.
    net.model.eval()
    start = begin_measurement(net)
    history = []
    tokens = 0
    backward_bytes = 0
    for offset in range(0, len(rows), accumulation):
        batch = rows[offset:offset + accumulation]
        optimizer.zero_grad(set_to_none=True)
        totals = []
        for ids in batch:
            row = torch.tensor([ids], device=net.pool.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, ce, kl = objective(net, row)
            before_backward = net.pool.physical_nvme_bytes_read
            (loss / len(batch)).backward()
            backward_bytes += net.pool.physical_nvme_bytes_read - before_backward
            totals.append(torch.stack((loss.detach(), ce, kl)))
            tokens += len(ids) - 1
        norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_mean, ce_mean, kl_mean = torch.stack(totals).mean(0).tolist()
        step = offset + len(batch)
        history.append(dict(microstep=step, loss=loss_mean, ce=ce_mean, kl=kl_mean, grad_norm=norm.item()))
        if step % 10 == 0 or step == len(rows):
            print(f"{step}/{len(rows)}  CE {ce_mean:.4f}  KL {kl_mean:.4f}"
                  f"  gate RMS {net.gate_rms_magnitude:.5f}  {perf_counter() - start:.1f}s", flush=True)
    optimizer.zero_grad(set_to_none=True)
    metrics = finish_measurement(net, start, tokens)
    metrics.update(microsteps=len(rows), optimizer_steps=len(history), accumulation=accumulation, lr=lr,
                   backward_nvme_bytes_read=backward_bytes,
                   forward_nvme_bytes_read=metrics["physical_nvme_bytes_read"] - backward_bytes,
                   trainable_params=sum(p.numel() for p in params), history=history)
    net.eval()
    return metrics


@torch.no_grad()
def evaluate(net, tokenizer, validation, prompts, budget, second, lora):
    kwargs = dict(use_second_loop=second, lora_enabled=lora)
    net.eval()
    start = begin_measurement(net)
    nll, tokens = 0.0, 0
    for ids in validation:
        row = torch.tensor([ids], device=net.pool.device)
        logits = net(row[:, :-1], **kwargs).logits[0].float()
        nll += F.cross_entropy(logits, row[0, 1:], reduction="sum").item()
        tokens += len(ids) - 1
    val = finish_measurement(net, start, tokens)
    del logits
    start = begin_measurement(net)
    continuations = {}
    for name, prompt in prompts.items():
        ids = torch.tensor([prompt], device=net.pool.device)
        cache = LogicalLayerKVCache()
        result = []
        for _ in range(budget):
            out = net(ids, past_key_values=cache, use_cache=True, logits_to_keep=1, **kwargs)
            ids = out.logits[:, -1].argmax(-1, keepdim=True)
            result.append(ids.item())
        if cache.get_seq_length() != len(prompt) + budget - 1:
            raise RuntimeError("KV history does not cover the decoded prefix")
        continuations[name] = result
        del out, cache
    metrics = finish_measurement(net, start, budget * len(prompts))
    rows = list(continuations.values())
    return dict(**metrics, **kwargs, effective_layers=24 if second else 16,
                validation=val, validation_ppl=math.exp(nll / tokens),
                distinct_2=fmean(len(set(zip(r, r[1:]))) / (len(r) - 1) for r in rows),
                top1_repeat_ratio=fmean(max(Counter(r).values()) / len(r) for r in rows),
                samples={k: dict(prompt=PROMPTS[k], ids=v, text=tokenizer.decode(v, skip_special_tokens=True))
                         for k, v in continuations.items()})


def benchmark(args):
    from experiments.run_phase12_pretrained_moe import MODEL
    from experiments.run_phase12b_int4_async import load

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The full experiment requires BF16 CUDA")
    volume = verify_nvme_volume(PACKED, require_nvme=True)
    if volume["drive"] != "C:" or PACKED.stat().st_size != PACKED_BYTES:
        raise RuntimeError(f"Expected the existing Phase 16 INT4 checkpoint on C: at {PACKED}")
    torch.manual_seed(SEED)
    device = torch.device("cuda", torch.cuda.current_device())
    limit = min(1.0, VRAM_LIMIT / torch.cuda.get_device_properties(device).total_memory)
    torch.cuda.set_per_process_memory_fraction(limit, device)
    print(f"Loading {MODEL} and checking packed expert samples", flush=True)
    model, bf16, tokenizer, _, version, diff = load()
    prepare_packed(bf16, device, PACKED)
    if bf16.rows or bf16.slots is not None or bf16.ring is not None:
        raise RuntimeError("CPU expert storage retained")
    del bf16
    gc.collect()
    torch.cuda.empty_cache()
    model.to(device)
    rows, validation, held_files = corpus(tokenizer, args.steps, args.length)
    prompts = {}
    for name, text in PROMPTS.items():
        chat = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                             add_generation_prompt=True)
        prompts[name] = tokenizer.encode(chat, add_special_tokens=False)
    report = dict(model="TravAI-OLMoE-R2", backbone=str(MODEL), torch=str(torch.__version__),
                  transformers=version, gpu=torch.cuda.get_device_name(device), seed=SEED,
                  packed_path=str(PACKED), nvme_volume=volume, capacity=CAPACITY,
                  cache_mib=CAPACITY * ROW_BYTES / MIB, vram_limit_bytes=VRAM_LIMIT,
                  checkpoint=str(CHECKPOINT), first_block_cpu_max_diff=diff, held_out_files=held_files,
                  max_chunk_length=args.length, objective="0.35 CE + 0.65 KL(teacher || student) + 0.05 relu(0.05 - gate RMS)",
                  protocol=[
                      "Each measurement starts cold. Training counts target tokens and includes R1 teacher and backward I/O.",
                      "Each run measures greedy generation including prefill with a fixed budget including EOS.",
                      "Validation separately reports token-weighted perplexity on held-out Python and technical prose.",
                      "Overlap counts distinct second-pass demands also routed in the first pass of that layer and chunk.",
                      "Peak VRAM and reserved memory are PyTorch allocator values in MiB.",
                  ], runs={})
    with DirectNVMeExpertPool(PACKED, device, capacity=CAPACITY, qd=8) as pool:
        if pool.slots.nbytes > 990 * MIB:
            raise RuntimeError("Expert slots exceed 990 MiB")
        net = RecurrentOLMoE(model, pool)
        report["training"] = train(net, rows, args.accumulation, args.lr)
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=report["model"], backbone=str(MODEL), rank=16, alpha=32,
                        adapters=net.adapter_state_dict()), CHECKPOINT)
        for name, second, lora in CONDITIONS:
            run = evaluate(net, tokenizer, validation, prompts, args.tokens, second, lora)
            report["runs"][name] = run
            print(f"{name}  PPL {run['validation_ppl']:.3f}  {run['tok_s']:.2f} tok/s"
                  f"  overlap {run['r1_r2_expert_overlap']:.2%}", flush=True)
    base, off, on = [r["validation_ppl"] for r in report["runs"].values()]
    report.update(r2_minus_base_ppl=on - base, r2_minus_trained_r1_ppl=on - off)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Saved {CHECKPOINT} and {REPORT}")


def self_test():
    """Use the real pool forward and packed math, replacing only CUDA and disk I/O."""
    from types import SimpleNamespace

    from travai.fast_olmoe import SlotCache, _combine, _Experts, _project
    from travai.int4_expert_store import Int4ExpertStore, quantize_int4
    from travai.recurrent_olmoe import LOGICAL_LAYERS

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    width, experts, vocab = 128, 4, 71

    class TinyPool(DirectNVMeExpertPool):
        def __init__(self):
            self.device = torch.device("cpu")
            self.store = Int4ExpertStore(width, width, experts)
            self.store.count = 16 * experts
            self.capacity = experts
            self.cache = SlotCache(experts, "lru")
            self.slots = torch.empty(experts, self.store.row_bytes, dtype=torch.uint8)
            self._torch, self._project, self._combine = torch, _project, _combine
            self._ready, self._failed, self.trace = True, False, None
            self.calls = []

        def _check_stream(self):
            pass

        def _load(self, keys, slots):
            # Regenerate only demanded synthetic rows, including after eviction.
            for key, slot in zip(keys, slots, strict=True):
                rng = torch.Generator().manual_seed(key)
                q, s = quantize_int4(torch.randn(1, 3 * width**2, generator=rng) * 0.025)
                self.slots[slot].copy_(torch.cat((q, s.view(torch.uint8)), 1)[0])

        def forward(self, layer, x, ids, weights):
            self.calls.append(layer)
            return super().forward(layer, x, ids, weights)

    pool = TinyPool()

    class Block(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.gate = nn.Linear(width, experts, bias=False)
            self.experts = _Experts(pool, i)

        def forward(self, h):
            x = h.flatten(0, 1)
            weights, ids = self.gate(x).softmax(-1).topk(2)
            return self.experts(x, ids, weights).view_as(h)

    class Layer(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i
            self.self_attn = nn.Module()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self.self_attn, name, nn.Linear(width, width, bias=False))
            self.mlp = Block(i)

        def forward(self, h, attention_mask, position_embeddings, cache=None, **kwargs):
            a = self.self_attn
            x = F.layer_norm(h, (width,)) + position_embeddings
            q, k, v = (proj(x)[:, None] for proj in (a.q_proj, a.k_proj, a.v_proj))
            if cache is not None:
                k, v = cache.update(k, v, self.i, kwargs=kwargs)
            scores = (q @ k.transpose(-1, -2)) / width**0.5 + attention_mask
            h = h + a.o_proj((scores.softmax(-1) @ v)[:, 0])
            return h + self.mlp(F.layer_norm(h, (width,)))

    model = nn.Module()
    model.config = SimpleNamespace(hidden_size=width, intermediate_size=width,
                                   num_experts=experts, hidden_act="silu")
    model.model = core = nn.Module()
    core.layers = nn.ModuleList([Layer(i) for i in range(16)])
    core.embed_tokens = nn.Embedding(vocab, width)
    core.rotary_emb = lambda h, pos: pos[..., None].float() * 0.01
    core.norm = nn.LayerNorm(width)
    model.lm_head = nn.Linear(width, vocab, bias=False)
    ids = torch.randint(vocab, (2, 7))
    with torch.no_grad():
        h = core.embed_tokens(ids)
        pos = core.rotary_emb(h, torch.arange(ids.size(1))[None])
        mask = torch.full((ids.size(1), ids.size(1)), -torch.inf).triu(1)
        for layer in core.layers:
            h = layer(h, mask, pos)
            proxy = nn.Module()
            proxy.layout, proxy.block = "fused", layer.mlp
            layer.mlp = proxy
        reference = model.lm_head(core.norm(h))
    net = RecurrentOLMoE(model, pool)
    with torch.no_grad():
        off = net(ids, use_second_loop=False).logits
        assert torch.equal(off, reference)
        pool.calls.clear()
        full = net(ids).logits
        assert pool.calls == [i for i, _ in LOGICAL_LAYERS] and len(pool.calls) == 24
        assert not torch.equal(full, off) and 0 < net.r1_r2_overlap_rate <= 1
        cache = LogicalLayerKVCache()
        parts = [net(chunk, past_key_values=cache).logits for chunk in ids.split([3, 1, 3], 1)]
        assert set(cache.entries) == set(LOGICAL_LAYERS)
        assert all(cache.get_seq_length(i) == 7 for i in range(24))
        diff = (torch.cat(parts, 1) - full).abs().max().item()
        cache.crop(4)
        replay = net(ids[:, 4:], past_key_values=cache).logits
        diff = max(diff, (replay - full[:, 4:]).abs().max().item())
        assert diff < 1e-4, diff
        cache.crop(-1)
        try:
            net(ids[:, -1:], past_key_values=cache, use_second_loop=False)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted a KV mode switch")
        pool._failed = True
        try:
            net(ids[:, -1:], past_key_values=cache)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected a pool failure")
        pool._failed = False
        assert all(cache.get_seq_length(i) == 6 for i in range(24))
        cache.crop(0)
        assert torch.equal(net(ids, use_second_loop=False, past_key_values=cache).logits, reference)
        assert len(cache.entries) == 16

    # Compare checkpoint replay after eviction against ordinary autograd.
    dispatch = net._dispatch
    x = torch.randn(3, width, requires_grad=True)
    weights = torch.rand(3, 2, requires_grad=True)
    routes = torch.tensor([[2, 0], [1, 2], [3, 1]])
    direct = pool.forward(0, x, routes, weights)
    expected = torch.autograd.grad(direct.sum(), (x, weights))
    paged = dispatch.forward(0, x, routes, weights)
    with torch.no_grad():
        pool.forward(15, x, routes, weights)
    misses = pool.cache.misses
    actual = torch.autograd.grad(paged.sum(), (x, weights))
    assert pool.cache.misses == misses + experts
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    if hasattr(net.model, "set_use_kernels"):
        net.model.set_use_kernels = lambda *a, **k: None
    net.train()
    loss, _, _ = objective(net, ids)
    loss.backward()
    trainable = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    assert all(p.grad is not None and p.grad.isfinite().all() for _, p in trainable)
    assert all(p.grad.abs().sum() > 0 for n, p in trainable if not n.endswith(".A"))
    assert all(g.loop_emb.grad.abs().sum(1).min() > 0 for g in net.gates.values())
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    assert set(net.adapter_state_dict()) == {n for n, _ in trainable}
    with torch.no_grad():
        for adapter in net._adapters:
            adapter.B.normal_(std=0.001)
        assert torch.equal(net(ids, use_second_loop=False, lora_enabled=False).logits, reference)
        assert not torch.equal(net(ids, use_second_loop=False).logits, reference)
    print(f"CPU self-test passed  R1 exact  KV max_diff={diff:.3g}  24 logical layers"
          "  eviction gradients exact  gate, both embeddings and LoRA gradients OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Synthetic CPU checks only")
    parser.add_argument("--steps", type=int, default=120, help="Number of forward/backward microsteps")
    parser.add_argument("--accumulation", type=int, default=2, help="Microsteps per optimizer update")
    parser.add_argument("--length", type=int, default=48, help="Maximum next-token targets per chunk")
    parser.add_argument("--tokens", type=int, default=48, help="Greedy continuation length per prompt")
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif (min(args.steps, args.accumulation, args.length) < 1 or args.tokens < 2
          or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Positive training arguments and at least two generation tokens required")
    else:
        benchmark(args)
