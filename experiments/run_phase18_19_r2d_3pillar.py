"""TravAI-OLMoE-R2D adaptation, gated Sleep and direct NVMe benchmark.

Run with --self-test for synthetic CPU checks only. The default run consumes the
existing Phase 16 packed file and optionally the Phase 17 adapter checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.run_phase17_recurrent_olmoe import CHECKPOINT, PROMPTS, corpus
from travai.fast_olmoe import SlotCache
from travai.nvme_direct import (
    DIRECT_FLAGS, FILE_FLAG_NO_BUFFERING, MIB, PACKED, PACKED_BYTES, ROW_BYTES,
    DirectNVMeExpertPool, prepare_packed, verify_nvme_volume,
)
from travai.recurrent_olmoe import LOGICAL_LAYERS, LogicalLayerKVCache, RecurrentOLMoE

REPORT = ROOT / "results/phase18_19_r2d_3pillar_report.json"
SEED = 1819
CAPACITY = 320
TRAIN_LIMIT, INFER_LIMIT = 10_500_000_000, 4_500_000_000
AR, PRE, POST = "1_PreSleep_AR_R1_NVMe", "2_PreSleep_R2D_B4_NVMe", "3_PostSleep_R2D_B4_NVMe"

# This table defines a synthetic, versioned API contract for this experiment.
# Only the training question and value are seen during Sleep. No prompt includes
# a fact table or retrieved context. Values are intentionally arbitrary.
FACTS = (
    ("Which header tags a shard?", "Name the shard tag HTTP header.", "X-Aster-71"),
    ("What is the replay queue called?", "Give the queue name for replay.", "cedar_483"),
    ("Which port serves snapshots?", "Where does the snapshot service listen?", "41763"),
    ("What is the route for draining a worker?", "Give the worker drain endpoint.", "/fern/92"),
    ("Which enum means retry later?", "Name the deferred retry status.", "AMBER_37"),
    ("What file stores the lease?", "Give the lease filename.", "iris61.lck"),
    ("What is the invalid cursor error?", "Which error denotes a bad cursor?", "CUR_815"),
    ("Which flag seals a batch?", "Give the command option for batch sealing.", "--opal-54"),
    ("What is the quota key?", "Name the configuration field for quota.", "birch_904"),
    ("Which topic carries audit events?", "Where are audit messages published?", "lark.602"),
    ("What is the cache namespace?", "Give the namespace used by the cache.", "mint_728"),
    ("Which codec encodes traces?", "Name the trace serialization codec.", "jade39"),
)


def block_mask(clean, length, block, *, prefix=0, device, dtype):
    """Additive [1,1,Q,K] mask for clean causal rows followed by noisy blocks.

    Training packs x[0:T] and noisy x[1:T+1] into one forward. Noisy block j
    sees clean tokens through j*B and its own noisy peers, never its targets
    on the clean track. At decode time only the external prefix is clean.
    """
    if block not in (2, 4) or length % block or length < block or min(clean, prefix) < 0:
        raise ValueError("Invalid block geometry")
    q = torch.arange(clean + length, device=device)[:, None]
    k = torch.arange(-prefix, clean + length, device=device)[None, :]
    start = (q - clean).div(block, rounding_mode="floor") * block
    visible = torch.where(q < clean, k <= q,
                          ((k < clean) & (k <= start)) |
                          ((k >= clean + start) & (k < clean + start + block)))
    return torch.zeros_like(visible, dtype=dtype).masked_fill_(~visible, torch.finfo(dtype).min)[None, None]


class R2D(nn.Module):
    """Keep Phase 17's actual recurrent forward, logical KV and paged checkpointing."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.adapters = tuple(p for p in net.parameters() if p.requires_grad)
        self.routers = tuple(layer.mlp.gate for layer in net.model.model.layers)
        self.router_dtypes = tuple(g.weight.dtype for g in self.routers)
        if len({id(g.weight) for g in self.routers}) != 16:
            raise ValueError("Expected 16 independent physical routers")
        w = net.model.model.embed_tokens.weight
        # Dedicated mask vector plus slot offsets break all-mask symmetry.
        self.mask_token = nn.Parameter(w[:256].float().mean(0))
        self.offsets = nn.Parameter(torch.randn(4, w.size(1), device=w.device) * 0.002)

    @property
    def device(self):
        return self.mask_token.device

    def masked(self, ids, masked, block, cache=None):
        """Inject a temporary attention layout on the single-owner backbone."""
        core = self.net.model.model
        length = masked.size(1)
        clean = ids.size(1) - length
        prefix = cache.get_seq_length() if cache is not None else 0
        if (clean and (cache is not None or clean != length)) or masked.size(0) != ids.size(0):
            raise ValueError("Expected packed training tracks or one uncached noisy suffix")
        kwargs = {}
        if cache is not None:
            # LogicalLayerKVCache.update concatenates into a new tensor. A
            # shallow fork shares all clean tensors and discards every write.
            fork = LogicalLayerKVCache()
            fork.entries = cache.entries.copy()
            fork.mode = cache.mode
            kwargs["past_key_values"] = fork

        layout = {}

        def embed(module, args, h):
            slots = torch.arange(length, device=h.device) % block
            mask_vectors = (self.mask_token + self.offsets[slots]).to(h.dtype)
            noisy = torch.where(masked[..., None], mask_vectors, h[:, clean:])
            result = torch.cat((h[:, :clean], noisy), 1) if clean else noisy
            layout["attention_mask"] = block_mask(clean, length, block, prefix=prefix,
                                                  device=h.device, dtype=h.dtype)
            if clean:
                # Both tracks use the original absolute RoPE positions.
                pos = torch.arange(clean, device=h.device)
                pos = torch.cat((pos, pos + 1))
                layout.update(position_ids=pos[None], position_embeddings=core.rotary_emb(result, pos[None]))
                if self.net._cache_position:
                    layout["cache_position"] = pos
            return result

        def inject(layer, args, kw):
            kw.update(layout)
            return args, kw

        # _PagedDispatch checkpoints expert lookup and projection, not the
        # attention layers. No temporary hook is needed during backward.
        with ExitStack() as hooks:
            hooks.callback(core.embed_tokens.register_forward_hook(embed).remove)
            for layer in core.layers:
                hooks.callback(layer.register_forward_pre_hook(inject, with_kwargs=True).remove)
            return self.net(ids, **kwargs).logits

    @torch.no_grad()
    def decode_block(self, cache, block):
        """Reveal the most confident half, then the rest, then commit once."""
        prefix = cache.get_seq_length()
        ids = torch.zeros((1, block), device=self.device, dtype=torch.long)
        pending = torch.ones_like(ids, dtype=torch.bool)
        for count in (block // 2, block - block // 2):
            logits = self.masked(ids, pending, block, cache)
            confidence, predictions = logits.float().log_softmax(-1).max(-1)
            chosen = confidence.masked_fill(~pending, -torch.inf).topk(count, dim=-1).indices
            ids.scatter_(1, chosen, predictions.gather(1, chosen))
            pending.scatter_(1, chosen, False)
        self.net(ids, past_key_values=cache, logits_to_keep=1)
        if any(cache.get_seq_length(key) != prefix + block for key in LOGICAL_LAYERS):
            raise RuntimeError("Incomplete clean KV commit")
        return ids


def load_adapters(net, path, backbone):
    if not path.exists():
        return False
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["model"], Path(saved["backbone"]), saved["rank"], saved["alpha"]) != (
            "TravAI-OLMoE-R2", Path(backbone), 16, 32):
        raise ValueError("Phase 17 adapter metadata mismatch")
    expected = {name: p for name, p in net.named_parameters() if p.requires_grad}
    weights = saved["adapters"]
    if expected.keys() != weights.keys():
        raise ValueError("Unexpected or missing Phase 17 adapter keys")
    with torch.no_grad():
        for name, p in expected.items():
            v = weights[name]
            if v.shape != p.shape or not torch.isfinite(v).all():
                raise ValueError(f"Invalid adapter {name}")
            p.copy_(v)
    return True


def missing_union(prob, hot):
    """Soft categorical cold-union surrogate over the penultimate (token) axis."""
    return ((1 - (1 - prob).prod(dim=-2)) * (~hot).to(prob.dtype)).sum(-1)


def routing_loss(calls, hot):
    """Average across logical calls and 4-token blocks. Pad with zero probability."""
    if [i for i, _ in calls] != [i for i, _ in LOGICAL_LAYERS]:
        raise RuntimeError("Missing or reordered router calls")
    logits = torch.stack([x for _, x in calls]).float()
    p = logits.softmax(-1)
    entropy = -(p * logits.log_softmax(-1)).sum(-1) / math.log(p.size(-1))
    # Bounded [0,1] squared hinge, no incentive to flatten healthy routers.
    penalty = F.relu(0.65 - entropy).square().mean()
    padded = F.pad(p, (0, 0, 0, -p.size(1) % 4))
    blocks = padded.reshape(len(calls), -1, 4, p.size(-1))
    targets = torch.stack([hot[i] for i, _ in calls])[:, None]
    return missing_union(blocks, targets).mean(), penalty


class DemandCache(SlotCache):
    """Observe global physical IDs already resolved on CPU, without a second sync."""

    def __init__(self):
        super().__init__(CAPACITY, "lru")
        self.block_keys = set()

    def resolve(self, keys):
        self.block_keys.update(keys)
        return super().resolve(keys)


def budget(device, limit):
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), device)


def begin(net, limit):
    pool = net.pool
    pool.flush()
    gc.collect()
    torch.cuda.empty_cache()
    budget(pool.device, limit)
    torch.cuda.reset_peak_memory_stats(pool.device)
    pool.cache = DemandCache()
    pool.begin_session("phase18_19")
    net.reset_metrics()
    return perf_counter()


def finish(net, start, limit):
    pool = net.pool
    pool.flush()
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(pool.device)
    reserved = torch.cuda.max_memory_reserved(pool.device)
    hits, misses = pool.cache.hits, pool.cache.misses
    if max(peak, reserved) > limit:
        raise RuntimeError(f"Exceeded {limit} byte allocator budget")
    if (pool.store.rows or pool.capacity != CAPACITY or pool.slots.nbytes != 990 * MIB
            or pool.physical_nvme_bytes_read != misses * ROW_BYTES):
        raise RuntimeError("Expert residency, capacity or direct I/O accounting violation")
    return dict(seconds=seconds, peak_vram_mb=peak / MIB, peak_reserved_mib=reserved / MIB,
                hits=hits, misses=misses, hit_rate=hits / max(1, hits + misses),
                physical_nvme_bytes_read=pool.physical_nvme_bytes_read,
                exposed_ssd_stall_pct=pool.nvme_read_ms / (10 * seconds),
                nvme_read_ms=pool.nvme_read_ms, h2d_ms=pool.h2d_ms,
                r1_r2_overlap=net.r1_r2_overlap_rate, gate_rms=net.gate_rms_magnitude)


def wake_rows(tokenizer, held_out):
    rows = []
    for train, test, answer in FACTS:
        prompt = f"TravAI v2 API\nQ: {test if held_out else train}\nA:"
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        value = tokenizer.encode(" " + answer, add_special_tokens=False)
        rows.append((tuple(prefix + value), len(prefix) - 1))
    return rows


def pad_inputs(rows, device):
    return nn.utils.rnn.pad_sequence(
        [torch.tensor(ids[:-1], device=device) for ids, _ in rows], batch_first=True)


@torch.no_grad()
def teachers(model, rows):
    """Cache frozen R1 outputs only. Right padding never precedes a scored token."""
    unique = sorted(set(rows), key=lambda row: (len(row[0]), row))
    bank = {}
    start = begin(model.net, INFER_LIMIT)
    for i in range(0, len(unique), 8):
        batch = unique[i:i + 8]
        logits = model.net(pad_inputs(batch, model.device), use_second_loop=False,
                           lora_enabled=False).logits
        for row, scores in zip(batch, logits, strict=True):
            bank[row] = scores[:len(row[0]) - 1].cpu()
        del logits, scores
    return bank, dict(rows=len(bank), **finish(model.net, start, INFER_LIMIT))


def objective(model, row, teacher, block, kl_weight):
    ids, answer_start = row
    x = torch.tensor([ids], device=model.device)
    inputs, targets = x[:, :-1], x[:, 1:]
    length = inputs.size(1)
    probs = teacher.to(model.device).float().softmax(-1)
    if block:
        # Each block independently simulates round one or half-revealed round two.
        rank = torch.rand(length // block, block, device=x.device).argsort(-1)
        full = torch.rand(length // block, 1, device=x.device) < 0.5
        mask = (full | (rank < block // 2)).reshape(1, length)
        logits = model.masked(torch.cat((inputs, targets), 1), mask, block)
        causal, noisy = logits[0].float().split(length)
        denoise = noisy.log_softmax(-1)
        weights = mask[0].float()
        ce = F.nll_loss(denoise, targets[0], reduction="none")
        masked_ce = (ce * weights).sum() / weights.sum()
        masked_kl = (F.kl_div(denoise, probs, reduction="none").sum(-1) * weights).sum() / weights.sum()
    else:
        causal = model.net(inputs).logits[0].float()
        masked_ce = masked_kl = causal.new_zeros(())
    logp = causal.log_softmax(-1)
    ar = F.nll_loss(logp[answer_start:], targets[0, answer_start:])
    kl = F.kl_div(logp, probs, reduction="batchmean") + masked_kl
    loss = masked_ce + (0.3 if block else 1.0) * ar + kl_weight * kl
    return loss, ar, masked_ce, kl


def train_stage(model, name, rows, bank, *, hot=None, counts=None):
    """A profiles actual top-k requests. B updates routers. C updates both groups."""
    net = model.net
    start = begin(net, TRAIN_LIMIT)
    net.eval()  # No dropout. Gradient state is controlled per parameter group.
    model.requires_grad_(False)
    groups = []
    kl_weight = 0.5 if name == "B" else 0.2
    io_weight = 0.05 if hot is not None else 0.0
    if name != "B":
        groups.append(dict(params=list(model.adapters), lr={"18": 8e-5, "A": 5e-5, "C": 2e-5}[name]))
    if name == "18":
        groups.append(dict(params=[model.mask_token, model.offsets], lr=8e-4))
    if hot is not None:
        # Keep master weights and Adam moments in FP32. Native gate projections
        # remain under BF16 autocast. Restore the backbone dtype for inference.
        for router in model.routers:
            router.float()
        groups.append(dict(params=[g.weight for g in model.routers], lr=2e-5 if name == "B" else 8e-6))
    params = [p.requires_grad_() for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    history, calls = [], []
    backward_bytes = 0

    def capture(i):
        def hook(module, inputs, output):
            # Fused OLMoE returns (logits, weights, indices), legacy returns logits.
            logits = output[0] if isinstance(output, tuple) else output
            if logits.size(-1) != net.config.num_experts:
                # Some fused gates expose only top-k scores/indices. Recover
                # the full projection from the same hidden states and weights.
                logits = F.linear(inputs[0], module.weight, getattr(module, "bias", None))
            calls.append((i, logits.reshape(-1, net.config.num_experts)))
        return hook

    def profile(i):
        def hook(layer, inputs, output):
            ids = net._dispatch.last_ids.detach().reshape(-1).long()
            counts[i].scatter_add_(0, ids, torch.ones_like(ids))
        return hook

    with ExitStack() as hooks:
        for i, layer in enumerate(net.model.model.layers):
            if hot is not None:
                hooks.callback(model.routers[i].register_forward_hook(capture(i)).remove)
            if counts is not None:
                hooks.callback(layer.register_forward_hook(profile(i)).remove)
        for step, row in enumerate(rows, 1):
            optimizer.zero_grad(set_to_none=True)
            calls.clear()
            block = 0
            if name == "18":
                block = 2 if step <= len(rows) // 2 else 4
            elif name == "C" and row[1] == 0:
                block = 4
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, ar, ce, kl = objective(model, row, bank[row], block, kl_weight)
                io = entropy = loss.new_zeros(())
                if hot is not None:
                    io, entropy = routing_loss(calls, hot)
                    loss = loss + io_weight * io + 0.02 * entropy
            before = net.pool.physical_nvme_bytes_read
            loss.backward()
            backward_bytes += net.pool.physical_nvme_bytes_read - before
            norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if hot is not None and step == 1:
                if any(g.weight.grad is None or not g.weight.grad.abs().any() for g in model.routers):
                    raise RuntimeError("Disconnected router objective")
            optimizer.step()
            stats = torch.stack((loss, ar, ce, kl, io, entropy, norm)).detach().tolist()
            history.append(dict(step=step, block=block, wake=bool(row[1]),
                                **dict(zip(("loss", "ar_ce", "masked_ce", "kl", "u_miss",
                                            "entropy_penalty", "grad_norm"), stats, strict=True))))
            if step % 10 == 0 or step == len(rows):
                print(f"{name} {step}/{len(rows)} loss={stats[0]:.4f} "
                      f"elapsed={perf_counter() - start:.1f}s", flush=True)
    optimizer.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    if name == "C":
        for g, dtype in zip(model.routers, model.router_dtypes, strict=True):
            g.to(dtype=dtype)
    return dict(steps=len(rows), lambda_kl=kl_weight, lambda_io=io_weight,
                lr=[g["lr"] for g in groups], trainable_params=sum(p.numel() for p in params),
                backward_nvme_bytes_read=backward_bytes, history=history,
                **finish(net, start, TRAIN_LIMIT))


@torch.no_grad()
def score(model, base, wake, second):
    """Token-weighted causal NLL. Wake scoring excludes every question token."""
    start = begin(model.net, INFER_LIMIT)
    results = {}
    for kind, rows in (("base", base), ("wake_new", wake)):
        nll, tokens, correct, exact = 0.0, 0, 0, 0
        for i in range(0, len(rows), 6):
            batch = rows[i:i + 6]
            logits = model.net(pad_inputs(batch, model.device), use_second_loop=second,
                               lora_enabled=second).logits
            for (ids, offset), pred in zip(batch, logits, strict=True):
                y = torch.tensor(ids[offset + 1:], device=model.device)
                lp = pred[offset:len(ids) - 1].float()
                nll += F.cross_entropy(lp, y, reduction="sum").item()
                tokens += y.numel()
                matched = (lp.argmax(-1) == y).sum().item()
                correct += matched
                exact += int(matched == y.numel())
        results[kind + "_ppl"] = math.exp(nll / tokens)
        results[kind + "_tokens"] = tokens
        if kind == "wake_new":
            results.update(wake_qa_loss=nll / tokens, wake_qa_accuracy=correct / tokens,
                           wake_exact_match=exact / len(rows))
    results["validation"] = finish(model.net, start, INFER_LIMIT)
    return results


@torch.no_grad()
def generate(model, tokenizer, prompts, tokens, block):
    """One cold session, identical prompt order and continuation budgets."""
    net = model.net
    second = block > 1
    start = begin(net, INFER_LIMIT)
    cache = net.pool.cache
    sizes, latencies, generated = [], [], {}
    for name, prompt in prompts.items():
        kv = LogicalLayerKVCache()
        ids = torch.tensor([prompt], device=model.device)
        chunks = []
        request = perf_counter()
        prefill = net(ids, use_second_loop=second, lora_enabled=second,
                      past_key_values=kv, logits_to_keep=1)
        for offset in range(0, tokens, block):
            cache.block_keys.clear()
            if second:
                ids = model.decode_block(kv, block)
            else:
                out = prefill if offset == 0 else net(ids, use_second_loop=False, lora_enabled=False,
                                                       past_key_values=kv, logits_to_keep=1)
                ids = out.logits[:, -1].argmax(-1, keepdim=True)
            if offset == 0:
                net.pool.flush()
                latencies.append((perf_counter() - request) * 1000)
            if cache.block_keys:
                sizes.append(len(cache.block_keys))
            chunks.append(ids)
        generated[name] = torch.cat(chunks, 1)[0].tolist()
        del prefill, kv
    metrics = finish(net, start, INFER_LIMIT)
    total = tokens * len(prompts)
    samples = {name: dict(prompt=PROMPTS[name], ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True))
               for name, ids in generated.items()}
    return dict(**metrics, block=block, logical_layers=24 if second else 16,
                denoising_rounds=2 if second else 0, tokens=total,
                tok_s=total / metrics["seconds"], ttft_ms=fmean(latencies),
                physical_nvme_mib_per_tok=metrics["physical_nvme_bytes_read"] / MIB / total,
                mean_unique_experts_per_block=fmean(sizes),
                distinct_2=fmean(len(set(zip(r, r[1:]))) / (len(r) - 1) for r in generated.values()),
                top1_repeat_ratio=fmean(max(Counter(r).values()) / len(r) for r in generated.values()),
                samples=samples)


def evaluate(model, tokenizer, prompts, tokens, block, quality):
    run = generate(model, tokenizer, prompts, tokens, block)
    run.update(quality, heldout_causal_ppl=quality["base_ppl"], gate_passed=None)
    run["generation_peak_vram_mb"] = run["peak_vram_mb"]
    for key in ("peak_vram_mb", "peak_reserved_mib"):
        run[key] = max(run[key], quality["validation"][key])
    print(f"B={block} PPL={run['base_ppl']:.3f} wake={run['wake_new_ppl']:.3f} "
          f"distinct-2={run['distinct_2']:.3f} tok/s={run['tok_s']:.2f}", flush=True)
    return run


def gate(before, after):
    checks = dict(base_retained=after["base_ppl"] <= 1.10 * before["base_ppl"],
                  diversity_retained=after["distinct_2"] >= 0.85 * before["distinct_2"],
                  wake_improved=(after["wake_qa_loss"] < before["wake_qa_loss"] or
                                 after["wake_qa_accuracy"] > before["wake_qa_accuracy"]))
    return dict(checks=checks, gate_passed=all(checks.values()))


def snapshot(model):
    # No expert, embedding table or frozen backbone copy.
    params = (*model.adapters, model.mask_token, model.offsets, *(g.weight for g in model.routers))
    return [(p, p.detach().to("cpu", copy=True)) for p in params]


@torch.no_grad()
def restore(state):
    for p, saved in state:
        if p.dtype != saved.dtype:
            raise RuntimeError("Router dtype was not restored before rollback")
        p.copy_(saved)


def workload(tokenizer, args):
    # Repeat a balanced replay set across Sleep stages. All training chunks used
    # for diffusion have complete blocks. Short prose is cropped, never padded.
    train, validation, held = corpus(tokenizer, args.adapt_steps + args.sleep_steps // 2, args.length)
    base = [(tuple(ids), 0) for ids in validation]
    replay = [(tuple(ids[:1 + (len(ids) - 1) // 4 * 4]), 0) for ids in train]
    if any(len(ids) < 5 for ids, _ in replay):
        raise ValueError("Replay row shorter than a block")
    adapt, replay = replay[:args.adapt_steps], replay[args.adapt_steps:]
    wake = wake_rows(tokenizer, False)
    rng = random.Random(SEED)
    rng.shuffle(wake)
    mixed = [row for i, row0 in enumerate(replay) for row in (row0, wake[i % len(wake)])]
    prompts = {}
    for name, content in PROMPTS.items():
        text = tokenizer.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                             add_generation_prompt=True)
        prompts[name] = tokenizer.encode(text, add_special_tokens=False)
    return adapt, mixed, base, wake_rows(tokenizer, True), prompts, held


def benchmark(args):
    from experiments.run_phase12_pretrained_moe import MODEL
    from experiments.run_phase12b_int4_async import load

    started = perf_counter()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Full run requires BF16 CUDA and Windows direct I/O")
    volume = verify_nvme_volume(PACKED, require_nvme=True)
    if (volume["drive"] != "C:" or "980 PRO" not in volume["friendly_name"].upper()
            or PACKED != Path(r"C:\Users\kunho\TravAI_NVMe\olmoe_int4_packed.bin")
            or PACKED.stat().st_size != PACKED_BYTES or not DIRECT_FLAGS & FILE_FLAG_NO_BUFFERING):
        raise RuntimeError(f"Expected the Phase 16 packed file on C: Samsung 980 PRO, got {volume}")
    torch.manual_seed(SEED)
    device = torch.device("cuda", torch.cuda.current_device())
    budget(device, INFER_LIMIT)
    print(f"Loading {MODEL} and verifying packed weights", flush=True)
    backbone, store, tokenizer, _, version, diff = load()
    prepare_packed(store, device, PACKED)
    if store.rows or store.slots is not None or store.ring is not None:
        raise RuntimeError("Host expert storage retained")
    del store
    gc.collect()
    torch.cuda.empty_cache()
    backbone.to(device)
    adapt, mixed, base, wake, prompts, held = workload(tokenizer, args)
    report = dict(model="TravAI-OLMoE-R2D", backbone=str(MODEL), seed=SEED, config=vars(args),
                  gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), transformers=version,
                  first_block_cpu_max_diff=diff, nvme_volume=volume, packed_path=str(PACKED),
                  direct_flags=DIRECT_FLAGS, file_flag_no_buffering=True, capacity=CAPACITY,
                  cache_mib=CAPACITY * ROW_BYTES / MIB, train_limit_bytes=TRAIN_LIMIT,
                  inference_limit_bytes=INFER_LIMIT, checkpoint=str(CHECKPOINT), held_out_files=held,
                  synthetic_api_facts=FACTS, protocol=[
                      "Independent cold LRU sessions. Fixed greedy budgets include EOS, prefill and final drain.",
                      "Unique physical layer/expert pairs per decode block include both rounds and commit. "
                      "Prefill is excluded, including the first R1 prediction.",
                      "TTFT ends at first available token for AR or first clean committed diffusion block.",
                      "Direct bytes count unbuffered requests. Firmware caches are unobserved. "
                      "Stall counts blocking read batches only.",
                      "VRAM uses PyTorch allocated and reserved peaks in MiB, excluding CUDA context.",
                      "Wake NLL and accuracy are answer-only, teacher-forced on held-out paraphrases.",
                      "R1 is the original pretrained baseline. B2 and B4 share the same R2 causal scores.",
                      "Phase 18 uses masked CE + 0.3 AR CE + 0.2 KL from frozen R1 on both tracks.",
                      "Sleep alternates base and wake. B and C add mean block cold union and entropy floor.",
                      "u_miss uses softmax probabilities as a differentiable surrogate. Actual top-8 "
                      "dispatches determine LRU hits, misses and direct reads.",
                  ])
    with DirectNVMeExpertPool(PACKED, device, capacity=CAPACITY, qd=8) as pool:
        if pool.slots.nbytes != 990 * MIB or pool.store.rows or pool.volume != volume:
            raise RuntimeError("Unexpected direct pool geometry or backend")
        net = RecurrentOLMoE(backbone, pool)
        report["checkpoint_loaded"] = load_adapters(net, CHECKPOINT, MODEL)
        print(f"Phase 17 checkpoint loaded={report['checkpoint_loaded']}", flush=True)
        model = R2D(net).eval()
        bank, report["teacher"] = teachers(model, adapt + mixed)
        training = train_stage(model, "18", adapt, bank)

        def measure(block, quality=None):
            if quality is None:
                quality = score(model, base, wake, block > 1)
            return evaluate(model, tokenizer, prompts, args.tokens, block, quality)

        baseline = measure(1)
        quality = score(model, base, wake, True)
        b2 = measure(2, quality)
        pre = measure(4, quality)
        report["phase18"] = dict(training=training, B2=b2, B4=pre)

        state = snapshot(model)
        counts = torch.zeros((16, net.config.num_experts), device=device, dtype=torch.long)
        sleep = report["phase19"] = {}
        sleep["A"] = train_stage(model, "A", mixed, bank, counts=counts)
        top = counts.topk(20, dim=-1).indices
        hot = torch.zeros_like(counts, dtype=torch.bool).scatter_(1, top, True)
        sleep["hot_experts"] = top.tolist()
        sleep["route_counts"] = counts.tolist()
        sleep["B"] = train_stage(model, "B", mixed, bank, hot=hot)
        joint = [mixed[i % len(mixed)] for i in range(args.joint_steps)]
        sleep["C"] = train_stage(model, "C", joint, bank, hot=hot)
        del bank
        candidate = measure(4)
        decision = sleep["D"] = gate(pre, candidate)
        passed = decision["gate_passed"]
        candidate["gate_passed"] = passed
        if passed:
            post = candidate
        else:
            decision["rejected_candidate"] = candidate
            restore(state)
            post = measure(4)
            post["gate_passed"] = False
        post["sleep_applied"] = passed
        decision["rolled_back"] = not passed
        report.update(gate_passed=passed, runs={AR: baseline, PRE: pre, POST: post},
                      wake_new_ppl=dict(before=pre["wake_new_ppl"], candidate=candidate["wake_new_ppl"],
                                        after=post["wake_new_ppl"]))
    report["elapsed_seconds"] = perf_counter() - started
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"gate_passed={passed} elapsed={report['elapsed_seconds']:.1f}s saved {REPORT}")


def self_test():
    """Use actual recurrence, attention hooks, paged checkpoint and logical KV."""
    from types import SimpleNamespace

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    width, experts, vocab = 16, 6, 41

    class TinyPool:
        capacity = experts
        cache = SlotCache(experts, "lru")
        store = SimpleNamespace(hidden=width, intermediate=width, experts=experts,
                                rows=[], count=16 * experts)

        def _check_stream(self):
            pass

        def forward(self, layer, x, ids, weights):
            return x * ((ids + 1) * weights).sum(-1, keepdim=True) * 0.01

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(width, experts, bias=False)

        def forward(self, h):
            x = h.flatten(0, 1)
            weights, ids = self.gate(x).softmax(-1).topk(2)
            return self.experts(x, ids, weights).view_as(h)

    visits = []

    class Layer(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i
            self.self_attn = nn.Module()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self.self_attn, name, nn.Linear(width, width, bias=False))
            self.mlp = nn.Module()
            self.mlp.block = Block()
            self.mlp.layout = "fused"

        def forward(self, h, attention_mask, position_embeddings, cache=None, **kwargs):
            a = self.self_attn
            x = F.layer_norm(h, (width,)) + position_embeddings
            q, k, v = (proj(x)[:, None] for proj in (a.q_proj, a.k_proj, a.v_proj))
            if cache is not None:
                visits.append((self.i, cache.get_seq_length(self.i), attention_mask))
                k, v = cache.update(k, v, self.i)
            scores = q @ k.transpose(-1, -2) / width**0.5 + attention_mask
            h = h + a.o_proj((scores.softmax(-1) @ v)[:, 0])
            return h + self.mlp(F.layer_norm(h, (width,)))

    backbone = nn.Module()
    backbone.config = SimpleNamespace(hidden_size=width, intermediate_size=width, num_experts=experts,
                                      hidden_act="silu")
    backbone.model = core = nn.Module()
    core.layers = nn.ModuleList(Layer(i) for i in range(16))
    core.embed_tokens = nn.Embedding(vocab, width)
    core.rotary_emb = lambda h, pos: pos[..., None].float() * 0.01
    core.norm = nn.LayerNorm(width)
    backbone.lm_head = nn.Linear(width, vocab, bias=False)
    net = RecurrentOLMoE(backbone, TinyPool())
    model = R2D(net).eval()

    for b in (2, 4):
        layout = block_mask(8, 8, b, device="cpu", dtype=torch.float32)[0, 0]
        for q in range(16):
            start = ((q - 8) // b) * b
            allowed = list(range(q + 1)) if q < 8 else list(range(start + 1)) + list(
                range(8 + start, 8 + start + b))
            assert (layout[q] == 0).nonzero().flatten().tolist() == allowed

    ids = torch.randint(vocab, (1, 9))
    with torch.no_grad():
        cache = LogicalLayerKVCache()
        net(ids[:, :5], past_key_values=cache)
        masked = torch.tensor([[True, False, False, True] * 2])
        packed = model.masked(torch.cat((ids[:, :-1], ids[:, 1:]), 1), masked, 4)
        assert torch.allclose(packed[:, :8], net(ids[:, :8]).logits, atol=1e-5)
        suffix = model.masked(ids[:, 5:], masked[:, 4:], 4, cache)
        assert torch.allclose(packed[:, -4:], suffix, atol=1e-5)
        assert all(cache.get_seq_length(i) == 5 for i in range(24))
        visits.clear()
        block = model.decode_block(cache, 4)
        assert block.shape == (1, 4) and len(visits) == 3 * 24
        for j, (layer, prefix, mask) in enumerate(visits):
            assert layer == LOGICAL_LAYERS[j % 24][0] and prefix == 5
            assert mask.shape == (1, 1, 4, 9) and (mask[..., :5] == 0).all()
            visible = mask[0, 0, :, 5:] == 0
            assert torch.equal(visible, torch.ones_like(visible) if j < 48 else torch.ones_like(visible).tril())
        reference = LogicalLayerKVCache()
        net(torch.cat((ids[:, :5], block), 1), past_key_values=reference)
        assert set(cache.entries) == set(LOGICAL_LAYERS)
        for key in LOGICAL_LAYERS:
            for a, b in zip(cache.entries[key], reference.entries[key], strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        teacher = net(ids[:, :-1], use_second_loop=False, lora_enabled=False).logits[0]

    loss, *_ = objective(model, (tuple(ids[0].tolist()), 0), teacher, 4, 0.2)
    loss.backward()
    for p in (model.mask_token, model.offsets, net.gates["4"].bias, net._adapters[0].B):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0

    hot = torch.arange(experts).expand(16, -1) < 2
    assert torch.allclose(missing_union(torch.tensor([[0.2, 0.8], [0.5, 0.5]]),
                                        torch.tensor([True, False])), torch.tensor(0.9))
    calls = []
    with ExitStack() as hooks:
        for i, router in enumerate(model.routers):
            router.requires_grad_(True)
            hooks.callback(router.register_forward_hook(
                lambda module, inputs, output, i=i: calls.append((i, output))).remove)
        net(ids[:, :-1])
    io, penalty = routing_loss(calls, hot)
    assert 0 <= penalty <= 1
    io.backward()
    for g in model.routers:
        assert g.weight.grad.isfinite().all() and g.weight.grad.abs().sum() > 0
    state = snapshot(model)
    with torch.no_grad():
        for p, _ in state:
            p.add_(0.1)
    restore(state)
    assert all(torch.equal(p, saved) for p, saved in state)
    before = dict(base_ppl=10.0, distinct_2=1.0, wake_qa_loss=3.0, wake_qa_accuracy=0.2)
    after = dict(before, base_ppl=11.0, distinct_2=0.85, wake_qa_loss=2.9)
    assert gate(before, after)["gate_passed"]
    for changes in ({"base_ppl": 11.01}, {"distinct_2": 0.84}, {"wake_qa_loss": 3.0}):
        assert not gate(before, {**after, **changes})["gate_passed"]
    print("CPU self-test passed: B2/B4 visibility, packed vs cached logits, two B4 rounds + "
          "clean 24-layer KV parity, mask/LoRA/recurrence gradients, 16 router union gradients, rollback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Synthetic CPU checks only")
    parser.add_argument("--adapt-steps", type=int, default=80)
    parser.add_argument("--sleep-steps", type=int, default=40, help="Steps each for A and B, even")
    parser.add_argument("--joint-steps", type=int, default=15)
    parser.add_argument("--length", type=int, default=32, help="Base replay targets, multiple of four")
    parser.add_argument("--tokens", type=int, default=32, help="Tokens per prompt, multiple of four")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif (args.adapt_steps < 2 or args.sleep_steps < 2 or args.sleep_steps % 2 or args.joint_steps < 2
          or args.tokens < 4 or args.tokens % 4 or args.length < 4 or args.length % 4):
        parser.error("Need at least two steps per stage, even A/B steps and positive multiples of four for lengths")
    else:
        benchmark(args)

