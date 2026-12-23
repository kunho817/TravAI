"""Phase 20C. Train R2D, consolidate Wake facts and gate three router updates.

Run --self-test on CPU. The default benchmark uses the existing Phase 16 packed
file, Phase 17 adapters and Phase 20B kernel. Phase 20D can call load_quality()
on a freshly constructed R2D(RecurrentOLMoE(...)) and use the returned decoder.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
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
from experiments.run_phase17_recurrent_olmoe import CHECKPOINT, PROMPTS, corpus
from experiments.run_phase18_19_r2d_3pillar import (
    R2D, budget, load_adapters, restore, snapshot,
)
from experiments.run_phase20a_profiler import diagnostics, load_backbone
from experiments.run_phase20b_cuda_core import pool_views
from travai.fast_olmoe import SlotCache, _combine, _project
from travai.nvme_direct import (
    DIRECT_FLAGS, FILE_FLAG_NO_BUFFERING, MIB, PACKED, PACKED_BYTES, ROW_BYTES,
    DirectNVMeExpertPool, verify_nvme_volume,
)
from travai.recurrent_olmoe import LOGICAL_LAYERS, LogicalLayerKVCache, RecurrentOLMoE
from travai.w4a16_ext import fused_w4a16_moe_forward, load_extension

QUALITY = ROOT / "data/checkpoints/olmoe_r2d_quality.pt"
REPORT = ROOT / "results/phase20c_r2d_quality_sleep_report.json"
SEED, CAPACITY, K, HOT = 2003, 320, 8, 16
TRAIN_LIMIT, INFER_LIMIT = 10_500_000_000, 2_500_000_000
ADAPT_STEPS, A_STEPS, B_STEPS = 180, 60, 16
LAMBDAS = (0.0, 0.15, 0.30)
B, LENGTH, QA_BUDGET = 4, 32, 12
FACTS = (
    ("expert slot capacity", "slot_cap=320"),
    ("NVMe drive", "nvme_drive=C"),
    ("recurrent layer range", "loop_layers=4-11"),
    ("experts per token", "top_k=8"),
    ("direct read queue depth", "queue_depth=8"),
    ("INT4 group size", "group_size=128"),
    ("attention LoRA rank", "lora_rank=16"),
    ("physical layer count", "layers=16"),
)
TRAIN_FORMS = ("Give the {}.", "Name the {}.", "Report the {}.")
TEST_FORM = "What is the {}?"


class QualityPool(DirectNVMeExpertPool):
    """No resident training bank is accessible during a measured session."""

    bank = None
    fused_calls = 0

    @contextmanager
    def training_bank(self):
        """Read aligned chunks once per training phase. No persistent host copy."""
        self.flush()
        budget(self.device, TRAIN_LIMIT)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        stats = {}
        try:
            self.bank = torch.empty((self.store.count, ROW_BYTES), dtype=torch.uint8, device=self.device)
            for offset in range(0, self.store.count, len(self.host)):
                self.reader.read_into(offset * ROW_BYTES, self.host)
                self.bank[offset:offset + len(self.host)].copy_(self.host)
            stats.update(load_seconds=perf_counter() - start, packed_bytes=self.bank.nbytes)
            yield stats
            self.flush()
            stats.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        finally:
            self.bank = None
            gc.collect()
            torch.cuda.empty_cache()
            budget(self.device, INFER_LIMIT)

    def forward(self, layer, hidden_states, top_k_index, top_k_weights):
        x = hidden_states.reshape(-1, self.store.hidden)
        ids, order = top_k_index.reshape(len(x), K).sort(1)
        weights = top_k_weights.reshape_as(ids).gather(1, order)
        offset = layer * self.store.experts
        if self.bank is not None:
            # RecurrentOLMoE checkpoints this whole differentiable projection.
            # Expand at most eight packed experts at once, also on recompute.
            active, inverse = torch.unique(ids, sorted=True, return_inverse=True)
            rows = self.bank.index_select(0, active + offset)
            y = torch.cat([_project(r, x.expand(len(r), -1, -1), self.store.intermediate)
                           for r in rows.split(8)])
            routed = y.transpose(0, 1).gather(1, inverse[..., None].expand(-1, -1, x.size(1)))
            return _combine(routed, weights).view_as(hidden_states)

        if torch.is_grad_enabled() or not self._ready or self._failed:
            raise RuntimeError("Fused inference requires no_grad and a healthy direct session")
        # One globally keyed LRU lookup per layer call, including repeated loops.
        active, inverse = torch.unique(ids.cpu(), sorted=True, return_inverse=True)
        slots, missing, destinations = self.cache.resolve((active + offset).tolist())
        self._load(missing, destinations)
        index = torch.tensor(slots, dtype=torch.int32)[inverse].to(self.device, non_blocking=True)
        self.fused_calls += 1
        return fused_w4a16_moe_forward(x, index, weights, *self.fields).view_as(hidden_states)


@contextmanager
def session(net, name):
    pool = net.pool
    if pool.bank is not None or pool.store.rows or pool.capacity != CAPACITY:
        raise RuntimeError("Invalid inference residency")
    pool.flush()
    gc.collect()
    torch.cuda.empty_cache()
    budget(pool.device, INFER_LIMIT)
    torch.cuda.reset_peak_memory_stats(pool.device)
    pool.cache = SlotCache(CAPACITY, "lru")
    if pool.begin_session(name)["loads"] or pool.cache.used:
        raise RuntimeError("Expected cold LRU")
    pool.fused_calls = 0
    net.reset_metrics()
    pool.flush()
    stats = {}
    start = perf_counter()
    yield stats
    pool.flush()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(pool.device)
    reserved = torch.cuda.max_memory_reserved(pool.device)
    if max(peak, reserved) > INFER_LIMIT:
        raise RuntimeError(f"Inference memory limit exceeded ({peak}, {reserved})")
    if not pool.fused_calls or pool.physical_nvme_bytes_read != pool.cache.misses * ROW_BYTES:
        raise RuntimeError("Missing fused dispatch or inconsistent direct I/O counters")
    stats.update(seconds=elapsed, fused_calls=pool.fused_calls, hits=pool.cache.hits,
                 misses=pool.cache.misses, hit_rate=pool.cache.hits / (pool.cache.hits + pool.cache.misses),
                 physical_nvme_bytes_read=pool.physical_nvme_bytes_read,
                 nvme_read_ms=pool.nvme_read_ms, h2d_ms=pool.h2d_ms,
                 peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                 peak_vram_mib=peak / MIB, peak_reserved_mib=reserved / MIB,
                 r1_r2_overlap=net.r1_r2_overlap_rate, gate_rms=net.gate_rms_magnitude)


def random_masks(rows, length, block, device):
    """Uniform count 1..B. Mix random subsets, pending prefixes and suffixes."""
    shape = (rows, length // block, 1)
    count = torch.randint(1, block + 1, shape, device=device)
    mode = torch.randint(4, shape, device=device)
    rank = torch.rand(*shape[:-1], block, device=device).argsort(-1)
    slot = torch.arange(block, device=device)
    rank = torch.where(mode == 0, slot, torch.where(mode == 1, block - 1 - slot, rank))
    return (rank < count).reshape(rows, length)


def reveal(ids, pending, logits, count, penalty, previous):
    """Select one confident slot or the more confident nonadjacent parity."""
    scores = logits.float()
    if penalty:
        scores = scores.clone()
        # Only already visible neighbours count. No filtering after generation.
        for shift in (-1, 1):
            neighbour = ids.roll(shift, 1)
            valid = ~pending.roll(shift, 1)
            if shift == 1:
                neighbour[:, 0] = previous
                valid[:, 0] = True
            else:
                valid[:, -1] = False
            scores.scatter_add_(2, neighbour[..., None], -penalty * valid[..., None].float())
    confidence, predictions = scores.log_softmax(-1).max(-1)
    confidence.masked_fill_(~pending, -torch.inf)
    if count == 2:
        # For B4 the complementary pair is also nonadjacent.
        parity = confidence.view(len(ids), 2, 2).sum(1).argmax(1, keepdim=True)
        chosen = torch.cat((parity, parity + 2), 1)
    else:
        chosen = confidence.argmax(1, keepdim=True)
    ids.scatter_(1, chosen, predictions.gather(1, chosen))
    pending.scatter_(1, chosen, False)


@torch.no_grad()
def decode_block(model, cache, previous, rounds, penalty=0.0, observe=None):
    if rounds not in (2, 4):
        raise ValueError("Expected B4 with two or four rounds")
    ids = previous.new_zeros((len(previous), B))
    pending = torch.ones_like(ids, dtype=torch.bool)
    start = cache.get_seq_length()
    for _ in range(rounds):
        logits = model.masked(ids, pending, B, cache)
        if observe is not None:
            observe(ids, pending, logits)
        reveal(ids, pending, logits, B // rounds, penalty, previous)
    model.net(ids, past_key_values=cache, logits_to_keep=1)
    if any(cache.get_seq_length(key) != start + B for key in LOGICAL_LAYERS):
        raise RuntimeError("Incomplete clean KV commit")
    return ids


def wake_data(tokenizer, device):
    """Equal-width prompts for batched KV. Alignment depends only on questions."""
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    forms = TRAIN_FORMS + (TEST_FORM,)
    questions = [[f"TravAI\nQ: {form.format(topic)}\nA:" for topic, _ in FACTS] for form in forms]
    prefixes = [[encode(q) for q in group] for group in questions]
    # The first answer target must start at a packed block boundary.
    width = max(len(ids) for group in prefixes for ids in group)
    width = (width + B - 1) // B * B
    newline = encode("\n")
    if len(newline) != 1 or tokenizer.eos_token_id is None:
        raise ValueError("Expected the local OLMoE tokenizer")
    prompts = torch.tensor([[[tokenizer.bos_token_id] + newline * (width - len(ids)) + ids
                             for ids in group] for group in prefixes], device=device)
    answers = [encode(" " + answer) + [tokenizer.eos_token_id] for _, answer in FACTS]
    if any(len(a) > min(LENGTH - width, QA_BUDGET) for a in answers):
        raise ValueError("Wake answer would be truncated")
    train = []
    for group in prompts[:-1].tolist():
        train.append([(p + a, width) for p, a in zip(group, answers, strict=True)])
    return train, prompts[-1], questions[-1]


def batch(rows, pad, device):
    x = torch.full((len(rows), LENGTH + 1), pad, dtype=torch.long)
    valid = torch.zeros(len(rows), LENGTH, dtype=torch.bool)
    score = valid.clone()
    for i, (ids, first) in enumerate(rows):
        n = min(len(ids) - 1, LENGTH)
        x[i, :n + 1] = torch.tensor(ids[:n + 1])
        valid[i, :n] = True
        score[i, first:n] = True
    return x.to(device), valid.to(device), score.to(device)


def token_mean(values, mask):
    return ((values * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def packed_loss(model, data, block, teacher=None):
    x, valid, scored = data
    targets = x[:, 1:]
    mask = random_masks(len(x), LENGTH, block, x.device) | ~valid
    if teacher is not None:
        # Include the exact all-mask starting condition frequently on Wake.
        wake = slice(len(teacher), None)
        full = torch.rand((len(x[wake]), 1), device=x.device) < 0.5
        mask[wake] |= full & scored[wake]
    # Even short padded examples must supervise a real hidden token.
    missing = ~(mask & scored).any(-1, keepdim=True)
    mask |= missing & scored
    logits = model.masked(torch.cat((x[:, :-1], targets), 1), mask, block)
    causal, noisy = logits.float().split(LENGTH, dim=1)
    logp = causal.log_softmax(-1)
    ar = token_mean(-logp.gather(-1, targets[..., None]).squeeze(-1), scored)
    nll = -noisy.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    denoise = token_mean(nll, mask & scored)
    kl = ar.new_zeros(())
    if teacher is not None:
        # Anchor replay to the pre-Sleep model. Do not distil wrong Wake answers.
        ref = teacher.to(x.device).float().softmax(-1)
        kl = token_mean(F.kl_div(logp[:len(ref)], ref, reduction="none").sum(-1), valid[:len(ref)])
    return 0.4 * ar + 0.6 * denoise + 0.25 * kl, (ar, denoise, kl)


def optimize(model, name, steps, groups, objective, fields):
    model.eval().requires_grad_(False)
    params = [p.requires_grad_() for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    history = []
    start = perf_counter()
    try:
        for i in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
                loss, terms = objective(i)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if i == 0 and any(p.grad is None for p in params):
                raise RuntimeError(f"{name} has disconnected trainable parameters")
            optimizer.step()
            values = torch.stack((loss, norm, *terms)).detach().tolist()
            history.append(dict(step=i + 1, **dict(zip(("loss", "grad_norm", *fields), values, strict=True))))
            if (i + 1) % 15 == 0 or i + 1 == steps:
                print(f"{name:15} {i+1:3}/{steps} loss={values[0]:.4f} "
                      f"{perf_counter()-start:.1f}s", flush=True)
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.requires_grad_(False)
    return dict(steps=steps, seconds=perf_counter() - start, history=history,
                lr=[g["lr"] for g in groups], trainable_params=sum(p.numel() for p in params))


def adapt(model, rows, pad):
    def step(i):
        data = batch(rows[2*i:2*i+2], pad, model.device)
        return packed_loss(model, data, 2 if i < ADAPT_STEPS // 2 else 4)

    groups = [dict(params=model.adapters, lr=8e-5),
              dict(params=[model.mask_token, model.offsets], lr=8e-4)]
    return dict(block_schedule=[2] * (ADAPT_STEPS // 2) + [4] * (ADAPT_STEPS // 2),
                **optimize(model, "R2D", ADAPT_STEPS, groups, step, ("ar_ce", "masked_ce", "kl")))


def consolidate(model, replay, wake, pad):
    """Four replay and four answer-only examples at every update. 30 visits per fact."""
    teachers = []
    with torch.no_grad():
        for i in range(0, len(replay), 4):
            x, _, _ = batch(replay[i:i+4], pad, model.device)
            teachers.append(model.net(x[:, :-1]).logits.cpu())

    def step(i):
        j = i % len(teachers)
        group = wake[(i // 2) % len(wake)]
        offset = (i % 2) * 4
        rows = replay[4*j:4*j+4] + group[offset:offset+4]
        return packed_loss(model, batch(rows, pad, model.device), B, teachers[j])

    groups = [dict(params=model.adapters, lr=1.5e-4),
              dict(params=[model.mask_token, model.offsets], lr=2e-4)]
    return dict(lambda_kl=0.25, replay_per_step=4, wake_per_step=4,
                **optimize(model, "A", A_STEPS, groups, step, ("ar_ce", "masked_ce", "kl")))


def copy_cache(cache, device):
    result = LogicalLayerKVCache()
    result.mode = cache.mode
    result.entries = {k: (a.to(device), b.to(device)) for k, (a, b) in cache.entries.items()}
    return result


@torch.no_grad()
def routing_examples(model, replay, decoder):
    """Record actual post-A denoising states. Exclude prefill and clean commits."""
    net = model.net
    counts = torch.zeros((16, net.config.num_experts), device=model.device, dtype=torch.long)
    examples = []
    active = False

    def profile(i):
        def hook(module, args, output):
            if active:
                ids = net._dispatch.last_ids.flatten().long()
                counts[i].scatter_add_(0, ids, torch.ones_like(ids))
        return hook

    with session(net, "routing_trace") as stats, ExitStack() as hooks:
        for i, layer in enumerate(net.model.model.layers):
            hooks.callback(layer.register_forward_hook(profile(i)).remove)
        for i in range(0, 16, 4):
            prefix = torch.tensor([row[:12] for row, _ in replay[i:i+4]], device=model.device)
            cache = LogicalLayerKVCache()
            net(prefix, past_key_values=cache, logits_to_keep=1)
            frozen = copy_cache(cache, "cpu")
            active = True

            def record(ids, pending, logits):
                nonlocal active
                examples.append((frozen, ids.cpu().clone(), pending.cpu().clone(), logits.cpu()))
                active = len(examples) % decoder["rounds"] != 0

            decode_block(model, cache, prefix[:, -1], **decoder, observe=record)
    if counts.sum().item() != len(examples) * 4 * B * K * len(LOGICAL_LAYERS):
        raise RuntimeError("Trace does not match top-8 masked dispatches")
    top = counts.topk(HOT, dim=-1).indices
    hot = torch.zeros_like(counts, dtype=torch.bool).scatter_(1, top, True)
    return examples, hot, dict(route_counts=counts.tolist(), hot_experts=top.tolist(),
                               masked_batches=len(examples), trace=stats)


def concentration(logits, hot):
    """Exact top-8 cold mass plus a differentiable estimate of cold slot count.

    Weight alone can reward concentrating on one hot route while seven cold
    routes are still fetched. The soft rank boundary also pushes those out.
    """
    scores = logits.float()
    best, indices = scores.topk(K + 1, dim=-1)
    cold = (~hot).expand_as(scores)
    cold_selected = cold.gather(-1, indices[..., :K])
    mass = (best[..., :K].softmax(-1) * cold_selected).sum(-1)
    threshold = best[..., K-1:K+1].mean(-1, keepdim=True).detach()
    inclusion = torch.sigmoid((scores - threshold) / 0.15)
    outside = (inclusion * cold).sum(-1) / inclusion.sum(-1).clamp_min(1e-6)
    return (mass + outside).mean(), cold_selected.float().mean()


def compress(model, examples, hot, weight):
    """Optimize only the shared physical gates against the same frozen trace."""
    calls = []
    order = [i for i, _ in LOGICAL_LAYERS]
    targets = hot[order, None, :]

    def capture(i):
        def hook(router, args, output):
            # Newer fused gates may return probabilities or only selected scores.
            # Project the *actual* incoming hidden states for a full logit vector.
            logits = F.linear(args[0], router.weight, getattr(router, "bias", None))
            calls.append((i, logits.reshape(-1, hot.size(1))))
        return hook

    def step(i):
        cache, ids, pending, teacher = examples[i % len(examples)]
        calls.clear()
        logits = model.masked(ids.to(model.device), pending.to(model.device),
                              B, copy_cache(cache, model.device))
        if [j for j, _ in calls] != order:
            raise RuntimeError("Missing or reordered logical router calls")
        io, cold = concentration(torch.stack([v for _, v in calls]), targets)
        kl = F.kl_div(logits.float().log_softmax(-1), teacher.to(model.device).float().softmax(-1),
                      reduction="none").sum(-1).mean()
        return 0.4 * kl + weight * io, (kl, io, cold)

    with ExitStack() as stack:
        for i, (router, dtype) in enumerate(zip(model.routers, model.router_dtypes, strict=True)):
            router.float()
            stack.callback(router.to, dtype=dtype)
            stack.callback(router.register_forward_hook(capture(i)).remove)
        groups = [dict(params=[router.weight for router in model.routers], lr=6e-5)]
        return dict(lambda_kl=0.4, lambda_io=weight,
                    **optimize(model, f"B io={weight:.2f}", B_STEPS, groups, step,
                               ("kl", "concentration", "top8_cold_fraction")))


def answer_text(tokenizer, ids):
    """One generated line, bounded only by a common token budget, EOS or newline."""
    if tokenizer.eos_token_id in ids:
        ids = ids[:ids.index(tokenizer.eos_token_id)]
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return text.partition("\n")[0].strip()


@torch.no_grad()
def wake_qa(model, tokenizer, prompts, questions, decoder, second=True):
    """Generate from question tokens only. Read references after decoding."""
    cache = LogicalLayerKVCache()
    args = dict(past_key_values=cache, use_second_loop=second, lora_enabled=second, logits_to_keep=1)
    with session(model.net, "wake") as stats:
        logits = model.net(prompts, **args).logits
        previous = prompts[:, -1]
        chunks = []
        for i in range(0, QA_BUDGET, B if decoder else 1):
            if decoder:
                ids = decode_block(model, cache, previous, **decoder)
            else:
                if i:
                    logits = model.net(chunks[-1], **args).logits
                ids = logits[:, -1].argmax(-1, keepdim=True)
            chunks.append(ids)
            previous = ids[:, -1]
        outputs = torch.cat(chunks, 1).tolist()
    predictions = []
    for question, ids, (_, expected) in zip(questions, outputs, FACTS, strict=True):
        answer = answer_text(tokenizer, ids)
        predictions.append(dict(question=question, expected=expected, generated=answer,
                                raw_ids=ids, exact=answer == expected))
    correct = sum(p["exact"] for p in predictions)
    return dict(wake_free_gen_em=correct / len(FACTS), wake_correct=correct,
                wake_predictions=predictions, wake_session=stats)


@torch.no_grad()
def base_ppl(model, rows, second):
    total = tokens = 0
    with session(model.net, "validation") as stats:
        for i in range(0, len(rows), 5):
            batch_rows = [torch.tensor(row, device=model.device) for row in rows[i:i+5]]
            x = nn.utils.rnn.pad_sequence(batch_rows, batch_first=True)
            logits = model.net(x[:, :-1], use_second_loop=second, lora_enabled=second).logits
            for scores, row in zip(logits, batch_rows, strict=True):
                n = len(row) - 1
                total += F.cross_entropy(scores[:n].float(), row[1:], reduction="sum").item()
                tokens += n
    return dict(base_ppl=math.exp(total / tokens), base_tokens=tokens, validation=stats)


@torch.no_grad()
def generate(model, tokenizer, prompts, tokens, decoder, second=True):
    net = model.net
    block = B if decoder else 1
    rows, latency = {}, []
    decode_seconds = decode_bytes = 0
    with session(net, "generation") as stats:
        for key, prompt in prompts.items():
            cache = LogicalLayerKVCache()
            args = dict(past_key_values=cache, use_second_loop=second, lora_enabled=second, logits_to_keep=1)
            start = perf_counter()
            out = net(prompt, **args)
            previous = prompt[:, -1]
            chunks = []
            if not decoder:
                chunks.append(out.logits[:, -1].argmax(-1, keepdim=True))
            net.pool.flush()
            t = perf_counter()
            before = net.pool.physical_nvme_bytes_read
            if not decoder:
                latency.append((t - start) * 1000)
            for i in range(len(chunks), tokens // block):
                if decoder:
                    ids = decode_block(model, cache, previous, **decoder)
                    previous = ids[:, -1]
                    if i == 0:
                        net.pool.flush()
                        latency.append((perf_counter() - start) * 1000)
                else:
                    ids = net(chunks[-1], **args).logits[:, -1].argmax(-1, keepdim=True)
                chunks.append(ids)
            net.pool.flush()
            decode_seconds += perf_counter() - t
            decode_bytes += net.pool.physical_nvme_bytes_read - before
            rows[key] = torch.cat(chunks, 1)[0].tolist()
            expected = prompt.size(1) + tokens - int(not decoder)
            if (len(rows[key]) != tokens or len(cache.entries) != (24 if second else 16)
                    or any(cache.get_seq_length(k) != expected for k in cache.entries)):
                raise RuntimeError("Incomplete continuation or cache")
    total = len(rows) * tokens
    decode_tokens = total - len(rows) * int(not decoder)
    samples = {k: dict(prompt=PROMPTS[k], ids=ids, **diagnostics([ids]),
                       text=tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
               for k, ids in rows.items()}
    return dict(**stats, **diagnostics(rows.values()), samples=samples, tokens=total,
                logical_layers=24 if second else 16, block=block, decoder=decoder,
                tok_s=total / stats["seconds"], decode_tok_s=decode_tokens / decode_seconds,
                ttft_ms=fmean(latency), decode_seconds=decode_seconds, decode_tokens=decode_tokens,
                decode_nvme_bytes=decode_bytes, decode_nvme_mib_per_tok=decode_bytes / MIB / decode_tokens,
                physical_nvme_mib_per_tok=stats["physical_nvme_bytes_read"] / MIB / total)


def choose_decoder(measure):
    trials = [measure(dict(rounds=r, penalty=0.0)) for r in (2, 4)]
    if all(x["adjacent_dup_rate"] >= 0.03 for x in trials):
        trials.append(measure(dict(rounds=4, penalty=2.0)))
    best = min(trials, key=lambda x: (x["adjacent_dup_rate"] >= 0.03, x["adjacent_dup_rate"],
                                      -x["distinct_2"], -x["tok_s"]))
    return trials, best


def gate(before, after):
    if before["decoder"] != after["decoder"] or before["tokens"] != after["tokens"]:
        raise ValueError("Unmatched benchmark arms")
    field = "physical_nvme_mib_per_tok"
    checks = dict(base_retained=after["base_ppl"] <= 1.08 * before["base_ppl"],
                  duplicate_rate=after["adjacent_dup_rate"] < 0.05,
                  wake_improved=after["wake_free_gen_em"] > before["wake_free_gen_em"],
                  nvme_reduced=after[field] < before[field])
    return dict(checks=checks, gate_passed=all(checks.values()),
                base_ppl_change_pct=100 * (after["base_ppl"] / before["base_ppl"] - 1),
                nvme_savings_pct=100 * (1 - after[field] / before[field]),
                targets_met=all(checks.values()) and after["adjacent_dup_rate"] < 0.03
                and after["wake_free_gen_em"] > 0.5)


def candidate_rank(candidate):
    run = candidate["run"]
    return (not candidate["gate"]["targets_met"], -run["wake_free_gen_em"],
            run["physical_nvme_mib_per_tok"], run["adjacent_dup_rate"], run["base_ppl"])


def quality_parameters(model):
    # Stable names independent of requires_grad at the time of serialization.
    include = {id(p) for p in (*model.adapters, model.mask_token, model.offsets,
                               *(g.weight for g in model.routers))}
    return {name: p for name, p in model.named_parameters() if id(p) in include}


def save_quality(model, decoder, applied, weight, path=QUALITY):
    state = {k: p.detach().cpu() for k, p in quality_parameters(model).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model="TravAI-OLMoE-R2D", version=1, backbone=str(MODEL), rank=16, alpha=32,
                    block=B, decoder=decoder, sleep_applied=applied, lambda_io=weight,
                    state_dict=state), path)


@torch.no_grad()
def load_quality(model, path=QUALITY):
    """Restore the complete delta onto a fresh dense backbone, including routers."""
    data = torch.load(path, weights_only=True, map_location="cpu")
    expected = quality_parameters(model)
    state = data["state_dict"]
    if ((data["model"], data["version"], Path(data["backbone"]), data["rank"], data["alpha"],
         data["block"]) != ("TravAI-OLMoE-R2D", 1, MODEL, 16, 32, B)
            or expected.keys() != state.keys()):
        raise ValueError("Incompatible R2D quality checkpoint")
    for key, p in expected.items():
        if p.shape != state[key].shape or p.dtype != state[key].dtype or not torch.isfinite(state[key]).all():
            raise ValueError(f"Invalid R2D tensor {key}")
    for key, p in expected.items():
        p.copy_(state[key])
    model.eval().requires_grad_(False)
    return data["decoder"]


def print_results(report):
    print("\nCondition           PPL  Wake EM    Dup%   MiB/tok  E2E t/s   Dec t/s   Peak MiB")
    for name, run in report["runs"].items():
        print(f"{name:16} {run['base_ppl']:6.2f} {run['wake_free_gen_em']:8.1%} "
              f"{run['adjacent_dup_rate']:7.2%} {run['physical_nvme_mib_per_tok']:9.2f} "
              f"{run['tok_s']:8.2f} {run['decode_tok_s']:9.2f} {run['peak_vram_mib']:10.1f}")
    print("\nLambda    PPL delta     Wake EM      Dup%   MiB/tok   Gate")
    for c in report["sleep"]["sweep"]:
        g, r = c["gate"], c["run"]
        print(f"{c['lambda_io']:6.2f} {g['base_ppl_change_pct']:11.2f}% {r['wake_free_gen_em']:11.1%} "
              f"{r['adjacent_dup_rate']:9.2%} {r['physical_nvme_mib_per_tok']:9.2f}   "
              f"{'PASS' if g['gate_passed'] else 'FAIL'}")
    print("\nExpected              Before                    After")
    pre, post = (report["runs"][key] for key in ("PreSleep_R2D", "PostSleep_R2D"))
    for a, b in zip(pre["wake_predictions"], post["wake_predictions"], strict=True):
        print(f"{a['expected']:21} {a['generated']!r:25} {b['generated']!r}")
    for name, run in report["runs"].items():
        for topic, sample in run["samples"].items():
            print(f"\n[{name} / {topic}]\n{sample['text']}")
    print(f"\nGate passed={report['gate_passed']}  targets met={report['targets_met']}  "
          f"selected lambda={report['selected_lambda_io']}  elapsed={report['elapsed_seconds']:.1f}s")


def experiment(model, tokenizer, tokens, report):
    net, pool = model.net, model.net.pool
    train, base, held = corpus(tokenizer, ADAPT_STEPS * 2 + 60, LENGTH)
    rows = [(ids, 0) for ids in train]
    replay = rows[ADAPT_STEPS * 2:]
    wake, questions, texts = wake_data(tokenizer, model.device)
    prompts = {}
    for key, content in PROMPTS.items():
        chat = tokenizer.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                             add_generation_prompt=True)
        prompts[key] = torch.tensor([tokenizer.encode(chat, add_special_tokens=False)], device=model.device)
    report.update(held_out_files=held, wake_prompt_ids=questions.tolist(), prompt_order=list(prompts),
                  tokens_per_prompt=tokens, training_memory={})
    memory = report["training_memory"]
    pad = tokenizer.pad_token_id
    with pool.training_bank() as memory["adapt"]:
        report["adaptation"] = adapt(model, rows, pad)

    def measure(decoder, second=True):
        run = generate(model, tokenizer, prompts, tokens, decoder, second)
        print(f"{decoder or ('AR R2' if second else 'AR R1')}  dup={run['adjacent_dup_rate']:.3%}  "
              f"{run['physical_nvme_mib_per_tok']:.2f} MiB/tok  {run['tok_s']:.2f} tok/s", flush=True)
        return run

    def quality(run, second=True, validation=None):
        run.update(validation or base_ppl(model, base, second))
        run.update(wake_qa(model, tokenizer, questions, texts, run["decoder"], second))
        return run

    runs = report["runs"] = {}
    runs["AR_R1"] = quality(measure(None, False), False)
    validation = base_ppl(model, base, True)
    runs["AR_R2"] = quality(measure(None), validation=validation)
    report["decoder_trials"], pre = choose_decoder(measure)
    runs["PreSleep_R2D"] = quality(pre, validation=validation)
    decoder = pre["decoder"]
    initial = snapshot(model)
    save_quality(model, decoder, False, None)
    sleep = report["sleep"] = {}
    with pool.training_bank() as memory["A"]:
        sleep["A"] = consolidate(model, replay, wake, pad)
    sleep["after_A"] = dict(**base_ppl(model, base, True),
                            **wake_qa(model, tokenizer, questions, texts, decoder))
    examples, hot, sleep["profile"] = routing_examples(model, replay, decoder)
    post_a = snapshot(model)
    # Train together to amortize staging, release all optimizer/bank tensors
    # before comparing candidates on identical cold, unbuffered sessions.
    sweep = sleep["sweep"] = []
    states = []
    with pool.training_bank() as memory["B"]:
        for weight in LAMBDAS:
            restore(post_a)
            training = compress(model, examples, hot, weight)
            states.append(snapshot(model))
            sweep.append(dict(lambda_io=weight, training=training))
    del examples, hot
    for state, candidate in zip(states, sweep, strict=True):
        restore(state)
        run = candidate["run"] = quality(measure(decoder))
        candidate["gate"] = gate(pre, run)
    passed = [i for i, c in enumerate(sweep) if c["gate"]["gate_passed"]]
    if passed:
        winner = min(passed, key=lambda i: candidate_rank(sweep[i]))
        restore(states[winner])
        post = sweep[winner]["run"]
        selected = sweep[winner]["lambda_io"]
    else:
        restore(initial)
        post = quality(measure(decoder))
        selected = None
    runs["PostSleep_R2D"] = post
    report.update(gate_passed=bool(passed), selected_lambda_io=selected, rolled_back=not passed,
                  targets_met=bool(passed) and gate(pre, post)["targets_met"],
                  final_comparison=gate(pre, post))
    if passed:
        save_quality(model, decoder, True, selected)
    load_quality(model)


def benchmark(tokens):
    start = perf_counter()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires BF16 CUDA and Windows direct I/O")
    volume = verify_nvme_volume(PACKED, require_nvme=True)
    if (volume["drive"] != "C:" or "SAMSUNG SSD 980 PRO" not in volume["friendly_name"].upper()
            or PACKED.stat().st_size != PACKED_BYTES or not DIRECT_FLAGS & FILE_FLAG_NO_BUFFERING
            or HOT * 16 > CAPACITY):
        raise RuntimeError(f"Unexpected direct NVMe geometry or source {volume}")
    torch.manual_seed(SEED)
    device = torch.device("cuda", torch.cuda.current_device())
    budget(device, INFER_LIMIT)
    extension = load_extension()
    backbone, tokenizer, version = load_backbone(device)
    report = dict(model="TravAI-OLMoE-R2D", seed=SEED, backbone=str(MODEL), checkpoint=str(QUALITY),
                  initial_checkpoint=str(CHECKPOINT), gpu=torch.cuda.get_device_name(device),
                  torch=str(torch.__version__), cuda=torch.version.cuda, transformers=version,
                  extension=extension.__file__, packed_path=str(PACKED), nvme_volume=volume,
                  direct_flags=DIRECT_FLAGS, file_flag_no_buffering=True, capacity=CAPACITY, qd=8,
                  cache_mib=CAPACITY * ROW_BYTES / MIB, inference_limit_bytes=INFER_LIMIT,
                  training_limit_bytes=TRAIN_LIMIT, top_k=K, hot_per_layer=HOT, facts=FACTS,
                  train_forms=TRAIN_FORMS, test_form=TEST_FORM, wake_budget=QA_BUDGET,
                  config=dict(length=LENGTH, adapt_steps=ADAPT_STEPS, stage_a=A_STEPS,
                              stage_b=B_STEPS, lambda_io=LAMBDAS, temperature=0),
                  protocol=[
                      "Temporary GPU INT4 training bank, differentiable checkpointed PyTorch experts. "
                      "Every evaluation uses only 320 slots, a fresh global LRU and fused W4A16.",
                      "Adapt and A use 0.4 causal CE + 0.6 masked CE. A adds 0.25 pre-Sleep replay KL.",
                      "B replays post-A prefix KV and actual denoising rounds. Anchor is post-A LM KL "
                      "at all four slots. Hot sets use only masked-call routes, including both loops.",
                      "Fixed continuation lengths including EOS. End-to-end includes prefill and clean "
                      "commits. Decode excludes prompt and first AR token. TTFT includes first block.",
                      "MiB/tok uses unbuffered ReadFile bytes / generated tokens, including prefill. "
                      "SSD firmware caches cannot be observed. VRAM peaks exclude CUDA context.",
                      "PPL uses held-out causal targets. Wake EM uses generated first lines with only "
                      "edge whitespace stripped. No answer tokens, lengths or choices are supplied.",
                      "Decoder selection and Sleep gating reuse the evaluation set. These are selection "
                      "metrics, not independent estimates of generalization.",
                      "Prefer candidates meeting both quality targets, then higher EM, lower total "
                      "MiB/tok, fewer duplicates and lower PPL. No passing candidate restores pre-Sleep.",
                  ])
    with QualityPool(PACKED, device, capacity=CAPACITY, qd=8) as pool:
        if (pool.slots.nbytes != 990 * MIB or pool.volume != volume or pool.store.rows
                or not pool.host.is_pinned() or pool.host.nbytes != 8 * ROW_BYTES):
            raise RuntimeError("Unexpected direct pool or staging geometry")
        pool.fields = pool_views(pool.slots)
        net = RecurrentOLMoE(backbone, pool)
        if not load_adapters(net, CHECKPOINT, MODEL):
            raise FileNotFoundError(CHECKPOINT)
        model = R2D(net).eval().requires_grad_(False)
        print(f"Loaded {CHECKPOINT.name} on {report['gpu']}", flush=True)
        experiment(model, tokenizer, tokens, report)
    report["elapsed_seconds"] = perf_counter() - start
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print_results(report)
    print(f"Saved {QUALITY} and {REPORT}")


def self_test():
    """Synthetic CPU checks. No local model, disk checkpoint or CUDA extension."""
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    for block in (2, 4):
        masks = random_masks(1024, LENGTH, block, "cpu").view(-1, block)
        assert set(masks.sum(-1).tolist()) == set(range(1, block + 1))
        assert torch.unique(masks, dim=0).size(0) == 2**block - 1

    class FakeModel:
        def __init__(self):
            self.counts = []

        def masked(self, ids, pending, block, cache):
            self.counts.append(pending.sum(1).tolist())
            logits = torch.zeros(*ids.shape, 8)
            logits[:, :, 1] = 1.0
            logits[:, :, 2] = 0.9
            return logits

        def net(self, ids, past_key_values, logits_to_keep):
            for key in LOGICAL_LAYERS:
                past_key_values.update(ids[:, None, :, None], ids[:, None, :, None], key)

    for rounds in (2, 4):
        model = FakeModel()
        prev = torch.tensor([1, 2])
        raw = decode_block(model, LogicalLayerKVCache(), prev, rounds)
        assert (raw == 1).all()
        assert model.counts == [[n, n] for n in range(4, 0, -4 // rounds)]
        penalized = decode_block(model, LogicalLayerKVCache(), prev, rounds, 2.0)
        assert (penalized[:, 0] != prev).all()
    scores = torch.randn(24, 16, 64, requires_grad=True)
    hot = torch.arange(64)[None, None, :] < HOT
    io, cold = concentration(scores, hot)
    io.backward()
    assert 0 < cold < 1 and scores.grad.isfinite().all()
    assert (scores.grad.abs().sum((1, 2)) > 0).all()
    before = dict(decoder=dict(rounds=4, penalty=0), tokens=64, base_ppl=10,
                  wake_free_gen_em=0.25, adjacent_dup_rate=0.02, physical_nvme_mib_per_tok=100)
    after = dict(before, base_ppl=10.8, wake_free_gen_em=0.625, physical_nvme_mib_per_tok=99)
    assert gate(before, after)["targets_met"]
    for k, v in (("base_ppl", 10.81), ("adjacent_dup_rate", 0.05), ("wake_free_gen_em", 0.25),
                 ("physical_nvme_mib_per_tok", 100)):
        assert not gate(before, {**after, k: v})["gate_passed"]
    assert not gate(before, dict(after, wake_free_gen_em=0.5))["targets_met"]
    assert not gate(before, dict(after, adjacent_dup_rate=0.03))["targets_met"]
    for rate, expected in ((0.03, 3), (0.02, 2)):
        trials, _ = choose_decoder(lambda d: dict(decoder=d, adjacent_dup_rate=rate, distinct_2=1, tok_s=1))
        assert len(trials) == expected and all(t["decoder"]["penalty"] == 0 for t in trials[:2])
    print("PASS  Mask coverage, B4 reveals, KV commits, routing gradients, decoder fallback and gate edges")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Synthetic CPU checks only")
    parser.add_argument("--tokens", type=int, default=32, help="Fixed tokens per Python and English prompt")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.tokens < B or args.tokens % B:
        parser.error("--tokens must be a positive multiple of four")
    else:
        benchmark(args.tokens)
