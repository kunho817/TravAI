"""Phase 11. Frozen two-loop KV verification with shared LRU expert storage.

Run with --self-test for FP32 CPU tests. The default run trains on CUDA and
writes results/phase11_kv_loopd_report.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import run_phase10_validation as phase10
from experiments import run_phase9_loopd as phase9
from travai.block_diffusion import LoopedBlockDiffusionMoE as Model
from travai.config import DATA_DIR, RESULTS_DIR, ModelConfig, StorageConfig
from travai.model import KVCache
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import save_report

SEED, AR_STEPS, ALIGN_STEPS = 2026, 400, 200
PROMPT_LEN, TARGET_LEN, K = 64, 32, 4
N_PROMPTS, MASK_ID = 16, 3
METHODS = (
    "0_FullPrefix_AR", "1_KVCached_AR", "2_KVCached_PromptLookup",
    "3_KVCached_LoopD_FullNVMe", "4_KVCached_LoopD_CacheOnly", "5_KVCached_LoopD_AutoK",
)
FULL, KV, LOOKUP, LOOPD, CACHE_ONLY, AUTO = METHODS


class VerificationCache:
    """One arena per recurrent block invocation, indexed by original request ID.

    Only committed entries are written into the arenas. Speculative K/V stay
    separate until commit, so rollback simply discards the unused suffix.
    """

    def __init__(self, model: Model, prompts: Tensor):
        self.model = model
        self.device = prompts.device
        self.lengths = [prompts.size(1)] * len(prompts)
        prefill: list[KVCache] = []
        out = model._run(prompts, loops=2, caches=prefill)
        self.first = phase9.greedy(out.logits[:, -1]).tolist()
        self.slots: dict[tuple[int, int], KVCache] = {}
        self.pending: dict[tuple[int, int], KVCache] = {}
        for index, (k, v) in enumerate(prefill):
            # Time-major within each row for indexed commits of ragged spans.
            shape = (len(prompts), model.config.max_seq_len, k.size(1), k.size(3))
            keys, values = k.new_zeros(shape), v.new_zeros(shape)
            keys[:, :prompts.size(1)] = k.transpose(1, 2)
            values[:, :prompts.size(1)] = v.transpose(1, 2)
            self.slots[divmod(index, len(model.blocks))] = keys, values

    def verify(self, live: list[int], suffixes: list[list[int]]) -> Tensor:
        """Score [last committed ID, proposals...] once, leaving the KV update staged."""
        if self.pending or not live or len(live) != len(suffixes):
            raise ValueError("Expected one suffix per active request and no open transaction")
        lengths = [len(row) for row in suffixes]
        past = [self.lengths[i] for i in live]
        if min(lengths) < 1 or max(n + w for n, w in zip(past, lengths)) > self.model.config.max_seq_len:
            raise ValueError("Invalid incremental suffix length")
        self.live, self.widths = live, lengths
        batch, width, history = len(live), max(lengths), max(past)
        ids = torch.tensor([s + [0] * (width - len(s)) for s in suffixes], device=self.device)
        rows = torch.tensor(live, device=self.device)
        offsets = torch.tensor(past, device=self.device)[:, None]
        steps = torch.arange(width, device=self.device)
        positions = (offsets + steps).clamp_max(self.model.config.max_seq_len - 1)
        # Layout for SDPA is [valid history, padding, new tokens]. Real
        # queries can never attend to a padded history or future proposal.
        history_mask = torch.arange(history, device=self.device) < offsets
        causal = steps[None, :] <= steps[:, None]
        visible = torch.cat((history_mask[:, None, :].expand(-1, width, -1),
                             causal.expand(batch, -1, -1)), dim=-1)[:, None]
        x = self.model.token_emb(ids) + self.model.pos_emb(positions)
        with phase10.valid_expert_rows(self.model, lengths, width):
            for loop in range(2):
                x = x + self.model.loop_emb.weight[loop]
                for layer, block in enumerate(self.model.blocks):
                    qkv = block.qkv(block.attn_norm(x))
                    q, k, v = qkv.view(batch, width, 3, block.n_heads, block.head_dim).unbind(2)
                    key = loop, layer
                    self.pending[key] = k, v
                    old_k, old_v = self.slots[key]
                    keys = torch.cat((old_k[rows, :history], k), dim=1)
                    values = torch.cat((old_v[rows, :history], v), dim=1)
                    attn = F.scaled_dot_product_attention(
                        q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
                        attn_mask=visible,
                    )
                    x = x + block.out_proj(attn.transpose(1, 2).reshape_as(x))
                    mixed, _, _ = block.moe(block.moe_norm(x))
                    x = x + mixed
        return self.model.lm_head(self.model.norm(x))

    def commit(self, counts: list[int]) -> None:
        """Keep the pending input plus m matches. The bonus is next step's input."""
        if (not self.pending or len(counts) != len(self.live)
                or any(not 1 <= n <= w for n, w in zip(counts, self.widths))):
            raise ValueError("Invalid accepted prefix")
        entries = [(j, t, i, self.lengths[i] + t)
                   for j, (i, n) in enumerate(zip(self.live, counts)) for t in range(n)]
        src, step, dst, pos = torch.tensor(entries, device=self.device).unbind(1)
        for key, (k, v) in self.pending.items():
            keys, values = self.slots[key]
            keys[dst, pos] = k[src, step]
            values[dst, pos] = v[src, step]
        self.pending.clear()
        for i, count in zip(self.live, counts):
            self.lengths[i] += count


@dataclass
class AutoK:
    """Track each width separately, using wall time per active request."""

    acceptance: dict[int, float] = field(default_factory=dict)
    verify_sec: dict[int, float] = field(default_factory=dict)
    draft_ratio: dict[int, float] = field(default_factory=dict)
    last_seen: dict[int, int] = field(default_factory=dict)
    step: int = 0

    @staticmethod
    def ema(old: float, new: float) -> float:
        return 0.7 * old + 0.3 * new

    def choose(self, remaining: int) -> int:
        if 0 not in self.verify_sec:
            return 0  # Calibrate with a real incremental step, never with prefill.
        best, score = 0, 1.0
        for k in (2, 4):
            if remaining <= k:
                continue
            # Start with a half-price draft. Reconsider stale timings as the
            # active batch shrinks, retaining the measured acceptance rate.
            verify, draft = 1.0, 0.5
            if k in self.last_seen and self.step - self.last_seen[k] < 8:
                verify = self.verify_sec[k] / self.verify_sec[0]
                draft = self.draft_ratio[k]
            gain = (1 + self.acceptance.get(k, 0.5) * k) / (verify * (1 + draft))
            if gain > score:
                best, score = k, gain
        return best

    def observe(self, k: int, accepted: int, batch: int, draft: float, verify: float) -> None:
        self.step += 1
        cost = verify / batch
        self.verify_sec[k] = self.ema(self.verify_sec.get(k, cost), cost)
        self.last_seen[k] = self.step
        if not k:
            return
        rate = accepted / (batch * k)
        self.acceptance[k] = self.ema(self.acceptance.get(k, rate), rate)
        ratio = draft / verify
        self.draft_ratio[k] = self.ema(self.draft_ratio.get(k, ratio), ratio)


def propose(
    method: str, drafter: Model, store: NVMeExpertStore,
    prefixes: list[list[int]], widths: list[int],
) -> list[list[int]]:
    """Mask router logits only during the one-loop masked-block forward."""
    if method == LOOKUP:
        return [phase10.prompt_lookup(p, w) if w else [] for p, w in zip(prefixes, widths)]
    active = [i for i, w in enumerate(widths) if w]
    guesses: list[list[int]] = [[] for _ in prefixes]
    if not active:
        return guesses
    with ExitStack() as hooks:
        if method in (CACHE_ONLY, AUTO):
            for block in drafter.blocks:
                moe = block.moe
                resident = store.cached_experts_for_layer(moe.layer_idx)
                if not resident:
                    return guesses  # Global LRU can empty a layer even after prefill.
                if len(resident) < moe.top_k:
                    hooks.enter_context(patch.object(moe, "top_k", len(resident)))
                unavailable = torch.tensor(
                    [e not in resident for e in range(moe.num_experts)],
                    device=moe.router.weight.device,
                )

                def restrict(_router, _args, scores, mask=unavailable):
                    return scores.masked_fill(mask, -torch.inf)

                hooks.enter_context(moe.router.register_forward_hook(restrict))
        rows = [prefixes[i] for i in active]
        masks = [[MASK_ID] * widths[i] for i in active]
        size = max(len(p) + len(m) for p, m in zip(rows, masks))
        outputs = phase10.predictions(drafter, rows, masks, size, draft=True)
        for i, tokens in zip(active, outputs):
            guesses[i] = tokens[:widths[i]]
    return guesses


@dataclass
class DecodeStats:
    accepted: int = 0
    proposed: int = 0
    calls: int = 0
    batches: int = 0
    draft_nvme_bytes: int = 0
    verify_nvme_bytes: int = 0
    draft_sec: float = 0.0
    verify_sec: float = 0.0
    elapsed_sec: float = 0.0
    ttft_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    widths: Counter[int] = field(default_factory=Counter)
    empty_layer_fallbacks: int = 0


@torch.inference_mode()
def generate(
    verifier: Model, drafter: Model, store: NVMeExpertStore, prompts: Tensor, method: str,
    target_len: int = TARGET_LEN,
) -> tuple[list[list[int]], DecodeStats]:
    """Synchronous batch, independent acceptance and rollback per request."""
    if method not in METHODS or verifier.training or drafter.training:
        raise ValueError("Expected a known method and models in eval mode")
    if prompts.ndim != 2 or not prompts.numel() or target_len < 1:
        raise ValueError("Expected nonempty prompts and a positive generation budget")
    size = prompts.size(1) + target_len
    if size > verifier.config.max_seq_len:
        raise ValueError("Request exceeds the context window")
    device = prompts.device
    stats = DecodeStats(calls=len(prompts), batches=1)
    controller = AutoK()
    before = store.nvme_bytes_read
    start = phase9.clock(device)
    rows = prompts.tolist()
    if method == FULL:
        first = phase9.greedy(verifier(prompts, mode="causal", num_loops=2).logits[:, -1]).tolist()
        cache = None
    else:
        cache = VerificationCache(verifier, prompts)
        first = cache.first
    for row, token in zip(rows, first):
        row.append(token)
    previous = phase9.clock(device)
    stats.verify_nvme_bytes = store.nvme_bytes_read - before
    stats.verify_sec = previous - start
    stats.ttft_ms = stats.verify_sec * 1000

    while live := [i for i, row in enumerate(rows) if len(row) < size]:
        prefixes = [rows[i] for i in live]
        remaining = [size - len(p) for p in prefixes]
        if method == AUTO:
            # A single K per forward lets us attribute its actual cost to K.
            widths = [controller.choose(min(remaining))] * len(live)
        else:
            # Reserve one output slot for the correction or all-match bonus.
            widths = [0 if method in (FULL, KV) else min(K, n - 1) for n in remaining]
        before = store.nvme_bytes_read
        guesses = [[] for _ in live]
        draft_sec = 0.0
        if any(widths):
            draft_start = phase9.clock(device)
            guesses = propose(method, drafter, store, prefixes, widths)
            draft_sec = phase9.clock(device) - draft_start
            stats.draft_sec += draft_sec
            draft_bytes = store.nvme_bytes_read - before
            stats.draft_nvme_bytes += draft_bytes
            if method != LOOPD and draft_bytes:
                raise AssertionError(f"{method} draft read {draft_bytes} bytes")
            if not any(guesses):
                stats.empty_layer_fallbacks += 1
        verify_start = phase9.clock(device)
        before = store.nvme_bytes_read
        if cache is None:
            ids = torch.tensor(prefixes, device=device)
            scores = verifier(ids, mode="causal", num_loops=2).logits[:, -1:]
        else:
            if any(cache.lengths[i] != len(rows[i]) - 1 for i in live):
                raise AssertionError("KV offset drift")
            suffixes = [[p[-1], *g] for p, g in zip(prefixes, guesses)]
            scores = cache.verify(live, suffixes)
        exact = phase9.greedy(scores).tolist()
        counts = []
        for prefix, guess, tokens in zip(prefixes, guesses, exact):
            matched = 0
            for proposed, actual in zip(guess, tokens):
                if proposed != actual:
                    break
                matched += 1
            counts.append(matched + 1)
            prefix.extend(tokens[:matched + 1])
        if cache is not None:
            cache.commit(counts)
        now = phase9.clock(device)
        verify_sec = now - verify_start
        stats.verify_sec += verify_sec
        stats.verify_nvme_bytes += store.nvme_bytes_read - before
        stats.calls += len(live)
        stats.batches += 1
        actual_widths = [len(g) for g in guesses]
        stats.widths.update(actual_widths)
        accepted = sum(counts) - len(live)
        proposed = sum(actual_widths)
        stats.accepted += accepted
        stats.proposed += proposed
        if method == AUTO:
            k = actual_widths[0]
            controller.observe(k, accepted, len(live), draft_sec,
                               verify_sec if k else verify_sec + draft_sec)
        stats.itl_ms.extend([(now - previous) * 1000] * len(live))
        stats.itl_ms.extend([0.0] * accepted)
        previous = now
    stats.elapsed_sec = phase9.clock(device) - start
    return [row[prompts.size(1):] for row in rows], stats


def measure(
    verifier: Model, drafter: Model, store: NVMeExpertStore, prompts: Tensor,
    method: str, warm: bool, target_len: int,
) -> dict[str, Any]:
    store.clear_vram_cache()
    if warm:
        # Same untimed, deterministic LRU history for all six methods. Discard
        # the priming KV state and measure a fresh prefill in both regimes.
        generate(verifier, drafter, store, prompts, KV, target_len=min(2, target_len))
    store.reset_stats()
    rows, stats = generate(verifier, drafter, store, prompts, method, target_len)
    io = store.get_stats()
    total = len(prompts) * target_len
    if (len(rows) != len(prompts) or any(len(r) != target_len for r in rows)
            or len(stats.itl_ms) != total - len(rows) or stats.calls + stats.accepted != total):
        raise AssertionError("Incomplete generation or timing trace")
    if stats.draft_nvme_bytes + stats.verify_nvme_bytes != io["nvme_bytes_read"]:
        raise AssertionError("Unattributed expert reads")
    scale = 1024**2 * total
    row = dict(
        continuation_ids=rows, total_tokens=total,
        distinct_2=fmean(len(set(zip(r, r[1:]))) / max(1, target_len - 1) for r in rows),
        top1_repeat_ratio=fmean(max(Counter(r).values()) / target_len for r in rows),
        unique_continuations=len(set(map(tuple, rows))),
        accepted_tokens=stats.accepted, proposed_tokens=stats.proposed,
        acceptance_rate=stats.accepted / stats.proposed if stats.proposed else 0.0,
        mean_tokens_per_verify=total / stats.calls, verify_calls=stats.calls,
        verify_batches=stats.batches, store_stats=io, hit_rate=io["hit_rate"],
        draft_nvme_bytes=stats.draft_nvme_bytes, verify_nvme_bytes=stats.verify_nvme_bytes,
        nvme_mib_per_tok=io["nvme_bytes_read"] / scale,
        draft_nvme_mib_per_tok=stats.draft_nvme_bytes / scale,
        verify_nvme_mib_per_tok=stats.verify_nvme_bytes / scale,
        empty_layer_fallback_batches=stats.empty_layer_fallbacks,
        draft_sec=stats.draft_sec, verify_sec=stats.verify_sec, elapsed_sec=stats.elapsed_sec,
        tok_s=total / stats.elapsed_sec, ttft_ms=stats.ttft_ms,
        itl_p95_ms=torch.tensor(stats.itl_ms, dtype=torch.float64).quantile(0.95).item()
        if stats.itl_ms else 0.0,
    )
    if method == AUTO:
        choices = sum(stats.widths.values())
        row["k_distribution"] = {
            f"pct_k{k}": 100.0 * stats.widths[k] / max(1, choices) for k in (0, 2, 4)
        }
    return row


def check_parity(label: str, row: dict, reference: dict, threshold: float) -> float:
    actual, expected = row["continuation_ids"], reference["continuation_ids"]
    errors = [(i, j, a, b) for i, (x, y) in enumerate(zip(actual, expected, strict=True))
              for j, (a, b) in enumerate(zip(x, y, strict=True)) if a != b]
    pct = 100 * (1 - len(errors) / row["total_tokens"])
    if pct < threshold:
        raise AssertionError(f"{label}: {pct:.3f}% < {threshold}% parity, "
                             f"first (prompt, index, actual, expected)={errors[0]}")
    return pct


def benchmark(
    verifier: Model, drafter: Model, store: NVMeExpertStore, prompts: Tensor,
    target_len: int = TARGET_LEN,
) -> dict[str, Any]:
    threshold = 96.0 if verifier.token_emb.weight.dtype == torch.float16 else 100.0
    results = {}
    for regime in ("cold_cache", "warm_cache"):
        warm = regime == "warm_cache"
        full = measure(verifier, drafter, store, prompts, FULL, warm, target_len)
        kv = measure(verifier, drafter, store, prompts, KV, warm, target_len)
        kv["exact_match_vs_full_ar"] = check_parity(f"{regime} {KV} vs {FULL}", kv, full, threshold)
        conditions = {FULL: full, KV: kv}
        for label in METHODS:
            if label not in conditions:
                conditions[label] = measure(verifier, drafter, store, prompts, label, warm, target_len)
            item = conditions[label]
            item["exact_match_vs_kv_ar"] = check_parity(
                f"{regime} {label} vs {KV}", item, kv, threshold,
            )
            item["speedup_vs_full_ar"] = item["tok_s"] / full["tok_s"]
            item["speedup_vs_kv_ar"] = item["tok_s"] / kv["tok_s"]
            print(f"{regime} {label:28} parity={item['exact_match_vs_kv_ar']:.2f}% "
                  f"distinct-2={item['distinct_2']:.3f} tok/s={item['tok_s']:.1f} "
                  f"vs KV={item['speedup_vs_kv_ar']:.2f}x "
                  f"draft bytes={item['draft_nvme_bytes']}", flush=True)
        results[regime] = conditions
    return results


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use BF16-capable CUDA for training, or --self-test for CPU checks")
    from experiments import run_phase5b_nlp_dloop as nlp

    start = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    config = ModelConfig(
        vocab_size=4096, max_seq_len=PROMPT_LEN + TARGET_LEN, d_model=512, n_heads=8,
        n_layers=2, num_experts=32, top_k=2, d_ff=2048, default_loops=2, dtype="float32",
    )
    storage = StorageConfig(
        store_dir=str(DATA_DIR / "experts" / "phase11_kv_loopd"), max_vram_experts=32,
        eviction_policy="lru", dtype="float16", pinned_buffer=True, record_io_trace=False,
    )
    tok, data = nlp.load_data(device)
    prompts = data["wake_new_eval"][:N_PROMPTS, :PROMPT_LEN]
    if prompts.shape != (N_PROMPTS, PROMPT_LEN) or nlp.MASK_ID != MASK_ID:
        raise ValueError("Incomplete Wake evaluation set or incompatible tokenizer")
    gpu = torch.cuda.get_device_name(device)
    print(f"Phase 11 | {gpu} | seed {SEED} | FP16 NVMe LRU 32/64", flush=True)
    torch.manual_seed(SEED)
    verifier = Model(config).to(device)
    ar = phase9.train(verifier, data, stage="ar", steps=AR_STEPS, lr=1e-3)
    verifier.eval().requires_grad_(False)
    print(f"Frozen verifier, aligning separate one-loop draft for {ALIGN_STEPS} steps", flush=True)
    drafter, alignment = phase10.adapt_drafter(
        verifier, data["wake_new_train"], SEED, steps=ALIGN_STEPS,
    )
    store = NVMeExpertStore(storage)
    verifier.export_experts_to_store(store, free_vram=True)
    verifier.half()
    phase10.attach_store(drafter, store)
    # Use the same SDPA backend for full, single-query and masked multi-query
    # attention. Math SDPA keeps FP16 intermediates in FP32 for stable routing.
    with sdpa_kernel(SDPBackend.MATH):
        before = phase10.verifier_probe(verifier, prompts[:2])
        conditions = benchmark(verifier, drafter, store, prompts)
        frozen_diff = phase10.check_frozen(before, phase10.verifier_probe(verifier, prompts[:2]))
    for group in conditions.values():
        for row in group.values():
            row["sample_text"] = tok.decode(row["continuation_ids"][0], skip_special_tokens=False)
    baseline = conditions["cold_cache"][KV]
    if baseline["distinct_2"] < 0.65 or baseline["unique_continuations"] < N_PROMPTS:
        print(f"Check generation diversity: Distinct-2={baseline['distinct_2']:.3f}, "
              f"unique={baseline['unique_continuations']}/{N_PROMPTS}", flush=True)
    report = dict(
        seed=SEED, gpu=gpu, torch_version=str(torch.__version__), model=config.to_dict(),
        storage=storage.to_dict(), split_sizes={key: len(v) for key, v in data.items()},
        corpora=dict(base="TinyShakespeare", wake="WikiText-2 valid + test",
                     tokenizer="BPE-4096", split_seed=nlp.SEED),
        training=dict(ar=ar, draft_alignment=alignment), frozen_nvme_max_diff=frozen_diff,
        prompt_ids=prompts.tolist(), conditions=conditions,
        protocol=dict(
            prompt_len=PROMPT_LEN, target_len=TARGET_LEN, batch_size=N_PROMPTS, k=K,
            training="Freeze after Base AR. Align separate one-loop LoRA on Wake training "
                     "data using frozen teacher logits. Both branches share read-only FFNs.",
            decoding="Greedy IDs >= 5, FP16 math SDPA, two-loop verifier. Prefill emits one "
                     "token. Subsequent passes verify the pending token and up to K proposals.",
            cache="32 expert slots globally across 64 experts. Cold starts empty. Warm primes "
                  "the LRU with two KV AR outputs per prompt. Each run starts with fresh KV.",
            io="Raw expert file reads including OS cache hits. Verification includes prefill. "
               "Cache-only drafts can refresh LRU hits. Empty layers fall back to K=0.",
            parity="Token match percentages, minimum 99.5% FP16 and 100% FP32.",
            acceptance_rate="Matched prefix IDs / proposed IDs. Zero for AR.",
            mean_tokens_per_verify="Generated IDs / request-level calls including prefill.",
            auto_k="One width per batch. Calibrate on KV AR, maximize expected tokens per "
                   "cost using per-width EMAs (alpha 0.3). Revisit timings after 8 steps.",
            k_distribution="Percent of post-prefill request steps by actual proposal width.",
            timing="Synchronized wall time. Batch throughput, mean first delivery, pooled "
                   "per-request ITL p95 with zero gaps within a burst. Priming is excluded.",
            diversity="Mean per-row distinct bigram fraction and most frequent token fraction. "
                      "Unique continuations counts distinct complete ID sequences.",
        ),
        elapsed_sec=time.perf_counter() - start,
    )
    path = RESULTS_DIR / "phase11_kv_loopd_report.json"
    save_report(report, path)
    print(f"Saved {path} in {report['elapsed_sec']:.1f}s", flush=True)


@torch.inference_mode()
def check_transactions(model: Model, prompts: Tensor) -> None:
    """Check every logit and cache tensor through rejection, bonus and row removal."""
    state = VerificationCache(model, prompts)
    prefixes = prompts.tolist()
    if set(state.slots) != {(0, 0), (0, 1), (1, 0), (1, 1)}:
        raise AssertionError("Missing per-loop KV state")
    for live, widths, keep in (
        ([0, 1, 2], [5, 5, 5], [1, 3, 5]),
        ([2, 0], [1, 4], [1, 2]),
        ([0, 2], [1, 1], [1, 1]),
    ):
        inputs = [torch.randint(5, model.config.vocab_size, (n,)).tolist() for n in widths]
        scores = state.verify(live, inputs)
        for j, (i, suffix, count) in enumerate(zip(live, inputs, keep)):
            ids = torch.tensor([prefixes[i] + suffix])
            ref = model(ids, mode="causal", num_loops=2).logits[0, -len(suffix):]
            torch.testing.assert_close(scores[j, :len(suffix)], ref, rtol=1e-5, atol=2e-6)
            prefixes[i].extend(suffix[:count])
        state.commit(keep)
        for i, prefix in enumerate(prefixes):
            reference: list[KVCache] = []
            model._run(torch.tensor([prefix]), loops=2, caches=reference)
            if state.lengths[i] != len(prefix):
                raise AssertionError("Rollback retained the wrong length")
            for index, pair in enumerate(reference):
                for arena, truth in zip(state.slots[divmod(index, 2)], pair):
                    torch.testing.assert_close(arena[i, :len(prefix)], truth[0].transpose(0, 1),
                                               rtol=1e-5, atol=2e-6)
                    if arena[i, len(prefix):].count_nonzero():
                        raise AssertionError("Rejected KV escaped staging")


def self_test() -> None:
    """Small real FP32 file-backed store, no training, downloads or CUDA."""
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    config = ModelConfig(vocab_size=23, max_seq_len=26, d_model=24, n_heads=3,
                         n_layers=2, d_ff=48, num_experts=4, top_k=2,
                         default_loops=2, dtype="float32")
    verifier = Model(config).eval().requires_grad_(False)
    prompts = torch.randint(5, config.vocab_size, (4, 12))
    check_transactions(verifier, prompts[:3])
    drafter = phase10.fork_dense(verifier)
    drafter.lm_head.weight.neg_()
    with TemporaryDirectory() as temp:
        store = NVMeExpertStore(StorageConfig(
            store_dir=temp, max_vram_experts=6, dtype="float32", pinned_buffer=False,
        ))
        verifier.export_experts_to_store(store)
        for block in drafter.blocks:
            block.moe.w1 = block.moe.w2 = None
            block.moe.store, block.moe.mode = store, "nvme_tiered"
        before = phase10.verifier_probe(verifier, prompts)
        store.clear_vram_cache()
        store.reset_stats()
        if propose(CACHE_ONLY, drafter, store, prompts.tolist(), [4] * 4) != [[]] * 4:
            raise AssertionError("Empty LRU should fall back to K=0")
        if store.nvme_bytes_read:
            raise AssertionError("Cold draft performed I/O")
        for layer in range(2):
            store.fetch_expert(layer, 0, "cpu")
        store.reset_stats()
        single = propose(CACHE_ONLY, drafter, store, prompts.tolist(), [4] * 4)
        if (store.nvme_bytes_read or store.hit_count != 2 or any(len(g) != 4 for g in single)
                or any(b.moe.top_k != 2 for b in drafter.blocks)):
            raise AssertionError("Single-resident masking or top-k restoration failed")
        results = benchmark(verifier, drafter, store, prompts, target_len=14)
        for group in results.values():
            if not group[LOOPD]["draft_nvme_bytes"]:
                raise AssertionError("Unrestricted draft never exercised file reads")
            for label in (CACHE_ONLY, AUTO):
                if group[label]["draft_nvme_bytes"] or not group[label]["proposed_tokens"]:
                    raise AssertionError(f"{label} needs real proposals and zero draft reads")
            if abs(sum(group[AUTO]["k_distribution"].values()) - 100) > 1e-6:
                raise AssertionError("Incomplete AutoK accounting")
        phase10.check_frozen(before, phase10.verifier_probe(verifier, prompts))
        # Force full acceptance on one row and immediate rejection on another.
        verifier.lm_head.weight.zero_()
        mixed = torch.tensor([[5, 5], [6, 6]])
        rows, stats = generate(verifier, drafter, store, mixed, LOOKUP, target_len=8)
        if rows != [[5] * 8] * 2 or stats.accepted != 9 or stats.calls != 7:
            raise AssertionError("Incorrect rejection, bonus or short tail")
    policy = AutoK()
    if policy.choose(20) != 0:
        raise AssertionError("Missing baseline calibration")
    policy.observe(0, 0, 1, 0.0, 1.0)
    if policy.choose(20) != 4 or policy.choose(3) != 2:
        raise AssertionError("AutoK failed to speculate")
    policy.observe(4, 1, 1, 3.0, 2.0)
    if policy.choose(20) != 2:
        raise AssertionError("AutoK failed to consider the lower-cost width")
    policy.observe(2, 0, 1, 1.0, 1.5)
    if policy.choose(20) != 0:
        raise AssertionError("AutoK failed to fall back")
    print("CPU self-test passed: exact FP32 parity, KV rollback and zero cache-only draft reads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run fast CPU checks only")
    if parser.parse_args().self_test:
        self_test()
    else:
        main()
