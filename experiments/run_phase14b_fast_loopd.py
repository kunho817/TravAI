"""Phase 14B. Distill a parallel draft head and audit frozen FastOLMoE decoding."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.run_phase12_pretrained_moe import MIB, MODEL
from experiments.run_phase12b_int4_async import load
from travai.fast_olmoe import ALL_VRAM, TIERED, FastOLMoE
from travai.int4_expert_store import Int4ExpertStore
from travai.parallel_drafter import (
    AbstainingPromptLookup, HybridParallelDrafter, ParallelDiffusionDraftHead,
    lossless_speculative_generate, train_parallel_draft_head,
)

CHECKPOINT = ROOT / "data/checkpoints/olmoe_parallel_draft_head.pt"
REPORT = ROOT / "results/phase14b_fast_loopd_report.json"
SEED, K, TRAIN_TOKENS, TEST_TOKENS = 1402, 4, 96, 64
WINDOW, WINDOWS, PROMPT_BATCH = 128, 168, 12
FIT = dict(epochs=20, batch_size=256, lr=1e-3)
MIN_PARITY = 98.0
AR = "1_FastAR_Baseline"
LOOKUP = "2_Abstaining_PromptLookup"
FIXED = "3_ParallelHead_AlwaysK4"
AUTO40 = "4_ParallelHead_AutoK_tau040"
AUTO60 = "5_ParallelHead_AutoK_tau060"
HYBRID = "6_Hybrid_Lookup_Plus_ParallelHead"

TRAIN_PROMPTS = (
    # Python and PyTorch
    "Write a Python generator that yields nonempty lines from a gzip log with line numbers.",
    "Use pathlib to find the largest five .csv files below a project directory.",
    "Implement a context manager that records elapsed time even when a task raises.",
    "Read a JSON lines file in Python and report malformed records without stopping.",
    "Write a dataclass for an immutable 2D vector with addition and a length property.",
    "Implement a bounded asyncio worker pool for processing file paths.",
    "Show a PyTorch training step with gradient clipping and AdamW.",
    "Build a torch Dataset that returns overlapping fixed-length character sequences.",
    "Write a PyTorch module for sinusoidal position encodings with a registered buffer.",
    "Given class logits and labels, compute a confusion matrix with torch.bincount.",
    "Implement a two-layer residual MLP in PyTorch with pre-normalization.",
    "Write a collate function for variable-size images that pads to the largest height and width.",
    # Editing
    "Remove the mutable default and keep the API:\ndef add(x, seen=[]):\n    seen.append(x)\n    return seen",
    "Refactor to close the file reliably:\ndef read(p):\n    f = open(p)\n    return f.read()",
    "Fix the off-by-one error:\ndef pairs(a):\n    return [(a[i], a[i+1]) for i in range(len(a))]",
    "Make this lazy without changing the yielded order:\ndef cubes(xs):\n    return [x**3 for x in xs]",
    "Replace this counting loop with collections.Counter:\ndef tally(xs):\n    d = {}\n    for x in xs:\n        d[x] = d.get(x, 0) + 1\n    return d",
    "Avoid copying the entire list in every iteration:\ndef flatten(rows):\n    out = []\n    for row in rows:\n        out = out + row\n    return out",
    "Refactor for torch vectorization:\ndef norms(x):\n    return torch.stack([r.norm() for r in x])",
    "Fix the device mismatch:\ndef noisy(x):\n    return x + torch.randn(x.shape)",
    "Add numeric stability to this function:\ndef log_probs(x):\n    return torch.log(torch.softmax(x, dim=-1))",
    "Add type hints and a docstring:\ndef initials(name):\n    return ''.join(w[0] for w in name.split())",
    "Rewrite with enumerate:\ndef indices(a, item):\n    return [i for i in range(len(a)) if a[i] == item]",
    "Fix this so it works on non-contiguous tensors:\ndef pack(x):\n    return x.view(x.size(0), -1)",
    # Systems
    "Why does pinned host memory help asynchronous CUDA transfers? Give a small example.",
    "Explain what happens to gradients during mixed precision training with a loss scaler.",
    "How do I distinguish a memory bandwidth bottleneck from a compute bottleneck?",
    "Explain expert routing and load balancing in a sparse mixture-of-experts model.",
    "How does grouped INT4 quantization approximate a linear layer?",
    "Describe the lifecycle of a KV cache during autoregressive text generation.",
    "Why can a call to Tensor.item() stall a GPU pipeline?",
    "Explain how activation checkpointing changes memory use and training time.",
    "Compare BF16 and FP16 dynamic range for neural network training.",
    "What is a CUDA stream and when should I use a CUDA event?",
    "Explain the role of microbatches in pipeline parallel training.",
    "How do rotary positional embeddings encode relative distance?",
    # Algorithms
    "Implement a stable merge of two sorted iterators in Python.",
    "Use a deque to solve the sliding-window maximum problem in linear time.",
    "Write Python code for a topological sort that detects cycles.",
    "Find the longest substring without repeated characters and explain the invariant.",
    "Implement an iterative binary search for the first value greater than a target.",
    "How can I detect a cycle in a linked list with constant extra space?",
    "Write a union-find structure with path compression and union by size.",
    "Show how to use a heap to find the k smallest items in a stream.",
    "Implement a trie with insert and starts_with methods.",
    "Find the minimum number of coins for a target sum using dynamic programming.",
    "Return all valid arrangements of n pairs of parentheses using backtracking.",
    "Explain reservoir sampling and implement the one-item case in Python.",
    # General Q&A
    "Why do the seasons change on Earth? Explain to a middle-school student.",
    "How does a refrigerator move heat from inside to outside?",
    "What is the difference between a primary key and a unique constraint?",
    "Why are sunsets often red even though the daytime sky is blue?",
    "Explain opportunity cost using a small neighborhood bakery as an example.",
    "How does a library catalog help readers find a book?",
    "Give three practical ways to make a team meeting shorter.",
    "Why is the median less sensitive to outliers than the mean?",
    "What is the purpose of DNS caching and what is a TTL?",
    "Explain the water cycle in four simple steps.",
    "How do I organize a concise bug report for an open-source project?",
    "Describe how sediment becomes rock over time.",
)

TEST_PROMPTS = {
    "Code Editing": (
        "Return only the corrected Python function. Preserve the order and duplicates of "
        "the input, but speed up membership tests against the blocklist.\n"
        "def filter_orders(orders, blocked_ids):\n    result = []\n    for order in orders:\n"
        "        if order['id'] not in blocked_ids:\n            result.append(order)\n    return result",
        "Fix this Python function to include the partial final page and reject nonpositive "
        "page sizes. Keep the signature and return only code.\n"
        "def paginate(records, page_size):\n    pages = []\n"
        "    for i in range(0, len(records) - page_size, page_size):\n"
        "        pages.append(records[i:i + page_size])\n    return pages",
        "Rewrite this Python function so it does not mutate any input dictionary. "
        "Keep the default currency and return only the function.\n"
        "def price_tags(products):\n    for product in products:\n"
        "        product.setdefault('currency', 'USD')\n    return products",
        "Correct the weighted average and raise ValueError for zero total weight. "
        "Keep the Python API. Output only code.\n"
        "def portfolio_return(entries):\n    total = 0.0\n    for weight, change in entries:\n"
        "        total += weight * change\n    return total / len(entries)",
    ),
    "Coding": (
        "Write a Python function parse_duration(text) that converts strings like '2h15m30s' "
        "to seconds. Each unit is optional. Return just the code.",
        "Implement a PyTorch function last_valid(states, lengths) returning the final valid "
        "vector for each sequence in a [B,T,D] tensor without a loop. Lengths are positive.",
        "Write Python code to group a list of words into anagram groups, ignoring case "
        "while preserving original spelling.",
        "Implement a PyTorch nn.Module for channel-wise squeeze-and-excitation on a "
        "batch of NCHW feature maps. Use a reduction factor of eight.",
    ),
    "Prose": (
        "Why does continuous batching help an LLM server when response lengths vary widely?",
        "What problem does the all-reduce operation solve in distributed data parallel training?",
        "Why does a metal spoon feel colder than a wooden spoon in the same room?",
        "How does a city use permeable pavement to reduce flooding during heavy rain?",
    ),
}


def chat_ids(tokenizer, text):
    chat = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                         tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(chat, add_special_tokens=False)


def workloads(tokenizer):
    train = [chat_ids(tokenizer, text) for text in TRAIN_PROMPTS]
    tests = [dict(category=category, prompt=text, prompt_ids=chat_ids(tokenizer, text))
             for category, texts in TEST_PROMPTS.items() for text in texts]
    unique = {tuple(ids) for ids in train + [q["prompt_ids"] for q in tests]}
    if len(train) != 60 or len(tests) != 12 or len(unique) != 72 or () in unique:
        raise ValueError("Expected 60 distinct training and 12 disjoint test prompts")
    return train, tests


def code_windows(tokenizer):
    windows = []
    for path in sorted((ROOT / "travai").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if any(p in source for group in TEST_PROMPTS.values() for p in group):
            raise ValueError(f"Held-out prompt in {path}")
        ids = tokenizer.encode(source, add_special_tokens=False)
        for start in range(0, len(ids) - WINDOW + 1, WINDOW):
            windows.append((path.name, start, ids[start:start + WINDOW]))
    return random.Random(SEED).sample(windows, WINDOWS)


def pairs(hidden, tokens, embed):
    # KV ends at t. Greedy x[t+1] is already pending in the shared decoder.
    # Both sources therefore supervise x[t+2:t+K+2] without crossing boundaries.
    targets = tokens[:, 2:].unfold(1, K, 1)
    n = targets.size(1)
    return (hidden[:, :n].flatten(0, 1), embed(tokens[:, :n]).flatten(0, 1),
            targets.reshape(-1, K))


@torch.no_grad()
def sample_batch(fast, prompts, embed):
    from transformers import DynamicCache

    device = embed.weight.device
    width = max(map(len, prompts))
    padded = [[fast.config.pad_token_id] * (width - len(p)) + p for p in prompts]
    inputs = torch.tensor(padded, device=device)
    lengths = torch.tensor(list(map(len, prompts)), device=device)[:, None]
    mask = (torch.arange(width + TRAIN_TOKENS, device=device) >= width - lengths).long()
    positions = (mask.cumsum(1) - 1).clamp_min_(0)
    cache = DynamicCache()
    states, tokens = [], [inputs[:, -1:]]
    for step in range(TRAIN_TOKENS):
        end = width + step
        out, hidden = fast(input_ids=inputs, attention_mask=mask[:, :end],
                           position_ids=positions[:, end-inputs.size(1):end],
                           past_key_values=cache, use_cache=True, return_dict=True,
                           return_last_hidden=True, logits_to_keep=1)
        returned = getattr(out, "past_key_values", None)
        if returned is not None:
            cache = returned
        states.append(hidden[:, -1:])
        inputs = out.logits[:, -1:].argmax(-1)
        tokens.append(inputs)
    return pairs(torch.cat(states, 1), torch.cat(tokens, 1), embed)


@torch.no_grad()
def collect(fast, tokenizer, train):
    start = perf_counter()
    embed = fast.model.get_input_embeddings()
    batches = []
    ordered = sorted(train, key=len)
    for i in range(0, len(train), PROMPT_BATCH):
        batches.append(sample_batch(fast, ordered[i:i + PROMPT_BATCH], embed))
        print(f"  Generated {min(i + PROMPT_BATCH, len(train)) * TRAIN_TOKENS} tokens", flush=True)
    free = sum(len(h) for h, _, _ in batches)
    windows = code_windows(tokenizer)
    for _, _, ids in windows:
        inputs = torch.tensor([ids], device=embed.weight.device)
        _, hidden = fast(input_ids=inputs, use_cache=False, return_dict=True,
                         return_last_hidden=True, logits_to_keep=1)
        batches.append(pairs(hidden, inputs, embed))
    data = tuple(torch.cat(columns) for columns in zip(*batches, strict=True))
    fast.pool.flush()
    total = len(data[0])
    if total != free + WINDOWS * (WINDOW - K - 1) or free != len(train) * (TRAIN_TOKENS - K):
        raise RuntimeError("Unexpected corpus size")
    corpus = dict(train_prompts=TRAIN_PROMPTS, generated_tokens=len(train) * TRAIN_TOKENS,
                  prompt_batch=PROMPT_BATCH, free_running_pairs=free, teacher_forced_pairs=total-free,
                  window_length=WINDOW, source_windows=[(f, offset) for f, offset, _ in windows],
                  pairs=total, seconds=perf_counter() - start)
    print(f"  {free} generated + {total-free} code = {total} pairs in {corpus['seconds']:.1f}s")
    return data, corpus


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def distill(fast, tokenizer, train, report):
    print("Stage 1 | Collecting frozen verifier features", flush=True)
    data, report["corpus"] = collect(fast, tokenizer, train)
    print("Stage 2 | Training the draft head", flush=True)
    start = perf_counter()
    config = dict(d_model=fast.config.hidden_size, d_draft=512, n_heads=8, d_ff=1024, k=K)
    head = ParallelDiffusionDraftHead(**config)
    device = fast.model.lm_head.weight.device
    metrics = train_parallel_draft_head(head, fast.model.lm_head, *data, device=device, **FIT)
    if any(p.requires_grad or p.grad is not None for p in fast.model.parameters()):
        raise RuntimeError("Verifier must stay frozen throughout distillation")
    if not all(math.isfinite(row["loss"]) for row in metrics["history"]):
        raise FloatingPointError("Non-finite draft training loss")
    head.eval().requires_grad_(False).to(device="cpu", dtype=torch.bfloat16)
    params = sum(p.numel() for p in head.parameters())
    training = dict(config=config, **FIT, schedule="cosine", parameters=params,
                    validation_pairs=len(data[0]) // 10, validation_split="random 10% of pairs",
                    checkpoint=str(CHECKPOINT), inference_dtype="bfloat16", head_mib=params*2/MIB,
                    seconds=perf_counter()-start, **metrics)
    report["training"] = training
    payload = dict(config=config, state_dict=head.state_dict(), model=str(MODEL),
                   target_offsets=list(range(2, K + 2)), training=training)
    write_atomic(CHECKPOINT, lambda path: torch.save(payload, path))
    print(f"  {params:,} parameters, {training['head_mib']:.2f} MiB, {training['seconds']:.1f}s")
    print("  Validation  " + "  ".join(f"acc_k{i}={metrics[f'acc_k{i}']:.3%}"
                                      for i in range(1, K + 1)), flush=True)
    print(f"  Saved {CHECKPOINT}", flush=True)
    return head


class GatedHead:
    """Use the custom proposer interface to override the shared decoder's default tau."""

    def __init__(self, head, tau_conf):
        self.head, self.tau_conf = head, tau_conf

    def propose(self, prefix, h_t, tok_emb_t, lm_head):
        return self.head.propose_with_confidence(
            h_t, tok_emb_t, lm_head, tau_conf=self.tau_conf, max_k=K)[0]


def methods(head):
    return {
        AR: None,
        LOOKUP: AbstainingPromptLookup(max_k=K),
        FIXED: GatedHead(head, tau_conf=0.0),
        AUTO40: GatedHead(head, tau_conf=0.40),
        AUTO60: GatedHead(head, tau_conf=0.60),
        HYBRID: HybridParallelDrafter(head, tau_conf=0.50, max_k=K),
    }


def generate(fast, prompt, drafter, budget=TEST_TOKENS):
    return lossless_speculative_generate(
        fast, fast.model.lm_head, fast.model.get_input_embeddings(), prompt, budget, drafter)


def measure(fast, tokenizer, tests, name, drafter, warmup):
    device = fast.model.lm_head.weight.device
    pool = fast.pool
    # Each tiered method gets a fresh pool and the same untimed AR demand.
    generate(fast, warmup, None if pool.cache is not None else drafter, budget=8)
    requests = []
    for i, q in enumerate(tests):
        pool.begin_session(q["category"])
        pool.flush()
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        ids, stats = generate(fast, q["prompt_ids"], drafter)
        pool.flush()
        elapsed = (perf_counter() - start) * 1000
        if (len(ids) != TEST_TOKENS or len(stats["itl_ms"]) != TEST_TOKENS - 1
                or stats["accepted"] + stats["verify_calls"] != TEST_TOKENS):
            raise RuntimeError(f"Inconsistent generation counters for {name} on prompt {i}")
        requests.append(dict(prompt_index=i, category=q["category"], ids=ids, stats=stats,
                             text=tokenizer.decode(ids, skip_special_tokens=True),
                             elapsed_ms=elapsed, peak_vram_mb=torch.cuda.max_memory_allocated(device)/MIB,
                             hits=pool.cache.hits if pool.cache else None,
                             misses=pool.cache.misses if pool.cache else 0))
    return requests


@torch.inference_mode()
def replay_logits(fast, prompt, drafter, position, candidates):
    """Inspect the first differing greedy decision outside the timed workload."""
    scores = {}

    def observe(module, args, kwargs, result):
        out = result[0] if isinstance(result, tuple) else result
        cache = getattr(out, "past_key_values", None)
        if cache is None:
            cache = kwargs["past_key_values"]
        row = len(prompt) + position - cache.get_seq_length() - 1
        # A rejected tail can cover this position. Its later replay supersedes it.
        if -kwargs["logits_to_keep"] <= row < 0:
            logits = out.logits[0, row].float()
            values, indices = logits.topk(2)
            scores.update(top2=indices.tolist(), margin=(values[0] - values[1]).item(),
                          candidate_logits=logits[candidates].tolist())

    handle = fast.register_forward_hook(observe, with_kwargs=True)
    try:
        ids, _ = generate(fast, prompt, drafter)
    finally:
        handle.remove()
    scores["replayed_id"] = ids[position]
    return scores


def audit(fast, tests, name, drafter, requests, reference):
    for q, run, base in zip(tests, requests, reference, strict=True):
        differences = [i for i, (a, b) in enumerate(zip(base["ids"], run["ids"], strict=True))
                       if a != b]
        run["mismatch_positions"] = differences
        run["exact_match_pct"] = 100 * (len(run["ids"]) - len(differences)) / len(run["ids"])
        if not differences:
            continue
        first = differences[0]
        candidates = [base["ids"][first], run["ids"][first]]
        ar = replay_logits(fast, q["prompt_ids"], None, first, candidates)
        spec = replay_logits(fast, q["prompt_ids"], drafter, first, candidates)
        detail = dict(position=first, candidate_ids=candidates, ar=ar, method=spec,
                      attention=fast.config._attn_implementation,
                      tied_top_logits=ar["margin"] == 0 or spec["margin"] == 0)
        run["first_divergence"] = detail
        print(f"  BF16 parity warning {name} prompt {run['prompt_index']}  {detail}", flush=True)


def summarize(requests, baseline_speed=None):
    stats = [q["stats"] for q in requests]
    tokens = sum(len(q["ids"]) for q in requests)
    elapsed = sum(q["elapsed_ms"] for q in requests)
    speed = tokens * 1000 / elapsed
    matches = tokens - sum(len(q["mismatch_positions"]) for q in requests)
    itl = sorted(ms for s in stats for ms in s["itl_ms"])
    proposed = sum(s["proposed"] for s in stats)
    accepted = sum(s["accepted"] for s in stats)
    calls = sum(s["verify_calls"] for s in stats)
    abstained = sum(s["abstain_steps"] for s in stats)
    # Zero-width final passes at the budget boundary are not drafting opportunities.
    attempts = abstained + sum(n for s in stats for k, n in s["k_histogram"].items() if int(k))
    return dict(tokens=tokens, elapsed_ms=elapsed, tok_s=speed,
                speedup_vs_fast_ar=speed / baseline_speed if baseline_speed is not None else 1.0,
                exact_match_pct=100 * matches / tokens, matching_tokens=matches,
                accepted=accepted, proposed=proposed, verify_calls=calls,
                acceptance_rate=accepted / proposed if proposed else 0.0,
                mean_tokens_per_verify=tokens / calls, draft_attempts=attempts,
                abstain_pct=100 * abstained / attempts if attempts else 0.0,
                ttft_ms=sum(s["ttft_ms"] for s in stats) / len(requests),
                itl_p95_ms=itl[math.ceil(.95 * len(itl)) - 1],
                peak_vram_mb=max(q["peak_vram_mb"] for q in requests))


def add_result(runs, name, requests):
    def metrics(group, category=None):
        baseline = None
        if name != AR:
            ar = runs[AR]
            baseline = (ar["by_category"][category] if category else ar["overall"])["tok_s"]
        return summarize(group, baseline)

    groups = {c: metrics([q for q in requests if q["category"] == c], c) for c in TEST_PROMPTS}
    runs[name] = dict(overall=metrics(requests), by_category=groups, requests=requests)


def print_tables(mode, capacity, runs):
    for category in (None, *TEST_PROMPTS):
        print(f"\n{mode} c={capacity} | {category or 'Overall'}")
        print(f"{'Method':34}  tok/s   vs AR    match    accept  tok/pass abstain   TTFT   p95 ITL   MiB")
        for name, run in runs.items():
            m = run["by_category"][category] if category else run["overall"]
            print(f"{name:34} {m['tok_s']:6.2f} {m['speedup_vs_fast_ar']:6.3f}x"
                  f" {m['exact_match_pct']:8.4f}% {m['acceptance_rate']:7.2%}"
                  f" {m['mean_tokens_per_verify']:8.3f} {m['abstain_pct']:6.2f}%"
                  f" {m['ttft_ms']:7.1f} {m['itl_p95_ms']:8.2f} {m['peak_vram_mb']:6.0f}")


def select_gated(runs):
    # Prefer qualifying runs. Still collect tiered diagnostics if all fail parity.
    def rank(name):
        m = runs[name]["overall"]
        return m["exact_match_pct"] >= MIN_PARITY, m["tok_s"]

    return max((AUTO40, AUTO60, HYBRID), key=rank)


def save(report, start):
    report["runtime_s"] = perf_counter() - start
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    write_atomic(REPORT, lambda path: path.write_text(payload, encoding="utf-8"))


def run_method(fast, tokenizer, tests, warmup, head, name, drafter, runs):
    # Charge the BF16 draft weights only to the methods that use them.
    head.to("cpu" if name in (AR, LOOKUP) else fast.model.lm_head.weight.device)
    print(f"  {name}", flush=True)
    requests = measure(fast, tokenizer, tests, name, drafter, warmup)
    reference = requests if name == AR else runs[AR]["requests"]
    audit(fast, tests, name, drafter, requests, reference)
    add_result(runs, name, requests)
    m = runs[name]["overall"]
    print(f"    {m['tok_s']:.2f} tok/s  {m['speedup_vs_fast_ar']:.3f}x  "
          f"{m['matching_tokens']}/{m['tokens']} matched ({m['exact_match_pct']:.6f}%)",
          flush=True)


def benchmark():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 14B requires CUDA with BF16 support")
    start = perf_counter()
    torch.manual_seed(SEED)
    device = torch.device("cuda", torch.cuda.current_device())
    print(f"Loading {MODEL}", flush=True)
    model, bf16, tokenizer, _, version, diff = load()
    try:
        model.eval().requires_grad_(False).to(device)
        store = Int4ExpertStore.from_bf16(bf16, device)
    finally:
        bf16.close()
    try:
        train, tests = workloads(tokenizer)
        report = dict(
            model=str(MODEL), frozen=True, attention=model.config._attn_implementation,
            seed=SEED, torch=torch.__version__, transformers=version,
            gpu=torch.cuda.get_device_name(device), first_block_cpu_max_diff=diff,
            expert_count=store.count, int4_expert_bytes=store.row_bytes, tests=tests,
            tokens_per_request=TEST_TOKENS, min_exact_match_pct=MIN_PARITY,
            protocol=[
                "Fixed greedy budgets include EOS. The pending greedy token precedes draft slot 1.",
                "Throughput includes prefill, drafting, verification and drain. Excludes warmup.",
                "Peak allocated MiB includes resident weights. TTFT and pooled p95 ITL are in ms.",
                "Acceptance is accepted/proposed. Abstention excludes forced zero-width steps.",
                "AR has no draft attempts. Tokens per verify includes the prefill call.",
                "Speed and token agreement use the AR run in the same mode and capacity.",
                "Tiered LRU starts fresh per method with identical AR warmup and persists across prompts.",
                "The fastest qualifying resident Auto-K or hybrid is reused for both tiered checks.",
            ],
            runs={}, passed=False,
        )
        resident = report["runs"][ALL_VRAM] = {}
        with FastOLMoE(model, store, mode=ALL_VRAM) as fast:
            head = distill(fast, tokenizer, train, report)
            drafters = methods(head)
            print(f"Stage 3 | {ALL_VRAM}  (latencies in ms)", flush=True)
            for name, drafter in drafters.items():
                run_method(fast, tokenizer, tests, train[0], head, name, drafter, resident)
                save(report, start)
        print_tables(ALL_VRAM, store.count, resident)
        winner = report["selected_gated_method"] = select_gated(resident)
        sample = next(q for q in resident[winner]["requests"] if q["category"] == "Coding")
        print(f"\nPython sample from {winner}\n{tests[sample['prompt_index']]['prompt']}\n{sample['text']}")
        print(f"\nTiered memory check | {AR} vs {winner}", flush=True)
        for capacity in (512, 1024):
            key = f"{TIERED}_c{capacity}"
            tier = report["runs"][key] = {}
            print(key, flush=True)
            for name in (AR, winner):
                with FastOLMoE(model, store, mode=TIERED, capacity=capacity, policy="lru") as fast:
                    run_method(fast, tokenizer, tests, train[0], head, name, drafters[name], tier)
                run = tier[name]
                same = sum(x == y for q, ref in zip(run["requests"], resident[AR]["requests"], strict=True)
                           for x, y in zip(q["ids"], ref["ids"], strict=True))
                run["vs_all_vram_ar_pct"] = 100 * same / run["overall"]["tokens"]
                print(f"    vs resident AR {run['vs_all_vram_ar_pct']:.6f}%", flush=True)
                save(report, start)
            print_tables(TIERED, capacity, tier)
        failures = [f"{mode}/{name}" for mode, runs in report["runs"].items()
                    for name, run in runs.items()
                    if min(run["overall"]["exact_match_pct"],
                           run.get("vs_all_vram_ar_pct", 100)) < MIN_PARITY]
        report.update(passed=not failures, parity_failures=failures)
        save(report, start)
        print(f"\nSaved {REPORT}", flush=True)
        if failures:
            raise AssertionError(f"Token agreement below {MIN_PARITY}% for {', '.join(failures)}")
    finally:
        store.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    benchmark()
