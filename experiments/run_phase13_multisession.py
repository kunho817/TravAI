"""Phase 13 chronological OLMoE benchmark. Use --self-test for CPU checks only."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiments.run_phase12_pretrained_moe import MIB, MODEL, SESSIONS as PHASE12
from experiments.run_phase12b_int4_async import load
from travai.int4_expert_store import GROUP_SIZE, SLEEP, Int4ExpertStore, RoutingTrace, bind_int4
from travai.pretrained_moe import Generation, GreedyDecoder

REPORT = ROOT / "results/phase13_multisession_report.json"
CAPACITY = 384
TOKENS = 32
WARM_LIMIT = 32
TOP_M = 4
THRESHOLD = 0.65
LRU = "1_LRU"
LFU = "2_LFU"
STATIC = "3_Static_Profile"
PERSISTENT = "4_TravAI_Persistent_Sleep"
GATED = "5_TravAI_Sleep_ConfGatedPrefetch"
POLICIES = (LRU, LFU, STATIC, PERSISTENT, GATED)

# Split Phase 12's requests into distinct visits. Domain is available at
# request arrival. No prompt text or routing from that visit enters Sleep.
SESSIONS = {
    "S1": ("A", PHASE12["S1"][1][:2]),
    "S2": ("A", PHASE12["S1"][1][2:]),
    "S3": ("B", PHASE12["S2"][1][:2]),
    "S4": ("C", PHASE12["S3"][1][:2]),
    "S5": ("A", PHASE12["S4"][1][:2]),
    "S6": ("D", [
        "In PostgreSQL, orders has columns customer_id, created_at and amount. Write SQL to find "
        "the top five customers by total spend in the last 30 days, breaking ties by customer ID.",
        "Our checkout service writes to a primary database and reads from replicas. Why might a "
        "new order disappear on refresh, and how can we guarantee read-your-writes consistency?",
    ]),
    "S7": ("B", PHASE12["S2"][1][2:]),
    "S8": ("A", PHASE12["S4"][1][2:]),
}


class SessionStore(Int4ExpertStore):
    """Keep the same physical cache across visits, including both baselines."""

    priority = None
    _lfu_victim = None

    def start_policy(self, name, device, capacity=CAPACITY):
        base = {LRU: "lru", LFU: "lfu", STATIC: "lfu"}.get(name, SLEEP)
        gated = name == GATED
        self.configure(capacity, base, device, prefetch=TOP_M if gated else 0,
                       confidence_threshold=THRESHOLD if gated else 0.0, record=gated)
        self.name = name
        self.priority = None
        self._lfu_victim = None

    def route(self, layer, ids):
        if self.policy == "lru" or self.priority is not None or self.transitions:
            return super().route(layer, ids)
        # Global LFU (also the profiling session). Plan in eager fetch order.
        # If LFU would evict a queued demand, defer the suffix to fetch() so
        # the consumer reads its slot before reuse. Reserving the entire batch
        # instead would change which experts survive and inflate hits.
        ids = ids.detach().reshape(-1, ids.shape[-1]).to("cpu", torch.long)
        if self.recording is not None:
            self.recording.record(layer, ids)
        self._batch.clear()
        for expert in sorted(set(ids.flatten().tolist())):
            key = layer * self.experts + expert
            if key not in self.resident and len(self.resident) == self.capacity:
                victim = min(self.resident, key=self.freq.__getitem__)
                if victim in self._batch:
                    break
                self._lfu_victim = victim
            self._batch[key] = self._access(key)

    def _victim(self):
        if self._lfu_victim is not None:
            victim, self._lfu_victim = self._lfu_victim, None
            return victim
        # All profiled policies use global LFU during the cold profiling
        # session. Later demand counts must never alter the static ranking.
        if self.priority is None:
            return super()._victim()
        return min((k for k in self.resident if k not in self._reserved),
                   key=self.priority.__getitem__)

    def _install_profile(self, scores):
        ranked = sorted(scores, key=lambda k: (-scores[k], k))
        self.priority = [0] * self.count
        for rank, key in enumerate(ranked):
            self.priority[key] = len(ranked) - rank
        # The same bounded installation is charged once for Static and at
        # each boundary for Sleep. Never displace another top-C expert here.
        target = ranked[:self.capacity]
        outside = self.resident.keys() - set(target)
        victims = iter(sorted(outside, key=lambda k: (self.priority[k], k)))
        for key in target:
            if self.sleep_io.loads >= WARM_LIMIT:
                break
            if key not in self.resident:
                victim = next(victims) if len(self.resident) == self.capacity else None
                self._insert(key, self.sleep_io, victim)

    def start_visit(self, domain):
        """Called after the previous visit's timed flush. Charge Sleep to this visit."""
        previous, counts = self.domain, self.trace
        self.domain = domain
        self._reset_metrics()
        self._batch.clear()
        self._reserved.clear()
        self._predicted.clear()
        if previous is None or self.name in (LRU, LFU):
            return
        if self.name == STATIC and self.priority is not None:
            return

        start = perf_counter()
        if self.name == STATIC:
            self._install_profile(counts)
        else:
            self.learn(previous, counts)
            local = self.affinity.get(domain, {})
            self._install_profile({k: g + 3 * local.get(k, 0.0)
                                   for k, g in self.affinity["*"].items()})
            if self.recording is not None:
                # Recording accumulates aligned routing passes for this policy
                # only. fit() returns independent tensors frozen for this Wake.
                self.transitions = self.recording.fit()
        self.flush()
        self.sleep_ms = (perf_counter() - start) * 1000


def summarize(rows):
    """Pool raw counts and latencies, for either a single visit or a prefix."""
    requests = [q for row in rows for q in row["requests"]]
    itl = sorted(t for q in requests for t in q["itl_ms"])
    tokens = sum(len(q["ids"]) for q in requests)
    hits = sum(r["hits"] for r in rows)
    misses = sum(r["misses"] for r in rows)
    issued = sum(r["prefetch_issued"] for r in rows)
    useful = sum(r["prefetch_hits"] for r in rows)
    h2d = sum(r[io]["h2d_bytes"] for r in rows for io in ("wake_io", "sleep_io"))
    infer = sum(r["infer_ms"] for r in rows)
    sleep = sum(r["sleep_ms"] for r in rows)
    total = infer + sleep
    matched = sum(q["matched_tokens"] for q in requests)
    return dict(
        tokens=tokens, hits=hits, misses=misses, hit_rate=hits / (hits + misses),
        h2d_mib_per_tok=h2d / MIB / tokens, tok_s=1000 * tokens / infer,
        effective_tok_s=1000 * tokens / total,
        ttft_ms=sum(q["ttft_ms"] for q in requests) / len(requests),
        itl_p95_ms=itl[math.ceil(0.95 * len(itl)) - 1],
        infer_ms=infer, sleep_ms=sleep, total_ms=total, cum_total_ms=total,
        ms_per_committed_tok=total / tokens,
        warm_loads=sum(r["sleep_io"]["loads"] for r in rows),
        prefetch_issued=issued, prefetch_hits=useful,
        prefetch_ready_hits=sum(r["prefetch_ready_hits"] for r in rows),
        prefetch_precision=useful / issued if issued else 0.0,
        prefetch_skipped_low_conf=sum(r["prefetch_skipped_low_conf"] for r in rows),
        peak_vram_mb=max(r["peak_vram_mb"] for r in rows),
        matched_tokens=matched, token_parity=matched / tokens,
    )


def measure_visit(store, decoder, inputs, session, reference):
    domain, prompts = SESSIONS[session]
    if store.cuda:
        torch.cuda.reset_peak_memory_stats(store.device)
    store.start_visit(domain)
    start = perf_counter()
    outputs = [decoder.generate(ids, TOKENS) for ids in inputs]
    store.flush()
    infer = (perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(store.device) / MIB if store.cuda else 0

    if (store.wake_io.loads != store.misses + store.prefetch_issued
            or not 0 <= store.prefetch_ready_hits <= store.prefetch_hits <= store.prefetch_issued
            or store.sleep_io.loads > WARM_LIMIT or len(store.resident) > store.capacity
            or (store.name == LRU and store.hits != store.reuse_lt_c)):
        raise RuntimeError(f"Inconsistent cache accounting for {store.name} {session}")
    for io in (store.wake_io, store.sleep_io):
        if io.nvme_bytes or io.h2d_bytes != (io.loads * store.row_bytes if store.cuda else 0):
            raise RuntimeError("Unexpected RAM transfer accounting")

    requests = []
    for i, (prompt, ids, output) in enumerate(zip(prompts, inputs, outputs, strict=True)):
        if len(output.ids) != TOKENS or len(output.itl_ms) != TOKENS - 1:
            raise RuntimeError("Incomplete greedy generation")
        baseline = output.ids if reference is None else reference["requests"][i]["ids"]
        matches = sum(a == b for a, b in zip(output.ids, baseline, strict=True))
        requests.append(dict(**asdict(output), prompt=prompt, prompt_tokens=len(ids),
                             matched_tokens=matches))
    return dict(session=session, domain=domain, requests=requests, infer_ms=infer,
                sleep_ms=store.sleep_ms, peak_vram_mb=peak, hits=store.hits, misses=store.misses,
                prefetch_issued=store.prefetch_issued, prefetch_hits=store.prefetch_hits,
                prefetch_ready_hits=store.prefetch_ready_hits,
                prefetch_skipped_low_conf=store.prefetch_skipped_low_conf,
                wake_io=asdict(store.wake_io), sleep_io=asdict(store.sleep_io))


def run_policy(name, store, decoder, inputs, baseline, capacity=CAPACITY):
    store.start_policy(name, decoder.device, capacity)
    sessions = {}
    try:
        for session in SESSIONS:
            reference = baseline["sessions"][session] if baseline else None
            row = measure_visit(store, decoder, inputs[session], session, reference)
            sessions[session] = row
            row.update(summarize([row]))
            cumulative = summarize(sessions.values())
            row["cum_total_ms"] = cumulative["total_ms"]
            row["cum_ms_per_committed_tok"] = cumulative["ms_per_committed_tok"]
            if store.cuda:
                print(f"  {session}  hit {row['hit_rate']:.1%}  {row['tok_s']:.2f} tok/s"
                      f"  cumulative {row['cum_total_ms']:.0f} ms", flush=True)
        if cumulative["tokens"] != 512:
            raise RuntimeError("Expected 512 committed tokens per policy")
        return dict(name=name, prefetch_top_m=store.prefetch,
                    confidence_threshold=store.confidence_threshold, sessions=sessions,
                    ALL=cumulative)
    finally:
        store.release_cache()


def print_tables(runs):
    print("\nALL   H2D in MiB/token, time in ms, J in ms/committed token, VRAM in MiB")
    print(f"{'Policy':34}    hit    H2D  tok/s    TTFT    p95    infer   Sleep    total"
          "       J  PF hits/issued   prec  skipped  VRAM  parity")
    for run in runs:
        m = run["ALL"]
        pf = f"{m['prefetch_hits']}/{m['prefetch_issued']}"
        prec = f"{m['prefetch_precision']:.1%}" if m["prefetch_issued"] else "-"
        print(f"{run['name']:34} {m['hit_rate']:6.1%} {m['h2d_mib_per_tok']:6.1f}"
              f" {m['tok_s']:6.2f} {m['ttft_ms']:7.1f} {m['itl_p95_ms']:6.1f}"
              f" {m['infer_ms']:8.0f} {m['sleep_ms']:7.1f} {m['total_ms']:8.0f}"
              f" {m['ms_per_committed_tok']:7.2f} {pf:>15} {prec:>6}"
              f" {m['prefetch_skipped_low_conf']:8} {m['peak_vram_mb']:5.0f}"
              f" {m['token_parity']:7.1%}")
    print("\nCumulative inference + Sleep in ms. Positive savings favor TravAI.")
    print("Visit       LRU       LFU    Static     Sleep     Gated  "
          "Sleep vs LRU  Sleep vs LFU  Gated vs LRU  Gated vs LFU")
    for session, (domain, _) in SESSIONS.items():
        lru, lfu, static, sleep, gated = (r["sessions"][session]["cum_total_ms"] for r in runs)
        print(f"{session}/{domain}  {lru:9.0f} {lfu:9.0f} {static:9.0f} {sleep:9.0f} {gated:9.0f}"
              f"  {lru-sleep:+12.0f}  {lfu-sleep:+12.0f}  {lru-gated:+12.0f}  {lfu-gated:+12.0f}")


def benchmark():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required. Use --self-test for CPU checks.")
    start = perf_counter()
    device = torch.device("cuda", torch.cuda.current_device())
    print(f"Loading {MODEL} once on CPU", flush=True)
    model, bf16, tokenizer, _, version, diff = load()
    try:
        model.to(device)
        store = SessionStore.from_bf16(bf16, device)
    finally:
        bf16.close()
    runs = []
    try:
        if store.count != 1024 or store.row_bytes != 3_244_032 or store.file:
            raise RuntimeError("Expected 1024 packed INT4 experts in RAM")
        decoder = GreedyDecoder(model)
        inputs = {}
        for session, (_, prompts) in SESSIONS.items():
            chats = [tokenizer.apply_chat_template([dict(role="user", content=prompt)],
                                                  tokenize=False, add_generation_prompt=True)
                     for prompt in prompts]
            inputs[session] = [tokenizer.encode(chat, add_special_tokens=False) for chat in chats]
        report = dict(
            model=str(MODEL), torch=torch.__version__, transformers=version,
            gpu=torch.cuda.get_device_name(device), first_block_cpu_max_diff=diff,
            tier=store.tier, expert_count=store.count, group_size=GROUP_SIZE,
            expert_bytes=store.row_bytes, capacity=CAPACITY, cache_fraction=CAPACITY / store.count,
            cache_mib=CAPACITY * store.row_bytes / MIB, warm_limit=WARM_LIMIT,
            tokens_per_prompt=TOKENS, prompts_per_session=2, runs=runs,
            domains=dict(A="Python/PyTorch systems coding", B="ML systems and GPU memory",
                         C="General science and reasoning", D="SQL and distributed systems"),
            protocol=[
                "One frozen INT4 checkpoint. Independent cold cache per policy after a discarded kernel warmup.",
                "Global LFU uses cumulative demand counts with LRU tie breaking. Profiled policies use LFU "
                "during S1 and reserve the current layer's active slots while applying learned priorities.",
                "Static installs frozen S1 priorities once before S2. Sleep updates global and domain EMAs "
                "from the last completed visit with alpha 0.4, then ranks by global + 3 times local.",
                "The incoming domain label is known. Sleep cost includes fitting, bounded prewarming and drain.",
                "Prefetch fits all prior visits. Each skipped top-m missing candidate lacked a qualifying "
                "source. Skips measure suppressed opportunities, not net traffic saved.",
                "Prefetch hits include in-flight matches in the predicted layer. Ready hits require completed DMA.",
                "Inference includes prefill and final drain. tok_s excludes Sleep. H2D and J include Sleep. "
                "Model setup and tokenization are excluded. EOS counts toward the fixed greedy token budget.",
                "TTFT is the request mean. ITL p95 uses pooled nearest rank. Peak VRAM is allocated MiB.",
                "Token parity compares every generated ID to the corresponding LRU request.",
            ],
        )
        with bind_int4(model, store):
            # Initialize eager CUDA kernels before the first timed policy.
            store.start_policy(LRU, device)
            decoder.generate(tokenizer.encode("Hello world", add_special_tokens=False), 2)
            store.release_cache()
            for name in POLICIES:
                print(f"\n{name}", flush=True)
                runs.append(run_policy(name, store, decoder, inputs, runs[0] if runs else None))
    finally:
        store.close()
    report["runtime_s"] = perf_counter() - start
    report["all_tokens_identical"] = all(r["ALL"]["token_parity"] == 1.0 for r in runs)
    print_tables(runs)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(f"\nSaved {REPORT} in {report['runtime_s']:.1f}s")
    if not report["all_tokens_identical"]:
        raise RuntimeError("INT4 token parity failed. See the per-request IDs in the report.")
    print("100.0% INT4 token parity across all five policies")


def self_test():
    """Exercise the actual RAM cache and routing hooks without model files."""
    torch.set_num_threads(1)
    trace = RoutingTrace(2, 4)
    trace.record(0, torch.tensor([[0, 1]] * 20))
    trace.record(1, torch.tensor([[0, 1]] * 11 + [[0, 2]] * 7 + [[1, 2], [1, 3]]))
    # Both sources have probabilities [0.90, 0.65, 0.40, 0.05]. In particular
    # the third candidate scores 0.80 in aggregate but must fail the gate.
    store = SessionStore(128, 128, 4)
    store.add_rows(torch.zeros(8, 3 * 128 * 128))
    try:
        for options, expected in [({}, (4, 2, 0, 0.5)),
                                  ({"confidence_threshold": THRESHOLD}, (2, 2, 2, 1.0))]:
            store.configure(6, SLEEP, "cpu", prefetch=4, **options)
            store.transitions = trace.fit()
            for layer in range(2):
                store.route(layer, torch.tensor([[0, 1]]))
                for expert in (0, 1):
                    store.fetch(4 * layer + expert)
            actual = (store.prefetch_issued, store.prefetch_hits,
                      store.prefetch_skipped_low_conf, store.prefetch_precision)
            assert actual == expected, actual
            assert store.wake_io.loads == store.misses + store.prefetch_issued
            print(f"Threshold {store.confidence_threshold:.2f}  hits/issued {actual[1]}/{actual[0]}"
                  f"  skipped {actual[2]}  precision {actual[3]:.1%}")

        # The cold first expert in a batch can be the next LFU victim.
        store.start_policy(LFU, "cpu", 2)
        store.start_visit("A")
        for key in (3, 3, 3, 2):
            store.fetch(key)
        store.route(0, torch.tensor([[0, 1]]))
        store.fetch(0)
        store.fetch(1)
        assert list(store.resident) == [3, 1] and store.freq[3] == 3

        class SyntheticDecoder:
            device = "cpu"

            def generate(self, prompt, tokens):
                # Repeat a small two-layer workload with domain-specific routes.
                for step in range(tokens):
                    source = (prompt[0] + step) % 4
                    store.route(0, torch.tensor([[source]]))
                    store.route(1, torch.tensor([[(source + 1) % 4]]))
                return Generation(prompt * tokens, 33.0, 2.0, [1.0] * (tokens - 1), 0, 0, 0, tokens)

        inputs = {s: [[ord(d)], [ord(d) + 1]] for s, (d, _) in SESSIONS.items()}
        runs = []
        for name in POLICIES:
            run = run_policy(name, store, SyntheticDecoder(), inputs, runs[0] if runs else None, 4)
            rows, total = run["sessions"], run["ALL"]
            assert rows["S1"]["sleep_ms"] == rows["S1"]["prefetch_issued"] == 0
            assert total["tokens"] == total["matched_tokens"] == 512
            assert total["hits"] + total["misses"] == 1024
            assert total["ttft_ms"] == 2 and total["itl_p95_ms"] == 1
            assert (total["prefetch_issued"] > 0) == (name == GATED)
            assert total["total_ms"] == rows["S8"]["cum_total_ms"]
            assert math.isclose(total["total_ms"], sum(r["total_ms"] for r in rows.values()))
            assert total["ms_per_committed_tok"] == total["total_ms"] / 512
            if name == STATIC:
                assert all(r["sleep_ms"] == 0 for r in list(rows.values())[2:])
            if name in (PERSISTENT, GATED):
                assert set(store.affinity) == {"*", "A", "B", "C", "D"}
            runs.append(run)
        json.dumps(runs, allow_nan=False)
        runs[0]["sessions"]["S1"]["requests"][0]["ids"][0] += 1
        changed = run_policy(LRU, store, SyntheticDecoder(), inputs, runs[0], 4)
        assert changed["ALL"]["token_parity"] == 511 / 512
    finally:
        store.close()
    print("Phase 13 synthetic CPU checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="CPU checks without model files")
    if parser.parse_args().self_test:
        self_test()
    else:
        benchmark()
