"""Parallel speculative proposals for a frozen greedy causal LM.

For distillation, pair the final verifier state at position t with embedding
E(x_t). The verifier already supplies x_{t+1} by greedy readout, so slot zero
targets x_{t+2}, and the last slot targets x_{t+K+1}. This lets verification
consume the pending greedy token and every proposed token in one pass.

Only the draft head owns trainable weights. Keep it, the input embedding and
the verifier's shared readout on the same device for inference.
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _Refinement(nn.Module):
    """Pre-norm, unmasked self-attention over the small set of parallel slots."""

    def __init__(self, width: int, heads: int, ff: int):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, ff, bias=False),
            nn.GELU(approximate="tanh"), nn.Linear(ff, width, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, k, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(b, k, 3, self.heads, d // self.heads)
        q, key, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, key, v)
        x = x + self.mix(y.transpose(1, 2).reshape(b, k, d))
        return x + self.ff(x)


def _readout(lm_head: nn.Module, hidden: Tensor) -> Tensor:
    weight = getattr(lm_head, "weight", None)
    if weight is not None and weight.is_floating_point():
        hidden = hidden.to(weight.dtype)
    return lm_head(hidden)


class ParallelDiffusionDraftHead(nn.Module):
    """Two deterministic refinement steps. No vocabulary weights or MoE calls."""

    def __init__(self, d_model: int = 2048, d_draft: int = 512, n_heads: int = 8,
                 d_ff: int = 1024, k: int = 4):
        super().__init__()
        if min(d_model, d_draft, n_heads, d_ff, k) < 1 or d_draft % n_heads:
            raise ValueError("Expected positive dimensions and d_draft divisible by n_heads")
        self.d_model, self.k = d_model, k
        # One projection, with a distinct block of output rows for each slot.
        self.in_proj = nn.Linear(2 * d_model, k * d_draft, bias=False)
        self.slot_emb = nn.Parameter(torch.empty(k, d_draft))
        nn.init.normal_(self.slot_emb, std=0.02)
        self.refine = nn.Sequential(
            _Refinement(d_draft, n_heads, d_ff), _Refinement(d_draft, n_heads, d_ff),
            nn.LayerNorm(d_draft),
        )
        self.out_proj = nn.Linear(d_draft, d_model, bias=False)
        self._capture = None

    def forward(self, h_t: Tensor, tok_emb_t: Tensor) -> Tensor:
        """Map two [batch, d_model] features to [batch, k, d_model]."""
        if h_t.ndim != 2 or h_t.size(1) != self.d_model or h_t.shape != tok_emb_t.shape:
            raise ValueError("Expected matching [batch, d_model] verifier features")
        features = torch.cat((h_t, tok_emb_t), dim=-1).to(self.in_proj.weight.dtype)
        slots = self.in_proj(features).view(h_t.size(0), *self.slot_emb.shape)
        return self.out_proj(self.refine(slots + self.slot_emb))

    def _scores(self, h_t: Tensor, tok_emb_t: Tensor, lm_head: nn.Module) -> Tensor:
        logits = _readout(lm_head, self(h_t, tok_emb_t))
        probs, ids = logits[0].softmax(-1, dtype=torch.float32).max(-1)
        # All OLMoE IDs are exactly representable in FP32.
        return torch.stack((ids.float(), probs))

    @torch.inference_mode()
    def capture_cuda_graph(self, lm_head: nn.Module) -> None:
        """Opt into single-stream, batch-one replay after placing both modules.

        Keep parameter storage fixed during replay. Call clear_cuda_graph()
        before moving, replacing or training either module. Save via state_dict.
        """
        weight = self.in_proj.weight
        if not weight.is_cuda or self.training:
            raise ValueError("Capture requires an eval-mode CUDA draft head")
        self.clear_cuda_graph()
        with torch.cuda.device(weight.device):
            h = weight.new_zeros(1, self.d_model)
            emb = torch.zeros_like(h)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._scores(h, emb, lm_head)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                scores = self._scores(h, emb, lm_head)
            self._capture = (lm_head, graph, h, emb, scores)

    def clear_cuda_graph(self) -> None:
        self._capture = None

    @torch.inference_mode()
    def score_slots(self, h_t: Tensor, tok_emb_t: Tensor, lm_head: nn.Module) -> Tensor:
        """Device-only [2, k] IDs and probabilities. Replay reuses output storage."""
        if h_t.shape != (1, self.d_model) or tok_emb_t.shape != h_t.shape:
            raise ValueError("Slot scoring requires two [1, d_model] inputs")
        if self._capture is None:
            return self._scores(h_t, tok_emb_t, lm_head)
        readout, graph, h, emb, scores = self._capture
        if readout is not lm_head or h.device != h_t.device or emb.device != tok_emb_t.device:
            raise ValueError("CUDA graph requires the original readout and device")
        h.copy_(h_t)
        emb.copy_(tok_emb_t)
        graph.replay()
        return scores

    @torch.inference_mode()
    def propose_with_confidence(
        self, h_t: Tensor, tok_emb_t: Tensor, lm_head: nn.Module,
        tau_conf: float = 0.45, max_k: int = 4,
    ) -> tuple[list[int], list[float], int]:
        """Return gated IDs, probabilities through max_k, and proposed width."""
        if not 0 <= tau_conf <= 1 or max_k < 0:
            raise ValueError("Expected tau_conf in [0, 1] and max_k >= 0")
        if max_k == 0:
            return [], [], 0
        # One small host read for the list API. Fail closed on NaN.
        tokens, confidence = self.score_slots(h_t, tok_emb_t, lm_head)[:, :max_k].tolist()
        chosen = []
        for token, p in zip(tokens, confidence):
            if not (p >= tau_conf):
                break
            chosen.append(int(token))
        return chosen, confidence, len(chosen)


class AbstainingPromptLookup:
    """Copy from the most recent occurrence of the longest matching suffix."""

    def __init__(self, max_k: int = 4, min_n: int = 2):
        if max_k < 0 or not 2 <= min_n <= 4:
            raise ValueError("Expected max_k >= 0 and min_n in [2, 4]")
        self.max_k, self.min_n = max_k, min_n

    def propose(self, prefix: list[int], max_k: int = 4) -> list[int]:
        width = min(self.max_k, max_k)
        if width <= 0 or len(prefix) <= self.min_n:
            return []
        # list.index scans in C. Check only occurrences of the suffix's last
        # token, excluding the final occurrence which has no continuation.
        stop = len(prefix) - 1
        start = self.min_n - 1
        best_end, best_n = 0, self.min_n
        while start < stop:
            try:
                end = prefix.index(prefix[-1], start, stop) + 1
            except ValueError:
                break
            for n in range(min(4, end), best_n - 1, -1):
                if prefix[end - n:end] == prefix[-n:]:
                    best_end, best_n = end, n
                    break
            start = end
        return prefix[best_end:best_end + width] if best_end else []


class HybridParallelDrafter:
    """Prefer exact 3/4-gram copies and run the neural head only on a miss."""

    def __init__(self, head: ParallelDiffusionDraftHead, tau_conf: float = 0.45,
                 max_k: int = 4):
        self.head, self.tau_conf = head, tau_conf
        self.lookup = AbstainingPromptLookup(max_k, min_n=3)

    def propose(self, prefix: list[int], h_t: Tensor, tok_emb_t: Tensor | Callable[[], Tensor],
                lm_head: nn.Module, max_k: int = 4) -> list[int]:
        width = min(max_k, self.lookup.max_k)
        copied = self.lookup.propose(prefix, width)
        if copied or width == 0:
            return copied
        emb = tok_emb_t() if callable(tok_emb_t) else tok_emb_t
        return self.head.propose_with_confidence(h_t, emb, lm_head, self.tau_conf, width)[0]


def train_parallel_draft_head(
    head: ParallelDiffusionDraftHead, lm_head: nn.Module, dataset_h: Tensor,
    dataset_tok_emb: Tensor, dataset_targets: Tensor, epochs: int = 12,
    batch_size: int = 256, lr: float = 1e-3, device: str | torch.device = "cuda",
) -> dict:
    """Fit only the draft head. Return epoch history and final held-out accuracies.

    Samples are randomly split once (90/10). The caller supplies a frozen readout
    on the target device. Training leaves the head in evaluation mode.
    """
    n = len(dataset_h)
    if n < 2 or min(epochs, batch_size) < 1 or lr <= 0:
        raise ValueError("Need at least two samples, positive epochs, batch size and LR")
    if (dataset_h.shape != (n, head.d_model) or dataset_tok_emb.shape != dataset_h.shape
            or dataset_targets.shape != (n, head.k)):
        raise ValueError("Expected [N, d_model] features and [N, k] target IDs")
    device = torch.device(device)
    head.clear_cuda_graph()
    head.to(device)
    params = tuple(p for p in head.parameters() if p.requires_grad)
    h, emb = (x.detach().to(device) for x in (dataset_h, dataset_tok_emb))
    targets = dataset_targets.detach().to(device, torch.long)
    weights = torch.tensor([1., .8, .6] + [.5] * head.k, device=device)[:head.k]
    weights = weights / weights.sum()
    n_val = max(1, n // 10)
    split = torch.randperm(n, device=device)
    val, train = split[:n_val], split[n_val:]
    opt = torch.optim.AdamW(params, lr=lr)
    steps = (len(train) + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def predict(idx: Tensor) -> Tensor:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            return _readout(lm_head, head(h[idx], emb[idx]))

    history = []
    for epoch in range(epochs):
        head.train()
        loss_sum = torch.zeros((), device=device)
        shuffled = train[torch.randperm(len(train), device=device)]
        for idx in shuffled.split(batch_size):
            opt.zero_grad(set_to_none=True)
            logits = predict(idx)
            ce = F.cross_entropy(logits.flatten(0, 1).float(), targets[idx].flatten(),
                                 reduction="none").view(len(idx), head.k)
            loss = (ce * weights).sum(1).mean()
            # Differentiate through the readout without accumulating verifier grads.
            loss.backward(inputs=params)
            opt.step()
            schedule.step()
            loss_sum += loss.detach() * len(idx)
        head.eval()
        with torch.no_grad():
            hits = torch.zeros(head.k, device=device, dtype=torch.long)
            for idx in val.split(batch_size):
                hits += (predict(idx).argmax(-1) == targets[idx]).sum(0)
            accuracy = {f"acc_k{i}": count / n_val for i, count in enumerate(hits.tolist(), 1)}
            history.append(dict(epoch=epoch + 1, loss=loss_sum.item() / len(train), **accuracy))
    opt.zero_grad(set_to_none=True)
    return {"history": history, **accuracy}


class _Verifier:
    """Resolve FastOLMoE and HF forward conventions once per request."""

    def __init__(self, model: nn.Module, cache, need_hidden: bool):
        self.model, self.cache = model, cache
        params = inspect.signature(model.forward).parameters
        variadic = any(p.kind == p.VAR_KEYWORD for p in params.values())
        self.cache_kw = "cache" if "cache" in params else "past_key_values"
        self.keep_kw = next((s for s in ("logits_to_keep", "num_logits_to_keep")
                             if s in params), None)
        self.kwargs = {key: True for key in ("use_cache", "return_dict")
                       if variadic or key in params}
        self.fast = need_hidden and "return_last_hidden" in params
        if self.fast:
            self.kwargs["return_last_hidden"] = True
        elif need_hidden and (variadic or "output_hidden_states" in params):
            self.kwargs["output_hidden_states"] = True

    def run(self, ids: Tensor, keep: int) -> tuple[list[int], Tensor | None]:
        kwargs = {self.cache_kw: self.cache, **self.kwargs}
        if self.keep_kw:
            kwargs[self.keep_kw] = keep
        output = self.model(input_ids=ids, **kwargs)
        if self.fast:
            output, hidden = output
        else:
            hidden = getattr(output, "last_hidden_state", None)
            states = getattr(output, "hidden_states", None)
            if hidden is None and states is not None:
                hidden = states if isinstance(states, Tensor) else states[-1]
        returned = getattr(output, "past_key_values", None)
        if returned is not None:
            self.cache = returned
        logits = output if isinstance(output, Tensor) else output.logits
        if logits.shape[1] < keep:
            raise RuntimeError("Verifier must return a logit row for every draft position")
        predictions = logits[0, -keep:].argmax(-1).tolist()
        return predictions, hidden[:, -keep:] if hidden is not None else None

    def commit(self, length: int, rejected: int) -> None:
        if rejected:
            # DynamicCache uses negative values as removal counts. Never crop(-0).
            try:
                self.cache.crop(-rejected)
            except ValueError:
                self.cache.crop(length)
        if self.cache.get_seq_length() != length:
            raise RuntimeError("KV cache disagrees with the committed prefix")


@torch.inference_mode()
def lossless_speculative_generate(
    model: nn.Module, lm_head: nn.Module, embed_tokens: nn.Module,
    prompt_ids: Sequence[int] | Tensor, max_new_tokens: int, drafter,
    cache_fn: Callable | None = None,
) -> tuple[list[int], dict]:
    """Generate a fixed-length continuation (including EOS), returning IDs and stats.

    Use an eval-mode, causal verifier with an empty mutable cache per request.
    Greedy parity requires the verifier's argmax to be invariant to chunk size.
    Supports a head, lookup, hybrid, None (AR), or a custom drafter implementing
    propose(prefix, h_t, tok_emb_t, lm_head) -> list[int]. Prefix includes the
    pending greedy token, while the features describe the last cached position.

    verify_calls and verify_ms include prefill. The histogram counts subsequent
    passes, including a forced zero at the budget boundary. abstain_steps counts
    actual empty proposals. Tokens emitted together have zero intervening ITL.
    """
    if isinstance(prompt_ids, Tensor):
        if prompt_ids.ndim == 2 and prompt_ids.size(0) == 1:
            prompt_ids = prompt_ids[0]
        if prompt_ids.ndim != 1:
            raise ValueError("Expected one prompt")
        prompt_ids = prompt_ids.tolist()
    prefix = list(prompt_ids)
    prompt_len = len(prefix)
    if not prefix or max_new_tokens < 0:
        raise ValueError("Expected a nonempty prompt and nonnegative token budget")
    stats = dict(proposed=0, accepted=0, verify_calls=0, abstain_steps=0, rollbacks=0,
                 k_histogram={}, draft_ms=0., verify_ms=0., ttft_ms=0., itl_ms=[], tok_s=0.)
    if not max_new_tokens:
        return [], stats
    if cache_fn is None:
        from transformers import DynamicCache
        cache_fn = DynamicCache
    need_hidden = drafter is not None and not isinstance(drafter, AbstainingPromptLookup)
    weight = getattr(embed_tokens, "weight", None)
    if weight is None:
        weight = next(model.parameters(), torch.empty(0))
    device = weight.device
    start = perf_counter()
    verifier = _Verifier(model, cache_fn(), need_hidden)
    inputs = torch.tensor([prefix], device=device, dtype=torch.long)
    first, states = verifier.run(inputs, 1)
    hidden = states[:, -1] if states is not None else None
    verifier.commit(prompt_len, 0)
    prefix.extend(first)
    cached_token = inputs[:, -1]
    last = perf_counter()
    stats["ttft_ms"] = stats["verify_ms"] = (last - start) * 1000
    stats["verify_calls"] = 1

    limit = prompt_len + max_new_tokens
    while len(prefix) < limit:
        # KV covers prefix[:-1]. Leave room for a greedy correction or bonus.
        budget = limit - len(prefix) - 1
        draft = []
        if budget and drafter is not None:
            if isinstance(drafter, AbstainingPromptLookup):
                draft = drafter.propose(prefix, budget)
            else:
                if hidden is None:
                    raise RuntimeError("Neural drafting needs the verifier's final hidden state")
                if isinstance(drafter, HybridParallelDrafter):
                    draft = drafter.propose(prefix, hidden, lambda: embed_tokens(cached_token),
                                            lm_head, budget)
                elif isinstance(drafter, ParallelDiffusionDraftHead):
                    draft = drafter.propose_with_confidence(
                        hidden, embed_tokens(cached_token), lm_head, max_k=budget)[0]
                else:
                    draft = drafter.propose(prefix, hidden, embed_tokens(cached_token),
                                            lm_head)[:budget]
            if not draft:
                stats["abstain_steps"] += 1
        k = len(draft)
        stats["proposed"] += k
        hist = stats["k_histogram"]
        hist[k] = hist.get(k, 0) + 1
        verify_start = perf_counter()
        stats["draft_ms"] += (verify_start - last) * 1000
        inputs = torch.tensor([[prefix[-1], *draft]], device=device, dtype=torch.long)
        predictions, states = verifier.run(inputs, k + 1)
        stats["verify_calls"] += 1
        matched = 0
        while matched < k and draft[matched] == predictions[matched]:
            matched += 1
        verifier.commit(len(prefix) + matched, k - matched)
        stats["accepted"] += matched
        stats["rollbacks"] += int(matched < k)
        prefix.extend(predictions[:matched + 1])
        # Never condition the next proposal on the rejected tail.
        hidden = states[:, matched] if states is not None else None
        cached_token = inputs[:, matched]
        now = perf_counter()
        stats["verify_ms"] += (now - verify_start) * 1000
        stats["itl_ms"].extend([(now - last) * 1000] + [0.] * matched)
        last = now
    stats["tok_s"] = max_new_tokens / (last - start)
    return prefix[prompt_len:], stats
