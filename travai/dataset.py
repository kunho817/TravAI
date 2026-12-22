"""Deterministic symbolic queries for the TravAI knowledge and reasoning benchmark."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypedDict

import torch
from torch.utils.data import DataLoader, Dataset

from .config import ExperimentConfig, ModelConfig


class SpecialTokens:
    PAD = 0
    BOS = 1
    EOS = 2
    SEP = 3
    Q_FACT = 4
    Q_CHAIN = 5
    Q_COPY = 6
    ANS = 7
    MASK = 8


_DOMAINS = range(16, 24)
_KEYS = range(24, 40)
_TASKS = {SpecialTokens.Q_FACT: "fact", SpecialTokens.Q_CHAIN: "chain"}
_PROMPT_LEN = 6  # Includes ANS. The first answer token is at index 6.
_IGNORE = -100


class Sample(TypedDict):
    tokens: list[int]
    prompt_len: int
    domain_id: int
    task_type: str


class TravAITokenizer:
    """Encode a symbolic query and its answer using integer IDs directly.

    The lower half of the non-special vocabulary represents values, including
    the symbols used as domains and keys. The upper half is exclusively for
    entities. The last fifth of entities enters the graph at holdout time.
    """

    def __init__(self, vocab_size: int = ModelConfig.vocab_size):
        # At least 24 value symbols and 24 entities for disjoint query pools.
        if vocab_size < 64:
            raise ValueError("vocab_size must be at least 64")
        self.vocab_size = vocab_size
        n_entities = (vocab_size - 16) // 2
        first = vocab_size - n_entities
        cutoff = vocab_size - n_entities // 5
        self.base_entities = range(first, cutoff)
        self.novel_entities = range(cutoff, vocab_size)

    def _fact(self, domain: int, entity: int, key: int) -> list[int]:
        # Domain-dependent substitutions make the same entity/key mean
        # different things across domains while sharing a learnable rule.
        d = domain - _DOMAINS.start
        e = entity - self.base_entities.start
        k = key - _KEYS.start
        width = self.base_entities.start - 16
        return [
            16 + x % width for x in (e + 17 * d, k + 7 * d, e + k + d, 3 * e + k + d)
        ]

    def _neighbor(self, domain: int, entity: int, key: int) -> int:
        # Each relation permutes its cohort without self-loops or time leakage.
        group = (
            self.base_entities if entity in self.base_entities else self.novel_entities
        )
        step = 1 + (3 * (domain - _DOMAINS.start) + key - _KEYS.start) % (
            len(group) - 1
        )
        return group[(entity - group.start + step) % len(group)]

    def _validate(self, task: int, domain: int, entity: int, key: int) -> None:
        if task not in _TASKS or domain not in _DOMAINS or key not in _KEYS:
            raise ValueError("invalid task, domain or attribute/relation ID")
        if entity not in self.base_entities and entity not in self.novel_entities:
            raise ValueError("invalid entity ID")

    def encode(self, task: int, domain: int, entity: int, key: int) -> list[int]:
        """Encode (task ID, domain ID, entity ID, attribute/relation ID)."""
        self._validate(task, domain, entity, key)
        if task == SpecialTokens.Q_FACT:
            answer = self._fact(domain, entity, key)
        else:
            mid = self._neighbor(domain, entity, key)
            answer = [mid, *self._fact(domain, mid, key)[:3]]
        return [
            SpecialTokens.BOS,
            task,
            domain,
            entity,
            key,
            SpecialTokens.ANS,
            *answer,
            SpecialTokens.EOS,
        ]

    def decode(self, tokens: Sequence[int]) -> tuple[int, int, int, int]:
        """Recover the query from an encoded prompt or complete sequence."""
        if (
            len(tokens) < _PROMPT_LEN
            or tokens[0] != SpecialTokens.BOS
            or tokens[_PROMPT_LEN - 1] != SpecialTokens.ANS
        ):
            raise ValueError("expected a BOS ... ANS prompt")
        task, domain, entity, key = map(int, tokens[1:5])
        self._validate(task, domain, entity, key)
        return task, domain, entity, key


def build_splits(
    vocab_size: int = ModelConfig.vocab_size, seed: int = ExperimentConfig.seed
) -> dict[str, list[Sample]]:
    """Sample disjoint prompts from a fixed graph. Only the high-reuse stream repeats.

    Each chain is paired with its second-hop fact in the same partition.
    Shuffling breaks adjacency while keeping the task mix equal across splits.
    The seed controls sampling and order, leaving the underlying facts fixed.
    """
    tokenizer = TravAITokenizer(vocab_size)
    rng = random.Random(seed)
    pairs_per_domain = {"base_train": 250, "base_val": 25, "wake_low_reuse": 16}
    hot_count = 4
    pool_size = sum(pairs_per_domain.values()) + hot_count
    splits: dict[str, list[Sample]] = {
        "base_train": [],
        "base_val": [],
        "wake_high_reuse": [],
        "wake_low_reuse": [],
        "holdout_novel": [],
    }

    def add_pair(split: str, domain: int, index: int, entities: range) -> None:
        entity_idx, key_idx = divmod(index, len(_KEYS))
        key = _KEYS[key_idx]
        chain = tokenizer.encode(
            SpecialTokens.Q_CHAIN, domain, entities[entity_idx], key
        )
        fact = tokenizer.encode(SpecialTokens.Q_FACT, domain, chain[_PROMPT_LEN], key)
        for tokens in (fact, chain):
            splits[split].append(
                Sample(
                    tokens=tokens,
                    prompt_len=_PROMPT_LEN,
                    domain_id=domain,
                    task_type=_TASKS[tokens[1]],
                )
            )

    # Sample flat indices without constructing the full entity x key product.
    base = tokenizer.base_entities
    novel = tokenizer.novel_entities
    hot: dict[int, list[int]] = {}
    for domain in _DOMAINS:
        pool = rng.sample(range(len(base) * len(_KEYS)), pool_size)
        for name, count in pairs_per_domain.items():
            for _ in range(count):
                add_pair(name, domain, pool.pop(), base)
        hot[domain] = pool
        for index in rng.sample(range(len(novel) * len(_KEYS)), 16):
            add_pair("holdout_novel", domain, index, novel)

    # Zipf frequencies over domains and a small set of workflows per domain.
    weights = [1 / rank for rank in range(1, len(_DOMAINS) + 1)]
    for domain in rng.choices(_DOMAINS, weights=weights, k=128):
        index = rng.choices(hot[domain], weights=weights[:hot_count])[0]
        add_pair("wake_high_reuse", domain, index, base)
    for samples in splits.values():
        rng.shuffle(samples)
    return splits


class TravAIDataset(Dataset):
    """Return right-padded sequences and unshifted labels for causal LM loss.

    The prompt through ANS is masked. Shift labels by one in the loss so the
    logits at ANS predict the first answer token. Use max_seq_len=11 to avoid
    counting padding when measuring expert routing on these fixed-size queries.
    """

    def __init__(
        self, samples: Sequence[Sample], max_seq_len: int = ModelConfig.max_seq_len
    ):
        if max_seq_len <= 0 or any(len(s["tokens"]) > max_seq_len for s in samples):
            raise ValueError(
                "max_seq_len must fit every complete sequence including EOS"
            )
        self.samples = samples
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        sample = self.samples[index]
        tokens = sample["tokens"]
        input_ids = torch.full((self.max_seq_len,), SpecialTokens.PAD, dtype=torch.long)
        input_ids[: len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()
        labels[: sample["prompt_len"]] = _IGNORE
        labels[input_ids == SpecialTokens.PAD] = _IGNORE
        return {
            "input_ids": input_ids,
            "labels": labels,
            "prompt_len": sample["prompt_len"],
            "domain_id": sample["domain_id"],
            "task_type": sample["task_type"],
        }


def make_dataloader(
    samples: Sequence[Sample],
    max_seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    *,
    seed: int = ExperimentConfig.seed,
) -> DataLoader:
    """Use an independent, reproducible shuffle stream for each loader."""
    return DataLoader(
        TravAIDataset(samples, max_seq_len),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


_TokenRows = Sequence[int] | Sequence[Sequence[int]] | torch.Tensor


def evaluate_exact_match(
    pred_tokens: _TokenRows, target_tokens: _TokenRows, eos_id: int = SpecialTokens.EOS
) -> float:
    """Compare one answer or average a batch, ignoring EOS and everything after it.

    Pass generated suffixes without the prompt. Targets may be masked dataset
    labels. Empty batches score zero. Padding before an explicit EOS counts
    as part of the answer.
    """

    def rows(tokens: _TokenRows) -> list[list[int]]:
        if isinstance(tokens, torch.Tensor):
            if tokens.ndim not in (1, 2):
                raise ValueError("expected a token vector or a batch of token vectors")
            tokens = tokens.tolist()
        if not len(tokens):
            return []
        if isinstance(tokens[0], (Sequence, torch.Tensor)):
            return [
                row.tolist() if isinstance(row, torch.Tensor) else list(row)
                for row in tokens
            ]
        return [list(tokens)]

    def answer(ids: list[int]) -> list[int]:
        if eos_id in ids:
            return ids[: ids.index(eos_id)]
        while ids and ids[-1] == SpecialTokens.PAD:
            ids.pop()
        return ids

    predictions, targets = rows(pred_tokens), rows(target_tokens)
    if not predictions or not targets:
        return 0.0
    if len(predictions) != len(targets):
        raise ValueError("prediction and target batch sizes must match")
    matches = 0
    for pred, target in zip(predictions, targets):
        expected = answer([token for token in target if token != _IGNORE])
        matches += answer(pred) == expected
    return matches / len(targets)
