"""Real natural-language corpus downloader & BPE (vocab=4096) dataset builder for TravAI Phase 5."""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import DATA_DIR

NLP_DIR = DATA_DIR / "nlp"

# Public, stable plain-text corpora representing two distinct natural-language domains:
# 1) Base domain: Classic narrative/dialogue English (TinyShakespeare + Pride & Prejudice)
# 2) New Wake domain: Technical/encyclopedic English (WikiText-2 valid/test or RFC/scientific prose)
BASE_SOURCES = [
    (
        "tiny_shakespeare.txt",
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    ),
    (
        "pride_prejudice.txt",
        "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    ),
]

NEW_DOMAIN_SOURCES = [
    (
        "wikitext2_valid.txt",
        "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
    ),
    (
        "wikitext2_test.txt",
        "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
    ),
]

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
MASK_ID = 3


def _download_if_missing(filename: str, url: str) -> Path:
    NLP_DIR.mkdir(parents=True, exist_ok=True)
    dest = NLP_DIR / filename
    if dest.is_file() and dest.stat().st_size > 10_000:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "TravAI-Research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _clean_text(raw: str) -> str:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("= ")]
    return "\n".join(lines)


def ensure_corpora() -> tuple[str, str]:
    base_parts: list[str] = []
    for fname, url in BASE_SOURCES:
        try:
            p = _download_if_missing(fname, url)
            base_parts.append(_clean_text(p.read_text(encoding="utf-8", errors="ignore")))
        except Exception as exc:
            print(f"[nlp_dataset] Warning: failed to fetch {fname}: {exc}", flush=True)

    new_parts: list[str] = []
    for fname, url in NEW_DOMAIN_SOURCES:
        try:
            p = _download_if_missing(fname, url)
            new_parts.append(_clean_text(p.read_text(encoding="utf-8", errors="ignore")))
        except Exception as exc:
            print(f"[nlp_dataset] Warning: failed to fetch {fname}: {exc}", flush=True)

    if not base_parts or not new_parts:
        raise RuntimeError("Failed to download required public English corpora.")
    return "\n\n".join(base_parts), "\n\n".join(new_parts)


def get_or_train_bpe_tokenizer(
    base_text: str,
    new_text: str,
    vocab_size: int = 4096,
) -> Tokenizer:
    tok_path = NLP_DIR / f"bpe_{vocab_size}.json"
    if tok_path.is_file():
        return Tokenizer.from_file(str(tok_path))

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<mask>", "<unk>"],
    )
    tok.train_from_iterator([base_text, new_text], trainer=trainer)
    tok.save(str(tok_path))
    return tok


def _chunk_tokens(ids: list[int], seq_len: int, stride: int) -> list[list[int]]:
    chunks: list[list[int]] = []
    for i in range(0, len(ids) - seq_len, stride):
        chunks.append(ids[i : i + seq_len])
    return chunks


def build_phase5_nlp_splits(
    *,
    vocab_size: int = 4096,
    seq_len: int = 96,
    seed: int = 2026,
) -> tuple[Tokenizer, dict[str, list[list[int]]]]:
    """Build real-English BPE splits:
    - base_train / base_val / holdout_base (chronologically split narrative corpus)
    - wake_new_train / wake_new_eval (chronologically split encyclopedic WikiText-2 corpus)
    """
    base_text, new_text = ensure_corpora()
    tok = get_or_train_bpe_tokenizer(base_text, new_text, vocab_size=vocab_size)

    base_ids = tok.encode(base_text).ids
    new_ids = tok.encode(new_text).ids

    # Strict chronological split (no overlap between train / val / holdout)
    n_base = len(base_ids)
    base_train_ids = base_ids[: int(n_base * 0.80)]
    base_val_ids = base_ids[int(n_base * 0.80) : int(n_base * 0.90)]
    holdout_base_ids = base_ids[int(n_base * 0.90) :]

    n_new = len(new_ids)
    wake_new_train_ids = new_ids[: int(n_new * 0.75)]
    wake_new_eval_ids = new_ids[int(n_new * 0.75) :]

    rng = random.Random(seed)
    base_train = _chunk_tokens(base_train_ids, seq_len, stride=seq_len // 2)
    base_val = _chunk_tokens(base_val_ids, seq_len, stride=seq_len)
    holdout_base = _chunk_tokens(holdout_base_ids, seq_len, stride=seq_len)
    wake_new_train = _chunk_tokens(wake_new_train_ids, seq_len, stride=seq_len // 2)
    wake_new_eval = _chunk_tokens(wake_new_eval_ids, seq_len, stride=seq_len)

    rng.shuffle(base_train)
    rng.shuffle(wake_new_train)

    splits = {
        "base_train": base_train[:6000],
        "base_val": base_val[:64],
        "holdout_base": holdout_base[:64],
        "wake_new_train": wake_new_train[:2500],
        "wake_new_eval": wake_new_eval[:64],
    }
    return tok, splits
