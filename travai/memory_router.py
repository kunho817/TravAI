"""Phase 8: SSD RAG Store & Economic Memory Router (RAG vs Sleep Adapter Break-Even Policy)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MemoryRecord:
    key: str
    category: str  # "stable_high" | "oneoff" | "volatile"
    prompt_tokens: list[int]
    value_tokens: list[int]
    is_volatile: bool = False
    access_count: int = 0
    promoted: bool = False


class SSDRAGStore:
    """Real disk-backed key-value episodic & volatile fact store with exact byte/latency accounting."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._offsets: dict[str, tuple[int, int]] = {}
        self._meta: dict[str, MemoryRecord] = {}
        self.reset_stats()

    def reset_stats(self) -> None:
        self.reads = 0
        self.bytes_read = 0
        self.io_ms = 0.0

    def save_all(self, records: list[MemoryRecord]) -> int:
        self._offsets.clear()
        self._meta.clear()
        offset = 0
        with open(self.store_path, "wb") as f:
            for rec in records:
                payload = json.dumps(
                    {
                        "key": rec.key,
                        "category": rec.category,
                        "prompt": rec.prompt_tokens,
                        "value": rec.value_tokens,
                        "is_volatile": rec.is_volatile,
                    }
                ).encode("utf-8") + b"\n"
                f.write(payload)
                self._offsets[rec.key] = (offset, len(payload))
                self._meta[rec.key] = rec
                offset += len(payload)
        return offset

    def update_record(self, key: str, new_value_tokens: list[int]) -> None:
        """Append updated volatile fact to disk and repoint index (O(1) immediate update, zero sleep cost)."""
        rec = self._meta[key]
        rec.value_tokens = list(new_value_tokens)
        payload = json.dumps(
            {
                "key": rec.key,
                "category": rec.category,
                "prompt": rec.prompt_tokens,
                "value": rec.value_tokens,
                "is_volatile": rec.is_volatile,
            }
        ).encode("utf-8") + b"\n"
        with open(self.store_path, "ab") as f:
            offset = f.tell()
            f.write(payload)
        self._offsets[key] = (offset, len(payload))

    def retrieve(self, key: str) -> list[int]:
        """Read the raw record directly from NVMe SSD and return its value tokens."""
        offset, length = self._offsets[key]
        t0 = time.perf_counter()
        with open(self.store_path, "rb") as f:
            f.seek(offset)
            raw = f.read(length)
        self.io_ms += (time.perf_counter() - t0) * 1000.0
        self.reads += 1
        self.bytes_read += len(raw)
        obj = json.loads(raw.decode("utf-8"))
        return list(obj["value"])

    def get_stats(self) -> dict[str, Any]:
        return {
            "rag_reads": self.reads,
            "rag_bytes_read": self.bytes_read,
            "rag_kb_read": round(self.bytes_read / 1024.0, 2),
            "rag_io_ms": round(self.io_ms, 2),
        }


@dataclass
class EconomicPolicyConfig:
    c_retrieval_ms: float = 4.0      # Per-query overhead of RAG lookup + extra context prefill/KV
    c_adapted_ms: float = 0.2        # Per-query marginal overhead of LoRA adapter
    c_sleep_per_item_ms: float = 45.0  # Amortized sleep training + validation cost per promoted item
    min_expected_queries: int = 8    # Safety floor before promoting


class EconomicMemoryRouter:
    """Decides per memory record whether to keep in SSD RAG or promote to Sleep LoRA adapter.

    Implements the break-even inequality:
        N * (C_retrieval - C_adapted) > C_sleep + C_validation
    while strictly keeping volatile facts in editable SSD RAG storage.
    """

    def __init__(self, cfg: EconomicPolicyConfig) -> None:
        self.cfg = cfg

    def breakeven_n(self) -> float:
        delta = max(1e-6, self.cfg.c_retrieval_ms - self.cfg.c_adapted_ms)
        return self.cfg.c_sleep_per_item_ms / delta

    def decide(self, record: MemoryRecord, expected_future_queries: int) -> tuple[bool, str]:
        if record.is_volatile:
            return False, "volatile_keep_in_rag"
        n_star = self.breakeven_n()
        net_savings = expected_future_queries * (self.cfg.c_retrieval_ms - self.cfg.c_adapted_ms) - self.cfg.c_sleep_per_item_ms
        if expected_future_queries >= max(self.cfg.min_expected_queries, n_star) and net_savings > 0:
            return True, f"promote_to_sleep(N={expected_future_queries}>N*={n_star:.1f})"
        return False, f"low_reuse_keep_in_rag(N={expected_future_queries}<=N*={n_star:.1f})"

    def partition(
        self,
        records: list[MemoryRecord],
        expected_queries_map: dict[str, int],
    ) -> tuple[list[MemoryRecord], list[MemoryRecord]]:
        promote: list[MemoryRecord] = []
        keep_rag: list[MemoryRecord] = []
        for rec in records:
            ok, _reason = self.decide(rec, expected_queries_map.get(rec.key, 1))
            rec.promoted = ok
            if ok:
                promote.append(rec)
            else:
                keep_rag.append(rec)
        return promote, keep_rag
