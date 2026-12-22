"""Shared configuration and interface contracts for TravAI Phase 0-4 experiments."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(r"D:\d\TravAI")
DATA_DIR = PROJECT_ROOT / "data"
EXPERT_STORE_DIR = DATA_DIR / "experts"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass
class ModelConfig:
    vocab_size: int = 512
    max_seq_len: int = 128
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 4
    num_experts: int = 32
    top_k: int = 2
    d_ff: int = 2048
    dropout: float = 0.0
    default_loops: int = 1  # Phase 3: >1 enables recurrent depth (weight-tied looping)
    dtype: str = "float16"  # "float16" | "bfloat16" | "float32"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StorageConfig:
    store_dir: str = str(EXPERT_STORE_DIR)
    max_vram_experts: int = 32  # Total hot expert slots across all layers in VRAM
    eviction_policy: str = "lru"  # "lru" | "lfu"
    dtype: str = "float16"
    pinned_buffer: bool = True
    record_io_trace: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentConfig:
    seed: int = 2026
    device: str = "cuda"
    train_steps: int = 250
    batch_size: int = 32
    lr: float = 1e-3
    eval_samples: int = 64
    gen_tokens: int = 16
    model: ModelConfig = None  # type: ignore[assignment]
    storage: StorageConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = ModelConfig()
        if self.storage is None:
            self.storage = StorageConfig()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
