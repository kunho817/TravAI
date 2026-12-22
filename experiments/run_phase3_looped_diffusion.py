"""Phase 3: compare recurrent depth and block diffusion at 32 hot expert slots."""
from __future__ import annotations

import gc
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean
from typing import Any, BinaryIO

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travai.block_diffusion import LoopedBlockDiffusionMoE
from travai.config import RESULTS_DIR, ModelConfig, StorageConfig
from travai.dataset import Sample, SpecialTokens as T
from travai.storage_tier import NVMeExpertStore
from travai.telemetry import save_report

SEED = 2026
PROMPT_LEN = 6
TARGET_LEN = 16
SLOTS = 32
MIB = 1024**2
HIGH, LOW = "eval_high_reuse", "eval_low_reuse"
REPORT_PATH = RESULTS_DIR / "phase3_looped_diffusion_report.json"

# (name, physical layers, recurrent passes, (block size, denoising steps)).
# Zero denoising steps selects cached AR. Reuse the B16/S4 row in the sweep.
SWEEP = ((16, 4), (8, 4), (4, 4))
PLAN = (
    ("AR_4L_1Loop", 4, 1, ((1, 0),)),
    ("LoopedAR_2L_2Loop", 2, 2, ((1, 0),)),
    ("BlockDiff_4L_1Loop", 4, 1, SWEEP),
    ("dLoop_2L_2Loop", 2, 2, ((16, 2), *SWEEP)),
)


def build_phase3_dataset(seed: int = SEED) -> dict[str, list[Sample]]:
    """Four rounds of a state machine, with a separate vocabulary per round.

    A task advances the domain cursor by one or two. Two seed counters advance
    at different rates. The fourth field combines their low two bits. All
    splits contain both tasks in all eight domains, with disjoint prompts.
    """
    rng = random.Random(seed)
    splits: dict[str, list[Sample]] = {"train": [], HIGH: [], LOW: []}

    def sample(task: int, domain: int, pair: int) -> Sample:
        a, b = divmod(pair, 12)
        tokens = [T.BOS, (T.Q_FACT, T.Q_CHAIN)[task], 16 + domain, 24 + a, 36 + b, T.ANS]
        cursor = domain
        for base in range(48, 240, 48):
            cursor = (cursor + 1 + task) % 8
            a, b = (a + 1) % 12, (b + 5) % 12
            tag = 4 * (a % 4) + b % 4
            tokens.extend((base + cursor, base + 8 + a, base + 20 + b, base + 32 + tag))
        return Sample(tokens=tokens, prompt_len=PROMPT_LEN, domain_id=16 + domain,
                      task_type=("single", "double")[task])

    hot = []
    for domain in range(8):
        for task in range(2):
            pairs = rng.sample(range(12 * 12), 133)
            splits["train"].extend(sample(task, domain, p) for p in pairs[:128])
            hot.append((task, domain, pairs[128]))
            splits[LOW].extend(sample(task, domain, p) for p in pairs[129:])
    rng.shuffle(splits["train"])
    rng.shuffle(splits[LOW])
    rng.shuffle(hot)
    # Bursts of the same request expose temporal locality across queries.
    splits[HIGH] = [sample(*args) for args in hot for _ in range(4)]
    return splits


def train_model(
    model: LoopedBlockDiffusionMoE, samples: list[Sample], diffusion: bool,
    device: torch.device, steps: int = 192, batch_size: int = 64, lr: float = 8e-4,
) -> dict[str, Any]:
    """FP32 master weights and BF16 compute. Share the batch order across runs."""
    model.train()
    rows = torch.tensor([s["tokens"] for s in samples], device=device)
    shuffle = torch.Generator(device=device).manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    batches = iter(())
    history = []
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        if (indices := next(batches, None)) is None:
            batches = iter(torch.randperm(len(rows), generator=shuffle, device=device).split(batch_size))
            indices = next(batches)
        batch = rows.index_select(0, indices)
        scale = min(step / 12, 1.0) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        optimizer.param_groups[0]["lr"] = lr * scale
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if diffusion:
                ce, aux = model.compute_diffusion_loss(batch, prompt_len=PROMPT_LEN, mask_id=T.MASK)
            else:
                out = model(batch[:, :-1], mode="causal", return_aux=True)
                # ANS predicts the first answer. No prompt or EOS loss.
                logits = out.logits[:, PROMPT_LEN - 1:]
                ce = F.cross_entropy(logits.flatten(0, 1), batch[:, PROMPT_LEN:].reshape(-1))
                aux = out.aux_loss
            loss = ce + 0.01 * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 48 == 0 or step == steps:
            value = ce.item()
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite training loss at step {step}")
            history.append({"step": step, "ce_loss": value})
            print(f"  train {step:3}/{steps}  CE {value:.5f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    return {"steps": steps, "batch_size": batch_size, "lr": lr, "history": history,
            "train_sec": time.perf_counter() - start}


def nvme_volume(directory: Path) -> dict[str, str]:
    """Require an NVMe volume before training. The checkout may be on SATA."""
    if sys.platform != "win32":
        raise RuntimeError("This benchmark uses Windows direct I/O and volume verification")
    import _winapi
    import ctypes
    from ctypes import wintypes

    drive = directory.resolve().drive
    handle = _winapi.CreateFile("\\\\.\\" + drive, 0, 3, 0, _winapi.OPEN_EXISTING, 0, 0)
    try:
        # IOCTL_STORAGE_QUERY_PROPERTY with StorageDeviceProperty, standard query.
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        descriptor = ctypes.create_string_buffer(4096)
        count = wintypes.DWORD()
        if not kernel.DeviceIoControl(
            wintypes.HANDLE(handle), 0x002D1400, bytes(12), 12, descriptor,
            len(descriptor), ctypes.byref(count), None,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _winapi.CloseHandle(handle)
    data = descriptor.raw[:count.value]
    # STORAGE_DEVICE_DESCRIPTOR.ProductIdOffset and .BusType
    offset = int.from_bytes(data[16:20], "little")
    product = data[offset:].split(b"\0", 1)[0].decode("ascii", "replace").strip()
    if int.from_bytes(data[28:32], "little") != 17:  # BusTypeNvme
        raise RuntimeError(f"{drive} ({product}) is not NVMe. Set TRAVAI_NVME_DIR to an NVMe directory.")
    return {"drive": drive, "product": product, "bus": "NVMe"}


def _open_direct(path: Path) -> BinaryIO:
    """Bypass the Windows page cache as well as Python buffering."""
    import _winapi
    import msvcrt

    file_flag_no_buffering = 0x20000000
    handle = _winapi.CreateFile(
        str(path), _winapi.GENERIC_READ, 1, 0, _winapi.OPEN_EXISTING, file_flag_no_buffering, 0,
    )
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        _winapi.CloseHandle(handle)
        raise
    return os.fdopen(fd, "rb", buffering=0)


class DirectExpertStore(NVMeExpertStore):
    """Keep shared cache accounting and asynchronous H2D staging on direct reads."""

    def _read(self, path: Path, size: int) -> tuple[torch.Tensor, float]:
        if self._pending is not None:
            self._pending.synchronize()
            self._pending = None
        # Each 4 MiB bank is a multiple of the 64 KiB alignment we enforce.
        alignment = 65536
        if size % alignment:
            raise ValueError(f"Unaligned expert size {size}")
        if self._buffer is None or self._buffer.numel() < size:
            buffer = torch.empty(size + alignment, dtype=torch.uint8, pin_memory=True)
            offset = -buffer.data_ptr() % alignment
            self._buffer = buffer[offset:offset + size]
        raw = self._buffer[:size]
        view = memoryview(raw.numpy())
        start = time.perf_counter()
        with _open_direct(path) as stream:
            if os.fstat(stream.fileno()).st_size != size or stream.readinto(view) != size:
                raise OSError(f"Expected a complete {size}-byte expert at {path}")
        return raw, (time.perf_counter() - start) * 1000


@torch.inference_mode()
def benchmark_split(
    model: LoopedBlockDiffusionMoE, store: DirectExpertStore, samples: list[Sample],
    device: torch.device, name: str, split: str, block_size: int, denoise_steps: int,
) -> dict[str, Any]:
    """One cold cache per row, retained between requests. Always score 16 tokens."""
    model.eval()
    store.clear_vram_cache()
    store.reset_stats()
    rows = torch.tensor([s["tokens"] for s in samples], device=device)
    predictions = []
    latencies = []
    unique, first_block_unique, overlaps = [], [], []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for prompt in rows[:, :PROMPT_LEN].split(1):
        ids = prompt
        # Shorter blocks extend the generated prefix, never the gold prefix.
        blocks = TARGET_LEN // block_size if denoise_steps else 1
        for index in range(blocks):
            if denoise_steps:
                ids, diag = model.generate_block_diffusion(
                    ids, block_size=block_size, denoise_steps=denoise_steps, mask_id=T.MASK,
                )
            else:
                ids, diag = model.generate_ar(ids, max_new_tokens=TARGET_LEN)
            timings = diag["step_latencies_ms"]
            if len(timings) != (denoise_steps or TARGET_LEN):
                raise RuntimeError("Incomplete generation step diagnostics")
            latencies.extend(timings)
            # All generation calls in a row have the same number of steps.
            unique.append(diag["mean_unique_experts_per_step"])
            overlaps.append(diag["mean_step_overlap_rate"])
            if index == 0:
                first_block_unique.append(unique[-1])
        if ids.shape != (1, PROMPT_LEN + TARGET_LEN):
            raise RuntimeError(f"Unexpected generated shape {ids.shape}")
        predictions.append(ids[:, PROMPT_LEN:])
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device)
    stats = store.get_stats()
    if stats["max_vram_experts"] != SLOTS or not stats["misses"]:
        raise RuntimeError("Expected a cold 32-slot tiered run")
    correct = torch.cat(predictions).eq(rows[:, PROMPT_LEN:])
    committed = correct.numel()
    return {
        "name": name, "split": split, "eviction_policy": store.config.eviction_policy,
        "block_size": block_size, "denoise_steps": denoise_steps,
        "num_samples": len(samples), "total_tokens": committed, "total_steps": len(latencies),
        "token_acc": correct.sum().item() / committed,
        "exact_match": correct.all(dim=1).sum().item() / len(samples),
        "unique_experts_per_step": fmean(unique),
        "first_block_unique_experts_per_step": fmean(first_block_unique),
        "step_overlap_rate": fmean(overlaps),
        "cache_hit_rate": stats["hit_rate"],
        "nvme_mb_per_tok": stats["nvme_bytes_read"] / MIB / committed,
        "tokens_per_sec": committed / elapsed,
        "p95_step_ms": torch.tensor(latencies, dtype=torch.float64).quantile(0.95).item(),
        "peak_vram_mb": peak / MIB, "elapsed_sec": elapsed, "store_stats": stats,
    }


def print_table(runs: list[dict[str, Any]]) -> None:
    print("\nModel               Reuse Evict   B  S    Token      EM    E[U]   First  Overlap"
          "     Hit  MiB/tok    tok/s   p95 ms  VRAM MiB")
    for row in runs:
        reuse = "high" if row["split"] == HIGH else "low"
        print(
            f"{row['name']:19} {reuse:5} {row['eviction_policy'].upper():5} "
            f"{row['block_size']:3} {row['denoise_steps']:2} "
            f"{row['token_acc']:8.2%} {row['exact_match']:7.2%} "
            f"{row['unique_experts_per_step']:7.2f} {row['first_block_unique_experts_per_step']:7.2f} "
            f"{row['step_overlap_rate']:8.2%} {row['cache_hit_rate']:7.2%} "
            f"{row['nvme_mb_per_tok']:8.2f} {row['tokens_per_sec']:8.2f} "
            f"{row['p95_step_ms']:8.2f} {row['peak_vram_mb']:9.1f}"
        )
    print("B = block size, S = denoising steps (0 for AR), First = E[U] with the original prompt.")


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 3 requires a CUDA GPU with BF16 support")
    device = torch.device("cuda", torch.cuda.current_device())
    directory = Path(os.environ.get("TRAVAI_NVME_DIR", tempfile.gettempdir()))
    volume = nvme_volume(directory)
    splits = build_phase3_dataset()
    report: dict[str, Any] = {
        "seed": SEED, "gpu_name": torch.cuda.get_device_name(device), "torch_version": torch.__version__,
        "storage": volume, "max_vram_experts": SLOTS,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "protocol": {
            "queries": "Batch one, 16 committed tokens. Smaller blocks extend the generated prefix.",
            "cache": "Cold per row, warm across requests. All physical layers share 32 FP16 slots.",
            "io": "Direct unbuffered NVMe expert payload MiB, excluding metadata and SSD-internal traffic.",
            "timing": "Synchronized generation wall time. Step latencies include AR prefill in step zero.",
            "unique": "Distinct (layer, expert) per step across loops. First block fixes prompt length at 6.",
            "overlap": "Mean adjacent-step Jaccard within each generation call.",
        },
        "models": {}, "runs": [],
    }
    print(f"Phase 3 | {report['gpu_name']} | {volume} | c={SLOTS}", flush=True)
    for name, layers, loops, settings in PLAN:
        print(f"\n{name}", flush=True)
        torch.manual_seed(SEED)
        config = ModelConfig(
            vocab_size=256, max_seq_len=PROMPT_LEN + TARGET_LEN, n_layers=layers,
            default_loops=loops, num_experts=32, top_k=2, d_model=512, d_ff=2048,
            n_heads=8, dtype="float32",
        )
        model = LoopedBlockDiffusionMoE(config).to(device)
        params = sum(p.numel() for p in model.parameters())
        train_info = train_model(model, splits["train"], bool(settings[0][1]), device)
        print(f"  trained in {train_info['train_sec']:.2f}s", flush=True)
        model.eval().half()
        with tempfile.TemporaryDirectory(dir=directory, prefix="travai-phase3-") as tmp:
            store = DirectExpertStore(StorageConfig(
                store_dir=tmp, max_vram_experts=SLOTS, dtype="float16",
                pinned_buffer=True, record_io_trace=False,
            ))
            model.export_experts_to_store(store, free_vram=True)
            experts = layers * config.num_experts
            size = store.get_stats()["total_store_bytes"]
            if len(store.metadata) != experts or size != experts * 4 * MIB:
                raise RuntimeError(f"Unexpected expert export for {name}")
            report["models"][name] = {
                "model_config": config.to_dict(), "total_params": params, "train_info": train_info,
                "unique_experts": experts, "cache_ratio": SLOTS / experts, "store_mib": size / MIB,
            }
            gc.collect()
            torch.cuda.empty_cache()
            for block_size, steps in settings:
                for policy in ("lru", "lfu"):
                    # The attached store consults its policy at eviction time.
                    store.config.eviction_policy = policy
                    for split in (HIGH, LOW):
                        print(f"  B={block_size:2} S={steps} {policy} {split}", flush=True)
                        row = benchmark_split(
                            model, store, splits[split], device, name, split, block_size, steps,
                        )
                        report["runs"].append(row)
            del model, store
    save_report(report, REPORT_PATH)
    print_table(report["runs"])
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
