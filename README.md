# TravAI — Sleep Consolidation × NVMe-Tiered MoE × LoopD

**TravAI** is an empirical research testbed validating a **3-Pillar AI Architecture** on a single consumer GPU (**RTX 3080 Ti 12 GB + Samsung 980 PRO NVMe SSD**):

1. **Brain-Like Sleep Consolidation**: Offline LoRA adaptation + **I/O-Aware Router Optimization** ($\lambda_{\text{io}}$) + Grounded Replay + Rollback Gate + Zero-Overhead LoRA Weight Merging (`merge_sleep_lora`).
2. **Escaping the VRAM Bandwidth Wall (NVMe-Tiered MoE)**: Keeping full MoE expert weights on NVMe SSD with a fixed VRAM cache ($c=32$ slots), **Zero-Copy 16-Slot Pinned Ring Pool**, `torch.cuda.Event` async synchronization, and Layer $l \to l+1$ **Co-activation Prefetching**.
3. **Looped Transformer + Diffusion Hybrid (dLoop & LoopD)**: Weight-tied recurrent depth + parallel block drafting, culminating in **LoopD** — a single-backbone **1-Loop Diffusion Drafter ($K=4$) + 2-Loop Exact Causal AR Verifier** delivering **100.0% lossless AR parity** with **0 MiB extra draft VRAM**.

---

## Key Empirical Highlights (RTX 3080 Ti + NVMe SSD)

| Phase | Experiment | Key Verified Result |
|---|---|---|
| **Phase 0–1** | 273M MoE NVMe Cache Sweep (`c=16/32/64/128`) | `c=64` reaches **83.6% of All-VRAM speed** at **27.5% VRAM** (FP16 logit diff `0.0`); LFU boosts `c=32` hit rate `25.7% → 47.3%`. |
| **Phase 2** | Sleep Consolidation (`c=32/128` LRU) | `Hit 13.95% → 91.82%` (LFU `94.05%`), NVMe **`-93.1%`** (`50.67 → 3.48 MiB/tok`), **`2.08×`** speedup (`72.0 → 149.9 tok/s`), `100%/99.5%/100%` EM. |
| **Phase 3–4** | **$2^3=8$ Factorial Synergy (A–H)** | Proved **Cache-Bound Phase Transition ($E[U] \le c$)**: Naive `dLoop + NVMe` thrashes (`E[U]=55.3 > 32 → Hit 0.0%`), while Sleep compresses `E[U] → 31.1` → **`Hit 85.3%`**, NVMe **`-91.7%`**, **`434.9 tok/s (4.17×)`** — **2.02× faster than All-VRAM AR at 72.2% less VRAM**. |
| **Phase 5 & 5B** | Real English BPE-4096 (TinyShakespeare → WikiText-2) | AR+Sleep cuts NewPPL **23.2×** (`8514→367`) & NVMe `-71.1%`. Warm-Start `dLoop` + $\lambda_{\text{io}}$ Pareto sweep maps real Perplexity vs NVMe boundary (`Hit 0%→99.3%`, `24.8→255.4 tok/s`). |
| **Phase 6 & 6B** | 10-Cycle Stability + Domain Shift (C06) + EMA | Grounded Replay + Rollback Gate preserves **`Base EM 100%`** (`HotJac 0.89`); Unverified Self-Replay collapses in Cycle 1 (`Base EM 3.1%`). |
| **Phase 7B** | Zero-Copy Pinned Ring Pool Async Prefetch | **4-stage monotonic speedup**: `51.7 → 63.9 → 68.9 → 83.6 tok/s (+61.7%)`, **`P95 51.2 → 21.4 ms (-58.2%)`**, `Hit 79.0%`, `Prec 94.5%`. |
| **Phase 8B** | Economic Memory Router ($N^*=12.1$) + LoRA Merge | **100% EM** across stable, one-off, and mid-stream volatile updates (All-Sleep fails volatile at `0%`), `-58.8%` tokens, `-75.1%` sleep cost, and **6.0% faster inference than All-RAG** (`5.22s vs 5.56s`). |
| **Phase 9** | **LoopD (1-Loop Draft $K=4$ + 2-Loop Exact Verify)** | **100.0% bit-for-bit AR parity**, **0 MiB extra VRAM** (`165.4 MiB`); Sleep boosts acceptance **`5.8% → 25.6%`** (`1.99 tok/verify`), `Hit 94.3%`, NVMe **`-98.5%`**, **`92.0 tok/s` (+25.9% over Post-Sleep AR, 11.5× over Pre-Sleep AR)**. |
| **Phase 10–11** | Scientific Validation + KV-Cached LoopD | Fixed Phase 4 trace isolation (`H: 3.73×`, exact `P(D<32) == Hit%`). KV-Cache jumped AR **`106.5 → 413.7 tok/s (3.88×)`**; uncovered **Verification Expert Explosion** on MoE. |
| **Phase 12A–13** | Real 13.8 GB Pretrained `OLMoE-1B-7B-0125-Instruct` | Ran 6.9B (16L×64E, 13.8 GB BF16) on 12 GB RTX 3080 Ti (`4.0–7.1 GB` VRAM, `max_diff=0.0`); INT4 achieved `3.88×` compression (`93.2%` Hit in `3.35 GB` VRAM); Confidence-Gated Prefetch skipped 20,535 wasted transfers. |
| **Phase 14A** | **`FastOLMoE` Batched BMM + `O(1)` Eviction** | **`6.42 → 21.08–22.35 tok/s` (`3.28×`, 100.0% parity)**; `O(1)` eviction resolved Phase 13's Python overhead so **`TravAI_Sleep` beat `LRU` by `+4.9%` including Sleep cost**. |
| **Phase 15–15B** | **`TurboOLMoE` INT8 + Hybrid Parallel LoopD (`7.85 GB` VRAM)** | **0.99996 weight cosine vs BF16** (`98.44%` top-1); **`TurboAR 27.84 tok/s`** → **`Hybrid LoopD 30.66 tok/s`** overall (**6.26× vs Phase 12A**), **Code Editing `33.79–34.66 tok/s` (`1.23–1.26×` vs TurboAR, `100.00%` exact parity)**, **Coding `33.95 tok/s` (`1.16×` vs TurboAR)**. |
| **Phase 16** | **True `C:` Samsung 980 PRO NVMe (`FILE_FLAG_NO_BUFFERING`, `2.38 GB` VRAM)** | Discovered `D:` was a `43.8 MiB/s` SATA HDD; moving INT4 experts to real `C:` NVMe (`6,333 MiB/s`, ZERO RAM mirror) jumped speed **`0.34 → 9.94 tok/s` (`29.23×`)** at **`2.38 GB` Peak VRAM** (`c=320`, `100.0%` parity). |
| **Phase 17** | **6.9B Local 2-Loop Recurrent `OLMoE-R2` on `C:` NVMe** | Layers 4–11 weight-tied 2-loop recurrence (`24` logical layers, `KV[layer, loop]`): **PPL `21.28 → 17.62 (Loop2 OFF) → 14.44 (Loop2 ON)` (-18.0% strictly from Loop 2!)**, **Cross-Loop Expert Overlap `87.75%`**. |
| **Phase 18–19** | **ALL 3 PILLARS ACTIVE: 6.9B `TravAI-OLMoE-R2D` + Backbone Sleep on `C:` NVMe** | **`2.36 GB` Peak VRAM** (`c=320`), `FILE_FLAG_NO_BUFFERING` NVMe + 2-Loop + Native Block Diffusion (`B=4`) + Real 6.9B Backbone Sleep: **`gate_passed=True`**, **Wake New PPL `2,847 → 126.5` (`22.5×↓`)**, **Base PPL `10.28 → 10.14` (0 forgetting)**, **`Distinct-2 = 0.919`**, **`90.23%` cross-loop overlap**, `5.24 tok/s`. |

---

## Documentation & Visualization

- **Comprehensive Research Report**: [`TRAVAI_RESEARCH_REPORT.md`](TRAVAI_RESEARCH_REPORT.md)
- **Interactive Dashboard**: Open [`results/dashboard.html`](results/dashboard.html) in any browser (single self-contained HTML file with SVG charts & tables for Phases 1–9).
- **Engineering & Research Backlog**: [`BACKLOG.md`](BACKLOG.md)
- **Initial Architecture Debate**: [`architecture_debate_report.md`](architecture_debate_report.md)

---

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt

# Run individual empirical phases on a CUDA GPU
python experiments/run_phase0_1.py               # Phase 0-1: NVMe cache sweep
python experiments/run_phase2_sleep.py           # Phase 2: Sleep + I/O-Aware Router
python experiments/run_phase3_looped_diffusion.py # Phase 3: Expert Explosion & dLoop
python experiments/run_phase4_integrated.py      # Phase 4: 2^3=8 3-Pillar Synergy
python experiments/run_phase5_nlp.py             # Phase 5: Real English BPE-4096
python experiments/run_phase5b_nlp_dloop.py      # Phase 5B: Warm-Start dLoop + Pareto Sweep
python experiments/run_phase6_long_horizon.py    # Phase 6B: 10-Cycle Stability + EMA
python experiments/run_phase7_prefetch.py        # Phase 7B: Zero-Copy Async Prefetch
python experiments/run_phase8_memory_router.py   # Phase 8B: Economic Memory Router + LoRA Merge
python experiments/run_phase9_loopd.py           # Phase 9: LoopD Lossless Speculative Acceleration
```

> **Note**: Large model checkpoints (`.pt`) and packed NVMe expert dumps (`.bin`) are excluded via `.gitignore` and are automatically generated by the experiment scripts.

---

## Repository Structure

```text
TravAI/
├── travai/                      # Core architecture & systems modules
│   ├── model.py                 # 273M Tiered MoE backbone
│   ├── storage_tier.py          # NVMeExpertStore (LRU/LFU)
│   ├── sleep_consolidation.py   # LoRA, I/O-Aware Router, EMA Hot Experts, Weight Merging
│   ├── block_diffusion.py       # Weight-tied Looped Block Diffusion MoE
│   ├── async_prefetch.py        # 16-slot Pinned Ring Pool + Co-activation Prefetcher
│   ├── memory_router.py         # SSD-RAG + N* Economic Memory Router
│   ├── nlp_dataset.py           # TinyShakespeare + WikiText-2 + Rust BPE-4096
│   └── telemetry.py             # NVMe I/O, VRAM, latency, and throughput profiling
├── experiments/                 # Reproducible benchmark scripts (Phase 0–9)
├── results/                     # Verified JSON reports + interactive dashboard.html
├── TRAVAI_RESEARCH_REPORT.md    # Full empirical research report
├── BACKLOG.md                   # Tracked issues, fixes, and future research items
└── architecture_debate_report.md
```
