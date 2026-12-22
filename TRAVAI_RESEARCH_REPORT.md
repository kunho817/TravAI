# TravAI: 수면 통합 · NVMe 계층형 MoE · 루프 확산 하이브리드(LoopD) 아키텍처 실증 연구 보고서

> **작성일**: 2026-12-22  
> **실증 환경**: NVIDIA GeForce RTX 3080 Ti (12 GB VRAM) · 64 GB DDR4 RAM · Samsung 980 PRO NVMe SSD · PyTorch 2.6.0+cu124 (FP32+BF16 학습 / FP16 NVMe 추론)  
> **인터랙티브 대시보드**: `results/dashboard.html` · **백로그 트래커**: `BACKLOG.md`

---

## 1. 초록 (Executive Summary)

본 연구는 현대 대형 언어 모델(LLM)의 세 가지 근본적 한계 — **(1) 정적 가중치와 온라인 지속 학습의 어려움**, **(2) GPU 연산 성능이 아닌 VRAM 용량·대역폭에 종속되는 '대역폭의 벽(Memory Bandwidth Wall)'**, **(3) 자기회귀(AR) 디코딩의 순차 병목** — 을 해결하기 위해 제안된 **3대 축 통합 아키텍처(TravAI)**의 정합성을 분석하고, 실제 단일 소비자 GPU(RTX 3080 Ti) + NVMe SSD 환경에서 **Phase 0부터 Phase 9까지 전 구간을 실증 검증**한 결과입니다.

### 핵심 실증 결론
1. **단독 결합의 함정과 3대 축 상전이(Phase Transition) 입증 (Phase 3–4)**:
   - 블록 확산(Block Diffusion)과 NVMe MoE를 단순 결합하면 한 스텝에 참조하는 고유 전문가 수 $E[U]$가 VRAM 캐시 슬롯 $c$를 초과하는 **Expert Explosion** ($E[U] = 55.28 > c = 32$)이 발생해 캐시 적중률이 **`0.0%`**로 붕괴합니다.
   - 여기에 **수면 통합(Sleep Consolidation: LoRA + I/O-Aware Router)**을 결합하자 $E[U]$가 `55.28 → 31.06 (≤ 32)`으로 압축되며 캐시 적중률이 **`0.0% → 85.3%`**로 급변(상전이), NVMe 읽기량 **`-91.7%`** (`45.06 → 3.73 MiB/tok`), 처리량 **`4.17×`** (`104.3 → 434.9 tok/s`), 정확도 **`100% / 100% / 100%`**를 달성했습니다. 이는 **All-VRAM AR 기준선보다 72.2% 적은 VRAM(150 MiB)으로 2.02× 더 빠른 속도**입니다.
2. **자연어 실증과 LoopD 무손실 투기적 가속 완성 (Phase 5, 5B, 9)**:
   - 실제 영문 코퍼스(BPE-4096, TinyShakespeare → WikiText-2)에서 순수 From-Scratch Masked Diffusion은 모드 붕괴(`"the the..."`, PPL 518.9)를 겪었으나, **AR→Diffusion Warm-Start(Phase 5B)**로 개선하고 최종적으로 **단일 Weight-Tied 모델 기반 LoopD(1-Loop 병렬 Diffusion 초안 $K=4$ + 2-Loop Exact Causal AR 검증, Phase 9)**로 품질 문제를 원천 해결했습니다.
   - **LoopD**는 추가 Draft 모델 VRAM **`0 MiB`**로 AR과 **비트 단위 100.0% 동일 출력**을 보장하면서, Sleep + LoRA 병합 후 초안 채택률이 **`5.8% → 25.6%`** (`1.99 tok/verify`), 캐시 적중률 **`94.3%`**, NVMe **`-98.5%`** (`579.7 → 8.44 MiB/tok`), 속도 **`92.0 tok/s`**를 기록해 **Post-Sleep AR(`73.1 tok/s`) 대비 +25.9%, Pre-Sleep AR(`8.0 tok/s`) 대비 11.5× 가속**을 달성했습니다.
3. **시스템 공동 설계(Systems Co-Design) 및 경제적 메모리 라우팅 실증 (Phase 6–8B)**:
   - **10사이클 장기 안정성(Phase 6/6B)**: Grounded Replay + Rollback Gate는 10사이클 및 도메인 이동(C06)을 거쳐 `Base EM 100%`를 보존한 반면, 비검증 Self-Replay는 단 1사이클 만에 `Base EM 3.1%`로 Model Collapse가 발생했습니다.
   - **Zero-Copy Pinned Ring Pool Async Prefetch (Phase 7B)**: Co-activation 예측(정밀도 94.5%) + 16-슬롯 사전 할당 Pinned Ring + `fh.readinto()` + `torch.cuda.Event`로 **`51.7 → 83.6 tok/s (+61.7%)`**, **`P95 51.2 → 21.4 ms (-58.2%)`** 단조 가속을 구현했습니다.
   - **경제적 메모리 라우터 + LoRA Weight Merging (Phase 8/8B)**: 손익분기 재사용 횟수 $N^* = 12.1$ 기준으로 안정 고빈도 지식만 Sleep으로 승격하고 일회성·휘발성 지식은 SSD-RAG에 유지함으로써 **전 카테고리 100% EM**, 프롬프트 토큰 **`-58.8%`**, Sleep 비용 **`-75.1%`**, 그리고 LoRA 병합(`max_diff = 3.8e-6`)을 통해 **All-RAG보다 6.0% 더 빠른 추론 속도**를 달성했습니다.

---

## 2. 전 단계 실증 결과 종합 (Phase 0 – Phase 9)

| Phase | 검증 목표 | 모델 / 데이터셋 | 핵심 지표 (Before → After) | 판정 |
|---|---|---|---|---|
| **Phase 0–1** | 273M MoE NVMe 계층 캐시 스윕 (`c=16/32/64/128`, LRU vs LFU) | 4L×32E (128 exp, 512 MiB FP16) · Zipf Synthetic | `c=32`: LFU가 Hit `25.7% → 47.3%`, NVMe `-29%`, 속도 `+30.7%`. `c=64`: 27.5% VRAM으로 All-VRAM 속도의 `83.6%` 달성 (FP16 logit diff `0.0`) | **성공** |
| **Phase 2** | 수면 통합 (Wake 1 vs LoRA Only vs LoRA + I/O Router) | 273M MoE · `c=32/128` LRU | Base/New/Hold EM `100%/99.5%/100%`, Hit `13.95% → 91.82%` (LFU `94.05%`), NVMe **`50.67 → 3.48 MiB/tok (-93.1%)`**, **`72.0 → 149.9 tok/s (2.08×)`**, P95 `35.3 → 10.4 ms` | **성공** |
| **Phase 3** | Weight-Tied Loop & Block Diffusion (`Expert Explosion` 검증) | 4L vs 2L×2Loop · AR vs BlockDiff ($B=16$) | `LoopedAR`가 NVMe 반감(`31.8→15.9 MiB/tok`). 반면 `BlockDiff_4L` (`E[U]=94.5`)과 `dLoop` (`E[U]=54.9`)은 88% 스텝 중복에도 `E[U]>32`로 **`Hit 0.0%` 스래싱** 입증 | **가설 입증** |
| **Phase 4** | **2³ = 8 요인 실험 (A–H)** — 3대 축 통합 시너지 | 8조합 전체 · `c=32` LRU | **G → H 상전이**: `E[U] 55.28 → 31.06`, Hit **`0.0% → 85.3%`**, NVMe **`45.06 → 3.73 MiB/tok (-91.7%)`**, **`104.3 → 434.9 tok/s (4.17×)`**, VRAM `150 MiB`, EM `100%` | **핵심 돌파** |
| **Phase 5** | 실제 자연어 (BPE-4096: TinyShakespeare → WikiText-2) | AR (A/C/E) vs From-Scratch dLoop (G/H) | **AR 트랙 성공**: NewPPL `8514 → 367` (23.2×), Hit `26.3%→76.0%`, NVMe `-71.1%`, `95.5→134.0 tok/s`. **From-Scratch dLoop 실패**: PPL `518.9` / `"the the..."` 붕괴 | **부분 성공** |
| **Phase 5B** | AR→Diffusion Warm-Start + 실제 영문 $\lambda_{\text{io}}$ 파레토 스윕 | 2L×2Loop · BPE-4096 · `c=32/64` LRU | Base PPL `110.1` 보존, NewPPL `22,159 → 750` (29.5×), `E[U] 63.1→17.0`, Hit `0%→99.3%`, **`24.8 → 255.4 tok/s (10.3×)`**. $\lambda=0.0\to0.1$에서 Base PPL `144.6→241.4` 파레토 경계 규명 | **해결 + 파레토 규명** |
| **Phase 6/6B** | 10사이클 장기 Wake–Sleep + 도메인 이동(C06) + EMA Hot Experts | Grounded Replay vs Self-Replay · `c=32/128` | Grounded: `Base EM 100%`, `Cum New 82.5%`, EMA로 `HotJac 0.89` 안정화, Rollback Gate 정상 보호. Self-Replay: **C01에서 `Base 3.1%` 붕괴** | **안정성 입증** |
| **Phase 7/7B** | Async NVMe Prefetch + Zero-Copy 16-슬롯 Pinned Ring Pool | 4단계 파이프라인 · `c=32/128` LRU | 7A 병목(`71.1→31.8 tok/s`) 완전 해결 → **4단계 단조 가속**: `51.7 → 63.9 → 68.9 → 83.6 tok/s (+61.7%)`, **`P95 51.2 → 21.4 ms (-58.2%)`**, Hit `79.0%`, Prec `94.5%` | **완전 해결** |
| **Phase 8/8B** | 경제적 메모리 라우터 (All-RAG vs All-Sleep vs Hybrid) + LoRA Merge | 300 혼합 질의 (200 안정 + 60 일회 + 40 휘발) | Hybrid: 전 항목 **100% EM** (All-Sleep 휘발성 `0%`), 토큰 `-58.8%`, Sleep `-75.1%`, LoRA 병합(`max_diff 3.8e-6`)으로 **All-RAG 대비 Infer `-6.0%` 더 빠름** (`5.22s vs 5.56s`) | **완전 해결** |
| **Phase 9** | **LoopD** (1-Loop Diffusion 초안 $K=4$ + 2-Loop Exact AR 검증) | 단일 2L×2Loop · BPE-4096 · `c=32/64` LRU | **AR 대비 100.0% 무손실 일치**, 추가 VRAM `0 MiB`, Sleep 후 채택률 `5.8%→25.6%` (`1.99 tok/V`), Hit `94.3%`, NVMe **`-98.5%`**, **`92.0 tok/s` (+25.9% vs Post-Sleep AR, 11.5× vs Pre-Sleep AR)** | **최종 완성** |

---

## 3. Phase 9 LoopD 상세 실측표 (`c=32/64` LRU, FP16, BPE-4096)

| Condition | Base PPL | New PPL | Exact vs AR | Accept% | Tok/Verify | Hit% | NVMe (MiB/tok) | tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_AR_2Loop_PreSleep_NVMe` | 102.8 | 15,404.7 | 100.0% | — | 1.00 | 0.0% | 460.05 | 8.0 | 165.2 MiB |
| `2_LoopD_PreSleep_NVMe` | 102.8 | 15,404.7 | 100.0% | 5.8% | 1.22 | 0.0% | 579.66 | 6.3 | 165.2 MiB |
| `3_AR_2Loop_SleepMerged_NVMe` | 111.0 | 628.6 | 100.0% | — | 1.00 | 95.9% | 7.55 | 73.1 | 165.4 MiB |
| **`4_LoopD_SleepMerged_NVMe`** | **111.0** | **628.6** | **100.0%** | **25.6%** | **1.99** | **94.3%** | **8.44** | **92.0** | **165.4 MiB** |

---

## 4. 정직한 한계점 및 후속 연구 로드맵

1. **모델 스케일 확장 (1B–7B+ MoE & Lossless Speculative Sampling)**: 2-Layer 소형 모델의 greedy 반복 경향을 넘어, 대형 사전학습 모델 + Nucleus 투기적 샘플링 검증 필요.
2. **적응형 $\lambda_{\text{io}}$ 스케일링 (Backlog #7)**: 10사이클 이상 장기 도메인 누적 시 라우터 엔트로피 증가를 억제하기 위한 도메인 수 비례 $\lambda_{\text{io}}$ 조정 또는 모듈형 어댑터 슬롯 분리.
3. **Direct I/O / GPUDirect Storage (GDS)**: 64 GB RAM을 초과하는 100 GB+ MoE에서 OS 페이지 캐시 없는 순수 물리 NVMe 대역폭 한계 실측.
4. **대규모 공개 영문 코퍼스 확장 (Backlog #3)**: FineWeb / OpenWebText 서브셋 기반 장기 자연어 수면 벤치마크.
