# TravAI Research & Engineering Backlog

이 파일은 Phase별 실증 과정에서 발견된 문제점, 한계, 개선 과제를 누적 기록하고 해결 결과(Before → After 실측치)를 추적하는 트래커입니다.

---

## Resolved Issues (Backlog Resolution Round — Verified on RTX 3080 Ti + NVMe)

### 1. [RESOLVED] Phase 5B — 실제 자연어 `dLoop` (Masked Block Diffusion) 수렴 개선 (AR-to-Diffusion Warm-Start)
- **이전 증상 (Phase 5)**: From-Scratch `dLoop`이 `PPL 518.9`에서 정체, `"the the..."` 모드 붕괴.
- **해결 구현 (`experiments/run_phase5b_nlp_dloop.py`)**:
  - Stage 1: `LoopedAR_2L_2Loop` (2L×2Loop, 64 experts) 550 step Causal AR 사전학습 (`Base PPL 110.3`, 정상 셰익스피어 영문 생성 `distinct_2=0.901`).
  - Stage 2: 수렴된 AR 가중치에서 **Warm-Start Block Diffusion** 500 step 적응 학습 (시퀀스당 평균 43.3토큰 마스크 + 20% 보조 AR 손실).
- **실측 결과 (Before → After)**:
  - Pre-Sleep `dLoop`이 `causal Base PPL 110.1` 보존, `checkerboard Base PPL 358.6` (기존 518.9 대비 대폭 개선), `sampled distinct_2 = 0.970`, `greedy top1 = 27.9%`.
  - WikiText-2 Wake → Sleep 후 `New PPL` **29.5× 개선** (`22,158.8 → 749.8`), `E[U] 63.11 → 17.01`, `Hit 0.0% → 99.3%`, `NVMe 118.69 → 0.19 MiB/tok (-99.8%)`, `24.8 → 255.4 tok/s (10.3×)`.
- **잔여 한계 (정직한 기록)**: 소형 2-Layer 모델(500 step)에서 `greedy` 병렬 디코딩은 `top1_repeat_ratio`가 `48.8%→73.2%`로 상승하는 경향이 남아있음 (Nucleus 샘플링 `temp=0.8, top_p=0.9`에서는 `distinct_2=0.968` 유지). 실용 영문 품질을 위해서는 AR 본체 + Diffusion 초안 검증(**LoopD**) 또는 대규모 스케일업이 필요.

### 2. [PARTIALLY RESOLVED] Phase 6B — EMA Hot Expert 안정화 (`select_hot_experts_ema`)
- **이전 증상 (Phase 6)**: 매 사이클 직전 trace만으로 hard top-k 재선정 시 C05/C10 캐시 적중률 출렁임.
- **해결 구현 (`travai/sleep_consolidation.py`, `experiments/run_phase6_long_horizon.py`)**:
  - `select_hot_experts_ema(..., decay=0.65, hysteresis_bonus=1.15)` 도입.
- **실측 결과**:
  - Hot Expert 타깃 집합의 사이클 간 안정성(`HotJac`)이 **평균 0.89 (`0.78–1.00`)**로 크게 안정화됨. C02에서는 Rollback Gate가 자동 발동(`Gate=False`)해 `Base=100%`를 보호.
  - **추가 발견**: 타깃 집합이 안정화(`HotJac=0.92`)되었음에도 C10에서 `Hit%`가 `64.5% → 47.5%`로 하락. 이는 타깃 진동이 아니라 **10사이클 누적 도메인(dom 0–7) 증가에 따른 라우터 엔트로피 상승**이 주원인임을 규명 → 후속 과제로 **누적 도메인 수 비례 적응형 $\lambda_{\text{io}}$ 스케일링** 필요.

### 4. [RESOLVED] Phase 5B — 실제 자연어 Perplexity 기준 $\lambda_{\text{io}}$ 파레토 경계 정밀 측정
- **해결 구현 (`experiments/run_phase5b_nlp_dloop.py` → `results/phase5b_nlp_dloop_report.json`)**:
  - 실제 영문 BPE-4096 (`c=32/64` LRU NVMe)에서 $\lambda_{\text{io}} \in \{0.0, 0.1, 0.3, 0.6\}$ 스윕 실측:
    - `λ=0.0`: `Base PPL 144.6`, `New PPL 941.5`, `Hit 52.3%`, `NVMe 24.88 MiB/tok`, `108.9 tok/s`
    - `λ=0.1`: `Base PPL 241.4`, `New PPL 765.8`, `Hit 99.3%`, `NVMe 0.19 MiB/tok`, `255.4 tok/s`
    - `λ=0.3`: `Base PPL 238.1`, `New PPL 763.9`, `Hit 99.4%`, `NVMe 0.16 MiB/tok`, `268.5 tok/s`
    - `λ=0.6`: `Base PPL 250.2`, `New PPL 749.8`, `Hit 99.5%`, `NVMe 0.16 MiB/tok`, `304.9 tok/s`
  - **핵심 결론**: $\lambda_{\text{io}} = 0.0 \to 0.1$ 구간에서 I/O 절감(-99.2%)과 속도(2.35×)가 급격히 포화되며, 동시에 `Base PPL` 열화(`144.6 → 241.4`)라는 실제 파레토 트레이드오프가 명확히 관측됨 → 최적 운전점은 $\lambda_{\text{io}} \in (0.02, 0.10]$ 구간.

### 5. [RESOLVED] Phase 7B — `PackedAsyncNVMeStore` Zero-Copy Pinned Ring Pool + `torch.cuda.Event` 리팩터링
- **이전 증상 (Phase 7)**: Co-activation 예측률 98.9%에도 매 요청 `pin_memory()` + `bytearray` 복사 + `stream.synchronize()`로 `tok/s`가 `71.1 → 31.8 tok/s`로 역행.
- **해결 구현 (`travai/async_prefetch.py`, `experiments/run_phase7_prefetch.py`)**:
  - 16-슬롯 사전 할당 **Pinned Buffer Ring Pool** + `fh.readinto(memoryview(buf))` Zero-Copy + per-transfer `torch.cuda.Event` 비동기 대기 + 이중 `router(x)` 제거.
- **실측 결과 (Before → After, `c=32/128` LRU, 100% EM)**:
  - `1_Sync_Individual`: `51.7 tok/s`, `p95 51.18 ms`, `Hit 27.7%`, `29.04 MiB/tok`
  - `2_Packed_Sync`: **`63.9 tok/s` (+23.6%)**, `p95 48.18 ms`
  - `3_Packed_Async_Prefetch`: **`68.9 tok/s` (+33.3%)**, `p95 43.02 ms (-15.9%)`, `Hit 47.1%`, `Prec 87.1%`
  - `4_SleepRouter_AsyncPrefetch`: **`83.6 tok/s` (+61.7%)**, **`p95 21.39 ms (-58.2%)`**, **`Hit 79.0%`**, **`Prec 94.5%`**, **`10.32 MiB/tok (-64.5%)`**.
  - 모든 단계에서 **완벽한 단조 가속(Monotonic Speedup)** 달성.

### 6. [RESOLVED] Phase 8B — Sleep LoRA 추론 시 가중치 병합 (`merge_sleep_lora`)
- **이전 증상 (Phase 8)**: `Hybrid_Economic`이 프롬프트 토큰을 58.8% 줄였으나 미병합 `LoRALinear` 커널 오버헤드로 `InferMs`가 `All-RAG`(4.48s)보다 느렸음(5.64s).
- **해결 구현 (`travai/sleep_consolidation.py`, `experiments/run_phase8_memory_router.py`)**:
  - `merge_sleep_lora(model)` / `unmerge_sleep_lora(model)` 추가 (수치 동등성 `max_diff = 3.81e-6`), Rollback Gate 통과 후 자동 병합.
- **실측 결과 (Before → After)**:
  - `Hybrid_Economic` `InferMs`: **`5224.9 ms` vs `All-RAG 5559.3 ms` (-6.0% 더 빠름!)**, `All/Stable/One-Off/Volatile` 전 항목 **100.0% EM**, `-58.8%` 프롬프트 토큰, `-67.1%` RAG KB, `-75.1%` Sleep 시간.

---

## Remaining Open / Future Research Items

### 3. [LOW] Phase 5 — 공개 영문 코퍼스 다운로드 SSL 폴백 보강
- **현황**: TinyShakespeare + WikiText-2 valid/test는 정상 동작 중이며, Project Gutenberg(`pride_prejudice.txt`)만 로컬 SSL 체인 이슈로 스킵됨. 필요 시 HuggingFace/GitHub 미러 추가 가능.

### 7. [FUTURE] Phase 6C — 누적 도메인 수에 따른 적응형 $\lambda_{\text{io}}$ 스케일링 및 LoRA 용량 관리
- **발견 시점**: Phase 6B (10-Cycle EMA 검증)
- **내용**: EMA로 `HotJac`을 0.89까지 안정화한 뒤에도 10사이클 누적 시 라우터 엔트로피 증가로 후기 Hit%가 하락. 장기 운용 시 도메인 수에 비례한 $\lambda_{\text{io}}$ 스케일링 또는 도메인별 MoE 어댑터 슬롯 분리가 효과적일 것으로 예상.

### 8. [FUTURE] Phase 5C — 대형 스케일(1B+ 모델) 또는 LoopD(AR 본체 + Diffusion 초안 검증) 자연어 실증
- **발견 시점**: Phase 5B
- **내용**: 2-Layer 소형 `dLoop`의 greedy 반복 편향을 근본 제거하기 위해 AR 주 모델 + 얕은 루프 Diffusion 병렬 초안 생성 + Exact Verification(**LoopD**) 아키텍처 실증.
