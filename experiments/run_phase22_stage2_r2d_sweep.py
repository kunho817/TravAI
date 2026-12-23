"""
Phase 22: TravAI llama.cpp Fork Stage 2 — Real Hardware R2D (Looped R=2 + Block Diffusion B=1..16, K=1..4)
Speed-Ceiling & Amortization Sweep on C: Samsung 980 PRO NVMe (3-Tier: L1=990 MiB, L2=512, L3=NVMe DIO).
"""

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

BENCH_BIN = r"D:\d\TravAI_llamacpp\build\bin\travai-r2d-bench.exe"
MODEL_PATH = r"C:\Users\kunho\TravAI_NVMe\olmoe-1b-7b-q4_k_m.gguf"
OUT_JSON = Path(r"D:\d\TravAI\results\phase22_stage2_r2d_sweep.json")

PROMPT = (
    "Write a clean, well-documented Python function to compute the Longest Increasing Subsequence (LIS) "
    "in O(n log n) time using bisect, and explain how a 3-tier memory hierarchy (VRAM L1, RAM L2, NVMe L3) "
    "accelerates Mixture-of-Experts block diffusion inference:"
)

CASES = [
    {"name": "01_AR_B1_K1_R1_3Tier",     "B": 1,  "K": 1, "R2": 0, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "02_AR_B1_K1_R2_3Tier",     "B": 1,  "K": 1, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "03_R2D_B4_K1_R2_3Tier",    "B": 4,  "K": 1, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "04_R2D_B4_K2_R2_3Tier",    "B": 4,  "K": 2, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "05_R2D_B4_K3_R2_3Tier",    "B": 4,  "K": 3, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "06_R2D_B8_K2_R2_3Tier",    "B": 8,  "K": 2, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "07_R2D_B8_K3_R2_3Tier",    "B": 8,  "K": 3, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "08_R2D_B16_K2_R2_3Tier",   "B": 16, "K": 2, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "09_R2D_B16_K4_R2_3Tier",   "B": 16, "K": 4, "R2": 1, "cmoe": True,  "l2": 512, "n_gen": 128},
    {"name": "10_R2D_B8_K2_R2_2Tier",    "B": 8,  "K": 2, "R2": 1, "cmoe": True,  "l2": 0,   "n_gen": 128},
    {"name": "11_R2D_B8_K2_R2_AllVRAM",  "B": 8,  "K": 2, "R2": 1, "cmoe": False, "l2": 0,   "n_gen": 128},
]


def query_gpu_mem_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return 0.0


def run_case(c: dict) -> dict:
    cmd = [
        BENCH_BIN,
        "-m", MODEL_PATH,
        "-ngl", "99",
        "--load-mode", "mmap",
        "-c", "2048",
        "--block-size", str(c["B"]),
        "--diff-steps", str(c["K"]),
        "--n-gen", str(c["n_gen"]),
        "--block-bidir", "1",
        "--prompt", PROMPT,
    ]
    if c["cmoe"]:
        cmd += ["-cmoe", "--moe-cache-mib", "990", "--moe-cache-cpu-share", "0"]

    env = os.environ.copy()
    for k in (
        "TRAVAI_STRICT_DIRECT_IO",
        "TRAVAI_DISABLE_HOST_PIN",
        "TRAVAI_L2_RAM_SLOTS",
        "TRAVAI_STATS",
        "TRAVAI_R2_LOOP",
        "TRAVAI_R2_LOOP_START",
        "TRAVAI_R2_LOOP_END",
        "TRAVAI_R2_LOOP_COUNT",
    ):
        env.pop(k, None)

    if c["cmoe"]:
        env["TRAVAI_STRICT_DIRECT_IO"] = "1"
        env["TRAVAI_DISABLE_HOST_PIN"] = "1"
        env["TRAVAI_L2_RAM_SLOTS"] = str(c["l2"])
        env["TRAVAI_STATS"] = "1"

    if c["R2"]:
        env["TRAVAI_R2_LOOP"] = "1"
        env["TRAVAI_R2_LOOP_START"] = "4"
        env["TRAVAI_R2_LOOP_END"] = "12"
        env["TRAVAI_R2_LOOP_COUNT"] = "2"

    base_vram = query_gpu_mem_mib()
    peak_vram = base_vram
    stop_evt = threading.Event()

    def monitor():
        nonlocal peak_vram
        while not stop_evt.is_set():
            v = query_gpu_mem_mib()
            if v > peak_vram:
                peak_vram = v
            time.sleep(0.05)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    wall_s = time.perf_counter() - t0
    stop_evt.set()
    t.join(timeout=1.0)

    combined = proc.stdout + "\n" + proc.stderr
    res = {
        "name": c["name"],
        "B": c["B"],
        "K": c["K"],
        "R2": c["R2"],
        "cmoe": c["cmoe"],
        "l2": c["l2"],
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 3),
        "delta_vram_mib": round(max(0.0, peak_vram - base_vram), 1),
    }

    # Parse JSON line from travai-r2d-bench
    for line in proc.stdout.splitlines():
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            try:
                res["bench"] = json.loads(line_s)
            except Exception:
                pass

    m_r2 = re.search(r"\[TRAVAI-R2\][^\n]+", combined)
    if m_r2:
        res["travai_r2_log"] = m_r2.group(0)

    m_tr_all = re.findall(
        r"\[TRAVAI-3TIER\]\s+strict_dio=(\d+)\s+disable_host_pin=(\d+)\s+l1_slots=(\d+)\s+l2_cap=(\d+)\s*\|\s*l1_hits=(\d+)\s+l2_hits=(\d+)\s+l3_nvme_reads=(\d+)\s*\|\s*l3_nvme_mib=([\d.]+)",
        combined,
    )
    if m_tr_all:
        m_tr = m_tr_all[-1]
        l3_mib = float(m_tr[7])
        res["travai_3tier"] = {
            "l1_slots": int(m_tr[2]),
            "l2_cap": int(m_tr[3]),
            "l1_hits": int(m_tr[4]),
            "l2_hits": int(m_tr[5]),
            "l3_nvme_reads": int(m_tr[6]),
            "l3_nvme_mib": l3_mib,
            "nvme_mib_per_tok": round(l3_mib / max(1, c["n_gen"]), 2),
        }

    if proc.returncode != 0:
        res["error_tail"] = combined[-1200:]
    return res


def main():
    print("=" * 98)
    print("Phase 22: TravAI Stage 2 Real Hardware R2D (Looped R=2 + Block Diffusion B=1..16) Sweep on C: NVMe")
    print("=" * 98)
    results = []
    for c in CASES:
        r = run_case(c)
        results.append(r)
        b = r.get("bench", {})
        t3 = r.get("travai_3tier", {})
        tok_s = b.get("tok_s", 0.0)
        ms_round = b.get("ms_per_round", 0.0)
        nvme_tok = t3.get("nvme_mib_per_tok", 0.0)
        l1_h = t3.get("l1_hits", 0)
        l2_h = t3.get("l2_hits", 0)
        l3_r = t3.get("l3_nvme_reads", 0)
        print(
            f"  {c['name']:26s} | rc={r['returncode']} | {tok_s:7.2f} tok/s | {ms_round:6.2f} ms/rnd "
            f"| dVRAM={r['delta_vram_mib']:6.1f} MiB | NVMe={nvme_tok:6.2f} MiB/tok "
            f"| L1={l1_h:5d} L2={l2_h:5d} L3={l3_r:5d}"
        )
        if r["returncode"] != 0:
            print("    ERR:", r.get("error_tail", "")[-400:])

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"model": MODEL_PATH, "cases": results}, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 sweep report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
