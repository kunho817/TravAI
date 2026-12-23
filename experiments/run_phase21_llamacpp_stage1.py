"""
Phase 21: TravAI llama.cpp Fork Stage 1 — Real End-to-End OLMoE-1B-7B (Q4_K_M)
3-Tier (VRAM L1 - Bounded RAM L2 - C: NVMe Direct I/O L3) Benchmark.

Compares:
  1. All-VRAM Reference (-ngl 99)
  2. TravAI 2-Tier Strict NVMe (L1=990 MiB, L2=0, Direct I/O, No Host Pin)
  3. TravAI 3-Tier Strict NVMe (L1=990 MiB, L2=256, Direct I/O, No Host Pin)
  4. TravAI 3-Tier Strict NVMe (L1=990 MiB, L2=512, Direct I/O, No Host Pin)
"""

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

LLAMA_BIN = r"D:\d\TravAI_llamacpp\build\bin\llama-completion.exe"
MODEL_PATH = r"C:\Users\kunho\TravAI_NVMe\olmoe-1b-7b-q4_k_m.gguf"
OUT_JSON = Path(r"D:\d\TravAI\results\phase21_llamacpp_stage1_report.json")

PROMPTS = [
    {
        "id": "code_lis",
        "prompt": "Write a clean, well-documented Python function to compute the Longest Increasing Subsequence (LIS) in O(n log n) time using bisect, and include a brief complexity analysis:\n\n```python\n",
        "n_predict": 160,
    },
    {
        "id": "systems_nvme",
        "prompt": "Explain how a 3-tier memory hierarchy (GPU VRAM L1, bounded Host RAM L2 victim cache, and NVMe SSD L3 with Direct I/O) reduces PCIe and SSD bandwidth bottlenecks for Mixture-of-Experts LLM inference:\n\n",
        "n_predict": 160,
    },
]

CONDITIONS = [
    {
        "name": "1_AllVRAM_Ref",
        "extra_args": ["-ngl", "99", "--load-mode", "mmap"],
        "env": {},
    },
    {
        "name": "2_TravAI_2Tier_NVMe_L2_0",
        "extra_args": ["-ngl", "99", "-cmoe", "--moe-cache-mib", "990", "--moe-cache-cpu-share", "0", "--load-mode", "mmap"],
        "env": {
            "TRAVAI_STRICT_DIRECT_IO": "1",
            "TRAVAI_DISABLE_HOST_PIN": "1",
            "TRAVAI_L2_RAM_SLOTS": "0",
            "TRAVAI_STATS": "1",
        },
    },
    {
        "name": "3_TravAI_3Tier_NVMe_L2_256",
        "extra_args": ["-ngl", "99", "-cmoe", "--moe-cache-mib", "990", "--moe-cache-cpu-share", "0", "--load-mode", "mmap"],
        "env": {
            "TRAVAI_STRICT_DIRECT_IO": "1",
            "TRAVAI_DISABLE_HOST_PIN": "1",
            "TRAVAI_L2_RAM_SLOTS": "256",
            "TRAVAI_STATS": "1",
        },
    },
    {
        "name": "4_TravAI_3Tier_NVMe_L2_512",
        "extra_args": ["-ngl", "99", "-cmoe", "--moe-cache-mib", "990", "--moe-cache-cpu-share", "0", "--load-mode", "mmap"],
        "env": {
            "TRAVAI_STRICT_DIRECT_IO": "1",
            "TRAVAI_DISABLE_HOST_PIN": "1",
            "TRAVAI_L2_RAM_SLOTS": "512",
            "TRAVAI_STATS": "1",
        },
    },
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


def parse_perf(log_text: str) -> dict:
    res = {}
    m_load = re.search(r"load time\s*=\s*([\d.]+)\s*ms", log_text)
    if m_load:
        res["load_ms"] = float(m_load.group(1))
    m_pp = re.search(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        log_text,
    )
    if m_pp:
        res["prompt_ms"] = float(m_pp.group(1))
        res["prompt_tokens"] = int(m_pp.group(2))
        res["prompt_tok_s"] = float(m_pp.group(4))
    m_tg = re.search(
        r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)",
        log_text,
    )
    if m_tg:
        res["eval_ms"] = float(m_tg.group(1))
        res["eval_tokens"] = int(m_tg.group(2))
        res["ms_per_tok"] = float(m_tg.group(3))
        res["tok_s"] = float(m_tg.group(4))

    m_cuda = re.search(r"CUDA0\s+model buffer size\s*=\s*([\d.]+)\s*MiB", log_text)
    if m_cuda:
        res["cuda_model_buf_mib"] = float(m_cuda.group(1))

    m_moe_buf = re.search(r"moe_cache.*?\b([\d.]+)\s*MiB", log_text, re.IGNORECASE)
    if m_moe_buf:
        res["moe_cache_log_mib"] = float(m_moe_buf.group(1))

    m_tr_all = re.findall(
        r"\[TRAVAI-3TIER\]\s+strict_dio=(\d+)\s+disable_host_pin=(\d+)\s+l1_slots=(\d+)\s+l2_cap=(\d+)\s*\|\s*l1_hits=(\d+)\s+l2_hits=(\d+)\s+l3_nvme_reads=(\d+)\s*\|\s*l3_nvme_mib=([\d.]+)",
        log_text,
    )
    if m_tr_all:
        m_tr = m_tr_all[-1]
        res["travai_3tier"] = {
            "strict_dio": int(m_tr[0]),
            "disable_host_pin": int(m_tr[1]),
            "l1_slots": int(m_tr[2]),
            "l2_cap": int(m_tr[3]),
            "l1_hits": int(m_tr[4]),
            "l2_hits": int(m_tr[5]),
            "l3_nvme_reads": int(m_tr[6]),
            "l3_nvme_mib": float(m_tr[7]),
        }
        tot_tok = max(1, res.get("eval_tokens", 1) + res.get("prompt_tokens", 0))
        res["travai_3tier"]["nvme_mib_per_tok"] = round(float(m_tr[7]) / tot_tok, 2)
    return res


def run_one(cond: dict, prompt_cfg: dict) -> dict:
    cmd = [
        LLAMA_BIN,
        "-m", MODEL_PATH,
        "-c", "2048",
        "-n", str(prompt_cfg["n_predict"]),
        "--temp", "0",
        "--seed", "42",
        "--no-warmup",
        "-no-cnv",
        "--no-display-prompt",
        "-v",
        "-p", prompt_cfg["prompt"],
    ] + cond["extra_args"]

    env = os.environ.copy()
    for k in ("TRAVAI_STRICT_DIRECT_IO", "TRAVAI_DISABLE_HOST_PIN", "TRAVAI_L2_RAM_SLOTS", "TRAVAI_STATS"):
        env.pop(k, None)
    env.update(cond["env"])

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

    combined_log = proc.stderr + "\n" + proc.stdout
    perf = parse_perf(combined_log)
    perf["returncode"] = proc.returncode
    perf["wall_s"] = round(wall_s, 3)
    perf["base_vram_mib"] = round(base_vram, 1)
    perf["peak_vram_mib"] = round(peak_vram, 1)
    perf["delta_vram_mib"] = round(max(0.0, peak_vram - base_vram), 1)
    perf["generated_text"] = proc.stdout.strip()
    if proc.returncode != 0:
        perf["stderr_tail"] = proc.stderr[-1500:]
    return perf


def main():
    print("=" * 84)
    print("Phase 21: TravAI llama.cpp Fork Stage 1 — OLMoE-1B-7B (Q4_K_M) on C: Samsung 980 PRO")
    print("=" * 84)

    all_results = {"model": MODEL_PATH, "conditions": {}}
    ref_texts = {}

    for cond in CONDITIONS:
        cname = cond["name"]
        print(f"\n>>> Running {cname} ...")
        cond_runs = {}
        for pcfg in PROMPTS:
            pid = pcfg["id"]
            r = run_one(cond, pcfg)
            cond_runs[pid] = r
            if cname == "1_AllVRAM_Ref":
                ref_texts[pid] = r["generated_text"]
            exact_match = (r["generated_text"] == ref_texts.get(pid, ""))
            r["exact_match_vs_allvram"] = exact_match

            t3 = r.get("travai_3tier", {})
            t3_str = ""
            if t3:
                t3_str = (
                    f" | L1_slots={t3['l1_slots']} L2_cap={t3['l2_cap']}"
                    f" | L1_hit={t3['l1_hits']} L2_hit={t3['l2_hits']} L3_rd={t3['l3_nvme_reads']}"
                    f" | NVMe={t3['l3_nvme_mib']:.1f} MiB ({t3['nvme_mib_per_tok']:.2f} MiB/tok)"
                )
            print(
                f"  [{pid:12s}] rc={r['returncode']} | {r.get('tok_s', 0):6.2f} tok/s "
                f"({r.get('ms_per_tok', 0):5.2f} ms/tok) | dVRAM={r['delta_vram_mib']:6.1f} MiB "
                f"| parity={'EXACT' if exact_match else 'DIFF'}{t3_str}"
            )
            if r["returncode"] != 0:
                print("    ERROR:", r.get("stderr_tail", "")[-400:])

        # Aggregate summary
        tok_s_list = [v.get("tok_s", 0.0) for v in cond_runs.values() if v.get("returncode") == 0]
        dvram_list = [v.get("delta_vram_mib", 0.0) for v in cond_runs.values()]
        nvme_list = [v["travai_3tier"]["l3_nvme_mib"] for v in cond_runs.values() if "travai_3tier" in v]
        l2_hits_list = [v["travai_3tier"]["l2_hits"] for v in cond_runs.values() if "travai_3tier" in v]
        all_results["conditions"][cname] = {
            "runs": cond_runs,
            "avg_tok_s": round(sum(tok_s_list) / max(1, len(tok_s_list)), 2),
            "max_delta_vram_mib": round(max(dvram_list) if dvram_list else 0.0, 1),
            "avg_l3_nvme_mib": round(sum(nvme_list) / len(nvme_list), 2) if nvme_list else 0.0,
            "total_l2_hits": sum(l2_hits_list),
            "all_exact_parity": all(v.get("exact_match_vs_allvram", False) for v in cond_runs.values()),
        }

    # Check 2-Tier vs 3-Tier parity explicitly
    c2 = all_results["conditions"].get("2_TravAI_2Tier_NVMe_L2_0", {}).get("runs", {})
    c3 = all_results["conditions"].get("3_TravAI_3Tier_NVMe_L2_256", {}).get("runs", {})
    c4 = all_results["conditions"].get("4_TravAI_3Tier_NVMe_L2_512", {}).get("runs", {})
    all_results["parity_2tier_vs_3tier_256"] = all(
        c2.get(p["id"], {}).get("generated_text") == c3.get(p["id"], {}).get("generated_text")
        for p in PROMPTS
    )
    all_results["parity_2tier_vs_3tier_512"] = all(
        c2.get(p["id"], {}).get("generated_text") == c4.get(p["id"], {}).get("generated_text")
        for p in PROMPTS
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 84)
    print("SUMMARY")
    print("=" * 84)
    for cname, cdata in all_results["conditions"].items():
        print(
            f"  {cname:28s} | avg {cdata['avg_tok_s']:6.2f} tok/s "
            f"| max dVRAM {cdata['max_delta_vram_mib']:6.1f} MiB "
            f"| avg NVMe {cdata['avg_l3_nvme_mib']:7.1f} MiB "
            f"| L2 hits {cdata['total_l2_hits']:5d} "
            f"| vs AllVRAM: {'EXACT' if cdata['all_exact_parity'] else 'DIFF'}"
        )
    print(f"  2-Tier vs 3-Tier (L2=256) Parity: {all_results['parity_2tier_vs_3tier_256']}")
    print(f"  2-Tier vs 3-Tier (L2=512) Parity: {all_results['parity_2tier_vs_3tier_512']}")
    print(f"\nSaved report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
