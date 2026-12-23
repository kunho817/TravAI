r"""
Export TravAI Phase 20C Pillar 1 Sleep Checkpoint (olmoe_r2d_quality.pt)
into a native llama.cpp GGUF LoRA adapter (C:\Users\kunho\TravAI_NVMe\olmoe_sleep_lora.gguf)
for 3-Pillar Native Execution inside D:\d\TravAI_llamacpp.
r"""

from pathlib import Path
import numpy as np
import torch
from gguf import GGUFWriter

CKPT_PATH = Path(r"D:\d\TravAI\data\checkpoints\olmoe_r2d_quality.pt")
OUT_LORA = Path(r"C:\Users\kunho\TravAI_NVMe\olmoe_sleep_lora.gguf")

PROJ_MAP = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
}


def main():
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    rank = int(ck.get("rank", 16))
    alpha = float(ck.get("alpha", 16.0))

    OUT_LORA.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(OUT_LORA), arch="olmoe")
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", alpha)
    writer.add_string("general.name", "TravAI-OLMoE-Sleep-Phase20C")

    n_pairs = 0
    for layer_idx in range(16):
        for hf_proj, gguf_proj in PROJ_MAP.items():
            ka = f"net.model.model.layers.{layer_idx}.self_attn.{hf_proj}.A"
            kb = f"net.model.model.layers.{layer_idx}.self_attn.{hf_proj}.B"
            if ka not in sd or kb not in sd:
                continue
            # PyTorch LoRA: A is (r, in_dim), B is (out_dim, r)
            # llama.cpp GGUF LoRA expects:
            #   lora_a: shape [in_dim, r] in ggml order -> numpy (r, in_dim)
            #   lora_b: shape [r, out_dim] in ggml order -> numpy (out_dim, r)
            a_np = sd[ka].detach().float().cpu().numpy().astype(np.float32)
            b_np = sd[kb].detach().float().cpu().numpy().astype(np.float32)
            base_name = f"blk.{layer_idx}.{gguf_proj}.weight"
            writer.add_tensor(f"{base_name}.lora_a", a_np)
            writer.add_tensor(f"{base_name}.lora_b", b_np)
            n_pairs += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mib = OUT_LORA.stat().st_size / (1024 * 1024)
    print(f"Exported {n_pairs} Sleep LoRA pairs (rank={rank}, alpha={alpha}) -> {OUT_LORA} ({size_mib:.2f} MiB)")


if __name__ == "__main__":
    main()
