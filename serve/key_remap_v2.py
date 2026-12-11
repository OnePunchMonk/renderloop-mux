#!/usr/bin/env python3
"""LoRA key remapping: diffusers/PEFT Wan2.1 keys -> Self-Forcing CausalWanModel keys.

Self-Forcing forks Wan into CausalWanModel without native PEFT LoRA hooks (v2 fix 09).
Reference: wnqw/clean-forcing, wan/modules/lora.py (Apache-2.0). Day-1 gate: unit-test the
remapping with a dummy LoRA before any training (dummy teacher LoRA must load cleanly into
the student).
"""
import re

# diffusers WanTransformer3DModel block prefix -> CausalWanModel block prefix
BLOCK_RE = re.compile(r"^(transformer_blocks)\.(\d+)\.")
ATTN_MAP = {"to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "o"}
FFN_MAP = {"ff.net.0.proj": "ffn.0", "ff.net.2": "ffn.2"}


def remap_key(key: str) -> str:
    """Map a PEFT-style key like
    'base_model.model.transformer_blocks.3.attn1.to_q.lora_A.weight'
    to the CausalWanModel equivalent 'blocks.3.attn.q.lora_A.weight'."""
    k = key
    for prefix in ("base_model.model.", "transformer."):
        if k.startswith(prefix):
            k = k[len(prefix):]
    m = BLOCK_RE.match(k)
    if m:
        k = f"blocks.{m.group(2)}." + k[m.end():]
    # attention projections
    for src, dst in ATTN_MAP.items():
        if f".attn1.{src}." in k or k.endswith(f".attn1.{src}.lora_A.weight") or k.endswith(f".attn1.{src}.lora_B.weight"):
            k = k.replace(f".attn1.{src}.", f".attn1.{dst}.")
    # cross-attn text projections stay adapter-free in looped serving (text cache is shared)
    for src, dst in FFN_MAP.items():
        if f".{src}." in k:
            k = k.replace(f".{src}.", f".{dst}.")
    # self-attn is attn1, cross-attn attn2 in diffusers; clean-forcing names them attn (self) / cross_attn
    k = k.replace(".attn2.", ".cross_attn.")
    return k


def remap_lora_state_dict(sd: dict) -> dict:
    return {remap_key(k): v for k, v in sd.items()}


def dummy_lora_test():
    """Day-1 unit test: remap a dummy LoRA and check every key lands in the expected namespace."""
    import torch
    dummy = {
        "base_model.model.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(16, 1536),
        "base_model.model.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.zeros(1536, 16),
        "base_model.model.transformer_blocks.5.ff.net.0.proj.lora_A.weight": torch.zeros(16, 1536),
        "base_model.model.transformer_blocks.5.ff.net.2.lora_B.weight": torch.zeros(6144, 16),
    }
    out = remap_lora_state_dict(dummy)
    assert "blocks.0.attn1.q.lora_A.weight" in out, out.keys()
    assert "blocks.0.attn1.q.lora_B.weight" in out
    assert "blocks.5.ffn.0.lora_A.weight" in out
    assert "blocks.5.ffn.2.lora_B.weight" in out
    print("dummy LoRA remap OK:", sorted(out))
    return True


if __name__ == "__main__":
    dummy_lora_test()
