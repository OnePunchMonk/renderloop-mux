"""Map PEFT (diffusers Wan) tensor keys to Self-Forcing CausalWan submodule names."""
from __future__ import annotations

import re


def sf_module_to_peft_prefix(module_name: str) -> str:
    """e.g. ``blocks.0.self_attn.q`` -> ``base_model.model.transformer.blocks.0.attn1.to_q``."""
    m = re.match(r"blocks\.(\d+)\.self_attn\.(q|k|v|o)$", module_name)
    if m:
        idx, which = m.group(1), m.group(2)
        tok = {"q": "to_q", "k": "to_k", "v": "to_v", "o": "to_out.0"}[which]
        return f"base_model.model.transformer.blocks.{idx}.attn1.{tok}"
    m = re.match(r"blocks\.(\d+)\.cross_attn\.(q|k|v|o)$", module_name)
    if m:
        idx, which = m.group(1), m.group(2)
        tok = {"q": "to_q", "k": "to_k", "v": "to_v", "o": "to_out.0"}[which]
        return f"base_model.model.transformer.blocks.{idx}.attn2.{tok}"
    m = re.match(r"blocks\.(\d+)\.ffn\.(0|2)$", module_name)
    if m:
        idx, which = m.group(1), m.group(2)
        leaf = "0.proj" if which == "0" else "2"
        return f"base_model.model.transformer.blocks.{idx}.ffn.net.{leaf}"
    return f"base_model.model.transformer.{module_name}"


def peft_lora_keys(module_name: str) -> tuple[str, str]:
    prefix = sf_module_to_peft_prefix(module_name)
    return f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"