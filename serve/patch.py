"""Replace DiT ``nn.Linear`` targets with :class:`MixedLoRALinear`."""
from __future__ import annotations

import re
from typing import Iterable

import torch.nn as nn

from serve.loramux_layer import MixedLoRALinear
from serve.peft_remap import peft_lora_keys
from serve.pool import AdapterPool

# CausalWanModel (wan/modules/causal_model.py): self_attn/cross_attn q,k,v,o + ffn Sequential.
# Mirror train/_common.py LORA_TARGET_MODULES: attn1=self, attn2=cross, ffn — cross uses
# attn2 keys in safetensors; self_attn + ffn are the stable PEFT paths for CausalWan.
_LORA_TARGET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^blocks\.\d+\.self_attn\.(q|k|v|o)$"),
    re.compile(r"^blocks\.\d+\.cross_attn\.(q|k|v|o)$"),
    re.compile(r"^blocks\.\d+\.ffn\.(0|2)$"),
)


def _is_lora_target(name: str, module: nn.Module) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    for pat in _LORA_TARGET_PATTERNS:
        if pat.search(name):
            return True
    return False


def patch_dit_linears(
    root: nn.Module,
    pool: AdapterPool,
    *,
    r_max: int = 32,
    name_filter: Iterable[str] | None = None,
) -> list[str]:
    """Wrap matching ``nn.Linear`` modules; returns patched qualified names."""
    patched: list[str] = []
    to_replace: list[tuple[nn.Module, str, nn.Linear]] = []

    for name, module in root.named_modules():
        if name_filter is not None and name not in name_filter:
            continue
        if _is_lora_target(name, module):
            assert isinstance(module, nn.Linear)
            parent_name, _, child_name = name.rpartition(".")
            parent = root.get_submodule(parent_name) if parent_name else root
            to_replace.append((parent, child_name, module))

    for parent, child_name, linear in to_replace:
        full_name = _child_full_name(parent, child_name, root)
        mixed = MixedLoRALinear(linear, pool, full_name, r_max)
        _register_peft_keys(pool, full_name)
        setattr(parent, child_name, mixed)
        patched.append(full_name)

    if not patched:
        raise NotImplementedError(
            "No DiT Linear modules matched LoRA targets; verify module names in "
            "guandeh17/Self-Forcing — read model/dit or wan transformer state_dict keys."
        )
    return patched


def _child_full_name(parent: nn.Module, child_name: str, root: nn.Module) -> str:
    for name, mod in root.named_modules():
        if mod is parent:
            return f"{name}.{child_name}" if name else child_name
    return child_name


def _register_peft_keys(pool: AdapterPool, module_name: str) -> None:
    """Register PEFT safetensor keys (diffusers Wan) for a CausalWan submodule."""
    a_key, b_key = peft_lora_keys(module_name)
    pool.register_module_key(module_name, a_key, b_key)