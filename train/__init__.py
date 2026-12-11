"""train package router (INTERFACES.md): def train(spec: JobSpec, out_dir: str) -> str."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import JobSpec


def train(spec: JobSpec, out_dir: str) -> str:
    """Dispatch on JobSpec.method; returns path to the LoRA adapter_model.safetensors."""
    if spec.method == "sft":
        from train.sft import train as _train
    elif spec.method == "dpo":
        from train.dpo import train as _train
    elif spec.method == "grpo":
        from train.grpo_reward_camera import train as _train
    else:
        raise ValueError(f"unknown method {spec.method!r}; expected 'sft' | 'dpo' | 'grpo'")
    return _train(spec, out_dir)
