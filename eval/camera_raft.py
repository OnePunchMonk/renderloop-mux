"""Eval: camera = RAFT mean flow (pan/tilt) + divergence (dolly) -> predicted command accuracy.

Interface (INTERFACES.md):
    def evaluate(lora_path, model, prompts, seeds) -> list[Score]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import Score
from eval.generate import generate_clips
from train.grpo_reward_camera import command_reward, flow_signature, parse_command, predict_command


def evaluate(lora_path: str | None, model: Literal["teacher", "student"],
             prompts: list[str], seeds: list[int],
             split: Literal["val", "test"] = "val") -> list[Score]:
    """Score camera-command following: reward in [0,1] per prompt/seed (1 = exact command)."""
    import torch

    clips = generate_clips(lora_path, model, prompts, seeds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = lora_path or f"{model}:base"
    scores: list[Score] = []
    i = 0
    for p_idx, prompt in enumerate(prompts):
        commanded = parse_command(prompt)
        if commanded is None:
            raise ValueError(f"no camera command in prompt: {prompt!r}")
        for seed in seeds:
            sig = flow_signature(clips[i], device=device)
            value = command_reward(commanded, predict_command(sig), sig)
            scores.append(Score(run_id=run_id, model=model, split=split, metric="camera",
                                prompt_id=f"p{p_idx}", seed=seed, value=value))
            i += 1
    return scores
