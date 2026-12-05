"""eval package dispatcher (INTERFACES.md):
    def evaluate(lora_path, model, prompts, seeds) -> list[Score]
Aggregates the metric modules, dispatching per prompt kind:
camera command -> camera_raft, action prompt -> action_vlm, else env -> style_probe.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import Score

MetricName = Literal["style", "action", "camera", "guard"]


def _prompt_metric(prompt: str) -> MetricName:
    """Infer the metric for a prompt: camera command > action verb > env style."""
    from data.prompts import ACTIONS
    from train.grpo_reward_camera import parse_command

    if parse_command(prompt) is not None:
        return "camera"
    low = prompt.lower()
    for a in ACTIONS:
        if re.search(rf"\bperforms? a {re.escape(a)}\b", low):
            return "action"
    return "style"


def evaluate(lora_path: str | None, model: Literal["teacher", "student"],
             prompts: list[str], seeds: list[int], *,
             probe=None, metrics: list[MetricName] | None = None,
             split: Literal["val", "test"] = "val") -> list[Score]:
    """Run the metric modules over the prompts and concatenate their Scores.

    metrics=None auto-detects per prompt (see _prompt_metric); pass an explicit
    list to force metric modules (e.g. ["guard"] for the VBench guard dims).
    probe (a fitted StyleProbe) is required when style prompts are present.
    """
    from eval import action_vlm, camera_raft, style_probe, vbench_guard

    if metrics is None:
        groups: dict[str, list[str]] = {}
        for p in prompts:
            groups.setdefault(_prompt_metric(p), []).append(p)
        plan = [(m, ps) for m, ps in groups.items()]
    else:
        plan = [(m, list(prompts)) for m in metrics]

    scores: list[Score] = []
    for metric, sub_prompts in plan:
        if metric == "camera":
            scores.extend(camera_raft.evaluate(lora_path, model, sub_prompts, seeds, split=split))
        elif metric == "action":
            scores.extend(action_vlm.evaluate(lora_path, model, sub_prompts, seeds, split=split))
        elif metric == "style":
            scores.extend(style_probe.evaluate(lora_path, model, sub_prompts, seeds,
                                               probe=probe, split=split))
        elif metric == "guard":
            scores.extend(vbench_guard.evaluate(lora_path, model, sub_prompts, seeds, split=split))
        else:
            raise ValueError(f"unknown metric {metric!r}")
    return scores
