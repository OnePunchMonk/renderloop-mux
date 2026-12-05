"""Eval: action = VLM yes/no on 8 frames, judge kappa vs 20 hand labels.

OpenAI-compatible API client; base_url from env VLM_BASE_URL
(api key VLM_API_KEY, model VLM_MODEL).

Interface (INTERFACES.md):
    def evaluate(lora_path, model, prompts, seeds) -> list[Score]
"""
from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Literal

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import Score
from eval.generate import generate_clips

N_FRAMES = 8
KAPPA_FLAG_THRESHOLD = 0.6  # SPEC: flag if judge kappa < 0.6

RUBRIC = (
    "You are judging a video clip for an action-recognition benchmark. "
    "Watch the frames and answer YES if the described action is clearly performed, "
    "NO otherwise. Action: {action}. Reply with exactly one word: YES or NO."
)


def make_client():
    """OpenAI-compatible client; base_url from env (VLM_BASE_URL required)."""
    from openai import OpenAI

    base_url = os.environ.get("VLM_BASE_URL") or os.environ.get("OPENAI_API_BASE")
    if not base_url:
        raise ValueError("set VLM_BASE_URL (or OPENAI_API_BASE) to the VLM endpoint")
    return OpenAI(base_url=base_url, api_key=os.environ.get("VLM_API_KEY", "EMPTY"))


def _frame_b64(frame: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def vlm_judge_yes_no(client, model: str, frames: np.ndarray, action: str) -> bool:
    """VLM yes/no on k evenly spaced frames with the rubric prompt."""
    idx = np.linspace(0, len(frames) - 1, N_FRAMES).round().astype(int)
    content = [{"type": "text", "text": RUBRIC.format(action=action)}]
    for i in idx:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{_frame_b64(frames[i])}"}})
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=8,
    )
    return resp.choices[0].message.content.strip().upper().startswith("YES")


def cohen_kappa(y_true: list[int], y_pred: list[int]) -> float:
    """Cohen's kappa between two raters (pure python, no sklearn dependency)."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    n = len(y_true)
    labels = sorted(set(y_true) | set(y_pred))
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    fa = {l: y_true.count(l) / n for l in labels}
    fb = {l: y_pred.count(l) / n for l in labels}
    pe = sum(fa[l] * fb[l] for l in labels)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def flag_if_low_kappa(kappa: float, threshold: float = KAPPA_FLAG_THRESHOLD) -> str | None:
    return f"FLAG: judge kappa {kappa:.3f} < {threshold}" if kappa < threshold else None


def evaluate(lora_path: str | None, model: Literal["teacher", "student"],
             prompts: list[str], seeds: list[int],
             actions: list[str] | None = None,
             split: Literal["val", "test"] = "val") -> list[Score]:
    """Score action following: 1.0 if VLM says YES else 0.0, per prompt/seed."""
    client = make_client()
    vlm_model = os.environ.get("VLM_MODEL", "gpt-4o-mini")
    clips = generate_clips(lora_path, model, prompts, seeds)
    scores: list[Score] = []
    run_id = lora_path or f"{model}:base"
    i = 0
    for p_idx, prompt in enumerate(prompts):
        action = actions[p_idx] if actions else prompt
        for seed in seeds:
            yes = vlm_judge_yes_no(client, vlm_model, clips[i], action)
            scores.append(Score(run_id=run_id, model=model, split=split, metric="action",
                                prompt_id=f"p{p_idx}", seed=seed, value=1.0 if yes else 0.0))
            i += 1
    return scores
