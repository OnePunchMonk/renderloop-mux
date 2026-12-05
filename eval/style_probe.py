"""Eval: style = logistic probe on CLIP image features (8 frames per clip).

Interface (INTERFACES.md):
    def evaluate(lora_path, model, prompts, seeds) -> list[Score]
"""
from __future__ import annotations

import pickle
import sys
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import Score
from eval.generate import generate_clips

N_FRAMES = 8


def clip_features(frames: np.ndarray, k: int = N_FRAMES) -> np.ndarray:
    """Mean-pooled CLIP image features over k evenly spaced frames [T,H,W,3] uint8."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    batch = [frames[i] for i in idx]
    with torch.no_grad():
        inputs = proc(images=batch, return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
    feats = feats.float().cpu().numpy()
    return feats.mean(axis=0)


class StyleProbe:
    """Logistic probe over CLIP features; fit on labeled (features, style_label)."""

    def __init__(self) -> None:
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(max_iter=1000)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StyleProbe":
        self.clf.fit(X, y)
        return self

    def score(self, x: np.ndarray) -> float:
        return float(self.clf.predict_proba(x.reshape(1, -1))[0, 1])


DEFAULT_PROBE_PATH = str(Path(tempfile.gettempdir()) / "renderloop_style_probe.pkl")


def fit_probe(train_frames, labels: list[int] | None = None,
              out_path: str | Path | None = None) -> str:
    """Fit a StyleProbe on train-split frames and persist it; returns the probe path.

    train_frames: list of uint8 [T,H,W,3] frame arrays, or a list of
    (frames, label) pairs when `labels` is None. The probe is pickled to
    `out_path` (default DEFAULT_PROBE_PATH); load it back with load_probe(path)
    and pass it to evaluate(..., probe=...).
    """
    if labels is None:
        pairs = list(train_frames)
        train_frames = [p[0] for p in pairs]
        labels = [int(p[1]) for p in pairs]
    X = np.stack([clip_features(np.asarray(f)) for f in train_frames])
    y = np.asarray(labels, dtype=int)
    if y.ndim != 1 or len(y) != len(train_frames) or len(set(y.tolist())) < 2:
        raise ValueError("fit_probe needs one label per frame set with at least two classes")
    probe = StyleProbe().fit(X, y)
    path = str(out_path) if out_path is not None else DEFAULT_PROBE_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(probe, fh)
    return path


def load_probe(path: str | Path) -> StyleProbe:
    """Load a StyleProbe persisted by fit_probe."""
    with open(path, "rb") as fh:
        probe = pickle.load(fh)
    if not isinstance(probe, StyleProbe):
        raise ValueError(f"{path} does not contain a StyleProbe")
    return probe


def evaluate(lora_path: str | None, model: Literal["teacher", "student"],
             prompts: list[str], seeds: list[int],
             probe: StyleProbe | None = None,
             split: Literal["val", "test"] = "val") -> list[Score]:
    """Score style of generated clips; probe must be fitted beforehand (see StyleProbe.fit)."""
    if probe is None:
        raise ValueError("pass a fitted StyleProbe via probe= (fit on labeled CLIP features)")
    run_id = lora_path or f"{model}:base"
    clips = generate_clips(lora_path, model, prompts, seeds)
    scores: list[Score] = []
    i = 0
    for p_idx, prompt in enumerate(prompts):
        for seed in seeds:
            value = probe.score(clip_features(clips[i]))
            scores.append(Score(run_id=run_id, model=model, split=split, metric="style",
                                prompt_id=f"p{p_idx}", seed=seed, value=value))
            i += 1
    return scores
