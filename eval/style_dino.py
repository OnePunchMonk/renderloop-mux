#!/usr/bin/env python3
"""SFT style metrics on held-out scenes (never in training) — v2 blueprint fix 05.

Metrics:
- CLIP-I: mean cosine similarity of CLIP image embeddings between generated clip frames
  and the held-out Three.js renders (replaces the saturated binary CG-vs-real probe).
- DINOv2 similarity: same idea with DINOv2 features (structure, not just CLIP style class).
- Entity/layout preservation: temporal IoU + position match of the blockout entity
  (Canny-edge mask IoU per frame) + layout SSIM.

Interface (INTERFACES.md): def evaluate(lora_path, model, prompts, seeds) -> list[Score]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import Score

N_FRAMES = 8


def clip_features(frames: np.ndarray, k: int = N_FRAMES) -> np.ndarray:
    """Mean-pooled CLIP ViT-L image features over k evenly spaced frames."""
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
    return feats.float().cpu().numpy().mean(axis=0)


def dino_features(frames: np.ndarray, k: int = N_FRAMES) -> np.ndarray:
    """Mean-pooled DINOv2-base CLS features over k evenly spaced frames."""
    import torch
    from transformers import Dinov2Model, AutoImageProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Dinov2Model.from_pretrained("facebook/dinov2-base").to(device).eval()
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    batch = [frames[i] for i in idx]
    with torch.no_grad():
        inputs = proc(images=batch, return_tensors="pt").to(device)
        feats = model(**inputs).last_hidden_state[:, 0]
    return feats.float().cpu().numpy().mean(axis=0)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(a @ b)


def clip_i(gen_feats: np.ndarray, ref_feats: np.ndarray) -> float:
    return cosine_sim(gen_feats, ref_feats)


def dino_sim(gen_feats: np.ndarray, ref_feats: np.ndarray) -> float:
    return cosine_sim(gen_feats, ref_feats)


def edge_mask(frame_gray: np.ndarray):
    """Canny edges via cv2 when available; Sobel-gradient fallback otherwise."""
    try:
        import cv2
        return cv2.Canny(frame_gray.astype(np.uint8), 50, 150) > 0
    except ImportError:
        g = frame_gray.astype(np.float32)
        gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
        gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
        grad = gx + gy
        thresh = np.percentile(grad, 90) if grad.size else 1.0
        return grad > max(thresh, 1.0)


def entity_preservation(gen_frames: list, ref_frames: list) -> dict:
    """Temporal IoU + mean position match of the entity edge mask across frames."""
    ious, pos = [], []
    for g, r in zip(gen_frames, ref_frames):
        g_gray = g.mean(axis=2) if g.ndim == 3 else g
        r_gray = r.mean(axis=2) if r.ndim == 3 else r
        mg, mr = edge_mask(g_gray.astype(np.uint8)), edge_mask(r_gray.astype(np.uint8))
        inter = (mg & mr).sum()
        union = (mg | mr).sum()
        ious.append(inter / max(union, 1))
        ys, xs = np.where(mg)
        yr, xr = np.where(mr)
        if len(xs) and len(xr):
            h = max(g_gray.shape[0], 1)
            pos.append(float(np.hypot(xs.mean() - xr.mean(), ys.mean() - yr.mean()) / h))
    return {"temporal_iou": float(np.mean(ious)) if ious else 0.0,
            "position_match": float(np.mean(pos)) if pos else 0.0}


def layout_ssim(gen_frames: list, ref_frames: list) -> float:
    """Layout similarity: mean SSIM between downsampled grayscale frames."""
    try:
        from skimage.metrics import structural_similarity as ssim
        import cv2
        sims = []
        for g, r in zip(gen_frames, ref_frames):
            g8 = cv2.resize(g.mean(axis=2) if g.ndim == 3 else g, (104, 60))
            r8 = cv2.resize(r.mean(axis=2) if r.ndim == 3 else r, (104, 60))
            sims.append(ssim(g8.astype(np.float32), r8.astype(np.float32), data_range=255.0))
        return float(np.mean(sims)) if sims else 0.0
    except Exception:
        return 0.0


def load_clip_frames(d: str | Path) -> list:
    """Load PNG frames from a directory as RGB uint8 arrays [H,W,3]."""
    frames = []
    for p in sorted(Path(d).glob("*.png")):
        try:
            import cv2
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                continue
        except ImportError:
            pass
        # PIL fallback
        from PIL import Image
        frames.append(np.asarray(Image.open(p).convert("RGB")))
    return frames


def evaluate(lora_path: str | None, model: Literal["teacher", "student"],
             prompts: list[str], seeds: list[int],
             ref_clips: list | None = None,
             split: Literal["val", "test"] = "val") -> list[Score]:
    """Style eval: CLIP-I + DINOv2 + entity preservation + layout SSIM per (prompt, seed).

    ref_clips: list of reference frame arrays (one per prompt), e.g. held-out Three.js renders.
    """
    from eval.generate import generate_clips
    clips = generate_clips(lora_path, model, prompts, seeds)
    run_id = lora_path or f"{model}:base"
    scores: list[Score] = []
    i = 0
    for p_idx, _prompt in enumerate(prompts):
        for seed in seeds:
            pid = f"p{p_idx}"
            clip = clips[i]
            if ref_clips is not None and p_idx < len(ref_clips):
                ref = np.asarray(ref_clips[p_idx])
                scores.append(Score(run_id=run_id, model=model, split=split, metric="clip_i",
                                    prompt_id=pid, seed=seed,
                                    value=clip_i(clip_features(clip), clip_features(ref))))
                scores.append(Score(run_id=run_id, model=model, split=split, metric="dino_sim",
                                    prompt_id=pid, seed=seed,
                                    value=dino_sim(dino_features(clip), dino_features(ref))))
                pres = entity_preservation(list(clip), list(ref))
                scores.append(Score(run_id=run_id, model=model, split=split, metric="entity_temporal_iou",
                                    prompt_id=pid, seed=seed, value=pres["temporal_iou"]))
                scores.append(Score(run_id=run_id, model=model, split=split, metric="entity_position_match",
                                    prompt_id=pid, seed=seed, value=pres["position_match"]))
                scores.append(Score(run_id=run_id, model=model, split=split, metric="layout_ssim",
                                    prompt_id=pid, seed=seed, value=layout_ssim(list(clip), list(ref))))
            i += 1
    return scores
