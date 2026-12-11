"""v2 enhancements for the training stack (spec: v2 blueprint fixes 03, 04, 06).

Adds to the main repo's trainers:
  - 4-timestep-matched SFT control (fix 06): train a second LoRA with t restricted to
    the student's 4 discrete timesteps to separate timestep mismatch from causal/CFG-free
    distillation mismatch in C2.
  - Empirical DPO beta calibration (fix 03): 10-batch calibration targeting mean |logit|
    in O(0.5-2.0) instead of the saturating SD1.5 beta=5000.
  - RANSAC/median RAFT reward with magnitude band + sign check (fix 04): anti-hacking
    reward for Flow-GRPO-Fast camera LoRA.

These are wired as extra options in JobSpec.extra, consumed by train/sft.py, train/dpo.py,
train/grpo_reward_camera.py. The base trainers remain backward-compatible.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Fix 06: 4-timestep-matched control
# ---------------------------------------------------------------------------

# Self-Forcing Wan2.1 4-step denoising schedule (normalized x1000, approx).
STUDENT_TIMESTEPS = [1000.0, 750.0, 500.0, 250.0]


def sample_t_4step(batch: int):
    """Sample t uniformly from the student's 4 discrete timesteps (fix 06)."""
    import torch
    idx = torch.randint(0, len(STUDENT_TIMESTEPS), (batch,))
    return torch.tensor([STUDENT_TIMESTEPS[i] for i in idx], dtype=torch.float32) / 1000.0


def sample_t_logit_normal(batch: int, sigma: float = 1.0):
    """Standard Wan2.1 logit-normal timestep prior (default SFT path)."""
    import torch
    u = torch.rand(batch) * 0.999 + 0.0005
    return torch.sigmoid(torch.log(u / (1 - u)) / sigma)


def sample_t(spec_extra: dict, batch: int):
    """Dispatch on spec.extra['timesteps']: 'logit_normal' (default) or '4step_control'."""
    mode = str(spec_extra.get("timesteps", "logit_normal"))
    if mode == "4step_control":
        return sample_t_4step(batch)
    return sample_t_logit_normal(batch)


# ---------------------------------------------------------------------------
# Fix 03: empirical DPO beta calibration
# ---------------------------------------------------------------------------

@dataclass
class BetaCalibration:
    beta: float
    mean_abs_logit: float
    n_batches: int
    target_range: tuple = (0.5, 2.0)


def calibrate_beta_from_logits(logits: list, initial_beta: float = 1.0,
                               target_range: tuple = (0.5, 2.0)) -> BetaCalibration:
    """Pick beta so mean |logit| lands in target range (fix 03).

    logits: per-sample logits computed at beta=1.0 over calibration batches.
    """
    import torch
    all_logits = torch.cat([torch.as_tensor(l) for l in logits])
    mean_abs = float(all_logits.abs().mean().item())
    lo, hi = target_range
    if mean_abs < lo:
        beta = initial_beta * (lo / max(mean_abs, 1e-6))
    elif mean_abs > hi:
        beta = initial_beta * (hi / mean_abs)
    else:
        beta = initial_beta
    return BetaCalibration(beta=beta, mean_abs_logit=mean_abs,
                           n_batches=len(logits), target_range=target_range)


def dpo_loss_flow(e_w, e_w_ref, e_l, e_l_ref, beta: float):
    """Diffusion-DPO loss ported to flow-matching MSE (fix 03).

    L = -log sigmoid(-beta * [(e_w - e_w_ref) - (e_l - e_l_ref)])
    """
    import torch
    logits = -beta * ((e_w - e_w_ref) - (e_l - e_l_ref))
    return -torch.nn.functional.logsigmoid(logits).mean(), logits


# ---------------------------------------------------------------------------
# Fix 04: RANSAC RAFT reward with magnitude band + sign check (anti-hacking)
# ---------------------------------------------------------------------------

COMMAND_VECTORS = {  # expected background flow direction per command (x, y)
    "pan_left": np.array([1.0, 0.0]), "pan_right": np.array([-1.0, 0.0]),
    "tilt_up": np.array([0.0, 1.0]), "tilt_down": np.array([0.0, -1.0]),
    "dolly_in": np.array([0.0, 0.0]), "dolly_out": np.array([0.0, 0.0]),
}

DEFAULT_BAND = (0.5, 8.0)  # px/frame background-flow magnitude band


def ransac_median_flow(flow: np.ndarray, mask: np.ndarray, iters: int = 50, seed: int = 0) -> np.ndarray:
    """Robust dominant background flow via RANSAC; falls back to median (fix 04)."""
    rng = np.random.default_rng(seed)
    pts = flow[mask]
    if len(pts) < 10:
        return np.zeros(2)
    best_inliers = None
    best_count = 0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(iters):
            v = pts[rng.integers(0, len(pts))]
            nv = float(np.linalg.norm(v))
            if not np.isfinite(nv) or nv < 1e-3:
                continue
            unit = v / nv
            inl = np.abs(pts @ unit - nv) < 0.3 * nv
            cnt = int(np.count_nonzero(inl))
            if cnt > best_count:
                best_count = cnt
                best_inliers = inl
    if best_inliers is not None and best_inliers.sum() >= 10:
        return pts[best_inliers].mean(0)
    return np.median(pts, axis=0)


def band_ok(mag: float, band: tuple = DEFAULT_BAND) -> float:
    """1.0 if magnitude in [lo, hi], else 0.0 — rejects 0.1px drift and sliding blur."""
    lo, hi = band
    return 1.0 if lo <= mag <= hi else 0.0


def camera_reward(flow: np.ndarray, command: str, band: tuple = DEFAULT_BAND,
                  seed: int = 0) -> float:
    """Anti-hacking camera reward (fix 04): cos(RANSAC_flow, cmd) * band(||f||) * sign.

    flow: [H, W, 2] RAFT flow between first and last frame.
    Returns scalar reward in {-1, 0, 1} (direction) * {0, 1} (band).
    """
    mag = np.linalg.norm(flow, axis=-1)
    thresh = np.percentile(mag, 60)
    bg = mag >= thresh if thresh > 0 else mag > 0  # background = faster-moving region under camera motion
    if not bg.any():
        bg = mag > 0  # fallback: any nonzero flow
    f = ransac_median_flow(flow, bg, seed=seed)
    if command.startswith("dolly"):
        div = float(np.mean(np.gradient(flow[..., 0], axis=1) + np.gradient(flow[..., 1], axis=0)))
        expected = 1.0 if command == "dolly_in" else -1.0
        r_dir = 1.0 if np.sign(div) == expected else -1.0
    else:
        cmd = COMMAND_VECTORS.get(command, np.array([1.0, 0.0]))
        n = np.linalg.norm(f)
        cos_sim = float(f @ cmd / n) if n > 1e-6 else -1.0
        r_dir = 1.0 if cos_sim > math.cos(math.radians(30)) else (
            0.0 if abs(cos_sim) <= math.cos(math.radians(30)) else -1.0)
    return r_dir * band_ok(float(np.median(mag[bg])), band)


def grpo_advantage(rewards: np.ndarray) -> np.ndarray:
    """Group-relative advantage: (r - mean) / (std + eps) per prompt group."""
    import torch
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim == 1:
        r = r.unsqueeze(0)
    adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-8)
    return adv.numpy()


def log_step(payload: dict) -> None:
    print(json.dumps(payload), flush=True)
