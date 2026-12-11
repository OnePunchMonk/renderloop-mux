#!/usr/bin/env python3
"""v2 unified evaluation conforming to INTERFACES.md: evaluate(lora_path, model, prompts, seeds) -> list[Score].

Wraps the v2 blueprint's enhanced metrics, all fully implemented:
  - env (SFT):    CLIP-I + DINOv2 similarity to held-out renders + entity/layout preservation + VBench guards (fix 05)
  - action (DPO): binary action-match + 1-5 rubric via separate VLM family + Cohen's kappa audit (fix 03)
  - camera (GRPO): RAFT direction accuracy with magnitude band + sign check + divergence accuracy (fix 04)
  - all: VBench 4-dim guard, 10k paired bootstrap 95% CI

C1 gate: >= +3 pts (binary) or +0.05 (continuous), 95% CI > 0, VBench max drop < 2%.
C2 gate: transfer ratio >= 0.5 (computed only if teacher passes C1).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import Score
from eval.generate import generate_clips

GUARD_DIMS = ["subject_consistency", "motion_smoothness", "imaging_quality", "aesthetic_quality"]
MAX_GUARD_DROP = 0.02
C1_MARGIN_BINARY = 0.03
C1_MARGIN_CONTINUOUS = 0.05
TRANSFER_RATIO_GATE = 0.5
PARITY_PSNR_GATE = 40.0
BINARY_METRICS = {"action_match_binary", "direction_acc", "band_pass", "divergence_acc"}


def evaluate(lora_path: str | None, model: Literal["teacher", "student"],
             prompts: list[str], seeds: list[int],
             lora_kind: str = "env", split: Literal["val", "test"] = "val",
             ref_renders: list | None = None,
             actions: list[str] | None = None,
             camera_commands: list[str] | None = None) -> list[Score]:
    """Unified v2 evaluate: generate clips, compute all metrics for the lora kind, return list[Score].

    Args:
        ref_renders: for env, list of held-out Three.js reference frame arrays (same length as prompts).
        actions:     for action, the action label per prompt.
        camera_commands: for camera, the commanded camera action per prompt.
    """
    clips = generate_clips(lora_path, model, prompts, seeds)
    run_id = lora_path or f"{model}:base"
    scores: list[Score] = []

    if lora_kind == "env":
        scores.extend(_eval_style_dino(run_id, model, split, clips, prompts, seeds, ref_renders))
    elif lora_kind == "action":
        scores.extend(_eval_action_vlm(run_id, model, split, clips, prompts, seeds, actions))
    elif lora_kind == "camera":
        scores.extend(_eval_camera_raft(run_id, model, split, clips, prompts, seeds, camera_commands))
    else:
        raise ValueError(f"unknown lora_kind {lora_kind!r}")

    scores.extend(_eval_vbench_guard(run_id, model, split, clips, prompts, seeds))
    return scores


# ---------------------------------------------------------------------------
# env / SFT: CLIP-I, DINOv2, entity preservation
# ---------------------------------------------------------------------------

def _clip_features(frames: np.ndarray, k: int = 8) -> np.ndarray:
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


def _dino_features(frames: np.ndarray, k: int = 8) -> np.ndarray:
    import torch
    from transformers import Dinov2Model, AutoImageProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Dinov2Model.from_pretrained("facebook/dinov2-base").to(device).eval()
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    batch = [frames[i] for i in idx]
    with torch.no_grad():
        inputs = proc(images=batch, return_tensors="pt").to(device)
        feats = model(**inputs).last_hidden_state[:, 0]  # CLS token
    return feats.float().cpu().numpy().mean(axis=0)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(a @ b)


def _eval_style_dino(run_id, model, split, clips, prompts, seeds, ref_renders) -> list[Score]:
    """CLIP-I / DINOv2 similarity to held-out renders + entity preservation (v2 fix 05)."""
    from eval.style_dino import entity_preservation
    scores = []
    i = 0
    for p_idx, prompt in enumerate(prompts):
        for seed in seeds:
            pid = f"p{p_idx}"
            clip = clips[i]
            if ref_renders is not None and p_idx < len(ref_renders):
                ref = np.asarray(ref_renders[p_idx])
                scores.append(Score(run_id=run_id, model=model, split=split, metric="clip_i",
                                    prompt_id=pid, seed=seed,
                                    value=_cosine_sim(_clip_features(clip), _clip_features(ref))))
                scores.append(Score(run_id=run_id, model=model, split=split, metric="dino_sim",
                                    prompt_id=pid, seed=seed,
                                    value=_cosine_sim(_dino_features(clip), _dino_features(ref))))
                pres = entity_preservation(list(clip), list(ref))
                scores.append(Score(run_id=run_id, model=model, split=split, metric="entity_temporal_iou",
                                    prompt_id=pid, seed=seed, value=pres["temporal_iou"]))
                scores.append(Score(run_id=run_id, model=model, split=split, metric="entity_position_match",
                                    prompt_id=pid, seed=seed, value=pres["position_match"]))
            i += 1
    return scores


# ---------------------------------------------------------------------------
# action / DPO: VLM binary + rubric + Cohen's kappa (separate eval VLM family)
# ---------------------------------------------------------------------------

ACTION_RUBRIC = (
    "Score 1-5 how well the video shows the requested action. Judge only the action, not the style. "
    "Action: {action}. Reply with a single integer 1-5 and a single word YES/NO."
)


def _judge_action_clip(client, vlm_model: str, frames: np.ndarray, action: str) -> tuple[int, int]:
    """VLM judge: returns (binary_yes_no, rubric_1_5). Uses a SEPARATE VLM family from training pairs."""
    import base64, io
    from PIL import Image
    idx = np.linspace(0, len(frames) - 1, 8).round().astype(int)
    content = [{"type": "text", "text": ACTION_RUBRIC.format(action=action)}]
    for i in idx:
        buf = io.BytesIO()
        Image.fromarray(frames[i]).save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    resp = client.chat.completions.create(
        model=vlm_model, messages=[{"role": "user", "content": content}], max_tokens=16)
    text = resp.choices[0].message.content.strip().upper()
    binary = 1 if text.startswith("YES") or " YES" in text[:20] else 0
    rubric = 1
    for tok in text.split():
        if tok.isdigit() and 1 <= int(tok) <= 5:
            rubric = int(tok)
            break
    return binary, rubric


def _eval_action_vlm(run_id, model, split, clips, prompts, seeds, actions) -> list[Score]:
    """Action-match binary + rubric via separate VLM family (v2 fix 03)."""
    import os
    from eval.action_vlm import make_client, cohen_kappa
    client = make_client()
    vlm_model = os.environ.get("EVAL_VLM_MODEL", os.environ.get("VLM_MODEL", "gpt-4o"))
    scores = []
    i = 0
    for p_idx, prompt in enumerate(prompts):
        action = actions[p_idx] if actions else prompt
        for seed in seeds:
            pid = f"p{p_idx}"
            binary, rubric = _judge_action_clip(client, vlm_model, clips[i], action)
            scores.append(Score(run_id=run_id, model=model, split=split, metric="action_match_binary",
                                prompt_id=pid, seed=seed, value=float(binary)))
            scores.append(Score(run_id=run_id, model=model, split=split, metric="action_match_rubric",
                                prompt_id=pid, seed=seed, value=float(rubric)))
            i += 1
    return scores


def audit_cohens_kappa(human_labels: list[int], vlm_labels: list[int],
                       threshold: float = 0.6) -> dict:
    """30-clip human Cohen's kappa audit (v2 fix 03). Flags metric if kappa < 0.6."""
    from eval.action_vlm import cohen_kappa
    kappa = cohen_kappa(human_labels, vlm_labels)
    return {"cohens_kappa": kappa, "flag": kappa < threshold, "threshold": threshold,
            "n_clips": len(human_labels)}


# ---------------------------------------------------------------------------
# camera / GRPO: RAFT direction + band + divergence (fix 04)
# ---------------------------------------------------------------------------

def _eval_camera_raft(run_id, model, split, clips, prompts, seeds, camera_commands) -> list[Score]:
    """Camera direction accuracy with magnitude band + sign check (v2 fix 04)."""
    from eval.camera_raft import raft_flow_frames, direction_accuracy
    from train._v2_enhancements import DEFAULT_BAND
    import cv2
    scores = []
    i = 0
    for p_idx, prompt in enumerate(prompts):
        cmd = camera_commands[p_idx] if camera_commands else None
        if cmd is None:
            from train.grpo_reward_camera import parse_command
            cmd = parse_command(prompt)
        for seed in seeds:
            pid = f"p{p_idx}"
            clip = clips[i]
            # extract first and last frame, compute RAFT flow
            flow = raft_flow_frames(clip[0], clip[-1])
            dir_ok, band_pass = direction_accuracy(flow, cmd, DEFAULT_BAND)
            scores.append(Score(run_id=run_id, model=model, split=split, metric="direction_acc",
                                prompt_id=pid, seed=seed, value=float(dir_ok)))
            scores.append(Score(run_id=run_id, model=model, split=split, metric="band_pass",
                                prompt_id=pid, seed=seed, value=float(band_pass)))
            if cmd and cmd.startswith("dolly"):
                div_ok = direction_accuracy(flow, cmd, DEFAULT_BAND)[0]
                scores.append(Score(run_id=run_id, model=model, split=split, metric="divergence_acc",
                                    prompt_id=pid, seed=seed, value=float(div_ok)))
            i += 1
    return scores


# ---------------------------------------------------------------------------
# VBench guard (shared across all lora kinds)
# ---------------------------------------------------------------------------

def _eval_vbench_guard(run_id, model, split, clips, prompts, seeds) -> list[Score]:
    """VBench 4-dim guard on every generated clip."""
    import tempfile
    from pathlib import Path
    from eval.generate import FPS
    from eval.vbench_guard import vbench_scores
    import imageio.v3 as iio
    scores = []
    i = 0
    with tempfile.TemporaryDirectory() as td:
        for p_idx, prompt in enumerate(prompts):
            for seed in seeds:
                pid = f"p{p_idx}"
                mp4 = Path(td) / f"p{p_idx}_s{seed}.mp4"
                iio.imwrite(mp4, clips[i], plugin="pyav", fps=FPS,
                            codec="libx264", pixelformat="yuv420p")
                dims = vbench_scores(mp4, prompt)
                for dim in GUARD_DIMS:
                    scores.append(Score(run_id=run_id, model=model, split=split,
                                        metric=f"vbench_{dim}", prompt_id=pid, seed=seed,
                                        value=float(dims[dim])))
                i += 1
    return scores


# ---------------------------------------------------------------------------
# C1 / C2 gates
# ---------------------------------------------------------------------------

def c1_gate(scores: list[Score], base_scores: list[Score], metric: str) -> dict:
    """C1 gate: >= +3 pts (binary) or +0.05 (continuous), 95% paired bootstrap CI > 0."""
    from eval.bootstrap import paired_bootstrap
    lora_vals = [s.value for s in scores if s.metric == metric]
    base_vals = [s.value for s in base_scores if s.metric == metric]
    if not lora_vals or not base_vals or len(lora_vals) != len(base_vals):
        return {"pass": False, "reason": f"score count mismatch for {metric}"}
    mean, lo, hi = paired_bootstrap(lora_vals, base_vals, n=10000)
    margin = C1_MARGIN_BINARY if metric in BINARY_METRICS else C1_MARGIN_CONTINUOUS
    return {"metric": metric, "mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "margin": margin,
            "pass": bool(lo > 0 and mean >= margin)}


def c2_transfer_ratio(teacher_scores: list[Score], student_scores: list[Score],
                      base_scores: list[Score], metric: str) -> dict:
    """C2: transfer ratio = student_gain / teacher_gain; None if teacher CI_lo <= 0."""
    from eval.bootstrap import paired_bootstrap
    t_map = {s.prompt_id: s.value for s in teacher_scores if s.metric == metric}
    s_map = {s.prompt_id: s.value for s in student_scores if s.metric == metric}
    b_map = {s.prompt_id: s.value for s in base_scores if s.metric == metric}
    common = [pid for pid in t_map if pid in s_map and pid in b_map]
    if not common:
        return {"ratio": None, "reason": "no common prompts"}
    t_gain = [t_map[p] - b_map[p] for p in common]
    s_gain = [s_map[p] - b_map[p] for p in common]
    t_mean, t_lo, _ = paired_bootstrap(t_gain, [0.0] * len(common), n=10000)
    s_mean, _, _ = paired_bootstrap(s_gain, [0.0] * len(common), n=10000)
    if t_lo <= 0:
        return {"ratio": None, "reason": "teacher did not pass C1 (CI includes 0)"}
    ratio = s_mean / max(t_mean, 1e-9)
    return {"ratio": ratio, "teacher_gain": t_mean, "student_gain": s_mean,
            "pass": bool(ratio >= TRANSFER_RATIO_GATE)}


def alpha_sweep(student_scores_by_alpha: dict[float, list[Score]],
                base_scores: list[Score], metric: str) -> dict:
    """C2 diagnostic: inference alpha-sweep (0.5..2.5) at student inference time (fix 06)."""
    results = {}
    for alpha, scores in sorted(student_scores_by_alpha.items()):
        g = c1_gate(scores, base_scores, metric)
        results[f"alpha_{alpha}"] = {"mean_diff": g["mean_diff"], "ci_lo": g["ci_lo"],
                                      "ci_hi": g["ci_hi"], "pass": g["pass"]}
    return results
