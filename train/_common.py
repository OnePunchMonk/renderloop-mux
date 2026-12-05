"""Shared helpers for Wan2.1-T2V-1.3B + PEFT LoRA training (sft/dpo)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from data.prompts import SPLIT_SEED

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"

# SPEC: 30 scenes x 5 camera paths = 150 env clips, 120 train / 30 held-out.
ENV_TOTAL_CLIPS = 150
ENV_TRAIN_CLIPS = 120

# SPEC: LoRA targets attention q/k/v/o + FFN of the DiT.
LORA_TARGET_MODULES = [
    "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
    "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
    "ffn.net.0.proj", "ffn.net.2",
]


def load_pipeline(model_id: str = MODEL_ID, dtype: torch.dtype = torch.bfloat16):
    """Load the diffusers WanPipeline in bf16 (SPEC: bf16 only)."""
    from diffusers import WanPipeline

    return WanPipeline.from_pretrained(model_id, torch_dtype=dtype)


def attach_lora(pipeline, rank: int = 16, alpha: int = 16):
    """Attach a PEFT LoRA (r16 alpha16 per SPEC) to the Wan DiT."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=LORA_TARGET_MODULES,
    )
    pipeline.transformer = get_peft_model(pipeline.transformer, config)
    return pipeline


def sample_logit_normal_t(batch: int, device: torch.device, sigma: float = 1.0) -> torch.Tensor:
    """t ~ logit-normal(0, sigma) in [0, 1], per SPEC (t logit-normal)."""
    u = torch.randn(batch, device=device)
    return torch.sigmoid(u * sigma)


def encode_prompt(pipeline, prompt: str, device: torch.device):
    out = pipeline.encode_prompt(prompt, device=device)
    # WanPipeline.encode_prompt returns (prompt_embeds, mask) in recent diffusers.
    return out[0] if isinstance(out, tuple) else out.prompt_embeds


def load_env_dataset(data_dir: str | Path, max_clips: int | None = None,
                     split: Literal["train", "heldout", "all"] = "train"):
    """Load rendered env clips + captions, enforcing the SPEC 120/30 split.

    Expects data_dir/captions.jsonl with {"video": "....mp4", "caption": "..."}
    holding exactly 150 records, and the mp4 files next to it. `split` picks the
    deterministic train (120) or held-out (30) portion via the same SPLIT_SEED
    permutation as data/prompts.py; training must use the default split="train".
    Returns list of (frames uint8 [T,H,W,3], caption).
    """
    import imageio.v3 as iio

    data_dir = Path(data_dir)
    records = [json.loads(line) for line in (data_dir / "captions.jsonl").read_text().splitlines() if line.strip()]
    if split == "all":
        chosen = records
    else:
        if len(records) != ENV_TOTAL_CLIPS:
            raise ValueError(
                f"expected {ENV_TOTAL_CLIPS} captions for the 120/30 split, got "
                f"{len(records)} in {data_dir / 'captions.jsonl'}"
            )
        order = np.random.default_rng(SPLIT_SEED).permutation(len(records))
        idx = order[:ENV_TRAIN_CLIPS] if split == "train" else order[ENV_TRAIN_CLIPS:]
        chosen = [records[i] for i in idx]
    if max_clips is not None:
        chosen = chosen[:max_clips]
    clips = []
    for rec in chosen:
        frames = iio.imread(data_dir / rec["video"], plugin="pyav")  # [T,H,W,3] uint8
        clips.append((frames, rec["caption"]))
    return clips


def encode_frames_to_latents(pipeline, frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """frames uint8 [T,H,W,3] in 480x832 -> latents [1, C, T, H/8, W/8] (scaled)."""
    pixel = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 127.5 - 1.0  # [3,T,H,W]
    pixel = pixel.unsqueeze(0).to(device=device, dtype=pipeline.vae.dtype)  # [1,3,T,H,W]
    with torch.no_grad():
        dist = pipeline.vae.encode(pixel).latent_dist
        latents = dist.sample() * pipeline.vae.config.scaling_factor
    return latents.to(torch.bfloat16)


def flow_mse_loss(pipeline, latents: torch.Tensor, prompt_embeds: torch.Tensor,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """SPEC LoRA 1 loss: L = ||v_theta(x_t, t, c) - (eps - x0)||^2, t logit-normal."""
    b = latents.shape[0]
    device = latents.device
    t01 = sample_logit_normal_t(b, device)
    noise = torch.randn(latents.shape, device=device, dtype=latents.dtype, generator=generator)
    sigmas = t01.view(b, *([1] * (latents.ndim - 1)))
    x_t = (1.0 - sigmas) * latents + sigmas * noise
    timestep = (t01 * pipeline.scheduler.config.num_train_timesteps).to(device)
    pred = pipeline.transformer(
        hidden_states=x_t,
        timestep=timestep,
        encoder_hidden_states=prompt_embeds,
        return_dict=True,
    ).sample
    target = noise - latents
    return torch.mean((pred.float() - target.float()) ** 2)


def save_lora(pipeline, out_dir: str | Path) -> str:
    """Save the PEFT adapter and return the .safetensors path (INTERFACES train contract)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline.transformer.save_pretrained(out_dir)  # writes adapter_model.safetensors
    path = out_dir / "adapter_model.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"PEFT did not write {path}")
    return str(path)


class EarlyStopper:
    """Early stop per JobSpec.extra['stop_method'] (see agent/stop_method.py).

    - "steps": no early stop; run all `steps`.
    - "val_plateau": call due_for_val(step) each step and pass the val metric to
      should_stop(); stops when the metric fails to improve by `val_min_delta`
      for `val_plateau_patience` consecutive evaluations.
    - "budget": stops once elapsed wall-clock reaches `h200_budget_hours`.
    """

    def __init__(self, extra: dict, steps: int) -> None:
        self.method = str(extra.get("stop_method", "steps"))
        if self.method not in ("steps", "val_plateau", "budget"):
            raise ValueError(
                f"invalid stop_method {self.method!r}: use 'steps', 'val_plateau', or 'budget'"
            )
        self.steps = steps
        self.eval_every = max(1, int(extra.get("val_eval_every", 50)))
        self.patience = max(1, int(extra.get("val_plateau_patience", 3)))
        self.min_delta = float(extra.get("val_min_delta", 1e-4))
        self.budget_hours = float(extra.get("h200_budget_hours", 0.0))
        self._best = float("inf")
        self._bad_evals = 0
        self._t0: float | None = None

    def start(self) -> None:
        self._t0 = time.monotonic()

    def _elapsed_hours(self) -> float:
        return 0.0 if self._t0 is None else (time.monotonic() - self._t0) / 3600.0

    def due_for_val(self, step: int) -> bool:
        """True when a val metric should be computed at this step."""
        return self.method == "val_plateau" and (
            step % self.eval_every == 0 or step == self.steps - 1
        )

    def should_stop(self, step: int, val_metric: float | None = None) -> bool:
        """Record the val metric (if any); returns True when training should stop."""
        if self.method == "budget":
            return self.budget_hours > 0 and self._elapsed_hours() >= self.budget_hours
        if self.method == "val_plateau" and val_metric is not None:
            if val_metric < self._best - self.min_delta:
                self._best = val_metric
                self._bad_evals = 0
            else:
                self._bad_evals += 1
            return self._bad_evals >= self.patience
        return False
