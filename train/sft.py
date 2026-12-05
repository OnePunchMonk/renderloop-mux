"""LoRA 1 (env-look): SFT via flow matching on Wan2.1-T2V-1.3B + PEFT.

SPEC: L = ||v_theta(x_t, t, c) - (eps - x0)||^2, t logit-normal,
lr 1e-4, batch 4, 1000 steps, LoRA r16 alpha16, bf16.

Interface (INTERFACES.md): def train(spec: JobSpec, out_dir: str) -> str
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import JobSpec
from train._data_slice import apply_data_slice as _apply_data_slice
from train._common import (
    EarlyStopper,
    attach_lora,
    encode_frames_to_latents,
    encode_prompt,
    flow_mse_loss,
    load_env_dataset,
    load_pipeline,
    save_lora,
)

DEFAULT_STEPS = 1000
BATCH_SIZE = 4
VAL_FRACTION = 0.1  # of the train split, held out for val_plateau early stop


def _val_flow_loss(pipeline, val_clips: list, device: torch.device,
                   gen: torch.Generator) -> float:
    """Flow MSE on the held-out val slice of the train split (no grad)."""
    latents = torch.cat(
        [encode_frames_to_latents(pipeline, c[0], device) for c in val_clips], dim=0
    )
    embeds = torch.cat([encode_prompt(pipeline, c[1], device) for c in val_clips], dim=0)
    with torch.no_grad():
        return float(flow_mse_loss(pipeline, latents, embeds, generator=gen).item())


def train(spec: JobSpec, out_dir: str) -> str:
    """Train env-look LoRA; returns path to adapter_model.safetensors (PEFT format)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = spec.extra.get("data_dir")
    if not data_dir:
        raise ValueError("spec.extra['data_dir'] must point at rendered env clips + captions.jsonl")

    pipeline = load_pipeline()
    pipeline.to(device)
    pipeline = attach_lora(pipeline, rank=spec.rank, alpha=spec.rank)  # r16 alpha16
    pipeline.transformer.train()

    clips = _apply_data_slice(load_env_dataset(data_dir), spec.data_slice)
    if len(clips) < BATCH_SIZE:
        raise ValueError(f"need >= {BATCH_SIZE} clips, got {len(clips)} in {data_dir}")

    lr = float(spec.extra.get("lr", spec.lr))
    steps = int(spec.extra.get("steps", spec.steps or DEFAULT_STEPS))
    opt = torch.optim.AdamW(
        [p for p in pipeline.transformer.parameters() if p.requires_grad], lr=lr
    )
    gen = torch.Generator(device=device).manual_seed(0)  # for on-device randn in flow_mse_loss

    stopper = EarlyStopper(spec.extra, steps)
    stopper.start()
    val_clips: list = []
    if stopper.method == "val_plateau":
        n_val = max(1, int(len(clips) * VAL_FRACTION))
        val_clips, clips = clips[-n_val:], clips[:-n_val]
        if len(clips) < BATCH_SIZE:
            raise ValueError(f"need >= {BATCH_SIZE} train clips after val split, got {len(clips)}")

    # randperm runs on CPU: it needs a CPU generator, not the device one
    order = torch.randperm(len(clips), generator=torch.Generator(device="cpu").manual_seed(0)).tolist()
    for step in range(steps):
        batch_idx = [order[(step * BATCH_SIZE + j) % len(clips)] for j in range(BATCH_SIZE)]
        latents = torch.cat(
            [encode_frames_to_latents(pipeline, clips[i][0], device) for i in batch_idx], dim=0
        )
        embeds = torch.cat(
            [encode_prompt(pipeline, clips[i][1], device) for i in batch_idx], dim=0
        )
        loss = flow_mse_loss(pipeline, latents, embeds, generator=gen)
        (loss / 1).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"step {step}/{steps} loss {loss.item():.4f}", flush=True)
        val_metric = None
        if stopper.due_for_val(step) and val_clips:
            val_metric = _val_flow_loss(pipeline, val_clips, device, gen)
            print(f"step {step}/{steps} val_loss {val_metric:.4f}", flush=True)
        if stopper.should_stop(step, val_metric):
            print(f"early stop at step {step}/{steps} (stop_method={stopper.method})", flush=True)
            break

    return save_lora(pipeline, out_dir)


if __name__ == "__main__":
    import argparse

    from common.types import JobSpec

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    spec = JobSpec(lora="env", method="sft", extra={"data_dir": args.data_dir})
    print(train(spec, args.out_dir))
