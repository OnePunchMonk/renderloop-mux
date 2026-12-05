"""Shared clip generation for eval: teacher (diffusers WanPipeline) or student (Self-Forcing)."""
from __future__ import annotations

from typing import Literal

import numpy as np
import torch

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
NUM_FRAMES = 33
HEIGHT = 480
WIDTH = 832
FPS = 16

_RUNTIME: object | None = None


def _load_teacher(lora_path: str | None):
    from diffusers import WanPipeline

    pipe = WanPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    if lora_path is not None:
        pipe.load_lora_weights(lora_path)
    return pipe


def _load_student():
    """Self-Forcing student (guandeh17/Self-Forcing, ckpt gdhe17/Self-Forcing)."""
    global _RUNTIME
    from serve.pool import AdapterPool
    from serve.student import StudentRuntime

    if _RUNTIME is None:
        _RUNTIME = StudentRuntime.load()
        pool = AdapterPool(num_slots=4, r_max=32)
        _RUNTIME.attach_mixed_lora(pool)
        setattr(_RUNTIME, "_eval_pool", pool)
    return _RUNTIME


def generate_clips(
    lora_path: str | None,
    model: Literal["teacher", "student"],
    prompts: list[str],
    seeds: list[int],
    num_frames: int = NUM_FRAMES,
    num_inference_steps: int = 50,
) -> list[np.ndarray]:
    """Returns one uint8 array [T, H, W, 3] per (prompt, seed), ordered prompt-major."""
    clips: list[np.ndarray] = []
    if model == "teacher":
        pipe = _load_teacher(lora_path)
        for prompt in prompts:
            for seed in seeds:
                out = pipe(
                    prompt,
                    num_frames=num_frames,
                    height=HEIGHT,
                    width=WIDTH,
                    num_inference_steps=num_inference_steps,
                    generator=torch.Generator("cuda").manual_seed(seed),
                )
                clips.append(
                    (out.frames[0] * 255).round().clip(0, 255).astype(np.uint8)
                    if out.frames[0].dtype != np.uint8
                    else out.frames[0]
                )
    elif model == "student":
        from serve.pool import AdapterPool, adapter_id_from_path
        from serve.student import generate_latents_clip, latents_to_uint8

        runtime = _load_student()
        pool: AdapterPool = getattr(runtime, "_eval_pool", AdapterPool(num_slots=4, r_max=32))
        pool_slot = -1
        if lora_path:
            aid = adapter_id_from_path(lora_path)
            pool_slot = pool.load(aid, lora_path)
        steps = min(4, num_inference_steps)
        for prompt in prompts:
            for seed in seeds:
                lat = generate_latents_clip(
                    runtime,
                    prompt,
                    seed,
                    num_frames=num_frames,
                    steps=steps,
                    pool_slot=pool_slot,
                )
                clips.append(latents_to_uint8(runtime, lat))
    else:
        raise ValueError(f"model must be 'teacher' or 'student', got {model!r}")
    return clips