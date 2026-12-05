"""Self-Forcing Wan 1.3B student runtime (AR chunks + per-row KV cache)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from serve.peft_remap import peft_lora_keys
from serve.pool import AdapterPool
from serve.scheduler import ScheduledBatch, StalenessPolicy, StreamState
from serve.patch import patch_dit_linears

# Verified in third_party/Self-Forcing (see docs/SELF_FORCING_NOTES.md).
NUM_FRAME_PER_BLOCK = 3
FRAME_SEQ_LENGTH = 1560
NUM_TRANSFORMER_BLOCKS = 30
LATENT_C = 16
LATENT_H = 60
LATENT_W = 104
DEFAULT_HEIGHT = 480
DEFAULT_WIDTH = 832
DEFAULT_FPS = 16
DEFAULT_DENOISING_STEPS = (1000, 750, 500, 250)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def self_forcing_root() -> Path:
    env = os.environ.get("SELF_FORCING_ROOT")
    if env:
        return Path(env)
    return _repo_root() / "third_party" / "Self-Forcing"


def _ensure_self_forcing_import() -> Path:
    root = self_forcing_root()
    if not root.is_dir():
        raise NotImplementedError(
            "Self-Forcing tree missing — clone github.com/guandeh17/Self-Forcing or set "
            "SELF_FORCING_ROOT; see docs/SELF_FORCING_NOTES.md."
        )
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    return root


@dataclass
class RowKV:
    kv_cache1: list[dict[str, Any]]
    crossattn_cache: list[dict[str, Any]]
    current_start_frame: int = 0
    latent_chunks: list[torch.Tensor] = field(default_factory=list)


@dataclass
class StudentRuntime:
    generator: nn.Module
    text_encoder: nn.Module
    vae: nn.Module
    denoising_step_list: torch.Tensor
    scheduler: Any
    num_frame_per_block: int = NUM_FRAME_PER_BLOCK
    frame_seq_length: int = FRAME_SEQ_LENGTH
    context_noise: int = 0
    row_kvs: dict[int, RowKV] = field(default_factory=dict)
    patched_names: list[str] = field(default_factory=list)

    @property
    def dit(self) -> nn.Module:
        return self.generator.model

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path | None = None,
        *,
        device: torch.device | None = None,
    ) -> StudentRuntime:
        root = _ensure_self_forcing_import()
        ckpt = Path(checkpoint_path or os.environ.get("SELF_FORCING_CKPT", root / "checkpoints/self_forcing_dmd.pt"))
        if not ckpt.is_file():
            raise NotImplementedError(
                f"Self-Forcing checkpoint not found at {ckpt} — download "
                "gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt per SPEC.md."
            )

        from omegaconf import OmegaConf
        from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper

        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise NotImplementedError(
                "StudentRuntime.load requires CUDA — see inference.py:47 (device=cuda)."
            )

        config_path = root / "configs/self_forcing_dmd.yaml"
        default_path = root / "configs/default_config.yaml"
        args = OmegaConf.merge(OmegaConf.load(default_path), OmegaConf.load(config_path))

        generator = WanDiffusionWrapper(
            model_name="Wan2.1-T2V-1.3B",
            timestep_shift=float(args.model_kwargs.timestep_shift),
            is_causal=True,
        )
        state_dict = torch.load(ckpt, map_location="cpu")
        generator.load_state_dict(state_dict["generator"])

        text_encoder = WanTextEncoder()
        vae = WanVAEWrapper()
        generator.to(device=device, dtype=torch.bfloat16)
        text_encoder.to(device=device)
        vae.to(device=device, dtype=torch.bfloat16)
        generator.eval()
        text_encoder.eval()
        vae.eval()

        n_block = int(getattr(args, "num_frame_per_block", NUM_FRAME_PER_BLOCK))
        generator.model.num_frame_per_block = n_block

        rt = cls(
            generator=generator,
            text_encoder=text_encoder,
            vae=vae,
            denoising_step_list=cls._warped_denoising_list_static(generator, args),
            scheduler=generator.get_scheduler(),
            num_frame_per_block=n_block,
            context_noise=int(getattr(args, "context_noise", 0)),
        )
        return rt

    @staticmethod
    def _warped_denoising_list_static(generator: nn.Module, args: Any) -> torch.Tensor:
        raw = torch.tensor(list(DEFAULT_DENOISING_STEPS), dtype=torch.long)
        if getattr(args, "warp_denoising_step", False):
            sched = generator.get_scheduler()
            timesteps = torch.cat(
                (sched.timesteps.cpu(), torch.tensor([0], dtype=torch.float32))
            )
            return timesteps[1000 - raw]
        return raw

    def attach_mixed_lora(self, pool: AdapterPool, *, r_max: int = 32) -> list[str]:
        self.patched_names = patch_dit_linears(self.dit, pool, r_max=r_max)
        return self.patched_names

    def row_kv(self, stream_id: int, batch_size: int, device: torch.device, dtype: torch.dtype) -> RowKV:
        if stream_id not in self.row_kvs:
            self.row_kvs[stream_id] = self._fresh_row_kv(batch_size=1, device=device, dtype=dtype)
        return self.row_kvs[stream_id]

    def _fresh_row_kv(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> RowKV:
        local_attn = self.dit.local_attn_size
        if local_attn != -1:
            kv_cache_size = local_attn * self.frame_seq_length
        else:
            kv_cache_size = 32760
        kv_cache1: list[dict[str, Any]] = []
        for _ in range(NUM_TRANSFORMER_BLOCKS):
            kv_cache1.append(
                {
                    "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                    "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                    "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                    "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
                }
            )
        cross: list[dict[str, Any]] = []
        for _ in range(NUM_TRANSFORMER_BLOCKS):
            cross.append(
                {
                    "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                    "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                    "is_init": False,
                }
            )
        return RowKV(kv_cache1=kv_cache1, crossattn_cache=cross)


def rewind_kv_window(row: RowKV, *, window_frames: int, frame_seq_length: int = FRAME_SEQ_LENGTH) -> None:
    """Staleness policy ``recompute``: drop the last KV window (rewind indices)."""
    rewind_tokens = window_frames * frame_seq_length
    for block in row.kv_cache1:
        ge = int(block["global_end_index"].item())
        le = int(block["local_end_index"].item())
        block["global_end_index"].fill_(max(0, ge - rewind_tokens))
        block["local_end_index"].fill_(max(0, le - rewind_tokens))


@torch.no_grad()
def forward_chunk_batch(
    runtime: StudentRuntime,
    scheduled: ScheduledBatch,
    pool: AdapterPool | None,
    *,
    steps: int = 4,
    chunk_frames: int | None = None,
) -> None:
    """One AR chunk forward for a scheduled mixed batch (per-stream KV rows)."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    chunk_frames = chunk_frames or runtime.num_frame_per_block
    streams = scheduled.streams
    if not streams:
        return

    if scheduled.staleness == StalenessPolicy.RECOMPUTE:
        for st in streams:
            if st.switched:
                row = runtime.row_kv(st.stream_id, 1, device, dtype)
                rewind_kv_window(row, window_frames=chunk_frames)

    prompts = [st.prompt for st in streams]
    cond = runtime.text_encoder(text_prompts=prompts)

    gen = runtime.generator
    steps_use = min(steps, runtime.denoising_step_list.numel())
    step_ids = runtime.denoising_step_list[:steps_use].to(device=device)

    for st_idx, st in enumerate(streams):
        row = runtime.row_kv(st.stream_id, 1, device, dtype)
        g = torch.Generator(device=device).manual_seed(st.seed + st.chunk_index)
        noisy_i = torch.randn(
            1,
            chunk_frames,
            LATENT_C,
            LATENT_H,
            LATENT_W,
            device=device,
            dtype=dtype,
            generator=g,
        )
        current_start = row.current_start_frame * runtime.frame_seq_length

        for si, current_timestep in enumerate(step_ids):
            timestep = torch.ones([1, chunk_frames], device=device, dtype=torch.int64) * int(
                current_timestep.item()
            )
            if si < len(step_ids) - 1:
                _, denoised = gen(
                    noisy_image_or_video=noisy_i,
                    conditional_dict={k: v[st_idx : st_idx + 1] for k, v in cond.items()},
                    timestep=timestep,
                    kv_cache=row.kv_cache1,
                    crossattn_cache=row.crossattn_cache,
                    current_start=current_start,
                )
                next_t = step_ids[si + 1]
                noisy_i = gen.scheduler.add_noise(
                    denoised.flatten(0, 1),
                    torch.randn_like(denoised.flatten(0, 1), generator=g),
                    next_t * torch.ones([chunk_frames], device=device, dtype=torch.long),
                ).unflatten(0, denoised.shape[:2])
            else:
                _, denoised = gen(
                    noisy_image_or_video=noisy_i,
                    conditional_dict={k: v[st_idx : st_idx + 1] for k, v in cond.items()},
                    timestep=timestep,
                    kv_cache=row.kv_cache1,
                    crossattn_cache=row.crossattn_cache,
                    current_start=current_start,
                )
                noisy_i = denoised

        ctx_t = torch.ones_like(timestep) * runtime.context_noise
        gen(
            noisy_image_or_video=noisy_i,
            conditional_dict={k: v[st_idx : st_idx + 1] for k, v in cond.items()},
            timestep=ctx_t,
            kv_cache=row.kv_cache1,
            crossattn_cache=row.crossattn_cache,
            current_start=current_start,
        )
        row.latent_chunks.append(noisy_i.detach().clone())
        row.current_start_frame += chunk_frames


@torch.no_grad()
def generate_latents_clip(
    runtime: StudentRuntime,
    prompt: str,
    seed: int,
    *,
    num_frames: int = 33,
    steps: int = 4,
) -> torch.Tensor:
    """Autoregressive latent rollout ``[1, T, C, H, W]``."""
    runtime.row_kvs.clear()
    if num_frames % runtime.num_frame_per_block != 0:
        raise ValueError(
            f"num_frames {num_frames} must be a multiple of num_frame_per_block="
            f"{runtime.num_frame_per_block} (pipeline/causal_inference.py:76)"
        )
    num_blocks = num_frames // runtime.num_frame_per_block
    return _generate_latents_via_blocks(runtime, prompt, seed, num_blocks=num_blocks, steps=steps)


def _generate_latents_via_blocks(
    runtime: StudentRuntime,
    prompt: str,
    seed: int,
    *,
    num_blocks: int,
    steps: int,
) -> torch.Tensor:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    g = torch.Generator(device=device).manual_seed(seed)
    cond = runtime.text_encoder(text_prompts=[prompt])
    row = runtime.row_kv(0, 1, device, dtype)
    chunks: list[torch.Tensor] = []
    step_ids = runtime.denoising_step_list[:steps].to(device=device)
    for _ in range(num_blocks):
        noisy_i = torch.randn(
            1,
            runtime.num_frame_per_block,
            LATENT_C,
            LATENT_H,
            LATENT_W,
            device=device,
            dtype=dtype,
            generator=g,
        )
        current_start = row.current_start_frame * runtime.frame_seq_length
        for si, current_timestep in enumerate(step_ids):
            timestep = torch.ones([1, runtime.num_frame_per_block], device=device, dtype=torch.int64) * int(
                current_timestep.item()
            )
            if si < len(step_ids) - 1:
                _, denoised = runtime.generator(
                    noisy_image_or_video=noisy_i,
                    conditional_dict=cond,
                    timestep=timestep,
                    kv_cache=row.kv_cache1,
                    crossattn_cache=row.crossattn_cache,
                    current_start=current_start,
                )
                next_t = step_ids[si + 1]
                noisy_i = runtime.generator.scheduler.add_noise(
                    denoised.flatten(0, 1),
                    torch.randn_like(denoised.flatten(0, 1), generator=g),
                    next_t * torch.ones([runtime.num_frame_per_block], device=device, dtype=torch.long),
                ).unflatten(0, denoised.shape[:2])
            else:
                _, denoised = runtime.generator(
                    noisy_image_or_video=noisy_i,
                    conditional_dict=cond,
                    timestep=timestep,
                    kv_cache=row.kv_cache1,
                    crossattn_cache=row.crossattn_cache,
                    current_start=current_start,
                )
                noisy_i = denoised
        ctx_t = torch.ones_like(timestep) * runtime.context_noise
        runtime.generator(
            noisy_image_or_video=noisy_i,
            conditional_dict=cond,
            timestep=ctx_t,
            kv_cache=row.kv_cache1,
            crossattn_cache=row.crossattn_cache,
            current_start=current_start,
        )
        chunks.append(noisy_i.detach())
        row.current_start_frame += runtime.num_frame_per_block
    return torch.cat(chunks, dim=1)


def latents_to_uint8(runtime: StudentRuntime, latents: torch.Tensor) -> np.ndarray:
    video = runtime.vae.decode_to_pixel(latents, use_cache=False)
    video = (video * 0.5 + 0.5).clamp(0, 1)
    frames = (video[0].permute(0, 2, 3, 1) * 255).round().clamp(0, 255).byte().cpu().numpy()
    return frames


def build_parity_runners(
    runtime: StudentRuntime,
    pool: AdapterPool,
    *,
    slot: int,
) -> tuple[Callable[[str, int], tuple[torch.Tensor, np.ndarray]], Callable[[str, int], tuple[torch.Tensor, np.ndarray]]]:
    """Mixed-row (segmented LoRA batch) vs solo rollout callables (same seed)."""
    if not runtime.patched_names:
        runtime.attach_mixed_lora(pool)

    n_blocks = max(1, 33 // runtime.num_frame_per_block)

    def solo(prompt: str, seed: int) -> tuple[torch.Tensor, np.ndarray]:
        runtime.row_kvs.clear()
        lat = _generate_latents_via_blocks(runtime, prompt, seed, num_blocks=n_blocks, steps=4)
        return lat, latents_to_uint8(runtime, lat)

    def mixed(prompt: str, seed: int) -> tuple[torch.Tensor, np.ndarray]:
        from serve.scheduler import batch_key

        runtime.row_kvs.clear()
        torch.manual_seed(seed)
        primary = StreamState(
            stream_id=0,
            chunk_index=0,
            adapter="env",
            adapter_id="primary",
            pool_slot=slot,
            prompt=prompt,
            seed=seed,
        )
        decoy = StreamState(
            stream_id=1,
            chunk_index=0,
            adapter="base",
            adapter_id="base",
            pool_slot=-1,
            prompt="static low-poly placeholder scene",
            seed=seed + 1,
        )
        key = batch_key((480, 832), runtime.num_frame_per_block, 4)
        batch = ScheduledBatch(
            key=key,
            streams=[primary, decoy],
            seg_starts=torch.tensor([0, 1, 2], dtype=torch.int64),
            seg_slots=torch.tensor([slot, -1], dtype=torch.int64),
        )
        for _ in range(n_blocks):
            forward_chunk_batch(runtime, batch, pool, steps=4, chunk_frames=runtime.num_frame_per_block)
        row = runtime.row_kvs[0]
        lat = torch.cat(row.latent_chunks, dim=1)
        return lat, latents_to_uint8(runtime, lat)

    return mixed, solo


def register_pool_peft_keys(pool: AdapterPool, module_names: list[str]) -> None:
    for name in module_names:
        a_key, b_key = peft_lora_keys(name)
        pool.register_module_key(name, a_key, b_key)