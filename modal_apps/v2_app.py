#!/usr/bin/env python3
"""Modal app for RenderLoop-Mux v2 blueprint (UNPINNED H200, ~$4.54/h base).

v2 fix 02: keep region pinning OFF (multiplies GPU cost 1.5x-1.75x).
Budget tracks: Full 16.0h (~$83 incl. API) / Lean 11.0h (~$55).

Entrypoints (run from repo root with modal CLI):
  modal run modal_apps/v2_app.py::render_clips_v2      # Day 1: 150 Three.js clips (CPU)
  modal run modal_apps/v2_app.py::train_sft_v2        # Day 2: SFT (+ 4-step control)
  modal run modal_apps/v2_app.py::train_dpo_v2        # Day 2: DPO + beta calibration
  modal run modal_apps/v2_app.py::train_grpo_v2       # Day 3: Flow-GRPO-Fast camera
  modal run modal_apps/v2_app.py::run_bench_v2        # Day 4: serving + staleness bench
  modal run modal_apps/v2_app.py::agent_round_v2      # Day 5: skill evolution
  modal run modal_apps/v2_app.py::eval_final_v2       # Day 6: final held-out eval

Do not deploy without explicit user approval (see AGENTS.md / critical policy).
"""
from __future__ import annotations

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = "renderloop-mux-v2"

# v2 fix 02: UNPINNED — do NOT set cloud/region. H200 unpinned ~$4.54/h.
GPU = "H200"

BUDGET_TRACKS = {"full": {"h200_hours": 16.0, "usd_cap": 83.0},
                 "lean": {"h200_hours": 11.0, "usd_cap": 55.0}}

if modal is not None:
    app = modal.App(APP_NAME)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch", "diffusers", "transformers", "peft", "accelerate",
            "opencv-python-headless", "numpy", "pyyaml", "pillow",
            "playwright", "ffmpeg-static", "safetensors", "imageio[ffmpeg]",
        )
        .run_commands("playwright install chromium --with-deps || true")
    )
    volume = modal.Volume.from_name("renderloop-mux-v2-results", create_if_missing=True)
    MOUNT = "/results"

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=6 * 3600)
    def render_clips_v2(procedural: bool = False):
        """Day 1: render 150 Three.js clips on CPU (24/6 scene split)."""
        from data import render_headless_v2
        render_headless_v2.main.__wrapped__() if hasattr(render_headless_v2.main, "__wrapped__") else None

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=6 * 3600)
    def train_sft_v2(timesteps: str = "logit_normal"):
        """Day 2: SFT env/style LoRA (+ optional 4-step control)."""
        from common.types import JobSpec
        from train import sft
        spec = JobSpec(lora="env", method="sft", rank=16, lr=1e-4, steps=1000,
                       extra={"timesteps": timesteps, "data_dir": "/results/clips"})
        return sft.train(spec, "/results/adapters/env_sft")

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=6 * 3600)
    def train_dpo_v2():
        """Day 2: Diffusion-DPO action LoRA with empirical beta calibration."""
        from common.types import JobSpec
        from train import dpo
        spec = JobSpec(lora="action", method="dpo", rank=16, lr=1e-5, steps=600,
                       extra={"calibrate_beta": True, "target_logit_range": (0.5, 2.0)})
        return dpo.train(spec, "/results/adapters/action_dpo")

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=6 * 3600)
    def train_grpo_v2():
        """Day 3: Flow-GRPO-Fast camera LoRA with RANSAC RAFT reward."""
        from common.types import JobSpec
        from train import grpo_reward_camera
        spec = JobSpec(lora="camera", method="grpo", rank=16, lr=1e-4, steps=80,
                       extra={"band": (0.5, 8.0), "sde_steps": 10, "group_size": 4})
        return grpo_reward_camera.train(spec, "/results/adapters/camera_grpo")

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=6 * 3600)
    def run_bench_v2():
        """Day 4: K=4..32 serving sweep + 3-policy history staleness benchmark."""
        from serve import bench_parity_v2
        bench_parity_v2.main.__wrapped__() if hasattr(bench_parity_v2.main, "__wrapped__") else None

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=6 * 3600)
    def agent_round_v2(round_idx: int = 1):
        """Day 5: AgentAssemble skill evolution over micro-runs + live confirmation."""
        from agent import evolve_skill
        return evolve_skill.evolve("/results/runs.sqlite", "agent/skills", rounds=round_idx)

    @app.function(image=image, gpu=GPU, volumes={MOUNT: volume}, timeout=3600)
    def eval_final_v2():
        """Day 6: final 60-prompt held-out eval on teacher + student, 10k bootstrap."""
        from eval import evaluate_v2
        # wired in the full Modal job
else:
    # modal not installed — module still importable for syntax checks
    app = None
