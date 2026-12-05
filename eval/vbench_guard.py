"""Eval: guard = VBench subject_consistency, motion_smoothness, imaging_quality, aesthetic_quality.

Thin wrapper; VBench API not yet wired (see TODO).

Interface (INTERFACES.md):
    def evaluate(lora_path, model, prompts, seeds) -> list[Score]
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import Score
from eval.generate import FPS, generate_clips

GUARD_DIMS = ["subject_consistency", "motion_smoothness", "imaging_quality", "aesthetic_quality"]


def vbench_scores(video_path: str | Path) -> dict[str, float]:
    """Run VBench on one mp4; returns {dim: score} for GUARD_DIMS.

    TODO: wire to the VBench API — clone github.com/Vchitect/VBench, install its
    requirements, and call its evaluation entry (vbench/ evaluate with the four
    quality/consistency dimensions above, e.g. via VBench évaluator on a
    videos dir + prompt list). Exact module/function names to verify in the
    upstream repo (vbench2_beta / VBench-2.0 evaluator) before use.
    """
    raise NotImplementedError(
        "TODO: call VBench (github.com/Vchitect/VBench) for dims "
        f"{GUARD_DIMS}; verify exact evaluator API in upstream vbench/ package."
    )


def _write_mp4(frames, path: Path) -> None:
    import imageio.v3 as iio

    iio.imwrite(path, frames, plugin="pyav", fps=FPS,
                codec="libx264", pixelformat="yuv420p")


def evaluate(lora_path: str | None, model: Literal["teacher", "student"],
             prompts: list[str], seeds: list[int],
             split: Literal["val", "test"] = "val") -> list[Score]:
    """Guard scores per clip; one Score per (prompt, seed, guard dim)."""
    clips = generate_clips(lora_path, model, prompts, seeds)
    run_id = lora_path or f"{model}:base"
    scores: list[Score] = []
    i = 0
    with tempfile.TemporaryDirectory() as td:
        for p_idx, prompt in enumerate(prompts):
            for seed in seeds:
                mp4 = Path(td) / f"p{p_idx}_s{seed}.mp4"
                _write_mp4(clips[i], mp4)
                dims = vbench_scores(mp4)
                for dim in GUARD_DIMS:
                    scores.append(Score(run_id=run_id, model=model, split=split, metric=dim,
                                        prompt_id=f"p{p_idx}", seed=seed, value=float(dims[dim])))
                i += 1
    return scores
