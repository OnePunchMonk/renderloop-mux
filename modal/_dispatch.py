"""Modal-side routers matching INTERFACES.md without owning train/eval packages."""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Literal

from agent.stop_method import apply_stop_method
from common.types import JobSpec, LoraName, Score

_STYLE_PROBE_CACHE: Path | None = None


def _infer_lora_kind(lora_path: str | None) -> LoraName | None:
    if not lora_path:
        return None
    p = lora_path.lower()
    for name in ("env", "action", "camera"):
        if name in p:
            return name  # type: ignore[return-value]
    return None


def train_job(spec: JobSpec, out_dir: str) -> str:
    spec = apply_stop_method(spec)
    if spec.method == "sft":
        from train.sft import train as train_fn

        return train_fn(spec, out_dir)
    if spec.method == "dpo":
        from train.dpo import train as train_fn

        return train_fn(spec, out_dir)
    if spec.method == "grpo":
        raise NotImplementedError(
            "GRPO camera trainer not wired — integrate yifan123/flow_grpo train_wan2_1.py "
            "and train/grpo_reward_camera.py before spec.method=grpo."
        )
    raise ValueError(f"unknown training method {spec.method!r}")


def _fitted_env_style_probe(*, persist_dir: str):
    global _STYLE_PROBE_CACHE
    try:
        from eval.style_probe import fit_probe, load_probe
    except ImportError as e:
        raise NotImplementedError(
            "eval.style_probe must export fit_probe(train_frames)->path and load_probe(path)"
        ) from e

    persist = Path(persist_dir)
    persist.mkdir(parents=True, exist_ok=True)
    probe_path = persist / "fitted_style_probe.joblib"

    if _STYLE_PROBE_CACHE is not None and _STYLE_PROBE_CACHE.is_file():
        return load_probe(str(_STYLE_PROBE_CACHE))
    if probe_path.is_file():
        _STYLE_PROBE_CACHE = probe_path
        return load_probe(str(probe_path))

    try:
        from train._common import load_env_dataset
    except ImportError as e:
        raise NotImplementedError(
            "Env style probe fit requires train._common.load_env_dataset — check train/_common.py."
        ) from e

    data_dir = Path(persist_dir).parent / "data" / "env"
    if not (data_dir / "captions.jsonl").is_file():
        raise NotImplementedError(
            "Fit style probe on train-split frames (120 train clips under data/env) — "
            "implement fit_probe/load_probe in eval/style_probe.py."
        )

    clips = load_env_dataset(data_dir, max_clips=120)
    from data.prompts import BIOMES

    train_frames = [frames for frames, _caption in clips]

    def _style_label(caption: str) -> int:
        text = caption.lower()
        for i, biome in enumerate(BIOMES):
            if biome in text:
                return i
        return 0

    labels = [_style_label(caption) for _frames, caption in clips]
    fitted_path = fit_probe(train_frames, labels=labels)
    _STYLE_PROBE_CACHE = Path(fitted_path)
    if probe_path != _STYLE_PROBE_CACHE and _STYLE_PROBE_CACHE.is_file():
        probe_path.write_bytes(_STYLE_PROBE_CACHE.read_bytes())
        _STYLE_PROBE_CACHE = probe_path
    return load_probe(str(_STYLE_PROBE_CACHE))


def evaluate_lora(
    lora_path: str | None,
    model: Literal["teacher", "student"],
    prompts: list[str],
    seeds: list[int],
    *,
    lora_kind: LoraName | None = None,
    persist_dir: str = "/tmp/renderloop-mux/probes",
) -> list[Score]:
    from eval.action_vlm import evaluate as eval_action
    from eval.camera_raft import evaluate as eval_camera
    from eval.style_probe import evaluate as eval_style
    from eval.vbench_guard import evaluate as eval_guard

    kind = lora_kind or _infer_lora_kind(lora_path)
    if kind is None:
        raise ValueError(
            "lora_kind is required for eval dispatch (pass JobSpec.lora, especially for base/None lora_path)"
        )

    scores: list[Score] = []
    scores.extend(eval_guard(lora_path, model, prompts, seeds))
    if kind == "env":
        probe = _fitted_env_style_probe(persist_dir=persist_dir)
        scores.extend(eval_style(lora_path, model, prompts, seeds, probe=probe))
    elif kind == "action":
        scores.extend(eval_action(lora_path, model, prompts, seeds))
    else:
        scores.extend(eval_camera(lora_path, model, prompts, seeds))
    return scores


def evaluate_for_spec(
    spec: JobSpec,
    lora_path: str | None,
    model: Literal["teacher", "student"],
    prompts: list[str],
    seeds: list[int],
    *,
    persist_dir: str,
) -> list[Score]:
    return evaluate_lora(
        lora_path,
        model,
        prompts,
        seeds,
        lora_kind=spec.lora,
        persist_dir=persist_dir,
    )


def _val_prompt_texts(lora: LoraName, limit: int | None = 30) -> list[str]:
    """Train-split prompts for agent gating (held-out reserved for final ``test`` eval)."""
    from data.prompts import all_prompts

    train = [p.text for p in all_prompts()[lora].train]
    return train if limit is None else train[:limit]


def _heldout_prompt_texts(lora: LoraName, limit: int | None = 30) -> list[str]:
    from data.prompts import all_prompts

    held = [p.text for p in all_prompts()[lora].heldout]
    return held if limit is None else held[:limit]


class DispatchModalRunner:
    """train -> teacher/student eval -> parity -> wall-clock H200-hours (dispatch-local)."""

    def __init__(
        self,
        *,
        out_root: str = "/tmp/renderloop-mux/runs",
        val_seeds: tuple[int, ...] = (0, 1),
        parity_prompts: int = 5,
    ) -> None:
        self.out_root = out_root
        self.val_seeds = list(val_seeds)
        self.parity_prompts = parity_prompts

    def train_and_eval(self, spec: JobSpec, round_index: int) -> tuple[str, list[Score], float]:
        t0 = time.monotonic()
        run_id = f"r{round_index}-{uuid.uuid4().hex[:8]}"
        out_dir = f"{self.out_root}/{run_id}"
        lora_path = train_job(spec, out_dir)
        prompts = _val_prompt_texts(spec.lora)
        persist = f"{out_dir}/probes"
        scores: list[Score] = []
        scores.extend(
            evaluate_for_spec(spec, lora_path, "teacher", prompts, self.val_seeds, persist_dir=persist)
        )
        scores.extend(
            evaluate_for_spec(spec, lora_path, "student", prompts, self.val_seeds, persist_dir=persist)
        )
        scores.extend(
            evaluate_for_spec(spec, None, "student", prompts, self.val_seeds, persist_dir=persist)
        )
        parity_prompt_list = prompts[: self.parity_prompts]
        try:
            from serve.parity import run_parity_suite
            from serve.pool import AdapterPool, adapter_id_from_path
            from serve.student import StudentRuntime, build_parity_runners

            pool = AdapterPool(num_slots=4, r_max=spec.rank)
            slot = pool.load(adapter_id_from_path(lora_path), lora_path)
            runtime = StudentRuntime.load()
            mixed, solo = build_parity_runners(runtime, pool, slot=slot)
            scores.extend(
                run_parity_suite(
                    mixed,
                    solo,
                    parity_prompt_list,
                    self.val_seeds[:1],
                    run_id=run_id,
                )
            )
        except NotImplementedError:
            from common.types import Score

            for i, _prompt in enumerate(parity_prompt_list):
                for seed in self.val_seeds[:1]:
                    scores.append(
                        Score(
                            run_id=run_id,
                            model="student",
                            split="val",
                            metric="parity_psnr",
                            prompt_id=str(i),
                            seed=seed,
                            value=0.0,
                        )
                    )
        hours = max((time.monotonic() - t0) / 3600.0, spec.est_h200_hours * 0.01)
        return lora_path, scores, hours