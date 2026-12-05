"""Agent baselines: fixed schedule and random proposer."""
from __future__ import annotations

import random
from typing import Any

from common.types import JobSpec

FIXED_SCHEDULE: tuple[JobSpec, ...] = (
    JobSpec(lora="env", method="sft", rank=16, lr=1e-4, steps=1000, data_slice="all", est_h200_hours=1.5),
    JobSpec(lora="action", method="dpo", rank=16, lr=1e-5, steps=600, data_slice="all", est_h200_hours=2.0),
    JobSpec(lora="camera", method="grpo", rank=16, lr=1e-4, steps=80, data_slice="all", est_h200_hours=3.5),
)


def fixed_schedule_proposer(round_index: int, snapshot: dict[str, Any]) -> JobSpec:
    """Ignore snapshot; return SPEC default job for rounds 1..3."""
    idx = min(max(round_index - 1, 0), len(FIXED_SCHEDULE) - 1)
    return FIXED_SCHEDULE[idx]


def random_proposer(
    round_index: int,
    snapshot: dict[str, Any],
    *,
    seed: int | None = None,
) -> JobSpec:
    rng = random.Random(seed if seed is not None else round_index)
    loras = ["env", "action", "camera"]
    methods = {"env": "sft", "action": "dpo", "camera": "grpo"}
    lora = rng.choice(loras)
    return JobSpec(
        lora=lora,  # type: ignore[arg-type]
        method=methods[lora],  # type: ignore[arg-type]
        rank=rng.choice([8, 16, 32]),
        lr=10 ** rng.uniform(-5, -3),
        steps=rng.randint(100, 1500),
        data_slice=rng.choice(["all", "half", "quarter"]),
        est_h200_hours=round(rng.uniform(0.5, 3.0), 2),
        extra={"stop_method": rng.choice(["steps", "val_plateau", "budget"])},
    )


def wrap_proposer(fn):
    """Adapt ``(round, snapshot) -> JobSpec`` to propose_job_spec signature."""

    def _wrapped(client, round_index, snapshot, **kwargs):
        return fn(round_index, snapshot)

    return _wrapped