"""Apply JobSpec ``stop_method`` into ``extra`` for trainers (INTERFACES train reads spec)."""
from __future__ import annotations

from dataclasses import replace

from agent.propose import ALLOWED_STOP_METHODS
from common.types import JobSpec


def apply_stop_method(spec: JobSpec) -> JobSpec:
    stop = str(spec.extra.get("stop_method", "steps"))
    if stop not in ALLOWED_STOP_METHODS:
        raise ValueError(f"invalid stop_method {stop!r}")
    extra = dict(spec.extra)
    extra["stop_method"] = stop
    if stop == "budget":
        extra.setdefault("h200_budget_hours", spec.est_h200_hours)
    elif stop == "val_plateau":
        extra.setdefault("val_plateau_patience", 3)
    return replace(spec, extra=extra)