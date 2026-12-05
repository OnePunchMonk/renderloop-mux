"""Pair LoRA vs base ``Score`` rows for gating and replay."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from common.types import JobSpec, Score

GUARD_DIMS = (
    "subject_consistency",
    "motion_smoothness",
    "imaging_quality",
    "aesthetic_quality",
)

PRIMARY_METRIC: dict[str, str] = {
    "env": "style",
    "action": "action",
    "camera": "camera",
}

def is_base_score(score: Score) -> bool:
    return score.run_id.endswith(":base")


def score_pair_key(score: Score) -> tuple[str, str, int]:
    return (score.metric, score.prompt_id, score.seed)


def pair_primary_student_scores(
    scores: list[Score],
    *,
    lora_path: str | None,
    primary_metric: str,
) -> tuple[list[float], list[float]]:
    """Aligned student val values for the primary metric (LoRA path vs base run_id)."""
    if not lora_path:
        return [], []

    base_map: dict[tuple[str, str, int], float] = {}
    for s in scores:
        if s.split != "val" or s.model != "student" or not is_base_score(s):
            continue
        if s.metric != primary_metric:
            continue
        base_map[score_pair_key(s)] = s.value

    per_prompt_lora: dict[str, list[float]] = defaultdict(list)
    per_prompt_base: dict[str, list[float]] = defaultdict(list)
    for s in scores:
        if s.split != "val" or s.model != "student" or s.run_id != lora_path:
            continue
        if s.metric != primary_metric:
            continue
        key = score_pair_key(s)
        if key not in base_map:
            continue
        per_prompt_lora[s.prompt_id].append(s.value)
        per_prompt_base[s.prompt_id].append(base_map[key])

    lora_vals: list[float] = []
    base_vals: list[float] = []
    for prompt_id in sorted(per_prompt_lora.keys()):
        lvs = per_prompt_lora[prompt_id]
        bvs = per_prompt_base[prompt_id]
        if not lvs or not bvs:
            continue
        lora_vals.append(sum(lvs) / len(lvs))
        base_vals.append(sum(bvs) / len(bvs))
    return lora_vals, base_vals


def guard_deltas_from_scores(
    scores: list[Score],
    *,
    lora_path: str | None,
) -> dict[str, float]:
    """Max relative drop per guard dim: (base - lora) / base on student val pairs."""
    if not lora_path:
        return {}

    base_map: dict[tuple[str, str, int], float] = {}
    for s in scores:
        if s.split != "val" or s.model != "student" or not is_base_score(s):
            continue
        if s.metric not in GUARD_DIMS:
            continue
        base_map[score_pair_key(s)] = s.value

    per_dim: dict[str, list[float]] = {d: [] for d in GUARD_DIMS}
    for s in scores:
        if s.split != "val" or s.model != "student" or s.run_id != lora_path:
            continue
        if s.metric not in GUARD_DIMS:
            continue
        key = score_pair_key(s)
        base_v = base_map.get(key)
        if base_v is None or base_v <= 0:
            continue
        per_dim[s.metric].append((base_v - s.value) / base_v)

    out: dict[str, float] = {}
    for dim in GUARD_DIMS:
        vals = per_dim[dim]
        if not vals:
            # Fail closed: missing paired guard scores must not look like 0% drop.
            out[dim] = float("inf")
        else:
            out[dim] = max(vals)
    return out


def parity_psnr_from_scores(
    scores: list[Score],
    *,
    lora_path: str | None,
    run_id: str | None = None,
) -> float | None:
    allowed: set[str] = set()
    if lora_path:
        allowed.add(lora_path)
    if run_id:
        allowed.add(run_id)
    vals: list[float] = []
    for s in scores:
        if s.metric != "parity_psnr" or s.split != "val" or s.model != "student":
            continue
        if allowed and s.run_id not in allowed:
            continue
        vals.append(s.value)
    if not vals:
        return None
    return sum(vals) / len(vals)


def primary_metric_for_spec(spec: JobSpec) -> str:
    return PRIMARY_METRIC[spec.lora]


def remap_scores_run_id(scores: list[Score], agent_run_id: str, lora_path: str) -> list[Score]:
    """Map eval ``run_id`` (LoRA path) to agent ``run_id`` for memory FK + replay."""
    out: list[Score] = []
    for s in scores:
        if s.run_id == lora_path:
            out.append(replace(s, run_id=agent_run_id))
        else:
            out.append(s)
    return out


def paired_mean_gain(
    scores: list[Score],
    agent_run_id: str,
    primary_metric: str,
) -> float:
    """Mean paired LoRA−base gain for one agent run (student val, primary metric only)."""
    lora_rows = [
        s
        for s in scores
        if s.run_id == agent_run_id and s.split == "val" and s.model == "student" and s.metric == primary_metric
    ]
    if not lora_rows:
        return 0.0

    base_map = {
        score_pair_key(s): s.value
        for s in scores
        if s.split == "val" and s.model == "student" and is_base_score(s) and s.metric == primary_metric
    }
    diffs: list[float] = []
    for s in lora_rows:
        b = base_map.get(score_pair_key(s))
        if b is not None:
            diffs.append(s.value - b)
    if not diffs:
        return 0.0
    return sum(diffs) / len(diffs)