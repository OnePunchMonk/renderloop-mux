"""Offline replay: best val gain per GPU-hour within budget ordering."""
from __future__ import annotations

from agent.evolve import Genome
from agent.memory import Memory
from agent.pairing import paired_mean_gain, primary_metric_for_spec
from agent.round import HARD_USD_CAP


def replay_score(
    memory: Memory,
    genome: Genome,
    *,
    rounds: tuple[int, ...] = (1, 2, 3),
) -> float:
    """Score = max val gain / GPU-hour among runs in ``rounds``, budget-feasible order.

    Replay only re-orders existing runs; does not simulate new training.
    """
    snap = memory.read(max(rounds) + 1)
    runs = [r for r in snap["runs"] if r.round in rounds]
    scores = [s for s in snap["scores"] if s.split == "val"]
    if not runs:
        return 0.0

    runs_sorted = _order_runs(runs, genome)
    spent = 0.0
    best_ratio = 0.0

    for run in runs_sorted:
        if spent + run.usd > HARD_USD_CAP:
            continue
        spent += run.usd
        gain = paired_mean_gain(scores, run.run_id, primary_metric_for_spec(run.spec))
        hours = max(run.h200_hours, 1e-6)
        if gain / hours > best_ratio:
            best_ratio = gain / hours
    return best_ratio


def _order_runs(runs: list, genome: Genome) -> list:
    """Explore/exploit ordering using genome knobs (deterministic sort)."""
    explore = genome.explore_rate

    def key(run):
        priority_lora = {"env": 0, "action": 1, "camera": 2}.get(run.spec.lora, 9)
        return (-explore * run.spec.rank, priority_lora, run.h200_hours)

    return sorted(runs, key=key)

