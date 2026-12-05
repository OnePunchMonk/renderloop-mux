"""Harness evolution: genome mutations over agent hyperparameters."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

MUTATION_NAMES = ("prompt", "k_lessons", "gate_margin", "budget_split")


@dataclass
class Genome:
    proposer_prompt: str = (
        "Propose one JSON JobSpec maximizing expected val gain per GPU-hour under budget."
    )
    k_lessons: int = 5
    gate_margin: float = 0.03
    budget_split: tuple[float, float, float] = (0.35, 0.35, 0.30)
    explore_rate: float = 0.15
    extra: dict[str, Any] = field(default_factory=dict)


class MutatorClient(Protocol):
    def complete(self, prompt: str) -> str: ...


def mutate_genome(genome: Genome, client: MutatorClient | None, mutation: str) -> Genome:
    """One of four LLM-guided mutations (plus deterministic fallback)."""
    if mutation not in MUTATION_NAMES:
        raise ValueError(f"mutation must be one of {MUTATION_NAMES}")
    g = copy.deepcopy(genome)
    if client is None:
        return _mutate_deterministic(g, mutation)
    prompt = _mutation_prompt(g, mutation)
    text = client.complete(prompt)
    data = _parse_mutation_json(text)
    return _apply_mutation(g, mutation, data)


def _mutate_deterministic(g: Genome, mutation: str) -> Genome:
    if mutation == "prompt":
        g.proposer_prompt += " Prefer smaller data_slice when val gain stagnates."
    elif mutation == "k_lessons":
        g.k_lessons = min(20, g.k_lessons + 2)
    elif mutation == "gate_margin":
        g.gate_margin = min(0.08, g.gate_margin + 0.005)
    elif mutation == "budget_split":
        a, b, c = g.budget_split
        g.budget_split = (a + 0.05, b, c - 0.05)
    elif mutation == "explore_rate":
        g.explore_rate = min(0.4, g.explore_rate + 0.05)
    return g


def _mutation_prompt(g: Genome, mutation: str) -> str:
    return (
        f"Mutate agent genome field {mutation}. Current genome JSON:\n"
        f"{json.dumps(g.__dict__, default=str)}\n"
        "Return JSON with only the updated field(s)."
    )


def _parse_mutation_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    return json.loads(text[start : end + 1])


def _apply_mutation(g: Genome, mutation: str, data: dict[str, Any]) -> Genome:
    for key, val in data.items():
        if hasattr(g, key):
            setattr(g, key, val)
    return g


def walk_forward_evolve(
    memory_path: str,
    train_rounds: tuple[int, ...] = (1, 2),
    test_round: int = 3,
    *,
    mutator: MutatorClient | None = None,
) -> dict[str, Any]:
    """Evolve on ``train_rounds``; evaluate replay score on ``test_round``."""
    from agent.memory import Memory
    from agent.replay import replay_score

    mem = Memory(memory_path)
    try:
        baseline = Genome()
        candidates = [baseline]
        for m in MUTATION_NAMES:
            candidates.append(mutate_genome(baseline, mutator, m))

        scored = [(replay_score(mem, g, rounds=train_rounds), g) for g in candidates]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_genome = scored[0]
        test_score = replay_score(mem, best_genome, rounds=(test_round,))
        return {
            "best_genome": best_genome.__dict__,
            "train_score": best_score,
            "test_score": test_score,
            "candidates": len(candidates),
        }
    finally:
        mem.close()