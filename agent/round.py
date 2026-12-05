"""Single agent round: retrieve -> propose -> budget -> run -> eval+gate -> write."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Callable, Protocol

from agent.gate import gate
from agent.memory import Memory
from agent.pairing import (
    guard_deltas_from_scores,
    pair_primary_student_scores,
    parity_psnr_from_scores,
    primary_metric_for_spec,
    remap_scores_run_id,
)
from agent.propose import propose_job_spec
from agent.stop_method import apply_stop_method
from common.types import Decision, JobSpec, Lesson, RunRecord, Score

HARD_USD_CAP = 50.0
H200_USD_PER_HOUR = 4.5  # verify Modal list price before live runs


class TrainFn(Protocol):
    def __call__(self, spec: JobSpec, out_dir: str) -> str: ...


class EvalFn(Protocol):
    def __call__(
        self,
        lora_path: str | None,
        model: str,
        prompts: list[str],
        seeds: list[int],
    ) -> list[Score]: ...


class ModalRunner(Protocol):
    def train_and_eval(self, spec: JobSpec, round_index: int) -> tuple[str, list[Score], float]: ...


@dataclass
class RoundBudget:
    spent_usd: float
    cap_usd: float = HARD_USD_CAP

    def can_afford(self, est_hours: float, rate: float = H200_USD_PER_HOUR) -> bool:
        return self.spent_usd + est_hours * rate <= self.cap_usd

    def charge(self, hours: float, rate: float = H200_USD_PER_HOUR) -> float:
        usd = hours * rate
        self.spent_usd += usd
        return usd


def total_spent_usd(memory: Memory) -> float:
    snap = memory.read(round_t=10_000)
    return sum(r.usd for r in snap["runs"])


def _committed_usd(memory: Memory) -> float:
    return memory.total_committed_usd()


def run_round(
    round_index: int,
    memory: Memory,
    *,
    llm_client: object,
    modal_runner: ModalRunner | None = None,
    train_fn: TrainFn | None = None,
    eval_fn: EvalFn | None = None,
    val_prompts: list[str] | None = None,
    val_seeds: list[int] | None = None,
    proposer=propose_job_spec,
    gate_margin: float = 0.03,
    out_dir: str = "/tmp/renderloop_mux/runs",
) -> tuple[RunRecord, Decision]:
    """Execute one round with hard ``$50`` cumulative cap."""
    snapshot = memory.read(round_index)
    spec = apply_stop_method(proposer(llm_client, round_index, snapshot))

    est_usd = spec.est_h200_hours * H200_USD_PER_HOUR
    spent_actual = total_spent_usd(memory)
    if spent_actual + est_usd > HARD_USD_CAP:
        raise RuntimeError(
            f"Budget exceeded: spent_actual={spent_actual:.2f}, "
            f"est_add={est_usd:.2f}, cap={HARD_USD_CAP}"
        )

    run_id = f"r{round_index}-{uuid.uuid4().hex[:8]}"
    reserved_usd = est_usd
    memory.reserve_budget(run_id, reserved_usd, created_round=round_index)
    h200_hours = spec.est_h200_hours

    try:
        if modal_runner is not None:
            lora_path, scores, h200_hours = modal_runner.train_and_eval(spec, round_index)
        else:
            if train_fn is None or eval_fn is None:
                raise NotImplementedError(
                    "Provide modal_runner or local train_fn/eval_fn (train/*, eval/*)."
                )
            lora_path = train_fn(spec, out_dir)
            prompts = val_prompts or []
            seeds = val_seeds or [0, 1]
            scores = []
            try:
                from modal._dispatch import evaluate_lora as dispatch_evaluate

                probe_dir = f"{out_dir}/{run_id}"
                scores.extend(
                    dispatch_evaluate(
                        lora_path, "teacher", prompts, seeds, lora_kind=spec.lora, persist_dir=probe_dir
                    )
                )
                scores.extend(
                    dispatch_evaluate(
                        lora_path, "student", prompts, seeds, lora_kind=spec.lora, persist_dir=probe_dir
                    )
                )
                scores.extend(
                    dispatch_evaluate(
                        None, "student", prompts, seeds, lora_kind=spec.lora, persist_dir=probe_dir
                    )
                )
            except ImportError:
                scores.extend(eval_fn(lora_path, "teacher", prompts, seeds))
                scores.extend(eval_fn(lora_path, "student", prompts, seeds))
                scores.extend(eval_fn(None, "student", prompts, seeds))
    finally:
        memory.release_budget_reservation(run_id)

    actual_usd = h200_hours * H200_USD_PER_HOUR
    usd = actual_usd
    record = RunRecord(
        run_id=run_id,
        round=round_index,
        spec=spec,
        lora_path=lora_path,
        h200_hours=h200_hours,
        usd=usd,
    )
    memory.add_run(record, created_round=round_index)
    if total_spent_usd(memory) > HARD_USD_CAP:
        raise RuntimeError(
            f"Actual cost exceeded cap after recording run: spent={total_spent_usd(memory):.2f}, "
            f"cap={HARD_USD_CAP:.2f}"
        )
    memory.add_scores(
        remap_scores_run_id(scores, run_id, lora_path),
        created_round=round_index,
    )

    decision = _eval_and_gate(
        run_id,
        spec,
        scores,
        lora_path=lora_path,
        gate_margin=gate_margin,
    )
    memory.add_decision(decision, created_round=round_index)

    lesson = Lesson(
        text=_lesson_text(spec, decision),
        evidence_run_ids=[run_id],
        confidence=0.7 if decision.promoted else 0.4,
        created_round=round_index,
    )
    memory.add_lesson(lesson)
    return record, decision


def _eval_and_gate(
    run_id: str,
    spec: JobSpec,
    scores: list[Score],
    *,
    lora_path: str | None,
    gate_margin: float,
) -> Decision:
    primary = primary_metric_for_spec(spec)
    val_lora, val_base = pair_primary_student_scores(
        scores, lora_path=lora_path, primary_metric=primary
    )
    if not val_lora or len(val_lora) != len(val_base):
        return gate(
            [],
            [],
            {},
            parity_psnr=None,
            margin=gate_margin,
            run_id=run_id,
        )

    guard_deltas = guard_deltas_from_scores(scores, lora_path=lora_path)
    parity_psnr = parity_psnr_from_scores(scores, lora_path=lora_path, run_id=run_id)
    return gate(
        val_lora,
        val_base,
        guard_deltas,
        parity_psnr,
        margin=gate_margin,
        run_id=run_id,
    )


def _lesson_text(spec: JobSpec, decision: Decision) -> str:
    return (
        f"Trained {spec.lora} via {spec.method} rank={spec.rank} steps={spec.steps} "
        f"lr={spec.lr} slice={spec.data_slice}: "
        f"{'promoted' if decision.promoted else 'rejected'} ({decision.reason}), "
        f"gain={decision.gain:.4f}, ci=({decision.ci_lo:.4f},{decision.ci_hi:.4f})."
    )


def run_three_rounds(
    memory: Memory,
    llm_client: object,
    runner: ModalRunner | None = None,
    **kwargs: object,
) -> list[tuple[RunRecord, Decision]]:
    results = []
    for r in (1, 2, 3):
        spent = total_spent_usd(memory)
        if spent >= HARD_USD_CAP:
            raise RuntimeError(
                f"Budget cap reached before round {r}: spent={spent:.2f}, cap={HARD_USD_CAP:.2f}"
            )
        results.append(run_round(r, memory, llm_client=llm_client, modal_runner=runner, **kwargs))
    return results