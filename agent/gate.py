"""Promotion gate per SPEC.md."""
from __future__ import annotations

from common.types import Decision

GUARD_MAX_DROP = 0.02
MIN_PARITY_PSNR = 40.0
DEFAULT_MARGIN = 0.03


def gate(
    scores_lora: list[float],
    scores_base: list[float],
    guard_deltas: dict[str, float],
    parity_psnr: float | None,
    margin: float = DEFAULT_MARGIN,
    *,
    run_id: str = "",
) -> Decision:
    """Promote when CI_lo > 0, gain >= margin, guards ok, parity PSNR ok.

    Caller should pass paired per-prompt aggregates; bootstrap CI may be computed
    upstream via ``eval.bootstrap.paired_bootstrap``.
    """
    if len(scores_lora) != len(scores_base) or not scores_lora:
        return Decision(
            run_id=run_id,
            promoted=False,
            reason="insufficient_paired_scores",
            gain=0.0,
            ci_lo=0.0,
            ci_hi=0.0,
            parity_psnr=parity_psnr,
        )

    diffs = [l - b for l, b in zip(scores_lora, scores_base)]
    gain = sum(diffs) / len(diffs)
    try:
        from eval.bootstrap import paired_bootstrap

        mean_diff, ci_lo, ci_hi = paired_bootstrap(scores_lora, scores_base)
        gain = mean_diff
    except ImportError:
        _, ci_lo, ci_hi = _simple_ci(diffs)

    if parity_psnr is None:
        return Decision(
            run_id=run_id,
            promoted=False,
            reason="missing_parity_psnr",
            gain=gain,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            parity_psnr=None,
        )

    from agent.pairing import GUARD_DIMS

    for dim in GUARD_DIMS:
        if dim not in guard_deltas:
            return Decision(
                run_id=run_id,
                promoted=False,
                reason=f"guard_missing:{dim}",
                gain=gain,
                ci_lo=ci_lo,
                ci_hi=ci_hi,
                parity_psnr=parity_psnr,
            )

    for dim, delta in guard_deltas.items():
        if delta >= GUARD_MAX_DROP:
            return Decision(
                run_id=run_id,
                promoted=False,
                reason=f"guard_regress:{dim}:{delta:.4f}",
                gain=gain,
                ci_lo=ci_lo,
                ci_hi=ci_hi,
                parity_psnr=parity_psnr,
            )

    if parity_psnr is not None and parity_psnr < MIN_PARITY_PSNR:
        return Decision(
            run_id=run_id,
            promoted=False,
            reason=f"parity_psnr:{parity_psnr:.2f}<{MIN_PARITY_PSNR}",
            gain=gain,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            parity_psnr=parity_psnr,
        )

    if ci_lo <= 0 or gain < margin:
        return Decision(
            run_id=run_id,
            promoted=False,
            reason=f"gain_ci:gain={gain:.4f},ci_lo={ci_lo:.4f},margin={margin}",
            gain=gain,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            parity_psnr=parity_psnr,
        )

    return Decision(
        run_id=run_id,
        promoted=True,
        reason="pass",
        gain=gain,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        parity_psnr=parity_psnr,
    )


def _simple_ci(diffs: list[float]) -> tuple[float, float, float]:
    import statistics

    mean = statistics.mean(diffs)
    if len(diffs) < 2:
        return mean, mean, mean
    stdev = statistics.stdev(diffs)
    half = 1.96 * stdev / (len(diffs) ** 0.5)
    return mean, mean - half, mean + half