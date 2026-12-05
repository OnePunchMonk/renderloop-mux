"""Paired bootstrap over prompts (INTERFACES.md).

    def paired_bootstrap(lora, base, n=10000, alpha=0.05) -> (mean diff, lo, hi)
"""
from __future__ import annotations

import numpy as np


def paired_bootstrap(lora: list[float], base: list[float], n: int = 10000,
                     alpha: float = 0.05) -> tuple[float, float, float]:
    """95% (1-alpha) percentile CI of the paired mean difference lora - base.

    Resamples prompts with replacement (paired), n resamples, fixed seed for
    reproducibility. Returns (mean diff, CI lo, CI hi).
    """
    lora_a = np.asarray(lora, dtype=np.float64)
    base_a = np.asarray(base, dtype=np.float64)
    if lora_a.shape != base_a.shape or lora_a.size == 0:
        raise ValueError("lora and base must be non-empty and the same length")
    diffs = lora_a - base_a
    rng = np.random.default_rng(0)
    idx = rng.integers(0, diffs.size, size=(n, diffs.size))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(diffs.mean()), float(lo), float(hi)
