"""Mixed-batch vs solo-LoRA parity on latents and decoded video."""
from __future__ import annotations

import math
from dataclasses import dataclass

from common.types import Score


@dataclass
class ParityReport:
    max_abs_latent_diff: float
    psnr_db: float
    seed: int
    prompt_id: str

    def passes_gate(self, min_psnr: float = 40.0) -> bool:
        return self.psnr_db >= min_psnr


def max_abs_diff(a: object, b: object) -> float:
    import torch

    ta = a if isinstance(a, torch.Tensor) else torch.as_tensor(a)
    tb = b if isinstance(b, torch.Tensor) else torch.as_tensor(b)
    return float((ta.float() - tb.float()).abs().max().item())


def psnr_from_latents(
    mixed: object,
    solo: object,
    *,
    data_range: float | None = None,
) -> float:
    """PSNR between latent tensors (same shape)."""
    import torch

    a = mixed if isinstance(mixed, torch.Tensor) else torch.as_tensor(mixed)
    b = solo if isinstance(solo, torch.Tensor) else torch.as_tensor(b)
    a = a.float()
    b = b.float()
    mse = torch.mean((a - b) ** 2).item()
    if mse <= 0.0:
        return float("inf")
    if data_range is None:
        data_range = float(max(a.max().item() - a.min().item(), b.max().item() - b.min().item(), 1e-6))
    return 10.0 * math.log10((data_range**2) / mse)


def psnr_decoded_uint8(mixed_frames: object, solo_frames: object) -> float:
    """PSNR on decoded uint8 video ``[T,C,H,W]`` or ``[B,T,C,H,W]``."""
    return psnr_from_latents(mixed_frames, solo_frames, data_range=255.0)


def compare_rollout(
    latent_mixed: object,
    latent_solo: object,
    *,
    seed: int,
    prompt_id: str,
    decoded_mixed: object | None = None,
    decoded_solo: object | None = None,
) -> ParityReport:
    mad = max_abs_diff(latent_mixed, latent_solo)
    if decoded_mixed is not None and decoded_solo is not None:
        psnr = psnr_decoded_uint8(decoded_mixed, decoded_solo)
    else:
        psnr = psnr_from_latents(latent_mixed, latent_solo)
    return ParityReport(
        max_abs_latent_diff=mad,
        psnr_db=psnr,
        seed=seed,
        prompt_id=prompt_id,
    )


def parity_scores(run_id: str, reports: list[ParityReport]) -> list[Score]:
    """Memory rows for gating (student val, metric ``parity_psnr``)."""
    return [
        Score(
            run_id=run_id,
            model="student",
            split="val",
            metric="parity_psnr",
            prompt_id=report.prompt_id,
            seed=report.seed,
            value=report.psnr_db,
        )
        for report in reports
    ]


def run_parity_suite(
    mixed_runner: object,
    solo_runner: object,
    prompts: list[str],
    seeds: list[int],
    *,
    run_id: str,
) -> list[Score]:
    """Paired mixed-batch vs solo rollouts at the same seed; emit ``parity_psnr`` scores."""
    reports: list[ParityReport] = []
    for i, prompt in enumerate(prompts):
        for seed in seeds:
            lat_m, dec_m = _call_runner(mixed_runner, prompt, seed)
            lat_s, dec_s = _call_runner(solo_runner, prompt, seed)
            reports.append(
                compare_rollout(
                    lat_m,
                    lat_s,
                    seed=seed,
                    prompt_id=str(i),
                    decoded_mixed=dec_m,
                    decoded_solo=dec_s,
                )
            )
    return parity_scores(run_id, reports)


def _call_runner(runner: object, prompt: str, seed: int) -> tuple[object, object | None]:
    if callable(runner):
        out = runner(prompt, seed)
    elif hasattr(runner, "rollout"):
        out = runner.rollout(prompt, seed)  # type: ignore[union-attr]
    else:
        raise TypeError("parity runner must be callable(prompt, seed) or expose rollout()")
    if isinstance(out, tuple):
        if len(out) == 2:
            return out[0], out[1]
        return out[0], None
    return out, None