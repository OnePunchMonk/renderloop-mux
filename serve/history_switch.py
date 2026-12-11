#!/usr/bin/env python3
"""Mid-rollout history / KV-cache staleness policies (Claim C3, second half).

On the ~25% of streams that switch adapter mid-rollout, the KV/history built under the old
adapter is stale. Three policies:
  A. keep_stale        - do nothing (0x extra cost)
  B. one_pass_recompute- re-run ONE forward pass over the clean cached latents with the new
                         adapter (~0.25x chunk cost; NOT 4 denoising steps, v2 fix over v1)
  C. hard_reset        - drop history entirely (Flash-style reset, 0x cost)
Measured: post-switch task accuracy AND boundary continuity (SSIM/PSNR at the switch chunk).
"""
import enum
from dataclasses import dataclass

import torch


class SwitchPolicy(enum.Enum):
    KEEP_STALE = "keep_stale"
    ONE_PASS_RECOMPUTE = "one_pass_recompute"
    HARD_RESET = "hard_reset"


@dataclass
class SwitchResult:
    policy: str
    extra_cost_factor: float      # relative to one chunk
    history_len: int


def apply_switch(policy: SwitchPolicy, stream, model, new_adapter_id: str) -> SwitchResult:
    if policy is SwitchPolicy.KEEP_STALE:
        return SwitchResult(policy.value, 0.0, len(stream.history))
    if policy is SwitchPolicy.HARD_RESET:
        stream.history = []
        stream.adapter_id = new_adapter_id
        return SwitchResult(policy.value, 0.0, 0)
    if policy is SwitchPolicy.ONE_PASS_RECOMPUTE:
        # single forward pass over the clean cached latents with the new adapter active
        with torch.no_grad():
            for latent in stream.history:
                model.recompute_kv(latent, adapter_id=new_adapter_id)
        stream.adapter_id = new_adapter_id
        return SwitchResult(policy.value, 0.25, len(stream.history))  # ~0.25x one chunk
    raise ValueError(policy)


def boundary_continuity(prev_chunk: torch.Tensor, post_chunk: torch.Tensor) -> dict:
    """SSIM/PSNR at the switch boundary between the last pre-switch and first post-switch chunk."""
    import torch.nn.functional as F
    a, b = prev_chunk.float(), post_chunk.float()
    mse = ((a - b) ** 2).mean().item()
    psnr = float("inf") if mse == 0 else 10 * float(torch.log10(torch.tensor(1.0 / mse)))
    # lightweight SSIM on downsampled frames
    a8 = F.avg_pool2d(a.mean(1, keepdim=True), 8)
    b8 = F.avg_pool2d(b.mean(1, keepdim=True), 8)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = a8.mean(), b8.mean()
    ssim = ((2 * mu_a * mu_b + c1) * (2 * (a8 * b8).mean() - 2 * mu_a * mu_b - mu_b * mu_b + c2)) / \
           ((mu_a ** 2 + mu_b ** 2 + c1) * ((a8 - mu_a).pow(2).mean() + (b8 - mu_b).pow(2).mean() + c2))
    return {"boundary_psnr_db": psnr, "boundary_ssim": float(ssim)}
