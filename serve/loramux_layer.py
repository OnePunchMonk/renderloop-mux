"""Mixed per-row LoRA on top of a shared base linear layer."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from serve.lora_context import active_segment_tensors
from serve.pool import AdapterPool


class MixedLoRALinear(nn.Module):
    """One base GEMM for the full batch; segmented LoRA shrink/expand-add per row.

    ``seg_starts`` and ``seg_slots`` describe contiguous row segments that share one
    adapter pool slot. Slot ``-1`` means base weights only (no LoRA).

    Wraps an existing ``nn.Linear`` (base) and an :class:`serve.pool.AdapterPool`.
    LoRA ranks are zero-padded to ``r_max`` for batched bmm.
    """

    def __init__(
        self,
        base: nn.Linear,
        pool: AdapterPool,
        module_name: str,
        r_max: int,
    ) -> None:
        super().__init__()
        self.base = base
        self.pool = pool
        self.module_name = module_name
        self.r_max = r_max
        self.in_features = base.in_features
        self.out_features = base.out_features

    def forward(
        self,
        x: torch.Tensor,
        seg_starts: torch.Tensor | None = None,
        seg_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args:
            x: ``[B, *, in_features]`` or ``[B, in_features]``.
            seg_starts: int64 ``[S+1]``, row boundaries in flattened batch rows.
            seg_slots: int64 ``[S]``, pool slot per segment (-1 = base only).
        """
        orig_shape = x.shape
        if x.dim() == 3:
            b, t, d = x.shape
            x_flat = x.reshape(b * t, d)
            rows_per_batch = t
        elif x.dim() == 2:
            x_flat = x
            rows_per_batch = 1
        else:
            raise ValueError(f"MixedLoRALinear expects 2D or 3D input, got {x.dim()}D")

        batch_rows = x.shape[0] if x.dim() >= 2 else 1
        if seg_starts is None or seg_slots is None:
            seg_starts, seg_slots = active_segment_tensors(
                batch_rows,
                device=x.device,
            )

        y_flat = F.linear(x_flat, self.base.weight, self.base.bias)

        if seg_starts.numel() < 2 or seg_slots.numel() == 0:
            return _restore_shape(y_flat, orig_shape, rows_per_batch)

        for i in range(seg_slots.numel()):
            slot = int(seg_slots[i].item())
            if slot < 0:
                continue
            start = int(seg_starts[i].item()) * rows_per_batch
            end = int(seg_starts[i + 1].item()) * rows_per_batch
            if start >= end:
                continue

            lora_a, lora_b, scale = self.pool.slot_tensors(slot, self.module_name)
            seg_x = x_flat[start:end]
            # PEFT default: A [r, in], B [out, r] -> delta = (x @ A.T) @ B.T * scale
            mid = seg_x @ lora_a.t()
            delta = (mid @ lora_b.t()) * scale
            y_flat[start:end] = y_flat[start:end] + delta.to(dtype=y_flat.dtype)

        return _restore_shape(y_flat, orig_shape, rows_per_batch)


def _restore_shape(
    y_flat: torch.Tensor,
    orig_shape: torch.Size,
    rows_per_batch: int,
) -> torch.Tensor:
    if len(orig_shape) == 3:
        b, t, _ = orig_shape
        return y_flat.reshape(b, t, -1)
    return y_flat