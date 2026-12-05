"""Thread/async-safe segment context for :class:`MixedLoRALinear` (set by schedulers)."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

import torch

_seg_starts_var: ContextVar[torch.Tensor | None] = ContextVar("lora_seg_starts", default=None)
_seg_slots_var: ContextVar[torch.Tensor | None] = ContextVar("lora_seg_slots", default=None)


def active_segment_tensors(
    batch_rows: int,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(seg_starts, seg_slots)`` from context or base-only defaults for ``batch_rows``."""
    starts = _seg_starts_var.get()
    slots = _seg_slots_var.get()
    dev = device or torch.device("cpu")
    if starts is not None and slots is not None:
        return starts.to(device=dev), slots.to(device=dev)
    return (
        torch.tensor([0, batch_rows], dtype=torch.int64, device=dev),
        torch.tensor([], dtype=torch.int64, device=dev),
    )


@contextmanager
def lora_segment_context(
    seg_starts: torch.Tensor,
    seg_slots: torch.Tensor,
) -> Iterator[None]:
    t0 = _seg_starts_var.set(seg_starts)
    t1 = _seg_slots_var.set(seg_slots)
    try:
        yield
    finally:
        _seg_starts_var.reset(t0)
        _seg_slots_var.reset(t1)