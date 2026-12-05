"""Serving baselines: group-by-adapter and merge-and-swap."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from serve.scheduler import ScheduledBatch, StreamState, batch_key, BatchKey


@dataclass
class BaselineResult:
    name: str
    num_forward_passes: int
    batches: list[ScheduledBatch]


def group_by_adapter(
    streams: list[StreamState],
    key: BatchKey,
) -> BaselineResult:
    """One forward per distinct adapter (batch only streams sharing that adapter)."""
    by_adapter: dict[int, list[StreamState]] = defaultdict(list)
    for st in streams:
        by_adapter[st.pool_slot].append(st)

    batches: list[ScheduledBatch] = []
    for slot, group in sorted(by_adapter.items()):
        import torch

        ordered = sorted(group, key=lambda s: s.stream_id)
        n = len(ordered)
        batches.append(
            ScheduledBatch(
                key=key,
                streams=ordered,
                seg_starts=torch.tensor([0, n], dtype=torch.int64),
                seg_slots=torch.tensor([slot], dtype=torch.int64),
            )
        )
    return BaselineResult(name="group_by_adapter", num_forward_passes=len(batches), batches=batches)


def merge_and_swap(
    streams: list[StreamState],
    key: BatchKey,
    *,
    merge_fn: Callable[[str], object] | None = None,
    current_adapter_id: str | None = None,
) -> BaselineResult:
    """Pre-merge LoRA into base weights; swap merged tensor when adapter changes.

    ``merge_fn`` should return merged weight dict for an adapter path/id.
    """
    if merge_fn is None:
        raise NotImplementedError(
            "merge_and_swap requires merge_fn loading PEFT into base Linear weights; "
            "see guandeh17/Self-Forcing for DiT load path to mirror."
        )

    # Time-ordered unique adapters → one swap + one full batch per contiguous run.
    ordered = sorted(streams, key=lambda s: (s.chunk_index, s.stream_id))
    segments: list[list[StreamState]] = []
    cur_id: str | None = None
    buf: list[StreamState] = []
    for st in ordered:
        if cur_id is None:
            cur_id = st.adapter_id
            buf = [st]
        elif st.adapter_id == cur_id:
            buf.append(st)
        else:
            segments.append(buf)
            cur_id = st.adapter_id
            buf = [st]
    if buf:
        segments.append(buf)

    batches: list[ScheduledBatch] = []
    for seg in segments:
        adapter_id = seg[0].adapter_id
        merge_fn(adapter_id)  # side effect: load merged weights into model
        import torch

        n = len(seg)
        slot = seg[0].pool_slot
        batches.append(
            ScheduledBatch(
                key=key,
                streams=seg,
                seg_starts=torch.tensor([0, n], dtype=torch.int64),
                seg_slots=torch.tensor([slot], dtype=torch.int64),
            )
        )

    return BaselineResult(
        name="merge_and_swap",
        num_forward_passes=len(batches),
        batches=batches,
    )