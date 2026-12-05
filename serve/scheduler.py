"""Stream scheduler: batch by shape key, sort by adapter into segments."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch

AdapterLabel = Literal["env", "action", "camera", "base"]

KV_STALENESS_POLICY = Literal["keep", "recompute"]


class StalenessPolicy(str, Enum):
    KEEP = "keep"
    RECOMPUTE = "recompute"


@dataclass
class StreamState:
    stream_id: int
    chunk_index: int
    adapter: AdapterLabel
    adapter_id: str
    pool_slot: int
    prompt: str
    seed: int
    switched: bool = False
    switch_at_chunk: int | None = None
    pending_adapter: AdapterLabel | None = None
    pending_adapter_id: str | None = None
    pending_pool_slot: int | None = None


@dataclass
class BatchKey:
    res: tuple[int, int]
    chunk_len: int
    steps: int

    def as_tuple(self) -> tuple[tuple[int, int], int, int]:
        return (self.res, self.chunk_len, self.steps)


@dataclass
class ScheduledBatch:
    key: BatchKey
    streams: list[StreamState]
    seg_starts: torch.Tensor
    seg_slots: torch.Tensor
    staleness: StalenessPolicy = StalenessPolicy.KEEP


def batch_key(res: tuple[int, int], chunk_len: int, steps: int) -> BatchKey:
    return BatchKey(res=res, chunk_len=chunk_len, steps=steps)


def schedule_mixed_batch(
    candidates: list[StreamState],
    key: BatchKey,
    *,
    staleness: KV_STALENESS_POLICY = "keep",
) -> ScheduledBatch:
    """Group streams sharing ``key``; sort by ``pool_slot`` for segmented LoRA."""
    same = list(candidates)
    if not same:
        raise ValueError("schedule_mixed_batch: empty candidate list")

    ordered = sorted(same, key=lambda s: (s.pool_slot, s.stream_id))
    seg_starts: list[int] = [0]
    seg_slots: list[int] = []
    prev_slot: int | None = None

    for i, st in enumerate(ordered):
        slot = st.pool_slot
        if prev_slot is None or slot != prev_slot:
            if prev_slot is not None:
                seg_starts.append(i)
            seg_slots.append(slot)
            prev_slot = slot
    seg_starts.append(len(ordered))

    if len(seg_slots) + 1 != len(seg_starts):
        seg_slots = [ordered[0].pool_slot]
        seg_starts = list(range(0, len(ordered) + 1))

    policy = StalenessPolicy(staleness)

    return ScheduledBatch(
        key=key,
        streams=ordered,
        seg_starts=torch.tensor(seg_starts, dtype=torch.int64),
        seg_slots=torch.tensor(seg_slots, dtype=torch.int64),
        staleness=policy,
    )


def apply_mid_rollout_switch(
    streams: list[StreamState],
    switch_fraction: float = 0.25,
    *,
    chunk_at_switch: int | None = None,
    new_adapter: AdapterLabel | None = None,
    new_adapter_id: str | None = None,
    new_pool_slot: int | None = None,
    rng: object | None = None,
) -> list[StreamState]:
    """Mark ~``switch_fraction`` of streams for a one-time mid-rollout adapter change."""
    import random

    n_switch = max(1, int(len(streams) * switch_fraction)) if streams else 0
    chooser = rng if isinstance(rng, random.Random) else random
    chosen = set(chooser.sample(range(len(streams)), min(n_switch, len(streams))))
    out: list[StreamState] = []
    for i, st in enumerate(streams):
        if i in chosen and st.switch_at_chunk is None:
            out.append(
                StreamState(
                    stream_id=st.stream_id,
                    chunk_index=st.chunk_index,
                    adapter=st.adapter,
                    adapter_id=st.adapter_id,
                    pool_slot=st.pool_slot,
                    prompt=st.prompt,
                    seed=st.seed,
                    switch_at_chunk=chunk_at_switch,
                    pending_adapter=new_adapter,
                    pending_adapter_id=new_adapter_id,
                    pending_pool_slot=new_pool_slot,
                )
            )
        else:
            out.append(st)
    return out


def apply_pending_stream_switches(streams: list[StreamState], chunk: int) -> list[StreamState]:
    """Apply deferred adapter swaps when ``chunk`` reaches ``switch_at_chunk``."""
    out: list[StreamState] = []
    for st in streams:
        if (
            st.switch_at_chunk is not None
            and chunk == st.switch_at_chunk
            and st.pending_adapter is not None
        ):
            out.append(
                StreamState(
                    stream_id=st.stream_id,
                    chunk_index=chunk,
                    adapter=st.pending_adapter,
                    adapter_id=st.pending_adapter_id or st.adapter_id,
                    pool_slot=(
                        st.pending_pool_slot if st.pending_pool_slot is not None else st.pool_slot
                    ),
                    prompt=st.prompt,
                    seed=st.seed,
                    switched=True,
                )
            )
        else:
            out.append(st)
    return out


def run_chunk_step(
    scheduled: ScheduledBatch,
    runtime: object,
    pool: object | None = None,
    *,
    steps: int | None = None,
    chunk_frames: int | None = None,
) -> None:
    """Per-row KV AR chunk forward via :func:`serve.student.forward_chunk_batch`."""
    from serve.student import forward_chunk_batch

    key = scheduled.key
    forward_chunk_batch(
        runtime,
        scheduled,
        pool,
        steps=steps if steps is not None else key.steps,
        chunk_frames=chunk_frames if chunk_frames is not None else key.chunk_len,
    )