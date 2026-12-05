"""Shared record types. See SPEC.md and INTERFACES.md."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

Method = Literal["sft", "dpo", "grpo"]
LoraName = Literal["env", "action", "camera"]


@dataclass
class JobSpec:
    lora: LoraName
    method: Method
    rank: int = 16
    lr: float = 1e-4
    steps: int = 1000
    data_slice: str = "all"
    est_h200_hours: float = 1.0
    extra: dict = field(default_factory=dict)


@dataclass
class RunRecord:
    run_id: str
    round: int
    spec: JobSpec
    lora_path: str | None
    h200_hours: float
    usd: float


@dataclass
class Score:
    run_id: str
    model: Literal["teacher", "student"]
    split: Literal["val", "test"]
    metric: str
    prompt_id: str
    seed: int
    value: float


@dataclass
class Decision:
    run_id: str
    promoted: bool
    reason: str
    gain: float
    ci_lo: float
    ci_hi: float
    parity_psnr: float | None = None


@dataclass
class Lesson:
    text: str
    evidence_run_ids: list[str]
    confidence: float
    created_round: int


@dataclass
class ClipBatch:
    prompts: list[str]
    seeds: list[int]
    frames: object  # torch.Tensor [B, T, C, H, W], uint8
