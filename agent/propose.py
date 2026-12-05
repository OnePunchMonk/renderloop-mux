"""LLM proposer: JSON JobSpec with schema validation."""
from __future__ import annotations

import json
from typing import Any, Protocol

from common.types import JobSpec, Lesson, LoraName, Method
from train._data_slice import ALLOWED_DATA_SLICES, normalize_data_slice

ALLOWED_LORAS: tuple[LoraName, ...] = ("env", "action", "camera")
ALLOWED_METHODS: dict[LoraName, Method] = {
    "env": "sft",
    "action": "dpo",
    "camera": "grpo",
}
ALLOWED_RANKS = (8, 16, 32)
ALLOWED_STOP_METHODS = ("steps", "val_plateau", "budget")


class ChatClient(Protocol):
    def chat_completions_create(self, **kwargs: Any) -> Any: ...


JOB_SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["lora", "method", "rank", "lr", "steps", "data_slice", "est_h200_hours"],
    "properties": {
        "lora": {"type": "string", "enum": list(ALLOWED_LORAS)},
        "method": {"type": "string", "enum": ["sft", "dpo", "grpo"]},
        "rank": {"type": "integer", "enum": list(ALLOWED_RANKS)},
        "lr": {"type": "number", "minimum": 1e-7, "maximum": 1e-2},
        "steps": {"type": "integer", "minimum": 50, "maximum": 5000},
        "data_slice": {"type": "string", "enum": sorted(x for x in ALLOWED_DATA_SLICES if x != "")},
        "est_h200_hours": {"type": "number", "minimum": 0.05, "maximum": 4.0},
        "stop_method": {"type": "string", "enum": list(ALLOWED_STOP_METHODS)},
    },
    "additionalProperties": True,
}


def validate_job_dict(data: dict[str, Any]) -> JobSpec:
    _validate_against_schema(data)
    lora = _require_str(data, "lora")
    method = _require_str(data, "method")
    if lora not in ALLOWED_LORAS:
        raise ValueError("invalid lora")
    if ALLOWED_METHODS.get(lora) != method:
        raise ValueError(f"method {method} incompatible with lora {lora}")
    rank = _require_int(data, "rank")
    if rank not in ALLOWED_RANKS:
        raise ValueError(f"rank must be one of {ALLOWED_RANKS}")
    lr = _require_number(data, "lr")
    steps = _require_int(data, "steps")
    est_h200_hours = _require_number(data, "est_h200_hours")
    data_slice = normalize_data_slice(_require_str(data, "data_slice"))
    extra = {k: v for k, v in data.items() if k not in JobSpec.__dataclass_fields__}
    stop = extra.get("stop_method", "steps")
    if stop is not None and not isinstance(stop, str):
        raise ValueError("stop_method must be a string")
    stop = stop if isinstance(stop, str) else "steps"
    if stop not in ALLOWED_STOP_METHODS:
        raise ValueError(f"invalid stop_method {stop}")
    extra["stop_method"] = stop
    return JobSpec(
        lora=lora,  # type: ignore[arg-type]
        method=method,  # type: ignore[arg-type]
        rank=rank,
        lr=lr,
        steps=steps,
        data_slice=data_slice,
        est_h200_hours=est_h200_hours,
        extra=extra,
    )


def _require_str(data: dict[str, Any], key: str) -> str:
    val = data[key]
    if not isinstance(val, str):
        raise ValueError(f"{key} must be a JSON string, got {type(val).__name__}")
    return val


def _require_int(data: dict[str, Any], key: str) -> int:
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{key} must be a JSON integer, got {type(val).__name__}")
    return val


def _require_number(data: dict[str, Any], key: str) -> float:
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{key} must be a JSON number, got {type(val).__name__}")
    return float(val)


def _validate_against_schema(data: dict[str, Any]) -> None:
    for key in JOB_SPEC_SCHEMA["required"]:
        if key not in data:
            raise ValueError(f"missing required field {key}")
    _require_str(data, "lora")
    _require_str(data, "method")
    if data["lora"] not in ALLOWED_LORAS:
        raise ValueError("invalid lora")
    if data["method"] not in JOB_SPEC_SCHEMA["properties"]["method"]["enum"]:
        raise ValueError("invalid method")
    props = JOB_SPEC_SCHEMA["properties"]
    rank = _require_int(data, "rank")
    if rank not in props["rank"]["enum"]:
        raise ValueError(f"rank must be one of {props['rank']['enum']}")
    lr = _require_number(data, "lr")
    if lr < props["lr"]["minimum"] or lr > props["lr"]["maximum"]:
        raise ValueError(f"lr {lr} outside [{props['lr']['minimum']}, {props['lr']['maximum']}]")
    steps = _require_int(data, "steps")
    if steps < props["steps"]["minimum"] or steps > props["steps"]["maximum"]:
        raise ValueError(f"steps {steps} outside [{props['steps']['minimum']}, {props['steps']['maximum']}]")
    est = _require_number(data, "est_h200_hours")
    if est < props["est_h200_hours"]["minimum"] or est > props["est_h200_hours"]["maximum"]:
        raise ValueError(
            f"est_h200_hours {est} outside "
            f"[{props['est_h200_hours']['minimum']}, {props['est_h200_hours']['maximum']}]"
        )
    ds = _require_str(data, "data_slice")
    try:
        normalize_data_slice(ds)
    except ValueError as e:
        raise ValueError(str(e)) from e
    if "stop_method" in data:
        sm = data["stop_method"]
        if not isinstance(sm, str):
            raise ValueError("stop_method must be a JSON string")
        if sm not in ALLOWED_STOP_METHODS:
            raise ValueError(f"invalid stop_method {sm}")


def build_proposer_messages(
    round_index: int,
    snapshot: dict[str, Any],
    *,
    system_prompt: str | None = None,
    k_lessons: int = 5,
) -> list[dict[str, str]]:
    lessons: list[Lesson] = snapshot.get("lessons", [])[-k_lessons:]
    lesson_text = "\n".join(f"- {l.text} (runs={l.evidence_run_ids})" for l in lessons)
    sys = system_prompt or (
        "You are a training scheduler for Wan2.1 LoRAs. "
        "Output a single JSON object matching the JobSpec action space. "
        f"Loras: {ALLOWED_LORAS}. Ranks: {ALLOWED_RANKS}. "
        "Methods fixed per lora: env=sft, action=dpo, camera=grpo."
    )
    user = (
        f"Round {round_index}. Prior val scores and lessons:\n{lesson_text}\n"
        f"Runs count: {len(snapshot.get('runs', []))}. Propose next job JSON only."
    )
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def propose_job_spec(
    client: ChatClient,
    round_index: int,
    snapshot: dict[str, Any],
    *,
    model: str = "gpt-4o-mini",
    system_prompt: str | None = None,
    k_lessons: int = 5,
    temperature: float = 0.2,
) -> JobSpec:
    messages = build_proposer_messages(
        round_index, snapshot, system_prompt=system_prompt, k_lessons=k_lessons
    )
    resp = client.chat_completions_create(
        model=model,
        messages=messages,
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    content = _extract_message_content(resp)
    data = json.loads(content)
    return validate_job_dict(data)


def _extract_message_content(resp: Any) -> str:
    if isinstance(resp, dict):
        return resp["choices"][0]["message"]["content"]
    choices = resp.choices
    return choices[0].message.content