"""GPU adapter pool with LRU eviction and PEFT safetensor loads."""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


def adapter_id_from_path(path: str | Path) -> str:
    """Stable pool key: sha256 hex of file bytes."""
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


@dataclass
class _SlotPayload:
    adapter_id: str
    a_tensors: dict[str, torch.Tensor]
    b_tensors: dict[str, torch.Tensor]
    scales: dict[str, float]
    rank: int


class AdapterPool:
    """Fixed number of GPU slots; LRU eviction on load when full."""

    def __init__(
        self,
        num_slots: int,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        r_max: int = 32,
    ) -> None:
        self.num_slots = num_slots
        self.device = torch.device(device)
        self.dtype = dtype
        self.r_max = r_max
        self._slots: list[_SlotPayload | None] = [None] * num_slots
        self._id_to_slot: dict[str, int] = {}
        self._lru: OrderedDict[int, str] = OrderedDict()
        self._module_keys: dict[str, tuple[str, str]] = {}

    def register_module_key(self, module_name: str, lora_a_key: str, lora_b_key: str) -> None:
        """Map a DiT submodule name to PEFT state_dict keys for A/B."""
        self._module_keys[module_name] = (lora_a_key, lora_b_key)

    def load(self, adapter_id: str, path: str | Path) -> int:
        """Load adapter weights into a slot; return slot index."""
        path = Path(path)
        if adapter_id in self._id_to_slot:
            slot = self._id_to_slot[adapter_id]
            self._touch(slot)
            return slot

        state, config_dir = _load_peft_lora_state(path)
        rank = _infer_rank(state)
        if rank > self.r_max:
            raise ValueError(f"Adapter rank {rank} exceeds pool r_max={self.r_max}")

        lora_alpha = _read_lora_alpha(config_dir, default=float(rank))

        slot = self._allocate_slot(adapter_id)
        payload = _build_payload(
            adapter_id,
            state,
            rank,
            self.device,
            self.dtype,
            self.r_max,
            lora_alpha=lora_alpha,
        )
        self._slots[slot] = payload
        self._id_to_slot[adapter_id] = slot
        self._touch(slot)
        return slot

    def slot(self, adapter_id: str) -> tuple[Any, Any, float]:
        """Return (A, B, scale) handles for a module — use slot_tensors in layers."""
        if adapter_id not in self._id_to_slot:
            raise KeyError(f"Adapter {adapter_id} not loaded")
        slot_idx = self._id_to_slot[adapter_id]
        payload = self._slots[slot_idx]
        assert payload is not None
        self._touch(slot_idx)
        return payload.a_tensors, payload.b_tensors, _default_scale(payload)

    def slot_index(self, adapter_id: str) -> int:
        if adapter_id not in self._id_to_slot:
            raise KeyError(f"Adapter {adapter_id} not loaded")
        self._touch(self._id_to_slot[adapter_id])
        return self._id_to_slot[adapter_id]

    def slot_tensors(self, slot: int, module_name: str | None = None) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Tensors for one GPU slot and optional module (default: single-key adapter)."""
        payload = self._slots[slot]
        if payload is None:
            raise ValueError(f"Empty pool slot {slot}")

        a_key, b_key = _resolve_ab_keys(payload, module_name, self._module_keys)
        a = payload.a_tensors[a_key]
        b = payload.b_tensors[b_key]
        scale = _resolve_scale(payload, module_name, a_key)
        rank = payload.rank
        a = _peft_a_for_linear(a, rank, self.r_max)
        b = _peft_b_for_linear(b, rank, self.r_max)
        return a, b, scale

    def evict_lru(self) -> str | None:
        """Evict least-recently-used loaded adapter; return evicted id or None."""
        if not self._lru:
            return None
        slot, adapter_id = next(iter(self._lru.items()))
        del self._lru[slot]
        self._slots[slot] = None
        del self._id_to_slot[adapter_id]
        return adapter_id

    def _allocate_slot(self, adapter_id: str) -> int:
        for i, s in enumerate(self._slots):
            if s is None:
                return i
        self.evict_lru()
        for i, s in enumerate(self._slots):
            if s is None:
                return i
        raise RuntimeError("AdapterPool: no free slot after eviction")

    def _touch(self, slot: int) -> None:
        if slot in self._lru:
            del self._lru[slot]
        adapter_id = self._slots[slot].adapter_id if self._slots[slot] else ""
        self._lru[slot] = adapter_id


def _resolve_ab_keys(
    payload: _SlotPayload,
    module_name: str | None,
    module_keys: dict[str, tuple[str, str]],
) -> tuple[str, str]:
    if module_name and module_name in module_keys:
        a_key, b_key = module_keys[module_name]
        if a_key in payload.a_tensors and b_key in payload.b_tensors:
            return a_key, b_key
    if module_name:
        for a_key in payload.a_tensors:
            if module_name in a_key or a_key.endswith(f"{module_name}.lora_A.weight"):
                b_key = a_key.replace("lora_A", "lora_B")
                if b_key in payload.b_tensors:
                    return a_key, b_key
    if len(payload.a_tensors) == 1:
        a_key = next(iter(payload.a_tensors))
        b_key = next(iter(payload.b_tensors))
        return a_key, b_key
    raise KeyError(f"No LoRA A/B keys for module {module_name!r}")


def _resolve_scale(payload: _SlotPayload, module_name: str | None, a_key: str) -> float:
    for key, val in payload.scales.items():
        if module_name and module_name in key:
            return val / payload.rank if "alpha" in key.lower() else val
    if payload.scales:
        alpha = next(iter(payload.scales.values()))
        return alpha / max(payload.rank, 1)
    return _default_scale(payload)


def _peft_a_for_linear(t: torch.Tensor, rank: int, r_max: int) -> torch.Tensor:
    """Return A as [r_max, in] for x @ A.T."""
    if t.shape[0] == rank:
        return _pad_lora_a(t, r_max)
    if t.shape[1] == rank:
        return _pad_lora_a(t.t(), r_max)
    return _pad_lora_a(t, r_max)


def _peft_b_for_linear(t: torch.Tensor, rank: int, r_max: int) -> torch.Tensor:
    """Return B as [out, r_max] for mid @ B.T."""
    if t.dim() == 2 and t.shape[1] == rank:
        return _pad_lora_b_out_r(t, r_max)
    if t.dim() == 2 and t.shape[0] == rank:
        return _pad_lora_b_out_r(t.t(), r_max)
    return _pad_lora_b_out_r(t, r_max)


def _pad_lora_b_out_r(t: torch.Tensor, r_max: int) -> torch.Tensor:
    r = t.shape[1]
    if r >= r_max:
        return t[:, :r_max]
    pad = torch.zeros(t.shape[0], r_max - r, dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=1)


def _default_scale(payload: _SlotPayload) -> float:
    if payload.scales:
        alpha = next(iter(payload.scales.values()))
        return alpha / max(payload.rank, 1)
    return 1.0


def _infer_rank(state: dict[str, torch.Tensor]) -> int:
    for k, v in state.items():
        if "lora_A" in k and v.dim() == 2:
            return int(v.shape[0])
    return 16


def _read_lora_alpha(config_dir: Path, *, default: float) -> float:
    cfg = config_dir / "adapter_config.json"
    if not cfg.is_file():
        return default
    data = json.loads(cfg.read_text())
    return float(data.get("lora_alpha", default))


def _load_peft_lora_state(path: Path) -> tuple[dict[str, torch.Tensor], Path]:
    try:
        from safetensors.torch import load_file
    except ImportError as e:
        raise ImportError("safetensors required for AdapterPool.load") from e

    path = Path(path)
    if path.suffix == ".safetensors":
        return dict(load_file(str(path))), path.parent
    if path.is_dir():
        st = path / "adapter_model.safetensors"
        if st.exists():
            return dict(load_file(str(st))), path
    raise FileNotFoundError(f"No PEFT safetensors at {path}")


def _build_payload(
    adapter_id: str,
    state: dict[str, torch.Tensor],
    rank: int,
    device: torch.device,
    dtype: torch.dtype,
    r_max: int,
    *,
    lora_alpha: float | None = None,
) -> _SlotPayload:
    a_tensors: dict[str, torch.Tensor] = {}
    b_tensors: dict[str, torch.Tensor] = {}
    scales: dict[str, float] = {}

    for key, tensor in state.items():
        if "lora_A" in key:
            a_pad = _pad_lora_a(tensor, r_max).to(device=device, dtype=dtype)
            a_tensors[key] = a_pad
        elif "lora_B" in key:
            b_pad = _peft_b_for_linear(tensor, rank, r_max).to(device=device, dtype=dtype)
            b_tensors[key] = b_pad
        elif "alpha" in key.lower():
            scales[key] = float(tensor.item()) if tensor.numel() == 1 else float(tensor.flatten()[0])

    if not scales and lora_alpha is not None:
        scales["lora_alpha"] = lora_alpha

    return _SlotPayload(
        adapter_id=adapter_id,
        a_tensors=a_tensors,
        b_tensors=b_tensors,
        scales=scales,
        rank=rank,
    )


def _pad_lora_a(t: torch.Tensor, r_max: int) -> torch.Tensor:
    """PEFT lora_A is [r, out] or [r, in] depending on module; pad dim 0 to r_max."""
    r = t.shape[0]
    if r >= r_max:
        return t[:r_max]
    pad = torch.zeros(r_max - r, *t.shape[1:], dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=0)


def _pad_lora_b(t: torch.Tensor, r_max: int) -> torch.Tensor:
    r = t.shape[1] if t.shape[0] != t.shape[1] else t.shape[0]
    if t.dim() == 2 and t.shape[0] <= t.shape[1]:
        # [out, r] layout
        r = t.shape[1]
        if r >= r_max:
            return t[:, :r_max]
        pad = torch.zeros(t.shape[0], r_max - r, dtype=t.dtype, device=t.device)
        return torch.cat([t, pad], dim=1)
    r = t.shape[0]
    if r >= r_max:
        return t[:r_max]
    pad = torch.zeros(r_max - r, *t.shape[1:], dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=0)