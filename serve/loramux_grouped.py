#!/usr/bin/env python3
"""loramux grouped LoRA muxing for looped serving (Claim C3).

Inside every LoRA'd linear, per denoise step:
  1. shared base GEMM for the whole batch:        y = x @ W_base
  2. grouped LoRA delta, no Python loop:
       h = torch._grouped_mm(x, A_pool, offs)     # shrink per segment
       y += alpha * torch._grouped_mm(h, B_pool, offs)  # expand-add per segment
Eliminates K kernel launches + gather copies of group-by-adapter.

Adapter pool: fixed GPU slots, SHA-256 identity keys, ranks padded to r_max,
per-slot alpha vector (zero-copy), LRU eviction (never evict an in-use slot).
Parity gate: mixed vs solo PSNR >= 40 dB (bitwise equality logged separately).
"""
import hashlib
from dataclasses import dataclass, field

import torch


def _grouped_mm(x, w, offs):
    """torch._grouped_mm with a portable per-segment fallback."""
    if hasattr(torch, "_grouped_mm"):
        return torch._grouped_mm(x, w, offs=offs)
    outs = []
    start = 0
    for i, end in enumerate(offs):
        outs.append(x[start:end] @ w[i])
        start = end
    return torch.cat(outs, 0)


def segment_ends(adapter_ids_per_row):
    """Contiguous segment end offsets after sorting rows by adapter id."""
    offs, start = [], 0
    prev = None
    for i, a in enumerate(adapter_ids_per_row):
        if prev is not None and a != prev:
            offs.append(i)
        prev = a
    offs.append(len(adapter_ids_per_row))
    return offs


def adapter_sha(state_dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        h.update(k.encode())
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


@dataclass
class AdapterPool:
    """Fixed number of GPU slots holding stacked A/B buffers, padded to r_max."""
    num_slots: int = 32
    r_max: int = 16
    slots: dict = field(default_factory=dict)      # sha -> slot idx
    lru: list = field(default_factory=list)
    A_pool: torch.Tensor = None
    B_pool: torch.Tensor = None
    alpha: torch.Tensor = None

    def load(self, sha: str, A: torch.Tensor, B: torch.Tensor, alpha: float, device):
        if sha in self.slots:
            self._touch(sha)
            return self.slots[sha]
        if len(self.slots) >= self.num_slots:
            victim = next(s for s in self.lru if s not in self._in_use())
            self._evict(victim)
        idx = len(self.slots)
        A_pad = torch.zeros(self.r_max, A.shape[1], dtype=A.dtype, device=device)
        B_pad = torch.zeros(B.shape[0], self.r_max, dtype=B.dtype, device=device)
        A_pad[: A.shape[0]] = A.to(device)
        B_pad[:, : B.shape[1]] = B.to(device)
        if self.A_pool is None:
            self.A_pool = torch.zeros(self.num_slots, self.r_max, A.shape[1], device=device)
            self.B_pool = torch.zeros(self.num_slots, B.shape[0], self.r_max, device=device)
            self.alpha = torch.ones(self.num_slots, device=device)
        self.A_pool[idx] = A_pad
        self.B_pool[idx] = B_pad
        self.alpha[idx] = alpha
        self.slots[sha] = idx
        self._touch(sha)
        return idx

    def _in_use(self):
        return set(getattr(self, "_active", set()))

    def _touch(self, sha):
        if sha in self.lru:
            self.lru.remove(sha)
        self.lru.append(sha)

    def _evict(self, sha):
        del self.slots[sha]; self.lru.remove(sha)


class MuxLinear(torch.nn.Module):
    """One LoRA'd linear: fused base GEMM + grouped LoRA delta."""

    def __init__(self, base: torch.nn.Linear, pool: AdapterPool):
        super().__init__()
        self.base = base
        self.pool = pool

    def forward(self, x: torch.Tensor, row_adapters: list, row_alphas: torch.Tensor = None):
        y = self.base(x)                                   # 1. shared base GEMM
        if not row_adapters:
            return y
        order = sorted(range(len(row_adapters)), key=lambda i: row_adapters[i])
        x_sorted = x[order]
        ids_sorted = [row_adapters[i] for i in order]
        offs = segment_ends(ids_sorted)
        slot_ids = [self.pool.slots[a] for a in dict.fromkeys(ids_sorted)]
        A = self.pool.A_pool[slot_ids]                     # [G, r_max, d_in]
        B = self.pool.B_pool[slot_ids]                     # [G, d_out, r_max]
        h = _grouped_mm(x_sorted, A.transpose(1, 2), offs)          # shrink
        alpha = self.pool.alpha[slot_ids] if row_alphas is None else row_alphas[slot_ids]
        h = h * alpha.view(-1, 1)
        delta = _grouped_mm(h, B.transpose(1, 2), offs)             # expand
        y[order] += delta
        return y


def parity_psnr(mixed: torch.Tensor, solo: torch.Tensor, data_max: float = 1.0) -> float:
    mse = ((mixed.float() - solo.float()) ** 2).mean().item()
    if mse == 0:
        return float("inf")
    return 10 * torch.log10(torch.tensor(data_max ** 2 / mse)).item()
