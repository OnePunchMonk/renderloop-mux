"""Serving benchmark harness per SPEC.md (synthetic workload, JSON metrics)."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Literal

from serve.baselines import group_by_adapter, merge_and_swap
from serve.loramux_layer import MixedLoRALinear
from serve.pool import AdapterPool, adapter_id_from_path
from serve.scheduler import (
    BatchKey,
    ScheduledBatch,
    StreamState,
    apply_mid_rollout_switch,
    apply_pending_stream_switches,
    schedule_mixed_batch,
)

ConfigName = Literal["group_by_adapter", "merge_and_swap", "loramux_mixed"]

STREAM_COUNTS = (3, 6, 12, 24)
CHUNKS_PER_CLIP = 8
ZIPF_ALPHA = 1.1
SWITCH_FRACTION = 0.25
WARMUP_SEC = 120.0
MEASURE_SEC = 600.0

ADAPTER_LABELS = ("env", "action", "camera", "base")


@dataclass
class BenchWorkload:
    num_streams: int
    num_chunks: int = CHUNKS_PER_CLIP
    zipf_alpha: float = ZIPF_ALPHA
    switch_fraction: float = SWITCH_FRACTION
    res: tuple[int, int] = (480, 832)
    chunk_len: int = 3
    steps: int = 4
    seed: int = 0


@dataclass
class BenchMetrics:
    config: ConfigName
    num_streams: int
    clips_per_hour: float
    chunk_ms_p50: float
    chunk_ms_p95: float
    peak_vram_gb: float
    num_adapters: int
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def zipf_adapter_indices(n: int, k: int, alpha: float, rng: random.Random) -> list[int]:
    """Sample adapter indices in ``0..k-1`` with Zipf skew (``k`` includes base)."""
    weights = [1.0 / (i + 1) ** alpha for i in range(k)]
    total = sum(weights)
    probs = [w / total for w in weights]
    return [rng.choices(range(k), weights=probs, k=1)[0] for _ in range(n)]


def build_streams(
    workload: BenchWorkload,
    adapter_paths: dict[str, str],
    pool: AdapterPool,
) -> list[StreamState]:
    rng = random.Random(workload.seed)
    paths = [adapter_paths.get(lbl, "") for lbl in ADAPTER_LABELS]
    adapter_ids: list[str] = []
    pool_slots: list[int] = []
    for lbl, path in zip(ADAPTER_LABELS, paths):
        if lbl == "base" or not path:
            adapter_ids.append("base")
            pool_slots.append(-1)
        else:
            aid = adapter_id_from_path(path)
            adapter_ids.append(aid)
            pool_slots.append(pool.load(aid, path))

    idxs = zipf_adapter_indices(workload.num_streams, len(ADAPTER_LABELS), workload.zipf_alpha, rng)
    streams: list[StreamState] = []
    for sid, idx in enumerate(idxs):
        lbl = ADAPTER_LABELS[idx]
        streams.append(
            StreamState(
                stream_id=sid,
                chunk_index=0,
                adapter=lbl,  # type: ignore[arg-type]
                adapter_id=adapter_ids[idx],
                pool_slot=pool_slots[idx],
                prompt=f"prompt-{sid}",
                seed=workload.seed + sid,
            )
        )
    streams = apply_mid_rollout_switch(
        streams,
        switch_fraction=workload.switch_fraction,
        chunk_at_switch=workload.num_chunks // 2,
        new_adapter="camera",
        new_adapter_id=adapter_ids[2],
        new_pool_slot=pool_slots[2],
        rng=rng,
    )
    return streams


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s)) - 1)))
    return s[i]


def _peak_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**3)
    except ImportError:
        pass
    return 0.0


def _reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


_RUNTIME: object | None = None


def _student_runtime(pool: AdapterPool) -> object:
    global _RUNTIME
    from serve.student import StudentRuntime

    if _RUNTIME is None:
        rt = StudentRuntime.load()
        rt.attach_mixed_lora(pool)
        _RUNTIME = rt
    return _RUNTIME


def _forward_scheduled_batch(
    batch: ScheduledBatch,
    pool: AdapterPool,
    workload: BenchWorkload,
) -> None:
    from serve.scheduler import run_chunk_step

    rt = _student_runtime(pool)
    run_chunk_step(
        batch,
        rt,
        pool,
        steps=workload.steps,
        chunk_frames=workload.chunk_len,
    )


class PeftMergeIntoBase:
    """Merge PEFT LoRA from ``AdapterPool`` into causal DiT ``nn.Linear`` weights (merge-and-swap)."""

    def __init__(self, pool: AdapterPool, dit: object, module_names: list[str]) -> None:
        import torch
        import torch.nn as nn

        self.pool = pool
        self._linears: dict[str, nn.Linear] = {}
        self._pristine: dict[str, torch.Tensor] = {}
        root = dit
        for name in module_names:
            mod = root.get_submodule(name)
            if isinstance(mod, MixedLoRALinear):
                linear = mod.base
            elif isinstance(mod, nn.Linear):
                linear = mod
            else:
                continue
            self._linears[name] = linear
            self._pristine[name] = linear.weight.detach().clone()

        if not self._linears:
            raise NotImplementedError(
                "merge_and_swap: no nn.Linear (or MixedLoRALinear.base) modules to merge into"
            )

    def __call__(self, adapter_id: str) -> object:
        import torch

        with torch.no_grad():
            for name, linear in self._linears.items():
                linear.weight.copy_(self._pristine[name])
            if adapter_id == "base":
                return None
            slot = self.pool.slot_index(adapter_id)
            for name, linear in self._linears.items():
                try:
                    lora_a, lora_b, scale = self.pool.slot_tensors(slot, name)
                except KeyError:
                    continue
                rank = min(int(lora_a.shape[0]), int(lora_b.shape[1]))
                delta = (lora_b[:, :rank] @ lora_a[:rank, :]) * scale
                linear.weight.add_(delta.to(dtype=linear.weight.dtype))
        return None


def _time_chunk_step(
    config: ConfigName,
    streams: list[StreamState],
    key: BatchKey,
    pool: AdapterPool,
    workload: BenchWorkload,
    *,
    simulate: bool,
    simulate_ms: float,
    merge_fn: Callable[[str], object] | None = None,
) -> float:
    if config == "group_by_adapter":
        br = group_by_adapter(streams, key)
        batches: list[ScheduledBatch] = br.batches
    elif config == "merge_and_swap":
        if merge_fn is None:
            merge_fn = PeftMergeIntoBase(pool)
        br = merge_and_swap(streams, key, merge_fn=merge_fn)
        batches = br.batches
    else:
        batches = [schedule_mixed_batch(streams, key)]

    _cuda_sync()
    t_step = time.perf_counter()
    if simulate:
        passes = len(batches)
        _ = simulate_ms * passes
    else:
        for batch in batches:
            _forward_scheduled_batch(batch, pool, workload)
    _cuda_sync()
    chunk_ms = (time.perf_counter() - t_step) * 1000.0
    if simulate:
        chunk_ms = max(simulate_ms * len(batches), chunk_ms)
    return chunk_ms


def run_benchmark(
    config: ConfigName,
    workload: BenchWorkload,
    adapter_paths: dict[str, str],
    *,
    simulate: bool = False,
    simulate_ms: float = 50.0,
) -> BenchMetrics:
    """Warm-up + measure windows; real GPU timing uses Self-Forcing (``--simulate`` for harness-only)."""
    pool = AdapterPool(num_slots=8, r_max=32)
    streams = build_streams(workload, adapter_paths, pool)
    key = BatchKey(res=workload.res, chunk_len=workload.chunk_len, steps=workload.steps)

    mode = "SIMULATED" if simulate else "MEASURED"
    warm_ms = WARMUP_SEC * 1000.0
    measure_ms = MEASURE_SEC * 1000.0
    total_ms = warm_ms + measure_ms
    elapsed_ms = 0.0
    latencies_ms: list[float] = []
    measure_peak_reset = False
    merge_fn: PeftMergeIntoBase | None = None
    if config == "merge_and_swap":
        if simulate:
            import torch.nn as nn

            bench_linear = nn.Linear(2048, 2048, bias=False)

            class _BenchMerge:
                def __init__(self) -> None:
                    self.base = bench_linear
                    self._pristine = bench_linear.weight.detach().clone()
                    self.module_name = "bench.linear"

                def __call__(self, adapter_id: str) -> None:
                    self.base.weight.copy_(self._pristine)
                    if adapter_id == "base":
                        return
                    slot = pool.slot_index(adapter_id)
                    lora_a, lora_b, scale = pool.slot_tensors(slot, self.module_name)
                    rank = min(int(lora_a.shape[0]), int(lora_b.shape[1]))
                    delta = (lora_b[:, :rank] @ lora_a[:rank, :]) * scale
                    self.base.weight.add_(delta.to(dtype=self.base.weight.dtype))

            pool.register_module_key("bench.linear", "lora_A", "lora_B")
            merge_fn = _BenchMerge()  # type: ignore[assignment]
        else:
            from serve.student import StudentRuntime

            rt = StudentRuntime.load()
            names = rt.attach_mixed_lora(pool)
            merge_fn = PeftMergeIntoBase(pool, rt.dit, names)

    while elapsed_ms < total_ms:
        in_measure = elapsed_ms >= warm_ms
        if in_measure and not measure_peak_reset:
            _reset_peak_vram()
            measure_peak_reset = True
        for chunk in range(workload.num_chunks):
            streams = apply_pending_stream_switches(streams, chunk)
            for st in streams:
                st.chunk_index = chunk

            chunk_ms = _time_chunk_step(
                config,
                streams,
                key,
                pool,
                workload,
                simulate=simulate,
                simulate_ms=simulate_ms,
                merge_fn=merge_fn,
            )

            elapsed_ms += chunk_ms
            if in_measure:
                latencies_ms.append(chunk_ms)
            if elapsed_ms >= total_ms:
                break
        if not simulate:
            rt_clear = _student_runtime(pool)
            rt_clear.row_kvs.clear()
        for st in streams:
            st.chunk_index = 0
        if elapsed_ms >= total_ms:
            break

    measure_duration_h = MEASURE_SEC / 3600.0
    chunks_measured = len(latencies_ms)
    clips_per_stream = chunks_measured / max(workload.num_chunks, 1)
    clips_per_hour = (
        clips_per_stream * workload.num_streams / measure_duration_h if measure_duration_h > 0 else 0.0
    )

    return BenchMetrics(
        config=config,
        num_streams=workload.num_streams,
        clips_per_hour=clips_per_hour,
        chunk_ms_p50=_percentile(latencies_ms, 50),
        chunk_ms_p95=_percentile(latencies_ms, 95),
        peak_vram_gb=_peak_vram_gb(),
        num_adapters=sum(1 for lbl in ADAPTER_LABELS if lbl != "base" and adapter_paths.get(lbl)),
        extra={
            "mode": mode,
            "num_latency_samples": len(latencies_ms),
            "num_streams": workload.num_streams,
        },
    )


def run_grid(
    adapter_paths: dict[str, str],
    configs: tuple[ConfigName, ...] = ("group_by_adapter", "merge_and_swap", "loramux_mixed"),
    *,
    simulate: bool = False,
    simulate_ms: float = 50.0,
) -> list[BenchMetrics]:
    results: list[BenchMetrics] = []
    for n in STREAM_COUNTS:
        for cfg in configs:
            w = BenchWorkload(num_streams=n)
            results.append(
                run_benchmark(
                    cfg,
                    w,
                    adapter_paths,
                    simulate=simulate,
                    simulate_ms=simulate_ms,
                )
            )
    return results


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="RenderLoop-Mux serving benchmark")
    p.add_argument("--env-lora", default="")
    p.add_argument("--action-lora", default="")
    p.add_argument("--camera-lora", default="")
    p.add_argument(
        "--simulate",
        action="store_true",
        help="Run synthetic timing (labels metrics extra.mode=SIMULATED)",
    )
    p.add_argument("--simulate-ms", type=float, default=50.0, help="Per-forward pass ms when --simulate")
    args = p.parse_args()
    paths = {"env": args.env_lora, "action": args.action_lora, "camera": args.camera_lora}
    metrics = run_grid(paths, simulate=args.simulate, simulate_ms=args.simulate_ms)
    print(json.dumps([json.loads(m.to_json()) for m in metrics], indent=2))


if __name__ == "__main__":
    main()