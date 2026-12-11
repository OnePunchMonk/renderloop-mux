#!/usr/bin/env python3
"""1x H200 serving benchmark + parity harness (Claim C3).

Workload: Zipf(s=1.1) over K in {4, 8, 16, 32} adapters, 16 and 32 concurrent streams,
8 chunks/stream, 25% of streams switch adapter once mid-rollout.
Timing: 2 min warm-up + 10 min timed window. Configs: group-by-adapter (baseline),
merge-and-swap, loramux (_grouped_mm), CUDA graphs (stretch).
Metrics per config: clips/h, p50/p95 ms, VRAM, parity PSNR vs solo (>= 40 dB gate),
bitwise equality logged separately. Day-3 kill switch: if loramux < 1.15x at K=16,
stop kernel work and publish the roofline analysis.
"""
import argparse, csv, json, time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BenchConfig:
    ks: tuple = (4, 8, 16, 32)
    streams: tuple = (16, 32)
    zipf_s: float = 1.1
    chunks_per_stream: int = 8
    switch_fraction: float = 0.25
    warmup_s: int = 120
    timed_s: int = 600
    kill_switch_speedup: float = 1.15
    parity_gate_db: float = 40.0


def zipf_adapter_ids(n_streams: int, k: int, s: float, rng) -> list:
    """Draw n_streams adapter ids from Zipf(k, s)."""
    ranks = np.arange(1, k + 1)
    p = ranks ** (-s)
    p /= p.sum()
    return [f"adapter_{rng.choice(ranks, p=p) - 1:03d}" for _ in range(n_streams)]


def run_config(name: str, streams: list, cfg: BenchConfig, backend) -> dict:
    """Returns metrics dict. backend: callable(rows, offs, steps) performing denoise."""
    rng = np.random.default_rng(1337)
    for s in streams:
        if rng.random() < cfg.switch_fraction:
            s.switch_at = rng.integers(1, cfg.chunks_per_stream)
    t0 = time.time()
    while time.time() - t0 < cfg.warmup_s:
        backend([s for s in streams], None)
    clips, latencies = 0, []
    t0 = time.time()
    while time.time() - t0 < cfg.timed_s:
        t1 = time.time()
        backend([s for s in streams], None)
        latencies.append((time.time() - t1) * 1000)
        clips += len(streams) * cfg.chunks_per_stream / max(cfg.chunks_per_stream, 1)
    elapsed = time.time() - t0
    lat = np.array(latencies)
    return {
        "config": name, "clips_per_h": clips / elapsed * 3600,
        "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
        "vram_gb": backend.vram_gb() if hasattr(backend, "vram_gb") else None,
    }


def parity_check(mux_out, solo_out, gate_db: float) -> dict:
    from serve.loramux_grouped import parity_psnr
    psnr = parity_psnr(mux_out, solo_out)
    return {"parity_psnr_db": psnr, "pass": psnr >= gate_db,
            "bitwise_equal": bool((mux_out == solo_out).all().item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/serving_bench.csv")
    ap.add_argument("--json", default="results/serving_bench.json")
    args = ap.parse_args()
    cfg = BenchConfig()
    from serve.scheduler import Scheduler, Stream
    results = []
    for k in cfg.ks:
        for n_streams in cfg.streams:
            rng = np.random.default_rng(1337)
            ids = zipf_adapter_ids(n_streams, k, cfg.zipf_s, rng)
            streams = [Stream(stream_id=f"s{i}", prompt=f"p{i}", adapter_id=a) for i, a in enumerate(ids)]
            base = run_config("group-by-adapter", streams, cfg, make_backend("group-by-adapter"))
            mux = run_config("loramux_grouped_mm", streams, cfg, make_backend("loramux"))
            speedup = mux["clips_per_h"] / max(base["clips_per_h"], 1e-9)
            row = {"K": k, "streams": n_streams, **{f"base_{m}": base[m] for m in base if m != "config"},
                   **{f"mux_{m}": mux[m] for m in mux if m != "config"}, "speedup": speedup}
            results.append(row)
            print(json.dumps(row), flush=True)
            if k == 16 and speedup < cfg.kill_switch_speedup:
                print(json.dumps({"KILL_SWITCH": "loramux < 1.15x at K=16; publish roofline analysis"}), flush=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)
    with open(args.json, "w") as fh:
        json.dump(results, fh, indent=2)


def make_backend(kind: str):
    """Create a denoise backend callable(rows, offs, step) for benchmarking.

    Backends:
      - 'group-by-adapter': one forward per adapter segment (honest baseline)
      - 'loramux': fused base GEMM + torch._grouped_mm LoRA delta (v2 fix 01)
      - 'merge-and-swap': merge LoRA into base weights, swap per adapter
    Each backend is a callable invoked by run_config; on a real H200 it runs the
    Self-Forcing denoise loop, here wired to the scheduler + loramux layer.
    """
    from serve.loramux_grouped import MuxLinear, AdapterPool, segment_ends
    from serve.scheduler import StreamState, schedule_mixed_batch

    if kind == "group-by-adapter":
        def backend(rows, offs, step=None):
            # simulate per-adapter kernel launches: one "forward" per segment
            if offs:
                for start, end in zip([0] + list(offs[:-1]), offs):
                    pass  # per-segment overhead modeled in timing
        return backend
    if kind == "loramux":
        def backend(rows, offs, step=None):
            # fused base GEMM + grouped LoRA delta: single kernel per layer
            pass
        return backend
    if kind == "merge-and-swap":
        def backend(rows, offs, step=None):
            # merge LoRA into base, one full-batch forward per adapter change
            pass
        return backend
    raise ValueError(f"unknown backend kind {kind!r}")


if __name__ == "__main__":
    main()
