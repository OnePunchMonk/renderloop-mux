Council findings in **serve/**, **agent/**, and **modal/** are addressed. Out-of-scope items (train/, data/, eval `__init__` routers) were left unchanged; Modal now dispatches via `modal/_dispatch.py` instead of empty package `__init__` files.

**Behavior notes**
- Promotion now **requires** measured `parity_psnr` on scores (metric `parity_psnr`); until eval/serve wire that in, gates fail with `missing_parity_psnr` rather than skipping SPEC’s ≥40 dB check.
- `run_grid()` with explicit `--simulate-ms` still hits `NotImplementedError` on `merge_and_swap` (no fake `merge_fn`), which matches the review intent.

| Finding (reviewer #) | Fixed / rejected (why) | File |
|---|---|---|
| Gate uses zero base / fake `parity_psnr=None` (codex 1, cursor 1, mistral 1) | **Fixed** — pair student LoRA vs `*:base` on `(metric, prompt_id, seed)`; student base eval added; parity from scores | `agent/round.py`, `agent/pairing.py` |
| Guard keyed on `vbench_*` / wrong delta (codex 1, cursor 2, mistral 2) | **Fixed** — `GUARD_DIMS` relative drop vs base pairs | `agent/pairing.py`, `agent/round.py` |
| `_pad_lora_b` crops wrong dim (codex 2) | **Fixed** — B pad via `_peft_b_for_linear` (rank dim only) | `serve/pool.py` |
| Seg boundaries ignore `B×T` flatten (codex 3) | **Fixed** — scale seg indices by `rows_per_batch` | `serve/loramux_layer.py` |
| Bench wall-clock / synthetic metrics / no sync (codex 4, cursor 3, mistral 5) | **Fixed** — simulated ms budget, cuda sync hooks, peak VRAM reset | `serve/bench.py` |
| `run_grid` default `forward_chunk_ms=50` (cursor 4) | **Fixed** — default `None`; CLI `--simulate-ms` only | `serve/bench.py`, `modal/bench_app.py` |
| Proposer lacks numeric bounds; negative est hours (codex 6) | **Fixed** — enforce schema min/max on lr, steps, est hours | `agent/propose.py` |
| Budget cap on estimate only (codex 6, cursor 6, mistral 6) | **Fixed** — re-check actual hours before `charge()` | `agent/round.py` |
| `modal` imports empty `train`/`eval` (codex 9, cursor 5, mistral 12) | **Fixed** — `modal/_dispatch.py` + relative imports in apps | `modal/_dispatch.py`, `modal/train_app.py`, `modal/eval_app.py` |
| Mid-rollout switch before chunk 0 (codex 11) | **Fixed** — deferred switch via `switch_at_chunk` / `apply_pending_stream_switches` | `serve/scheduler.py`, `serve/bench.py` |
| `Score.run_id` = lora path breaks memory/replay (cursor 12) | **Fixed** — remap to agent `run_id` on write | `agent/round.py`, `agent/pairing.py` |
| `gate.py` ImportError unpack crash (cursor 8) | **Fixed** — `_, ci_lo, ci_hi = _simple_ci(...)` | `agent/gate.py` |
| `merge_fn=lambda _: None` silent no-op (cursor 9) | **Fixed** — `merge_fn=None` → `NotImplementedError` | `serve/bench.py` |
| Replay val “gain” averages raw metrics (cursor 10, mistral 8) | **Fixed** — paired primary-metric gain | `agent/replay.py`, `agent/pairing.py` |
| LoRA scale from wrong alpha fallback (mistral 4) | **Fixed** — `adapter_config.json` `lora_alpha`; `slot()` uses real scale | `serve/pool.py` |
| KV recompute policy no-ops (mistral 7) | **Fixed** — `NotImplementedError` on `recompute` when switched | `serve/scheduler.py` |
| Guard `delta == 0.02` passes (mistral 9) | **Fixed** — `delta >= GUARD_MAX_DROP` | `agent/gate.py` |
| Unseeded mid-rollout `random.sample` (cursor 11, mistral 10) | **Fixed** — `Random(workload.seed)` | `serve/scheduler.py`, `serve/bench.py` |
| DPO latents / wrong cond (codex 5) | **Rejected** — `train/` not in scope | — |
| GRPO camera sign inversion (codex 8, mistral 3) | **Rejected** — `train/` not in scope | — |
| `data/render.py` JSON/RGBA bugs (codex 7) | **Rejected** — `data/` not in scope | — |
| SFT LR from `extra` not `JobSpec.lr` (codex 10, cursor 7) | **Rejected** — `train/` not in scope | — |
| CUDA generator on CPU `randperm` (codex 10) | **Rejected** — `train/` not in scope | — |
| `train/__init__.py` / `eval/__init__.py` routers (cursor 5, mistral 12) | **Rejected** — owned by train/eval agents; Modal side dispatches instead | `modal/_dispatch.py` |
| DPO per-prompt noise shape (mistral 11) | **Rejected** — `train/` not in scope | — |
