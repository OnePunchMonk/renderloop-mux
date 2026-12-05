## Council code review (defects only)

1. **HIGH — `agent/round.py:122–137`** — `_eval_and_gate` never builds a real LoRA-vs-base pair. Base rows use `metric.endswith("_base")` (eval writes `style`/`action`/`camera`); if empty it uses `[0.0] * len(val_lora)`. Gain/CI are vs zero, not base; promotions can pass spuriously. **`parity_psnr=None`** skips SPEC’s PSNR ≥ 40 dB gate. **Fix:** Run paired teacher/student base+LoRA evals; align on `(metric, prompt_id, seed)`; raise if base missing; pass measured `parity_psnr`.

2. **HIGH — `agent/round.py:127–130` vs `eval/vbench_guard.py:60`** — Guards keyed on `vbench_*` metrics; eval emits `subject_consistency`, etc. `guard_deltas` stays `{}`, so the 2% guard rule never runs. Values use `max(0, -value)` instead of delta vs base. **Fix:** Match `GUARD_DIMS`; compute `(base − lora) / base` per dim.

3. **HIGH — `serve/bench.py:155–176`** — `clips_per_hour` = count of tight loop iterations over fixed 600s wall time while `step_ms` is only recorded, not slept. Throughput explodes and is unrelated to `forward_chunk_ms`. **Fix:** Accumulate simulated time `sum(latencies_ms)` or sleep per step; derive clips/hour from simulated chunk completion.

4. **HIGH — `modal/bench_app.py:31–34`, `serve/bench.py:189–198`** — `run_grid` defaults `forward_chunk_ms=50`, so `run_benchmark` never raises; Modal returns synthetic metrics as if they were GPU bench (SPEC C3). **Fix:** Default `forward_chunk_ms=None`; refuse until Self-Forcing forward is wired; simulate only behind an explicit flag.

5. **HIGH — `train/__init__.py`, `eval/__init__.py` (empty); no `train` for camera** — `modal/train_app.py:53`, `modal/eval_app.py:41` import `train.train` / `eval.evaluate`; missing. No GRPO trainer for `camera` (only `grpo_reward_camera.py`). **Fix:** Dispatch `JobSpec.method` to `sft`/`dpo`/GRPO wrapper; export `evaluate` aggregating metrics; `NotImplementedError` for unwired GRPO until `flow_grpo` is integrated.

6. **MED — `agent/round.py:73–96`** — Budget checked on `spec.est_h200_hours` only; `modal_runner` can return larger `h200_hours` and `charge()` anyway → **$50 cap bypass**. **Fix:** Re-check cap before `charge`; reject or clip overage.

7. **MED — `train/sft.py:49–50`, `train/dpo.py:67–68`** — Training LR from `spec.extra["lr"]` only, not `JobSpec.lr` from the proposer. **Fix:** `lr = spec.lr` with optional `extra` override.

8. **MED — `agent/gate.py:43–44`** — On `ImportError`, `ci_lo, ci_hi = _simple_ci(diffs)` unpacks three values into two → crash if bootstrap import fails. **Fix:** `_, ci_lo, ci_hi = _simple_ci(diffs)` or drop the branch.

9. **MED — `serve/bench.py:164`** — `merge_and_swap(..., merge_fn=lambda _aid: None)` silently skips merge/swap while counting forward passes. **Fix:** `NotImplementedError` without a real `merge_fn`.

10. **MED — `agent/replay.py:51–55`** — `_val_gain_for_run` averages all val metrics for a run (style+action+camera+guards), not paired LoRA−base primary gain per SPEC replay score. **Fix:** Use the same pairing logic as promotion gate on one primary metric per LoRA type.

11. **LOW — `serve/bench.py:100–107`, `serve/scheduler.py:115`** — Mid-rollout switch uses unseeded `random.sample`; bench workload is non-reproducible despite `workload.seed`. **Fix:** `Random(workload.seed)` for switch selection.
