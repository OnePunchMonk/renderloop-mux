Settings in this session's overrides (--enabled-tools / --disabled-tools) that Vibe ignores: `grep` in `enabled_tools` matches no tool (the agent searches through `bash`, which also runs any other command). Remove them, or fix the spelling.
Tool call denied: file_system.bash (Tool execution denied by approval policy)
Tool call denied: file_system.bash (Tool execution denied by approval policy)
Codebase read complete. Here is the review.

# Council code review — RenderLoop-Mux

1. **HIGH — agent/round.py:118-122,130** — Gate is fed fabricated data. `_eval_and_gate` selects base scores with `s.metric.endswith("_base")`, but eval modules write metrics named `style`/`action`/`camera` (base identity lives in `run_id`), so `val_base` is always empty and silently falls back to `[0.0] * len(val_lora)`. Every run is gated against a zero baseline, so `gain` and CI are meaningless and promotion is fake. It also passes `parity_psnr=None`, which makes gate.py skip the PSNR≥40 dB check entirely (SPEC gate requires it). Fix: pair lora/base scores by `(metric, prompt_id, seed)` using `run_id` to identify the base run; require real base scores (raise if absent); require a real `parity_psnr`.

2. **HIGH — agent/round.py:123-125 vs eval/vbench_guard.py:13,58** — Guard gate never fires. `guard_deltas` is built from metrics starting with `"vbench_"`, but `vbench_guard.evaluate` records metrics as bare `GUARD_DIMS` (`subject_consistency`, …). `guard_deltas` is always `{}` → the "every guard dim drop < 2%" condition is bypassed. Fix: match on `GUARD_DIMS` and compute deltas vs the base run's same-dim scores, not `max(0, -value)`.

3. **HIGH — train/grpo_reward_camera.py:23-30 vs 79-90** — Camera reward sign inversion. The comment says "camera pans left → content moves right" (u>0), yet `_COMMAND_VEC["pan left"] = [-1,0,0]` while `predict_command` maps u>0 → `"pan right"`; same flip for tilt (`v>0` → `"tilt down"` but vec for `"tilt up"` is +y). A clip that correctly executes pan/tilt is predicted as the opposite command → reward ≈ 0 for 4 of 6 commands, so Flow-GRPO optimizes the wrong direction (eval/camera_raft.py inherits this). Fix: make `_COMMAND_VEC` and `predict_command` use one consistent convention (content motion: pan left → +x, tilt up → +y).

4. **HIGH — serve/pool.py:200-206 (and :85)** — Wrong LoRA scaling for non-16 ranks. PEFT stores `lora_alpha` in `adapter_config.json`, not in `adapter_model.safetensors`, so `payload.scales` is empty and `_resolve_scale` falls back to `16.0 / rank`. Training uses `alpha=rank` (scale = 1.0), so a rank-8 adapter is applied with scale 2.0 and rank-32 with 0.5 at serve time — the agent's rank {8,16,32} action space produces silently wrong outputs. `slot()` additionally hardcodes `1.0`. Fix: load `lora_alpha` from `adapter_config.json` next to the safetensors and compute `alpha/rank`.

5. **HIGH — serve/bench.py:167-184** — Bench metrics are fabricated. `step_ms = forward_chunk_ms * passes` appends a synthetic constant; no `torch.cuda.synchronize()`, no per-chunk timing, no per-stream latencies. The loop free-runs until 600 s of wall clock, so `clips_per_hour = iterations / (600/3600)` is just CPU spin speed — warm-up does nothing and p50/p95 are constants. The C3 (1.3x clips/hour) claim would be unsupported. Fix: time each chunk with `torch.cuda.synchronize()` around the forward, record per-stream latencies, reset `max_memory_allocated` before measuring.

6. **MED — agent/round.py:82,105** — Budget-cap bypass. The $50 hard cap is checked only against the pre-run *estimate* (`can_afford(spec.est_h200_hours)`); actual hours are charged afterward with no re-check, so a run whose actual cost exceeds the estimate pushes cumulative spend over the cap. Fix: re-check after the run and reject/flag records that breach the cap.

7. **MED — serve/scheduler.py:108-114** — KV-staleness policy silently no-ops. Both `RECOMPUTE` and `KEEP` branches are bare `pass`; SPEC requires keep-vs-recompute of the last window after an adapter switch to be real, measurable behavior. Fix: implement the recompute path or raise `NotImplementedError` when `staleness="recompute"`.

8. **MED — agent/replay.py:51-55** — Replay "val gain" is not a gain: `_val_gain_for_run` averages all raw val scores for the run (mixing style/action/camera/guard metrics and both models) instead of per-prompt gain vs the base run, violating the SPEC score "best val gain per GPU-hour". Fix: compute paired lora−base diffs per `(metric, prompt_id, seed)` and aggregate.

9. **LOW — agent/gate.py:56** — Guard boundary off by spec: rejects only `delta > 0.02`; SPEC requires drop strictly `< 2%`, so `delta == 0.02` wrongly passes. Fix: `delta >= GUARD_MAX_DROP`.

10. **LOW — serve/scheduler.py:131 + serve/bench.py:96-105** — Mid-rollout switch uses unseeded global `random.sample`, so the 25% switch set differs across identical bench runs (seeded workload is otherwise deterministic). Fix: use a `random.Random(workload.seed)` instance.

11. **LOW — train/dpo.py:88** — `noise` is drawn with the shape of `next(iter(latents_cache.values()))` and reused for winner and loser; if per-prompt latents differ in shape this errors or mis-broadcasts, and an empty cache raises `StopIteration` instead of a clear error. Fix: key noise per prompt latent shape and validate.

12. **LOW — modal/train_app.py:44, modal/eval_app.py:33** — Interface mismatch: `from train import train` / `from eval import evaluate` target empty `__init__.py`s and no method-dispatching `train(spec, out_dir)` router exists (train() lives only per-module in sft.py/dpo.py; GRPO has none). It raises `NotImplementedError` rather than faking, which is compliant, but the Modal path can never run until a dispatcher is added. Fix: add `train/__init__.py` router on `spec.method` and `eval/__init__.py` dispatcher.

No files were edited.
