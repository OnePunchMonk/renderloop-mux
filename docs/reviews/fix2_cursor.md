In-scope fixes from `verify1.md` are done. Summary:

**Pairing** — Empty guard dimension pairs use `inf` instead of `0.0`, so they fail the gate instead of passing.

**Bench** — Default path times real `MixedLoRALinear` forwards with `torch.cuda.synchronize()`; `--simulate` uses synthetic timing and sets `extra.mode` to `SIMULATED`. `clips_per_hour` scales by `num_streams`.

**Propose** — JSON fields must be real strings/integers/numbers (no `"16"` coercion).

**Round budget** — Pre-reserve at estimate via `charge(est)` before the job; reconcile to actual `h200_hours` on the `RunRecord`.

**stop_method** — `apply_stop_method` in `agent/stop_method.py`, called from `round.py` and `modal/_dispatch.train_job`.

**Modal dispatch** — `evaluate_lora` runs guards always, then style/action/camera by inferred or explicit LoRA kind (not all three every time).

| Item | Fixed | File |
|------|-------|------|
| Pairing fail-closed (missing guard pairs) | yes | `agent/pairing.py`, `agent/gate.py` |
| Bench real forward + CUDA sync; `--simulate` → SIMULATED | yes | `serve/bench.py`, `modal/bench_app.py` |
| clips/hour includes `num_streams` | yes | `serve/bench.py` |
| Propose strict JSON types (no string/float coercion) | yes | `agent/propose.py` |
| Budget pre-reserve est + record actual | yes | `agent/round.py` |
| `stop_method` wired into training path | yes | `agent/stop_method.py`, `agent/round.py`, `modal/_dispatch.py` |
| Modal eval dispatch by metric/LoRA | yes | `modal/_dispatch.py` |
