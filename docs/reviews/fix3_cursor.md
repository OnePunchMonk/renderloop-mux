Seven CURSOR findings from `verify2.md` are addressed: measured bench raises until Self-Forcing is wired; budget reservations live in SQLite and actual spend is always recorded before a cap stop; eval dispatch is keyed by `JobSpec.lora`; merge-and-swap has PEFT merge/unmerge; gating aggregates seeds per prompt before bootstrap; parity emits filtered `parity_psnr` scores; env style eval loads or fits the probe via dispatch.

| Item | fixed | file |
|------|-------|------|
| Real bench path: no synthetic 2048-linear timing; `NotImplementedError` until Self-Forcing; `--simulate` → `SIMULATED` | yes | `serve/bench.py` |
| Budget reservation persisted in memory DB; actual USD always on `RunRecord`, then cap stop | yes | `agent/memory.py`, `agent/round.py` |
| Eval dispatch: carry `JobSpec.lora` / `lora_kind`; base eval runs matching primary metric only (not all metrics) | yes | `modal/_dispatch.py`, `modal/eval_app.py`, `agent/round.py` |
| `merge_and_swap`: PEFT merge/unmerge via `PeftMergeIntoBase` | yes | `serve/bench.py` |
| Bootstrap inputs: mean over seeds per `prompt_id` before paired CI | yes | `agent/pairing.py` |
| `parity_psnr` scores (`split=val`, `model=student`); collector filters split/model | yes | `serve/parity.py`, `agent/pairing.py`, `agent/round.py` |
| Env style eval: fit/load fitted probe on train frames, persist under `persist_dir` | yes | `modal/_dispatch.py` |

**Note:** Env style probe fitting calls `eval.style_probe.fit_probe` / `load_probe` (MISTRAL item in `verify2.md`). Until those exist, env eval raises `NotImplementedError` with an explicit TODO instead of running without a probe.
