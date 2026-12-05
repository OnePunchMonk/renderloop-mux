All three MISTRAL items are fixed and verified by full re-read (shell/py_compile is blocked by the approval callback in this session, as noted in `fix2_mistral.md`, so verification was done by re-reading the final files end to end).

What changed:

1. **Early stop (`stop_method`)** — new `EarlyStopper` in `train/_common.py` implementing the three `ALLOWED_STOP_METHODS` from `agent/propose.py`: `steps` (no early stop), `val_plateau` (val metric every `val_eval_every` steps, stop after `val_plateau_patience` non-improving evals), and `budget` (wall-clock vs `h200_budget_hours`). `train/sft.py` and `train/dpo.py` now carve a 10% val slice out of the train data (never the held-out 30), compute a no-grad val loss/DPO loss, and break on `should_stop`.
2. **120/30 split** — `load_env_dataset` in `train/_common.py` now defaults to `split="train"` and enforces exactly 150 captions, selecting the deterministic 120 train / 30 held-out via the same `SPLIT_SEED` permutation as `data/prompts.py`; training only ever sees the train split.
3. **Style probe persistence** — `eval/style_probe.py` gains `fit_probe(train_frames, labels=None, out_path=None) -> str` (CLIP features → `StyleProbe`, pickled, path returned) and `load_probe(path) -> StyleProbe`, matching the dispatch usage `path = fit_probe(train_frames)` → `evaluate(..., probe=load_probe(path))`.

| item | fixed | file |
|---|---|---|
| sft/dpo ignore `stop_method` → early stop (val_plateau with patience / budget / steps) via `EarlyStopper` | yes | train/_common.py, train/sft.py, train/dpo.py |
| env dataset loads all captions → enforce deterministic 120/30 split, train on train split only | yes | train/_common.py |
| missing `fit_probe(train_frames)->path` / `load_probe(path)` for dispatch | yes | eval/style_probe.py |
