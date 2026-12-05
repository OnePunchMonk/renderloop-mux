Codex verification round 2: open items
CURSOR (serve/ agent/ modal/):
- serve/bench.py:188 times synthetic 2048 linear, not model. Real path must run the actual model chunk forward; until Self-Forcing is wired, raise NotImplementedError (no synthetic numbers on real path). --simulate stays labelled SIMULATED.
- agent/round.py:88/108 budget reservation not persisted; over-cap actual raises before add_run so cost lost. Persist reservation in memory DB; always record actual spend, then stop.
- modal/_dispatch.py:50 runs all metrics; carry lora kind from JobSpec.lora through run record into eval dispatch; base eval runs the metric of the LoRA it is compared to.
- serve/bench.py:221 merge_fn=None always raises; implement PEFT merge/unmerge into base weights for merge_and_swap.
- agent/pairing.py:47 bootstrap over prompt-seed rows; aggregate per prompt (mean over seeds) first.
- agent/pairing.py:102 nothing emits parity_psnr; parity collector lacks val/model filter. Have serve/parity.py write a parity Score (metric=parity_psnr, split=val, model=student) and filter by split/model.
- modal/_dispatch.py:58 env eval omits fitted style probe; fit probe once on train split frames, persist, load in dispatch.
MISTRAL (data/ train/ eval/):
- train sft.py:71 / dpo.py:116 ignore stop_method; implement early stop per JobSpec.extra['stop_method'] (val loss plateau / metric plateau) with patience.
- train/_common.py:54 env loads all captions; enforce 120/30 split, train on train split only.
- eval/style_probe.py:60 provide fit_probe(train_frames)->path and load_probe(path) used by dispatch.
