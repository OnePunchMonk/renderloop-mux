(Codex council review, saved by orchestrator; see session for full text)
1 HIGH agent/round.py:122 gate never runs base, zero baselines, ignores VBench metrics, parity None allowed
2 HIGH serve/pool.py:256 _pad_lora_b crops PEFT B [out,r] output dim to r_max; pad rank dim only
3 HIGH serve/loramux_layer.py:47 seg boundaries count batch rows but [B,T,D] flattened to B*T; scale by T
4 HIGH serve/bench.py:169 never executes/waits step_ms; synthetic numbers; completed clips omit num_streams
5 HIGH train/dpo.py:64 never loads latents; winner/loser ids used as text cond; use shared prompt + 2 latent refs
6 HIGH agent/propose.py:65 no numeric bounds/types; negative est hours bypasses $50 cap; round.py:96 actual overruns unchecked
7 HIGH data/render.py:76 json.dumps keyframes -> string to JS; line 94 RGBA bytes to rgb24 ffmpeg
8 HIGH train/grpo_reward_camera.py:24 pan/tilt sign mapping inverted; center coords for divergence
9 HIGH modal/train_app.py:53 imports train.train / eval.evaluate but package __init__ empty; add dispatch
10 HIGH train/sft.py:54 CUDA generator passed to CPU randperm
11 MED serve/bench.py:100 mid-rollout switch applied before chunk 0; never exercised
12 MED agent/round.py:79 Score.run_id = lora_path vs generated run ids; replay finds nothing; enable FK
13 MED train/sft.py:49 lr from spec.extra not JobSpec.lr; data_slice/stop unused
