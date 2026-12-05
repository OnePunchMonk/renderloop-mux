Codex verification round 1: 16 fixed, 1 correctly rejected, remaining:
NOT FIXED
- agent/pairing.py:91 missing guard pairs become 0.0 and pass guards (must fail closed)
- serve/bench.py:197 still simulated; clips/hour omits num_streams
- agent/propose.py strings/floats coerced; JSON types not enforced
- agent/round.py budget: actual cost checked only after job; then not recorded. Must pre-reserve est and record actual
- train/grpo_reward_camera.py:66 divergence uses top-left coords, must center
- stop_method validated but unused
NEW
- train/dpo.py: cached latents never moved to GPU; tensors in JobSpec.extra can't cross Modal; load latents from files in data_dir instead
- modal/_dispatch.py:30 runs camera eval on every prompt; dispatch by metric/LoRA
