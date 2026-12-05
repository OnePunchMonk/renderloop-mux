All files read and cross-checked against `third_party/Self-Forcing`. Here is the review.

## Council code review — RenderLoop-Mux (defects only, most severe first)

1. **HIGH — MixedLoRALinear is never actually callable: seg plumbing missing.** `patch_dit_linears` replaces DiT linears with `MixedLoRALinear`, whose `forward(x, seg_starts, seg_slots)` (`serve/loramux_layer.py:39`) requires two extra args, but the CausalWan DiT calls `self.q(x)` with one arg, and nothing anywhere binds `ScheduledBatch.seg_starts/seg_slots` to the module (no hook, no partial; grep confirms `seg_starts` is only built, never passed). Every patched forward — bench, parity, student eval — raises `TypeError`. Fix: register a forward pre-hook or wrap with a segment-context (contextvar/threading.local) that `forward_chunk_batch` sets per call.

2. **HIGH — Test-split leak into agent gating.** `modal/_dispatch.py:144` (`_heldout_prompt_texts`) evaluates agent rounds on `.heldout` prompts — the SPEC's final-test set — while every `eval/*` `evaluate()` defaults `split="val"`. Held-out prompts are thus stored as val scores and drive `gate()`/proposer. Fix: add a val split of the train prompts for rounds; reserve heldout for final eval with `split="test"`.

3. **HIGH — Teacher eval resolution swapped.** `eval/generate.py:14-15` sets `HEIGHT=832, WIDTH=480`, but SPEC/Self-Forcing use 480×832 (H480×W832; student latents are 60×104). Teacher clips render at the wrong aspect, so teacher-vs-student transfer ratios are measured on mismatched geometry. Fix: `HEIGHT=480, WIDTH=832`.

4. **HIGH — Student eval never applies the LoRA.** `eval/generate.py:73-80` loads the adapter into the pool but calls `generate_latents_clip`, which takes no slot/adapter argument; the loaded LoRA is silently unused, so student-LoRA scores would equal base. Fix: pass slot/seg info through the rollout (depends on fix 1) or raise `NotImplementedError`.

5. **HIGH — "loramux_mixed" never batches rows; C3 is unmeasurable.** `forward_chunk_batch` (`serve/student.py:235`) loops streams sequentially with batch size 1, and the layer's claimed gather+bmm is a per-segment Python loop. `loramux_mixed` therefore issues the same number of forwards as `group_by_adapter` — no 1.3× clips/hour speedup can appear. Fix: build one `[B,T,C,H,W]` batch per chunk and drive segments through `MixedLoRALinear` via fix 1.

6. **MED — Parity RNG mismatch invalidates PSNR.** `build_parity_runners.mixed` reseeds per chunk (`seed + chunk_index`, `student.py:263`) while `solo` uses one generator across all blocks (`student.py:366`). From chunk 1 on, noise differs, so mixed-vs-solo latent diff/PSNR measures RNG divergence, not LoRA segmentation error. Fix: identical generator schedule in both paths.

7. **MED — KV `recompute` staleness policy is broken.** `rewind_kv_window` (`student.py:170-178`) rewinds `global/local_end_index` but not `row.current_start_frame` or `latent_chunks`, so the recomputed window is written at stale offsets (`current_start` stays advanced) — positions and cache disagree after an adapter switch. Fix: also decrement `current_start_frame` by `chunk_frames` and drop the last latent chunk.

8. **MED — $50 hard cap enforced only after spend.** `agent/round.py:100-107` checks the LLM-proposed `est_h200_hours`; actual hours are known only after the run, and the over-cap `RuntimeError` (`round.py:128-135`) fires after the GPU hours were already consumed and recorded. Fix: reserve conservatively and re-check before launching each subsequent round; treat actuals, not estimates, as the cap input.

9. **MED — merge_and_swap silently no-ops.** In `bench.py:283-287` the merge fn is built from `rt.attach_mixed_lora(pool)` names; `PeftMergeIntoBase.__init__` skips anything that isn't `nn.Linear`, and the modules are now `MixedLoRALinear` — so `_linears` is empty, `merge_fn` returns without merging, no error. The merge_and_swap baseline silently benchmarks base weights. Fix: wrap `mod.base` when the module is `MixedLoRALinear`, or raise if `_linears` is empty.

10. **MED — Bench peak VRAM includes warm-up.** `bench.py:262` calls `_reset_peak_vram()` before the 2-min warm-up, so `peak_vram_gb` covers warm-up + measure, not the SPEC's 10-min measure window. Fix: reset peak stats at the warm/measure boundary.

11. **MED — Bench loop grows KV cache without bound.** The `while elapsed_ms < total_ms` loop (`bench.py:290-306`) never resets `row_kvs`/`current_start_frame` per clip cycle; after ~21 chunks (32760 tokens) KV writes exceed `kv_cache_size` and real GPU runs crash. Fix: reset rows every `num_chunks` chunk-steps.

12. **MED — Env style probe wiring crashes / is unlabeled.** `modal/_dispatch.py:73-75` calls `fit_probe(train_frames)` with `labels=None`; `fit_probe` then treats each `[T,H,W,3]` array as a `(frames, label)` pair and does `int(p[1])` on a uint8 frame → `TypeError`. Env style metric can never run. Fix: define labels (e.g., scene class) and pass them, or raise `NotImplementedError`.

13. **LOW — `data/render.py:24-25` WIDTH=480/HEIGHT=832** renders portrait clips, transposed vs the 60×104 latent grid (480×832) the student and teacher expect; training latents would be shape-mismatched. Fix: swap to match SPEC.

Verified correct (no defect): DPO loss sign/β matches SPEC (`train/dpo.py:158`); SFT flow target `noise − latents` and logit-normal t (`train/_common.py:139-158`); GRPO reward command/flow sign conventions are self-consistent; gate thresholds (`CI_lo>0`, gain≥margin, guard drop<2% fail-closed with `inf`, parity≥40) match SPEC; `Memory.read` enforces `created_round < round_t` + val-only; bootstrap is paired percentile CI, n=10000; `train_job` raises `NotImplementedError` for GRPO rather than faking; PEFT scale resolves to alpha/r; `peft_remap` key mapping matches diffusers Wan names and the CausalWan `blocks.N.{self_attn,cross_attn,ffn}` structure confirmed in `third_party/Self-Forcing/wan/modules/causal_model.py`.
