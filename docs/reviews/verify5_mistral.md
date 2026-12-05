All files read. Here is the verification pass.

## 1) r4 findings vs current code / fix5 claims

| # | Finding (review) | Status | Evidence |
|---|---|---|---|
| cursor 1 / mistral 1 | `MixedLoRALinear.forward` uncallable by upstream `self.q(x)` | **Verified fixed** | `serve/lora_context.py:13-42` (ContextVar + defaults), `serve/loramux_layer.py:54-61` (falls back to `active_segment_tensors`), `serve/student.py` (context set in `forward_chunk_batch` ~L300 and solo rollout ~L370) |
| cursor 2 | cross-attn patch → KeyError | **Moot/verified OK** | `serve/patch.py:17-21` patches self/cross/ffn; `serve/peft_remap.py:23-26` maps cross_attn→`attn2.*`; `train/_common.py:20-24` targets include `attn2.*`, so safetensors keys exist |
| cursor 3 / mistral 4 | student eval never applies LoRA | **Verified fixed** | `eval/generate.py:76-93` passes `pool_slot`; `serve/student.py` `generate_latents_clip(pool_slot=...)` wraps rollout in `lora_segment_context([0,1],[slot])` |
| cursor 4 / mistral 3 | HEIGHT/WIDTH swapped | **Verified fixed** | `eval/generate.py:11-12` `HEIGHT=480, WIDTH=832` |
| cursor 5 / mistral 7 | `rewind_kv_window` stale KV/offsets | **Verified fixed** | `serve/student.py:199-216` zeroes K/V slots, rewinds indices, pops `latent_chunks`, decrements `current_start_frame` |
| cursor 6 / mistral 5 | no real batching | **Verified fixed** | `serve/student.py` `forward_chunk_batch` builds `[B,T,C,H,W]` batch, cat/scatter KV, segment context |
| cursor 7 / mistral 12 | `fit_probe(train_frames)` no labels | **Verified fixed** | `modal/_dispatch.py:77-80` derives labels from captions/BIOMES, calls `fit_probe(train_frames, labels=labels)` |
| cursor 8 | parity `NotImplementedError` swallowed | **Verified fixed** | `modal/_dispatch.py:194-215` records explicit `parity_psnr=0.0` (gate fails closed) |
| cursor 9 / mistral 11 | bench KV grows unbounded, clips/hour wrong | **Verified fixed** | `serve/bench.py:299-306` `row_kvs.clear()` each 8-chunk clip |
| cursor 10 | DPO lr default 1e-4 | **Verified fixed** | `train/dpo.py:39-41` `DEFAULT_LR=1e-5`, used at :124 |
| cursor 11 | Modal images lack Self-Forcing/omegaconf | **NOT fixed** | `modal/eval_app.py:18-25`, `modal/bench_app.py:18-22` — no vendored tree, no omegaconf/einops; remote student path still broken (MED) |
| cursor 12 | denoise list hardcoded | **NOT fixed** | `serve/student.py:141-148` still `DEFAULT_DENOISING_STEPS` (LOW; values match config today) |
| mistral 2 | heldout prompts in agent rounds | **Verified fixed** | `modal/_dispatch.py:147-153` `_val_prompt_texts` uses train split |
| mistral 6 | parity RNG mismatch | **Verified fixed** | per-row persistent `noise_gen` (`serve/student.py:70,218-222`) — same schedule as solo |
| mistral 8 | $50 cap only post-hoc | **Verified fixed** | `agent/round.py:99-107` pre-launch check on actual spend; `run_three_rounds` re-checks per round |
| mistral 9 | merge_and_swap no-op | **Verified fixed** | `serve/bench.py:195-215` wraps `MixedLoRALinear.base`, raises if empty |
| mistral 10 | peak VRAM includes warm-up | **Verified fixed** | `serve/bench.py:285-289` reset at warm/measure boundary |
| mistral 13 | `data/render.py` portrait | **Verified fixed** | `data/render.py:24-25` `WIDTH=832, HEIGHT=480` |

No new HIGH bugs found. Watch item (not HIGH): `forward_chunk_batch` takes `current_start`/indices from `rows[0]` for the whole batch — divergent per-row state under mixed RECOMPUTE switches would misalign, but default policy is `keep` and bench/parity keep rows in sync.

## 2) Style-probe handoff

Yes. `modal/_dispatch.py:77-80` calls `fit_probe(train_frames, labels=labels)`; `eval/style_probe.py:75` now has required `labels` arg with `LABEL_BASE/LABEL_RENDERED` and raises `ValueError` if `<2` classes. Handoff is consistent.

## 3) SELF_FORCING_NOTES.md vs upstream

| Claim | Verdict | Upstream evidence |
|---|---|---|
| `num_frame_per_block: 3` | OK | `configs/self_forcing_dmd.yaml:47` |
| block-multiple assert | OK | `pipeline/causal_inference.py:76-77` |
| `num_output_frames=21` default | OK | `inference.py:33-34` |
| latents `[B,T,16,60,104]` | OK | `inference.py:161-162`; `self_forcing_dmd.yaml:39-44` |
| `denoising_step_list [1000,750,500,250]`, warp | OK | `self_forcing_dmd.yaml:7-12`; warp map `causal_inference.py:27-31` |
| context pass at `context_noise=0` | OK | `configs/default_config.yaml:10`; `causal_inference.py:188-235` |
| `height: 480, width: 832` | OK | `configs/default_config.yaml:18-19` |
| KV dicts `k,v,global_end_index,local_end_index`; `[B,kv_cache_size,12,128]`; `local_attn_size*1560` else 32760 | OK | `causal_inference.py:283-296` |
| `frame_seq_length=1560` | OK | `causal_inference.py:34` |
| cross-attn cache `{k,v,is_init}`, len 512 | OK | `causal_inference.py:306-311` |
| local-attn KV roll | OK | `wan/modules/causal_model.py:206-235` |
| `CausalWanModel` at :369 | Minor cite drift — class is at **:367** (369 is docstring) | `causal_model.py:367` |
| `blocks.i.self_attn.{q,k,v,o}` :79-82; `ffn.0/ffn.2` :276-278 | OK | `causal_model.py:79-82, 276-278` |
| cross_attn inherits `WanT2VCrossAttention`, Linears at model.py:120-123 | OK (Linears in parent `WanSelfAttention` :101, inherited by `WanT2VCrossAttention` :159) | `wan/modules/model.py:101,120-123,159` |
| ckpt load `state_dict['generator']` | OK | `inference.py:69-71` |
| base weights `wan_models/Wan2.1-T2V-1.3B/` | OK | `utils/wan_wrapper.py:127-128` |
| `checkpoints/self_forcing_dmd.pt` (HF gdhe17/Self-Forcing) | Consistent with `serve/student.py` default; HF existence not verifiable offline | — |

## 4) Remaining HIGH defects

None. Open non-HIGH: cursor #11 (Modal images, MED), cursor #12 (hardcoded denoise list, LOW).

**Verdict: READY FOR GPU SMOKE TEST — yes** for local serve/eval/agent paths (all HIGHs closed, probe handoff wired, upstream constants verified); remote Modal student eval/bench still needs the vendored Self-Forcing image fix before those endpoints run.
