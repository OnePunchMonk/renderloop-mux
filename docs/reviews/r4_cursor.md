## Council code review (defects only, severity ↓)

1. **high — `serve/patch.py` / `serve/loramux_layer.py` (e.g. 36–41, 79–82)**  
   `MixedLoRALinear.forward` requires `(x, seg_starts, seg_slots)` but upstream `CausalWanModel` calls `nn.Linear` as `self.q(x)` only (`third_party/Self-Forcing/wan/modules/causal_model.py:79–82`).  
   **Failure:** `TypeError` on first student forward after `attach_mixed_lora()` (bench, eval, parity).  
   **Fix:** Thread-local / module-attached batch context with default solo segments, or monkey-patch the causal block to pass `seg_*`; alternatively merge LoRA into base for inference.

2. **high — `serve/patch.py:14–17`, `train/_common.py:21–25`**  
   Student patches `cross_attn` layers; trained PEFT adapters only target diffusers `attn1`/`attn2` naming mapped to **self**-attn + FFN, not separate cross-attn keys in safetensors.  
   **Failure:** `KeyError` in `AdapterPool.slot_tensors` on cross-attn forwards even if (1) is fixed.  
   **Fix:** Patch only modules that exist in the adapter state dict (mirror `LORA_TARGET_MODULES`).

3. **high — `eval/generate.py:69–82`, `serve/student.py:287–304`**  
   Student path `pool.load(...)` never drives LoRA during `generate_latents_clip` / `forward_chunk_batch` (no `seg_slots`, B=1 sequential rows).  
   **Failure:** Student+LoRA eval and C2 transfer ratio measure **base** weights; promotions are bogus.  
   **Fix:** Solo rollout: set context `seg_starts=[0,1]`, `seg_slots=[slot]` (or merge adapter) before each generate.

4. **high — `eval/generate.py:11–12, 56–60`**  
   `HEIGHT = 832`, `WIDTH = 480` inverts SPEC **480×832**; student latents stay `60×104` for correct orientation.  
   **Failure:** Teacher vs student compared at mismatched aspect/resolution.  
   **Fix:** `HEIGHT, WIDTH = 480, 832`.

5. **high — `serve/student.py:188–195`, vs `causal_inference` KV roll**  
   `rewind_kv_window` only shrinks `global_end_index` / `local_end_index`; K/V tensor bytes are untouched.  
   **Failure:** With `StalenessPolicy.RECOMPUTE`, post-switch chunks attend to **wrong** cached states.  
   **Fix:** Zero or roll the last `window_frames * 1560` token slots like upstream local-attn roll (`wan/modules/causal_model.py:206–235`).

6. **high — `serve/student.py:198–283`**  
   `forward_chunk_batch` ignores `ScheduledBatch.seg_starts` / `seg_slots` and runs **one stream at a time** with batch size 1.  
   **Failure:** `loramux_mixed` bench and `build_parity_runners` “mixed” path do not exercise mixed LoRA batching; C3 throughput/parity claims are invalid.  
   **Fix:** Batched generator pass with per-row KV (or document merge-only) and propagate `seg_*` into patched layers.

7. **high — `modal/_dispatch.py:76–78`**  
   `fit_probe(train_frames)` omits labels; `eval/style_probe.py:75–76` requires ≥2 classes.  
   **Failure:** Env eval crashes on first style probe fit.  
   **Fix:** Derive labels from captions/scene id before `fit_probe`.

8. **med — `modal/_dispatch.py:194–195`**  
   Parity suite `except NotImplementedError: pass` drops all `parity_psnr` scores.  
   **Failure:** `agent/gate.py:46–55` treats missing parity as hard fail—silent skip looks like bad LoRA, not broken harness.  
   **Fix:** Re-raise or record explicit failure scores; don’t swallow.

9. **med — `serve/bench.py:337–342`**  
   `clips_per_hour` uses `chunks_measured / num_chunks` as “clips per stream” while the inner loop resets at 8 chunks but **never clears** per-stream KV between logical clips.  
   **Failure:** Throughput metric mixes partial rollouts and overstated clips/hour.  
   **Fix:** Reset `row_kvs` each clip (8 chunks) and count completed clips only.

10. **med — `train/dpo.py:122`, `common/types.py:15`**  
    DPO uses `spec.lr` default **1e-4**; SPEC LoRA 2 lr is **1e-5**.  
    **Failure:** Unstable / off-spec preference training unless `extra['lr']` is always set.  
    **Fix:** Default `1e-5` when `method=="dpo"`.

11. **med — `modal/eval_app.py:18–25`, `modal/bench_app.py:18–22`**  
    Images lack Self-Forcing tree, `omegaconf`, and full diffusers stack for student.  
    **Failure:** Remote student eval/bench fails at import/checkpoint despite local `third_party/Self-Forcing`.  
    **Fix:** Bake vendored Self-Forcing + deps into the image; mount checkpoints.

12. **low — `serve/student.py:141–148`**  
    Warped denoise list is hardcoded to `DEFAULT_DENOISING_STEPS` instead of `args.denoising_step_list` from yaml (values match today).  
    **Failure:** Config drift breaks step schedule silently.  
    **Fix:** Read merged OmegaConf list like `pipeline/causal_inference.py:27–31`.

**SELF_FORCING_NOTES.md** matches upstream on `num_frame_per_block=3`, `denoising_step_list [1000,750,500,250]`, `frame_seq_length=1560`, KV layout, and module names; the integration gap is **how** RenderLoop-Mux calls those modules (items 1–6), not the upstream constants.
