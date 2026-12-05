Summary of changes aligned with the r4 review priorities (only `serve/`, `agent/`, `modal/`, `eval/generate.py`).

### Highlights
- **`serve/lora_context.py`**: `ContextVar` segment context; `MixedLoRALinear.forward(x)` reads it when `seg_*` are omitted (upstream `self.q(x)` works).
- **`forward_chunk_batch`**: Batched `[B,T,C,H,W]` forward, shared KV cat/scatter, segment context from `ScheduledBatch`, per-row `noise_gen` (same RNG schedule as solo).
- **`rewind_kv_window`**: Zeros KV slots, rewinds indices, drops last latent chunk, decrements `current_start_frame`.
- **Eval / dispatch / bench / budget**: Student LoRA slot, 480×832 teacher, train prompts for agent rounds, merge into `MixedLoRALinear.base`, clip KV + measure-window peak VRAM, actual spend cap.

| Item | Fixed | File |
|------|-------|------|
| MixedLoRALinear segment context (contextvar from `forward_chunk_batch`) | yes | `serve/lora_context.py`, `serve/loramux_layer.py`, `serve/student.py` |
| Real batched chunk forward across streams | yes | `serve/student.py` |
| Student eval applies LoRA (`pool_slot` + segment context) | yes | `eval/generate.py`, `serve/student.py` |
| Teacher resolution H480×W832 | yes | `eval/generate.py` |
| Parity RNG schedule identical to solo | yes | `serve/student.py` (`RowKV.noise_gen`, no `seed+chunk_index` reseed) |
| KV recompute offsets (tensor zero + frame/chunk rewind) | yes | `serve/student.py` |
| Bench KV reset per clip | yes | `serve/bench.py` |
| Peak VRAM reset at measure start | yes | `serve/bench.py` |
| `merge_and_swap` wraps `MixedLoRALinear.base` | yes | `serve/bench.py` |
| Val split for agent rounds (train prompts, not held-out) | yes | `modal/_dispatch.py` |
| Cap check on actuals before each launch | yes | `agent/round.py` |
| Parity `NotImplementedError` not silently dropped | yes | `modal/_dispatch.py` (explicit `parity_psnr=0` scores) |
| Env style probe labels for `fit_probe` | yes | `modal/_dispatch.py` |

**Not touched (per your scope):** `data/`, `train/`, `eval/style_probe.py`; also out of scope: Modal image bake, DPO default lr, `data/render.py` orientation, denoise list from yaml.
