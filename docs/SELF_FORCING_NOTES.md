# Self-Forcing integration notes

Source: upstream `guandeh17/Self-Forcing` (cloned for inspection). Paths below are within that repository.

## Chunk size (latent frames)

- `configs/self_forcing_dmd.yaml` sets `num_frame_per_block: 3` (latent frames per AR block).
- `pipeline/causal_inference.py` uses `args.num_frame_per_block` (default 1 in `__init__` but overridden from config) and asserts generated frame counts are multiples of this block size (`causal_inference.py:76–77`).
- `inference.py` defaults `num_output_frames=21`; demo/inference latents shape `[B, T, 16, 60, 104]` (`inference.py:161–162`).

## Denoising steps / timesteps

- Few-step DMD config lists `denoising_step_list: [1000, 750, 500, 250]` with `warp_denoising_step: true` (`configs/self_forcing_dmd.yaml:7–12`).
- When warped, indices map through the flow scheduler timesteps (`pipeline/causal_inference.py:27–31`).
- Inner loop walks `denoising_step_list` per block, then a context pass at `args.context_noise` (default `0` in `configs/default_config.yaml:10`) (`pipeline/causal_inference.py:188–235`).

## Resolution and frame counts

- Default eval resolution `height: 480`, `width: 832` (`configs/default_config.yaml:18–19`).
- Latent grid `60×104` for 480p Wan VAE stride (`inference.py:161–162`, `image_or_video_shape` in `self_forcing_dmd.yaml:39–44`).
- Training shape uses 21 latent frames; longer clips extend by blocks.

## KV cache structure and per-chunk passing

- Per-transformer-block dicts with keys `k`, `v`, `global_end_index`, `local_end_index` (`pipeline/causal_inference.py:290–296`).
- Tensor shapes `[batch, kv_cache_size, 12, 128]` where `kv_cache_size = local_attn_size * frame_seq_length` if local attention is enabled, else `32760` (`pipeline/causal_inference.py:283–288`).
- `frame_seq_length = 1560` tokens per latent frame (`pipeline/causal_inference.py:34`).
- Cross-attention cache: per block `{k, v, is_init}` with text length 512 (`pipeline/causal_inference.py:306–311`).
- Each chunk calls `generator(..., kv_cache=kv_cache1, crossattn_cache=..., current_start=frame_index * frame_seq_length)`; after denoising, a timestep-`context_noise` forward appends clean context to KV (`pipeline/causal_inference.py:196–235`).
- Local-attention mode rolls cache tail when full (`wan/modules/causal_model.py:206–235`).

## Causal DiT class and Linear module names

- Model class: `CausalWanModel` (`wan/modules/causal_model.py:369`).
- Blocks: `blocks.{i}.self_attn.{q,k,v,o}` (`causal_model.py:79–82`).
- Cross-attn: `blocks.{i}.cross_attn.{q,k,v,o}` (inherits `WanT2VCrossAttention`, `model.py:120–123`).
- FFN: `blocks.{i}.ffn.0` and `blocks.{i}.ffn.2` (`causal_model.py:276–278`).
- Head / text / time MLPs also contain Linears but are outside PEFT targets in this project.

## Checkpoint loading

- `inference.py` loads `torch.load(checkpoint_path)` and `pipeline.generator.load_state_dict(state_dict['generator'])` (`inference.py:69–71`).
- Expected public weights: `checkpoints/self_forcing_dmd.pt` (HF collection `gdhe17/Self-Forcing`).
- Base Wan weights load from `wan_models/Wan2.1-T2V-1.3B/` via `WanDiffusionWrapper` (`utils/wan_wrapper.py:127–128`).

## RenderLoop-Mux usage

- `serve/student.py` mirrors the block loop with per-stream `RowKV` (batch size 1 per stream today).
- KV staleness `recompute` rewinds `global_end_index` / `local_end_index` by `window_frames * 1560` before the next chunk (`serve/student.py::rewind_kv_window`).
- PEFT keys from diffusers training map to `blocks.*` modules via `serve/peft_remap.py`.