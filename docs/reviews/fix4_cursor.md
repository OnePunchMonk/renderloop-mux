Round 4 is complete. Summary:

### Task A — Documentation
- Removed `docs/HANDOFF.md`.
- Added `README.md` (summary, C1–C3, layout, status + issue #1).
- Added `docs/MOTIVATION.md` (gap framing, related work with arXiv ids, repo-only prior work).

### Task B — Self-Forcing wiring
- **`docs/SELF_FORCING_NOTES.md`** — chunk size 3, 4 denoise steps, 480×832 / 60×104 latents, KV layout, `CausalWanModel` Linear names, checkpoint loading.
- **`serve/student.py`** — `StudentRuntime.load`, per-stream KV, `forward_chunk_batch`, KV rewind for `recompute`, generation and parity runners.
- **`eval/generate.py`** — student path via Self-Forcing.
- **`serve/scheduler.py`** — `run_chunk_step` + no raise on recompute policy.
- **`serve/bench.py`** — measured path (no early `NotImplementedError`); real chunk forward; `PeftMergeIntoBase` merges into causal DiT weights under `torch.no_grad()`.
- **`serve/parity.py`** — `run_parity_suite` → `parity_psnr` scores.
- **`serve/patch.py`** + **`serve/peft_remap.py`** — `blocks.*.self_attn|cross_attn|ffn` matching and diffusers PEFT key map.
- **`train/_data_slice.py`** — shared `all` / `half` / `quarter` / `0.5` / `0.25`; proposer schema + trainers updated.
- **`modal/_dispatch.py`** — `DispatchModalRunner.train_and_eval` (train → teacher/student eval → parity → hours).

Upstream clone is in `third_party/Self-Forcing` (gitignored). GPU runs still need CUDA, `wan_models/Wan2.1-T2V-1.3B`, and `self_forcing_dmd.pt`.

| Item | Status | Files |
|------|--------|-------|
| Reframe docs | done | `README.md`, `docs/MOTIVATION.md` |
| Self-Forcing notes | done | `docs/SELF_FORCING_NOTES.md` |
| Student load/generate | done (blocked without GPU assets) | `eval/generate.py`, `serve/student.py` |
| Chunk forward + KV recompute | done | `serve/scheduler.py`, `serve/student.py` |
| Bench + merge-and-swap | done (blocked without GPU assets) | `serve/bench.py` |
| Parity suite | done (blocked without GPU assets) | `serve/parity.py` |
| DiT patch + PEFT remap | done | `serve/patch.py`, `serve/peft_remap.py` |
| `data_slice` + ModalRunner | done | `agent/propose.py`, `train/_data_slice.py`, `modal/_dispatch.py` |
| Flow-GRPO / full GPU validation | blocked | `modal/_dispatch.py`, issue #1 |

Full table: `docs/reviews/fix4_cursor.md`.
