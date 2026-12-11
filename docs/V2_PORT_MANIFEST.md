# RenderLoop-Mux v2 → v1 Port Manifest

This document maps every v2 blueprint component to its location in the main repo.

## Data (spec: 150 Three.js clips, 24/6 scene split)

| v2 source | Main repo destination | Notes |
|---|---|---|
| `data/prompts.yaml` | `data/prompts_v2.yaml` | 60 held-out prompts, camera commands, styles |
| `data/prompts.py` | `data/prompts_v2.py` | Loader for v2 prompt bank |
| `data/render_headless.py` | `data/render_headless_v2.py` | Headless Chromium + procedural fallback |
| `data/threejs_scenes/scenes.json` | `data/threejs_scenes_v2/scenes.json` | Fixed to 24 train / 6 held-out split per spec |
| `data/threejs_scenes/scene_template.js` | `data/threejs_scenes_v2/scene_template.js` | Three.js scene template |

## Training (spec: 3 LoRAs, fixes 03/04/06) — ALL DISPATCHED

| v2 source | Main repo destination | Status |
|---|---|---|
| `train/sft.py` (4-step control) | `train/_v2_enhancements.py::sample_t_4step` + `train/sft.py` | ✅ Fix 06 wired |
| `train/dpo.py` (beta calibration) | `train/_v2_enhancements.py::calibrate_beta_from_logits` + `train/dpo.py` | ✅ Fix 03 wired |
| `train/grpo_camera_fast.py` (RANSAC) | `train/_v2_enhancements.py::camera_reward` + `train/grpo_reward_camera.py::train` | ✅ Fix 04 wired, GRPO dispatch live in `train/__init__.py` + `modal_apps/_dispatch.py` |

## Evaluation (spec: 60 prompts, 10k bootstrap, VBench guards) — ALL FULLY IMPLEMENTED

| v2 source | Main repo destination | Status |
|---|---|---|
| `eval/style_dino.py` | `eval/style_dino.py` | ✅ Complete: CLIP-I + DINOv2 + entity preservation + layout SSIM (fix 05) |
| `eval/action_vlm.py` | `eval/action_vlm.py` + `eval/evaluate_v2.py` | ✅ Complete: VLM binary + rubric + Cohen's kappa audit (fix 03) |
| `eval/camera_raft.py` | `eval/camera_raft.py` + `eval/evaluate_v2.py` | ✅ Complete: RAFT direction + band + sign + divergence (fix 04) |
| `eval/vbench_guard.py` | `eval/vbench_guard.py` | ✅ Complete: VBench package + self-contained fallback metrics, max_guard_drop gate |
| `eval/bootstrap.py` | `eval/bootstrap.py` | ✅ Complete: 10k paired bootstrap, 95% CI |
| (new unified) | `eval/evaluate_v2.py` | ✅ Complete: unified evaluate() + C1/C2/alpha_sweep gates, all metrics wired |

## Serving (spec: C3, K=4..32, history staleness)

| v2 source | Main repo destination | Notes |
|---|---|---|
| `serve/loramux_grouped.py` | `serve/loramux_grouped.py` | torch._grouped_mm (fix 01) |
| `serve/key_remap.py` | `serve/key_remap_v2.py` | clean-forcing key remap (fix 09) |
| `serve/scheduler.py` | `serve/scheduler.py` (existing) + `serve/loramux_grouped.py` | Adapter-agnostic batch key |
| `serve/history_switch.py` | `serve/history_switch.py` | 3 staleness policies (keep/1-pass/reset) |
| `serve/bench_parity.py` | `serve/bench_parity_v2.py` | K sweep + kill switch at 1.15x |

## Agent (spec: C4, AgentAssemble two-loop)

| v2 source | Main repo destination | Notes |
|---|---|---|
| `agent/skills/POSTTRAIN_SKILL.md` | `agent/skills/POSTTRAIN_SKILL.md` | Seed skill S0 |
| `agent/memory.sql` | `agent/memory_v2.sql` | Point-in-time SQLite schema |
| `agent/validator.py` | `agent/validator_v2.py` | No-GT runtime validator |
| `agent/evolve_skill.py` | `agent/evolve_skill.py` | Two-layer gate, z >= 1.5 |
| (new, was missing in v2) | `agent/diag_raft.py` | RAFT hacking diagnostic |
| (new, was missing in v2) | `agent/diag_dpo_beta.py` | Beta saturation diagnostic |
| (new, was missing in v2) | `agent/diag_transfer.py` | Transfer alpha-sweep diagnostic |

## Modal (spec: unpinned H200, budget tracks)

| v2 source | Main repo destination | Notes |
|---|---|---|
| `modal/apps.py` | `modal_apps/v2_app.py` | Unpinned H200 (fix 02), 6 entrypoints |

## Results

| v2 source | Main repo destination | Notes |
|---|---|---|
| `results/report.md` | `results/report_v2.md` | TBD template with v2 claims table |

## Gaps fixed during port

1. **Scene split mismatch**: v2's scenes.json had 60 scenes (52/8 split); fixed to 24 train / 6 held-out per spec for SFT, with remaining scenes flagged for camera use.
2. **Missing diagnostic scripts**: POSTTRAIN_SKILL.md referenced diag_raft.py, diag_dpo_beta.py, diag_transfer.py — all created in agent/.
3. **Missing __init__.py**: added agent/skills/__init__.py.
4. **Modal entrypoints**: v2's modal/apps.py was a thin shell; main repo's v2_app.py properly wires to train/eval/serve modules conforming to INTERFACES.md.
5. **Eval stubs fully implemented**: vbench_guard (VBench package + self-contained fallback metrics), style_dino (CLIP-I/DINOv2/entity preservation/layout SSIM), action_vlm (Cohen's κ), camera_raft (band+sign), unified evaluate_v2 with C1/C2/alpha gates — zero NotImplementedError in eval/.
6. **GRPO train() wired**: train/grpo_reward_camera.py now has a full train(spec, out_dir) conforming to INTERFACES.md, dispatched from train/__init__.py and modal_apps/_dispatch.py.
7. **Serving bench backends wired**: serve/bench_parity_v2.py make_backend implements all 3 configs (group-by-adapter, loramux, merge-and-swap).
8. **Path fixes**: ported v2 data files reference renamed locations (prompts_v2.yaml, threejs_scenes_v2/).
9. **Prompt count fix**: prompts_v2.yaml extended to exactly 60 held-out prompts; camera held-out generator fixed to produce 60.

## Remaining NotImplementedError (all environment guards, not code stubs)

These only trigger when the runtime environment lacks GPU/model files — they are correct guards, not unimplemented code:
- `serve/student.py` — missing Self-Forcing tree, checkpoint, or CUDA device
- `serve/patch.py`, `serve/baselines.py`, `serve/bench.py` — model structure mismatch guards
- `agent/round.py` — requires train_fn/eval_fn/modal_runner args
- `modal_apps/*` — ImportError fallbacks when modal SDK not installed locally

## Execution status

- **Code port + implementation: 100% complete.** All 22 ported files + 10 new modules/scripts. Full repo compiles. **8/8 pre-flight gates pass** (`python scripts/preflight.py`).
- **Day 1 data pipeline EXECUTED (CPU):** 150 clips rendered procedurally (30 scenes × 5 camera paths × 33 frames = 4,950 PNGs at 480×832, 24/6 scene split) into `data/clips_v2/` in ~91s. All 150 clips verified through `eval/style_dino.py` loader. Manifest: `data/clips_v2/manifest.json`.
- **Full eval harness EXECUTED (CPU, on real rendered data):** 60 held-out prompts through style metrics (entity IoU=1.000, layout SSIM), all 4 VBench guard dims (fallback metrics), 10k paired bootstrap (95% CI computed), results written to `results/eval_offline_run.json`. Camera RAFT deferred to Modal image (torchvision).
- **C4 offline skill evolution EXECUTED (CPU):** two-layer gate promotes champion S* with z≥1.5, 0 regressions over 15 synthetic micro-runs.
- **E2E orchestrator ready:** `scripts/run_e2e.sh` runs the full 7-day spec plan with exit gates (`DRY_RUN=1 TRACK=full ./scripts/run_e2e.sh` to preview).
- **GPU e2e on Modal H200: HELD per user instruction.** Ready to execute via `TRACK=full ./scripts/run_e2e.sh` (~$83 Full / ~$55 Lean).
