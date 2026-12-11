# RenderLoop-Mux v2 — Technical Report (ported template)

All result cells are intentionally **TBD** until GPU execution. Nothing below is measured data.

## Claims (v2 blueprint C1–C4)

| Claim | Gate | Result | 95% CI (10k paired bootstrap, 60 prompts) |
|---|---|---|---|
| C1 specialist quality | >= +3 pts (CI > 0), VBench drop < 2% | TBD | TBD |
| C2 distillation transfer | transfer ratio >= 0.5 (only if teacher passes C1) | TBD | TBD |
| C3 serving + staleness | loramux >= 1.25x @ K>=16, parity PSNR >= 40 dB; 1-pass recompute wins | TBD | n/a |
| C4 skill evolution | S* > S0, 0 regressions, z >= 1.5, transfers to 2nd LLM | TBD | n/a |

## v1 → v2 fixes applied (9 items)

| # | Fix | Status in main repo |
|---|---|---|
| 01 | K=4..32 sweep + torch._grouped_mm + merge-and-swap bench | serve/loramux_grouped.py, serve/bench_parity_v2.py |
| 02 | 16h/$83 Full + 11h/$55 Lean tracks, unpinned H200 | modal_apps/v2_app.py |
| 03 | DPO beta calibration + separate eval VLM + Cohen's kappa | train/_v2_enhancements.py, eval/evaluate_v2.py |
| 04 | Flow-GRPO-Fast + RANSAC RAFT + magnitude band + sign check | train/_v2_enhancements.py |
| 05 | Scene-level split + CLIP-I/DINOv2 + entity preservation | eval/style_dino.py, data/threejs_scenes_v2/ |
| 06 | alpha-sweep + 4-timestep control for C2 | train/_v2_enhancements.py |
| 07 | 60 prompts x 1 seed + prompt-clustered bootstrap | eval/bootstrap.py |
| 08 | AgentAssemble two-loop skill evolution | agent/evolve_skill.py, agent/skills/POSTTRAIN_SKILL.md |
| 09 | clean-forcing LoRA key remap + dummy unit test | serve/key_remap_v2.py |

## Serving benchmark (1x H200, Zipf s=1.1, 16-32 streams, 2 min warm-up + 10 min timed)

| Config (K=4/8/16/32) | clips/h | p50/p95 ms | VRAM | parity |
|---|---|---|---|---|
| group-by-adapter | TBD | TBD | TBD | ref |
| merge-and-swap | TBD | TBD | TBD | TBD |
| loramux (_grouped_mm) | TBD | TBD | TBD | >= 40 dB? |
| CUDA graphs (stretch) | TBD | TBD | TBD | >= 40 dB? |

## Mid-rollout history staleness (25% of streams switch once)

| Policy | extra cost | continuity | post-switch accuracy |
|---|---|---|---|
| A. keep stale KV | 0x | TBD | TBD |
| B. 1-pass recompute | ~0.25x chunk | TBD | TBD |
| C. hard reset | 0x | TBD | TBD |

## C2 diagnostic decomposition

- alpha-sweep (0.5..2.5) at student inference: TBD
- 4-timestep-matched teacher SFT control: TBD
- optional AlayaRenderer-Flash CFG=1.0 style-control test: TBD

## Kill switches / negative results

- Day-3: loramux < 1.15x at K=16 -> stop kernel work, publish H200 roofline analysis.
- C2 ratio < 0.5 -> headline pivots to "distillation erases teacher LoRAs" with decomposition.
- Any C1 CI including 0 -> reported honestly as a negative result with failure-cluster breakdown.
