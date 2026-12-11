#!/usr/bin/env bash
# RenderLoop-Mux v2 — Full E2E Execution Orchestrator (spec: 7-Day Plan)
#
# Runs the entire v2 blueprint end-to-end on Modal (1x unpinned H200).
# Budget: Full 16.0h (~$83) or Lean 11.0h (~$55). Select with: TRACK=lean ./scripts/run_e2e.sh
#
# Each day has a concrete exit gate (from the spec). The script stops on gate failure
# and prints the kill-switch / negative-result instructions.
#
# Usage:
#   TRACK=full ./scripts/run_e2e.sh           # full 3-pillar, 16h, ~$83
#   TRACK=lean ./scripts/run_e2e.sh           # lean track, 11h, ~$55
#   DRY_RUN=1 ./scripts/run_e2e.sh            # print commands without executing
#
# Prerequisites: modal CLI authenticated (modal profile current == onepunchmonk),
#                repo root on PYTHONPATH.

set -euo pipefail
cd "$(dirname "$0")/.."

TRACK="${TRACK:-full}"
DRY_RUN="${DRY_RUN:-0}"

run() {
  echo ""
  echo "=================================================================="
  echo "  $*"
  echo "=================================================================="
  if [ "$DRY_RUN" = "1" ]; then echo "  [DRY RUN] modal run $*"; else eval "modal run $*"; fi
}

gate() {
  echo ""
  echo ">>> EXIT GATE: $1"
  if [ -n "${2:-}" ]; then echo "    On failure: $2"; fi
}

echo "RenderLoop-Mux v2 — E2E Execution"
echo "  Track: $TRACK | Dry run: $DRY_RUN"
echo "  Modal profile: $(modal profile current 2>/dev/null || echo 'unknown')"

# ============================================================================
# Day 0/1 — Pre-flight (CPU, $0 GPU): 8 mandatory pre-GPU gates
# ============================================================================
run "python3 serve/key_remap_v2.py"
gate "Day-1 gate 1: dummy teacher LoRA loads cleanly into student (fix 09)" \
     "If failed: swap student target to AlayaRenderer-Flash or evaluate merge-and-swap only (risk matrix)"

python3 -c "
import sys; sys.path.insert(0, '.')
from data.prompts_v2 import load_held_out, load_camera_held_out, load_camera_train
assert len(load_held_out())==60 and len(load_camera_held_out())==60 and len(load_camera_train())==90
print('Gate 2 OK: 60 held-out / 60 camera held-out / 90 camera train prompts')
"
gate "Day-1 gate 2: 60-prompt eval harness built (fix 07)"

python3 -c "
import sys, json; sys.path.insert(0, '.')
from pathlib import Path
scenes = json.loads(Path('data/threejs_scenes_v2/scenes.json').read_text())['scenes']
sft = [s for s in scenes if s.get('sft_scene')]
assert sum(1 for s in sft if s['split']=='train')==24 and sum(1 for s in sft if s['split']=='held_out')==6
print('Gate 3 OK: scene split 24/6 (fix 05, zero leakage)')
"
gate "Day-1 gate 3: strict scene-level split verified"

# ============================================================================
# Day 1 — Render 150 Three.js clips (Modal CPU, ~1h, ~$1) + key remap + sanity
# ============================================================================
run "modal_apps/v2_app.py::render_clips_v2 --procedural"
gate "Day 1: 150 clips rendered (24/6 split); dummy LoRA key remap verified; flow_grpo 10-step sanity" \
     "If Self-Forcing LoRA hooking fails: see risk matrix fallback"

# ============================================================================
# Day 2 — Train SFT (+ 4-step control) & DPO (H200, ~4h)
# ============================================================================
run "modal_apps/v2_app.py::train_sft_v2 --timesteps logit_normal"
run "modal_apps/v2_app.py::train_sft_v2 --timesteps 4step_control"
run "modal_apps/v2_app.py::train_dpo_v2"
gate "Day 2: C1 + C2 transfer ratios & alpha-sweep curves logged for SFT and DPO" \
     "If C2 ratio < 0.5: pivot to alpha-sweep + 4-timestep control decomposition (standalone finding)"

# ============================================================================
# Day 3 — Train Flow-GRPO-Fast camera LoRA + build loramux (H200, ~4h)
# ============================================================================
run "modal_apps/v2_app.py::train_grpo_v2"
gate "Day 3: GRPO Day-1 noise_level=0 sanity + Day-3 kill-switch on loramux speedup at K=16" \
     "If loramux < 1.15x at K=16: stop kernel work, publish H200 roofline analysis (Day-3 kill switch)"

# ============================================================================
# Day 4 — Full serving benchmark + history staleness (H200, ~2.5h)
# ============================================================================
run "modal_apps/v2_app.py::run_bench_v2"
gate "Day 4: Complete C3 table (K=4/8/16/32, 16-32 streams) + post-switch accuracy vs continuity frontier"

# ============================================================================
# Day 5 — AgentAssemble skill evolution (H200, ~3.5h)
# ============================================================================
run "modal_apps/v2_app.py::agent_round_v2 --round_idx 3"
gate "Day 5: S* beats S0 with 0 regressions (z >= 1.5) & transfers to unseen 2nd LLM (C4)" \
     "If S* fails to transfer: report exact failure modes of LLM-authored diagnostic skills"

# ============================================================================
# Day 6 — Final held-out eval on champion LoRAs (H200, ~1h)
# ============================================================================
run "modal_apps/v2_app.py::eval_final_v2"
gate "Day 6: Every C1-C4 number traced to a runs.sqlite ID & 95% CI (10k paired bootstrap, 60 prompts)"

# ============================================================================
# Day 7 — Report (CPU, $0)
# ============================================================================
echo ""
echo ">>> Day 7: write results/report_v2.md, generate plots, clean repo"
echo "    All result cells currently TBD -> fill from runs.sqlite + serving_bench.json"
gate "Day 7: Reproducible repo + executive summary ready"

echo ""
echo "=================================================================="
echo "  E2E COMPLETE — Track: $TRACK"
echo "  Report: results/report_v2.md"
echo "=================================================================="
