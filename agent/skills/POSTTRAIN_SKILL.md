# POSTTRAIN_SKILL.md (Seed Version S0)

## 1. Input Contract
- Read `runs.sqlite` strictly with `WHERE round < :current_round AND split = 'val'`.
- Inspect failure bundle: VLM action-failure tags, RAFT magnitude/sign histogram,
  SFT entity-preservation delta, and student inference alpha-sweep curve.

## 2. Diagnostic Helpers (Must Run Before Proposing)
- `python agent/diag_raft.py --run_id <id>`     # Detect drift/blur hacking or sign flip
- `python agent/diag_dpo_beta.py --run_id <id>` # Check sigmoid saturation & pair survival
- `python agent/diag_transfer.py --run_id <id>` # Compare teacher vs. student @ alpha=0.5..2.5

## 3. Remediation Rules
- If student transfer ratio < 0.5 but alpha=1.5..2.0 recovers >= 80%: do NOT retrain;
  update serving slot alpha config instead.
- If DPO action-match < +3 pts & pair count < 40: expand base sampling to 8x on failed actions.
- If GRPO imaging_quality drops > 2%: tighten RAFT magnitude ceiling & raise KL to 0.02.

## 4. Hard Guardrails (Enforced by No-GT Runtime Validator)
- Never reference `split = 'test'`. Cite `evidence_run_ids` for every lesson.
- Refuse any job whose `est_h200_h` exceeds remaining budget cap.
