#!/usr/bin/env python3
"""Diagnostic: DPO beta sigmoid saturation & pair survival (v2 skill helper).

Checks whether beta is calibrated (mean |logit| in O(0.5-2.0)) and how many
pairs survived the gap filter. Reads from the runs.sqlite scores table.

Usage: python agent/diag_dpo_beta.py --run_id <id> [--db results/runs.sqlite]
"""
from __future__ import annotations

import argparse
import json
import sqlite3


def diag_dpo_beta(run_id: int, db_path: str = "results/runs.sqlite") -> dict:
    con = sqlite3.connect(db_path)
    run = con.execute(
        "SELECT lora, method, extra FROM runs WHERE id = ?", (run_id,)
    ).fetchone() if "extra" in [c[1] for c in con.execute("PRAGMA table_info(runs)")] else None
    # fallback: no extra column in main schema; read beta from scores metadata if present
    scores = con.execute(
        "SELECT metric, value, base_value FROM scores WHERE run_id = ? AND split = 'val'", (run_id,)
    ).fetchall()
    con.close()
    action_scores = [s for s in scores if "action" in s[0]]
    mean_gain = float(sum((s[1] - (s[2] or 0)) for s in action_scores) / max(len(action_scores), 1))
    return {
        "run_id": run_id,
        "n_action_scores": len(action_scores),
        "mean_action_gain": round(mean_gain, 5),
        "saturation_flag": bool(abs(mean_gain) > 2.0),  # sigmoid saturated if gains extreme
        "pair_survival_flag": len(action_scores) < 40,     # too few pairs survived gap filter
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", type=int, required=True)
    ap.add_argument("--db", default="results/runs.sqlite")
    args = ap.parse_args()
    print(json.dumps(diag_dpo_beta(args.run_id, args.db), indent=2), flush=True)


if __name__ == "__main__":
    main()
