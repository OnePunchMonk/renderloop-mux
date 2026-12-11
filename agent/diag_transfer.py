#!/usr/bin/env python3
"""Diagnostic: teacher vs student transfer at alpha=0.5..2.5 (v2 skill helper, C2 decomposition).

Compares teacher LoRA gain vs student LoRA gain across inference alpha values to
isolate whether transfer loss is a scaling mismatch or a representation incompatibility.

Usage: python agent/diag_transfer.py --run_id <id> [--db results/runs.sqlite]
"""
from __future__ import annotations

import argparse
import json
import sqlite3


def diag_transfer(run_id: int, db_path: str = "results/runs.sqlite") -> dict:
    con = sqlite3.connect(db_path)
    scores = con.execute(
        "SELECT target_model, alpha, metric, value, base_value FROM scores "
        "WHERE run_id = ? AND split = 'val' ORDER BY target_model, alpha", (run_id,)
    ).fetchall()
    con.close()
    by_model_alpha: dict[tuple, list] = {}
    for tm, alpha, metric, value, base in scores:
        by_model_alpha.setdefault((tm, alpha, metric), []).append((value, base))
    result = {"run_id": run_id, "curves": {}}
    for (tm, alpha, metric), rows in sorted(by_model_alpha.items()):
        gains = [v - (b or 0.0) for v, b in rows]
        mean_gain = sum(gains) / max(len(gains), 1)
        key = f"{tm}|alpha={alpha}|{metric}"
        result["curves"][key] = round(mean_gain, 5)
    # transfer ratio at alpha=1.0 if both models present
    teacher_gains = [v for k, v in result["curves"].items() if k.startswith("teacher|alpha=1.0")]
    student_gains = [v for k, v in result["curves"].items() if k.startswith("student|alpha=1.0")]
    if teacher_gains and student_gains and teacher_gains[0] > 1e-6:
        result["transfer_ratio_alpha1"] = round(student_gains[0] / teacher_gains[0], 4)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", type=int, required=True)
    ap.add_argument("--db", default="results/runs.sqlite")
    args = ap.parse_args()
    print(json.dumps(diag_transfer(args.run_id, args.db), indent=2), flush=True)


if __name__ == "__main__":
    main()
