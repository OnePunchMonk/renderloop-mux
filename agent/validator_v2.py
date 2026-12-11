#!/usr/bin/env python3
"""No-GT Runtime Validator: enforces the hard guardrails of POSTTRAIN_SKILL.md without
any ground-truth access.

Checks:
  - job spec is valid JSON with required fields (method, rank, lr/beta bounds)
  - est_h200_h within remaining budget cap (Full $83 / Lean $55)
  - zero test-split leakage: any referenced split must be 'val'; memory reads are
    point-in-time (round < current_round AND split = 'val')
  - every lesson cites existing evidence_run_ids
"""
import json
import sqlite3
from dataclasses import dataclass

BUDGET_CAPS_USD = {"full": 83.0, "lean": 55.0}
BOUNDS = {"rank": (4, 64), "lr": (1e-6, 1e-3), "beta": (0.1, 100.0), "steps": (1, 5000)}
REQUIRED_FIELDS = {"method", "lora", "rank", "lr", "est_h200_h", "data_slice", "evidence_run_ids"}


@dataclass
class ValidationResult:
    ok: bool
    reason: str = ""


def validate_job(spec: dict, budget_track: str, current_round: int, db_path: str = "results/runs.sqlite") -> ValidationResult:
    if not isinstance(spec, dict) or not REQUIRED_FIELDS.issubset(spec):
        return ValidationResult(False, f"missing fields: {REQUIRED_FIELDS - set(spec or {})}")
    if spec.get("data_slice") == "test" or "test" in str(spec.get("data_slice", "")):
        return ValidationResult(False, "test split referenced - hard guardrail violation")
    for field, (lo, hi) in BOUNDS.items():
        if field in spec and not (lo <= float(spec[field]) <= hi):
            return ValidationResult(False, f"{field}={spec[field]} outside [{lo}, {hi}]")
    cap = BUDGET_CAPS_USD[budget_track]
    spent = _spent_usd(db_path)
    if spent + float(spec["est_h200_h"]) * 4.54 > cap:
        return ValidationResult(False, f"budget cap exceeded: spent ${spent:.2f} + job > ${cap}")
    ids = spec["evidence_run_ids"]
    if not _evidence_exists(db_path, current_round, ids):
        return ValidationResult(False, "evidence_run_ids not found in point-in-time val memory")
    return ValidationResult(True, "ok")


def _spent_usd(db_path) -> float:
    con = sqlite3.connect(db_path)
    try:
        row = con.execute("SELECT COALESCE(SUM(usd), 0) FROM runs").fetchone()
        return float(row[0])
    finally:
        con.close()


def _evidence_exists(db_path, current_round, run_ids) -> bool:
    """Check evidence run_ids exist with val scores at a point in time.

    Supports both schemas: v2 (runs.id, runs.round) and main repo Memory
    (runs.run_id TEXT, runs.created_round).
    """
    con = sqlite3.connect(db_path)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
        if "run_id" in cols:  # main repo Memory schema
            id_col, round_col = "r.run_id", "r.created_round"
        else:  # v2 memory_v2.sql schema
            id_col, round_col = "r.id", "r.round"
        for rid in run_ids:
            row = con.execute(
                f"SELECT 1 FROM runs r JOIN scores s ON s.run_id = {id_col} "
                f"WHERE {id_col} = ? AND {round_col} < ? AND s.split = 'val'",
                (rid, current_round)).fetchone()
            if row is None:
                return False
        return True
    finally:
        con.close()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="path to JSON job spec")
    ap.add_argument("--budget-track", default="full", choices=list(BUDGET_CAPS_USD))
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()
    res = validate_job(json.load(open(args.spec)), args.budget_track, args.round)
    print(json.dumps({"ok": res.ok, "reason": res.reason}))
    raise SystemExit(0 if res.ok else 1)


if __name__ == "__main__":
    main()
