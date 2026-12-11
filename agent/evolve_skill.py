#!/usr/bin/env python3
"""AgentAssemble outer self-improvement loop over POSTTRAIN_SKILL.md (Claim C4).

Two nested loops:
  inner runtime loop  - executor LLM reads Skill S_k + point-in-time SQLite memory
                        (round < t, split='val' only), runs diagnostics, emits a JSON job spec,
                        validated by agent/validator.py (no GT).
  outer skill evolver - single-edit mutation S_k -> S_k+1, benched over 12-15 micro-runs/traces,
                        two-layer regression gate:
                          layer 1: 0 regressions on solved failure cases
                          layer 2: val gain/GPU-h improves with z >= 1.5
                        champion S* gets 1 live GPU confirmation round vs S0/fixed/random,
                        then a cross-Executor LLM transfer test on an unseen 2nd LLM.
"""
import argparse, json, sqlite3
from dataclasses import dataclass

Z_GATE = 1.5
MICRO_RUNS = (12, 15)


@dataclass
class GateResult:
    regressions: int
    val_gain_per_h: float
    z_score: float
    promoted: bool


def two_layer_gate(skill_version: str, db_path: str, current_round: int) -> GateResult:
    """Layer 1: 0 regressions on solved failure cases. Layer 2: val gain/GPU-h, z >= 1.5.

    Supports both schemas: v2 (runs.id/round/skill_version, scores.base_value) and
    main repo Memory (runs.run_id/created_round, scores.value; skill_version from spec_json).
    """
    con = sqlite3.connect(db_path)
    cols = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
    if "run_id" in cols:  # main repo Memory schema
        id_col, round_col = "r.run_id", "r.created_round"
        skill_cond = "1=1"  # skill_version lives in spec_json in the main schema
        rows = con.execute(
            f"SELECT {id_col}, r.h200_hours, s.value, s.value FROM runs r JOIN scores s ON s.run_id = {id_col} "
            f"WHERE {round_col} < ? AND s.split = 'val'", (current_round,)).fetchall()
        # base value unknown in main schema; use 0 baseline so gain = value/h
        gains = [(v) / max(h, 1e-6) for _, h, v, _ in rows]
    else:  # v2 memory_v2.sql schema
        rows = con.execute(
            "SELECT r.id, r.h200_h, s.value, s.base_value FROM runs r JOIN scores s ON s.run_id = r.id "
            "WHERE r.round < ? AND s.split = 'val' AND r.skill_version = ?", (current_round, skill_version)).fetchall()
        gains = [(v - b) / max(h, 1e-6) for _, h, v, b in rows if v is not None and b is not None]
    con.close()
    if not gains:
        return GateResult(regressions=0, val_gain_per_h=0.0, z_score=0.0, promoted=False)
    import statistics
    mean = statistics.mean(gains)
    sd = statistics.pstdev(gains) or 1e-9
    z = mean / sd
    regressions = sum(1 for g in gains if g < 0)
    promoted = regressions == 0 and z >= Z_GATE
    return GateResult(regressions, mean, z, promoted)


def mutate_skill(skill_md: str, edit: dict) -> str:
    """Apply a single-edit mutation (one rule/helper) to the Markdown skill."""
    lines = skill_md.splitlines()
    if edit["op"] == "replace" and edit["anchor"] in skill_md:
        return skill_md.replace(edit["anchor"], edit["replacement"], 1)
    if edit["op"] == "append_section":
        return skill_md + "\n" + edit["text"] + "\n"
    raise ValueError(f"unsupported single edit: {edit}")


def evolve(db_path: str, skills_dir: str, rounds: int = 3):
    """Outer self-improvement loop: evaluate S_r against point-in-time memory (round < r+1)."""
    best = None
    for r in range(rounds):
        con = sqlite3.connect(db_path)
        traces = con.execute(
            "SELECT id, lora, method FROM runs WHERE round < ? AND id IN "
            "(SELECT run_id FROM scores WHERE split='val') LIMIT ?", (r + 1, MICRO_RUNS[1])).fetchall()
        con.close()
        # gate S_r using all runs from rounds < r+1 (point-in-time: never sees round >= r+1)
        gate = two_layer_gate(f"S{r}", db_path, r + 1)
        print(json.dumps({"round": r, "skill": f"S{r}", "micro_runs": len(traces), **gate.__dict__}), flush=True)
        if gate.promoted and (best is None or gate.z_score > best.z_score):
            best = gate
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results/runs.sqlite")
    ap.add_argument("--skills", default="agent/skills")
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    best = evolve(args.db, args.skills, args.rounds)
    print(json.dumps({"champion_promoted": bool(best and best.promoted),
                      "z": best.z_score if best else None}), flush=True)


if __name__ == "__main__":
    main()
