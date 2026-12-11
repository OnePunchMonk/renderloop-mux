#!/usr/bin/env python3
"""Diagnostic: RAFT flow magnitude/sign histogram for GRPO camera runs (v2 skill helper).

Detects reward hacking: 0.1px drift (magnitude too small) or uniform sliding blur
(magnitude too large / sign flipped). Reads a run's generated clips from results/.

Usage: python agent/diag_raft.py --run_id <id> [--db results/runs.sqlite]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np


def diag_raft(run_id: int, db_path: str = "results/runs.sqlite", clips_dir: str = "results/gen") -> dict:
    """Return RAFT flow stats for the camera run: magnitude histogram + sign distribution."""
    con = sqlite3.connect(db_path)
    row = con.execute(
        "SELECT lora, method FROM runs WHERE id = ?", (run_id,)
    ).fetchone()
    con.close()
    if row is None:
        return {"error": f"run {run_id} not found"}
    lora, method = row
    clip_dir = Path(clips_dir) / f"run_{run_id}_{lora}"
    if not clip_dir.exists():
        return {"error": f"no clips at {clip_dir}"}

    from eval.camera_raft import raft_flow_frames
    import cv2

    mags, signs = [], []
    for mp4 in sorted(clip_dir.glob("*.mp4")):
        cap = cv2.VideoCapture(str(mp4))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr)
        cap.release()
        if len(frames) < 2:
            continue
        flow = raft_flow_frames(frames[0], frames[-1])
        mag = np.linalg.norm(flow, axis=-1)
        mags.append(float(np.median(mag)))
        signs.append(float(np.sign(np.mean(flow[..., 0]))))
    return {
        "run_id": run_id,
        "lora": lora,
        "n_clips": len(mags),
        "median_mag_p50": float(np.percentile(mags, 50)) if mags else 0.0,
        "median_mag_p10": float(np.percentile(mags, 10)) if mags else 0.0,
        "median_mag_p90": float(np.percentile(mags, 90)) if mags else 0.0,
        "sign_flip_rate": float(np.mean([s < 0 for s in signs])) if signs else 0.0,
        "hacking_flag": bool(mags and (np.percentile(mags, 50) < 0.5 or np.mean([s < 0 for s in signs]) > 0.5)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", type=int, required=True)
    ap.add_argument("--db", default="results/runs.sqlite")
    ap.add_argument("--clips_dir", default="results/gen")
    args = ap.parse_args()
    print(json.dumps(diag_raft(args.run_id, args.db, args.clips_dir), indent=2), flush=True)


if __name__ == "__main__":
    main()
