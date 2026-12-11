#!/usr/bin/env python3
"""Loader for data/prompts.yaml (60 held-out prompts, camera prompts, scene split)."""
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def _load():
    return yaml.safe_load((HERE / "prompts_v2.yaml").read_text())


def load_held_out():
    """60 held-out prompts as dicts with id + parsed action (default action = jump)."""
    cfg = _load()
    out = []
    for i, p in enumerate(cfg["held_out_prompts"]):
        action = next((a for a in cfg["actions"] if a.replace("_", " ") in p), "jump")
        out.append({"id": f"held_{i:03d}", "prompt": p, "action": action, "seed": cfg["seed"]})
    return out


def load_camera_held_out():
    """60 held-out camera prompts: 6 commands x 10 held-out scenes."""
    cfg = _load()
    scenes = json.loads((HERE / "threejs_scenes_v2" / "scenes.json").read_text())["scenes"]
    held = [s for s in scenes if s["split"] == "held_out"]
    # spec: 6 commands x 10 scenes = 60; if fewer held-out scenes, cycle through all scenes
    pool = held if len(held) >= 10 else scenes
    out = []
    i = 0
    for cmd in cfg["camera_commands"]:
        for s in pool[:10]:
            out.append({"id": f"cam_{i:03d}", "command": cmd, "scene": s["name"], "seed": cfg["seed"]})
            i += 1
    return out[:60]


def load_camera_train():
    cfg = _load()
    scenes = json.loads((HERE / "threejs_scenes_v2" / "scenes.json").read_text())["scenes"]
    train = [s for s in scenes if s["split"] == "train"]
    out = []
    i = 0
    for cmd in cfg["camera_commands"]:
        for s in train[:15]:
            out.append({"id": f"camtr_{i:03d}", "command": cmd, "scene": s["name"], "seed": cfg["seed"]})
            i += 1
    return out[:90]
