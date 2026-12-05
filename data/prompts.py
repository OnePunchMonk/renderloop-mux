"""Prompt sets with train / held-out splits, exactly per SPEC.md.

- env:    30 scenes x 5 camera paths = 150 clips, 120 train / 30 held-out
- action: 6 actions x 15 scenes = 90 prompts, 60 train / 30 held-out
- camera: 6 commands x 20 scenes = 120 prompts, 90 train / 30 held-out

All splits are deterministic (fixed seed), so every consumer sees the
same held-out prompts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BIOMES = ["desert", "forest", "tundra", "volcanic", "coastal"]
LANDMARKS = ["mesa", "pine grove", "ice spire", "lava vent", "lighthouse", "stone arch"]
ENV_SCENES = [f"{b} {lm}" for b in BIOMES for lm in LANDMARKS]  # 5 x 6 = 30

CAMERA_PATHS = ["orbit", "dolly_in", "pan_left", "tilt_up", "track_side"]  # 5
_PATH_DESC = {
    "orbit": "orbits the subject",
    "dolly_in": "dollies in toward the subject",
    "pan_left": "pans left across the scene",
    "tilt_up": "tilts up toward the sky",
    "track_side": "tracks sideways past the subject",
}

ACTIONS = ["jump", "wave", "spin", "crouch", "dash", "bow"]  # 6

CAMERA_COMMANDS = ["pan left", "pan right", "tilt up", "tilt down", "dolly in", "dolly out"]  # 6

SPLIT_SEED = 0


@dataclass
class Prompt:
    prompt_id: str
    text: str
    kind: str  # "env" | "action" | "camera"
    scene: str = ""
    command: str = ""  # action or camera command, "" for env
    path: str = ""     # camera path, "" for action/camera
    meta: dict = field(default_factory=dict)


@dataclass
class PromptSet:
    name: str
    train: list[Prompt]
    heldout: list[Prompt]

    def __post_init__(self) -> None:
        assert not (set(p.prompt_id for p in self.train) & set(p.prompt_id for p in self.heldout))


def _split(items: list[Prompt], n_train: int, name: str, seed: int = SPLIT_SEED) -> PromptSet:
    order = np.random.default_rng(seed).permutation(len(items))
    train = [items[i] for i in order[:n_train]]
    heldout = [items[i] for i in order[n_train:]]
    return PromptSet(name=name, train=train, heldout=heldout)


def env_prompts() -> PromptSet:
    """150 templated captions: 30 scenes x 5 camera paths, 120/30 split."""
    items = [
        Prompt(
            prompt_id=f"env_{s:02d}_{p}",
            text=f"Low-poly {scene} scene in a stylized game look, camera {_PATH_DESC[p]}.",
            kind="env", scene=scene, path=p,
        )
        for s, scene in enumerate(ENV_SCENES)
        for p in CAMERA_PATHS
    ]
    assert len(items) == 150
    return _split(items, 120, "env")


def action_prompts() -> PromptSet:
    """6 actions x 15 scenes = 90 prompts, 60/30 split."""
    scenes = ENV_SCENES[:15]
    items = [
        Prompt(
            prompt_id=f"action_{a}_{s:02d}",
            text=f"A low-poly game character performs a {a} in a {scene} scene, stylized game look.",
            kind="action", scene=scene, command=a,
        )
        for a in ACTIONS
        for s, scene in enumerate(scenes)
    ]
    assert len(items) == 90
    return _split(items, 60, "action")


def camera_prompts() -> PromptSet:
    """6 camera commands x 20 scenes = 120 prompts, 90/30 split."""
    scenes = ENV_SCENES[:20]
    items = [
        Prompt(
            prompt_id=f"camera_{c.replace(' ', '_')}_{s:02d}",
            text=f"Camera {c} through a low-poly {scene} scene, stylized game look.",
            kind="camera", scene=scene, command=c,
        )
        for c in CAMERA_COMMANDS
        for s, scene in enumerate(scenes)
    ]
    assert len(items) == 120
    return _split(items, 90, "camera")


def all_prompts() -> dict[str, PromptSet]:
    return {"env": env_prompts(), "action": action_prompts(), "camera": camera_prompts()}
