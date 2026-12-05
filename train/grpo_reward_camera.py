"""LoRA 3 (camera): RAFT optical-flow reward for Flow-GRPO (yifan123/flow_grpo).

Commands: pan left/right, tilt up/down, dolly in/out.
Reward: r = 1 if predicted command == commanded, else cosine-shaped partial
credit between the observed flow signature and the commanded signature.

TODO: register this reward in yifan123/flow_grpo at
scripts/train_wan2_1.py — add `camera_command_reward` to the reward_fn list in
the GRPO config there, and confirm the exact call signature (images layout
[B,F,H,W,C] vs [B,C,F,H,W], and the (rewards, details) return type) against
the reward dispatch in scripts/train_wan2_1.py and flow_grpo/grpo.py before
running; raise NotImplementedError if the signature differs.
"""
from __future__ import annotations

import re

import numpy as np
import torch

COMMANDS = ["pan left", "pan right", "tilt up", "tilt down", "dolly in", "dolly out"]

# Command signature vectors in (mean_flow_x, mean_flow_y, divergence) space.
# Convention: CONTENT motion, image coords x right / y down.
# Camera pans left -> content moves right (+x); camera tilts up -> content moves down (+y).
_COMMAND_VEC = {
    "pan left": np.array([1.0, 0.0, 0.0]),
    "pan right": np.array([-1.0, 0.0, 0.0]),
    "tilt up": np.array([0.0, 1.0, 0.0]),
    "tilt down": np.array([0.0, -1.0, 0.0]),
    "dolly in": np.array([0.0, 0.0, 1.0]),   # expansion -> positive divergence
    "dolly out": np.array([0.0, 0.0, -1.0]),
}

FLOW_THRESH = 0.5   # px/frame mean-flow magnitude that counts as a real pan/tilt
DIV_THRESH = 0.15   # normalized divergence that counts as a real dolly


def parse_command(prompt: str) -> str | None:
    p = prompt.lower()
    for c in COMMANDS:
        if re.search(rf"\b{re.escape(c)}\b", p):
            return c
    return None


def _load_raft(device: torch.device):
    from torchvision.models.optical_flow import raft_small, RaftSmall_Weights

    weights = RaftSmall_Weights.DEFAULT
    model = raft_small(weights=weights).to(device).eval()
    return model, weights.transforms()


@torch.no_grad()
def flow_signature(frames: np.ndarray, device: torch.device | None = None,
                   max_pairs: int = 7) -> tuple[float, float, float]:
    """frames: uint8/float [F,H,W,3] -> (mean_flow_x, mean_flow_y, divergence)."""
    device = device or torch.device("cpu")
    model, tf = _load_raft(device)
    f = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0
    f = f.to(device)
    imgs = tf(f)  # normalized [F,3,H,W]
    us, vs, divs = [], [], []
    h, w = f.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device),
                            indexing="ij")
    # Center the coordinate frame at the image center: a dolly (radial
    # expansion/contraction) is defined about the principal point, not the
    # top-left corner.
    xx_c, yy_c = xx - (w - 1) / 2.0, yy - (h - 1) / 2.0
    for i in range(min(len(f) - 1, max_pairs)):
        flow = model(imgs[i:i + 1], imgs[i + 1:i + 2])[0]  # [1,2,H,W]
        u, v = flow[0, 0].float(), flow[0, 1].float()
        us.append(u.mean().item())
        vs.append(v.mean().item())
        r = (xx_c * u + yy_c * v) / (xx_c**2 + yy_c**2 + 1e-6)
        divs.append(r.mean().item())
    return float(np.mean(us)), float(np.mean(vs)), float(np.mean(divs))


def predict_command(sig: tuple[float, float, float]) -> str:
    """Map a content-motion flow signature to the closest camera command.

    Content moving +x means the camera panned left; content moving +y (down)
    means the camera tilted up — same convention as _COMMAND_VEC.
    """
    u, v, div = sig
    if abs(div) >= DIV_THRESH and abs(div) >= max(abs(u), abs(v)) / 2:
        return "dolly in" if div > 0 else "dolly out"
    if abs(u) >= FLOW_THRESH and abs(u) >= abs(v):
        return "pan left" if u > 0 else "pan right"
    if abs(v) >= FLOW_THRESH:
        return "tilt up" if v > 0 else "tilt down"
    # fall back to nearest signature vector
    vec = np.array([u, v, div])
    return max(COMMANDS, key=lambda c: float(np.dot(vec, _COMMAND_VEC[c])))


def command_reward(commanded: str, predicted: str, sig: tuple[float, float, float]) -> float:
    """r = 1 on exact match, else cosine-shaped partial credit in [0, 1)."""
    if predicted == commanded:
        return 1.0
    vec = np.array(sig, dtype=np.float64)
    ref = _COMMAND_VEC[commanded]
    cos = float(np.dot(vec, ref) / (np.linalg.norm(vec) * np.linalg.norm(ref) + 1e-9))
    return max(0.0, cos)


def camera_command_reward(images, prompts, prompt_metadata=None, **kwargs):
    """flow_grpo reward fn: images [B,F,H,W,3] (uint8 or float), prompts list[str].

    Returns (rewards: list[float], details: dict). See module TODO for the exact
    registration point in yifan123/flow_grpo/scripts/train_wan2_1.py.
    """
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    images = np.asarray(images)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rewards: list[float] = []
    details: dict = {"predicted": [], "commanded": []}
    for vid, prompt in zip(images, prompts):
        commanded = parse_command(prompt)
        if commanded is None:
            raise ValueError(f"no camera command found in prompt: {prompt!r}")
        sig = flow_signature(np.asarray(vid[..., :3]))
        predicted = predict_command(sig)
        rewards.append(command_reward(commanded, predicted, sig))
        details["commanded"].append(commanded)
        details["predicted"].append(predicted)
    return rewards, details
