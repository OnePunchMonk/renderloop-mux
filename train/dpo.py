"""LoRA 2 (action): Diffusion-DPO loss ported to flow matching (SalesforceAIResearch/DiffusionDPO).

SPEC loss: L = -log sigmoid(-beta * ((e_w - e_w_ref) - (e_l - e_l_ref))),
e = flow MSE ||v(x_t,t,c) - (eps - x0)||^2, ref = frozen base model,
beta 5000, LoRA lr 1e-5, 600 steps.

Preference pairs come from data_dir/pairs.jsonl:
[{"prompt": "...", "winner": "<sample id>", "loser": "<sample id>"}] — built offline
from 4 base samples/prompt, VLM rubric scores 1-5, top vs bottom, pairs with
score gap < 2 dropped (SPEC). Winner/loser are sample refs into latents stored
as files in data_dir/latents/ — one .pt per "<prompt>::<sample>" — because
tensors in JobSpec.extra cannot cross Modal serialization; the text
conditioning is the shared prompt, not the sample id.

Interface (INTERFACES.md): def train(spec: JobSpec, out_dir: str) -> str
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.types import JobSpec
from train._common import (
    EarlyStopper,
    attach_lora,
    encode_prompt,
    load_pipeline,
    sample_logit_normal_t,
    save_lora,
)

DEFAULT_BETA = 5000.0
DEFAULT_STEPS = 600
# SPEC LoRA 2 lr is 1e-5; JobSpec.lr defaults to 1e-4 (the LoRA 1 SFT lr), so
# dpo must not fall back to spec.lr.
DEFAULT_LR = 1e-5
VAL_FRACTION = 0.1  # of the train pairs, held out for val_plateau early stop


def _latent_path(latents_dir: Path, prompt: str, sample: str) -> Path:
    """On-disk path for one (prompt, sample): latents/<safe key>__<hash>.pt."""
    key = f"{prompt}::{sample}"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)[:80]
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return latents_dir / f"{safe}__{digest}.pt"


def _load_latent(latents_dir: Path, prompt: str, sample: str, device: torch.device,
                 cache: dict) -> torch.Tensor:
    """Load one latent from data_dir/latents/ and move it to the GPU (bf16)."""
    key = f"{prompt}::{sample}"
    if key not in cache:
        path = _latent_path(latents_dir, prompt, sample)
        if not path.is_file():
            raise FileNotFoundError(
                f"no latents file for {key!r} at {path}; precompute latents into "
                "data_dir/latents/ with one torch.save'd .pt per '<prompt>::<sample>'"
            )
        cache[key] = torch.load(path, map_location="cpu").to(device=device, dtype=torch.bfloat16)
    return cache[key]


def _flow_mse_for_sample(pipeline, prompt: str, latents: torch.Tensor, device: torch.device,
                         t01: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Flow MSE for one (prompt, sample) with fixed (t, noise); shared prompt conditioning."""
    sigmas = t01.view(1, *([1] * (latents.ndim - 1)))
    x_t = (1.0 - sigmas) * latents + sigmas * noise
    timestep = (t01 * pipeline.scheduler.config.num_train_timesteps).to(device)
    embeds = encode_prompt(pipeline, prompt, device)
    pred = pipeline.transformer(
        hidden_states=x_t, timestep=timestep, encoder_hidden_states=embeds, return_dict=True
    ).sample
    return torch.mean((pred.float() - (noise - latents).float()) ** 2)


def _val_dpo_loss(pipeline, ref, val_pairs: list, latents_dir: Path, device: torch.device,
                  latent_cache: dict, beta: float, gen: torch.Generator) -> float:
    """Mean DPO loss on held-out val pairs (no grad)."""
    total = 0.0
    with torch.no_grad():
        for pair in val_pairs:
            t01 = sample_logit_normal_t(1, device)
            lat_w = _load_latent(latents_dir, pair["prompt"], pair["winner"], device, latent_cache)
            lat_l = _load_latent(latents_dir, pair["prompt"], pair["loser"], device, latent_cache)
            noise_w = torch.randn(lat_w.shape, device=device, dtype=torch.bfloat16, generator=gen)
            noise_l = torch.randn(lat_l.shape, device=device, dtype=torch.bfloat16, generator=gen)
            e_w = _flow_mse_for_sample(pipeline, pair["prompt"], lat_w, device, t01, noise_w)
            e_l = _flow_mse_for_sample(pipeline, pair["prompt"], lat_l, device, t01, noise_l)
            e_w_ref = _flow_mse_for_sample(ref, pair["prompt"], lat_w, device, t01, noise_w)
            e_l_ref = _flow_mse_for_sample(ref, pair["prompt"], lat_l, device, t01, noise_l)
            total += float((-F.logsigmoid(-beta * ((e_w - e_w_ref) - (e_l - e_l_ref)))).item())
    return total / max(1, len(val_pairs))


def train(spec: JobSpec, out_dir: str) -> str:
    """Train action LoRA with Diffusion-DPO; returns path to adapter_model.safetensors."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = spec.extra.get("data_dir")
    if not data_dir:
        raise ValueError("spec.extra['data_dir'] must contain pairs.jsonl (+ latents dir)")
    pairs_path = Path(data_dir) / "pairs.jsonl"
    pairs = [json.loads(l) for l in pairs_path.read_text().splitlines() if l.strip()]
    from train._data_slice import apply_data_slice

    pairs = apply_data_slice(pairs, spec.data_slice)
    if not pairs:
        raise ValueError(f"no preference pairs in {pairs_path}")
    latents_dir = Path(data_dir) / "latents"
    if not latents_dir.is_dir():
        raise ValueError(
            f"{latents_dir} not found: spec.extra['data_dir'] must contain pairs.jsonl "
            "and latents/ with one .pt per '<prompt>::<sample>'"
        )
    latent_cache: dict[str, torch.Tensor] = {}  # on-GPU, keyed '<prompt>::<sample>'

    beta = float(spec.extra.get("beta", DEFAULT_BETA))
    lr = float(spec.extra.get("lr", DEFAULT_LR))
    steps = int(spec.extra.get("steps", spec.steps or DEFAULT_STEPS))

    pipeline = load_pipeline()
    pipeline.to(device)
    ref = load_pipeline()  # frozen base reference model
    ref.to(device)
    for p in ref.transformer.parameters():
        p.requires_grad_(False)
    ref.transformer.eval()

    pipeline = attach_lora(pipeline, rank=spec.rank, alpha=spec.rank)
    pipeline.transformer.train()
    opt = torch.optim.AdamW(
        [p for p in pipeline.transformer.parameters() if p.requires_grad], lr=lr
    )

    gen = torch.Generator(device=device).manual_seed(0)

    stopper = EarlyStopper(spec.extra, steps)
    stopper.start()
    val_pairs: list = []
    if stopper.method == "val_plateau":
        n_val = max(1, int(len(pairs) * VAL_FRACTION))
        val_pairs, pairs = pairs[-n_val:], pairs[:-n_val]
        if not pairs:
            raise ValueError("no train pairs left after val split")

    for step in range(steps):
        pair = pairs[step % len(pairs)]
        for k in ("prompt", "winner", "loser"):
            if k not in pair:
                raise ValueError(
                    f"pair missing {k!r} in {pairs_path}: expected "
                    "{'prompt', 'winner', 'loser'} entries"
                )
        t01 = sample_logit_normal_t(1, device)
        lat_w = _load_latent(latents_dir, pair["prompt"], pair["winner"], device, latent_cache)
        lat_l = _load_latent(latents_dir, pair["prompt"], pair["loser"], device, latent_cache)
        # noise keyed per sample latent shape; shared by policy and ref so the
        # DPO pair compares the same x_t
        noise_w = torch.randn(lat_w.shape, device=device, dtype=torch.bfloat16, generator=gen)
        noise_l = torch.randn(lat_l.shape, device=device, dtype=torch.bfloat16, generator=gen)
        e_w = _flow_mse_for_sample(pipeline, pair["prompt"], lat_w, device, t01, noise_w)
        e_l = _flow_mse_for_sample(pipeline, pair["prompt"], lat_l, device, t01, noise_l)
        with torch.no_grad():
            e_w_ref = _flow_mse_for_sample(ref, pair["prompt"], lat_w, device, t01, noise_w)
            e_l_ref = _flow_mse_for_sample(ref, pair["prompt"], lat_l, device, t01, noise_l)
        loss = -F.logsigmoid(-beta * ((e_w - e_w_ref) - (e_l - e_l_ref)))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"step {step}/{steps} dpo_loss {loss.item():.4f}", flush=True)
        val_metric = None
        if stopper.due_for_val(step) and val_pairs:
            val_metric = _val_dpo_loss(pipeline, ref, val_pairs, latents_dir, device,
                                       latent_cache, beta, gen)
            print(f"step {step}/{steps} val_dpo_loss {val_metric:.4f}", flush=True)
        if stopper.should_stop(step, val_metric):
            print(f"early stop at step {step}/{steps} (stop_method={stopper.method})", flush=True)
            break

    return save_lora(pipeline, out_dir)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    spec = JobSpec(lora="action", method="dpo", extra={"data_dir": args.data_dir})
    print(train(spec, args.out_dir))
