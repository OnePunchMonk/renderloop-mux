"""Modal training app for Wan2.1 LoRAs (bf16, H200).

Do not deploy from agent sessions without explicit user approval.
"""
from __future__ import annotations

# Modal is optional at import time in dev; app definition is for operators only.
try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = "renderloop-mux-train"
GPU = "H200"
DTYPE = "bfloat16"

if modal is not None:
    app = modal.App(APP_NAME)
    weights_vol = modal.Volume.from_name("renderloop-mux-weights", create_if_missing=True)
    results_vol = modal.Volume.from_name("renderloop-mux-results", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch",
            "diffusers",
            "transformers",
            "accelerate",
            "peft",
            "safetensors",
        )
    )

    @app.function(
        gpu=GPU,
        image=image,
        volumes={"/weights": weights_vol, "/results": results_vol},
        timeout=60 * 60 * 4,
    )
    def train_lora_remote(spec_dict: dict, run_id: str) -> dict:
        from common.types import JobSpec

        fields = set(JobSpec.__dataclass_fields__)
        raw = dict(spec_dict)
        extra = dict(raw.pop("extra", {}))
        for k in list(raw.keys()):
            if k not in fields:
                extra[k] = raw.pop(k)
        spec = JobSpec(**raw, extra=extra)
        out_dir = f"/results/{run_id}"
        # train/* owned by sibling agent — import when wired in repo.
        try:
            from ._dispatch import train_job

            path = train_job(spec, out_dir)
        except ImportError as e:
            raise NotImplementedError(
                "Wire modal._dispatch.train_job -> train.sft/dpo; for Wan defaults see SPEC.md."
            ) from e
        results_vol.commit()
        return {"run_id": run_id, "lora_path": path, "out_dir": out_dir}

else:
    app = None  # type: ignore[misc, assignment]


def local_entrypoint() -> None:
    raise NotImplementedError("Use `modal run modal/train_app.py` after wiring train/*.")