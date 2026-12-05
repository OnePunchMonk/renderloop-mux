"""Modal eval app: teacher + student metrics on H200."""
from __future__ import annotations

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = "renderloop-mux-eval"
GPU = "H200"
DTYPE = "bfloat16"

if modal is not None:
    app = modal.App(APP_NAME)
    weights_vol = modal.Volume.from_name("renderloop-mux-weights", create_if_missing=True)
    results_vol = modal.Volume.from_name("renderloop-mux-results", create_if_missing=True)

    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "safetensors",
    )

    @app.function(
        gpu=GPU,
        image=image,
        volumes={"/weights": weights_vol, "/results": results_vol},
        timeout=60 * 60 * 2,
    )
    def evaluate_remote(
        lora_path: str | None,
        model: str,
        prompts: list[str],
        seeds: list[int],
        run_id: str,
        lora_kind: str | None = None,
        persist_dir: str = "/tmp/renderloop-mux/probes",
    ) -> list[dict]:
        try:
            from ._dispatch import evaluate_lora

            scores = evaluate_lora(
                lora_path,
                model,
                prompts,
                seeds,
                lora_kind=lora_kind,  # type: ignore[arg-type]
                persist_dir=persist_dir,
            )
            return [s.__dict__ if hasattr(s, "__dict__") else dict(s) for s in scores]
        except ImportError as e:
            raise NotImplementedError(
                "Wire modal._dispatch.evaluate_lora; student path requires Self-Forcing."
            ) from e

else:
    app = None  # type: ignore[misc, assignment]