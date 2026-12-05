"""Modal serving benchmark on H200 (mixed LoRA vs baselines)."""
from __future__ import annotations

try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

APP_NAME = "renderloop-mux-bench"
GPU = "H200"
DTYPE = "bfloat16"

if modal is not None:
    app = modal.App(APP_NAME)
    weights_vol = modal.Volume.from_name("renderloop-mux-weights", create_if_missing=True)
    results_vol = modal.Volume.from_name("renderloop-mux-results", create_if_missing=True)

    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch",
        "safetensors",
        "peft",
    )

    @app.function(
        gpu=GPU,
        image=image,
        volumes={"/weights": weights_vol, "/results": results_vol},
        timeout=60 * 60 * 2,
    )
    def bench_remote(
        adapter_paths: dict[str, str],
        output_json: str = "/results/bench.json",
        simulate: bool = False,
        simulate_ms: float = 50.0,
    ) -> str:
        from serve.bench import run_grid

        metrics = run_grid(adapter_paths, simulate=simulate, simulate_ms=simulate_ms)
        import json
        from pathlib import Path

        Path(output_json).write_text(json.dumps([m.__dict__ for m in metrics], indent=2))
        results_vol.commit()
        return output_json

else:
    app = None  # type: ignore[misc, assignment]