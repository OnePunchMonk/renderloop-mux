All fixes are in place. Everything else in the two reviews lives in `serve/`, `modal/`, `agent/`, or `eval/generate.py`, which are outside my assigned scope.

| item | fixed | file |
|---|---|---|
| mistral #13 — WIDTH/HEIGHT swapped, portrait render vs 60×104 latent grid | yes | `data/render.py` (`WIDTH=832`, `HEIGHT=480`, i.e. H480×W832) |
| cursor #10 — DPO fell back to `spec.lr` (1e-4) instead of SPEC LoRA 2 lr 1e-5 | yes | `train/dpo.py` (`DEFAULT_LR = 1e-5`, used when `extra['lr']` unset) |
| cursor #7 / mistral #12 — `fit_probe(train_frames)` with implicit pair-unpacking crashed on uint8 frames | yes | `eval/style_probe.py` (`labels` is now a required explicit arg; `LABEL_BASE=0` / `LABEL_RENDERED=1` plus `rendered_vs_base_labels()` define the rendered-vs-base labels) |

Notes:
- The remaining `fit_probe` caller, `modal/_dispatch.py:78`, still calls `fit_probe(train_frames)` without labels — it will now raise a clear `ValueError` instead of a `TypeError` deep in the probe. Fixing that call site is in `modal/`, outside this task's scope.
- `train/_common.py`'s `LORA_TARGET_MODULES` (cursor #2) already uses the correct diffusers `attn1`/`attn2`/`ffn` names; the patch-side fix belongs to `serve/`.
- I couldn't run `py_compile` (shell python is blocked in this environment), but all three edits were re-read and verified in place.
