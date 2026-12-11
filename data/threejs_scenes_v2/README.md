# threejs_scenes/

- `scenes.json` — 30 LLM-authored low-poly scenes with a strict **scene-level split**
  (24 train / 6 held-out) so identical geometry never appears in both train and eval.
- `scene_template.js` — Three.js gray-blockout template (flat gray materials, hemisphere
  light) rendered by `../render_headless.py` into 33-frame / 480x832 / 16 fps clips.
  30 scenes x 5 camera paths = 150 clips.

Entity correspondence metrics (temporal IoU, position match) are computed against the
`userData.is_entity` character in `eval/style_dino.py`.
