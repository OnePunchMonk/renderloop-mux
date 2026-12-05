"""Headless render of three.js scenes along camera paths to mp4.

Renders 33 frames at 480x832, 16 fps, pipes PNG frames into ffmpeg (libx264).

Usage:
    python data/render.py data/scenes/scene_01.html out.mp4 --path orbit

Camera paths (keyframes are interpolated per frame):
    orbit, dolly_in, pan_left, tilt_up, track_side
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

FRAME_COUNT = 33
# SPEC: 480x832 is H480 x W832 (matches the 60x104 latent grid); WIDTH is the long side.
WIDTH = 832
HEIGHT = 480
FPS = 16

CAMERA_PATHS: dict[str, list[tuple[float, float, float, float, float, float]]] = {
    # each keyframe: (pos_x, pos_y, pos_z, target_x, target_y, target_z)
    "orbit": [(-6.0, 3.0, 0.0, 0.0, 1.0, 0.0), (0.0, 3.0, 6.0, 0.0, 1.0, 0.0),
              (6.0, 3.0, 0.0, 0.0, 1.0, 0.0), (0.0, 3.0, -6.0, 0.0, 1.0, 0.0)],
    "dolly_in": [(0.0, 2.5, 9.0, 0.0, 1.0, 0.0), (0.0, 2.0, 4.0, 0.0, 1.0, 0.0)],
    "pan_left": [(-5.0, 2.5, 5.0, 2.0, 1.0, 0.0), (-2.0, 2.5, 5.0, 4.0, 1.0, 0.0)],
    "tilt_up": [(0.0, 1.0, 6.0, 0.0, 1.0, 0.0), (0.0, 4.0, 6.0, 0.0, 3.5, 0.0)],
    "track_side": [(-5.0, 2.0, 4.0, 0.0, 1.0, 0.0), (5.0, 2.0, 4.0, 0.0, 1.0, 0.0)],
}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def keyframe_at(path: str, frame_idx: int, frame_count: int) -> tuple[float, ...]:
    """Interpolate the camera keyframes at normalized position u in [0, 1]."""
    keys = CAMERA_PATHS[path]
    u = frame_idx / max(1, frame_count - 1)
    seg = u * (len(keys) - 1)
    i = min(int(seg), len(keys) - 2)
    t = seg - i
    a, b = keys[i], keys[i + 1]
    return tuple(_lerp(a[j], b[j], t) for j in range(6))


def render_clip(scene_html: str | Path, out_mp4: str | Path, path: str = "orbit",
                frame_count: int = FRAME_COUNT, width: int = WIDTH, height: int = HEIGHT,
                fps: int = FPS) -> Path:
    """Render one clip. Requires playwright (chromium) and ffmpeg on PATH."""
    from playwright.sync_api import sync_playwright

    if path not in CAMERA_PATHS:
        raise ValueError(f"unknown camera path {path!r}; choose from {sorted(CAMERA_PATHS)}")
    scene_html = Path(scene_html).resolve()
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    keyframes = [keyframe_at(path, i, frame_count) for i in range(frame_count)]

    ffmpeg = subprocess.Popen(
        # getImageData below returns RGBA (4 bytes/px), so the rawvideo input is rgba
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
         "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(scene_html.as_uri())
            page.wait_for_function("window.renderFrame !== undefined")
            # pass the keyframes as a real list (playwright serializes it);
            # a json.dumps string would arrive as a str, not an array
            page.evaluate("keys => window.setCameraPath(keys)", keyframes)
            for i in range(frame_count):
                data_url = page.evaluate("i => window.renderFrame(i)", i)
                # decode PNG -> raw RGBA via the browser itself to avoid extra deps
                raw = page.evaluate(
                    """async ([b64, w, h]) => {
                        const img = new Image();
                        img.src = 'data:image/png;base64,' + b64;
                        await img.decode();
                        const c = document.createElement('canvas');
                        c.width = w; c.height = h;
                        const ctx = c.getContext('2d');
                        ctx.drawImage(img, 0, 0);
                        const d = ctx.getImageData(0, 0, w, h).data;
                        return Array.from(d);
                    }""",
                    [data_url.split(",", 1)[1], width, height],
                )
                ffmpeg.stdin.write(bytes(raw))
            browser.close()
    finally:
        ffmpeg.stdin.close()
        if ffmpeg.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out_mp4}")
    return out_mp4


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene_html")
    ap.add_argument("out_mp4")
    ap.add_argument("--path", default="orbit", choices=sorted(CAMERA_PATHS))
    args = ap.parse_args()
    out = render_clip(args.scene_html, args.out_mp4, args.path)
    print(out)


if __name__ == "__main__":
    main()
