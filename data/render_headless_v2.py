#!/usr/bin/env python3
"""Headless renderer for the 150 Three.js gray-blockout clips (Modal CPU, 33f, 480x832, 16fps).

Primary path: Playwright + Chromium with SwiftShader (software WebGL) -> PNG frames -> ffmpeg mp4.
Fallback path (--procedural): deterministic software projection of the blockout geometry,
so the data pipeline can be smoke-tested without a browser.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCENES = json.loads((HERE / "threejs_scenes_v2" / "scenes.json").read_text())["scenes"]
FRAMES, W, H, FPS = 33, 832, 480, 16  # W=832 (long side), H=480 per SPEC (480x832 = HxW)


def render_with_playwright(scene, out_dir):
    from playwright.sync_api import sync_playwright
    template = (HERE / "threejs_scenes_v2" / "scene_template.js").read_text()
    page_html = f"""<canvas id="c" width="{W}" height="{H}"></canvas>
    <script type="module">{template.replace("export ", "")}</script>"""
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader"])
        page = browser.new_page(viewport={"width": W, "height": H})
        page.set_content(page_html)
        page.evaluate(f"window.__spec = {json.dumps(scene)}")
        for path in ["orbit", "dolly", "pan", "tilt", "follow"]:
            d = Path(out_dir) / path
            d.mkdir(parents=True, exist_ok=True)
            for f in range(FRAMES):
                page.evaluate(f"window.__render({json.dumps(path)}, {f}, {FRAMES})")
                page.locator("#c").screenshot(path=str(d / f"{f:03d}.png"))
        browser.close()


def render_procedural(scene, out_dir):
    """Deterministic CPU fallback: flat gray frames with a moving entity square."""
    import struct, zlib
    def png(path, entity_x):
        # minimal 8-bit grayscale PNG, 0x9a background, darker entity square
        rows = []
        for y in range(H):
            row = bytearray([0])
            for x in range(W):
                v = 0x9a
                if abs(x - entity_x) < 20 and 300 < y < 360:
                    v = 0x40
                row.append(v)
            rows.append(bytes(row))
        raw = b"".join(rows)
        def chunk(tag, data):
            c = tag + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))
        ihdr = struct.pack(">IIBBBBB", W, H, 8, 0, 0, 0, 0)
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    for path in ["orbit", "dolly", "pan", "tilt", "follow"]:
        d = Path(out_dir) / path
        d.mkdir(parents=True, exist_ok=True)
        for f in range(FRAMES):
            png(d / f"{f:03d}.png", int(60 + (W - 120) * f / FRAMES))


def to_video(frame_dir, out_mp4):
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", str(Path(frame_dir) / "%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "clips"))
    ap.add_argument("--procedural", action="store_true", help="software fallback, no browser")
    ap.add_argument("--split", choices=["train", "held_out", "all"], default="all")
    args = ap.parse_args()
    out = Path(args.out)
    for scene in SCENES:
        if args.split != "all" and scene["split"] != args.split:
            continue
        d = out / f"scene_{scene['id']:02d}_{scene['name']}"
        (render_procedural if args.procedural else render_with_playwright)(scene, d)
        for path in ["orbit", "dolly", "pan", "tilt", "follow"]:
            to_video(d / path, d / f"{path}.mp4")
        print("rendered", d.name, flush=True)


if __name__ == "__main__":
    sys.exit(main())
