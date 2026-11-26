"""Screen-region maps: pick one by aspect ratio, expand repeated boxes, draw an overlay.

One map per aspect ratio (config/regions_<w>x<h>.json). Each map is drawn at its own `_size`;
frames are scaled to that size before reading, so any window size with a known shape works.

    python3 src/regions.py data/frames/trialrecording2/00900.0s.png overlay.png
"""
import json
import subprocess
import sys
from pathlib import Path

CONFIG_DIR = Path(__file__).parent.parent / "config"
ASPECT_TOLERANCE = 0.015  # cropdetect rounds to even pixels, so shapes are never exact


def find_map(w, h, maps=None):
    """Path of the region map whose shape matches a w x h game area.

    >>> find_map(1157, 720, {"16x10": 1736 / 1080}).name
    'regions_16x10.json'
    >>> find_map(1920, 1080, {"16x10": 1736 / 1080})
    Traceback (most recent call last):
    ...
    ValueError: no region map for a 1920x1080 game area (aspect 1.778); known: 16x10
    """
    if maps is None:
        maps = {p.stem.removeprefix("regions_"): _aspect(p) for p in CONFIG_DIR.glob("regions_*.json")}
    for name, aspect in maps.items():
        if abs(w / h - aspect) / aspect <= ASPECT_TOLERANCE:
            return CONFIG_DIR / f"regions_{name}.json"
    raise ValueError(f"no region map for a {w}x{h} game area (aspect {w / h:.3f}); "
                     f"known: {', '.join(sorted(maps)) or 'none'}")


def _aspect(path):
    w, h = json.loads(path.read_text())["_size"]
    return w / h


def size(path):
    return tuple(json.loads(Path(path).read_text())["_size"])


def load(path):
    """{name: [(x, y, w, h), ...]} with repeated boxes expanded.

    >>> expand({"box": [10, 20, 5, 5], "n": 3, "dy": 7.5})
    [(10, 20, 5, 5), (10, 28, 5, 5), (10, 35, 5, 5)]
    """
    cfg = json.loads(Path(path).read_text())
    return {k: expand(v) for k, v in cfg.items() if not k.startswith("_")}


def expand(spec):
    x, y, w, h = spec["box"]
    return [(round(x + i * spec.get("dx", 0)), round(y + i * spec.get("dy", 0)), w, h)
            for i in range(spec.get("n", 1))]


def overlay(frame, out):
    """Draw the matching map on a frame that is already scaled to that map's size."""
    w, h = map(int, subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", frame], capture_output=True, text=True, check=True).stdout.strip().split(","))
    path = find_map(w, h)
    if (w, h) != size(path):
        sys.exit(f"{frame} is {w}x{h}; extract it with frames.py so it's scaled to {size(path)}")
    boxes = [b for bs in load(path).values() for b in bs]
    vf = ",".join(f"drawbox=x={x}:y={y}:w={bw}:h={bh}:color=red@0.9:t=2" for x, y, bw, bh in boxes)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", frame, "-vf", vf, out], check=True)


if __name__ == "__main__":
    overlay(*sys.argv[1:3])
