"""Sample frames from a TFT recording: find the game area, crop it, scale it to the size of the
region map for its shape.

Works for any window size whose aspect ratio has a region map; refuses other shapes, so the
map can't silently read the wrong pixels.

    python3 src/frames.py ~/tftvods/game.mp4 --every 10
"""
import argparse
import collections
import re
import subprocess
import sys
from pathlib import Path

import regions


def parse_crops(ffmpeg_log):
    """Most common crop=W:H:X:Y in cropdetect output.

    >>> parse_crops("x crop=1736:1080:0:0\\ny crop=1736:1080:0:0\\nz crop=1920:1080:0:0")
    (1736, 1080, 0, 0)
    """
    crops = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", ffmpeg_log)
    if not crops:
        raise ValueError("cropdetect found nothing")
    return tuple(map(int, collections.Counter(crops).most_common(1)[0][0]))


def game_area(video):
    """(w, h, x, y) of the game inside the video frame.

    shortcut: measured once per file; if the window is resized mid-recording, detect per segment.
    """
    duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True).stdout)
    at = min(120, duration / 2)  # loading screens are black and fool cropdetect
    log = subprocess.run(
        ["ffmpeg", "-v", "info", "-ss", str(at), "-i", str(video), "-t", "5",
         "-vf", "cropdetect=limit=24:round=2", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    return parse_crops(log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--every", type=float, default=10, help="seconds between frames")
    p.add_argument("--out", type=Path, help="default: data/frames/<video name>")
    a = p.parse_args()

    w, h, x, y = game_area(a.video)
    try:
        path = regions.find_map(w, h)
    except ValueError as e:
        sys.exit(e)
    mw, mh = regions.size(path)
    print(f"game area {w}x{h} at ({x},{y}) -> {path.name}, scaled to {mw}x{mh}")

    out = a.out or Path("data/frames") / a.video.stem
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(a.video),
         "-vf", f"crop={w}:{h}:{x}:{y},scale={mw}:{mh}:flags=lanczos,fps=1/{a.every}",
         str(out / "f%06d.png")],
        check=True,
    )
    # rename to seconds into the video, so frames can be matched back to the timeline
    for f in sorted(out.glob("f*.png")):
        f.rename(out / f"{(int(f.stem[1:]) - 1) * a.every:07.1f}s.png")
    print(f"{len(list(out.glob('*.png')))} frames in {out}")


if __name__ == "__main__":
    main()
