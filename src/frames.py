"""Sample frames from a TFT recording: find the game area, crop it, scale it to the size of the
region map for its shape.

The game area is found per sampled frame, so resizing the window mid-recording is fine. Works
for any window size whose aspect ratio has a region map; stretches with another shape are
skipped, so the map can't silently read the wrong pixels.

    python3 src/frames.py ~/tftvods/game.mp4 --every 10
"""
import argparse
import collections
import re
import subprocess
import sys
from pathlib import Path

import regions


def parse_crops(ffmpeg_log, every):
    """{sample index: (w, h, x, y)} from cropdetect output; all-black frames give no entry.

    >>> log = "pts:0 t:0.000000 limit:24.000000 crop=1736:1080:0:0\\n"
    >>> log += "pts:1 t:10.000000 limit:24.000000 crop=-1920:-1080:1920:1080\\n"
    >>> log += "pts:2 t:20.000000 limit:24.000000 crop=1670:1046:0:34"
    >>> parse_crops(log, 10)
    {0: (1736, 1080, 0, 0), 2: (1670, 1046, 0, 34)}
    """
    crops = {}
    for t, *c in re.findall(r"t:([\d.]+) .*?crop=(-?\d+):(-?\d+):(-?\d+):(-?\d+)", ffmpeg_log):
        c = tuple(map(int, c))
        if c[0] > 0 and c[1] > 0:
            crops[round(float(t) / every)] = c
    return crops


def vote(crops, n, k=3):
    """Majority crop over each sample and its k neighbours on both sides; one-frame blips vanish.

    >>> a, b = (1670, 1046, 0, 34), (1670, 1080, 0, 0)
    >>> vote({0: a, 1: a, 2: b, 3: a, 4: a}, 6)
    [(1670, 1046, 0, 34), (1670, 1046, 0, 34), (1670, 1046, 0, 34), (1670, 1046, 0, 34), (1670, 1046, 0, 34), (1670, 1046, 0, 34)]
    """
    out = []
    for i in range(n):
        near = [crops[j] for j in range(i - k, i + k + 1) if j in crops]
        out.append(collections.Counter(near).most_common(1)[0][0] if near else None)
    return out


def game_areas(video, every):
    """Voted (w, h, x, y) of the game for each sample at t = i * every; None if unknown."""
    log = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(video),
         "-vf", f"fps=1/{every},cropdetect=limit=24:round=2:reset=1:skip=0", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    crops = parse_crops(log, every)
    return vote(crops, max(crops, default=-1) + 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--every", type=float, default=10, help="seconds between frames")
    p.add_argument("--out", type=Path, help="default: data/frames/<video name>")
    a = p.parse_args()

    out = a.out or Path("data/frames") / a.video.stem
    out.mkdir(parents=True, exist_ok=True)
    areas = game_areas(a.video, a.every)
    i = 0
    while i < len(areas):  # one ffmpeg run per stretch with the same game area
        j = i
        while j < len(areas) and areas[j] == areas[i]:
            j += 1
        start, end = i * a.every, j * a.every
        if areas[i] is None:
            print(f"{start:7.1f}-{end:7.1f}s  black, skipped")
            i = j
            continue
        w, h, x, y = areas[i]
        try:
            path = regions.find_map(w, h)
        except ValueError as e:
            print(f"{start:7.1f}-{end:7.1f}s  skipped: {e}")
            i = j
            continue
        mw, mh = regions.size(path)
        print(f"{start:7.1f}-{end:7.1f}s  game area {w}x{h} at ({x},{y}) -> {path.name}, scaled to {mw}x{mh}")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(end - start), "-i", str(a.video),
             "-vf", f"crop={w}:{h}:{x}:{y},scale={mw}:{mh}:flags=lanczos,fps=1/{a.every}",
             "-frames:v", str(j - i), str(out / "f%06d.png")],
            check=True,
        )
        # rename to seconds into the video, so frames can be matched back to the timeline
        for f in sorted(out.glob("f*.png")):
            f.rename(out / f"{start + (int(f.stem[1:]) - 1) * a.every:07.1f}s.png")
        i = j
    print(f"{len(list(out.glob('*s.png')))} frames in {out}")


if __name__ == "__main__":
    main()
