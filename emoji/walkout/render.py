#!/usr/bin/env python3
"""'Clawd Walks Out' -- Clawd waddles across the frame, right to left, forever.

ORIGIN: found in the wild, rebuilt from concept. Nothing is copied -- the
source was read only to recover what it DOES, by measuring it frame by frame:
its eyes translate a steady 8 px per frame (so it is a walk, not a wipe), its
sprite is the 12x8 ART at cell 13 -- wider than the 104x104 viewport it was
shown through, which is why its bounding box looked pinned while he moved --
and its silhouette alternates 104 px / 92 px tall on a two-frame cycle, bottom
pinned. That last one is the whole animation: the waddle is a vertical SQUASH,
not a leg cycle.

This rebuild keeps the motion and re-derives the rest in house style: the
canonical shared ART, the sacred 2 px white outline, and a wrap that makes the
loop seamless instead of a one-shot entrance.

  walk  : he travels at a constant PERIOD/F px per frame and wraps -- he is
          fully off the right edge exactly as he re-enters on the left, so
          frame F is frame 0.
  waddle: alternating frames squash him by SQUASH px with his feet pinned,
          which is the original's two-pose bounce.

NOTE: unlike every other variant here, this one deliberately runs off the
canvas edge -- walking on and off IS the emoji, so CONTRIBUTING's "never crop"
taste rule cannot apply. Nothing is clipped accidentally: the wrap is exact.

Seamless by construction: position is (PERIOD * f / F) mod PERIOD and the
waddle is a function of f mod 2, so f=0 and f=F are identical.
Outputs the still + gif.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.clawd import ART, CLAWD_RGB, EYE_RGB, WHITE_RGB, border_mask, pen_disk

OUT = Path(__file__).resolve().parent
NAME = "clawd_walkout"

N = 128
F = 24
DUR = 90
SCALE = 10                       # 12x8 art -> 120x80

MIRROR = True                    # walkin/render.py is this file with MIRROR=False

# ---- palette (P-mode GIF: index 0 is transparent) --------------------------
COLORS = [
    (0, 0, 0),                   # 0 transparent slot
    WHITE_RGB,                   # 1 outline
    CLAWD_RGB,                   # 2 body
    EYE_RGB,                     # 3 eyes
]
T, OUTLINE, BODY, EYE = range(4)
PAL = bytes([c for rgb in COLORS for c in rgb] + [0] * (768 - 3 * len(COLORS)))

# ---- layout / motion -------------------------------------------------------
SH, SW = 8 * SCALE, 12 * SCALE           # sprite 80 x 120
PAD = 2                                  # room the outline needs on every side
W = SW + 2 * PAD                         # 124: his full footprint
PERIOD = N + W                           # 252: full canvas + a full body length
FEET_Y = N - 4                           # where his feet land

SQUASH = 5                               # waddle depth (px), bottom pinned


def sprite():
    """Rasterise the shared ART grid onto a padded layer, outline baked in."""
    g = np.zeros((SH + 2 * PAD, SW + 2 * PAD), dtype=np.uint8)
    for r, row in enumerate(ART):
        for c, ch in enumerate(row):
            if ch == ".":
                continue
            g[PAD + r * SCALE:PAD + (r + 1) * SCALE,
              PAD + c * SCALE:PAD + (c + 1) * SCALE] = EYE if ch == "O" else BODY
    g[border_mask(g > 0, pen_disk(2))] = OUTLINE
    return g[:, ::-1].copy() if MIRROR else g


SPRITE = sprite()


def squashed(A, dh):
    """Vertically compress a layer by dh px (nearest-neighbour, so it stays
    pixel-art). The caller pins the feet by shifting the blit."""
    if dh == 0:
        return A
    h, w = A.shape
    im = Image.new("P", (w, h))
    im.frombytes(A.tobytes())
    return np.asarray(im.resize((w, h - dh), Image.NEAREST))


def blit(g, arr, y0, x0):
    h, w = arr.shape
    ys, xs = max(0, -y0), max(0, -x0)
    ye, xe = min(h, N - y0), min(w, N - x0)
    if ys >= ye or xs >= xe:
        return
    src = arr[ys:ye, xs:xe]
    view = g[y0 + ys:y0 + ye, x0 + xs:x0 + xe]
    view[src != 0] = src[src != 0]


def compose(f):
    g = np.zeros((N, N), dtype=np.uint8)

    dh = SQUASH if f % 2 else 0                     # the two-pose waddle
    body = squashed(SPRITE, dh)
    y0 = FEET_Y - body.shape[0]                     # feet stay on the floor

    travel = PERIOD * f / F
    x0 = int(round(travel)) - W                     # -W (fully off) .. N (fully off)
    if MIRROR:
        x0 = N - W - x0
    blit(g, body, y0, x0)
    return g


def save():
    frames = []
    for f in range(F):
        im = Image.frombytes("P", (N, N), compose(f).tobytes())
        im.putpalette(PAL)
        frames.append(im)

    frames[F // 2].convert("RGBA").save(OUT / f"{NAME}_still.png")   # mid-stride
    gif = OUT / f"{NAME}.gif"
    frames[0].save(
        gif, save_all=True, append_images=frames[1:], duration=DUR, loop=0,
        transparency=T, disposal=2, optimize=False,
    )
    kb = gif.stat().st_size / 1024
    assert kb <= 128, f"{gif.name} is {kb:.0f} KB — over Slack's 128 KB cap"
    print(f"{NAME}: {F} frames @ {DUR}ms, gif={kb:.0f} KB")


if __name__ == "__main__":
    save()
