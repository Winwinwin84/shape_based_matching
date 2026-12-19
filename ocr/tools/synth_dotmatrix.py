#!/usr/bin/env python3
"""WS-B: dot-matrix strip generator for recognizer fine-tuning.

The customer IC markings are DOT-MATRIX laser etch (each glyph stroke is a
pattern of dots), but synth_chip.py renders solid-stroke text — that domain gap
is why the recognizer emits phantom characters on real dot-matrix crops. This
renders text, converts the glyph strokes to a dot pattern at a random pitch,
blurs so dots partially merge (matching the customer laser), etches onto a
light or dark substrate with random polarity, then reuses synth_chip's
photometric degradation. Output matches the rec training format
(strips/*.png at height 48 + labels.jsonl).

Offline tool: Python only, never shipped in shm.dll.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth_chip as sc  # reuse fonts, photometric, epoxy_base, pick

# Real product line strings (per-line ground truth) + generic breadth strings.
PRODUCT_LINES = ["AH", "OK", "ASI", "019", "890", "AZI", "149", "229",
                 "V", "V3", "VZ7", "AHOK", "AZI149", "149150"]


def dot_matrix(mask, pitch, radius):
    """Turn a solid glyph mask (0..255) into a dot pattern."""
    h, w = mask.shape
    dots = np.zeros((h, w), np.float32)
    for y in range(0, h, pitch):
        for x in range(0, w, pitch):
            if mask[y:y + pitch, x:x + pitch].mean() > 110:
                cv2.circle(dots, (x + pitch // 2, y + pitch // 2), radius, 1.0, -1, cv2.LINE_AA)
    return dots


def make_strip(rng, fonts, text, w=480, h=96):
    fsize = int(rng.integers(34, 60))
    font_path, _ = rng.choice(fonts)
    font = ImageFont.truetype(font_path, fsize)
    tmp = Image.new("L", (w, h), 0)
    ImageDraw.Draw(tmp).text((w // 2, h // 2), text, font=font, fill=255, anchor="mm")
    glyph = np.asarray(tmp)
    ys, xs = np.where(glyph > 8)
    if len(xs) == 0:
        return None
    pitch = int(rng.integers(3, 6))
    radius = max(1, int(pitch * rng.uniform(0.40, 0.55)))
    dots = dot_matrix(glyph, pitch, radius)
    # merge dots a little (laser bleed / defocus)
    dots = cv2.GaussianBlur(dots, (0, 0), rng.uniform(0.3, 1.0))
    dots = np.clip(dots * rng.uniform(1.0, 1.6), 0, 1)

    dark_chip = rng.random() < 0.5
    if dark_chip:
        img = sc.epoxy_base(rng, w, h)
        etch = float(img.mean()) + rng.uniform(60, 110)     # light dots on dark
    else:
        img = np.zeros((h, w, 3), np.float32) + rng.uniform(195, 235)
        img += rng.normal(0, 2.0, (h, w, 1))
        etch = float(img.mean()) - rng.uniform(90, 150)     # dark dots on light
    for c in range(3):
        img[:, :, c] += dots * (etch - img[:, :, c])
    img = sc.photometric(rng, img, sc.DIFF["medium"])

    ys, xs = np.where(dots > 0.25)
    if len(xs) == 0:
        return None
    x1, x2 = max(0, xs.min() - 6), min(w, xs.max() + 7)
    y1, y2 = max(0, ys.min() - 6), min(h, ys.max() + 7)
    crop = img[y1:y2, x1:x2]
    nh = 48
    nw = max(8, int(round(crop.shape[1] * nh / crop.shape[0])))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    return crop


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--empty-frac", type=float, default=0.05,
                    help="fraction of background-only (empty-label) strips to suppress phantom chars")
    ap.add_argument("--strings", default="",
                    help="comma-separated replacement for the product-line string pool")
    args = ap.parse_args()
    pool = [s for s in args.strings.split(",") if s] or PRODUCT_LINES
    rng = np.random.default_rng(args.seed)
    fonts = sc.gen_font_avail()
    out = Path(args.out)
    (out / "strips").mkdir(parents=True, exist_ok=True)
    recs, i = [], 0
    while i < args.count:
        if rng.random() < args.empty_frac:
            text = ""
            img = sc.epoxy_base(rng, 480, 96) if rng.random() < 0.5 else \
                np.zeros((96, 480, 3), np.float32) + rng.uniform(195, 235)
            img = sc.photometric(rng, img, sc.DIFF["medium"])
            crop = cv2.resize(img, (96, 48), interpolation=cv2.INTER_AREA)
        else:
            if rng.random() < 0.4:
                text = sc.pick(rng, pool)
            else:
                n = int(rng.integers(2, 5))
                text = "".join(sc.pick(rng, sc.CHARSET) for _ in range(n))
            crop = make_strip(rng, fonts, text)
            if crop is None:
                continue
        name = f"dm_{i:06d}.png"
        cv2.imwrite(str(out / "strips" / name), crop.astype(np.uint8))
        recs.append({"file": f"strips/{name}", "text": text, "h": 48, "w": crop.shape[1]})
        i += 1
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"dot-matrix strips: {len(recs)} -> {out}")


if __name__ == "__main__":
    main()
