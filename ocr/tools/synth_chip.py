#!/usr/bin/env python3
"""B1: deterministic synthetic IC-chip marking renderer (Track B dataset engine).

Modes
  full    chip images (640x640) with 1-3 laser-etched marking lines,
          quad annotations per line -> images/*.png + annotations.jsonl
  strips  single-line text crops for recognition training
          -> strips/*.png + labels.jsonl

Everything is driven by --seed: the same arguments + seed regenerate a
byte-identical dataset (used by B3/B4/B5/B10 for reproducibility).

Degradation model (see ocr/DATASET.md for the inventory):
  epoxy texture, laser-etch contrast, perspective tilt, surface curvature
  (parabolic warp), rotation, defocus blur, sensor noise, uneven lighting,
  specular glare blobs, salt-pepper speckle.

Offline tool: Python only, never shipped in shm.dll.
"""
import argparse
import json
import string
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --------------------------------------------------------------------------
# Font inventory (installed Windows fonts, used for OFFLINE dataset synthesis
# only; nothing is redistributed). DIN-like and monospace faces dominate real
# IC top-side laser marks.
FONT_CANDIDATES = [
    ("C:/Windows/Fonts/bahnschrift.ttf", "Bahnschrift (DIN-like)"),
    ("C:/Windows/Fonts/bahnschrift.ttf", "Bahnschrift (DIN-like)"),
    ("C:/Windows/Fonts/arialbd.ttf", "Arial Bold"),
    ("C:/Windows/Fonts/arial.ttf", "Arial"),
    ("C:/Windows/Fonts/consolab.ttf", "Consolas Bold"),
    ("C:/Windows/Fonts/consola.ttf", "Consolas"),
    ("C:/Windows/Fonts/courbd.ttf", "Courier New Bold"),
    ("C:/Windows/Fonts/lucon.ttf", "Lucida Console"),
    ("C:/Windows/Fonts/verdana.ttf", "Verdana"),
    ("C:/Windows/Fonts/tahomabd.ttf", "Tahoma Bold"),
    ("C:/Windows/Fonts/segoeui.ttf", "Segoe UI"),
    ("C:/Windows/Fonts/georgia.ttf", "Georgia"),
]

# Full charset union across product lines (documented in DATASET.md).
CHARSET = string.ascii_uppercase + string.digits + "-./#"

EPOXY_COLORS = [  # BGR
    (46, 62, 44),    # classic dark green solder mask
    (38, 44, 52),    # green-blue
    (40, 40, 42),    # black oxide
    (58, 58, 60),    # grey ceramic
    (52, 46, 40),    # brown-ish epoxy
]

DIFF = {
    # size range (px), etch delta (levels), blur sigma, noise sigma,
    # glare prob, tilt %, curvature amp (px), rot deg
    "easy":   dict(size=(44, 64), delta=(45, 75), blur=(0.0, 0.6), noise=(1.5, 3.5),
                   glare=0.10, tilt=1.0, curv=3.0, rot=0.8),
    "medium": dict(size=(32, 50), delta=(30, 55), blur=(0.4, 1.1), noise=(2.5, 6.0),
                   glare=0.30, tilt=1.8, curv=5.0, rot=1.2),
    "hard":   dict(size=(22, 36), delta=(20, 40), blur=(0.8, 1.6), noise=(4.0, 9.0),
                   glare=0.50, tilt=2.6, curv=7.0, rot=1.6),
}


# --------------------------------------------------------------------------
def gen_font_avail():
    return [(p, n) for p, n in FONT_CANDIDATES if Path(p).exists()]


def pick(rng, seq):
    """rng.choice refuses str; index instead."""
    return seq[int(rng.integers(len(seq)))]


def rand_str(rng, n, alphabet=string.ascii_uppercase + string.digits):
    return "".join(pick(rng, alphabet) for _ in range(n))


def gen_lines(rng, product):
    """Return list of marking strings for one product line."""
    if product == "MCU":
        brand = rng.choice(["ACM", "SHM", "VTA", "NEX", "KYOC"])
        fam = pick(rng, "AFGL") + str(int(rng.integers(0, 9))) + pick(rng, "13478")
        lines = [f"{brand}{fam}{int(rng.integers(100, 999))}"]
        if rng.random() < 0.85:                       # date code YYWW
            lines.append(f"{int(rng.integers(21, 29))}{int(rng.integers(1, 52)):02d}")
        if rng.random() < 0.55:                       # lot / wafer trace code
            lines.append(pick(rng, string.ascii_uppercase) + str(int(rng.integers(1, 9)))
                         + pick(rng, string.ascii_uppercase) + str(int(rng.integers(10, 99))))
    elif product == "DISCRETE":
        style = int(rng.integers(0, 2))
        if style == 0:
            part = f"2N{int(rng.integers(1000, 9999))}"
        elif style == 1:
            part = pick(rng, "ABCMIRS") + pick(rng, "ABCMIRS") + str(int(rng.integers(100, 999)))
        else:
            part = pick(rng, "SIIRST") + str(int(rng.integers(10, 99))) + pick(rng, "ABCE") + str(int(rng.integers(0, 9)))
        lines = [part]
        if rng.random() < 0.70:
            lines.append(str(int(rng.integers(1000, 9999))))  # batch digits
    else:  # SENSOR / mixed marking with punctuation
        lines = ["#" + pick(rng, string.ascii_uppercase) + str(int(rng.integers(1000, 9999)))]
        if rng.random() < 0.6:
            lines.append(f"LOT {pick(rng, string.ascii_uppercase)}{int(rng.integers(1, 9))}-{int(rng.integers(10, 99))}")
        if rng.random() < 0.35:
            lines.append(pick(rng, string.ascii_uppercase) + "." + str(int(rng.integers(1, 9))))
    return lines


# --------------------------------------------------------------------------
def epoxy_base(rng, w, h):
    """Epoxy background: flat colour + fine grain + low-frequency mottling."""
    base = np.array(rng.choice(EPOXY_COLORS), dtype=np.float32)
    img = np.zeros((h, w, 3), np.float32) + base
    img += rng.normal(0, 2.0, (h, w, 1)).astype(np.float32)          # fine grain
    lo = rng.normal(0, 1.0, (h // 6 + 2, w // 6 + 2, 1)).astype(np.float32)
    lo = cv2.resize(lo.squeeze(-1), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    img += lo * 2.0                                                    # mottling
    # optional pin-1 dimple (not text, realism only)
    if rng.random() < 0.5:
        cx = rng.choice([w // 8, 7 * w // 8])
        cy = rng.choice([h // 8, 7 * h // 8])
        v = float(img.mean())
        r = int(rng.integers(8, 14))
        cv2.circle(img, (cx, cy), r, (v * 0.55,) * 3, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (v * 1.25,) * 3, 1, cv2.LINE_AA)
    return img


def render_flat(rng, fonts, cfg, product, w=640, h=640):
    """Flat (unwarped) chip face with text. Returns img float32, quads, texts."""
    img = epoxy_base(rng, w, h)
    lines = gen_lines(rng, product)
    n_lines = len(lines)
    fsize = int(rng.integers(*cfg["size"]))
    font_path, _ = rng.choice(fonts)
    font = ImageFont.truetype(font_path, fsize)
    spacing = int(fsize * rng.uniform(1.25, 1.55))
    block_h = spacing * n_lines
    y0 = h // 2 - block_h // 2 + int(rng.integers(-h // 16, h // 16))
    x0 = w // 2 + int(rng.integers(-w // 16, w // 16))

    delta = rng.uniform(*cfg["delta"])
    bright = rng.random() < 0.8   # laser ablation usually lightens epoxy
    base_lum = float(img.mean())
    etch_rgb = tuple(int(np.clip(base_lum + (delta if bright else -delta), 0, 255)) for _ in range(3))

    quads = []
    for i, text in enumerate(lines):
        # measure on a scratch mask so the annotation box is tight
        tmp = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(tmp)
        d.text((x0, y0 + i * spacing), text, font=font, fill=255, anchor="mm")
        m = cv2.cvtColor(np.asarray(tmp), cv2.COLOR_GRAY2BGR)
        ys, xs = np.where(m[:, :, 0] > 8)
        if len(xs) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        quads.append([x1, y1, x2, y1, x2, y2, x1, y2])

        # etch mask with per-pixel depth variation (laser power ripple)
        mask = m[:, :, 0].astype(np.float32) / 255.0
        ripple = cv2.GaussianBlur(rng.normal(1.0, 0.18, (h, w)).astype(np.float32), (0, 0), 2.0)
        mask *= np.clip(ripple, 0.55, 1.45)
        for c in range(3):
            img[:, :, c] += mask * (etch_rgb[c] - img[:, :, c])
    return img, quads, lines


def warp_geometry(rng, img, quads, cfg):
    """Rotation + small perspective + parabolic curvature; transforms quads."""
    h, w = img.shape[:2]
    # rotation + perspective composed into one 3x3
    ang = rng.uniform(-cfg["rot"], cfg["rot"])
    m_rot = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    t = cfg["tilt"]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[rng.uniform(-t, t) * w / 100, rng.uniform(-t, t) * h / 100],
                      [w + rng.uniform(-t, t) * w / 100, rng.uniform(-t, t) * h / 100],
                      [w + rng.uniform(-t, t) * w / 100, h + rng.uniform(-t, t) * h / 100],
                      [rng.uniform(-t, t) * w / 100, h + rng.uniform(-t, t) * h / 100]])
    m_p = cv2.getPerspectiveTransform(src, dst)
    m = m_p @ np.vstack([m_rot, [0, 0, 1]])
    img = cv2.warpPerspective(img, m, (w, h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if quads:
        q = np.array(quads, np.float32).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(q, m)
        quads = q.reshape(-1, 8).tolist()

    # parabolic curvature (curved package / slight lens bend): y' = y + a*u^2, u=(x-cx)/cx
    a = rng.uniform(-cfg["curv"], cfg["curv"])
    if abs(a) > 0.5:
        xs = np.arange(w, dtype=np.float32)
        u = (xs - w / 2) / (w / 2)
        shift = (a * u * u).astype(np.float32)
        map_x, map_y = np.meshgrid(xs, np.arange(h, dtype=np.float32))
        map_y = map_y - shift[None, :]          # inverse (approx) for remap
        img = cv2.remap(img, map_x, np.clip(map_y, 0, h - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if quads:
            out = []
            for quad in quads:
                pts = np.array(quad).reshape(4, 2)
                pts[:, 1] = pts[:, 1] + a * ((pts[:, 0] - w / 2) / (w / 2)) ** 2
                out.append(pts.reshape(-1).tolist())
            quads = out
    return img, quads


def photometric(rng, img, cfg):
    h, w = img.shape[:2]
    # uneven lighting: low-frequency gain + linear gradient
    lo = rng.normal(0, 1.0, (h // 32 + 2, w // 32 + 2)).astype(np.float32)
    lo = cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC)
    gx = np.linspace(-1, 1, w, dtype=np.float32)[None, :, None]
    gain = 1.0 + lo[:, :, None] * 0.12 + gx * rng.uniform(0.0, 0.12)
    img *= gain
    # specular glare blobs
    if rng.random() < cfg["glare"]:
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        sig = rng.uniform(30, 80)
        amp = rng.uniform(25, 80)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        img += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig))[:, :, None]
    # defocus blur
    s = rng.uniform(*cfg["blur"])
    if s > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), s)
    # sensor noise
    img += rng.normal(0, rng.uniform(*cfg["noise"]), img.shape).astype(np.float32)
    # sparse speckle
    if rng.random() < 0.35:
        n = int(h * w * 0.0004)
        ys = rng.integers(0, h, n)
        xs = rng.integers(0, w, n)
        img[ys, xs] = rng.choice([0.0, 255.0], (n, 1))
    return np.clip(img, 0, 255)


# --------------------------------------------------------------------------
def make_full_dataset(out: Path, count, seed, difficulty, products):
    rng = np.random.default_rng(seed)
    fonts = gen_font_avail()
    if not fonts:
        sys.exit("no usable TrueType fonts found")
    diffs = ["easy", "medium", "hard"] if difficulty == "all" else [difficulty]
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    ann = []
    for i in range(count):
        d = DIFF[diffs[i % len(diffs)]]
        product = products[i % len(products)]
        img, quads, texts = render_flat(rng, fonts, d, product)
        img, quads = warp_geometry(rng, img, quads, d)
        img = photometric(rng, img, d)
        name = f"img_{i:05d}.png"
        cv2.imwrite(str(out / "images" / name), img.astype(np.uint8))
        ann.append({"file": f"images/{name}", "w": 640, "h": 640, "product": product,
                    "difficulty": diffs[i % len(diffs)],
                    "lines": [{"text": t, "quad": [round(v, 1) for v in q]}
                              for t, q in zip(texts, quads)]})
    with open(out / "annotations.jsonl", "w", encoding="utf-8") as f:
        for rec in ann:
            f.write(json.dumps(rec) + "\n")
    manifest = {"mode": "full", "count": count, "seed": seed, "difficulty": difficulty,
                "products": products, "charset": CHARSET,
                "fonts": sorted({n for _, n in fonts})}
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    n_lines = sum(len(a["lines"]) for a in ann)
    print(f"full: {count} images, {n_lines} text lines -> {out}")


def make_strips(out: Path, count, seed, difficulty, products):
    rng = np.random.default_rng(seed)
    fonts = gen_font_avail()
    diffs = ["easy", "medium", "hard"] if difficulty == "all" else [difficulty]
    out.mkdir(parents=True, exist_ok=True)
    (out / "strips").mkdir(exist_ok=True)
    recs = []
    for i in range(count):
        d = DIFF[diffs[i % len(diffs)]]
        text = gen_lines(rng, products[i % len(products)])[0]
        font_path, _ = rng.choice(fonts)
        fsize = int(rng.integers(*d["size"]))
        font = ImageFont.truetype(font_path, fsize)
        w, h = 480, 96
        img = epoxy_base(rng, w, h)
        delta = rng.uniform(*d["delta"])
        bright = rng.random() < 0.8
        base_lum = float(img.mean())
        etch = base_lum + (delta if bright else -delta)
        tmp = Image.new("L", (w, h), 0)
        ImageDraw.Draw(tmp).text((w // 2, h // 2), text, font=font, fill=255, anchor="mm")
        m = np.asarray(tmp).astype(np.float32) / 255.0
        ripple = cv2.GaussianBlur(rng.normal(1.0, 0.18, (h, w)).astype(np.float32), (0, 0), 2.0)
        m *= np.clip(ripple, 0.55, 1.45)
        for c in range(3):
            img[:, :, c] += m * (etch - img[:, :, c])
        img = photometric(rng, img, d)
        # tight crop + margin
        ys, xs = np.where(np.asarray(tmp) > 8)
        x1, x2 = max(0, xs.min() - 6), min(w, xs.max() + 7)
        y1, y2 = max(0, ys.min() - 6), min(h, ys.max() + 7)
        crop = img[y1:y2, x1:x2]
        # normalise to fixed height 48 for CTC training
        nh = 48
        nw = max(8, int(round(crop.shape[1] * nh / crop.shape[0])))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        name = f"strip_{i:06d}.png"
        cv2.imwrite(str(out / "strips" / name), crop.astype(np.uint8))
        recs.append({"file": f"strips/{name}", "text": text, "h": nh, "w": nw})
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    manifest = {"mode": "strips", "count": count, "seed": seed, "difficulty": difficulty,
                "products": products, "charset": CHARSET,
                "fonts": sorted({n for _, n in fonts})}
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"strips: {count} crops -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["full", "strips"], default="full")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard", "all"], default="all")
    ap.add_argument("--products", default="MCU,DISCRETE,SENSOR")
    args = ap.parse_args()
    products = args.products.split(",")
    out = Path(args.out)
    if args.mode == "full":
        make_full_dataset(out, args.count, args.seed, args.difficulty, products)
    else:
        make_strips(out, args.count, args.seed, args.difficulty, products)


if __name__ == "__main__":
    main()
