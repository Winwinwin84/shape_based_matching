"""Build recognizer training strips from line-box annotations.

Manual boxes are looser than detector boxes, so each quad is warped at native
scale (same warp as quad_ink_profile in ocr_read.cpp), tightened to the ink
bounding box (Otsu, same polarity rule as the splitter) with a small margin,
then resized to the rec input geometry (rec_h=48, width = ceil(48*bw/bh)
rounded up to a multiple of 8, cap 320) like crop_line() does. This yields
strips in the real pipeline domain (same geometry rec sees at inference),
unlike clean synthetic strips.

    python band_crops.py ANNOTATIONS.jsonl OUT_DIR

Writes OUT_DIR/strips/*.png + OUT_DIR/labels.jsonl (train_rec format).
"""
import json
import math
import os
import sys

import cv2
import numpy as np

REC_H, REC_W_MAX = 48, 320


def warp_native(img, quad):
    q = np.asarray(quad, np.float32).reshape(4, 2)
    bw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    bh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if bh < 1.0:
        return None
    W, H = max(4, int(round(bw))), max(4, int(round(bh)))
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (W, H))


def tighten(up, margin=3):
    """Crop to the text extent using ink row/col profiles (same principle as
    the splitter): keep rows/cols whose ink count exceeds 30% of the peak.
    A plain Otsu bbox fails because chip edges/background texture also become
    'ink' but contribute few pixels per row."""
    g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if cv2.countNonZero(th) > th.size // 2:  # white = background -> invert
        th = 255 - th
    th = cv2.GaussianBlur(th, (3, 3), 0)

    def extent(prof):
        peak = prof.max()
        if peak <= 0:
            return 0, len(prof)
        idx = np.nonzero(prof > 0.3 * peak)[0]
        if len(idx) == 0:
            return 0, len(prof)
        return int(idx.min()), int(idx.max()) + 1

    y0, y1 = extent(th.sum(axis=1) / 255.0)
    x0, x1 = extent(th.sum(axis=0) / 255.0)
    y0, x0 = max(0, y0 - margin), max(0, x0 - margin)
    y1, x1 = min(th.shape[0], y1 + margin), min(th.shape[1], x1 + margin)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return up
    return up[y0:y1, x0:x1]


def to_rec_size(tight):
    h, w = tight.shape[:2]
    rw = math.ceil(REC_H * w / h)
    rw = min(REC_W_MAX, max(8, (rw + 7) // 8 * 8))
    return cv2.resize(tight, (rw, REC_H), interpolation=cv2.INTER_AREA), rw


def main():
    ann_path, out = sys.argv[1], sys.argv[2]
    strips = os.path.join(out, "strips")
    os.makedirs(strips, exist_ok=True)
    rows, n = [], 0
    for line in open(ann_path, encoding="utf-8"):
        r = json.loads(line)
        img = cv2.imread(r.get("abs") or r["file"])
        if img is None:
            print("unreadable:", r["file"])
            continue
        base = os.path.splitext(os.path.basename(r["file"]))[0]
        for i, ln in enumerate(r["lines"]):
            up = warp_native(img, ln["quad"])
            if up is None:
                continue
            crop, rw = to_rec_size(tighten(up))
            name = f"{base}_{i:02d}.png"
            cv2.imwrite(os.path.join(strips, name), crop)
            rows.append({"file": f"strips/{name}", "text": ln["text"],
                         "h": REC_H, "w": rw})
            n += 1
    with open(os.path.join(out, "labels.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"strips={n} -> {out}")


if __name__ == "__main__":
    main()
