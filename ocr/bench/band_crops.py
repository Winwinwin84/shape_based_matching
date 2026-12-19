"""Build recognizer training strips from line-box annotations: warp each
labeled quad to the rec input size exactly like crop_line() in ocr_read.cpp
(rec_h=48, width = ceil(48*bw/bh) rounded up to a multiple of 8, cap 320).
This yields strips in the real pipeline domain (same geometry rec sees at
inference), unlike clean synthetic strips.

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


def crop_line(img, quad):
    q = np.asarray(quad, np.float32).reshape(4, 2)
    bw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    bh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if bh < 1.0:
        return None, 0
    rw = math.ceil(REC_H * bw / bh)
    rw = min(REC_W_MAX, max(8, (rw + 7) // 8 * 8))
    dst = np.array([[0, 0], [rw, 0], [rw, REC_H], [0, REC_H]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (rw, REC_H)), rw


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
            crop, rw = crop_line(img, ln["quad"])
            if crop is None:
                continue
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
