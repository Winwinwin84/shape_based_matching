"""B5 fix: build recognizer strips by cropping GT quads out of FULL chip
images (synth_chip --mode full), so rec training matches the deployment
pipeline (det box -> perspective crop -> rec) instead of clean strip renders.

Jitter (--jitter N): per line, emit N extra crops with the quad randomly
scaled/shifted (simulates detector box error; detector boxes measured
IoU 0.5-0.8 vs GT).

    python ocr/tools/crop_strips.py --data <full-mode dir> --out <strips dir>
"""
import argparse
import json
import os

import cv2
import numpy as np


def order(q):
    q = np.asarray(q, np.float32).reshape(-1, 2)
    s = q.sum(1)
    d = q[:, 0] - q[:, 1]
    return np.array([q[np.argmin(s)], q[np.argmax(d)], q[np.argmax(s)], q[np.argmin(d)]], np.float32)


def jitter(q, rng):
    c = q.mean(0)
    s = rng.uniform(0.85, 1.25)
    q2 = (q - c) * s + c + rng.uniform(-4, 4, 2)
    return q2.astype(np.float32)


def crop(img, q, h=48):
    q = order(q)
    bw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    bh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if bh < 2 or bw < 2:
        return None
    # cap at the rec width budget (to_blob truncates beyond 320, so shrink
    # very wide lines instead of losing their tail)
    rw = max(8, min(320, int(round(h * bw / bh))))
    dst = np.array([[0, 0], [rw, 0], [rw, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, m, (rw, h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="synth_chip --mode full dir (images/ + annotations.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jitter", type=int, default=1, help="extra jittered crops per line (0 = tight only)")
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "strips"), exist_ok=True)
    rows = []
    seen = set()
    n = 0
    with open(os.path.join(args.data, "annotations.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            a = json.loads(line)
            img = cv2.imread(os.path.join(args.data, a["file"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            for j, l in enumerate(a["lines"]):
                q0 = np.asarray(l["quad"], np.float32).reshape(4, 2)
                variants = [q0] + [jitter(q0, rng) for _ in range(args.jitter)]
                for v, q in enumerate(variants):
                    s = crop(img, q)
                    if s is None:
                        continue
                    name = f"strips/s_{i:05d}_{j:02d}_{v}.png"
                    assert name not in seen, f"duplicate strip name {name}"
                    seen.add(name)
                    cv2.imwrite(os.path.join(args.out, name), s)
                    rows.append({"file": name, "text": l["text"], "h": s.shape[0], "w": s.shape[1]})
                    n += 1
    with open(os.path.join(args.out, "labels.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"cropped {n} strips -> {args.out}")


if __name__ == "__main__":
    main()
