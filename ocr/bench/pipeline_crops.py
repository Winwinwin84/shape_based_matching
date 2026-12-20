"""Extract the TRUE pipeline rec crops: run textdet, mirror the split stage
(exp_h prior + split_quad_bands v3), warp each band with crop_line geometry,
and label each band with the user-labeled line whose quad contains its center.
This is the exact domain the recognizer sees at inference (unlike tightened
manual strips, which are tighter than det+split bands).

    python pipeline_crops.py ANNOTATIONS.jsonl OUT_DIR [textdet.onnx]

Writes OUT_DIR/strips/*.png + OUT_DIR/labels.jsonl (train_rec format).
"""
import json
import math
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_real_diag import boxes_from_probmap  # noqa: E402

REC_H, REC_W_MAX = 48, 320


def order_quad(p):
    """Mirror the C++ corner sort: any 4 points -> TL,TR,BR,BL."""
    p = np.asarray(p, np.float32).reshape(-1, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()  # d = y - x
    return np.stack([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])


def det_boxes(sess, img):
    h, w = img.shape[:2]
    x = cv2.resize(img, (320, 320))
    x = (x.astype(np.float32) / 255 - 0.5) / 0.5
    prob = np.squeeze(sess.run(None, {"input": x.transpose(2, 0, 1)[None]})[0])
    return [order_quad(b) for b in boxes_from_probmap(prob, w / prob.shape[1], h / prob.shape[0])]


def warp_native(img, q):
    q = np.asarray(q, np.float32).reshape(4, 2)
    bw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    bh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    W, H = max(4, int(round(bw))), max(4, int(round(bh)))
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (W, H)), W, H


def ink_profile(up):
    g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if cv2.countNonZero(th) > th.size // 2:
        th = 255 - th
    raw = th.sum(axis=1) / 255.0
    return np.convolve(raw, np.ones(3) / 3, mode="same")


def count_runs(prof, thr_frac, min_valley_frac, depth_frac):
    H = len(prof)
    peak = prof.max()
    if peak <= 0:
        return 1
    thr = thr_frac * peak
    min_valley = max(2, int(H * min_valley_frac))
    segs, start, end, below = [], None, None, 0
    for y in range(H):
        if prof[y] > thr:
            if start is None:
                start = y
            end = y
            below = 0
        else:
            below += 1
            if below >= min_valley and start is not None:
                segs.append((start, end))
                start = None
    if start is not None:
        segs.append((start, end))
    if not segs:
        return 1
    runs = 1
    for a, b in zip(segs, segs[1:]):
        if prof[a[1]:b[0] + 1].min() < depth_frac * peak:
            runs += 1
    return runs


def split_bands(img, q, exp_h):
    """Mirror split_quad_bands (v3)."""
    up, W, H = warp_native(img, q)
    prof = ink_profile(up)
    k_runs = count_runs(prof, 0.45, 0.04, 0.20)
    q = np.asarray(q, np.float32).reshape(4, 2)
    bw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    bh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if exp_h > 8.0 and H >= 1.6 * exp_h:
        k = max(2, int(round(H / exp_h)))
    elif exp_h <= 8.0 and k_runs >= 2 and H >= 2 * k_runs * 12:
        k = min(4, k_runs)
    elif exp_h <= 8.0 and H > W:
        k = 2
    else:
        k = 0
    if k < 2:
        return [q]
    cuts = [0]
    for j in range(1, k):
        c0 = j * H // k
        lo, hi = max(1, c0 - H // (2 * k)), min(H - 1, c0 + H // (2 * k))
        best = lo
        for y in range(lo, hi):
            if prof[y] < prof[best]:
                best = y
        cuts.append(best)
    cuts.append(H)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 12:
            continue
        f0, f1 = a / H, b / H
        TL = q[0] + (q[3] - q[0]) * f0
        TR = q[1] + (q[2] - q[1]) * f0
        BR = q[1] + (q[2] - q[1]) * f1
        BL = q[0] + (q[3] - q[0]) * f1
        out.append(np.stack([TL, TR, BR, BL]))
    return out or [q]


def crop_line(img, quad):
    q = np.asarray(quad, np.float32).reshape(4, 2)
    bw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    bh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if bh < 1.0:
        return None, 0
    rw = math.ceil(REC_H * bw / bh)
    rw = min(REC_W_MAX, max(8, (rw + 7) // 8 * 8))
    dst = np.array([[0, 0], [rw, 0], [rw, REC_H], [0, REC_H]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (rw, REC_H)), rw


def main():
    ann_path, out = sys.argv[1], sys.argv[2]
    det = sys.argv[3] if len(sys.argv) > 3 else \
        r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\pkg_mix3\textdet.onnx"
    sess = ort.InferenceSession(det, providers=["CPUExecutionProvider"])
    strips = os.path.join(out, "strips")
    os.makedirs(strips, exist_ok=True)
    rows = []
    for line in open(ann_path, encoding="utf-8"):
        r = json.loads(line)
        img = cv2.imread(r.get("abs") or r["file"])
        if img is None:
            continue
        boxes = det_boxes(sess, img)
        hs = []
        for b in boxes:
            q = np.asarray(b, np.float32).reshape(4, 2)
            bw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
            bh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
            if bw > 1.3 * bh and bh >= 32.0:
                hs.append(bh)
        exp_h = float(np.median(hs)) if hs else 0.0
        bands = [bd for b in boxes for bd in split_bands(img, np.asarray(b, np.float32), exp_h)]
        # match bands to user lines: band center inside user quad
        quads = [(np.asarray(ln["quad"], np.float32).reshape(4, 2), ln["text"])
                 for ln in r["lines"]]
        base = os.path.splitext(os.path.basename(r["file"]))[0]
        bi = 0
        for bd in bands:
            c = bd.mean(0)
            text = None
            for uq, t in quads:
                if cv2.pointPolygonTest(uq, (float(c[0]), float(c[1])), False) >= 0:
                    text = t
                    break
            if text is None:
                continue
            crop, rw = crop_line(img, bd)
            if crop is None:
                continue
            name = f"{base}_{bi:02d}.png"
            bi += 1
            cv2.imwrite(os.path.join(strips, name), crop)
            rows.append({"file": f"strips/{name}", "text": text, "h": REC_H, "w": rw})
        print(f"{base[:40]:42s} det={len(boxes)} bands={len(bands)} matched={bi}")
    with open(os.path.join(out, "labels.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"pipeline strips={len(rows)} -> {out}")


if __name__ == "__main__":
    main()
