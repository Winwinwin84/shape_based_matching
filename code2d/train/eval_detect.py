"""A11: detection evaluation of the exported ONNX detector.

Post-processing mirrors the C++ OnnxQuadDetector::quads_from_probmap exactly
(threshold -> external contours -> minAreaRect -> corner ordering -> area
filter).  Metrics are computed in the 320x320 model space against the
ground-truth quad, so they describe what the C++ pipeline will localise.

Standalone:
    python eval_detect.py --model detector.onnx --data <gen dir> [--split eval]
"""

import argparse
import os

import cv2
import numpy as np

from dataset import INPUT_H, INPUT_W, load_rows, raw_frames, split_rows, to_model_input

BOX_THRESH = 0.3
MIN_AREA_FRAC = 0.0005
MAX_QUADS = 8
IOU_MATCH = 0.5


def order_quad(pts):
    """Cyclic TL,TR,BR,BL ordering by polar angle about the centroid (mirrors
    the C++ order_quad; the sum/diff heuristic breaks on 45-deg diamonds)."""
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(1)))
    return np.roll(pts, -start, axis=0)


def postprocess_probmap(prob):
    """prob: float32 HxW map -> list of quads (4x2 float32, map coords)."""
    binmap = ((prob > BOX_THRESH).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(binmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if len(c) < 3:
            continue
        area = cv2.contourArea(c)
        if area < MIN_AREA_FRAC * prob.shape[0] * prob.shape[1]:
            continue
        rr = cv2.minAreaRect(c)
        out.append((area, order_quad(cv2.boxPoints(rr))))
    out.sort(key=lambda t: -t[0])
    return [q for _, q in out[:MAX_QUADS]]


def quad_iou(a, b, size=INPUT_W):
    ma = np.zeros((size, size), np.uint8)
    mb = np.zeros((size, size), np.uint8)
    cv2.fillPoly(ma, [a.reshape(4, 2).astype(np.int32)], 1)
    cv2.fillPoly(mb, [b.reshape(4, 2).astype(np.int32)], 1)
    inter = np.logical_and(ma, mb).sum()
    union = np.logical_or(ma, mb).sum()
    return float(inter) / float(union) if union else 0.0


def eval_onnx_arrays(sess, root, rows):
    """Returns report lines: per-condition recall/precision of localisation."""
    per = {}
    fp_neg = 0
    neg_total = 0
    for r, img, quad in raw_frames(root, rows):
        x = to_model_input(img)[None]
        prob = sess.run(["probmap"], {"input": x})[0][0, 0]
        quads = postprocess_probmap(prob)
        # scale quads from map coords to 320x320 model space
        quads = [q * np.array([INPUT_W / prob.shape[1], INPUT_H / prob.shape[0]], np.float32)
                 for q in quads]
        if quad is None:
            neg_total += 1
            fp_neg += 1 if quads else 0
            continue
        gt = quad * np.array([INPUT_W / img.shape[1], INPUT_H / img.shape[0]] * 4, np.float32)
        best = max((quad_iou(q, gt) for q in quads), default=0.0)
        d = per.setdefault(r["condition"], [0, 0, 0.0])
        d[0] += 1
        d[1] += 1 if best >= IOU_MATCH else 0
        d[2] += best
    lines = [
        f"detection eval: {sum(v[0] for v in per.values())} positive frames, "
        f"{neg_total} negative frames, IoU match >= {IOU_MATCH}",
        f"false positives on negatives: {fp_neg}/{neg_total}",
    ]
    tot = [0, 0, 0.0]
    for cond in sorted(per):
        n, hit, iou = per[cond]
        tot = [tot[0] + n, tot[1] + hit, tot[2] + iou]
        lines.append(f"  condition={cond:<20} frames={n} located={hit} "
                     f"({100.0 * hit / n:.0f}%) meanIoU={iou / n:.3f}")
    lines.append(f"  TOTAL frames={tot[0]} located={tot[1]} ({100.0 * tot[1] / tot[0]:.1f}%) "
                 f"meanIoU={tot[2] / tot[0]:.3f}")
    return lines


def main():
    import onnxruntime as ort
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="eval", choices=["eval", "train", "all"])
    args = ap.parse_args()
    rows = load_rows(os.path.join(args.data, "annotations.tsv"))
    train_rows, eval_rows = split_rows(rows)
    rows = {"eval": eval_rows, "train": train_rows, "all": train_rows + eval_rows}[args.split]
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    for line in eval_onnx_arrays(sess, args.data, rows):
        print(line)


if __name__ == "__main__":
    main()
