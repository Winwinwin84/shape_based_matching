"""Det-only diagnostic: a textdet.onnx on the 33 real labeled images.
Per-line recall/precision (IoU>=0.3), misses grouped by text.

    python det_real_diag.py [det.onnx] [input_size]
    env DET_REAL_DIR = dir with annotations.jsonl + images/
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.environ.get("DET_REAL_DIR",
                      r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\det_real")
INPUT = 320
PROB_THRESH = 0.5
BOX_THRESH = float(os.environ.get("BOX_THRESH", "0.6"))


def boxes_from_probmap(prob, scale_x, scale_y, min_side=2):
    mask = (prob > PROB_THRESH).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        if len(cnt) < 4:
            continue
        cnt_mask = np.zeros(prob.shape, np.uint8)
        cv2.fillPoly(cnt_mask, [cnt], 1)
        if prob[cnt_mask > 0].mean() < BOX_THRESH:
            continue
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(cnt)
        if bw < min_side or bh < min_side:
            continue
        box = cv2.boxPoints(((cx, cy), (bw, bh), ang))
        box[:, 0] *= scale_x
        box[:, 1] *= scale_y
        out.append(box.astype(np.float32))
    return out


def iou_quad(a, b):
    """approximate quad IoU via convex hull intersection (cv2)."""
    pa = a.reshape(4, 2).astype(np.float32)
    pb = b.reshape(4, 2).astype(np.float32)
    ra = cv2.boundingRect(pa)
    rb = cv2.boundingRect(pb)
    ax1, ay1 = ra[0], ra[1]
    ax2, ay2 = ax1 + ra[2], ay1 + ra[3]
    bx1, by1 = rb[0], rb[1]
    bx2, by2 = bx1 + rb[2], by1 + rb[3]
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = ra[2] * ra[3] + rb[2] * rb[3] - inter
    return inter / union if union > 0 else 0.0


def main():
    det = sys.argv[1] if len(sys.argv) > 1 else \
        r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\pkg_mix3\textdet.onnx"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else INPUT
    sess = ort.InferenceSession(det, providers=["CPUExecutionProvider"])
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "annotations.jsonl"), encoding="utf-8")]
    tp = fn = fp = 0
    miss_by_text = {}
    fp_by_img = {}
    for r in rows:
        img = cv2.imread(os.path.join(ROOT, r["file"]), cv2.IMREAD_COLOR)
        if img is None:
            print("UNREADABLE", r["file"])
            continue
        h, w = img.shape[:2]
        x = cv2.resize(img, (size, size))
        x = (x.astype(np.float32) / 255.0 - 0.5) / 0.5
        prob = sess.run(None, {"input": x.transpose(2, 0, 1)[None]})[0]
        prob = np.squeeze(prob)
        ph, pw = prob.shape
        boxes = boxes_from_probmap(prob, w / pw, h / ph)
        gts = [np.array(ln["quad"], np.float32) for ln in r["lines"]]
        matched = set()
        for g, gt in enumerate(gts):
            best, bi = 0.0, -1
            for i, b in enumerate(boxes):
                if i in matched:
                    continue
                v = iou_quad(gt, b)
                if v > best:
                    best, bi = v, i
            if best >= 0.3:
                matched.add(bi)
                tp += 1
            else:
                fn += 1
                miss_by_text.setdefault(r["file"].split("_")[0] + "/" + r["lines"][g]["text"], []).append(r["file"])
        fp += len(boxes) - len(matched)
        if len(boxes) > len(gts):
            fp_by_img[r["file"]] = (len(gts), len(boxes))
        if len(boxes) != len(gts):
            print(f"  {r['file'][:52]:52s} gt={len(gts)} det={len(boxes)}")
    print(f"det={os.path.basename(det)}")
    print(f"lines: recall={tp}/{tp+fn} precision={tp}/{tp+fp}")
    for k, v in sorted(miss_by_text.items()):
        print(f"  missed {k}: {len(v)}")
    for k, v in sorted(fp_by_img.items()):
        print(f"  extra boxes {k[:52]}: gt={v[0]} det={v[1]}")


if __name__ == "__main__":
    main()
