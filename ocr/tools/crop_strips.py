"""B5 fix: build recognizer strips by cropping GT quads out of FULL chip
images (synth_chip --mode full), so rec training matches the deployment
pipeline (det box -> perspective crop -> rec) instead of clean strip renders.

Variants per line:
  v=0        tight GT quad crop
  v=d        the trained detector's own box for that line (--det <textdet.onnx>;
             best box with IoU >= 0.5). Teaches rec the exact box-error
             distribution the engine feeds it (probmap quantisation, contour
             shrink). Falls back to jitter when the detector missed the line.
  v=1..N     jittered quads (--jitter N): random scale/shift, also used as the
             fallback for detector-missed lines.

    python ocr/tools/crop_strips.py --data <full-mode dir> --out <strips dir> \
        [--det textdet.onnx] [--jitter 1] [--prefix a]
"""
import argparse
import json
import os

import cv2
import numpy as np

DET_INPUT = 320  # textdet.onnx fixed input side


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


def det_boxes(sess, img):
    """Engine-matching detector pass: resize DET_INPUT square, probmap > 0.5,
    external contours -> minAreaRect scaled back to image px."""
    h, w = img.shape[:2]
    res = cv2.resize(img, (DET_INPUT, DET_INPUT))
    if res.ndim == 2:
        res = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)
    blob = ((res.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    prob = sess.run(None, {"input": blob})[0][0, 0]
    mask = (prob > 0.5).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if len(c) < 4:
            continue
        rr = cv2.minAreaRect(c)
        if rr[1][0] < 2 or rr[1][1] < 2:
            continue
        out.append(cv2.boxPoints(rr) * (w / prob.shape[1]))
    return out


def quad_iou(q1, q2, shape):
    m1 = np.zeros(shape, np.uint8)
    m2 = np.zeros(shape, np.uint8)
    cv2.fillPoly(m1, [order(q1).astype(np.int32)], 1)
    cv2.fillPoly(m2, [order(q2).astype(np.int32)], 1)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return inter / max(1, union)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="synth_chip --mode full dir (images/ + annotations.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jitter", type=int, default=1, help="extra jittered crops per line (0 = tight only)")
    ap.add_argument("--det", default=None, help="textdet.onnx: add the detector's own box crop per line")
    ap.add_argument("--prefix", default="", help="strip filename prefix (keep unique across --data dirs)")
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    sess = None
    if args.det:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(args.det, so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "strips"), exist_ok=True)
    rows = []
    seen = set()
    n = n_det = 0
    with open(os.path.join(args.data, "annotations.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            a = json.loads(line)
            img = cv2.imread(os.path.join(args.data, a["file"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            boxes = det_boxes(sess, img) if sess is not None else []
            for j, l in enumerate(a["lines"]):
                q0 = np.asarray(l["quad"], np.float32).reshape(4, 2)
                variants = [q0]
                best = None
                if boxes:
                    shape = img.shape[:2]
                    cand = max(boxes, key=lambda b: quad_iou(b, q0, shape))
                    if quad_iou(cand, q0, shape) >= 0.5:
                        best = cand
                if best is not None:
                    variants.append(best)
                    n_det += 1
                    tags = ["0", "d"]
                else:
                    tags = ["0"]
                for k in range(args.jitter):
                    variants.append(jitter(q0, rng))
                    tags.append(str(k + 1))
                for v, q in zip(tags, variants):
                    s = crop(img, q)
                    if s is None:
                        continue
                    name = f"strips/s_{args.prefix}{i:05d}_{j:02d}_{v}.png"
                    assert name not in seen, f"duplicate strip name {name}"
                    seen.add(name)
                    cv2.imwrite(os.path.join(args.out, name), s)
                    rows.append({"file": name, "text": l["text"], "h": s.shape[0], "w": s.shape[1]})
                    n += 1
    with open(os.path.join(args.out, "labels.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"cropped {n} strips ({n_det} with det box) -> {args.out}")


if __name__ == "__main__":
    main()
