"""Rec-only diagnostic: chiprec models on the 83 real labeled strips,
with optional preprocessing variants (dot-merge morphology, CLAHE).

    python rec_real_diag.py model1.onnx [model2.onnx ...]
    env REC_REAL_DIR = dir with labels.jsonl + strips/
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, r"D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv\ocr\train_rec")
from model import CHARSET  # noqa: E402

ROOT = os.environ.get("REC_REAL_DIR",
                       r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\rec_real")
H = 48
WMAX = 320


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def greedy(logits):
    idx, out = [], []
    for row in logits:
        k = int(np.argmax(row))
        if k != 0 and (not idx or idx[-1] != k):
            out.append(CHARSET[k - 1] if k - 1 < len(CHARSET) else "?")
        idx.append(k)
    return "".join(out)


def bucket_w(w):
    return min(WMAX, max(32, (w + 7) // 8 * 8))


def to_blob(img):
    if img.shape[0] != H:
        img = cv2.resize(img, (max(8, int(img.shape[1] * H / img.shape[0])), H))
    b = bucket_w(img.shape[1])
    if img.shape[1] > b:
        img = img[:, :b]
    x = np.zeros((H, b, 3), np.float32)
    x[: img.shape[0], : img.shape[1]] = img
    x = (x / 255.0 - 0.5) / 0.5
    return x.transpose(2, 0, 1)[None]


def v_raw(img):
    return img


def v_close3(img):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)


def v_close5(img):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)


def v_dilate3(img):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(img, k)


def v_clahe(img):
    c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(c.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)


def v_up2(img):
    up = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return cv2.resize(up, (img.shape[1], H), interpolation=cv2.INTER_AREA)


VARIANTS = {"raw": v_raw, "close3": v_close3, "close5": v_close5,
            "dilate3": v_dilate3, "clahe": v_clahe, "up2": v_up2}


def main():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "labels.jsonl"), encoding="utf-8")]
    models = sys.argv[1:] or [r"D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv\ocr\train_rec\chiprec_ft3.onnx"]
    for mp in models:
        sess = ort.InferenceSession(mp, providers=["CPUExecutionProvider"])
        name = os.path.basename(mp)
        print(f"== {name}")
        for vn, vf in VARIANTS.items():
            edits = chars = exact = 0
            errs = []
            for r in rows:
                img = cv2.imread(os.path.join(ROOT, r["file"]), cv2.IMREAD_COLOR)
                blob = to_blob(vf(img))
                logits = sess.run(None, {"input": blob})[0][0]
                text = greedy(logits)
                gt = r["text"]
                edits += lev(gt, text)
                chars += len(gt)
                if text == gt:
                    exact += 1
                else:
                    errs.append((gt, text))
            print(f"  {vn:8s} exact={exact}/{len(rows)} CER={edits/max(1,chars):.4f}")
            if vn == "close3":
                for gt, text in errs:
                    print(f"     miss {gt!r:10s} -> {text!r}")


if __name__ == "__main__":
    main()
