#!/usr/bin/env python3
"""Shared Python OCR pipeline (PP-OCRv5-style det -> crop -> rec -> CTC).

This mirrors, in Python, exactly what the B7 C++ runtime must implement:
same preprocessing constants, same DB post-processing, same CTC decode.
Used by B3 (zero-shot baseline), B4/B5 (eval of fine-tuned heads) and B6/B10.

License note: constants follow PaddleOCR (Apache-2.0) defaults.
"""
import numpy as np
import onnxruntime as ort
import cv2

DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # applied to BGR (PP-OCR quirk)
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)
DET_THRESH = 0.30        # probmap binarisation
BOX_THRESH = 0.60        # mean-prob box filter
UNCLIP = 1.6
REC_H = 48
REC_W_MAX = 320


def make_session(path, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def det_boxes(sess, img, limit=960):
    """Return list of quads (4x2 float32) sorted top->bottom, left->right."""
    h, w = img.shape[:2]
    scale = min(1.0, limit / max(h, w))
    rh, rw = max(32, int(h * scale) // 32 * 32), max(32, int(w * scale) // 32 * 32)
    resized = cv2.resize(img, (rw, rh))
    blob = ((resized.astype(np.float32) / 255.0) - DET_MEAN) / DET_STD
    blob = np.transpose(blob, (2, 0, 1))[None]
    prob = sess.run(None, {"x": blob})[0][0, 0]          # [rh, rw]
    mask = (prob > DET_THRESH).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sx, sy = w / rw, h / rh
    out = []
    for cnt in contours:
        if len(cnt) < 4:
            continue
        score = float((prob * cv2.drawContours(np.zeros_like(prob), [cnt], -1, 1.0, -1)).sum()
                      / max(1.0, cv2.contourArea(cnt)))
        if score < BOX_THRESH:
            continue
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(cnt)
        if bw < 3 or bh < 3:
            continue
        # unclip: grow rect by d = UNCLIP * area / perimeter (PP-OCR formula)
        d = UNCLIP * (bw * bh) / (2 * (bw + bh))
        bw2, bh2 = bw + 2 * d, bh + 2 * d
        box = cv2.boxPoints(((cx, cy), (bw2, bh2), ang))
        box *= [sx, sy]
        out.append((box.astype(np.float32), score))
    out.sort(key=lambda b: (float(b[0][:, 1].mean()) // 16, float(b[0][:, 0].mean())))
    return [b for b, _ in out]


def order_quad(pts):
    """Canonical corner order TL,TR,BR,BL (cv2.boxPoints order is arbitrary)."""
    p = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = p.sum(1), (p[:, 0] - p[:, 1])
    return np.array([p[np.argmin(s)], p[np.argmax(d)], p[np.argmax(s)], p[np.argmin(d)]], np.float32)


def rec_text(sess, img, quad, charset):
    """Perspective-crop quad -> rec -> greedy CTC. Returns (text, conf)."""
    pts = order_quad(quad)
    bw = max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3]))
    bh = max(np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1]))
    rw = int(np.clip(np.ceil(REC_H * bw / max(1.0, bh)), 16, REC_W_MAX))
    dst = np.array([[0, 0], [rw, 0], [rw, REC_H], [0, REC_H]], np.float32)
    m = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(img, m, (rw, REC_H))
    blob = ((crop.astype(np.float32) / 255.0) - 0.5) / 0.5
    blob = np.transpose(blob, (2, 0, 1))[None]
    out = sess.run(None, {"x": blob})[0][0]              # [T, C]
    idx = out.argmax(-1)
    conf = float(np.max(out, -1).mean())
    text = []
    prev = -1
    for i in idx:
        i = int(i)
        if i != prev and i != 0:                          # 0 = CTC blank
            text.append(" " if i >= len(charset) + 1 else charset[i - 1])
        prev = i
    return "".join(text), conf


class PPStyleOCR:
    def __init__(self, det_path, rec_path, dict_path, threads=4):
        self.det = make_session(det_path, threads)
        self.rec = make_session(rec_path, threads)
        self.charset = open(dict_path, encoding="utf-8").read().splitlines()

    def read(self, img):
        """Return list of dicts {text, quad, conf}."""
        results = []
        for quad in det_boxes(self.det, img):
            text, conf = rec_text(self.rec, img, quad, self.charset)
            results.append({"text": text, "quad": quad.tolist(), "conf": conf})
        return results
