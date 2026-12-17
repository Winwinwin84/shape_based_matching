"""Overlay the detector's text boxes on the DOWNSCALED image the detector sees.

Reproduces the exact detection stage of ocr_read.cpp (same model + thresholds
from the shipped package manifest) so detection can be verified independently of
recognition. For every image under the OCR root it writes
<product>/Line/<name>.png with the detected quads drawn in the downscaled
(det-input) coordinate space. Green polygon = one detected text region; the red
label is "<index>:<mean-probmap-score>".

Usage:
    python ocr/tools/det_overlay.py <ocr_image_root> <textdet.onnx> <manifest.json>

Defaults point at the real customer OCR folder + the fine-tuned detector + the
pkg_mix manifest (max_side 320, prob 0.5, box 0.6, min_px 6).
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_ROOT = r"D:\OpenCode\Projects\BitmapAI\Image\OCR"
DEFAULT_DET = r"D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv\ocr\train_det\textdet_ft.onnx"
DEFAULT_MAN = r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\pkg_mix\manifest.json"

IMG_EXT = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ROOT
    det = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DET
    man_path = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_MAN
    man = json.load(open(man_path, encoding="utf-8"))["config"]["ocr"]
    max_side = man["max_side"]
    prob_thresh = man["prob_thresh"]
    box_thresh = man["box_thresh"]
    min_box_px = man["min_box_px"]
    print(f"det params: max_side={max_side} prob={prob_thresh} box={box_thresh} "
          f"min_px={min_box_px} unclip={man['unclip']}")

    sess = ort.InferenceSession(det, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    def detect_boxes(img):
        h, w = img.shape[:2]
        scale = min(1.0, float(max_side) / max(h, w))
        rh = max(16, int(h * scale) // 16 * 16)
        rw = max(16, int(w * scale) // 16 * 16)
        resized = cv2.resize(img, (rw, rh))
        blob = np.empty((3, rh, rw), np.float32)
        f = resized.astype(np.float32)
        for c in range(3):
            blob[c] = (f[:, :, c] / 255.0 - 0.5) / 0.5
        prob = sess.run(None, {inp: blob[None]})[0][0, 0]
        ph, pw = prob.shape
        mask = (prob > prob_thresh).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sx, sy = w / pw, h / ph
        rx, ry = rw / pw, rh / ph
        out = []
        for cnt in cnts:
            if len(cnt) < 4:
                continue
            cm = np.zeros(prob.shape, np.uint8)
            cv2.fillPoly(cm, [cnt], 255)
            mean_prob = float(cv2.mean(prob, cm)[0])
            if mean_prob < box_thresh:
                continue
            rr = cv2.minAreaRect(cnt)
            if rr[1][0] * sx < min_box_px or rr[1][1] * sy < min_box_px:
                continue
            pts = cv2.boxPoints(rr)
            quad_full = np.array([pts[i][0] * sx for i in range(4)] +
                                 [pts[i][1] * sy for i in range(4)], np.float32)
            quad_draw = [(int(pts[i][0] * rx), int(pts[i][1] * ry)) for i in range(4)]
            out.append((quad_full, mean_prob, quad_draw))
        out.sort(key=lambda e: ((e[0][1] + e[0][3] + e[0][5] + e[0][7]) / 4.0,
                                (e[0][0] + e[0][2] + e[0][4] + e[0][6]) / 4.0))
        return resized, out

    total = 0
    for product in sorted(os.listdir(root)):
        pdir = os.path.join(root, product)
        if not os.path.isdir(pdir):
            continue
        outdir = os.path.join(pdir, "Line")
        os.makedirs(outdir, exist_ok=True)
        n = 0
        for f in sorted(os.listdir(pdir)):
            if not f.lower().endswith(IMG_EXT):
                continue
            img = cv2.imread(os.path.join(pdir, f))
            if img is None:
                continue
            resized, boxes = detect_boxes(img)
            vis = resized.copy()
            for i, (_, mp, quad) in enumerate(boxes):
                cv2.polylines(vis, [np.array(quad, np.int32)], True, (0, 255, 0), 1)
                cv2.putText(vis, f"{i}:{mp:.2f}", (quad[0][0], max(8, quad[0][1] - 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
            cv2.imwrite(os.path.join(outdir, os.path.splitext(f)[0] + ".png"), vis)
            n += 1
            total += 1
        print(f"{product}: {n} images -> {outdir}")
    print(f"total {total} overlay images written")


if __name__ == "__main__":
    main()
