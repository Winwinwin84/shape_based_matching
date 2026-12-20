"""WS-B det-crop consistency dataset: real runtime crops for rec training.

Runs the SAME detection + rectify as the pipeline (pipe_gate replica), then
labels each detected quad with the ground-truth text it actually contains:
  - quad covers one manual line band  -> that line's text
  - quad covers several bands          -> concatenation in reading order
  - quad covers none (logo, DM code)   -> "" (empty-label negative)
This teaches the recognizer the exact crop distribution it sees at runtime
(looser than manual strips, merged lines, DM-code false positives).

Output: <out>/strips/*.png + labels.jsonl (rec training format, h=48).
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

ROOT = r"D:\OpenCode\Projects\BitmapAI\Image\OCR"
BOXES = r"D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv\ocr\tools\real_manual_boxes.json"
MIX = r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\rec_mix"
DET = r"D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv\ocr\train_det\textdet_ft.onnx"
MAX_SIDE, PROB, BOX, MINPX = 320, 0.5, 0.6, 6
OUT = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\rec_detcrop"

det = ort.InferenceSession(DET, providers=["CPUExecutionProvider"])
dinp = det.get_inputs()[0].name

# strip labels per image, ordered by line index
strip_lab = {}
seen = set()
for line in open(os.path.join(MIX, "labels.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    if "/real_" not in r["file"] or r["file"] in seen:
        continue
    seen.add(r["file"])
    stem = r["file"].split("real_")[1].rsplit("_", 1)
    img_stem, idx = stem[0], int(stem[1].split(".")[0])
    prod, rest = img_stem.split("_", 1)
    strip_lab.setdefault(prod + "/" + rest, []).append((idx, r["text"]))
for k in strip_lab:
    strip_lab[k] = [t for _, t in sorted(strip_lab[k])]

man = json.load(open(BOXES, encoding="utf-8"))


def detect_quads(img):
    h, w = img.shape[:2]
    sc = min(1.0, float(MAX_SIDE) / max(h, w))
    rh, rw = max(16, int(h * sc) // 16 * 16), max(16, int(w * sc) // 16 * 16)
    rs = cv2.resize(img, (rw, rh))
    blob = np.stack([((rs[:, :, c].astype(np.float32) / 255.0 - 0.5) / 0.5) for c in range(3)])
    prob = det.run(None, {dinp: blob[None]})[0][0, 0]
    ph, pw = prob.shape
    sx, sy = w / pw, h / ph
    mask = (prob > PROB).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for cnt in cnts:
        if len(cnt) < 4:
            continue
        cm = np.zeros(prob.shape, np.uint8)
        cv2.fillPoly(cm, [cnt], 255)
        if cv2.mean(prob, cm)[0] < BOX:
            continue
        rr = cv2.minAreaRect(cnt)
        if rr[1][0] * sx < MINPX or rr[1][1] * sy < MINPX:
            continue
        quads.append(cv2.boxPoints(rr) * [sx, sy])
    quads.sort(key=lambda q: (q[:, 1].mean(), q[:, 0].mean()))
    return quads


def rectify(img, q):
    p = np.asarray(q, np.float32)
    s, d = p.sum(1), p[:, 0] - p[:, 1]
    p = np.array([p[np.argmin(s)], p[np.argmax(d)], p[np.argmax(s)], p[np.argmin(d)]])
    w = int(max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3])))
    h = int(max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1])))
    w, h = max(4, w), max(4, h)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(p, dst), (w, h))


def line_bands(gray, rect):
    """Row valley split inside the manual rect -> list of (y0,y1) full-res bands."""
    x0, y0, x1, y1 = rect
    crop = gray[y0:y1, x0:x1]
    _, th = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (th > 0).mean() > 0.5:          # white = background -> invert (dark text)
        th = 255 - th
    rowsum = (th > 0).sum(axis=1).astype(float)
    k = np.ones(3) / 3
    rowsum = np.convolve(rowsum, k, "same")
    peak = max(rowsum.max(), 1)
    thr = 0.12 * peak
    bands, inb, s0 = [], False, 0
    for i, v in enumerate(rowsum):
        if v > thr and not inb:
            inb, s0 = True, i
        elif v <= thr and inb:
            inb = False
            if i - s0 >= 8:
                bands.append((s0 + y0, i + y0))
    if inb and len(rowsum) - s0 >= 8:
        bands.append((s0 + y0, len(rowsum) + y0))
    return bands


os.makedirs(os.path.join(OUT, "strips"), exist_ok=True)
recs = []
n_img = n_pos = n_neg = 0
for key, rect in man.items():
    if key == "_comment":
        continue
    prod, fname = key.split("/", 1)
    p = os.path.join(ROOT, prod, fname)
    if not os.path.exists(p):
        p2 = p.rsplit(".", 1)[0] + ".jpeg"
        p = p2 if os.path.exists(p2) else p
    img = cv2.imread(p)
    if img is None:
        print("MISSING", p)
        continue
    n_img += 1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bands = line_bands(gray, rect)
    labels = strip_lab.get(key.rsplit(".", 1)[0], [])
    if len(bands) != len(labels):
        print(f"  WARN {key}: {len(bands)} bands vs {len(labels)} labels")
    quads = detect_quads(img)
    rx, ry, rx1, ry1 = rect
    rarea = max(1, (rx1 - rx) * (ry1 - ry))
    for qi, q in enumerate(quads):
        x, y, w, h = cv2.boundingRect(np.asarray(q).astype(np.int32))
        ix = max(0, min(x + w, rx1) - max(x, rx))
        iy = max(0, min(y + h, ry1) - max(y, ry))
        cover = ix * iy / rarea
        if len(bands) == len(labels) and labels:
            covered = [bi for bi, (b0, b1) in enumerate(bands)
                       if min(b1, y + h) - max(b0, y) > 0.5 * (b1 - b0)]
            text = "".join(labels[b] for b in covered if b < len(labels))
        elif cover >= 0.7:
            text = "".join(labels)          # merged box over the whole block
        elif cover <= 0.15:
            text = ""                        # outside the block: logo / DM code
        else:
            print(f"  SKIP {key[:34]} q{qi} ambiguous cover={cover:.2f}")
            continue
        up = rectify(img, q)
        hh, ww = up.shape[:2]
        nh = 48
        nw = max(8, int(round(ww * nh / max(1, hh))))
        crop = cv2.resize(up, (nw, nh), interpolation=cv2.INTER_AREA)
        name = f"dc_{prod}_{qi:02d}_{n_img:03d}.png"
        cv2.imwrite(os.path.join(OUT, "strips", name), crop)
        recs.append({"file": f"strips/{name}", "text": text, "h": 48, "w": nw})
        n_pos += text != ""
        n_neg += text == ""
        print(f"  {key[:34]:<34} q{qi} bbox=({x},{y},{w},{h}) -> {text!r}")

with open(os.path.join(OUT, "labels.jsonl"), "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print(f"\nimages={n_img} crops={len(recs)} labeled={n_pos} empty(neg)={n_neg} -> {OUT}")
