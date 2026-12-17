"""Semi-automatic labeling of the real customer OCR samples into det + rec
training sets.

    python ocr/tools/label_real.py --out <workdir> [--montage <png>]

Folder name = expected product code; per-file overrides carry the ACTUAL
marking text where a chip is mis-marked (real OCV FAIL cases). Markings are
segmented classically (polarity threshold -> morphological closing -> blob
grouping into text lines), matched to the known line texts top->bottom, and
emitted as:

  det_real/images/*.png + det_real/annotations.jsonl   (TextDet format)
  rec_real/strips/*.png + rec_real/labels.jsonl        (CRNN strip format)
  verify_<folder>.png                                  (box overlay montage)

The montage MUST be eyeballed before training: segmentation is heuristic and
logo dots / DataMatrix codes must not end up labelled as text.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

SRC = r"D:\OpenCode\Projects\BitmapAI\Image\OCR"

# rot: cv2 rotate code applied to reach reading orientation (0 = already upright)
# side: where the text block sits relative to the DataMatrix anchor
CFG = {
    "AHOK": dict(rot=0, pol="bright", side="above", lines=["AH", "OK"]),
    "ASI019890": dict(rot=0, pol="bright", side="left", lines=["ASI", "019", "890"]),
    "AZI149150": dict(rot=0, pol="dark", side="chip", lines=["AZI", "149", "150"]),
    "V": dict(rot=0, pol="dark", side="chip", lines=["V"]),
}
# mis-marked chips: actual text differs from the folder (expected) code
OVR = {
    "021823.60": ["AZI", "149", "229"],
    "021841.68": ["AZI", "149", "229"],
    "022003.70": ["AZI", "149", "229"],
    "025125.86": ["AZI", "149", "229"],
}


def stroke_mask(gray, pol):
    """Binary mask of marking strokes + chip bbox (dark polarity).
    Only the central 70% (where the chip body always sits) is considered, so
    bright lead-frame at the image border cannot enter the mask."""
    h, w = gray.shape
    win = np.zeros_like(gray)
    win[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)] = 255
    roi = gray[win > 0]
    if pol == "bright":
        t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, m = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
        return cv2.bitwise_and(m, win), None
    # dark text on a light chip: chip = the big bright blob in the middle
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright)
    best, area = 0, 0
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a > area:
            area, best = a, i
    if best == 0:
        return np.zeros_like(gray), None
    x, y, cw, ch = (stats[best, k] for k in range(4))
    # the text/DM strokes are HOLES in the white chip blob -> fill the hull so
    # the chip region covers them
    blob = (lab == best).astype(np.uint8) * 255
    pts = np.column_stack(np.where(blob > 0))[:, ::-1]  # (x, y)
    hull = cv2.convexHull(pts)
    chip = np.zeros_like(gray)
    cv2.fillConvexPoly(chip, hull, 255)
    dark = cv2.bitwise_not(gray)
    vals = dark[chip > 0]
    if vals.size < 100:
        return np.zeros_like(gray), None
    # text strokes are the darkest ~3-5% of the (often saturated) chip:
    # percentile beats Otsu here, which lands above light-gray dot-matrix ink.
    t = float(np.percentile(vals, 95))
    _, m = cv2.threshold(dark, max(t, 25.0), 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(m, chip), (int(x), int(y), int(cw), int(ch))


def circularity(c):
    (x, y), r = cv2.minEnclosingCircle(c)
    area = cv2.contourArea(c)
    return 4 * np.pi * area / (np.pi * r) ** 2 if r > 0 else 0


def segment_lines(mask, n_lines, side, chip=None):
    """mask -> n_lines text-line boxes (x0,y0,x1,y1) top->bottom.
    side 'above'/'left': the DataMatrix square (dense dot anchor) locates the
    text block above/left of it. side 'chip': the bright chip bbox locates the
    text in its left ~45% (dark-polarity products). Within the text region the
    row-projection is split at its deepest valleys (dot-matrix lines nearly
    touch, so gap-based banding fails)."""
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    # DM anchor = the dense dot square: high local stroke density, near-square.
    dens = cv2.boxFilter((m > 0).astype(np.float32), -1, (21, 21))
    dcnts, _ = cv2.findContours((dens > 0.38).astype(np.uint8) * 255, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    dm = None
    for c in dcnts:
        x, y, w, h = cv2.boundingRect(c)
        if 60 < w < 280 and 60 < h < 280 and 0.55 < w / h < 1.8:
            if dm is None or w * h > dm[1]:
                dm = ((x, y, w, h), w * h)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = m.shape
    wx0, wy0, wx1, wy1 = int(W * 0.15), int(H * 0.15), int(W * 0.85), int(H * 0.85)
    comps = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        a = cv2.contourArea(c)
        if a < 20:
            continue
        if (abs(x - wx0) <= 2 or abs(y - wy0) <= 2 or abs(x + w - wx1) <= 2
                or abs(y + h - wy1) <= 2):
            continue  # lead-frame tabs touching the analysis window edge
        comps.append((x, y, w, h, a))
    if side == "chip":
        if chip is None:
            return []
        cx, cy, cw, ch = chip
        rx0, ry0, rx1, ry1 = cx + int(cw * 0.05), cy + int(ch * 0.10), cx + int(cw * 0.48), cy + int(ch * 0.92)
    else:
        if dm is None:
            return []
        dx, dy, dw, dh = dm[0]
        if side == "above":
            rx0, ry0, rx1, ry1 = wx0, wy0, wx1, dy - 6
        else:
            rx0, ry0, rx1, ry1 = wx0, wy0, dx - 6, wy1
    sel = [(x, y, w, h, a) for (x, y, w, h, a) in comps
           if rx0 <= x and y >= ry0 and x + w <= rx1 + 2 and y + h <= ry1 + 2]
    if len(sel) < n_lines:
        return []
    ys = np.array([y for _, y, _, _, _ in sel] + [y + h for _, y, _, h, _ in sel])
    y0, y1 = int(ys.min()), int(ys.max())
    if y1 - y0 < 12 * n_lines:
        return []
    prof = np.zeros(y1 - y0 + 1, np.float32)
    for x, y, w, h, a in sel:
        prof[y - y0:y - y0 + h] += 1.0
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (9, 1), 0).ravel()
    splits = []
    span = y1 - y0
    for i in range(1, n_lines):
        lo = int(span * i / n_lines * 0.6)
        hi = int(span * (i / n_lines + (1 - i / n_lines) * 0.4))
        hi = max(lo + 3, min(hi, len(prof) - 2))
        splits.append(y0 + lo + int(np.argmin(prof[lo:hi])))
    boxes = []
    edges = [y0] + sorted(splits) + [y1 + 1]
    for a0, b0 in zip(edges, edges[1:]):
        cs = [c for c in sel if a0 <= c[1] + c[3] / 2 <= b0]
        if not cs:
            return []
        # cluster by x-gap; keep the dominant cluster (drops side logo marks)
        cs.sort(key=lambda c: c[0])
        wmed = float(np.median([c[2] for c in cs]))
        groups, cur = [], [cs[0]]
        for c in cs[1:]:
            if c[0] - (cur[-1][0] + cur[-1][2]) > 1.5 * wmed:
                groups.append(cur)
                cur = [c]
            else:
                cur.append(c)
        groups.append(cur)
        g = max(groups, key=lambda gr: sum(c[4] for c in gr))
        boxes.append((min(c[0] for c in g), min(c[1] for c in g),
                      max(c[0] + c[2] for c in g), max(c[1] + c[3] for c in g)))
    # logo mark sits ABOVE line 1: if band 0 swallowed it, split and keep lower
    if len(boxes) == 1:
        x0, ya, x1, yb = boxes[0]
        p = prof[ya - y0:yb - y0]
        lo, hi = len(p) // 4, max(len(p) // 4 + 3, len(p) * 3 // 4)
        cut = ya + lo + int(np.argmin(p[lo:hi]))
        boxes = [(x0, cut, x1, yb)]
    elif len(boxes) > 1:
        med = float(np.median([b[3] - b[1] for b in boxes]))
        x0, ya, x1, yb = boxes[0]
        if yb - ya > 1.45 * med:
            p = prof[ya - y0:yb - y0]
            lo, hi = len(p) // 5, max(len(p) // 5 + 3, len(p) // 2)
            cut = ya + lo + int(np.argmin(p[lo:hi]))
            cs = [c for c in sel if cut <= c[1] + c[3] / 2 <= yb]
            boxes[0] = (min(c[0] for c in cs), min(c[1] for c in cs),
                        max(c[0] + c[2] for c in cs), max(c[1] + c[3] for c in cs))
    return boxes


def segment_manual(mask, n_lines, rect):
    """Exact line boxes inside a manually-read text-block rectangle: row
    profile of raw stroke pixels (no component merging, which fails on noisy
    frames where closing fuses lines), split at the n_lines-1 deepest valleys."""
    x0, y0, x1, y1 = rect
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    reg = m[y0:y1 + 1, x0:x1 + 1]
    prof = cv2.GaussianBlur(reg.astype(np.float32), (1, 9), 0).sum(1)
    live = prof[prof > 0.1 * prof.max()]
    if live.size == 0 or prof.max() < 30:
        return []
    ya = int(np.argmax(prof > 0.1 * prof.max()))
    yb = len(prof) - 1 - int(np.argmax((prof > 0.1 * prof.max())[::-1]))
    if yb - ya < 10 * n_lines:
        return []
    prof = prof[ya:yb + 1]
    splits = []
    span = yb - ya
    for i in range(1, n_lines):
        lo = max(1, int(span * (i - 0.4) / n_lines))
        hi = min(len(prof) - 2, int(span * (i + 0.4) / n_lines))
        hi = max(lo + 3, hi)
        splits.append(ya + lo + int(np.argmin(prof[lo:hi])))
    boxes = []
    edges = [ya] + sorted(splits) + [yb + 1]
    for a0, b0 in zip(edges, edges[1:]):
        band = reg[a0:b0]
        cols = np.where(band.sum(0) > 0.05 * band.sum(0).max())[0] if band.size else []
        rows = np.where(band.sum(1) > 0.05 * band.sum(1).max())[0] if band.size else []
        if len(cols) < 3 or len(rows) < 3:
            return []
        boxes.append((x0 + int(cols.min()), y0 + int(a0 + rows.min()),
                      x0 + int(cols.max()) + 1, y0 + int(a0 + rows.max()) + 1))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manual", default="", help="json: relpath -> [x0,y0,x1,y1] text block")
    ap.add_argument("--montage", default="")
    args = ap.parse_args()
    manual = {}
    if args.manual:
        with open(args.manual, encoding="utf-8") as fp:
            manual = {k: v for k, v in json.load(fp).items() if not k.startswith("_")}
    det_dir, rec_dir = os.path.join(args.out, "det_real"), os.path.join(args.out, "rec_real")
    for d in (det_dir + "/images", rec_dir + "/strips"):
        os.makedirs(d, exist_ok=True)
    det_ann, rec_ann, problems, montage_rows = [], [], [], []
    for folder in sorted(CFG):
        cfg = CFG[folder]
        rows = []
        for f in sorted(os.listdir(os.path.join(SRC, folder))):
            if not f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")):
                continue
            img = cv2.imread(os.path.join(SRC, folder, f), cv2.IMREAD_GRAYSCALE)
            if cfg["rot"]:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            lines = OVR.get(f[:9], cfg["lines"])
            mask, chip = stroke_mask(img, cfg["pol"])
            key = f"{folder}/{f}"
            if key in manual:
                boxes = segment_manual(mask, len(lines), manual[key])
            else:
                boxes = segment_lines(mask, len(lines), cfg["side"], chip)
            if len(boxes) != len(lines):
                problems.append(f"{folder}/{f}: {len(boxes)} bands for {len(lines)} lines")
                continue
            if any(x1 - x0 < 8 or y1 - y0 < 8 for (x0, y0, x1, y1) in boxes):
                problems.append(f"{folder}/{f}: degenerate box")
                continue
            name = f"{folder}_{f}".rsplit(".", 1)[0] + ".png"
            cv2.imwrite(f"{det_dir}/images/{name}", img)
            ann = {"file": f"images/{name}", "w": img.shape[1], "h": img.shape[0],
                   "lines": []}
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for (x0, y0, x1, y1), text in zip(boxes, lines):
                pad = 4
                x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
                x1, y1 = min(img.shape[1], x1 + pad), min(img.shape[0], y1 + pad)
                ann["lines"].append({"text": text,
                                     "quad": [x0, y0, x1, y0, x1, y1, x0, y1]})
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(vis, text, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 200, 255), 1)
                # rec strip: straight crop resized to h=48
                strip = img[y0:y1, x0:x1]
                strip = cv2.resize(strip, (max(8, int(48 * (x1 - x0) / (y1 - y0))), 48),
                                   interpolation=cv2.INTER_CUBIC)
                sname = f"{name[:-4]}_{len(ann['lines']) - 1}.png"
                cv2.imwrite(f"{rec_dir}/strips/{sname}", strip)
                rec_ann.append({"file": f"strips/{sname}", "text": text, "h": 48,
                                "w": strip.shape[1]})
            det_ann.append(ann)
            tag = cv2.putText(cv2.resize(vis, (350, 350)), f"{f[:20]}", (4, 16),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            montage_rows.append((folder, tag))
    with open(f"{det_dir}/annotations.jsonl", "w", encoding="utf-8") as fp:
        for a in det_ann:
            fp.write(json.dumps(a) + "\n")
    with open(f"{rec_dir}/labels.jsonl", "w", encoding="utf-8") as fp:
        for a in rec_ann:
            fp.write(json.dumps(a) + "\n")
    print(f"det images: {len(det_ann)}  rec strips: {len(rec_ann)}")
    for p in problems:
        print("PROBLEM", p)
    if args.montage:
        by = {}
        for folder, tag in montage_rows:
            by.setdefault(folder, []).append(tag)
        cols = []
        for folder, tags in sorted(by.items()):
            h = max(t.shape[0] for t in tags)
            col = np.vstack([np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tags])
            cols.append(col)
        h = max(c.shape[0] for c in cols)
        cv2.imwrite(args.montage, np.hstack([np.pad(c, ((0, h - c.shape[0]), (0, 0), (0, 0)))
                                             for c in cols]))
        print("montage:", args.montage)


if __name__ == "__main__":
    main()
