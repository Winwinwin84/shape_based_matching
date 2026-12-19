"""Import labelme line-box annotations from the real OCR image tree into the
project annotation format (same shape as det_real/annotations.jsonl).

    python labelme_import.py [image_root] [--out DIR] [--compare ANNOTATIONS.jsonl]

Conventions expected (see LABELING_GUIDE.md):
  - one <image>.json labelme file next to each image
  - one rectangle (or 4-point polygon) per PHYSICAL text line
  - shape label = exact printed text of that line

Writes annotations.jsonl ({"file", "lines": [{"quad": [x0,y0..x3,y3], "text"}]})
with quads in TL,TR,BR,BL order and lines sorted top-to-bottom, plus a
validation report on stdout: missing files, confusable-character warnings,
out-of-charset text, overlapping boxes, and (with --compare) text diffs
against a previous annotation set.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
# train_rec charset (keep in sync with train_rec/dataset.py CHAR2IDX)
CHARSET = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.-")
CONFUSE = {"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "Q": "0"}


def order_quad(pts):
    """4 points (any order) -> TL,TR,BR,BL."""
    p = np.asarray(pts, np.float32).reshape(-1, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return [p[np.argmin(s)], p[np.argmax(s)], p[np.argmin(d)], p[np.argmax(d)]]


def shape_to_quad(sh):
    pts = sh.get("points", [])
    st = sh.get("shape_type", "rectangle")
    if st == "rectangle" and len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    if len(pts) != 4:
        return None
    q = order_quad(pts)
    return [float(v) for v in np.asarray(q).ravel()]


def load_labelme(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    lines = []
    for sh in data.get("shapes", []):
        q = shape_to_quad(sh)
        text = (sh.get("label") or "").strip()
        if q is None or not text:
            continue
        lines.append({"quad": q, "text": text})
    lines.sort(key=lambda l: (min(l["quad"][1], l["quad"][7]) // 10, l["quad"][0]))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?",
                    default=r"D:\OpenCode\Projects\BitmapAI\Image\OCR")
    ap.add_argument("--out", default=r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\det_user")
    ap.add_argument("--compare", default=None, help="previous annotations.jsonl to diff texts")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    images = sorted(p for p in glob.glob(os.path.join(args.root, "**", "*"), recursive=True)
                    if p.lower().endswith(IMG_EXT) and os.path.isfile(p)
                    and os.path.basename(os.path.dirname(p)).lower() != "line")
    rows, n_missing, warn = [], 0, []
    for img_path in images:
        jp = os.path.splitext(img_path)[0] + ".json"
        if not os.path.exists(jp):
            n_missing += 1
            continue
        lines = load_labelme(jp)
        rel = os.path.relpath(img_path, args.root).replace("\\", "/")
        rows.append({"file": rel, "lines": lines, "path": img_path})
        for ln in lines:
            t = ln["text"]
            bad = sorted({c for c in t if c.upper() not in CHARSET})
            if bad:
                warn.append(f"{rel}: out-of-charset {bad} in {t!r}")
            mix = sorted({c for c in t if c.upper() in CONFUSE} & set("OILSBZQ"))
            if mix and any(c.isdigit() for c in t):
                warn.append(f"{rel}: confusables {mix} mixed with digits in {t!r} "
                            f"(double-check vs { ''.join(CONFUSE.get(c, c) for c in t) })")
            h = abs(ln["quad"][7] - ln["quad"][1])
            if h < 8:
                warn.append(f"{rel}: tiny box h={h:.0f} text={t!r}")
        for i in range(len(rows[-1]["lines"])):
            for j in range(i + 1, len(rows[-1]["lines"])):
                a = np.asarray(rows[-1]["lines"][i]["quad"]).reshape(4, 2)
                b = np.asarray(rows[-1]["lines"][j]["quad"]).reshape(4, 2)
                ra, rb = cv2.boundingRect(np.int32(a)), cv2.boundingRect(np.int32(b))
                inter = cv2.rotatedRectangleIntersection(
                    ((ra[0]+ra[2]/2, ra[1]+ra[3]/2), (ra[2], ra[3]), 0),
                    ((rb[0]+rb[2]/2, rb[1]+rb[3]/2), (rb[2], rb[3]), 0))[1]
                if inter and inter / max(1, min(cv2.boxArea(((ra[0]+ra[2]/2, ra[1]+ra[3]/2), (ra[2], ra[3]), 0)),
                                                cv2.boxArea(((rb[0]+rb[2]/2, rb[1]+rb[3]/2), (rb[2], rb[3]), 0)))) > 0.3:
                    warn.append(f"{rel}: overlapping boxes {rows[-1]['lines'][i]['text']!r} / "
                                f"{rows[-1]['lines'][j]['text']!r}")

    ann = os.path.join(args.out, "annotations.jsonl")
    with open(ann, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"file": r["file"],
                                "lines": [{"quad": l["quad"], "text": l["text"]}
                                          for l in r["lines"]],
                                "abs": r["path"]}, ensure_ascii=False) + "\n")
    print(f"images={len(images)} labeled={len(rows)} missing_json={n_missing} "
          f"lines={sum(len(r['lines']) for r in rows)}")
    print(f"wrote {ann}")
    for w in warn:
        print("  WARN", w)
    if args.compare and os.path.exists(args.compare):
        prev = {os.path.basename(json.loads(l)["file"]): {ln["text"] for ln in json.loads(l)["lines"]}
                for l in open(args.compare, encoding="utf-8")}
        for r in rows:
            old = prev.get(os.path.basename(r["file"]))
            if old is None:
                continue
            new = {l["text"] for l in r["lines"]}
            if old != new:
                print(f"  DIFF {os.path.basename(r['file'])[:44]}: "
                      f"prev-only={sorted(old - new)} new-only={sorted(new - old)}")


if __name__ == "__main__":
    main()
