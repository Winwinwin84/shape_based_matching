#!/usr/bin/env python3
"""B1: quad labeling tool for REAL IC-chip sample images (offline).

Usage
  python label_chip.py <image|dir>            label one file or a directory
  python label_chip.py <dir> --out <dir>      write sidecars elsewhere (default: next to image)

Sidecar format: <image>.json, same schema as synth_chip.py annotations.jsonl
  {"file": "...", "w": W, "h": H, "lines": [{"text": "...", "quad": [x1,y1,...]}]}

Keys
  left click   4 corners of a text line (clockwise from top-left)
  printable    type the line text after the 4th click
  Enter        commit the typed line        Esc  cancel current quad
  Backspace    delete last labelled line   u    same
  s            save sidecar                n/p  next / previous image
  q            quit (saves if dirty)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WIN = "label"


def load_sidecar(img_path: Path, out_dir: Path):
    side = out_dir / (img_path.stem + ".json")
    if side.exists():
        return json.loads(side.read_text(encoding="utf-8"))
    return None


def save_sidecar(img_path: Path, out_dir: Path, w, h, lines):
    side = out_dir / (img_path.stem + ".json")
    rec = {"file": img_path.name, "w": w, "h": h,
           "lines": [{"text": t, "quad": [float(v) for v in q]} for t, q in lines]}
    side.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return side


def draw(img, lines, pts):
    canvas = img.copy()
    for t, q in lines:
        p = np.array(q, np.int32).reshape(4, 2)
        cv2.polylines(canvas, [p], True, (0, 255, 0), 2)
        cv2.putText(canvas, t, (p[0, 0], max(16, p[0, 1] - 6)), 0, 0.6, (0, 200, 255), 2)
    for i, (x, y) in enumerate(pts):
        cv2.circle(canvas, (x, y), 4, (0, 0, 255), -1)
    return canvas


def label_image(img_path: Path, out_dir: Path):
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"skip (unreadable): {img_path}")
        return "next"
    h, w = img.shape[:2]
    rec = load_sidecar(img_path, out_dir)
    lines = [(ln["text"], ln["quad"]) for ln in rec["lines"]] if rec else []
    dirty = False
    pts, text = [], ""
    scale = max(1.0, (w / 1100.0))
    view = cv2.resize(img, (int(w / scale), int(h / scale))) if scale > 1 else img

    def mouse(event, x, y, _f, _u):
        nonlocal pts
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((int(x * scale), int(y * scale)))

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, mouse)
    while True:
        canvas = draw(view, [(t, [v / scale for v in q]) for t, q in lines],
                      [(int(x / scale), int(y / scale)) for x, y in pts])
        hint = f"pts {len(pts)}/4  text:'{text}'  lines:{len(lines)}{'*' if dirty else ''}  q quit s save"
        cv2.putText(canvas, hint, (8, 22), 0, 0.55, (255, 255, 255), 2)
        cv2.imshow(WIN, canvas)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27) and not pts:
            return "quit" if not (dirty and k == ord("q")) else "savequit"
        if k == 27 and pts:                      # Esc cancels current quad
            pts, text = [], ""
        elif 32 <= k < 127 and len(pts) == 4:   # typing the line text
            text += chr(k)
        elif k in (13, 10) and len(pts) == 4:   # Enter commits
            if text:
                lines.append((text, [v for xy in pts for v in xy]))
                dirty = True
            pts, text = [], ""
        elif k in (8, ord("u")):                # backspace / undo
            if lines:
                lines.pop()
                dirty = True
        elif k == ord("s"):
            print("saved", save_sidecar(img_path, out_dir, w, h, lines))
            dirty = False
        elif k == ord("n"):
            if dirty:
                save_sidecar(img_path, out_dir, w, h, lines)
            return "next"
        elif k == ord("p"):
            if dirty:
                save_sidecar(img_path, out_dir, w, h, lines)
            return "prev"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path")
    ap.add_argument("--out", default=None, help="sidecar output dir (default: beside image)")
    args = ap.parse_args()
    root = Path(args.path)
    files = sorted([root] if root.is_file() else
                   [p for p in root.iterdir() if p.suffix.lower() in (".png", ".jpg", ".bmp", ".tif")])
    out_dir = Path(args.out) if args.out else (root if root.is_dir() else root.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    i = 0
    while 0 <= i < len(files):
        action = label_image(files[i], out_dir)
        if action == "next":
            i += 1
        elif action == "prev":
            i -= 1
        elif action in ("quit", "savequit"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
