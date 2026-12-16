#!/usr/bin/env python3
"""B5 baseline: PP-OCRv5 en recognizer (zero-shot) CER on strip sets.

Same crop/normalization the B7 runtime uses; no detection involved (strips
are already cropped lines) — isolates the recognition gap for the B5 report.

    python rec_zeroshot_b5.py --data <rec_hold dir> [--data2 <rec_val dir>]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ocr_pipeline import make_session  # noqa: E402

MODELS = Path("D:/OpenCode/models/ppocrv5")


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rec", default=str(MODELS / "en_PP-OCRv5_rec_mobile.onnx"))
    ap.add_argument("--dict", default=str(MODELS / "ppocrv5_en_dict.txt"))
    ap.add_argument("--limit", type=int, default=2000)
    args = ap.parse_args()

    sess = make_session(args.rec)
    charset = open(args.dict, encoding="utf-8").read().splitlines()
    rows = [json.loads(l) for l in open(Path(args.data) / "labels.jsonl", encoding="utf-8")][: args.limit]
    edits = chars = exact = 0
    for r in rows:
        img = cv2.imread(str(Path(args.data) / r["file"]))
        h, w = img.shape[:2]
        rw = min(320, max(16, int(np.ceil(48 * w / h))))
        img = cv2.resize(img, (rw, 48))
        blob = ((img.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        out = sess.run(None, {"x": blob})[0][0]
        idx = out.argmax(-1)
        text, prev = [], -1
        for i in idx:
            i = int(i)
            if i != prev and i != 0:
                text.append(" " if i >= len(charset) + 1 else charset[i - 1])
            prev = i
        got = "".join(text)
        edits += lev(r["text"], got)
        chars += len(r["text"])
        exact += int(got == r["text"])
    print(f"{Path(args.data).name}: n={len(rows)} CER={edits/max(1,chars):.4f} "
          f"exact-read={exact/max(1,len(rows)):.3f}")


if __name__ == "__main__":
    main()
