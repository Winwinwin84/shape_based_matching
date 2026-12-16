#!/usr/bin/env python3
"""B3: zero-shot baseline of the pinned PP-OCRv5 mobile stack on the B1
synthetic chip set + gap analysis (per difficulty / product).

Metrics
  det recall / precision @ IoU>=0.5, mean IoU
  read rate  = exact-match GT lines / all GT lines (missed line = not read)
  CER        = edit distance (missed+matched+spurious) / total GT chars
  latency    = det / rec / total ms per image (median, p95)

Usage
  python zeroshot_b3.py --data <dir with annotations.jsonl> --out report.txt
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from ocr_pipeline import PPStyleOCR

MODELS = Path("D:/OpenCode/models/ppocrv5")


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def poly_iou(q1, q2):
    m1 = np.zeros((640, 640), np.uint8)
    m2 = np.zeros((640, 640), np.uint8)
    cv2.fillPoly(m1, [np.array(q1, np.int32).reshape(-1, 2)], 1)
    cv2.fillPoly(m2, [np.array(q2, np.int32).reshape(-1, 2)], 1)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return inter / max(1, union)


def evaluate(ocr, data: Path, limit=None):
    anns = [json.loads(l) for l in open(data / "annotations.jsonl", encoding="utf-8")]
    if limit:
        anns = anns[:limit]
    rows = []
    for ai, rec in enumerate(anns):
        img = cv2.imread(str(data / rec["file"]), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        preds = ocr.read(img)
        t1 = time.perf_counter()
        gt = [(ln["text"], ln["quad"]) for ln in rec["lines"]]
        # greedy match by IoU
        pairs = sorted(((poly_iou(g[1], p["quad"]), gi, pi)
                        for gi, g in enumerate(gt) for pi, p in enumerate(preds)),
                       reverse=True)
        used_g, used_p, matched = set(), set(), []
        for iou, gi, pi in pairs:
            if iou < 0.5 or gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            matched.append((gi, pi, iou))
        edits = sum(lev(gt[gi][0], preds[pi]["text"]) for gi, pi, _ in matched)
        edits += sum(len(gt[gi][0]) for gi in range(len(gt)) if gi not in used_g)
        edits += sum(len(preds[pi]["text"]) for pi in range(len(preds)) if pi not in used_p)
        gt_chars = sum(len(g[0]) for g in gt)
        exact = sum(1 for gi, pi, _ in matched if preds[pi]["text"] == gt[gi][0])
        rows.append({"file": rec["file"], "product": rec["product"], "difficulty": rec["difficulty"],
                     "gt": len(gt), "det": len(preds), "matched": len(matched),
                     "iou": [m[2] for m in matched], "exact": exact,
                     "edits": edits, "gt_chars": gt_chars, "total_ms": (t1 - t0) * 1000,
                     "misses": [gt[gi][0] for gi in range(len(gt)) if gi not in used_g],
                     "wrong": [(gt[gi][0], preds[pi]["text"]) for gi, pi, _ in matched
                               if preds[pi]["text"] != gt[gi][0]]})
    return rows


def summarize(rows, title):
    gt = sum(r["gt"] for r in rows)
    det = sum(r["det"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    exact = sum(r["exact"] for r in rows)
    edits = sum(r["edits"] for r in rows)
    chars = sum(r["gt_chars"] for r in rows)
    ious = [i for r in rows for i in r["iou"]]
    tot = sorted(r["total_ms"] for r in rows)
    med = statistics.median(tot)
    p95 = tot[int(0.95 * (len(tot) - 1))]
    return (f"{title:<28} imgs={len(rows):4d} lines={gt:4d} "
            f"detR={matched/max(1,gt):6.3f} detP={matched/max(1,det):6.3f} "
            f"IoU={statistics.mean(ious) if ious else 0:5.3f} "
            f"read={exact/max(1,gt):6.3f} CER={edits/max(1,chars):6.4f} "
            f"ms med={med:7.1f} p95={p95:7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--det", default=str(MODELS / "ch_PP-OCRv5_det_mobile.onnx"))
    ap.add_argument("--rec", default=str(MODELS / "en_PP-OCRv5_rec_mobile.onnx"))
    ap.add_argument("--dict", default=str(MODELS / "ppocrv5_en_dict.txt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    ocr = PPStyleOCR(args.det, args.rec, args.dict)
    rows = evaluate(ocr, Path(args.data), args.limit)
    lines = []
    lines.append(summarize(rows, "OVERALL"))
    for d in ("easy", "medium", "hard"):
        sel = [r for r in rows if r["difficulty"] == d]
        if sel:
            lines.append(summarize(sel, f"  difficulty={d}"))
    for p in sorted({r["product"] for r in rows}):
        sel = [r for r in rows if r["product"] == p]
        lines.append(summarize(sel, f"  product={p}"))
    # failure examples for the gap analysis
    fails = [r for r in rows if r["misses"] or r["wrong"]][:12]
    lines.append("\nfailure examples (max 12):")
    for r in fails:
        if r["misses"]:
            lines.append(f"  MISS {r['file']}: {r['misses']}")
        for g, p in r["wrong"][:2]:
            lines.append(f"  WRONG {r['file']}: '{g}' -> '{p}'")
    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
