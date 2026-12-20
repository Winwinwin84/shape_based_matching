"""Per-folder CSV dump of the real OCR eval, for manual verification.

    python ocr/bench/real_dump.py <shm.dll> <ocr_pkg_dir> [image_root] [out_dir]

Writes one CSV per product folder (plus a _summary.csv) into <out_dir>
(default: <image_root> itself, as plain files — real_eval only walks
directories, so these never affect its counts). Verdict logic is imported
from real_eval.py, so the counts in these CSVs must equal the console output
of:

    python ocr/bench/real_eval.py ocr <dll> <pkg> <image_root>

Files
  <folder>.csv        one row per image: expected text, what the engine read,
                      the three verdicts (exact/concat/contains), latency, and
                      the user's labelme ground-truth lines for that image.
  <folder>.lines.csv  one row per text line: engine-detected lines and the
                      labelme GT lines side by side, with quad + confidence.
  _summary.csv        per-folder and overall totals (mirrors real_eval).
"""
import csv
import ctypes
import json
import os
import statistics
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_eval import OcrResult, alnum, err, open_dll  # noqa: E402

GT_JSONL = r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\det_user\annotations.jsonl"


def med_p95(ts):
    """median / p95 the same way real_eval.lat() does (sorted, p95 index n-1)."""
    if not ts:
        return "", ""
    ts = sorted(ts)
    return f"{statistics.median(ts):.1f}", f"{ts[int(len(ts) * 0.95) - 1]:.1f}"


def load_gt():
    """image path (lower, normalized) -> list of labelme line texts."""
    gt = {}
    if not os.path.exists(GT_JSONL):
        return gt
    for ln in open(GT_JSONL, encoding="utf-8"):
        r = json.loads(ln)
        key = r.get("abs", r["file"]).replace("\\", "/").lower()
        gt[key] = [l["text"] for l in r["lines"]]
    return gt


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    dll_path, pkg = sys.argv[1], sys.argv[2]
    root = sys.argv[3] if len(sys.argv) > 3 else r"D:\OpenCode\Projects\BitmapAI\Image\OCR"
    out_dir = sys.argv[4] if len(sys.argv) > 4 else root
    os.makedirs(out_dir, exist_ok=True)

    dll = open_dll(dll_path)
    h = dll.shm_create()
    if not h:
        sys.exit(f"shm_create failed: {err(dll)}")
    if dll.shm_runtime_load_model(h, 2, pkg.encode()) != 0:
        sys.exit(f"load ocr package failed: {err(dll)}")
    gt_lines = load_gt()

    img_exts = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")
    summary = []
    tot = {"n": 0, "exact": 0, "concat": 0, "contains": 0}
    all_lat = []

    for folder in sorted(os.listdir(root)):
        if folder.startswith("_"):
            continue  # tool output folders (e.g. _OCV evidence pack) are not products
        d = os.path.join(root, folder)
        if not os.path.isdir(d):
            continue
        gt = alnum(folder)
        rows, line_rows = [], []
        lats = []
        n = ex = cc = ct = 0
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(img_exts):
                continue  # same skip as real_eval (imread would fail anyway)
            path = os.path.join(d, f)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  UNREADABLE {folder}/{f}")
                continue
            out = OcrResult()
            t0 = time.perf_counter()
            rc = dll.shm_ocr_read(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                                  ctypes.byref(out))
            ms = (time.perf_counter() - t0) * 1000.0
            lats.append(ms)
            if rc != 0:
                print(f"  rc={rc} {folder}/{f}: {err(dll)}")
                continue
            lines = [out.lines[i].text.decode(errors="replace") for i in range(out.line_count)]
            confs = [out.lines[i].conf for i in range(out.line_count)]
            quads = [list(out.lines[i].quad) for i in range(out.line_count)]
            joined = alnum("".join(lines))
            e = int(gt in [alnum(t) for t in lines])
            c = int(joined == gt)
            k = int(gt in joined)
            ex += e
            cc += c
            ct += k
            n += 1
            user = gt_lines.get(path.replace("\\", "/").lower(), [])
            rows.append({
                "image": f,
                "expected": gt,
                "n_lines": out.line_count,
                "read_lines": " | ".join(lines),
                "read_concat": joined,
                "confidences": " | ".join(f"{x:.3f}" for x in confs),
                "exact": e,
                "concat": c,
                "contains": k,
                "verdict": "OK" if (e or c or k) else "MISS",
                "latency_ms": f"{ms:.1f}",
                "labelme_gt_lines": " | ".join(user),
                "labelme_gt_concat": alnum("".join(user)),
            })
            for i, t in enumerate(lines):
                q = quads[i]  # TLx,TLy,TRx,TRy,BRx,BRy,BLx,BLy
                line_rows.append({
                    "image": f, "source": "ocr", "index": i, "text": t,
                    "alnum": alnum(t), "conf": f"{confs[i]:.3f}",
                    "tl_x": f"{q[0]:.0f}", "tl_y": f"{q[1]:.0f}",
                    "tr_x": f"{q[2]:.0f}", "tr_y": f"{q[3]:.0f}",
                    "br_x": f"{q[4]:.0f}", "br_y": f"{q[5]:.0f}",
                    "bl_x": f"{q[6]:.0f}", "bl_y": f"{q[7]:.0f}",
                    "line_equals_expected": int(alnum(t) == gt),
                })
            for i, t in enumerate(user):
                line_rows.append({
                    "image": f, "source": "labelme_gt", "index": i, "text": t,
                    "alnum": alnum(t), "conf": "", "tl_x": "", "tl_y": "",
                    "tr_x": "", "tr_y": "", "br_x": "", "br_y": "", "bl_x": "", "bl_y": "",
                    "line_equals_expected": int(alnum(t) == gt),
                })

        ip = os.path.join(out_dir, f"{folder}.csv")
        with open(ip, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["image"])
            w.writeheader()
            w.writerows(rows)
        lp = os.path.join(out_dir, f"{folder}.lines.csv")
        with open(lp, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["image", "source", "index", "text", "alnum",
                                               "conf", "tl_x", "tl_y", "tr_x", "tr_y",
                                               "br_x", "br_y", "bl_x", "bl_y",
                                               "line_equals_expected"])
            w.writeheader()
            w.writerows(line_rows)
        print(f"[{folder}] n={n} exact={ex} concat={cc} contains={ct}  -> {ip}")
        med, p95 = med_p95(lats)
        summary.append({"folder": folder, "expected": gt, "images": n, "exact": ex,
                        "concat": cc, "contains": ct,
                        "latency_median_ms": med, "latency_p95_ms": p95})
        tot["n"] += n
        tot["exact"] += ex
        tot["concat"] += cc
        tot["contains"] += ct
        all_lat.extend(lats)

    sp = os.path.join(out_dir, "_summary.csv")
    with open(sp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
        med, p95 = med_p95(all_lat)
        w.writerow({"folder": "OVERALL", "expected": "", "images": tot["n"],
                    "exact": tot["exact"], "concat": tot["concat"],
                    "contains": tot["contains"],
                    "latency_median_ms": med, "latency_p95_ms": p95})
    print(f"\nOCR overall: {tot['n']} imgs exact={tot['exact']} concat={tot['concat']} "
          f"contains={tot['contains']}  latency median={med}ms p95={p95}ms")
    print(f"CSVs in {out_dir}")


if __name__ == "__main__":
    main()
