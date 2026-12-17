#!/usr/bin/env python3
"""B6: INT8 dynamic quantization + accuracy parity + CPU latency curve.

For det and rec ONNX: quantize_dynamic (QInt8), verify box-recall / CER parity
against FP32 on the val sets, and measure CPU latency at 1/2/4/8 intra-op
threads. Everything measured on this machine; report is committed.

    python quantize_b6.py --det textdet.onnx --rec chiprec.onnx \
        --det-data <det_val dir> --rec-data <rec_val dir> --out quant_curve_b6.txt
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

_here = os.path.dirname(__file__)
_det_dir = os.path.abspath(os.path.join(_here, "..", "train_det"))
_rec_dir = os.path.abspath(os.path.join(_here, "..", "train_rec"))


def _isolate_load(dirpath, modname):
    """Both trainers import top-level modules named `dataset`/`model`, so they
    cannot coexist on sys.path. Load one trainer with its own dir first, capture
    what we need, drop the shared names, then load the other."""
    import importlib
    for m in ("dataset", "model"):
        sys.modules.pop(m, None)
    sys.path.insert(0, dirpath)
    try:
        return importlib.import_module(modname)
    finally:
        sys.path.remove(dirpath)


_td = _isolate_load(_det_dir, "train_det")
det_evaluate = _td.evaluate
det_rows = sys.modules["dataset"].load_rows  # train_det/dataset.py

_tr = _isolate_load(_rec_dir, "train_rec")  # binds dataset/model to the rec versions
_rds = sys.modules["dataset"]  # train_rec/dataset.py
evaluate_strips = _tr.evaluate_strips
rec_rows, load_strip, to_blob, bucket_w = _rds.load_rows, _rds.load_strip, _rds.to_blob, _rds.bucket_w
CHARSET = sys.modules["model"].CHARSET


def sess(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def det_latency(s, root, rows, n=40):
    ts = []
    for r in rows[:n]:
        img = cv2.imread(str(Path(root) / r["file"]))
        x = ((cv2.resize(img, (320, 320)).astype(np.float32) / 255.0 - 0.5) / 0.5)
        x = np.transpose(x, (2, 0, 1))[None]
        t0 = time.perf_counter()
        s.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def rec_latency(s, root, rows, n=200):
    ts = []
    for r in rows[:n]:
        img = load_strip(os.path.join(root, r["file"]))
        blob = to_blob(img, bucket_w(img.shape[1]))[None]
        t0 = time.perf_counter()
        s.run(None, {"input": blob})
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--det-data", required=True)
    ap.add_argument("--rec-data", required=True)
    ap.add_argument("--out", default="quant_curve_b6.txt")
    args = ap.parse_args()

    out = Path(args.out)
    dq, rq = Path(str(args.det).replace(".onnx", "_q8.onnx")), Path(str(args.rec).replace(".onnx", "_q8.onnx"))
    quantize_dynamic(str(args.det), str(dq), weight_type=QuantType.QUInt8)
    quantize_dynamic(str(args.rec), str(rq), weight_type=QuantType.QUInt8)

    lines = ["B6 quantization / latency report", ""]
    drows = det_rows(str(Path(args.det_data) / "annotations.jsonl"))
    rrows = rec_rows(str(Path(args.rec_data) / "labels.jsonl"))

    for tag, fp, q in (("det", args.det, dq), ("rec", args.rec, rq)):
        fp_kb = os.path.getsize(fp) / 1024
        q_kb = os.path.getsize(q) / 1024
        lines.append(f"[{tag}] fp32={fp_kb:.0f} KiB int8={q_kb:.0f} KiB ({q_kb/fp_kb:.2f}x)")
        s_fp, s_q = sess(fp, 4), sess(q, 4)
        if tag == "det":
            r_fp = det_evaluate(s_fp, args.det_data, drows)
            r_q = det_evaluate(s_q, args.det_data, drows)
            lines.append(f"  parity recall/prec/IoU: fp32 {r_fp[0]:.4f}/{r_fp[1]:.4f}/{r_fp[2]:.4f}"
                         f"  int8 {r_q[0]:.4f}/{r_q[1]:.4f}/{r_q[2]:.4f}")
            fn = lambda s: det_latency(s, args.det_data, drows)  # noqa: E731
        else:
            c_fp = evaluate_strips(s_fp, args.rec_data, rrows)
            c_q = evaluate_strips(s_q, args.rec_data, rrows)
            lines.append(f"  parity CER/exact: fp32 {c_fp[0]:.4f}/{c_fp[1]:.3f}"
                         f"  int8 {c_q[0]:.4f}/{c_q[1]:.3f}")
            fn = lambda s: rec_latency(s, args.rec_data, rrows)  # noqa: E731
        for th in (1, 2, 4, 8):
            lines.append(f"  threads={th}: fp32 {fn(sess(fp, th)):.2f} ms  int8 {fn(sess(q, th)):.2f} ms")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
