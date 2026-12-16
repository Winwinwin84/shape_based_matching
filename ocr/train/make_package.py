"""B7/B8: build a shm OCR model package from trained det + rec ONNX files.

Layout expected by ai/model_loader.cpp + ocr/ocr_read.cpp (manifest schema 1):

    <out>/manifest.json
    <out>/textdet.onnx
    <out>/chiprec.onnx

Load from LabVIEW/C with:
    shm_runtime_load_model(handle, SHM_MODEL_KIND_OCR, "<out>")
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train_rec"))
from model import CHARSET  # single source of truth for the charset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, help="trained text-line detector ONNX")
    ap.add_argument("--rec", required=True, help="trained recognizer ONNX")
    ap.add_argument("--out", required=True, help="package directory to create")
    ap.add_argument("--name", default="ocr-chip-marks")
    ap.add_argument("--version", default="0.1.0-synth")
    ap.add_argument("--prob-thresh", type=float, default=0.5)
    ap.add_argument("--max-side", type=int, default=320,
                    help="must match the detector training input (TextNet: 320)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = []
    for src, dst_name in [(args.det, "textdet.onnx"), (args.rec, "chiprec.onnx")]:
        dst = os.path.join(args.out, dst_name)
        shutil.copyfile(src, dst)
        data = open(dst, "rb").read()
        files.append({"path": dst_name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})

    manifest = {
        "schema": 1,
        "kind": "ocr",
        "name": args.name,
        "version": args.version,
        "files": files,
        "config": {
            "ocr": {
                "det_file": "textdet.onnx",
                "det_input": "input",
                "det_output": "probmap",
                "max_side": args.max_side,
                "prob_thresh": args.prob_thresh,
                "min_box_px": 6,
                "rec_file": "chiprec.onnx",
                "rec_input": "input",
                "rec_output": "logits",
                "rec_h": 48,
                "rec_w_max": 320,
                "charset": CHARSET,
            }
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"package written: {args.out}")
    for f in files:
        print(f"  {f['path']} {f['size']} bytes sha256={f['sha256']}")


if __name__ == "__main__":
    main()
