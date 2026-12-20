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
    ap.add_argument("--embed", default=None,
                    help="optional B13 line-embedding ONNX (chiprec_embed.onnx)")
    # overrides to also package third-party baseline models (e.g. PP-OCRv5)
    ap.add_argument("--det-input", default="input")
    ap.add_argument("--det-output", default="probmap")
    ap.add_argument("--rec-input", default="input")
    ap.add_argument("--rec-output", default="logits")
    ap.add_argument("--rec-h", type=int, default=48)
    ap.add_argument("--rec-pad", type=int, default=0,
                    help="trailing black px the recognizer gets after the last glyph "
                         "(0 = legacy crop-to-box; 32 recommended for chiprec models)")
    ap.add_argument("--rec-tail-trim", type=float, default=0.0,
                    help="drop trailing emitted chars whose emission prob < this "
                         "(0 = legacy; 0.5 recommended for dot-matrix CRNN)")
    ap.add_argument("--split-lines", action="store_true",
                    help="enable the merged-multi-line split stage at runtime")
    ap.add_argument("--charset", default=None,
                    help="override charset; @file reads one character per line")
    ap.add_argument("--rec-probs", action="store_true",
                    help="rec output is softmax probabilities, not logits (PP-OCR)")
    ap.add_argument("--box-thresh", type=float, default=0.60)
    ap.add_argument("--unclip", type=float, default=1.6)
    args = ap.parse_args()

    charset = CHARSET
    if args.charset:
        charset = open(args.charset[1:], encoding="latin-1").read().replace("\n", "") \
            if args.charset.startswith("@") else args.charset

    os.makedirs(args.out, exist_ok=True)
    files = []
    copies = [(args.det, "textdet.onnx"), (args.rec, "chiprec.onnx")]
    if args.embed:
        copies.append((args.embed, "ocv_embed.onnx"))
    for src, dst_name in copies:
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
                "det_input": args.det_input,
                "det_output": args.det_output,
                "max_side": args.max_side,
                "prob_thresh": args.prob_thresh,
                "min_box_px": 6,
                "box_thresh": args.box_thresh,
                "unclip": args.unclip,
                "rec_file": "chiprec.onnx",
                "rec_input": args.rec_input,
                "rec_output": args.rec_output,
                "rec_probs": args.rec_probs,
                "rec_h": args.rec_h,
                "rec_w_max": 320,
                "rec_pad": args.rec_pad,
                "rec_tail_trim": args.rec_tail_trim,
                "split_lines": args.split_lines,
                "charset": charset,
                "embed_file": "ocv_embed.onnx" if args.embed else "",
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
