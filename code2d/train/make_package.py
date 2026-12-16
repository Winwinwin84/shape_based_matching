"""A11: build a shm code2d model package from a trained detector ONNX.

Produces the directory layout ai/model_loader.cpp expects (manifest.json
schema 1 with exact size + SHA-256 per file, plus the free-form config that
code_api.cpp reads for the detector stage):

    <out>/manifest.json
    <out>/detector.onnx

Load from LabVIEW/C with:
    shm_runtime_load_model(handle, SHM_MODEL_KIND_CODE2D, "<out>")
"""

import argparse
import hashlib
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="trained detector ONNX file")
    ap.add_argument("--out", required=True, help="package directory to create")
    ap.add_argument("--name", default="code2d-quad-det")
    ap.add_argument("--version", default="0.1.0-synth")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dst = os.path.join(args.out, "detector.onnx")
    shutil.copyfile(args.model, dst)
    data = open(dst, "rb").read()
    manifest = {
        "schema": 1,
        "kind": "code2d",
        "name": args.name,
        "version": args.version,
        "files": [
            {
                "path": "detector.onnx",
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        ],
        "config": {
            "detector": {
                "model_file": "detector.onnx",
                "input_size": [320, 320],
                "mean": 0.5,
                "std": 0.5,
                "output_mode": "probmap",
                "box_thresh": 0.3,
                "min_area_frac": 0.0005,
                "max_quads": 8,
            },
            "prefilter": "none",
            "rectify_px": 320,
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"package written: {args.out} (detector.onnx {len(data)} bytes)")


if __name__ == "__main__":
    main()
