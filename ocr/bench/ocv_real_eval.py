"""Real-domain OCV eval: verify each labeled line of the 33 real images
against its expected text via shm_ocr_verify. All markings are present,
so the correct verdict for every line is PASS.

    python ocv_real_eval.py <shm.dll> <ocr pkg dir> [flags]
"""
import ctypes
import json
import os
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
ROOT = os.environ.get("DET_REAL_DIR",
                      r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\det_real")
STATE = {0: "PASS", 1: "FAIL", 2: "REJECT"}


class VerifyResult(ctypes.Structure):
    _fields_ = [
        ("state", I),
        ("score", ctypes.c_float),
        ("length", I),
        ("mismatch_count", I),
        ("first_mismatch", I),
        ("expected", ctypes.c_char * 512),
        ("actual", ctypes.c_char * 512),
    ]


def main():
    dll = ctypes.WinDLL(sys.argv[1])
    pkg = sys.argv[2]
    flags = int(sys.argv[3], 0) if len(sys.argv) > 3 else 0
    pass_t = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    reject_t = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_runtime_load_model.argtypes = [H, I, ctypes.c_char_p]
    dll.shm_ocr_verify.argtypes = [
        H, ctypes.c_char_p, I, I, I, ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float, ctypes.POINTER(VerifyResult),
    ]
    h = dll.shm_create()
    if dll.shm_runtime_load_model(h, 2, pkg.encode()) != 0:
        raise RuntimeError(ctypes.string_at(dll.shm_last_error()).decode())

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "annotations.jsonl"), encoding="utf-8")]
    counts = {"PASS": 0, "FAIL": 0, "REJECT": 0}
    img_ok = 0
    raw = []  # per-run raw evidence (reviewer rule: never report without raw dump)
    for r in rows:
        img = cv2.imread(os.path.join(ROOT, r["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("UNREADABLE", r["file"])
            continue
        img = np.ascontiguousarray(img)
        allpass = True
        line_res = []
        for ln in r["lines"]:
            out = VerifyResult()
            rc = dll.shm_ocr_verify(h, img.ctypes.data_as(ctypes.c_char_p),
                                    img.shape[1], img.shape[0], img.strides[0],
                                    ln["text"].encode(), flags, pass_t, reject_t, ctypes.byref(out))
            if rc != 0:
                st = f"ERR{rc}"
                allpass = False
            else:
                st = STATE.get(out.state, str(out.state))
                counts[st] = counts.get(st, 0) + 1
                if st != "PASS":
                    allpass = False
            raw.append({"file": r["file"], "expected": ln["text"], "rc": rc, "state": st,
                        "score": round(out.score, 1), "mismatches": out.mismatch_count,
                        "first_mismatch": out.first_mismatch,
                        "actual": ctypes.string_at(out.actual).decode(errors="replace")})
            line_res.append(f"{ln['text']}:{st}({out.score:.0f})")
        tag = "OK  " if allpass else "MISS"
        if allpass:
            img_ok += 1
        print(f"  {tag} {os.path.basename(r['file'])[:52]:52s} {' '.join(line_res)}")
    n = sum(counts.values())
    print(f"OCV real: flags={flags} pass={pass_t} reject={reject_t} lines={counts} correct-verdict lines={counts['PASS']}/{n}"
          f"  images all-PASS={img_ok}/{len(rows)}")
    out_json = os.path.join(os.environ.get("TEMP", "."), "ocv_real_eval_raw.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"dll": sys.argv[1], "pkg": pkg, "flags": flags, "pass": pass_t,
                   "reject": reject_t, "lines": counts, "images_allpass": img_ok,
                   "n_images": len(rows), "raw": raw}, f, ensure_ascii=False, indent=1)
    print(f"raw json: {out_json}")


if __name__ == "__main__":
    main()
