"""OCV real NEGATIVE eval: verify each image against expected lines from the
OTHER products (marking not present). Correct verdict = NOT PASS.
Measures false-PASS rate vs pass_thresh/confusable flags.

    python ocv_real_neg.py <shm.dll> <pkg> <flags> <pass> <reject>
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
        ("state", I), ("score", ctypes.c_float), ("length", I),
        ("mismatch_count", I), ("first_mismatch", I),
        ("expected", ctypes.c_char * 512), ("actual", ctypes.c_char * 512),
    ]


def main():
    dll = ctypes.WinDLL(sys.argv[1])
    pkg = sys.argv[2]
    flags = int(sys.argv[3], 0)
    pass_t = float(sys.argv[4])
    reject_t = float(sys.argv[5])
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
    all_texts = sorted({ln["text"] for r in rows for ln in r["lines"]})
    false_pass = total = 0
    worst = []
    raw = []  # per-run raw evidence (reviewer rule: never report without raw dump)
    for r in rows:
        img = cv2.imread(os.path.join(ROOT, r["file"]), cv2.IMREAD_GRAYSCALE)
        img = np.ascontiguousarray(img)
        own = {ln["text"] for ln in r["lines"]}
        for text in all_texts:
            if text in own:
                continue
            out = VerifyResult()
            rc = dll.shm_ocr_verify(h, img.ctypes.data_as(ctypes.c_char_p),
                                    img.shape[1], img.shape[0], img.strides[0],
                                    text.encode(), flags, pass_t, reject_t, ctypes.byref(out))
            total += 1
            st = f"ERR{rc}" if rc != 0 else STATE.get(out.state, str(out.state))
            raw.append({"file": r["file"], "wrong_expected": text, "rc": rc, "state": st,
                        "score": round(out.score, 1),
                        "actual": ctypes.string_at(out.actual).decode(errors="replace")})
            if rc == 0 and out.state == 0:
                false_pass += 1
                worst.append((os.path.basename(r["file"])[:40], text, round(out.score)))
    print(f"OCV real NEG: flags={flags} pass={pass_t} false-PASS {false_pass}/{total}")
    for w in worst[:10]:
        print("   ", w)
    out_json = os.path.join(os.environ.get("TEMP", "."), "ocv_real_neg_raw.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"dll": sys.argv[1], "pkg": pkg, "flags": flags, "pass": pass_t,
                   "reject": reject_t, "false_pass": false_pass, "total": total,
                   "raw": raw}, f, ensure_ascii=False, indent=1)
    print(f"raw json: {out_json}")


if __name__ == "__main__":
    main()
