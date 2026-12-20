"""Score-distribution probe for choosing the OCV pass_thresh with margin.

Collects the verify score for every POSITIVE check (expected string really is
marked on the part -> want PASS) and every NEGATIVE check (string from another
product -> want not PASS), then reports the separation and, for a grid of
candidate pass_thresh, how many positives are gained and how many negatives
leak through.

    python ocv_margin.py <shm.dll> <pkg> [flags] [reject]
"""
import ctypes
import json
import os
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
GT = r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\det_user\annotations.jsonl"


class VR(ctypes.Structure):
    _fields_ = [("state", I), ("score", ctypes.c_float), ("length", I),
                ("mismatch_count", I), ("first_mismatch", I),
                ("expected", ctypes.c_char * 512), ("actual", ctypes.c_char * 512)]


def main():
    dll = ctypes.WinDLL(sys.argv[1])
    pkg = sys.argv[2]
    flags = int(sys.argv[3], 0) if len(sys.argv) > 3 else 0x2
    rej = float(sys.argv[4]) if len(sys.argv) > 4 else 0.60
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_runtime_load_model.argtypes = [H, I, ctypes.c_char_p]
    dll.shm_ocr_verify.argtypes = [H, ctypes.c_char_p, I, I, I, ctypes.c_char_p, ctypes.c_uint32,
                                   ctypes.c_float, ctypes.c_float, ctypes.POINTER(VR)]
    h = dll.shm_create()
    dll.shm_runtime_load_model(h, 2, pkg.encode())

    rows = [json.loads(l) for l in open(GT, encoding="utf-8")]
    all_texts = sorted({ln["text"] for r in rows for ln in r["lines"]})
    pos, neg = [], []
    for r in rows:
        img = np.ascontiguousarray(cv2.imread(r["abs"], cv2.IMREAD_GRAYSCALE))
        own = {ln["text"] for ln in r["lines"]}

        def v(text):
            out = VR()
            dll.shm_ocr_verify(h, img.ctypes.data_as(ctypes.c_char_p), img.shape[1],
                               img.shape[0], img.strides[0], text.encode(), flags,
                               ctypes.c_float(0.999), ctypes.c_float(rej), ctypes.byref(out))
            return out.score, out.state

        # score with pass_thresh pinned high so the engine reports raw evidence
        for ln in r["lines"]:
            pos.append((ln["text"],) + v(ln["text"]))
        for t in all_texts:
            if t not in own:
                neg.append((t,) + v(t))

    ps = np.array([p[1] for p in pos])
    ns = np.array([n[1] for n in neg])
    print(f"positives n={len(ps)}  median={np.median(ps):.1f}  "
          f"p10={np.percentile(ps,10):.1f}  min={ps.min():.1f}")
    print(f"negatives n={len(ns)}  max={ns.max():.1f}  p90={np.percentile(ns,90):.1f}  "
          f"p99={np.percentile(ns,99):.1f}")
    print("\n  pass | pos PASS | neg PASS (want 0) | margin below pass")
    for t in [0.60, 0.65, 0.68, 0.70, 0.72, 0.75, 0.80, 0.85, 0.90]:
        pp = int((ps >= t * 100).sum())
        nn = int((ns >= t * 100).sum())
        below = ns[ns < t * 100]
        marg = (t * 100 - below.max()) if below.size else float("inf")
        print(f"  {t:4.2f} | {pp:5d}/{len(ps)} | {nn:5d}/{len(ns)} | {marg:6.1f} pts")
    print("\nworst negatives (highest scores = closest to leaking):")
    for t, s, st in sorted(neg, key=lambda x: -x[1])[:8]:
        print(f"   score={s:6.2f} expected='{t}'")
    print("\nweakest positives (lowest scores = currently over-gated):")
    for t, s, st in sorted(pos, key=lambda x: x[1])[:10]:
        print(f"   score={s:6.2f} expected='{t}'")


if __name__ == "__main__":
    main()
