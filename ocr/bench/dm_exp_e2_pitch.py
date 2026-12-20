"""E2 - downscale-factor sweep (tests the "box-downscale = dot->module fuser" hypothesis).

E1 showed tight ROIs (<500 px) lose pre3 eligibility and collapse to ~41% hits
at 25 ms. Hypothesis: what makes the 1/3 layer work is fusing dot-matrix dots
into solid modules; the right factor depends on module PITCH, not frame size.

Method: for tight crops, pre-downscale by k with the same box-average rule,
then decode (small image -> legacy path scans it at its resolution). If hits
jump at some k, an adaptive-k fix (P1-C) is justified; k(pitch) gives the
estimator target. Also records module pitch from the decoded symbol version.

    python dm_exp_e2_pitch.py <shm.dll> [image_root]
"""
import ctypes
import os
import sys
import time

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
TEXT_STRIDE = 512
MARGINS = (5, 25)
KS = (1, 2, 3, 4)


class CodeInfo(ctypes.Structure):
    _fields_ = [
        ("format", I), ("orientation", I), ("flags", ctypes.c_uint32),
        ("sequence_index", I), ("sequence_size", I), ("reserved", I),
        ("ec_level", ctypes.c_char * 8), ("version", ctypes.c_char * 8),
        ("symbology_identifier", ctypes.c_char * 8),
        ("content_type", ctypes.c_char * 16), ("sequence_id", ctypes.c_char * 64),
    ]


def decode(dll, h, img, flags=0):
    img = np.ascontiguousarray(img)
    out_n = I(0)
    txt = ctypes.create_string_buffer(4 * TEXT_STRIDE)
    xs = (ctypes.c_double * 16)()
    ys = (ctypes.c_double * 16)()
    info = (CodeInfo * 4)()
    rc = dll.shm_code_decode(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                             flags, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(out_n))
    out = []
    if rc == 0:
        base = ctypes.cast(txt, ctypes.c_void_p).value
        for i in range(out_n.value):
            out.append((ctypes.string_at(base + i * TEXT_STRIDE).decode(errors="replace"),
                        info[i].version.decode(errors="replace")))
    return rc, out, list(xs)[:4], list(ys)[:4]


def box_down(img, k):
    if k == 1:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)


def main():
    dll_path = os.path.abspath(sys.argv[1])
    for d in (os.path.dirname(dll_path),
              r"D:\OpenCode\deps\opencv\build\x64\vc16\bin",
              r"D:\OpenCode\deps\onnxruntime\lib"):
        if os.path.isdir(d):
            os.add_dll_directory(d)
    dll = ctypes.WinDLL(dll_path)
    root = sys.argv[2] if len(sys.argv) > 2 else r"D:\OpenCode\Projects\BitmapAI\Image\Datamatrix"
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_code_decode.argtypes = [
        H, ctypes.c_char_p, I, I, I, I, I, I, I, I, I,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CodeInfo), ctypes.POINTER(I),
    ]
    h = dll.shm_create()
    files = sorted(f for f in os.listdir(root) if f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")))

    refs = []
    for f in files:
        img = np.ascontiguousarray(cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE))
        rc, out, xs, ys = decode(dll, h, img)
        if rc == 0 and out:
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            refs.append((f, img, out[0][0], (int(x0), int(y0), int(x1), int(y1)), out[0][1]))
    print(f"refs={len(refs)}")

    # module count from version string "NxM" (DM); pitch = bbox_px / modules
    print(f"\n{'margin':7s} {'k':2s} {'hits':7s} {'med_ms':>7s}   pitch-dist(best-k per img)")
    best_k_pitch = {}
    for m in MARGINS:
        tally = {k: 0 for k in KS}
        hits = {k: 0 for k in KS}
        times = {k: [] for k in KS}
        for f, img, ref, (x0, y0, x1, y1), ver in refs:
            mx = max(2, int((x1 - x0) * m / 100))
            crop = np.ascontiguousarray(img[max(0, y0 - mx):y1 + mx, max(0, x0 - mx):x1 + mx])
            mods = 14
            if "x" in ver:
                try:
                    mods = int(ver.split("x")[0])
                except ValueError:
                    pass
            pitch = (x1 - x0) / max(1, mods)
            for k in KS:
                sub = box_down(crop, k)
                t0 = time.perf_counter()
                rc, out, _, _ = decode(dll, h, sub)
                times[k].append((time.perf_counter() - t0) * 1000)
                if rc == 0 and any(o[0] == ref for o in out):
                    hits[k] += 1
                    tally[k] += 1
                    best_k_pitch.setdefault(k, []).append(round(pitch, 1))
        for k in KS:
            ts = sorted(times[k])
            print(f"{m:7d} {k:2d} {hits[k]:3d}/{len(refs)}  {ts[len(ts)//2]:6.2f}   "
                  f"pitches@k={best_k_pitch.get(k, [])[:8]}")
    print("\n(pitch = full-res px per DM module at the code bbox)")


if __name__ == "__main__":
    main()
