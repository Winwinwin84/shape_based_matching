"""E3 - no-code frames (tests L3: is the miss path the common inline case?).

Frames with no code (empty station, part without marking) take the exhaustive
fallback path. The docs only measured the miss path on ONE damaged code
(~27 ms). Here: take each of the 54 DM images, paint the decoded quad region
with the local background (median), and decode -> a realistic no-code frame.
Also plain blank frames (median-filled, noise-filled).

    python dm_exp_e3_nocode.py <shm.dll> [image_root]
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
FLAG_FAST = 1 << 3
DM_FILTER = 1 << 1
DM_SHIFT = 8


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
    t0 = time.perf_counter()
    rc = dll.shm_code_decode(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                             flags, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(out_n))
    ms = (time.perf_counter() - t0) * 1000.0
    return rc, out_n.value, ms


def stats(v):
    v = sorted(v)
    return f"n={len(v):3d} med={v[len(v)//2]:7.2f} p95={v[max(0,int(len(v)*0.95)-1)]:7.2f} max={v[-1]:8.2f}"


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
    modes = {"default": 0, "fastDM": FLAG_FAST | (DM_FILTER << DM_SHIFT)}

    masked = []
    for f in files:
        img = cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE)
        rc, n, _ = decode(dll, h, img)
        if rc == 0 and n:
            xs = (ctypes.c_double * 16)()
            ys = (ctypes.c_double * 16)()
            out_n = I(0)
            txt = ctypes.create_string_buffer(4 * TEXT_STRIDE)
            info = (CodeInfo * 4)()
            dll.shm_code_decode(h, np.ascontiguousarray(img).tobytes(), img.shape[1], img.shape[0],
                                img.strides[0], 0, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(out_n))
            m = np.ascontiguousarray(img.copy())
            pad = 10
            x0 = max(0, int(min(xs[:4])) - pad)
            x1 = min(m.shape[1], int(max(xs[:4])) + pad)
            y0 = max(0, int(min(ys[:4])) - pad)
            y1 = min(m.shape[0], int(max(ys[:4])) + pad)
            m[y0:y1, x0:x1] = int(np.median(m))
            masked.append(m)
    print(f"masked no-code frames: {len(masked)}")

    # blank frames at the same resolution class
    h0, w0 = masked[0].shape[:2]
    rng = np.random.default_rng(7)
    blanks = [np.full((h0, w0), 128, np.uint8) for _ in range(10)] + \
             [rng.integers(0, 255, (h0, w0), dtype=np.uint8) for _ in range(10)]

    for mname, flags in modes.items():
        res = []
        for m in masked:
            for _ in range(3):
                rc, n, ms = decode(dll, h, m, flags)
                res.append((rc, n, ms))
        fps = [r for r in res if r[1] > 0]
        print(f"masked  {mname:7s} {stats([r[2] for r in res])}  false-decodes={len(fps)}")
        res = []
        for b in blanks:
            for _ in range(3):
                rc, n, ms = decode(dll, h, b, flags)
                res.append((rc, n, ms))
        fps = [r for r in res if r[1] > 0]
        print(f"blank   {mname:7s} {stats([r[2] for r in res])}  false-decodes={len(fps)}")


if __name__ == "__main__":
    main()
