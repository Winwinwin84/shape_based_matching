"""DM headline gate: real customer images, full-frame decode.

The r1-integration numbers (53/54 @ ~2 ms default, 27/54 @ ~0.7 ms FAST)
never had a committed harness - this closes that gap. Decodes every image in
the root with default flags and with FAST|DM-only, reports hits and latency.

    python dm_real_full.py <shm.dll> [image_root]
"""
import ctypes
import os
import statistics
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
TEXT_STRIDE = 512
FLAG_FAST = 1 << 3
DM_FILTER = 1 << 1  # SHM_CODE_FORMAT_MASK_DATAMATRIX
DM_SHIFT = 8


class CodeInfo(ctypes.Structure):
    _fields_ = [
        ("format", I), ("orientation", I), ("flags", ctypes.c_uint32),
        ("sequence_index", I), ("sequence_size", I), ("reserved", I),
        ("ec_level", ctypes.c_char * 8), ("version", ctypes.c_char * 8),
        ("symbology_identifier", ctypes.c_char * 8),
        ("content_type", ctypes.c_char * 16), ("sequence_id", ctypes.c_char * 64),
    ]


def decode(dll, h, img, flags):
    img = np.ascontiguousarray(img)
    out_n = I(0)
    txt = ctypes.create_string_buffer(4 * TEXT_STRIDE)
    xs = (ctypes.c_double * 16)()
    ys = (ctypes.c_double * 16)()
    info = (CodeInfo * 4)()
    import time
    t0 = time.perf_counter()
    rc = dll.shm_code_decode(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                             flags, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(out_n))
    ms = (time.perf_counter() - t0) * 1000.0
    out = []
    if rc == 0:
        base = ctypes.cast(txt, ctypes.c_void_p).value
        for i in range(out_n.value):
            out.append(ctypes.string_at(base + i * TEXT_STRIDE).decode(errors="replace"))
    return rc, out, ms


def lat(v):
    v = sorted(v)
    return f"med={statistics.median(v):5.2f} p95={v[int(len(v) * 0.95) - 1]:6.2f} max={v[-1]:7.2f}"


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
    imgs = [(f, cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE)) for f in files]
    imgs = [(f, im) for f, im in imgs if im is not None]

    modes = {"default": 0, "fastDM": FLAG_FAST | (DM_FILTER << DM_SHIFT),
             "adaptive3": 1 << 7}
    # warm-up
    decode(dll, h, imgs[0][1], 0)
    for mname, flags in modes.items():
        hit, ms_all, miss = 0, [], []
        for f, im in imgs:
            rc, pl, ms = decode(dll, h, im, flags)
            ms_all.append(ms)
            if rc == 0 and pl:
                hit += 1
            else:
                miss.append(f[:32])
        print(f"{mname:10s} {hit:2d}/{len(imgs)}  {lat(ms_all)}  miss={miss}")


if __name__ == "__main__":
    main()
