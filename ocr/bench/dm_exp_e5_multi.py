"""E5 - multi-symbol frames (tests L5: first-pass-wins vs multi-symbol recall).

The pre3 path (and the new ADAPTIVE3 layer) return the first pass that finds
ANY symbol: if pass 1 finds code A but not B, later passes never run. E5
quantifies the risk: paste two decoded code crops side by side on a large
canvas (a realistic two-up marking station) and count how many of the two
payloads come back, per mode. Mixed pairs (one easy + one hard code) are the
worst case for first-pass-wins.

    python dm_exp_e5_multi.py <shm.dll> [image_root]
"""
import ctypes
import os
import random
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
TEXT_STRIDE = 512
FLAG_ADAPTIVE3 = 1 << 7
CANVAS = (1280, 800)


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
            out.append(ctypes.string_at(base + i * TEXT_STRIDE).decode(errors="replace"))
    return rc, out, list(xs)[:4], list(ys)[:4]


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

    # reference decode + crops (pad the quad by 15% for quiet zone)
    refs = []
    for f in files:
        img = cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE)
        rc, pl, xs, ys = decode(dll, h, img)
        if rc == 0 and pl and None not in xs:
            x0, x1 = int(min(xs)), int(max(xs))
            y0, y1 = int(min(ys)), int(max(ys))
            pad = int(0.15 * max(x1 - x0, y1 - y0))
            crop = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
            if crop.size:
                refs.append((f, np.ascontiguousarray(crop), pl[0]))
    print(f"reference crops: {len(refs)}")

    # classify easy/hard: FAST decodes the crop standalone = easy
    easy, hard = [], []
    for item in refs:
        rc, pl, _, _ = decode(dll, h, item[1], 1 << 3)
        (easy if (rc == 0 and item[2] in pl) else hard).append(item)
    print(f"easy={len(easy)} hard={len(hard)}")

    rng = random.Random(11)
    pairs = [(rng.choice(easy), rng.choice(easy)) for _ in range(15)] + \
            [(rng.choice(easy), rng.choice(hard)) for _ in range(15)] + \
            [(rng.choice(hard), rng.choice(hard)) for _ in range(15)]

    modes = {"default": 0, "adaptive3": FLAG_ADAPTIVE3}
    res = {m: {"both": 0, "one": 0, "zero": 0, "n": 0} for m in modes}
    for (fa, ia, pa), (fb, ib, pb) in pairs:
        cw, ch = CANVAS
        canvas = np.full((ch, cw), 128, np.uint8)
        h1, w1 = ia.shape[:2]
        h2, w2 = ib.shape[:2]
        canvas[60:60 + h1, 60:60 + w1] = ia
        canvas[ch - 60 - h2:ch - 60, cw - 60 - w2:cw - 60] = ib
        for mname, flags in modes.items():
            rc, pl, _, _ = decode(dll, h, canvas, flags)
            got = sum(1 for p in (pa, pb) if p in pl)
            res[mname]["n"] += 1
            res[mname]["both" if got == 2 else ("one" if got == 1 else "zero")] += 1

    print(f"\npairs=45 (15 easy+easy, 15 easy+hard, 15 hard+hard), max_results=4")
    for mname in modes:
        r = res[mname]
        print(f"{mname:10s} both={r['both']:2d}/{r['n']}  one={r['one']:2d}  zero={r['zero']:2d}")


if __name__ == "__main__":
    main()
