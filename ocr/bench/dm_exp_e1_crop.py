"""E1 - ROI / crop invariance experiment (DM review L2 test).

Question (review 10_ANALYSIS.md L2): pre3 eligibility is keyed on zxing's
500 px pyramid rule, not on code size. A caller that passes a TIGHT ROI
around the code (the natural LabVIEW integration) may fall to the legacy
path and decode WORSE and/or SLOWER than the full frame.

Method (review 40_VALIDATION_PROTOCOL.md E1):
  1. decode every image full-frame (default flags) -> reference payload + quad
  2. for each reference: crop the quad bbox expanded by margin {5,10,25,50,100}%
     of code size, pass the crop as a standalone image (this is what a fixed
     ROI looks like to the DLL), run default and FAST.
  3. also embed the 10% crop into a 1920x1080 canvas at the same scale
     (large frame, small code - the opposite corner of the design space).
  4. hit = payload equals the full-frame reference. 3 runs, 1 warm-up discarded.

    python dm_exp_e1_crop.py <shm.dll> [image_root]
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
FLAG_ADAPTIVE3 = 1 << 7
DM_FILTER = 1 << 1
DM_SHIFT = 8
MARGINS = (5, 10, 25, 50, 100)


class CodeInfo(ctypes.Structure):
    _fields_ = [
        ("format", I), ("orientation", I), ("flags", ctypes.c_uint32),
        ("sequence_index", I), ("sequence_size", I), ("reserved", I),
        ("ec_level", ctypes.c_char * 8), ("version", ctypes.c_char * 8),
        ("symbology_identifier", ctypes.c_char * 8),
        ("content_type", ctypes.c_char * 16), ("sequence_id", ctypes.c_char * 64),
    ]


def decode(dll, h, img, flags, max_results=4):
    img = np.ascontiguousarray(img)
    out_n = I(0)
    txt = ctypes.create_string_buffer(4 * TEXT_STRIDE)
    xs = (ctypes.c_double * 16)()
    ys = (ctypes.c_double * 16)()
    info = (CodeInfo * 4)()
    t0 = time.perf_counter()
    rc = dll.shm_code_decode(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                             flags, 0, 0, 0, 0, max_results, txt, xs, ys, info,
                             ctypes.byref(out_n))
    ms = (time.perf_counter() - t0) * 1000.0
    payloads = []
    if rc == 0:
        base = ctypes.cast(txt, ctypes.c_void_p).value
        for i in range(out_n.value):
            payloads.append(ctypes.string_at(base + i * TEXT_STRIDE).decode(errors="replace"))
    return rc, payloads, (list(xs), list(ys)), ms


def quad_bbox(xs, ys):
    x0, x1 = min(xs[:4]), max(xs[:4])
    y0, y1 = min(ys[:4]), max(ys[:4])
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def crop_margin(img, bbox, pct):
    x0, y0, x1, y1 = bbox
    mx = max(2, int(round((x1 - x0) * pct / 100.0)))
    my = max(2, int(round((y1 - y0) * pct / 100.0)))
    h, w = img.shape[:2]
    return img[max(0, y0 - my):min(h, y1 + my), max(0, x0 - mx):min(w, x1 + mx)]


def canvas_embed(img, size=(1920, 1080)):
    cw, ch = size
    out = np.full((ch, cw), int(np.median(img)), np.uint8)
    h, w = img.shape[:2]
    if h > ch or w > cw:
        return img
    oy, ox = (ch - h) // 2, (cw - w) // 2
    out[oy:oy + h, ox:ox + w] = img
    return out


def stats(v):
    v = sorted(v)
    return f"med={v[len(v)//2]:6.2f} p95={v[int(len(v)*0.95)-1]:7.2f} max={v[-1]:8.2f}"


def main():
    # Python 3.8+ safe DLL loading ignores PATH for a full-path DLL's deps;
    # register the DLL's own dir + the OpenCV/ORT dep dirs explicitly.
    dll_path = os.path.abspath(sys.argv[1])
    for d in (os.path.dirname(dll_path),
              r"D:\OpenCode\deps\opencv\build\x64\vc16\bin",
              r"D:\OpenCode\deps\onnxruntime\lib"):
        if os.path.isdir(d):
            os.add_dll_directory(d)
    dll = ctypes.WinDLL(dll_path)
    root = sys.argv[2] if len(sys.argv) > 2 else r"D:\OpenCode\Projects\BitmapAI\Image\Datamatrix"
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_code_decode.argtypes = [
        H, ctypes.c_char_p, I, I, I, I, I, I, I, I, I,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CodeInfo), ctypes.POINTER(I),
    ]
    h = dll.shm_create()
    files = sorted(f for f in os.listdir(root) if f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")))
    # (flags, max_results).  adaptive3_mr1 = single-code station contract:
    # the layer satisfying max_results=1 keeps the pure fast path (no merge).
    modes = {"default": (0, 4), "fastDM": (FLAG_FAST | (DM_FILTER << DM_SHIFT), 4),
             "adaptive3": (FLAG_ADAPTIVE3, 4), "ad3_mr1": (FLAG_ADAPTIVE3, 1)}

    # reference pass
    refs = []
    for f in files:
        img = np.ascontiguousarray(cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE))
        rc, pl, quad, ms = decode(dll, h, img, 0)
        if rc == 0 and pl:
            refs.append((f, img, pl[0], quad_bbox(quad[0], quad[1])))
    print(f"reference: {len(refs)}/{len(files)} decode full-frame (default flags)")

    variants = [(f"m{m}", lambda im, bb, m=m: crop_margin(im, bb, m)) for m in MARGINS]
    variants.append(("canvas1920", lambda im, bb: canvas_embed(crop_margin(im, bb, 10))))

    # warm-up (discarded)
    f0, im0, _, bb0 = refs[0]
    for mode, (flags, mr) in modes.items():
        decode(dll, h, crop_margin(im0, bb0, 10), flags, mr)

    runs = 3
    res = {(v, m): {"hit": 0, "n": 0, "ms": [], "miss": []} for v, _ in variants for m in modes}
    for run in range(runs):
        for f, img, ref, bb in refs:
            for vname, fn in variants:
                sub = np.ascontiguousarray(fn(img, bb))
                for mname, (flags, mr) in modes.items():
                    rc, pl, _, ms = decode(dll, h, sub, flags, mr)
                    d = res[(vname, mname)]
                    d["n"] += 1
                    d["ms"].append(ms)
                    if rc == 0 and ref in pl:
                        d["hit"] += 1
                    elif run == runs - 1:
                        d["miss"].append(f[:28])

    print(f"\n{'variant':11s} {'size':>10s} {'mode':8s} {'hits':>8s} {'ms (pooled 3 runs)'}")
    for vname, fn in variants:
        sizes = [np.ascontiguousarray(fn(im, bb)).shape for _, im, _, bb in refs]
        w = int(np.median([s[1] for s in sizes]))
        hh = int(np.median([s[0] for s in sizes]))
        for mname in modes:
            d = res[(vname, mname)]
            print(f"{vname:11s} {w:5d}x{hh:4d} {mname:8s} {d['hit']:4d}/{d['n']:4d} {stats(d['ms'])}"
                  + (f"  miss(last run): {d['miss'][:4]}" if d["miss"] else ""))
    full = []
    for f, img, ref, bb in refs:
        rc, pl, _, ms = decode(dll, h, img, 0)
        full.append(ms)
    print(f"{'fullframe':11s} {'':10s} {'default':8s} {'':8s} {stats(full)}")


if __name__ == "__main__":
    main()
