"""L5 gap - ADAPTIVE3 first-pass-wins on SMALL multi-code frames.

E5 (dm_exp_e5_multi.py) used a 1280x800 canvas: that frame is pre3-eligible,
so ADAPTIVE3 was a no-op and the test could not show the gap. The gap needs a
sub-500 px frame (adaptive layer path) with two codes where the 1/3 layer
finds one but the other only decodes at full resolution.

Construction per frame:
  - easy code: real dot-matrix crop (the 1/3 box layer fuses its dots - E2)
  - layer-blind code: clean printed QR, small enough that 1/3 scale kills it
    but full-res read_hard decodes it (preconditions asserted per frame)

Counts payloads returned by default vs ADAPTIVE3, max_results=4.
If ADAPTIVE3 < default, first-pass-wins costs real codes and the merge
(layer + legacy union) is justified.

    python dm_exp_l5_merge.py <shm.dll> [image_root]

Needs: segno (pip install segno) - bench-only, generates the clean QR.
"""
import ctypes
import os
import random
import sys

import cv2
import numpy as np
import segno

H = ctypes.c_void_p
I = ctypes.c_int32
TEXT_STRIDE = 512
FLAG_ADAPTIVE3 = 1 << 7
CANVAS = 420  # sub-500 px: adaptive layer path, not pre3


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


def box3(img):
    return cv2.resize(img, (img.shape[1] // 3, img.shape[0] // 3), interpolation=cv2.INTER_AREA)


def make_qr_img(text, module_px):
    mat = np.array(segno.make(text, error="L").matrix, dtype=bool)
    mat = np.pad(mat, 2, constant_values=False)
    img = np.where(mat, 0, 255).astype(np.uint8)
    return cv2.resize(img, (img.shape[1] * module_px, img.shape[0] * module_px),
                      interpolation=cv2.INTER_NEAREST)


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

    # easy code: first real DM crop that decodes and survives 1/3 downscale
    easy = None
    for f in sorted(os.listdir(root)):
        if not f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")):
            continue
        img = cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE)
        rc, pl, xs, ys = decode(dll, h, img)
        if rc != 0 or not pl or None in xs:
            continue
        x0, x1 = int(min(xs)), int(max(xs))
        y0, y1 = int(min(ys)), int(max(ys))
        pad = int(0.15 * max(x1 - x0, y1 - y0))
        crop = np.ascontiguousarray(img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad])
        if not crop.size:
            continue
        rc3, pl3, _, _ = decode(dll, h, box3(crop))
        if pl[0] in pl3:  # layer-visible (proxy: decode the 1/3 image standalone)
            easy = (crop, pl[0])
            print(f"easy DM: {f} payload={pl[0]!r} crop={crop.shape}")
            break
    assert easy, "no layer-visible real DM crop found"

    # layer-blind QR: decodes full-res standalone, fails at 1/3.
    # Long payload -> high version (dense modules); small module px -> 1/3 kills it.
    qr_text = "L5MERGE-QR-42-SERIAL-2026-12-21-BATCH-000123-XYZ"
    qr = None
    for mod in (2, 3, 4):
        img = make_qr_img(qr_text, mod)
        rc, pl, _, _ = decode(dll, h, img)
        rc3, pl3, _, _ = decode(dll, h, box3(img))
        ok_full = qr_text in pl
        ok_3 = qr_text in pl3
        print(f"QR @{mod}px/module {img.shape}: full-res={ok_full} 1/3={ok_3}")
        if ok_full and not ok_3:
            qr = (img, qr_text)
            break
    assert qr, "no full-res-only QR size found"

    rng = random.Random(7)
    modes = {"default": 0, "adaptive3": FLAG_ADAPTIVE3}
    res = {m: {"both": 0, "one": 0, "zero": 0} for m in modes}
    n_frames = 20
    for i in range(n_frames):
        canvas = np.full((CANVAS, CANVAS), 128, np.uint8)
        (dm, pdm), (qimg, pq) = easy, qr
        # jitter positions (both orders: DM first / QR first)
        dx, dy = (20, 20) if i % 2 == 0 else (CANVAS - dm.shape[1] - 20, 20)
        qx, qy = (CANVAS - qimg.shape[1] - 20, CANVAS - qimg.shape[0] - 20) if i % 2 == 0 \
            else (20, CANVAS - qimg.shape[0] - 20)
        canvas[dy:dy + dm.shape[0], dx:dx + dm.shape[1]] = dm
        canvas[qy:qy + qimg.shape[0], qx:qx + qimg.shape[1]] = qimg
        for mname, flags in modes.items():
            rc, pl, _, _ = decode(dll, h, canvas, flags)
            got = sum(1 for p in (pdm, pq) if p in pl)
            res[mname]["both" if got == 2 else ("one" if got == 1 else "zero")] += 1

    print(f"\nframes={n_frames} (DM layer-visible + QR layer-blind), max_results=4")
    for mname in modes:
        r = res[mname]
        print(f"{mname:10s} both={r['both']:2d}/{n_frames}  one={r['one']:2d}  zero={r['zero']:2d}")
    gap = res["default"]["both"] - res["adaptive3"]["both"]
    print(f"GAP (default both - adaptive3 both) = {gap}")


if __name__ == "__main__":
    main()
