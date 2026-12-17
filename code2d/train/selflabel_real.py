"""Self-label real DataMatrix samples for code2d detector fine-tuning (A11+).

Decodes every image through the built shm.dll (classical + rescue chain);
every successful decode is ECC-validated ground truth, so its returned quad
is a free detector annotation.  Output is the shm_code_data manifest format
consumed by code2d/train/train.py:

    out/annotations.tsv   image \t payload \t class \t condition \t variant \t x0 y0 ... x3 y3 \t classical_read
    out/images/*.png

Usage (with OpenCV + onnxruntime DLLs on PATH):
    python selflabel_real.py <shm.dll> <image_dir> <out_dir>
"""
import ctypes
import os
import shutil
import sys

import cv2

TEXT_STRIDE = 512


class CodeInfo(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_int32),
        ("orientation", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("sequence_index", ctypes.c_int32),
        ("sequence_size", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("ec_level", ctypes.c_char * 8),
        ("version", ctypes.c_char * 8),
        ("symbology_identifier", ctypes.c_char * 8),
        ("content_type", ctypes.c_char * 16),
        ("sequence_id", ctypes.c_char * 64),
    ]


def open_dll(path):
    dll = ctypes.WinDLL(path)
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    H, I = ctypes.c_void_p, ctypes.c_int32
    dll.shm_code_decode.argtypes = [
        H, ctypes.c_char_p, I, I, I, I, I, I, I, I, I,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CodeInfo), ctypes.POINTER(I),
    ]
    return dll


def decode(dll, h, img):
    n = ctypes.c_int32(0)
    txt = ctypes.create_string_buffer(4 * TEXT_STRIDE)
    xs = (ctypes.c_double * 16)()
    ys = (ctypes.c_double * 16)()
    info = (CodeInfo * 4)()
    rc = dll.shm_code_decode(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                             0, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(n))
    if rc != 0:
        raise RuntimeError(f"shm_code_decode rc={rc}: "
                           f"{ctypes.string_at(dll.shm_last_error()).decode(errors='replace')}")
    out = []
    for i in range(n.value):
        base = ctypes.cast(txt, ctypes.c_void_p).value
        payload = ctypes.string_at(base + i * TEXT_STRIDE).decode(errors="replace")
        quad = [xs[i * 4 + k] for k in range(4)] + [ys[i * 4 + k] for k in range(4)]
        out.append((payload, quad))
    return out


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    dll_path, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    dll, h = open_dll(dll_path), None
    h = dll.shm_create()
    rows, skipped = [], 0
    for f in sorted(os.listdir(src)):
        if not f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")):
            continue
        img = cv2.imread(os.path.join(src, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        try:
            res = decode(dll, h, img)
        except RuntimeError as e:
            print("ERR", f, e)
            continue
        if not res:
            skipped += 1
            continue
        name = os.path.splitext(f)[0].replace(" ", "_") + ".png"
        cv2.imwrite(os.path.join(out, "images", name), img)
        for payload, quad in res:
            q = "\t".join(f"{v:.1f}" for v in quad)
            rows.append(f"images/{name}\t{payload}\treal\tdm_real\treal\t{q}\t1")
        if len(res) > 1:
            print("NOTE multi-code:", f, len(res))
    with open(os.path.join(out, "annotations.tsv"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(rows) + "\n")
    print(f"labeled {len(rows)} codes, {skipped} images without a decode (skipped)")


if __name__ == "__main__":
    main()
