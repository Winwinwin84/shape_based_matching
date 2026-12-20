"""Payload parity between two shm.dll builds (e.g. pre-L5/L7 pack DLL vs
current merged build): identical payloads/counts/quads on every real DM image
under 4 flag sets, identical OCR lines and OCV verdicts on every real image.

Windows loads modules by base name, so the two DLLs cannot coexist in one
process: run one dump per DLL, then compare.

    python parity_old_new.py dump    <shm.dll> <out.json>
    python parity_old_new.py compare <a.json> <b.json>
"""
import ctypes
import json
import os
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
TEXT_STRIDE = 512
FLAG_FAST = 1 << 3
FLAG_ADAPTIVE3 = 1 << 7
DM_FILTER, DM_SHIFT = 1 << 1, 8
DM_ROOT = r"D:\OpenCode\Projects\BitmapAI\Image\Datamatrix"
OCR_ROOT = r"D:\OpenCode\Projects\BitmapAI\Image\OCR"
PKG = r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\pkg_mix3"


class CodeInfo(ctypes.Structure):
    _fields_ = [
        ("format", I), ("orientation", I), ("flags", ctypes.c_uint32),
        ("sequence_index", I), ("sequence_size", I), ("reserved", I),
        ("ec_level", ctypes.c_char * 8), ("version", ctypes.c_char * 8),
        ("symbology_identifier", ctypes.c_char * 8),
        ("content_type", ctypes.c_char * 16), ("sequence_id", ctypes.c_char * 64),
    ]


class OcrLine(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char * 48), ("quad", ctypes.c_float * 8),
                ("conf", ctypes.c_float), ("reserved", ctypes.c_int32)]


class OcrResult(ctypes.Structure):
    _fields_ = [("line_count", I), ("flags", I), ("lines", OcrLine * 16)]


class VerifyResult(ctypes.Structure):
    _fields_ = [("state", I), ("score", ctypes.c_float), ("length", I),
                ("mismatch_count", I), ("first_mismatch", I),
                ("expected", ctypes.c_char * 512), ("actual", ctypes.c_char * 512)]


def open_dll(path):
    for d in (os.path.dirname(os.path.abspath(path)),
              r"D:\OpenCode\deps\opencv\build\x64\vc16\bin",
              r"D:\OpenCode\deps\onnxruntime\lib"):
        if os.path.isdir(d):
            os.add_dll_directory(d)
    dll = ctypes.WinDLL(path)
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_runtime_load_model.argtypes = [H, I, ctypes.c_char_p]
    dll.shm_code_decode.argtypes = [
        H, ctypes.c_char_p, I, I, I, I, I, I, I, I, I,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CodeInfo), ctypes.POINTER(I),
    ]
    dll.shm_ocr_read.argtypes = [H, ctypes.c_char_p, I, I, I, ctypes.POINTER(OcrResult)]
    dll.shm_ocr_verify.argtypes = [
        H, ctypes.c_char_p, I, I, I, ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float, ctypes.POINTER(VerifyResult),
    ]
    return dll


def dm_decode(dll, h, img, flags):
    img = np.ascontiguousarray(img)
    n = I(0)
    txt = ctypes.create_string_buffer(4 * TEXT_STRIDE)
    xs = (ctypes.c_double * 16)()
    ys = (ctypes.c_double * 16)()
    info = (CodeInfo * 4)()
    rc = dll.shm_code_decode(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                             flags, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(n))
    out = []
    if rc == 0:
        base = ctypes.cast(txt, ctypes.c_void_p).value
        for i in range(n.value):
            out.append(ctypes.string_at(base + i * TEXT_STRIDE).decode(errors="replace"))
    return [rc, out, [round(v, 3) for v in xs[:4]], [round(v, 3) for v in ys[:4]]]


def dump(dll_path, out_path):
    dll = open_dll(dll_path)
    h = dll.shm_create()
    assert dll.shm_runtime_load_model(h, 2, PKG.encode()) == 0
    res = {"dll": os.path.abspath(dll_path)}

    res["dm"] = {}
    for f in sorted(os.listdir(DM_ROOT)):
        if not f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")):
            continue
        img = cv2.imread(os.path.join(DM_ROOT, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        res["dm"][f] = {
            "default": dm_decode(dll, h, img, 0),
            "fastDM": dm_decode(dll, h, img, FLAG_FAST | (DM_FILTER << DM_SHIFT)),
            "adaptive3": dm_decode(dll, h, img, FLAG_ADAPTIVE3),
            "ad3_fast": dm_decode(dll, h, img, FLAG_ADAPTIVE3 | FLAG_FAST),
        }

    res["ocr"] = {}
    for folder in sorted(os.listdir(OCR_ROOT)):
        d = os.path.join(OCR_ROOT, folder)
        if folder.startswith("_") or not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            img = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            g = np.ascontiguousarray(img)
            r = OcrResult()
            rc = dll.shm_ocr_read(h, g.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                                  ctypes.byref(r))
            entry = {"read": [rc, [[r.lines[i].text.decode(errors="replace"),
                                    round(r.lines[i].conf, 4)] for i in range(r.line_count)]]}
            for fname, flags in (("v0", 0), ("v2", 2)):
                v = VerifyResult()
                vrc = dll.shm_ocr_verify(h, g.tobytes(), img.shape[1], img.shape[0],
                                         img.strides[0], folder.encode(), flags,
                                         0.72, 0.6, ctypes.byref(v))
                entry[fname] = [vrc, v.state, round(v.score, 2)]
            res["ocr"][f"{folder}/{f}"] = entry

    with open(out_path, "w", encoding="utf-8") as fj:
        json.dump(res, fj, ensure_ascii=False)
    print(f"dumped {len(res['dm'])} DM + {len(res['ocr'])} OCR entries -> {out_path}")


def compare(a_path, b_path):
    a, b = json.load(open(a_path, encoding="utf-8")), json.load(open(b_path, encoding="utf-8"))
    diffs = 0
    for section in ("dm", "ocr"):
        keys = sorted(set(a[section]) | set(b[section]))
        for k in keys:
            if a[section].get(k) != b[section].get(k):
                diffs += 1
                print(f"{section} DIFF {k}:\n  old={a[section].get(k)}\n  new={b[section].get(k)}")
    print(f"DM entries={len(a['dm'])} OCR entries={len(a['ocr'])} diffs={diffs}")
    print("PARITY OK" if diffs == 0 else f"PARITY FAILED: {diffs} diffs")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3])
