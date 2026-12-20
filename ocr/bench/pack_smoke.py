"""Release-pack smoke test: validate a make_release.ps1 output exactly as a
customer would use it - packed DLL + packed model dir, no dev-tree paths.

    python pack_smoke.py <shm-cpu pack dir> <ocr model pkg name> \\
        <sample gray img> <sample DM img dir>

Checks: DLL loads, code2d decode works (default + ADAPTIVE3), the OCR model
package loads from models\\<name>, and shm_ocr_read returns a line.
"""
import ctypes
import os
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32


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


def main():
    pack = os.path.abspath(sys.argv[1])
    pkg_name = sys.argv[2]
    img_ocr = sys.argv[3]
    dm_root = sys.argv[4]
    os.add_dll_directory(pack)
    dll = ctypes.WinDLL(os.path.join(pack, "shm.dll"))
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_runtime_load_model.argtypes = [H, I, ctypes.c_char_p]
    dll.shm_code_decode.argtypes = [
        H, ctypes.c_char_p, I, I, I, I, I, I, I, I, I,
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p, ctypes.POINTER(I),
    ]
    dll.shm_ocr_read.argtypes = [H, ctypes.c_char_p, I, I, I, ctypes.POINTER(OcrResult)]
    h = dll.shm_create()

    dm_img = None
    for f in sorted(os.listdir(dm_root)):
        if f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg")):
            dm_img = cv2.imread(os.path.join(dm_root, f), cv2.IMREAD_GRAYSCALE)
            if dm_img is not None:
                break
    assert dm_img is not None, "no readable DM sample"
    n = I(0)
    txt = ctypes.create_string_buffer(4 * 512)
    xs = (ctypes.c_double * 16)()
    ys = (ctypes.c_double * 16)()
    info = (CodeInfo * 4)()
    for flags, name in ((0, "default"), (1 << 7, "ADAPTIVE3")):
        rc = dll.shm_code_decode(h, np.ascontiguousarray(dm_img).tobytes(),
                                 dm_img.shape[1], dm_img.shape[0], dm_img.strides[0],
                                 flags, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(n))
        assert rc == 0 and n.value >= 1, f"code2d {name} failed rc={rc}"
        print(f"code2d {name}: '{ctypes.string_at(txt).decode(errors='replace')}' OK")

    rc = dll.shm_runtime_load_model(h, 2, os.path.join(pack, "models", pkg_name).encode())
    assert rc == 0, f"load_model rc={rc}: {dll.shm_last_error().decode()}"
    gi = np.ascontiguousarray(cv2.imread(img_ocr, cv2.IMREAD_GRAYSCALE))
    r = OcrResult()
    rc = dll.shm_ocr_read(h, gi.tobytes(), gi.shape[1], gi.shape[0], gi.strides[0], ctypes.byref(r))
    assert rc == 0, f"shm_ocr_read rc={rc}"
    print(f"ocr read: {r.line_count} line(s), "
          f"first={r.lines[0].text.decode(errors='replace')!r} conf={r.lines[0].conf:.2f}")
    print("PACK SMOKE OK")


if __name__ == "__main__":
    main()
