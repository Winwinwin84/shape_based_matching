"""B15: A/B report — text-mode OCV (shm_ocr_verify) vs embedding-mode OCV
(shm_ocr_ocv_train/verify) through the real shm.dll C API via ctypes.

Three test legs per mode:
  PASS    correct part, mild imaging variation (small rotation)
  FAIL    wrong part (verify image i against another image's text)
  REJECT  unreadable image (heavy downscale + blur)

Usage (from the repo root, with OpenCV DLLs on PATH):
    python ocr/bench/ocv_ab_b15.py <shm.dll> <ocr_package_dir> <eval_dir> [count]

Prints a per-mode confusion table (expected vs returned state) + latency.
"""
import ctypes
import sys
import time

import cv2
import numpy as np

PASS, FAIL, REJECT = 0, 1, 2
STATE = {0: "PASS", 1: "FAIL", 2: "REJECT"}


class VerifyResult(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_int32),
        ("score", ctypes.c_float),
        ("length", ctypes.c_int32),
        ("mismatch_count", ctypes.c_int32),
        ("first_mismatch", ctypes.c_int32),
        ("expected", ctypes.c_char * 512),
        ("actual", ctypes.c_char * 512),
    ]


def load_images(eval_dir, count):
    import json

    anns = []
    with open(eval_dir + "/annotations.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= count:
                break
            anns.append(json.loads(line))
    out = []
    for i, a in enumerate(anns):
        img = cv2.imread(f"{eval_dir}/images/img_{i:05d}.png", cv2.IMREAD_GRAYSCALE)
        if img is not None and a["lines"]:
            out.append((img, [l["text"] for l in a["lines"]]))
    return out


def main():
    dll_path, pkg, eval_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 60

    dll = ctypes.WinDLL(dll_path)
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    H = ctypes.c_void_p
    B = ctypes.c_char_p
    F = ctypes.c_float
    U8 = ctypes.c_char_p  # bytes auto-marshal; buffer is read-only
    VR = ctypes.POINTER(VerifyResult)
    dll.shm_runtime_load_model.argtypes = [H, ctypes.c_int32, ctypes.c_char_p]
    dll.shm_ocr_verify.argtypes = [H, U8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                   B, ctypes.c_uint32, F, F, VR]
    dll.shm_ocr_ocv_train.argtypes = [H, U8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, B]
    dll.shm_ocr_ocv_verify.argtypes = [H, U8, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       B, F, F, VR]

    h = dll.shm_create()
    rc = dll.shm_runtime_load_model(h, 2, pkg.encode())
    if rc != 0:
        sys.exit(f"load model failed rc={rc}: {ctypes.string_at(dll.shm_last_error()).decode()}")

    data = load_images(eval_dir, count)
    if len(data) < 4:
        sys.exit("need at least 4 eval images")

    def gray(img):
        return img.tobytes(), img.shape[1], img.shape[0], img.strides[0]

    def verify_text(img, pattern, flags=0):
        buf, w, hgt, step = gray(img)
        out = VerifyResult()
        t0 = time.perf_counter()
        rc = dll.shm_ocr_verify(h, buf, w, hgt, step, pattern.encode(), flags, 0.0, 0.0,
                                ctypes.byref(out))
        dt = (time.perf_counter() - t0) * 1000
        return rc, out, dt

    def verify_embed(img, text):
        buf, w, hgt, step = gray(img)
        out = VerifyResult()
        t0 = time.perf_counter()
        rc = dll.shm_ocr_ocv_verify(h, buf, w, hgt, step, text.encode(), 0.0, 0.0,
                                    ctypes.byref(out))
        dt = (time.perf_counter() - t0) * 1000
        return rc, out, dt

    # enroll embeddings from each image's first line
    has_embed = True
    for img, lines in data:
        buf, w, hgt, step = gray(img)
        rc = dll.shm_ocr_ocv_train(h, buf, w, hgt, step, lines[0].encode())
        if rc == -7:
            has_embed = False
            break
        if rc != 0:
            sys.exit(f"ocv_train rc={rc}")

    def mild(img):
        m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), 1.5, 1.0)
        return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderValue=128)

    def trashed(img):
        small = cv2.resize(img, None, fx=0.06, fy=0.06, interpolation=cv2.INTER_AREA)
        back = cv2.resize(small, (img.shape[1], img.shape[0]))
        return cv2.GaussianBlur(back, (15, 15), 0)

    n = len(data)
    for mode in (["text", "embed"] if has_embed else ["text"]):
        tab = {(e, a): 0 for e in "PFR" for a in "PFR"}
        lats = []
        for i, (img, lines) in enumerate(data):
            t = lines[0]
            wrong = data[(i + 1) % n][1][0]
            cases = [("P", mild(img), t), ("F", img, wrong), ("R", trashed(img), t)]
            for exp, im, txt in cases:
                if mode == "text":
                    rc, out, dt = verify_text(im, txt)
                else:
                    rc, out, dt = verify_embed(im, txt)
                if rc != 0:
                    print(f"  {mode} rc={rc} exp={exp} txt={txt!r}")
                    continue
                got = {0: "P", 1: "F", 2: "R"}[out.state]
                tab[(exp, got)] += 1
                lats.append(dt)
        lats.sort()
        tot = sum(tab.values())
        ok = sum(tab[k] for k in (("P", "P"), ("F", "F"), ("R", "R")))
        print(f"\n== {mode.upper()}-mode OCV ({n} images x 3 cases) ==")
        print("rows=expected, cols=returned   PASS FAIL REJECT")
        for e, en in (("P", "PASS"), ("F", "FAIL"), ("R", "REJECT")):
            print(f"  expect {en:<6}", f"{tab[(e,'P')]:>5} {tab[(e,'F')]:>5} {tab[(e,'R')]:>7}")
        print(f"  correct decisions: {ok}/{tot}  latency median={lats[len(lats)//2]:.1f} ms")


if __name__ == "__main__":
    main()
