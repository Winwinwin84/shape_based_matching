"""Real-sample evaluation: OCR markings + DataMatrix decode through the real
shm.dll C API (ctypes), on customer image folders.

    python ocr/bench/real_eval.py ocr <shm.dll> <ocr_pkg_dir> [image_root]
    python ocr/bench/real_eval.py dm  <shm.dll> [code2d_pkg_dir] [image_root]

OCR leg: image_root contains one subfolder per product; the subfolder NAME is
the expected OCR text (may span multiple physical lines on the chip).
Per image we report:
  exact   - some returned line equals the target (upper, alnum-only compare)
  concat  - lines joined in reading order (alnum-only) equal the target
  contains- target appears as a substring of the joined lines
plus per-folder and overall latency (the shm call only, imread excluded).

DM leg: every image is decoded with shm_code_decode; default flags (try-harder,
rotate, invert, downscale on) and a FAST+DM-only variant for the speed point.
No ground-truth payload exists for these samples, so we report decode RATE,
inverted-symbol usage, payload list and latency.
"""
import ctypes
import json
import os
import re
import statistics
import sys

import cv2

TEXT_STRIDE = 512


class OcrLine(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char * 48),
        ("quad", ctypes.c_float * 8),
        ("conf", ctypes.c_float),
        ("reserved", ctypes.c_int32),
    ]


class OcrResult(ctypes.Structure):
    _fields_ = [
        ("line_count", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("lines", OcrLine * 16),
    ]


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


H = ctypes.c_void_p
I = ctypes.c_int32


def open_dll(dll_path):
    dll = ctypes.WinDLL(dll_path)
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_runtime_load_model.argtypes = [H, I, ctypes.c_char_p]
    dll.shm_ocr_read.argtypes = [H, ctypes.c_char_p, I, I, I, ctypes.POINTER(OcrResult)]
    try:
        dll.shm_code_decode.argtypes = [
            H, ctypes.c_char_p, I, I, I, I, I, I, I, I, I,
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(CodeInfo), ctypes.POINTER(I),
        ]
    except AttributeError:
        # OCR-only builds do not export the code2d entry point.
        pass
    return dll


def err(dll):
    return ctypes.string_at(dll.shm_last_error()).decode(errors="replace")


def alnum(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def perf(fn, *a):
    import time

    t0 = time.perf_counter()
    r = fn(*a)
    return r, (time.perf_counter() - t0) * 1000.0


def lat(ts):
    ts = sorted(ts)
    return f"median={statistics.median(ts):.1f}ms p95={ts[int(len(ts) * 0.95) - 1]:.1f}ms" if ts else "n/a"


def run_ocr(dll, pkg, root):
    h = dll.shm_create()
    if dll.shm_runtime_load_model(h, 2, pkg.encode()) != 0:
        sys.exit(f"load ocr package failed: {err(dll)}")

    import time

    tot = {"n": 0, "exact": 0, "concat": 0, "contains": 0}
    lats = []
    raw = []  # per-run raw evidence (reviewer rule: never report without raw dump)
    for folder in sorted(os.listdir(root)):
        if folder.startswith("_"):
            continue  # tool output folders (e.g. _OCV evidence pack) are not products
        d = os.path.join(root, folder)
        if not os.path.isdir(d):
            continue
        gt = alnum(folder)
        n = ex = cc = ct = 0
        fl = []
        for f in sorted(os.listdir(d)):
            fp = os.path.join(d, f)
            if not os.path.isfile(fp) or not f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue  # sidecar json / Line subfolders / desktop.ini are not images
            img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  UNREADABLE {folder}/{f}")
                continue
            out = OcrResult()
            t0 = time.perf_counter()
            rc = dll.shm_ocr_read(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                                  ctypes.byref(out))
            ms = (time.perf_counter() - t0) * 1000.0
            lats.append(ms)
            if rc != 0:
                print(f"  rc={rc} {folder}/{f}: {err(dll)}")
                continue
            lines = [out.lines[i].text.decode(errors="replace") for i in range(out.line_count)]
            joined = alnum("".join(lines))
            e = gt in [alnum(t) for t in lines]
            c = joined == gt
            k = gt in joined
            ex += e
            cc += c
            ct += k
            n += 1
            fl.append((f, lines, e, c, k))
            raw.append({"folder": folder, "file": f, "gt": gt, "lines": lines,
                        "exact": e, "concat": c, "contains": k, "ms": round(ms, 1)})
        print(f"\n[{folder}] n={n} exact={ex} concat={cc} contains={ct}")
        for f, lines, e, c, k in fl:
            mark = "OK " if (e or c or k) else "MISS"
            print(f"  {mark} {f[:44]:<44} {lines}")
        tot["n"] += n
        tot["exact"] += ex
        tot["concat"] += cc
        tot["contains"] += ct
    print(f"\nOCR overall: {tot['n']} imgs exact={tot['exact']} concat={tot['concat']} "
          f"contains={tot['contains']}  latency {lat(lats)}")
    out_json = os.path.join(os.environ.get("TEMP", "."), "real_eval_ocr_raw.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump({"dll": sys.argv[2] if len(sys.argv) > 2 else "", "pkg": pkg, "root": root,
                   "overall": tot, "latency": lat(lats), "raw": raw}, fj,
                  ensure_ascii=False, indent=1)
    print(f"raw json: {out_json}")


FLAG_FAST = 1 << 3
FLAG_AI = 1 << 5
DM_FILTER = 1 << 1  # format mask bit for DataMatrix
DM_SHIFT = 8


def decode_once(dll, h, img, flags):
    out_n = I(0)
    txt = ctypes.create_string_buffer(4 * TEXT_STRIDE)
    xs = (ctypes.c_double * 16)()
    ys = (ctypes.c_double * 16)()
    info = (CodeInfo * 4)()
    rc = dll.shm_code_decode(h, img.tobytes(), img.shape[1], img.shape[0], img.strides[0],
                             flags, 0, 0, 0, 0, 4, txt, xs, ys, info, ctypes.byref(out_n))
    res = []
    if rc == 0:
        base = ctypes.cast(txt, ctypes.c_void_p).value
        for i in range(out_n.value):
            payload = ctypes.string_at(base + i * TEXT_STRIDE).decode(errors="replace")
            res.append((payload, info[i].format, info[i].flags))
    return rc, res


def run_dm(dll, pkg, root):
    h = dll.shm_create()
    if pkg:
        if dll.shm_runtime_load_model(h, 1, pkg.encode()) != 0:
            sys.exit(f"load code2d package failed: {err(dll)}")
    files = [f for f in sorted(os.listdir(root))
             if f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"))]
    import time

    stats = {"def": [0, 0, 0], "fast": [0, 0, 0], "ai": [0, 0, 0]}  # ok, inverted, total
    lats = {"def": [], "fast": [], "ai": []}
    payloads = []
    misses = []
    passes = [("def", 0), ("fast", FLAG_FAST | (DM_FILTER << DM_SHIFT))]
    if pkg:
        passes.append(("ai", FLAG_AI))
    for f in files:
        img = cv2.imread(os.path.join(root, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  UNREADABLE {f}")
            continue
        for key, flags in passes:
            t0 = time.perf_counter()
            rc, res = decode_once(dll, h, img, flags)
            lats[key].append((time.perf_counter() - t0) * 1000.0)
            if rc != 0:
                print(f"  rc={rc} {f}: {err(dll)}")
                continue
            stats[key][2] += 1
            if res:
                stats[key][0] += 1
                payloads.append((key, f, res))
                if any(r[2] & 1 for r in res):
                    stats[key][1] += 1
            else:
                misses.append((key, f))
    for key in ("def", "fast", "ai"):
        ok, inv, tot = stats[key]
        if tot:
            print(f"\nDM flags={key}: decoded {ok}/{tot} (inverted used {inv})  {lat(lats[key])}")
    # payload consistency between the two passes
    pd = {f: r for k, f, r in payloads if k == "def"}
    pf = {f: r for k, f, r in payloads if k == "fast"}
    disagree = [f for f in pd if f in pf and [p[0] for p in pd[f]] != [p[0] for p in pf[f]]]
    print(f"payload disagreements def-vs-fast: {len(disagree)} {disagree[:5]}")
    print("\npayloads (default flags):")
    for k, f, res in payloads:
        if k == "def":
            print(f"  {f[:52]:<52} {[p[0] for p in res]}")
    if misses:
        print("\nmisses:")
        for k, f in misses:
            print(f"  [{k}] {f}")


if __name__ == "__main__":
    leg = sys.argv[1]
    dll = open_dll(sys.argv[2])
    if leg == "ocr":
        run_ocr(dll, sys.argv[3], sys.argv[4] if len(sys.argv) > 4
                else r"D:\OpenCode\Projects\BitmapAI\Image\OCR")
    elif leg == "dm":
        run_dm(dll, sys.argv[3] if sys.argv[3] else None, sys.argv[4] if len(sys.argv) > 4
               else r"D:\OpenCode\Projects\BitmapAI\Image\Datamatrix")
    else:
        sys.exit("leg must be ocr|dm")
