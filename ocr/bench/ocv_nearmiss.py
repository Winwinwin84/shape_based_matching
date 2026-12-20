"""Near-miss negative harness (reviewer task P0.1).

The existing ocv_real_neg.py only tests cross-product negatives (an AZI part
checked against ASI019890): every character differs, so the mean-position score
is naturally low and the "0/247 false-PASS" claim is easy. The REAL wrong-lot
threat is a marking that differs from the expected string by ONE character.

For every labeled line (the true marking present in the image) we generate
mutations that differ by a single edit and verify each against the SAME image.
The marking is the true string, so the correct verdict for every mutation is
NOT PASS. A PASS is a false-PASS on a wrong-lot code.

Mutation families:
  sub_num   digit -> another digit at one position (wrong-lot digit)
  sub_alpha letter -> another letter at one position
  sub_conf  the observed dot-matrix confusions 0/8/9, 1/7, 5/6 (not in the
            CONFUSABLE policy list, so the engine must NOT pass them)
  trans     adjacent transposition (e.g. 019890 -> 019809)
  del       single deletion
  ins       single digit/letter insertion

Mutations that equal the true string under the CONFUSABLE policy (0<->O, 1<->I,
5<->S, 8<->B) are skipped when the confusable flag is set: those are policy
PASSes, not errors.

    python ocv_nearmiss.py <shm.dll> <pkg> <flags> <pass> <reject>
"""
import ctypes
import json
import os
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
ROOT = os.environ.get("DET_REAL_DIR",
                      r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\det_real")
STATE = {0: "PASS", 1: "FAIL", 2: "REJECT"}
CONFUSABLE = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8"}
# observed dot-matrix confusions NOT covered by the CONFUSABLE policy
CONF_SETS = [("0", "8", "9"), ("8", "0", "9"), ("9", "0", "8"),
             ("1", "7"), ("7", "1"), ("5", "6"), ("6", "5")]
DIGITS = "0123456789"
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class VerifyResult(ctypes.Structure):
    _fields_ = [
        ("state", I), ("score", ctypes.c_float), ("length", I),
        ("mismatch_count", I), ("first_mismatch", I),
        ("expected", ctypes.c_char * 512), ("actual", ctypes.c_char * 512),
    ]


def mutations(true, confusable_on):
    """yield (family, mutated) strings one edit from `true`, != true (and != it
    under the confusable policy when that flag is on)."""
    def ok(m):
        if m == true:
            return False
        if confusable_on and len(m) == len(true) and \
           all(a == b or CONFUSABLE.get(a) == b for a, b in zip(m, true)):
            return False  # equals true under the confusable policy -> policy PASS
        return True

    n = len(true)
    for i, ch in enumerate(true):
        if ch.isdigit():
            for d in DIGITS:
                if d != ch:
                    m = true[:i] + d + true[i + 1:]
                    if ok(m):
                        yield ("sub_num", m)
        if ch.isalpha():
            for a in ALPHA:
                if a != ch:
                    m = true[:i] + a + true[i + 1:]
                    if ok(m):
                        yield ("sub_alpha", m)
        for grp in CONF_SETS:
            if ch in grp:
                for d in grp:
                    if d != ch and (ch.isalnum() and d.isalnum()):
                        m = true[:i] + d + true[i + 1:]
                        if ok(m):
                            yield ("sub_conf", m)
    for i in range(n - 1):
        if true[i] != true[i + 1]:
            m = true[:i] + true[i + 1] + true[i] + true[i + 2:]
            if ok(m):
                yield ("trans", m)
    for i in range(n):
        if n > 1:
            yield ("del", true[:i] + true[i + 1:])
    for i in range(n + 1):
        for d in DIGITS:
            yield ("ins", true[:i] + d + true[i:])


def main():
    dll = ctypes.WinDLL(sys.argv[1])
    pkg = sys.argv[2]
    flags = int(sys.argv[3], 0)
    pass_t = float(sys.argv[4])
    reject_t = float(sys.argv[5])
    confusable_on = bool(flags & 0x2)
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_runtime_load_model.argtypes = [H, I, ctypes.c_char_p]
    dll.shm_ocr_verify.argtypes = [
        H, ctypes.c_char_p, I, I, I, ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float, ctypes.POINTER(VerifyResult),
    ]
    h = dll.shm_create()
    if dll.shm_runtime_load_model(h, 2, pkg.encode()) != 0:
        raise RuntimeError(ctypes.string_at(dll.shm_last_error()).decode())

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "annotations.jsonl"), encoding="utf-8")]
    # cache each image once
    imgs = {}
    for r in rows:
        if r["file"] not in imgs:
            im = np.ascontiguousarray(cv2.imread(os.path.join(ROOT, r["file"]), cv2.IMREAD_GRAYSCALE))
            imgs[r["file"]] = im

    def verify(im, text):
        out = VerifyResult()
        rc = dll.shm_ocr_verify(h, im.ctypes.data_as(ctypes.c_char_p),
                                im.shape[1], im.shape[0], im.strides[0],
                                text.encode(), flags, pass_t, reject_t, ctypes.byref(out))
        return (rc, out.state, out.score, out.actual.decode(errors="replace"))

    # per-family tallies
    fam = {}
    false_pass = total = 0
    worst = []
    rows_out = []
    # mechanism split: misread = engine's own reading equals the mutated string
    # (recognizer error, fast path); dilution = expected string forced through
    # the strip's logits (mean/subsequence embedding in constrained decode).
    mech = {"misread": 0, "dilution": 0, "other": 0}
    seen = set()
    for r in rows:
        im = imgs[r["file"]]
        for ln in r["lines"]:
            true = ln["text"]
            for famname, mut in mutations(true, confusable_on):
                key = (r["file"], true, mut)
                if key in seen:
                    continue
                seen.add(key)
                rc, state, score, actual = verify(im, mut)
                total += 1
                d = fam.setdefault(famname, [0, 0, 0.0])  # [false_pass, total, worst]
                d[1] += 1
                rec = {"file": os.path.basename(r["file"]), "true": true, "mutated": mut,
                       "family": famname, "state": STATE.get(state, state),
                       "score": round(score, 1), "actual": actual}
                rows_out.append(rec)
                if rc == 0 and state == 0:
                    false_pass += 1
                    d[0] += 1
                    d[2] = max(d[2], score)
                    mech["misread" if actual == mut else
                         ("dilution" if actual == true else "other")] += 1
                    worst.append((famname, os.path.basename(r["file"])[:28], true, mut,
                                  round(score), actual))
                else:
                    d[2] = max(d[2], score)

    with open(os.path.join(os.environ.get("TEMP", "."), "ocv_nearmiss_raw.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows_out, f)

    print(f"NEAR-MISS NEG: flags={flags} pass={pass_t} reject={reject_t}")
    print(f"  false-PASS {false_pass}/{total}")
    print(f"  mechanism: misread={mech['misread']} dilution(actual==true)={mech['dilution']} "
          f"other={mech['other']}")
    print(f"  {'family':10s} {'falsePASS':>10s} {'total':>7s} {'worstScore':>11s}")
    for famname in ("sub_num", "sub_alpha", "sub_conf", "trans", "del", "ins"):
        if famname in fam:
            fp, tot, w = fam[famname]
            print(f"  {famname:10s} {fp:10d} {tot:7d} {w:11.1f}")
    worst.sort(key=lambda x: -x[4])
    print("  worst false-PASSes (family, img, true, mutated, score, actual):")
    for w in worst[:20]:
        print("   ", w)


if __name__ == "__main__":
    main()
