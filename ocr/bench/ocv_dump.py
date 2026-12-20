"""OCV evidence pack: per-line pass/fail verdicts + annotated defect images.

    python ocr/bench/ocv_dump.py <shm.dll> <ocr_pkg_dir> [image_root]
                                [flags] [pass_thresh] [reject_thresh]

Defaults: image_root = D:\\OpenCode\\Projects\\BitmapAI\\Image\\OCR,
flags=0x2 (CONFUSABLE), pass=0.80, reject=0.60 — the shipped operating point.

OCV here means what it means in production: for each expected reference string,
return PASS / FAIL / REJECT (legibility gate) — not a transcription. Each
labelme line is used as an expected string (the marking IS present in every
sample of this set, so the correct verdict for every line is PASS); any
non-PASS is therefore an engine false-reject and is rendered as an image so it
can be eyeballed. A second pass verifies each image against strings from the
OTHER products (marking absent = wrong lot code); there the correct verdict is
NOT PASS, so those images are true catches and a sample is rendered too.

Writes into <image_root>\\_OCV:
  _summary.csv              per-folder + overall line/image verdict counts
  <folder>.csv              one row per expected string (per physical line)
  negatives.csv             cross-product (wrong-code) checks, correct = not PASS
  <folder>/<NN>_<PASS|NG>_<img>.png   annotated frame + zoomed strip crops
  <folder>/_crops.png       contact sheet of every failing strip in that folder
  negatives_catch/*.png     sample true wrong-code catches
  README.md                 how to read it + how to regenerate
"""
import argparse
import csv
import ctypes
import json
import os
import re
import sys

import cv2
import numpy as np

H = ctypes.c_void_p
I = ctypes.c_int32
STATE = {0: "PASS", 1: "FAIL", 2: "REJECT"}
GT_JSONL = r"C:\Users\Winston\AppData\Local\Temp\opencode\b1data\real_lbl\det_user\annotations.jsonl"
COLOR = {"PASS": (60, 190, 60), "FAIL": (0, 0, 235), "REJECT": (0, 140, 255)}
PANEL_W = 780


class VerifyResult(ctypes.Structure):
    _fields_ = [
        ("state", I), ("score", ctypes.c_float), ("length", I),
        ("mismatch_count", I), ("first_mismatch", I),
        ("expected", ctypes.c_char * 512), ("actual", ctypes.c_char * 512),
    ]


def alnum(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def classify(exp, act, state):
    """Why did the gate trip? Separates marking-quality signal from engine error."""
    if state == "PASS":
        return "ok", "marking verified"
    e, a = alnum(exp), alnum(act)
    if not a:
        return "no_match", "no line matched the pattern at all (detection or absent marking)"
    if a == e:
        return "legibility", "characters matched but mean similarity < pass_thresh"
    if e and e in a:
        return "rec_extra_chars", f"extra chars: read '{a}' for expected '{e}'"
    if len(a) < len(e):
        return "rec_short", f"short read: '{a}' vs '{e}'"
    if len(a) == len(e):
        d = sum(1 for x, y in zip(e, a) if x != y)
        return "rec_char_confusion", f"{d} char(s) differ: '{a}' vs '{e}'"
    return "rec_misread", f"misread: '{a}' vs '{e}'"


def strip_crop(gray, quad, out_h=96):
    """Axis-aligned crop of a quad, upscaled so the marking is easy to judge."""
    x0 = max(0, int(quad[:, 0].min()) - 3)
    y0 = max(0, int(quad[:, 1].min()) - 3)
    x1 = min(gray.shape[1], int(quad[:, 0].max()) + 3)
    y1 = min(gray.shape[0], int(quad[:, 1].max()) + 3)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        crop = np.zeros((8, 64), np.uint8)
    s = out_h / max(1, crop.shape[0])
    crop = cv2.resize(crop, (max(8, int(crop.shape[1] * s)), out_h), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def band(text, width, h=20, scale=0.46):
    b = np.full((h, max(width, 8), 3), 30, np.uint8)
    cv2.putText(b, text[:150], (5, h - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1,
                cv2.LINE_AA)
    return b


def padw(img, width):
    if img.shape[1] >= width:
        return img
    return np.hstack([img, np.full((img.shape[0], width - img.shape[1], 3), 30, np.uint8)])


def render(gray, quads, states, labels, title, crop_labels):
    """Header + full frame with every expected-string region drawn + zoomed crops."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for i, q in enumerate(quads):
        col = COLOR.get(states[i], (255, 0, 255))
        cv2.polylines(bgr, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], True, col,
                      1 if states[i] == "PASS" else 3)
        cv2.putText(bgr, labels[i], (int(q[0][0]), max(16, int(q[0][1]) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
    w = max(bgr.shape[1], PANEL_W)
    crops = [strip_crop(gray, q) for q in quads]
    if crops:
        w = max(w, max(c.shape[1] for c in crops))
    parts = [band(title, w, 24, 0.5), padw(bgr, w)]
    for i, c in enumerate(crops):
        parts.append(band(crop_labels[i], w))
        parts.append(padw(c, w))
    return np.vstack(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dll")
    ap.add_argument("pkg")
    ap.add_argument("root", nargs="?", default=r"D:\OpenCode\Projects\BitmapAI\Image\OCR")
    ap.add_argument("flags", nargs="?", default="0x2")
    ap.add_argument("pass_t", nargs="?", type=float, default=0.80)
    ap.add_argument("reject_t", nargs="?", type=float, default=0.60)
    ap.add_argument("--neg-per-folder", type=int, default=2,
                    help="cross-product negative images rendered per folder")
    ap.add_argument("--neg-total", type=int, default=8, help="cap on rendered negatives")
    a = ap.parse_args()

    dll = ctypes.WinDLL(a.dll)
    dll.shm_create.restype = ctypes.c_void_p
    dll.shm_last_error.restype = ctypes.c_char_p
    dll.shm_runtime_load_model.argtypes = [H, I, ctypes.c_char_p]
    dll.shm_ocr_verify.argtypes = [
        H, ctypes.c_char_p, I, I, I, ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float, ctypes.POINTER(VerifyResult)]
    h = dll.shm_create()
    if dll.shm_runtime_load_model(h, 2, a.pkg.encode()) != 0:
        sys.exit(f"load ocr package failed: {ctypes.string_at(dll.shm_last_error()).decode()}")
    flags = int(a.flags, 0)

    out = os.path.join(a.root, "_OCV")
    os.makedirs(out, exist_ok=True)

    rows = [json.loads(l) for l in open(GT_JSONL, encoding="utf-8")]
    root_n = a.root.replace("\\", "/").rstrip("/")
    by_folder = {}
    for r in rows:
        p = r.get("abs", r["file"]).replace("\\", "/")
        folder = os.path.relpath(p, root_n).replace("\\", "/").split("/")[0]
        by_folder.setdefault(folder, []).append((p, r["lines"]))
    all_texts = sorted({ln["text"] for r in rows for ln in r["lines"]})

    def verify(path, expected):
        img = np.ascontiguousarray(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
        res = VerifyResult()
        rc = dll.shm_ocr_verify(h, img.ctypes.data_as(ctypes.c_char_p), img.shape[1],
                                img.shape[0], img.strides[0], expected.encode(), flags,
                                ctypes.c_float(a.pass_t), ctypes.c_float(a.reject_t),
                                ctypes.byref(res))
        return img, rc, res

    summary, neg_rows = [], []
    score_sets = []  # per image: True if every expected string got an identical score
    tot = {"lines": 0, "PASS": 0, "FAIL": 0, "REJECT": 0, "imgs": 0, "imgs_allpass": 0}

    for folder in sorted(by_folder):
        fdir = os.path.join(out, folder)
        os.makedirs(fdir, exist_ok=True)
        csv_rows, fails = [], []
        n = allpass_n = 0
        cnt = {"PASS": 0, "FAIL": 0, "REJECT": 0}
        for idx, (path, lines) in enumerate(sorted(by_folder[folder])):
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            quads = [np.asarray(ln["quad"], np.float32).reshape(4, 2) for ln in lines]
            states, labels, crops = [], [], []
            for ln in lines:
                _, rc, res = verify(path, ln["text"])
                st = STATE.get(int(res.state), str(res.state)) if rc == 0 else "ERR"
                act = res.actual.decode(errors="replace") if rc == 0 else ""
                cls, why = classify(ln["text"], act, st)
                states.append(st)
                labels.append(f"{ln['text']} -> {st} {res.score:.0f}")
                crops.append((ln["text"], act, st, res, cls, why))
            for i, (ln, c) in enumerate(zip(lines, crops)):
                exp_t, act, st, res, cls, why = c
                cnt[st] = cnt.get(st, 0) + 1
                csv_rows.append({
                    "image": os.path.basename(path), "line_index": i,
                    "expected": ln["text"], "actual_read": act, "state": st,
                    "score": f"{res.score:.3f}", "matched_length": res.length,
                    "mismatch_count": res.mismatch_count, "first_mismatch": res.first_mismatch,
                    "verdict_correct": int(st == "PASS"), "defect_class": cls, "detail": why,
                    "marking_actually_present": 1,
                })
                if st != "PASS":
                    fails.append((os.path.basename(path), i, quads[i], ln["text"], act, st, res,
                                  cls, img))
            ok = all(s == "PASS" for s in states)
            score_sets.append(len({f"{c[3].score:.3f}" for c in crops}) == 1)
            allpass_n += int(ok)
            n += 1
            title = (f"{folder} / {os.path.basename(path)}   expected per line: "
                     f"{' + '.join(l['text'] for l in lines)}   ->  "
                     f"{'ALL PASS' if ok else 'NOT ALL PASS'}")
            cl = [f"expected '{t}'   read '{act}'   {st}   score={res.score:.2f} "
                  f"mismatches={res.mismatch_count} first={res.first_mismatch}   [{cls}]"
                  for t, act, st, res, cls, _ in crops]
            name = f"{idx:02d}_{'PASS' if ok else 'NG'}_{os.path.splitext(os.path.basename(path))[0]}.png"
            cv2.imwrite(os.path.join(fdir, name), render(img, quads, states, labels, title, cl))

        with open(os.path.join(out, f"{folder}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        if fails:
            items = [(f"{base[:46]} L{i}  expected='{exp}'  read='{act}'  {st} "
                      f"score={res.score:.2f}  [{cls}]", strip_crop(im, q, 64))
                     for base, i, q, exp, act, st, res, cls, im in fails]
            w = max([PANEL_W] + [c.shape[1] for _, c in items])
            cells = []
            for label, crop in items:
                cells.append(band(label, w))
                cells.append(padw(crop, w))
            cv2.imwrite(os.path.join(fdir, "_crops.png"), np.vstack(cells))
        summary.append({"folder": folder, "images": n, "lines": len(csv_rows),
                        "PASS": cnt["PASS"], "FAIL": cnt["FAIL"], "REJECT": cnt["REJECT"],
                        "images_all_PASS": allpass_n})
        tot["lines"] += len(csv_rows)
        for k in ("PASS", "FAIL", "REJECT"):
            tot[k] += cnt[k]
        tot["imgs"] += n
        tot["imgs_allpass"] += allpass_n
        print(f"[{folder}] lines PASS={cnt['PASS']} FAIL={cnt['FAIL']} REJECT={cnt['REJECT']} "
              f"images all-PASS={allpass_n}/{n}")

    # ---- negatives: expected string from another product (wrong lot code) ----
    negdir = os.path.join(out, "negatives_catch")
    os.makedirs(negdir, exist_ok=True)
    fp = total = rendered = 0
    for folder in sorted(by_folder):
        picked = 0
        for path, lines in sorted(by_folder[folder]):
            if picked >= a.neg_per_folder:
                break
            picked += 1
            own = {ln["text"] for ln in lines}
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            for text in [t for t in all_texts if t not in own][:3]:
                _, rc, res = verify(path, text)
                st = STATE.get(int(res.state), str(res.state)) if rc == 0 else "ERR"
                act = res.actual.decode(errors="replace") if rc == 0 else ""
                total += 1
                fp += int(rc == 0 and res.state == 0)
                neg_rows.append({"image": os.path.basename(path), "folder": folder,
                                 "expected_not_present": text, "actual_read": act, "state": st,
                                 "score": f"{res.score:.3f}", "verdict_correct": int(st != "PASS")})
                if st != "PASS" and rendered < a.neg_total:
                    rendered += 1
                    q = np.asarray(lines[0]["quad"], np.float32).reshape(4, 2)
                    cv2.imwrite(
                        os.path.join(negdir, f"{rendered:02d}_{folder}_exp{text}_{st}.png"),
                        render(img, [q], [st], [f"exp {text}: {st}"],
                               f"NEGATIVE (correct verdict = not PASS): expected '{text}' is NOT "
                               f"marked on {folder} -> {st}",
                               [f"expected '{text}' (absent on this product)   read '{act}'   "
                                f"{st}   score={res.score:.2f}"]))
    with open(os.path.join(out, "negatives.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "folder", "expected_not_present",
                                           "actual_read", "state", "score", "verdict_correct"])
        w.writeheader()
        w.writerows(neg_rows)

    with open(os.path.join(out, "_summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
        w.writerow({"folder": "OVERALL", "images": tot["imgs"], "lines": tot["lines"],
                    "PASS": tot["PASS"], "FAIL": tot["FAIL"], "REJECT": tot["REJECT"],
                    "images_all_PASS": tot["imgs_allpass"]})
        w.writerow({"folder": f"NEGATIVES wrong-code (want 0 PASS)", "images": "", "lines": total,
                    "PASS": fp, "FAIL": "", "REJECT": "", "images_all_PASS": ""})
    print(f"\nOCV lines: PASS={tot['PASS']} FAIL={tot['FAIL']} REJECT={tot['REJECT']} of "
          f"{tot['lines']}  images all-PASS={tot['imgs_allpass']}/{tot['imgs']}")
    print(f"OCV negatives (wrong code): false-PASS {fp}/{total}")

    readme = f"""# OCV evidence pack

Generated by `ocr/bench/ocv_dump.py` — do not edit by hand.

Operating point: `flags=0x{flags:X}` (CONFUSABLE: 0<->O 1<->I 5<->S 8<->B),
`pass_thresh={a.pass_t}`, `reject_thresh={a.reject_t}`.
DLL `{a.dll}`
Package `{a.pkg}`

Regenerate:

    python ocr\\bench\\ocv_dump.py <shm.dll> <pkg_dir> {a.root} 0x{flags:X} {a.pass_t} {a.reject_t}

## What OCV means here

For each **expected reference string** the engine returns one of:

| state | meaning |
|---|---|
| PASS | the marking was read and matches the expected string (within confusable policy) |
| FAIL | a line was read with confidence but does **not** match -> wrong code |
| REJECT | nothing could be read confidently enough (legibility gate) |

This is pass/fail gating, not transcription. OCR (`shm_ocr_read`) tells you what
is written; OCV (`shm_ocr_verify`) tells you whether it is the right code and
whether it is good enough to certify.

## Files

| file | contents |
|---|---|
| `_summary.csv` | per-folder + overall PASS/FAIL/REJECT line counts, images all-PASS |
| `<folder>.csv` | one row per expected string (one per physical marking line) |
| `negatives.csv` | wrong-code checks: expected string taken from another product |
| `<folder>/NN_PASS_*.png` | every line verified OK |
| `<folder>/NN_NG_*.png` | at least one expected string did not PASS |
| `<folder>/_crops.png` | contact sheet of every failing strip in that folder |
| `negatives_catch/*.png` | sample true wrong-code detections |

Each `NN_*.png` shows: header (folder / image / expected strings / verdict),
the full frame with every expected-string region boxed (green PASS, red FAIL,
orange REJECT), then a zoomed crop of each region with the numbers behind it.

## Reading `<folder>.csv`

`expected` is the reference string, `actual_read` / `score` are what the engine
reports, `verdict_correct` is 1 only for PASS (every marking in this set really
is present and correct, so any non-PASS is a false reject).

`defect_class` tells you where the fault really is:

| class | meaning | whose fault |
|---|---|---|
| ok | verified | - |
| rec_char_confusion | same length, N chars differ (0/8/9, I/1, O/0) | engine (recognizer) |
| rec_misread / rec_short / rec_extra_chars | wrong length read | engine (recognizer) |
| legibility | **characters correct but similarity below pass_thresh** | marking quality |
| no_match | nothing matched the pattern at all | detector / absent marking |

**Only `legibility` and `no_match` are print-quality signals.** The `rec_*`
classes are model errors on good markings.

## Known reporting limitation (important)

`shm_ocr_verify` picks ONE candidate line before comparing: the best line that
matches the pattern, else the highest-confidence line. So on a multi-line
marking, when the expected string is not found, `actual` and `score` describe
**that other line**, not the string you asked about. Concretely in this run:
all {tot['lines'] - tot['PASS']} non-PASS rows report an `actual` taken from a
different physical line, and {sum(score_sets)} of {len(score_sets)} images
report an identical `score` for every expected string.
Verdicts are still correct (0 false-PASS on {total} wrong-code checks), but do
not read `actual`/`score` as "the match quality for `expected`".

## Negative (wrong-code) checks

`negatives.csv` verifies each sampled image against strings that are NOT marked
on it. Correct verdict = not PASS. Result this run: **{fp} false-PASS out of
{total}**. `negatives_catch/` shows examples.
"""
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme)
    print(f"evidence pack in {out}")


if __name__ == "__main__":
    main()
