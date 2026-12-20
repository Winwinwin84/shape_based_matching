# OCR / OCV usage guide (Track B)

How to build, load, and call the AI text reading (`shm_ocr_read`) and
verification (`shm_ocr_verify`, `shm_ocr_ocv_*`) entry points of `shm.dll`
from C/C++ or LabVIEW. API contract details live in `shm_api.h`; LabVIEW
CLFN wiring is in `labview/README.md`. This document is the practical
end-to-end walkthrough.

```
image ──► shm_ocr_read ──► lines[] {text, quad, conf}
      └─► shm_ocr_verify(pattern) ──► PASS / FAIL / REJECT + score + mismatches
      └─► shm_ocr_ocv_verify(text) ─► PASS / FAIL / REJECT + similarity   (template mode)
```

---

## 1. Build

Requirements: Windows x64, CMake ≥ 3.20, MSVC, OpenCV 4.x and ONNX Runtime
prebuilt trees (paths pinned in `CMakeLists.txt` / `labview/README.md`).

```bat
cmake -S . -B ..\build_ocr_ocv
cmake --build ..\build_ocr_ocv --config Release --target shm shm_ocr_test
```

Produces `build_ocr_ocv\Release\shm.dll` (+ `shm_ocr_test.exe`). At runtime
the OpenCV DLL directory must be on `PATH` (e.g.
`D:\OpenCode\deps\opencv\build\x64\vc16\bin`); ONNX Runtime is loaded from
the location configured at build time.

## 2. Model package

OCR needs a **model package** loaded on the handle (kind `"ocr"`): a folder
with `manifest.json` + `textdet.onnx` + `chiprec.onnx` (+ optional
`ocv_embed.onnx` for template OCV). Without it every `shm_ocr_*` call
returns `-7` (`SHM_ERR_MODEL`) — there is no silent fallback.

Build one from trained ONNX files:

```bat
python ocr\train\make_package.py --det textdet.onnx --rec chiprec.onnx ^
       --embed chiprec_embed.onnx --out C:\models\chip-ocr
```

The manifest `config.ocr` section carries the runtime contract (charset,
input sizes, tensor names). `make_package.py` also packages third-party
baseline models for comparison, e.g. PP-OCRv5:

```bat
python ocr\train\make_package.py --det ch_PP-OCRv5_det_mobile.onnx ^
       --rec en_PP-OCRv5_rec_mobile.onnx --out C:\models\ppocr-baseline ^
       --det-input x --det-output sigmoid --rec-input x --rec-output softmax ^
       --max-side 960 --rec-probs --charset @en_charset.txt
```

Key config knobs (manifest `config.ocr`, all optional): `max_side`
(detector input long side — must match training), `prob_thresh`,
`box_thresh` + `unclip` (PP-OCR-style box filter/grow), `rec_h`,
`rec_probs` (true when the rec model outputs softmax probabilities),
`charset` (class i≥1 → charset[i-1], blank = 0).

## 3. Load + read (C)

```c
#include "shm_api.h"

ShmHandle h = shm_create();
int rc = shm_runtime_load_model(h, SHM_MODEL_KIND_OCR, "C:\\models\\chip-ocr");
if (rc != SHM_OK) { printf("load: %s\n", shm_last_error()); return rc; }

/* gray: 8-bit plane, row-major, `step` bytes per row (0 = width) */
ShmOcrResult res;
rc = shm_ocr_read(h, gray, width, height, /*step*/ 0, &res);
for (int i = 0; i < res.line_count; i++)
    printf("%s (%.2f)\n", res.lines[i].text, res.lines[i].conf);
```

`ShmOcrResult` (1416 B, fixed layout): `line_count`, `flags`, then 16 slots
of `ShmOcrLine` (88 B): `text[48]`, `quad[8]` floats (TL,TR,BR,BL px),
`conf` (mean per-char probability 0..1), `reserved`. Lines are sorted
top→bottom, left→right; more than 16 lines are truncated; `line_count = 0`
with `rc = 0` means "no text found", not an error.

Pass an ROI by pointing `gray` at the sub-array and giving the **full-image
`step`**; returned quads are relative to the passed buffer.

### LabVIEW

Same six arguments as a CLFN (stdcall): `handle` pointer, `gray` as a
flattened 1-D U8 array data pointer, `width/height/step` I32, `out` as a
pre-allocated 1416-byte U8 buffer or matching cluster. Full wiring notes:
`labview/README.md`.

## 4. OCV — verify against an expected pattern

```c
ShmVerifyResult v;
int rc = shm_ocr_verify(h, gray, w, h, 0, "KYOCA?", /*flags*/ 0,
                        /*pass*/ 0.90f, /*reject*/ 0.60f, &v);
/* v.state: 0 PASS, 1 FAIL, 2 REJECT; v.score 0..100;
   v.mismatch_count / v.first_mismatch locate differences;
   v.expected = pattern, v.actual = decoded text */
```

Pattern language (one element per expected character):

| Element | Meaning |
|---|---|
| `A` `7` `-` `.` `/` `#` `␣` | literal (must be in the model charset) |
| `?` | any single charset character |
| `[A-Z0-9#]` | character class (ranges over the charset) |
| `*` | zero or more characters (wildcard) |

Specs are upper-cased; anything outside the charset or malformed (`[A`,
`[Z-A]`) returns `-2` (`SHM_ERR_INVALID_ARG`).

Flags: `0` = defaults. `SHM_OCV_FLAG_TEXT_ONLY` (0x1) skips the constrained
CTC beam (pure text match). `SHM_OCV_FLAG_CONFUSABLE` (0x2) accepts the
confusable partners `0↔O, 1↔I, 5↔S, 8↔B` at literal/class positions.

Decision semantics (three states, unified with `shm_code_verify`):
evidence = max(unconstrained read confidence, constrained-beam similarity
against the pattern). `REJECT` when evidence < `reject_thresh` (could not
read — bad part orientation, missing mark, glare); `PASS` when the read
matches the pattern and evidence ≥ `pass_thresh`; `FAIL` when the text was
read clearly but does not match. Thresholds ≤ 0 select the defaults
0.90 / 0.60; `reject_thresh` must be ≤ `pass_thresh`.

**Wrong-lot hardening (`rec_verify_margin`, manifest `config.ocr` key, default
0 = off).** The default scorer can certify a code whose image differs from the
expected string by ONE character when the recognizer is uncertain at that
character (measured: 663/6889 single-edit mutations PASS at 0.72 on our
dot-matrix dev set — `real_results.md` §14). Setting `rec_verify_margin` to
**1.0** makes every constrained PASS additionally require that the expected
string is at least as CTC-plausible as what the strip actually reads
(forward-posterior margin, cost: ~2 ms median on verify, no p95 change): measured
false-PASS on single-edit wrong-lot codes drops 663 → 74 (−89%), at a recall
cost on marginal prints (67 → 56 of 83 dev lines). Recommended for
wrong-lot-critical stations once the model retraining (more real samples)
lands; leave 0 to keep byte-identical legacy behaviour. See §16 for the full
trade-off table.

Typical line-acceptance usage:

```c
switch (v.state) {
case SHM_VERIFY_PASS:   pass_part();  break;
case SHM_VERIFY_FAIL:   reject_wrong_part(v.mismatch_count, v.first_mismatch); break;
case SHM_VERIFY_REJECT: reimage_or_manual_review(); break;   /* never a false pass */
}
```

## 5. OCV — embedding / template mode

For fixed-font, fixed-layout products: enroll reference images per expected
text, then verify against the enrolled *appearance* (256-d line embedding,
cosine similarity). Requires a package built with `--embed`; otherwise
these calls return `-7`.

```c
/* enrollment (once per part number, ideally several reference images) */
shm_ocr_ocv_train(h, ref_gray, w, h, 0, "ACM123");
shm_ocr_ocv_save(h, "C:\\prod\\ocv_store.bin");     /* persist across restarts */

/* production */
ShmVerifyResult v;
int rc = shm_ocr_ocv_verify(h, gray, w, h, 0, "ACM123", 0.90f, 0.60f, &v);
/* v.score = cosine similarity x 100 */
```

Enrollments are process-wide (shared by all handles); `shm_ocr_ocv_load`
merges a saved store back in (binary `SHMOCV1` format). Verifying an
unenrolled text returns `-7`; I/O failures return `-4`.

Text mode vs template mode: text mode reads and compares characters (robust
to font drift, needs a readable rec model); template mode compares glyph
appearance (catches print-quality defects a CTC decoder may silently fix).
Measure both for your product with `ocr/bench/ocv_ab_b15.py` (see §7).

## 6. Error codes & device policy

| Code | Name | Meaning here |
|---|---|---|
| 0 | `SHM_OK` | success (incl. "no lines found") |
| -1 | `SHM_ERR_INVALID_HANDLE` | bad `ShmHandle` |
| -2 | `SHM_ERR_INVALID_ARG` | null image/out, bad pattern, bad thresholds |
| -4 | `SHM_ERR_IO` | `shm_ocr_ocv_save/load` file failure |
| -6 | `SHM_ERR_INTERNAL` | pipeline failure — call `shm_last_error()` |
| -7 | `SHM_ERR_MODEL` | no OCR package loaded / no embed stage / unenrolled text |
| -8 | `SHM_ERR_UNSUPPORTED` | build without ONNX Runtime |
| -9 | `SHM_ERR_DEVICE` | GPU requested but unavailable (never a silent fallback) |

Default device is CPU; GPU is strictly opt-in via `shm_runtime_*`. All calls
are thread-safe on a shared handle (deterministic, byte-identical results
under concurrency — verified in `shm_ocr_test`).

## 7. Test & benchmark harnesses

| Tool | What it does |
|---|---|
| `build_ocr_ocv\Release\shm_ocr_test.exe <pkg> <eval_dir> [count]` | full functional suite: error paths, read accuracy (read rate + CER vs `annotations.jsonl`), determinism, 8×5 concurrency, rotation/glare/stride robustness, B15 OCV cases (PASS/FAIL/REJECT/wildcard/confusable/degraded), latency medians |
| `shm_ocr_test.exe --pattern` | B11 pattern-engine unit tests (no model needed) |
| `python ocr/bench/zeroshot_b3.py` | Python reference pipeline / zero-shot baseline |
| `python ocr/bench/rec_zeroshot_b5.py` | recognizer CER on held-out strips |
| `python ocr/bench/quantize_b6.py` | INT8 quantization accuracy/latency curve |
| `python ocr/bench/ocv_ab_b15.py <shm.dll> <pkg> <eval_dir> [n]` | A/B text-mode vs embedding-mode OCV through the real C API (PASS/FAIL/REJECT confusion + latency) |

`<eval_dir>` is a `synth_chip.py --mode full` output (`images/` +
`annotations.jsonl`); see `ocr/DATASET.md`.

## 8. Training pipeline (offline, Python)

Runtime is pure C++; training is offline only:

- `ocr/tools/synth_chip.py` — synthetic chip-marking renderer (datasets)
- `ocr/train_det/train_det.py` — text-line detector (TextNet U-Net) → `textdet.onnx`
- `ocr/train_rec/train_rec.py` — CRNN+CTC recognizer → `chiprec.onnx` + `chiprec_embed.onnx`
- `ocr/train/make_package.py` — assemble the loadable package (§2)

Model provenance and licenses (Apache-2.0 baseline models, permissive-only
policy): `ocr/MODELS.md`.
