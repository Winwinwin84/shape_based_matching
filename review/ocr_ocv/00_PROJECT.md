# OCR/OCV — what the project is (Track B)

## Task

Read and verify **dot-matrix printed part markings** on electronic components
(chip capacitors, molded packages) from fixed industrial camera images, inside
`shm.dll`, CPU-only, at ~2.5 ms per ROI (customer VDM target).

Real sample set: 33 images across 4 products (`D:\OpenCode\Projects\BitmapAI\Image\OCR`,
not in git), each image carrying 1–3 text lines, e.g.:

| product folder | marking | images |
|---|---|---|
| `AHOK` | 2 lines `AH` / `OK` | 6 |
| `ASI019890` | `ASI` / `019890` | 15 |
| `AZI149150` | `AZI` / `149` / `150` | 7 |
| `V` | `V` | 5 |

Markings are dot-matrix (visible dot grid), both polarities (light-on-dark and
dark-on-light), with glare, faded marks, missing dots, smudges. Filenames like
`..._Fail_Top Mold Void_...` mean the part failed *other* inspection tests —
the marking itself is present and readable in every sample, so **every OCR
miss is an engine failure, not a bad sample**.

## OCV semantics (customer-authoritative — important)

OCV here is **not** transcription. For each expected reference string the
engine must return a three-way verdict:

- **PASS** — the marking is legible and supports the expected string.
- **FAIL** — the marking is legible but is a *different* code (wrong lot).
- **REJECT** — not legible enough to certify (smudge, fade, missing dots).

Two structural facts drive the whole design:

1. **There is no exploitable structure in the expected strings** — no check
   digit, no date rule, no MES-provided expected value beyond the string
   itself. False-PASS prevention must rest entirely on image evidence +
   calibrated thresholds.
2. A false PASS (wrong code certified good) is the expensive error; a REJECT
   just routes the part to manual review. The goal is therefore **zero false
   PASS at maximum coverage with a statistically bounded review bucket** —
   not a raw read-rate claim. (This reframing is deliberate; see
   `ocr/ocv_100pct_plan.md`.)

## API surface (flat C, in `shm_api.h`, guide in `ocr/USAGE.md`)

```
image ──► shm_ocr_read ──► lines[] {text[48], quad[8], conf}
      └─► shm_ocr_verify(pattern, flags, pass_thresh, reject_thresh)
              ──► state PASS/FAIL/REJECT + score 0..100 + mismatches + actual
      └─► shm_ocr_ocv_verify(text) ──► template/embedding mode (optional model)
```

- Pattern language: literals, `?` (any char), `[A-Z0-9#]` classes, `*`
  wildcard. Flags: `SHM_OCV_FLAG_TEXT_ONLY` (0x1), `SHM_OCV_FLAG_CONFUSABLE`
  (0x2: `0↔O 1↔I 5↔S 8↔B`).
- `verify()` semantics after the 2026-12-20 rewrite: `score` = measured
  support **for the expected string** on the best-supporting physical line
  (not one highest-confidence line); `actual` = the line actually tested;
  legibility is carried by the state, not the score.
- API default `pass_thresh` is 0.90 (caller contract). The **adopted
  operating point** for the real domain is `CONFUSABLE + pass 0.72 + reject
  0.60`, chosen by a margin sweep (worst of 247 wrong-code negatives scores
  66.4 → 5.6 pts margin; below 0.68 wrong codes leak).

## Engine

ONNX Runtime CPU, three stages, packaged as a folder (`manifest.json` schema 1
+ onnx files, sha256-pinned):

1. **det** — DB-style text-line detector (`textdet_ft.onnx`, 320 px input) →
   quads; optional line-split stage at ink valleys (`split_lines`).
2. **rec** — CRNN + CTC (`chiprec_ft3.onnx`, 48×320, charset
   `A-Z0-9-./#␣`), greedy decode with optional phantom-tail trim
   (`rec_tail_trim` manifest key).
3. **embed** (optional) — line embedding for template OCV mode.

Model package config (`config.ocr` in the manifest) carries all runtime
knobs: `max_side`, `box_thresh`, `unclip`, `split_lines`, `rec_pad`,
`rec_tail_trim`, charset, tensor names. **Every new behavior is a manifest key
defaulting to the legacy value** so old packages are byte-identical.

## Evaluation harnesses (in `ocr/bench/`)

| tool | measures |
|---|---|
| `real_eval.py ocr` | end-to-end OCR on the 33 images: exact / concat / contains — **the sole arbiter for OCR changes** |
| `ocv_real_eval.py` | OCV verdicts per expected string (correct = PASS on this set) |
| `ocv_real_neg.py` | 247 cross-product wrong-code checks (correct = NOT PASS) — false-PASS gate |
| `ocv_margin.py` | positive/negative score distributions → threshold choice |
| `real_dump.py`, `ocv_dump.py` | per-folder CSVs + annotated evidence pack for the customer |

Proxy metrics (strip-level CER etc.) were measured and proved
**non-predictive** of end-to-end results — every OCR change is validated with
the full 33-image run + OCV + negatives gates.

## Current gate line (must hold or improve with every change)

| gate | value |
|---|---|
| real OCR exact/concat/contains | 5 / 14 / 18 (of 33) |
| OCV correct lines / images @0.72 | 67/83, 20/33 |
| false-PASS | 0/247 |
| functional suite / pattern | 45/47, 15/15 |
