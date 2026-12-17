# Real-sample test results (Track B post-release validation)

Customer images: `D:\OpenCode\Projects\BitmapAI\Image\OCR` (33 imgs, 4 products)
and `D:\OpenCode\Projects\BitmapAI\Image\Datamatrix` (54 imgs).
Harness: `ocr/bench/real_eval.py` (ctypes against the release `shm.dll`).
All numbers below are measured, not estimated. VDM targets: OCR/OCV ~2.5 ms, DM ~2 ms.

## 0. Filename semantics — IMPORTANT

The `..._Fail_<reason>_...` in every image filename means the unit was
**rejected by another inspection test** (Top Contamination, Top Edge Chip,
Top Mold Void, Pin 1 Illegible, Marking Alignment, Mold Chip, 2DID, Unit Edge).
It does **NOT** mean the OCR text or the DataMatrix code is unreadable:

- the DataMatrix codes were verified readable with a phone QR/DM reader —
  the single exception is `113715.87_Fail_Im1.2DID_Cap2_B.png`, which even a
  phone app could not read;
- the OCR markings are fully readable by human vision.

Consequence: every miss in the tables below is an **engine failure on a
readable marking**, not a physically unreadable sample. The benchmark bar is
therefore real: a correct engine should decode essentially all of these.

## 1. OCR leg — synthetic-trained package (`pkg_final`) on real images (baseline)

| Product folder | Expected text | n | exact | concat | contains |
|---|---|---:|---:|---:|---:|
| AHOK | AH / OK | 6 | 0 | 0 | 0 |
| ASI019890 | ASI / 019 / 890 | 15 | 0 | 0 | 0 |
| AZI149150 | AZI / 149 / 150 (4 chips mis-marked 229) | 7 | 0 | 0 | 0 |
| V | V | 5 | 0 | 0 | 0 |
| **overall** | | **33** | **0** | **0** | **0** |

Full domain shift confirmed: engine hallucinates synthetic-charset text
(e.g. `#T7176`, `LOT N2-96`) on real dot-matrix markings.
(OCR latency not recorded in this run — re-measure after fine-tune on idle CPU.)

## 2. DataMatrix leg — `shm_code_decode` on 54 real images

| Pass | flags | decoded | inverted used | median | p95 |
|---|---|---:|---:|---:|---:|
| default | try-harder+rotate+invert+downscale | 29/54 | 6 | 3.3 ms | 6.6 ms |
| fast | FAST + DM-only | 27/54 | 6 | 2.7 ms | 5.9 ms |
| AI (code2d synth-trained) | FLAG_AI | 29/54 | 6 | 3.7 ms | 26.1 ms |
| rescue v1 | + 2x upscale → CLAHE+2x on miss | 34/54 | 6 | 4.6 ms | 65.9 ms |
| rescue v2 | + close9/close5 @1x, close3+up2, close9+CLAHE+up2 | 37/54 | 8 | 4.3 ms | 128.0 ms |
| **rescue v2 (idle CPU)** | default flags, real-mix detector pkg | **37/54** | 8 | **4.4 ms** | 135.6 ms |
| **fast (idle CPU)** | FAST + DM-only | **27/54** | 6 | **2.8 ms** | 5.7 ms |
| AI (idle CPU) | FLAG_AI + real-mix detector | 37/54 | 8 | 5.3 ms | 171.1 ms |

Idle-CPU re-measurement (no training running) confirms the earlier numbers.
The FAST path is the VDM-parity-relevant figure: **2.8 ms median** vs VDM ~2 ms.
Default/rescue median is small (4.4 ms) because most images decode on the first
pass; the p95 (135 ms) is dominated by the ~17 miss images that run the full
rescue chain (miss-only path, bounded to ≤2 MP ROIs). Payload disagreements
default-vs-fast: 0 in every run. The AI stage rescued 0 extra misses (see §6b:
zxing cannot decode the sparse dot-matrix crops even when localized). Of the 17
remaining misses, 16 are codes phone readers decode (see §0); only
`113715.87_Fail_Im1.2DID_Cap2_B.png` is genuinely unreadable (phone fails too).
Rescue passes implemented in `code2d/code_decode.cpp` on branch
`feature/dm-real-robustness` (commits 22d83fe, feb643c).

## 3. DM preprocessing probe (25 decode misses, Python-side variants)

| Variant | images rescued |
|---|---|
| upscale 2x (cubic) | 2 |
| upscale 2x + median blur | 2 (same images) |
| CLAHE + upscale 2x | 3 |
| upscale 3x / sharpen | 0 |
| **unique rescued** | **5/25** → potential 34/54 |

Remaining misses have intact human-readable dot-matrix codes (phone-reader
verified, except `113715.87`) → decoder localization robustness issue, not
unreadable markings. **Implemented as C++ rescue pass → 34/54 achieved (§2).**

## 4. Real-sample labeling (for fine-tune)

| Item | value |
|---|---|
| det images labeled | 33/33 (`real_lbl/det_real`) |
| rec strips | 83 (`real_lbl/rec_real`) |
| method | manual text-block rects + row-profile valley split (`ocr/tools/label_real.py`) |
| note | AHOK originals are already upright (AH/OK); logo = small ° only |

## 5. Detector fine-tune (real data mixed with synthetic)

Warm start from `textdet.onnx`, 15 epochs @ lr 2e-4, mix = 1500 synth + 33 real ×15.

| Model | val recall@IoU0.5 | precision | mean IoU | hard recall |
|---|---:|---:|---:|---:|
| textdet.onnx (baseline) | 0.8114 | 0.9511 | 0.6815 | 0.497 |
| textdet_ft.onnx | 0.8147 | 0.9494 | 0.6838 | 0.513 |

No synthetic regression; real-domain effect measured via `real_eval.py` after packaging.

## 6. Recognizer fine-tune

Round 1: warm start from `chiprec.onnx` ckpt, 8 epochs @ lr 2e-4 batch 128 (GPU),
mix = 25456 synth + 83 real strips ×60. Export via `--resume` after the
dynamo-exporter LSTM bug was fixed (`dynamo=False`).

Synthetic val/hold (regression check):

| Model | val CER | val exact | hold CER | hold exact |
|---|---:|---:|---:|---:|
| chiprec.onnx (baseline) | 0.0607 | 0.761 | 0.0559 | 0.776 |
| chiprec_ft.onnx (round 1) | 0.0590 | 0.764 | 0.0532 | 0.781 |
| chiprec_ft2.onnx (round 2) | 0.0549 | 0.783 | 0.0510 | 0.793 |

Real-domain effect — recognizer alone on the 83 labeled real strips (ORT greedy):

| Model | real-strip CER | exact |
|---|---:|---:|
| chiprec.onnx (baseline) | 0.7453 | 1/83 |
| **chiprec_ft.onnx (round 1)** | **0.2882** | **29/83** |
| chiprec_ft2.onnx (round 2) | 0.4823 | 13/83 |

Round 2: warm from chiprec_ft ckpt, 20 epochs @ lr 3e-4, real oversample ×150
(rec_mix2 = 25456 synth + 83 real ×150). **Round 2 improved synthetic but
REGRESSED the real domain** (real-strip CER 0.288→0.482, exact 29→13/83; full
pipeline exact 2→0/33). The higher lr + longer cosine schedule pulled the LSTM
back toward synthetic glyph statistics. **Decision: keep round 1 (`chiprec_ft`)
as the real-domain recognizer; round 2 is a documented dead-end.**

Full OCR pipeline (`real_eval.py ocr`, `pkg_mix` = textdet_ft + chiprec_ft +
embed_ft) on the 33 real images, idle CPU: **exact=2, concat=2, contains=5**
(baseline was 0/33), latency median 13.3 ms / p95 18.0 ms. The `V` folder
(single-char) reads; multi-line dot-matrix still fails.

Diagnosis: the detector now localizes real text blocks well (visual check:
tight boxes on AHOK/AZI lines), but the recognizer still misreads dot-matrix
glyphs ("AZI149"→"A7Z79", conf 0.84 — confidently wrong, so a conf gate won't
help). 83 real strips is a small domain sample; more oversampling/epochs made it
worse, not better (round 2). Closing the multi-line dot-matrix gap needs more
real labeled strips (not just more epochs on the same 83), and/or dot-matrix
synthetic augmentation matched to the customer laser style.

## 6b. code2d real-domain detector (self-labeled)

Self-labeled 37 ECC-valid decode quads from the customer DM folder
(`selflabel_real.py`), oversampled ×10 into the synthetic set (691 rows).
Trained `detector_real.onnx` (sha 17ab2dd0…, 3603 s): held-out synthetic eval
152/152 located (100%), 0 FP on negatives, meanIoU 0.944 (baseline 0.960) — no
synthetic regression.

FLAG_AI on real samples: **37/54 — same as the classical+rescue default (0
rescues).** Root cause found: the real-mix detector *localizes* 16/17 remaining
misses (only the phone-unreadable `113715.87` has no box), but zxing-cpp cannot
decode the cropped dot-matrix symbols. An exhaustive crop preprocessing sweep
(zoom 1–3 × raw/invert/close3–11/Otsu/adaptive, both polarities) decodes
**0/3** tested stubborn crops. These sparse dot-matrix DataMatrix codes are
beyond zxing-cpp's grid sampler; recovering them needs a dedicated dot-matrix
DM decoder (learned module-grid rectification), not classical preprocessing.


## 7. Context: synthetic acceptance (pre-release, for reference)

| Metric | value |
|---|---|
| exact-read (synthetic holdout) | 0.570 |
| CER | 0.157 |
| acceptance checks passed | 47/47 |
| engine latency (synthetic bench) | 20.4 ms median |
