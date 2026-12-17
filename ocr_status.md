# OCR/OCV project status — real-sample validation in progress

Last updated: 2026-12-17 ~19:05 — Track B + RELEASE done on synthetic data
(tag `ocr-v1.0.0-synth`); now validating against real customer samples and
fine-tuning. Nothing pushed (local commits + tag only).

## Current state

| Item | Value |
|---|---|
| Branch (this work) | `feature/ocr-ocv` @ `6604a9f` (worktree `ocr_ocv`) |
| DM robustness branch | `feature/dm-real-robustness` @ `c76b630` (worktree `release_r1`, off `release/r1-merge`) |
| Release | `release/r1-merge` @ `dbcec3c`, tag **`ocr-v1.0.0-synth`** |
| Real OCR samples | `D:\OpenCode\Projects\BitmapAI\Image\OCR` (33 imgs, 4 products) |
| Real DM samples | `D:\OpenCode\Projects\BitmapAI\Image\Datamatrix` (54 imgs) |
| Results tables | `ocr/real_results.md` (authoritative, kept current) |
| Training device | RTX 4060 Laptop (torch 2.14.1+cu126); export + ORT eval on CPU |

## Real-sample results (vs VDM target: OCR/OCV ~2.5 ms, DM ~2 ms)

| Leg | Baseline (synth-trained) | After real fine-tune |
|---|---|---|
| OCR exact (33 imgs) | 0/33 | 2/33 (rec ft1; ft2 running) |
| DM decode (54 imgs) | 29/54 | **37/54** (rescue chain) |
| DM FAST path | 27/54 @ 2.7 ms | 27/54 @ 3.1 ms (unchanged) |

Full per-run numbers, latency, and caveats in `ocr/real_results.md`.

## What was done on real data

1. **Labeling** — 33 manual text-block rects + 83 row-split strips
   (`ocr/tools/real_manual_boxes.json`), visually verified per folder. AHOK
   originals are UPRIGHT (earlier 90CW assumption was rotated glyphs).
2. **Det fine-tune** — `textdet_ft.onnx` (f11e459e…): synth val recall 0.8147 vs
   0.8114 baseline (no regression); localizes real text blocks tightly.
3. **Rec fine-tune** — `chiprec_ft.onnx` (c6c20675…): real-strip CER 0.745→0.288,
   exact 1→29/83; synth no regression. Round-2 (real ×150, 20 ep) running.
4. **DM rescue chain** (`code2d/code_decode.cpp`, branch `feature/dm-real-robustness`)
   — on first-pass miss (not FAST): 2x upscale → CLAHE+2x → pitch-matched closings.
   Real DM 29→37/54, payload disagreements 0, FAST unchanged.
5. **code2d real detector** — self-labeled 37 ECC-valid quads (`selflabel_real.py`),
   `detector_real.onnx` (17ab2dd0…): synth eval 152/152, 0 FP, no regression.

## Honest limitations (do not present numbers without these)

1. **OCR real accuracy still low** (2/33 exact). Detector localizes real text
   well, but the recognizer misreads dot-matrix glyphs ("AZI149"→"A7Z79",
   conf 0.84 — confidently wrong, conf gate won't help). Round-2 fine-tune aims
   to close this; 83 real strips is a small domain sample.
2. **16 stubborn DM codes are a zxing-cpp limit, not a pipeline bug.** The real
   detector localizes 16/17 remaining misses, but an exhaustive crop-preprocessing
   sweep (zoom 1–3 × raw/invert/close3–11/Otsu/adaptive, both polarities) decodes
   0/3 — these sparse dot-matrix DataMatrix codes are beyond zxing-cpp's grid
   sampler. Recovery needs a learned dot-matrix DM decoder (future work).
   Only `113715.87_Fail_Im1.2DID_Cap2_B.png` is genuinely unreadable (phone fails).
3. **Latency not yet at VDM parity.** Synthetic engine bench 20.4 ms med vs 2.5 ms
   target; needs smaller det input / ROI / ORT opts. All latency must be
   re-measured on idle CPU (recent runs overlapped GPU training).
4. **Filename `Fail_<reason>`** = rejected by OTHER inspection tests
   (contamination/edge chip/mold void), NOT unreadable markings — every miss is
   an engine failure, not a bad sample (see `real_results.md` §0).
5. GPU pack script ready but untested (no CUDA ORT runtime tree; runtime stays CPU).

## Remaining follow-ups

- Finish rec round-2 → rebuild `pkg_mix` → re-run real OCR eval + idle-CPU latency.
- Re-measure DM latency on idle CPU; update `real_results.md`.
- Latency work toward VDM parity (det input size / ROI / ORT graph opts).
- Decide merge of `feature/dm-real-robustness` into release branch; whether to push.
- `feature/shm-dll-api` NOT fast-forwarded (main worktree dirty `line2Dup.cpp`).

Historical session detail (data recipes, gotchas, chain commands): git history
of this file + `ocr/DATASET.md` + `ocr/USAGE.md` + `ocr/real_results.md`.
