# OCR/OCV project status — real-sample validation in progress

Last updated: 2026-12-17 ~19:25 — Track B + RELEASE done on synthetic data
(tag `ocr-v1.0.0-synth`); real-sample validation done (OCR + DM), fine-tunes
evaluated. Nothing pushed (local commits + tag only).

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
| OCR exact (33 imgs) | 0/33 | 2/33 (rec ft1; ft2 regressed to 0) |
| DM decode (54 imgs) | 29/54 | **37/54** (rescue chain) |
| DM FAST path (idle CPU) | 27/54 @ 2.7 ms | 27/54 @ **2.8 ms** (unchanged) |
| OCR latency (idle CPU) | — | 13.3 ms med / 18.0 ms p95 |

Full per-run numbers, latency, and caveats in `ocr/real_results.md`.

## What was done on real data

1. **Labeling** — 33 manual text-block rects + 83 row-split strips
   (`ocr/tools/real_manual_boxes.json`), visually verified per folder. AHOK
   originals are UPRIGHT (earlier 90CW assumption was rotated glyphs).
2. **Det fine-tune** — `textdet_ft.onnx` (f11e459e…): synth val recall 0.8147 vs
   0.8114 baseline (no regression); localizes real text blocks tightly.
3. **Rec fine-tune** — `chiprec_ft.onnx` (c6c20675…): real-strip CER 0.745→0.288,
   exact 1→29/83; synth no regression. Round-2 (real ×150, 20 ep, lr 3e-4)
   improved synthetic (hold CER 0.051) but REGRESSED real (strip CER 0.482,
   pipeline exact 0/33) → **kept round 1**; round 2 is a dead-end.
4. **DM rescue chain** (`code2d/code_decode.cpp`, branch `feature/dm-real-robustness`)
   — on first-pass miss (not FAST): 2x upscale → CLAHE+2x → pitch-matched closings.
   Real DM 29→37/54, payload disagreements 0, FAST unchanged.
5. **code2d real detector** — self-labeled 37 ECC-valid quads (`selflabel_real.py`),
   `detector_real.onnx` (17ab2dd0…): synth eval 152/152, 0 FP, no regression.

## Detection verification (Line overlays) — new tool

`ocr/tools/det_overlay.py` reproduces the exact detection stage of
`ocr_read.cpp` (same model + manifest thresholds) and writes
`<product>/Line/<name>.png` for all 33 real OCR images: the detected text
quads drawn on the **downscaled (320 px) det-input image**, each labelled
`<index>:<mean-prob>`. Use it to verify detection independently of recognition.
Run: `python ocr/tools/det_overlay.py` (defaults to the customer OCR folder +
`textdet_ft.onnx` + `pkg_mix` manifest). Output lives in the customer image
folders under each product's `Line\` subfolder.

Findings (spot-checked):
- **AZI149150/021823.60** → 3 lines detected correctly (`AZI`,`149`,`229`,
  all prob 0.99); the `°` logo and the DataMatrix code are correctly ignored.
- **AHOK/052733.17** → the two lines `AH` + `OK` are merged into ONE box
  (prob 0.99). Detection granularity issue: the recognizer then sees two
  lines in a single crop → misread. This is a det/rec crop problem to address
  in WS-B (line-split / unclip tuning), not a recognition failure.
- Net: detection is largely correct on real images; the OCR misses are a mix of
  (a) line-merge in det and (b) recognizer dot-matrix misreads.

## PAUSED 2026-12-17 ~20:05 — resume here

- All work committed on `feature/ocr-ocv` (this worktree, HEAD `2399e3a`) and
  `feature/dm-real-robustness` (release_r1 worktree, `c76b630`). Nothing pushed.
- Forward plan is in `ocr/FORWARD_STRATEGY.md`.

### Resumed P1 (latency), partial
- Checked ORT session config: `ocr_api.cpp` uses `SessionParams` CPU defaults =
  `optimize_graphs=true` (**ORT_ENABLE_ALL already on**), intra/inter threads = 0
  (ORT defaults). So the "ORT graph-opt/threads" sub-lever is **already applied —
  no win there**. The real P1 levers are **det input size** (320→256/192, trades
  recall) and **rec batching** (one ORT call for all lines vs per-line).
- Started a det-vs-rec latency profiler (`dbg1/ocr_profile.py`, NOT committed —
  temp) to find where the 13.3 ms goes before changing anything. It hit a minor
  numpy transpose bug (rec crop channel order) and was not run yet.

### Next action on resume
1. Fix `ocr_profile.py` rec-crop transpose (`np.transpose(cr3,(2,0,1))`) and run
   it idle → get DET vs REC median split.
2. If DET dominates → test det input 256/192 (measure recall + latency, keep only
   if accuracy holds). If REC dominates → implement rec batching in `ocr_read.cpp`.
3. Alternative high-value path: **WS-C step-0 probe** (is zxing failing at DM
   corner geometry or per-module sampling?) and the **AHOK line-merge** det lead
   (line-split / unclip tuning in WS-B).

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
3. **Latency not yet at VDM parity.** DM FAST path is close (2.8 ms med vs 2 ms
   target). OCR engine is 13.3 ms med vs 2.5 ms target — needs smaller det input
   / ROI / ORT graph opts. DM default p95 (135 ms) is the miss-only rescue chain.
   All latency re-measured on idle CPU.
4. **Filename `Fail_<reason>`** = rejected by OTHER inspection tests
   (contamination/edge chip/mold void), NOT unreadable markings — every miss is
   an engine failure, not a bad sample (see `real_results.md` §0).
5. GPU pack script ready but untested (no CUDA ORT runtime tree; runtime stays CPU).

## Remaining follow-ups

- OCR real accuracy: collect MORE real labeled strips (round-2 showed more epochs
  on the same 83 hurts); add dot-matrix synthetic augmentation matched to the
  customer laser style.
- OCR latency toward VDM parity (det input size / ROI / ORT graph opts) — currently
  13.3 ms vs 2.5 ms target.
- Decide merge of `feature/dm-real-robustness` into release branch; whether to push.
- `feature/shm-dll-api` NOT fast-forwarded (main worktree dirty `line2Dup.cpp`).

Historical session detail (data recipes, gotchas, chain commands): git history
of this file + `ocr/DATASET.md` + `ocr/USAGE.md` + `ocr/real_results.md`.
