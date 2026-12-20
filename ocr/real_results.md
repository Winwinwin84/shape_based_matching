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

> **SUPERSEDED by §8** (zxing-cpp 3.2.2 upgrade → 53/54). Table below is the
> historical 2.3.0-engine record, kept for traceability.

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

> **SUPERSEDED conclusion (2026-12-20).** "Beyond zxing-cpp's grid sampler;
> recovering them needs a dedicated [learned sampler]" was a mis-diagnosis of
> an engine-VERSION limit: the zxing-cpp 3.2.2 upgrade (§8) decodes those
> crops with `tryDenoise`, 53/54 total, no learned component. The detector
> localizes; it was never the missing decode capability. Kept for traceability.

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


## 6c. Post-detection line-split prototype — NEGATIVE result

Hypothesis: the detector merges adjacent lines (e.g. AHOK `AH`+`OK` into one
box), so splitting merged boxes into single lines would give the recognizer
cleaner crops and raise accuracy. Tested a faithful Python replica of the
pipeline (same `pkg_mix` det+rec, same preprocessing/CTC) with a split stage
(height prior + valley fallback, per the chosen design) + per-band ink trim.

Result on the 33 real images — **no change**: baseline exact=2/concat=2/
contains=5, split exact=2/concat=2/contains=5.

Why it does not help (root cause, measured):
- The recognizer adds **phantom characters** on dot-matrix even on *tight*
  crops. Per-product rec accuracy on the 83 tight manual strips:
  AHOK 10/12 (reads `AH`/`OK` fine) but ASI019890 10/45 — it systematically
  emits a spurious trailing char (`ASI`→`ASI9`, `019`→`0199`).
- In the full pipeline the merged AHOK box splits to `['AH9','OKG2']` (phantom
  chars), and on some images the det box is wide enough that splitting also
  reads the adjacent DataMatrix code as text.
- Detection granularity (the merge) is real but **secondary**: fixing it alone
  does not move the score because the recognizer then misreads the cleaner
  crops. The rate-limiter is the **recognizer's dot-matrix misreads**, not
  detection.

Conclusion: the OCR accuracy lever is **WS-B (recognizer retrained on
customer-matched dot-matrix data, incl. background negatives to kill phantom
chars)**, not detection/pipeline tweaks. Line-split is set aside.

## 6d. OCV (embedding mode) on REAL images — below gate with synth-trained embed

P2's alternate gate is "OCV ≥90% correct verdicts". Measured embedding-mode OCV
(`shm_ocr_ocv_train`/`shm_ocr_ocv_verify`, `pkg_mix` embed = ft1 trunk,
defaults pass≥0.90 / reject<0.60) on the real samples, through the dll:

- **Test A (strip-level)**: enroll one strip per (product,text) class, verify
  held-out strips of the same class (POS, n=69) vs foreign-text verifications
  (NEG, n=72). POS sim med **0.743**, NEG sim med **0.674** — heavily
  overlapping. Best accuracy over the pass-thresh sweep ≈ **63.8%** (at 0.70).
  At the default 0.90: POS 0/69 PASS (threshold far too strict for real).
- **Test B (image-level, production sim)**: enroll each product's constant
  lines from one image, verify the other images (POS n=68) + foreign-product
  verifications (NEG n=24). Best ≈ **85.9%** at pass≥0.80 (POS 62/68,
  NEG 17/24). Still below the 90% gate.

Verdict: the embed model (trained on solid-stroke synthetic) does **not**
transfer to real dot-matrix well enough for OCV ≥90%. Same root cause as the
rec gap: domain mismatch, not architecture. Actions: re-test with the round-3
(dot-matrix-trained) trunk embed; if still short, a contrastive embed fine-tune
on real strips is the identified path. Thresholds here were swept on the same
data (calibration, not held-out) — treat the best-case numbers as optimistic.

## 6e. Recognizer round 3 — dot-matrix synthetic data — BIG WIN, shipped candidate

Round-2's lesson was that the data, not epochs, is the lever. Built
`ocr/tools/synth_dotmatrix.py`: renders text → converts glyph strokes to a dot
pattern (pitch 3–5 px, radius ~0.5·pitch) → Gaussian dot-bleed → etched on
light OR dark substrate (random polarity) → reuses synth_chip photometric.
5% empty-label (background-only) strips teach the CTC blank to suppress
phantom chars. Includes the real per-line strings (AH/OK/ASI/019/890/AZI/149/
229/…). 15000 strips, seed 777, montage visually matched to customer style.

Mix `rec_mix3` = 30436 (round-1 mix: solid synth + real×60) + 15000 dot-matrix
= 45436. Real-strip weight kept at round-1 level (round-2's ×150 over-weighting
was the regression cause). Warm-start from round-1 ckpt, 8 ep, lr 1e-4, cosine,
GPU train, CPU export/eval (contract). Model `chiprec_ft3.onnx`
(c76618fbdf29…), embed `chiprec_embed3.onnx` (469b1160f2cf…).

| Gate | ft1 (shipped) | ft3 (round 3) | verdict |
|---|---|---|---|
| Real strips exact (83) | 29/83 | **60/83** | ✅ +31 |
| Real strips CER | 0.366 | **0.106** | ✅ |
| — AHOK | 10/12 | 10/12 | = |
| — ASI019890 | 10/45 | **32/45** | ✅ phantom chars mostly gone |
| — AZI149150 | 4/21 | **13/21** | ✅ |
| — V | 5/5 | 5/5 | = |
| Synth hold CER / exact | 0.0532 / 0.781 | 0.0533 / 0.763 | ✅ no CER regression |
| Pipeline exact (33, dll) | 2/33 | **5/33** | ✅ |
| Pipeline contains (33) | 5/33 | 5/33 | = |
| OCR latency (idle CPU) | 13.3/18.0 ms | **10.6/18.0 ms** | ✅ (same arch) |

Note: an intermediate epoch-5 export scored 62/83 strips (the last 2 epochs at
near-zero cosine lr slightly overfit: 60/83). Kept the fully-documented epoch-7
export; the 2-strip difference is within noise.

Line-split re-test with ft3: now that rec reads clean crops, the valley split
produces correct per-line reads (`ASI`,`019`,`890`; `AH`; `OK`) and lifts
contains 5→6, but exact stays 5: residual phantom chars on loose split bands
(`AHH`, `8900`) and over-segmentation reading the DataMatrix code as text
(`LOTA34681`) pollute the concat. NOT shipped to C++ (no exact gain, added
complexity, DM-as-text false-positive risk).

OCV re-test with the ft3 trunk embed (dot-matrix trained): strip-level best
61.0% (pass≥0.70), image-level best 87.0% (pass≥0.75) — essentially unchanged
vs ft1-embed (63.8%/85.9%). Rec-domain training does NOT fix the embed;
real-domain OCV ≥90% needs a dedicated contrastive fine-tune of the embed on
real strips (next lever, not yet done).

P2 gate status ("OCR exact ≥8/33 OR OCV ≥90%"): exact 5/33, OCV 87% — both
improved substantially, neither gate fully met yet. Remaining exact-read
blockers are now specific: (a) det merges AHOK's two lines (split helps but
over-segments), (b) residual phantom chars on det-crops looser than training
strips, (c) DM code inside text boxes read as text.

## 6f. Recognizer round 4 — det-crop consistency — NEUTRAL (ft3 kept)

Hypothesis: rec was trained on tight manual strips but runtime feeds looser
det quads (sometimes merged multi-line); training on the runtime crop
distribution would close the gap. `ocr/tools/make_detcrop_strips.py` labels
each real det quad with the GT text it contains (merged box → concatenated
string, logo/DM box → empty negative): 39 crops ×50 added to the round-3 mix
(warm from ft3, 6 ep, lr 5e-5). Model `chiprec_ft4.onnx` (85463d58…).

Result: real strips 61/83 (vs 60 — noise), synth hold CER 0.0514 (no
regression), but **pipeline exact unchanged at 5/33**. Reading merged 2–3-line
crops at h=48 does not work: the squashed dot-matrix lines stay unreadable
(`AHOK` box → `AHO/`, `ASI019890` box → `A/`). **ft3 kept**; round 4 is a
documented neutral. The merge must be fixed by splitting lines, not by teaching
rec to read merged crops.

## 6g. Refined line-split with line-height prior — VALIDATED (Python), pending C++

Two dead ends first: (a) det real labels were already per-line quads — the
AHOK AH/OK lines are ~2 px apart at full res, so at the 320 px det input the
DB blobs fuse; (b) raising det input to 448/576 does NOT cleanly split them —
it over-fragments (AHOK 1 box → 5–16 boxes; the model was tuned at 320).

The working splitter (Python, `pipe_split2`): split a detected box ONLY when
its height ≥ 1.6× the expected line height (median per-line quad height from
the per-line det annotations — a legitimate product prior in inspection), at
the k−1 deepest ink valleys, ink-trim each band, rec each band. With ft3:

| Metric (33 imgs) | no split | + split2 |
|---|---|---|
| exact (one line == code) | 5 | 5 |
| concat (all lines == code) | 5 | **6** |
| contains | 5 | **10** |

Line reads are now largely correct: `['AH','OK']`, `['AZI','149','229']`,
`['ASI','019','890']` appear cleanly. The residual blocker is rec phantom
chars on split bands (`OK9`, `AHB`, `8900`, `O19` for `019`) — a dot-matrix
rec data-ceiling issue, not a splitter issue.

Metric note: for multi-line markings, "exact" (one line == full code) is
unreachable by construction; **concat** is the honest full-code-read metric.

**C++ port (shipped, opt-in).** Implemented in `ocr_read.cpp` as a
`split_lines` manifest flag (**default false** → the tagged synthetic release
path is byte-identical, no regression risk; only the real-domain package sets
it true). The C++ version derives the line-height prior **per-image from its own
boxes** (median height of clearly-wide boxes; no per-product config needed):
split a box when height ≥ 1.6× that, else if no single-line reference exists
and the box is taller than wide, split into 2 at the deepest valley. Result
(idle CPU, `pkg_mix3` + ft3, via `shm_ocr_read`):

| Metric (33 imgs) | split off | **split on (C++)** |
|---|---|---|
| exact | 5 | 5 |
| concat (all lines == code) | 5 | **9** |
| contains | 5 | **10** |
| latency med / p95 | 11.0 / 16.6 ms | 15.2 / 77.7 ms |

4 AHOK images now read clean `['AH','OK']` → concat match (plus 5 V). Honest
limits: (a) exact stays 5 — a multi-line code can never match as a single line,
so **concat is the honest full-code metric** (9/33); (b) ASI stays 2-band (the
product-agnostic prior can't infer 3 lines without product config, so `019`+
`889` merge and misread); (c) split adds rec calls → p95 rises to ~78 ms on
multi-line images. Opt-in flag keeps the latency-sensitive default path fast.

## 7. Context: synthetic acceptance (pre-release, for reference)

| Metric | value |
|---|---|
| exact-read (synthetic holdout) | 0.570 |
| CER | 0.157 |
| acceptance checks passed | 47/47 |
| engine latency (synthetic bench) | 20.4 ms median |

## 8. DM engine upgrade: vendored zxing-cpp 2.3.0 → 3.2.2 — 37 → 53/54

The §2 ceiling (37/54) was an **engine-version limit, not a pipeline limit**.
Bake-off on the same 54 images with the same rescue policy:

| Engine | Reads | Only miss | med / p95 |
|---|---|---|---|
| dll: zxing-cpp 2.3.0 + rescue v2 (§2) | 37/54 | 17 misses | 4.4 / 136 ms |
| zxing-cpp 3.2.2 (python bindings, raw+close9 only) | 53/54 | `113715.87` | 12.8 / 324 ms |
| **dll: zxing-cpp 3.2.2 + rescue (shipped)** | **53/54** | **`113715.87`** | **13.2 / 56 ms** |

`113715.87_Fail_Im1.2DID_Cap2_B.png` is the sample phone readers also fail —
matching the customer's expectation exactly (53/54). Payload disagreements
default-vs-fast: 0. Per-image table: `Image\Datamatrix\decode_results.csv`.

Key 3.x behavior changes found & adapted (all in `code2d/code_decode.cpp`,
details in `third_party/zxing/VENDORED.md`): `tryHarder` no longer sweeps
binarizers (emulated: LocalAverage → GlobalHistogram → +denoise — this alone
was worth 38→53); `symbol()` polarity flipped to luminance (grading fix);
DM `version()` now "HxW" (mapped back to numeric, public API unchanged).
Project moved C++17 → C++20 (3.x headers require it). All suites pass:
probe 60/60, api 120/120, pipeline 26/26, grade 30/30, shm_test,
vision_stress. Commit `08eaf21` on `feature/dm-real-robustness`.

Honest notes: (a) default-path median rose 4.4 → 13.2 ms — the binarizer
sweep + 3.x tryHarder is heavier on hard frames; p95 *improved* 136 → 56 ms
because far fewer images now run the full rescue chain. Latency work
(pass ordering, chain capping, ROI from detector) is the open P1 task.
(b) FAST path unchanged at 27/54 @ 3.4 ms — single-pass by definition.
(c) The morph-close rescue chain now earns its keep on only 2 images
(`close9`); candidate for trimming once per-frame latency is tuned.

## 9. DM latency optimization — pre-downscaled fast path (2026-12-19)

Plan: `ocr/DM_LATENCY_PLAN.md`. Code: commit `734bb8e`, tests `7a4b659`
on `feature/dm-real-robustness` (no push).

**Finding.** zxing-cpp builds a 1/3-size pyramid layer for camera frames
(`max(w,h) > 500`) and almost all real DM decodes happen on that layer, after
the wasted full-resolution scan. Pre-building the exact same 3× box average
(`(sum+4)/9`, strided ROI aware) and scanning it once with `tryDownscale=false`
reproduces the payloads at ~1/10 the scan work. `tryDenoise` is what makes 3.x
decode the sparse dot-matrix grids (without it: 27/54, the FAST hit set).

**Pipeline for eligible ROIs** (`try_downscale && !is_pure`, `max > 500`,
`min >= 3`, and zxing would build exactly one 1/3 layer; disabled for
`NO_DOWNSCALE`, `PURE`, small frames and multi-layer huge frames, which keep
the legacy path unchanged):

1. Default (try-harder): 1/3-scale `GlobalHistogram + denoise` → if miss,
   `LocalAverage + denoise`.
2. Non-FAST miss: 1/3-scale 3×3 morphological close → `LocalAverage + denoise`
   (recovers `115345.73`, `115406.48`; 1/3-scale close3 is equivalent to
   close9 at full resolution).
3. Still miss: bounded full-resolution single-layer fallback (LocalAverage,
   GlobalHistogram, LocalAverage+denoise; `tryDownscale=false`), then stop —
   no legacy upscale/CLAHE/close sweep on large frames.
4. FAST: single 1/3-scale `LocalAverage` pass, no denoise, no rescue (same
   27/54 hit set and payload parity as before).
5. Thread-local grow-only downscale buffer; manual 3×3 box average is
   0.25 ms/image vs OpenCV `INTER_AREA` 1.08 ms (measured on the 54 samples).

**Real-sample results** (idle CPU, `shm.dll`, `real_eval.py dm` 3 runs):

| Metric | Baseline (`08eaf21`) | **After pre3 path** |
|---|---:|---:|
| Default decode (`flags=0`) | 53/54 | **53/54** (only miss `113715.87`) |
| Default median / p95 | 13.2 / 56 ms | **2.0–2.1 / 4.0–5.0 ms** |
| DM-only default median / p95 / max | 10.8 / 45.9 / 540 ms | **1.3–1.5 / 3.4–4.0 / 26.9–30.2 ms** |
| All-format default median / p95 / max | 13.2 / 56 / ~580 ms | **1.3–1.8 / 3.8–4.3 / 37.9–42.3 ms** |
| FAST decode / median / p95 / max | 27/54 / 2.3 / 3.8 / 4.7 ms | **27/54 / 0.7 / 1.1–1.6 / 1.2–1.8 ms** |
| Payload disagreements vs old DLL / def-vs-fast | 0 | **0** |

Per-image breakdown (54 samples): 45 decode on pre3 GH+denoise, 6 on pre3
LA+denoise (`094336.81`, `112446.11`, `113026.10`, `113133.57`, `113232.72`,
`115257.49`), 2 on pre3 close3+LA+denoise (`115345.73`, `115406.48`),
1 expected miss (`113715.87`, ~27 ms median; worst all-format ~38–42 ms).
The previous 540–700 ms worst case was the full-res upscale/CLAHE/close chain,
now gone for large frames. Per-image timings appended in
`Image\Datamatrix\decode_results.csv` (`pre3_pass`, `pre3_def_ms`,
`pre3_fast_ok`, `pre3_fast_ms`).

**Validation.** Suites all pass: probe 60/60, API 135/135 (added large-frame
pre3 coverage: DataMatrix/QR quad mapping, FAST, NO_DOWNSCALE, PURE, ROI,
padded stride, multi-code), pipeline 26/26, grade 30/30, pattern 15/15,
`shm_test`, `shm_vision_stress` PASS. `NO_DOWNSCALE`/`PURE` paths are
intentionally unchanged and remain slow on the 54 real samples
(`NO_DOWNSCALE`: 15/54 @ ~300 ms median — documented, not a regression).
Honest caveats: the pre3 path targets the >500 px single-pyramid-layer domain;
codes visible only at full resolution in such frames rely on the 3-pass
fallback (not hit by the 54 real samples), and multi-layer giant frames still
use the legacy pipeline.

## 10. OCR/OCV accuracy study — diagnostics, split fix, fine-tune trials (2026-12-19)

Champion remains `pkg_mix3` (textdet_ft + chiprec_ft3) + current code:
real OCR **exact 5 / concat 12 / contains 14** of 33 (was 5/9/10), median ~13 ms.
Everything below is measured end-to-end with
`ocr/bench/real_eval.py ocr` on the 33 real images; proxies are reported
but the end-to-end run is the only arbiter.

**Diagnostics (why accuracy is capped).**
- Detector line recall on the 33 labeled real frames (IoU>=0.3): **38/83**.
  Adjacent dot-matrix lines merge into one box (ASI: 3 GT lines -> 1 box in
  15/15 images); `019`/`890` missed as separate lines in 12–15/15.
- Recognizer on the 83 labeled real strips (clean crops): ft3 60/83,
  ft4 61/83 exact; errors are phantom tail chars (`0199`, `8900`, `OK9`)
  and 0/8/9 confusion. Morphology/CLAHE preprocessing: no transferable gain.
- New **OCV real baseline** (`ocv_real_eval.py`, verify each labeled line,
  correct verdict = PASS): **28/83 lines, 9/33 images** before this study.

**Shipped: split stage ink-run line counting** (`cc807ba` + split v3). When a
merged box has no trusted single-line height reference, the line count is now
estimated from the ink profile: ink segments above 0.45 x peak, separated by
gaps whose floor dips below 0.20 x peak (dot-matrix intra-glyph gaps stay
above that), valleys >= max(2, H/25) rows, cap 4 bands, 12 px minimum band.
The `exp_h` prior now ignores boxes under 32 px (tray clutter poisoned it: a
27 px noise line made a 2-line marking split into 8 bands). Python prototype
(`split_tune.py`): 7/7 on the target set (4 AHOK k=2, 3 ASI k=3).
End-to-end on the champion package: **exact 5, concat 9->12, contains 10->14**
(AHOK concat 4/5 restored, ASI concat 0->3, the 052801.79 tray-garbage image
now reads clean AH/OK). Suite unchanged (45/47; the 2 failures are
pre-existing model-drift gates, verified identical on a clean checkout).

**Shipped as inert: `rec_pad`** (`cc807ba`/`d259fc8`). The recognizer emits
phantom tail characters when the last glyph sits at the blob edge; adding
>=32 px of trailing black padding fixes it on clean strips (ft4: 61->**79**/83,
ft3 60->74, ft5 59->74). But on real pipeline crops (looser boxes, background
noise inside the quad) pad-32 collapses AHOK/ASI reads (exact 5->4, concat
9->4). Conclusion: the phantom tail on real crops comes from the crop content,
not the blob edge. Feature stays default 0 = byte-identical legacy.

**GT artifact found (AZI folder).** real_eval uses the folder name as the
expected string (`AZI149150`), but manual labels show 4 of the 7 AZI images
are actually marked `AZI / 149 / 229` (only 3 carry `150`). For those four,
concat/exact vs the folder name is impossible even with a perfect read — the
folder-level AZI concat ceiling is 3/7, not 7/7. The engine already reads
`149` and (mostly) `229` there; the real remaining errors are first-line
phantoms (`AZIJ7`) and tail phantoms (`2200`, `2229`, `15I`).

**Rejected fine-tunes (all measured end-to-end on the pipeline):**
| Trial | proxy metric | pipeline exact/concat/contains |
|---|---|---|
| baseline `pkg_mix3` + new split | — | **5 / 9 / 11** |
| det ft2 = base + real x10 @320 | real recall 40/83, prec 40/40 (up) | 3 / 2 / 4 |
| det ft3 = base + real x10 @448 (`--input-size`) | synth val recall 0.815->**0.940** (hard 0.51->0.83); real recall 36/83 | 4 / 4 / 5 (max_side 448, +8 ms) |
| rec ft4 (det-crop consistency) | real strips 61/83 (up) | 4 / 3 / 5 |
| rec ft5 = ft4 + 4k confusion-digit dot-matrix + real x20 | real strips 59/83 | 3–4 / 2–3 / 4 |
| rec ft6 = ft3 + 4k confusion-digit dot-matrix (clean warm from the champion) | hold CER 0.111 | 4 / 3 / 5 |

Three independent fine-tune rounds (det x2, rec x3) all regressed end-to-end
while improving their proxy metrics. ft3 + textdet_ft is a hard local optimum
for this pipeline: the shipped rec/det contract (box shapes, crop statistics)
is what the splitter and verify were tuned against, and any retrain shifts it.
Further recognizer gains need either the true pipeline-band domain (real
split-band crops with per-band labels, >= hundreds of images) or a larger
base rec model — both out of scope for this phase.

Lesson recorded: GT-quad recall and clean-strip exact-read do NOT predict
pipeline accuracy; det fine-tunes change box shapes and break the rec/split
contract that the shipped models were trained against. Any future fine-tune
must be validated only by the 33-image end-to-end run.

**Manual line-box ground truth (user, labelme).** All 33 real images were
labeled per physical line with exact text (`ocr/bench/LABELING_GUIDE.md`,
importer `ocr/bench/labelme_import.py`): 33/33 images, 83 lines, zero
validation warnings, and **zero text diffs** against the earlier hand labels —
independent confirmation of the GT. Honest-eval protocol since the 33 are now
trainable: 9-image stratified holdout (2 AHOK, 3 ASI, 2 AZI from the 150
group, 2 V) excluded from training; champion baseline on the holdout is
**exact 2 / concat 4 / contains 4** of 9.

Two strip domains were built from the labels:
- `band_crops.py`: warp + splitter-style profile tightening -> 83 tight
  strips; ft3 reads 51/83. rec ft7 = ft3 warm + mix4 + 47 train strips x100
  (8 ep, 5e-5): **regressed again** (holdout 1/0/2, full 33 4/3/5).
- `pipeline_crops.py`: mirrors the FULL det->split->crop_line chain in Python
  and labels each band with the user line containing its center -> 82 strips
  in the exact inference domain; ft3 reads 43/82 and the errors ARE the
  end-to-end failures (`ASIT`, `8900`, `O19`, `095`, `OK9`). rec ft8 = ft3
  warm + mix4 + 47 train strips x100, gentler recipe (3 ep, 2e-5):
  **regressed too** (holdout 1/0/2, full 33 4/3/5) — same failure signature
  as every prior round despite the perfect domain match and mild schedule.

rec ft7/ft8 join ft4/ft5/ft6: five rec fine-tune attempts now, plus two det
rounds — **seven consecutive end-to-end regressions**, all with improving
proxy metrics, all with the same signature (AHOK/ASI concat collapse), while
the pkg_mix3 control re-measures 5/12/14 on the same DLL. The pipeline
contract fragility is the dominant effect at this data volume; the domain
hypothesis is excluded (ft8 used exact inference-domain crops). The user is
preparing additional real images — retraining only becomes promising at
>= ~100 labeled images, or with a larger base recognizer. Champion stands:
**pkg_mix3 + split v3: exact 5 / concat 12 / contains 14** (holdout 2/4/4).

**OCV real harness + operating point** (`ocr/bench/ocv_real_eval.py`,
`ocr/bench/ocv_real_neg.py`). Positive set: verify each labeled line of the 33 frames
via `shm_ocr_verify` (correct verdict = PASS). Baseline (default flags) was
**28/83 lines, 9/33 images**. After split v3 with `SHM_OCV_FLAG_CONFUSABLE`
and `pass_thresh=0.80`: **46/83 lines, 12/33 images**. Negative set (each
image verified against every other product's lines, 247 wrong-pattern
pairs): **0 false PASSes** at pass 0.85/0.80/0.75 — the lower pass gate is
safe for this product family; recommended operating point flags=CONFUSABLE,
pass=0.80, reject=0.60 (per-call API parameters, no code change).
Remaining FAILs are the same det-merge/misread cases as the read leg.

## 11. OCR speed study + code review (2026-12-19)

**Stage profile on the 33 real images** (Python mirror of the C++ stages,
same models, ORT CPU): det Run **median 8.8 ms** (~60%), rec **~2.7 ms per
band x 2.5 bands** (~6.7 ms), preprocessing/post ~1–2 ms. Total matches the
C++ median (~13 ms quiet machine). The leg is model-bound: det is a 0.7 MB
model at 320x320, rec a 13 MB CRNN; non-ORT overhead is small.

**Levers measured and rejected:**
| Lever | Result |
|---|---|
| rec batching (dynamic batch dim exists, logits bit-identical) | +3% only (padding wastes compute) AND padding changes CTC decode (phantom tails `019`->`0191`, also fixes some `ASIT`->`ASI`) -> accuracy risk for no real gain |
| det input 288 / 256 (manifest `--max-side`, no code change) | saves 1.3 / 2.6 ms but accuracy collapses: 3/2/5 and 2/2/4 vs 5/12/14 — det needs its 320 training size |
| INT8 quantization | already measured in B6 (`quant_curve_b6.txt`): int8 is 2–3x SLOWER for both models on CPU |
| ORT intra-op thread tuning | default (all cores) already optimal; intra=1 is 2.4x slower, intra=4/8 ~= default |

**Shipped (this section):**
1. **verify() reuses read()'s rec logits** — `Engine::read` gained an
   optional logits out-param; `constrained_decode` consumes the precomputed
   T x NC block instead of re-running recognition on the best quad.
   `shm_ocr_verify` cost drops by a full rec Run: verify-minus-read delta
   **+3.0 ms -> -0.1 ms** (in-process A/B on ASI 113026).
2. **blob fills vectorized** — det/rec input blob loops rewritten as planar
   row-pointer loops (identical float ops per element, auto-vectorizable).

All gates unchanged after both: suite 45/47, pattern 15/15, real OCR
**5/12/14**, OCV real **46/83 + 12/33**, OCV negative **0/247 false-PASS**.

**Conclusion:** the ~2.5 ms VDM target is not reachable with these models on
CPU; it needs a smaller rec (retraining currently regresses end-to-end at 33
images — see §10) or GPU. The safe CPU headroom was ~3 ms and is now taken.

## 12. OCV candidate selection + reporting fix, threshold sweep (2026-12-20)

**The defect.** `shm_ocr_verify` selected **one** candidate line before
comparing it to the expected string: the best line that matched the pattern,
else the **highest-confidence** line. On a multi-line marking the fallback is
by definition a line that does *not* match, so whenever the expected string was
not found, `actual` and `score` described an unrelated physical line, and the
constrained CTC decode was forced onto the **wrong strip**. Measured on the 33
real images: all 33 FAIL rows reported an `actual` from a different line than
the expected one, and 13/33 images reported an identical `score` for every
expected string (it was just the most confident line on the part). Verdicts
were still safe, but the diagnostics were misleading and a false PASS was
possible if a wrong strip ever forced above `pass_thresh`.

**The fix** (`ocr_verify.cpp::verify`). Evidence is now always measured
*against the expected pattern*, on the line that supports it best:

* per line, `support = max(own confidence if its text satisfies the pattern,
  constrained similarity of the pattern to that line's logits)`; a line that
  neither matches nor can be forced contributes nothing. The best line wins.
* fast path: a line that already satisfies the pattern at or above
  `pass_thresh` decides the verdict immediately (no constrained decode at all).
* three-way state, so "wrong code" and "cannot certify" stay distinct:
  `REJECT` = nothing legible enough to judge **or** the characters read as the
  expected code but below `pass_thresh` (poor print); `FAIL` = something is
  legible and it is a **different** code; `PASS` = legible and supported.
* `score` is now support for `expected` (0-100), not the legibility of whatever
  happened to be read; `actual` is the line that was actually tested.

**Result — same package, same operating point (CONFUSABLE, pass 0.80, reject
0.60):**

| metric | before | after |
|---|---|---|
| OCV correct lines (want PASS) | 46/83 | **63/83** |
| OCV images all-PASS | 12/33 | **19/33** |
| false-PASS on wrong-code negatives | 0/247 | **0/247** |
| shm_ocr_test / pattern | 45/47, 15/15 | 45/47, 15/15 |
| real OCR exact/concat/contains | 5/12/14 | 5/12/14 |

The gain is the cases where the correct strip existed but was not the most
confident line (phantom tails like `ASIT`/`8900` are now correctly certified by
the constrained decode on the right strip). Cost: up to 4 constrained decodes
per verify, measured at **< 1 ms** in a paired A/B (the beam search is noise
next to the ~20 ms ORT run), so verify remains ~= read.

**Threshold sweep** (`ocv_margin.py`, reject fixed 0.60; positives = 83 labeled
lines, negatives = 247 cross-product wrong-code checks). Every row below is a
real state-machine run of `ocv_real_eval.py` / `ocv_real_neg.py`, not a score
cut; "margin" is the gap from `pass_thresh` down to the best-scoring negative:

| pass_thresh | correct lines | images all-PASS | false-PASS | margin below pass |
|---|---|---|---|---|
| 0.60 | 78/83 | 29/33 | **14/247** | 0.3 pts |
| 0.65 | 73/83 | 25/33 | **6/247** | 0.1 pts |
| 0.68 | 73/83 | 25/33 | 0/247 | 1.6 pts |
| 0.70 | 71/83 | 23/33 | 0/247 | 3.6 pts |
| **0.72 — adopted** | **67/83** | **20/33** | **0/247** | **5.6 pts** |
| 0.75 | 65/83 | 19/33 | 0/247 | 8.6 pts |
| 0.80 (previous) | 63/83 | 19/33 | 0/247 | 13.6 pts |
| 0.85 | 59/83 | 19/33 | 0/247 | 18.6 pts |
| 0.90 (API default) | 51/83 | 15/33 | 0/247 | 23.6 pts |

Separation is genuinely tight: the worst of 247 negatives scores **66.4**
(forcing `AZI` onto a non-AZI part) while positives run down to 31. Below 0.68
wrong codes leak through; at 0.70 the margin to the worst negative is only 3.6
points on a 247-sample negative set, which is thin for a shipping gate.

**Adopted operating point: `flags=SHM_OCV_FLAG_CONFUSABLE`, `pass_thresh=0.72`,
`reject_thresh=0.60`** — 67/83 lines and 20/33 images correct with 5.6 points
of margin to the worst of 247 wrong-code negatives. The API default (0.90) is
left untouched: it is a caller-visible contract, and callers must opt into
0.72 explicitly. Re-sweep once the larger labeled batch lands, when the
negative set is several times larger and the margin estimate is trustworthy.

**New bench tools:** `real_dump.py` (per-folder OCR CSVs), `ocv_dump.py` (OCV
evidence pack: per expected-string verdicts, annotated frames, zoomed strip
crops, wrong-code negatives), `ocv_margin.py` (positive/negative score
distributions for threshold choice). `real_eval.py`/`real_dump.py` now skip
`_`-prefixed folders so evidence can sit next to the samples.

**Code review (full read of ocr_read/ocr_verify/ocr_api/pattern + ORT layer).**
No critical bugs. API boundary is exception-safe and argument-validated;
engine/session caches are mutex-guarded; ORT concurrent Run is safe; the
embed store is mutex-guarded; the OCV file loader validates bounds before
allocation. Minor observations (left as-is, none affect current packages):
- `split_quad_bands`: the `exp_h` prior path has no cap on the band count
  (the ink-run path caps at 4); mitigated by the >=32 px `exp_h` filter.
- greedy decode counts a charset-out-of-range emission in `emitted`
  (unreachable: NC-1 == charset size by construction).
- `g_embed_store` is keyed by TEXT only, shared across packages/handles.
- `constrained_decode` rejects patterns with `2L > T` (conservative bound:
  valid no-blank paths for alternating chars are missed -> falls back to
  unconstrained evidence, never a wrong verdict).
- one failing rec Run aborts the whole read (all-or-nothing by design).

---

## 15. DM Phase-0 experiments E1/E2/E3: the tight-ROI trap is real (2026-12-21)

**Trigger.** External DM/QR review (Claude, docs-only — no Track A source, no
images). Its highest-value test (E1, crop-invariance, hypothesis L2) plus E2
(downscale = dot-fuser?) and E3 (no-code frame latency) were run against a
fresh `release_r1` build (`feature/dm-real-robustness` @ `7a4b659`, built in
`build_dm_r1`). Scripts: `ocr/bench/dm_exp_e1_crop.py`, `dm_exp_e2_pitch.py`,
`dm_exp_e3_nocode.py`. All three hypotheses **confirmed**.

**E1 - crop invariance (L2 CONFIRMED).** Reference: 53/54 full-frame @ 1.46 ms
median. Cropping tightly around the decoded quad (what a fixed-ROI LabVIEW
integration naturally does) makes the call fall out of pre3 eligibility
(`pre3_eligible` requires `max(w,h) > 500`) into the legacy path:

| crop margin | median crop | default hits | default med ms |
|---|---|---|---|
| full frame | ~1000 px | 53/54 | **1.46** |
| +100% | 477x486 | 51/53 | 2.68 (p95 125) |
| +50% | 319x324 | 35/53 | 51.7 |
| +25% | 239x242 | 27/53 | 33.9 |
| +5% | 175x178 | **22/53** | **25.0** |
| code on 1920x1080 canvas | 1920x1080 | 50/53 | 17.6 |

A tight ROI decodes **half the codes and is ~17x slower** than the full frame.
Mechanism: the legacy path only fuses dots when its 2x-upscale rescue crosses
zxing's 500 px pyramid threshold; small crops never do.

**E2 - downscale factor (fusion hypothesis CONFIRMED).** Pre-box-downscale the
tight crop by k, then decode:

| k | hits (margin 5%) | med ms |
|---|---|---|
| 1 (today) | 23/53 | 22.3 |
| 2 | 47/53 | 0.49 |
| **3** | **53/53** | **0.27** |
| 4 | 52/53 | 0.25 |

Module pitch across the set is 10.7-11.6 px; k=3 fuses dots to ~3.7 px
modules - exactly the size zxing's grid model needs. The 1/3 factor is a
property of THIS optics (pitch ~11 px), not a law.

**E3 - no-code frames (L3 CONFIRMED).** Quad masked out (53 frames) and blank
frames, default flags: masked med 19.9 ms / p95 39 ms / max 46 ms; uniform &
noise frames med 63 ms / max 87 ms. **0 false decodes.** FAST mode is fine
(0.4-0.5 ms). The exhaustive miss path is 10-40x the positive median - and
empty-station frames are likely the most frequent frame class inline.

**Consequences for the DM roadmap (review items validated):**
- **P1-C (pitch-adaptive downscale for ANY frame size) is priority 1.** E2
  shows a v1 that needs no pitch estimator: for currently-ineligible frames,
  try the k=3 box layer first (+~0.3 ms), fall back to today's path on miss -
  strictly better than today on dot-matrix, near-free on clean codes.
  A pitch-driven k (E2 pitch data) is the v2 refinement; validated envelope
  to document: module pitch ~10-12 px at k=3.
- **P1-D (time budget + early reject) validated**: no-code p95 ~39 ms default.
- **P1-A (BALANCED mode)**: unchanged from review - profiling already shows
  LA+denoise = 50/54 @ 0.95 ms zxing.
- L5 (multi-code first-hit-wins) and L7 (grow-only thread_local buffer) were
  since READ in `code2d/code_decode.cpp` (passes gated on `barcodes.empty()`;
  `static thread_local` buffer) - both confirmed at code level.
- Caveat: E1/E2/E3 measured via ctypes on this machine; timings include call
  overhead; masked frames are a proxy for real empty-station captures.

---

## 16. P0.2: CTC posterior-margin verify scorer (2026-12-21)

**Trigger.** §14 showed mean_pos is fooled by one wrong char (663/6889 near-miss
false-PASS at 0.72). External OCR review P0.2 asked for a posterior-based
scorer. Shipped as manifest key `rec_verify_margin` (default **0 = legacy**,
byte-identical; suite 46/47 and pattern 15/15 unchanged with the key absent).

**Mechanism** (`ocr/ocr_verify.cpp`): a constrained-decode PASS additionally
requires

    log P(expected | strip) - log P(free reading | strip) >= -delta

Both terms are true CTC posteriors from a forward-algorithm DP over the
constrained automaton (sums over ALL alignments, not just the best path, so a
string supported by many alignments scores higher). If the image really reads
X, any mutated Y has lower posterior than X, so near-misses cannot certify.
The unconstrained fast path (free reading == expected) needs no gate: margin
is 0 by construction. Cost: two extra softmax sweeps + O(T*L) DPs per
constrained line - measured on the suite verify gate: median 21.4 -> 23.5 ms
(+2.1 ms, ~10% of verify, dominated by det+rec anyway), p95 unchanged.

Why the margin kills all three §14 failure modes: dilution (the wrong glyph's
low probability is no longer averaged away - it is the whole margin);
blank-skip (skipping a confident glyph costs log p(blank)/p(glyph) per
timestep); phantom tail (blanking a low-prob tail glyph beats emitting it, so
the TRUE string out-scores the tail-inflated free reading).

**Calibration** (dev set: 83 lines / 33 images / 247 cross-product negatives /
6889 near-miss mutations, all @ CONFUSABLE+0.72+0.60, pkg_mix3 + key):

| delta | near-miss false-PASS | OCV lines | images all-PASS | cross-neg |
|---|---|---|---|---|
| off (legacy) | 663 | 67/83 | 20/33 | 0/247 |
| 0.5 | 66 | 55/83 | 14/33 | 0/247 |
| **1.0** | **74** | **56/83** | **15/33** | **0/247** |
| 2.0 | 97 | 60/83 | 17/33 | 0/247 |
| 3.0 | 120 | 61/83 | 17/33 | 0/247 |

**Recommended operating point: delta = 1.0** (false-PASS -89%). Flag stays
default-OFF in the shipping manifest: the recall cost (-11 lines) is real and
the residual FAs are not scorer-fixable, so adoption should wait for W1.

**The residual 74 FAs and the -11 recall lines are BOTH model errors, not
scorer errors.** Residual FA breakdown at delta 1.0: 25 misread (the free
reading itself equals the mutated string - e.g. the image's phantom tail is
'8905' and the mutation is '8905'), ~34 glyph confusions where the model
cannot separate the pair at all (9-vs-0 dot-matrix: p(9)~p(0), margin ~0 at
ANY delta), 15 other. The 11 blocked true lines are the mirror image: the
model confidently misreads a glyph of the TRUE marking (phantom tails with
emission p >= 0.5 that tail-trim keeps, or confident single-glyph misreads) -
those PASSes were produced by the same dilution mechanism that produces the
FAs, so keeping them while rejecting near-misses is not defensible. No scorer
separates "model misreads the truth" from "truth is different"; only the model
can. **FA=0 at the shipped operating point requires W1 retraining** (more real
dot-matrix data + degraded marks), not more scorer work.

Reproduce: copy pkg_mix3, set `config.ocr.rec_verify_margin` in manifest.json,
run `ocv_nearmiss.py` / `ocv_real_eval.py` / `ocv_real_neg.py` with
`0x2 0.72 0.6`.

## 17. P1-C: SHM_CODE_FLAG_ADAPTIVE3 - tight-ROI trap fixed (2026-12-21)

**Change** (`release_r1` branch `feature/dm-real-robustness`): new opt-in flag
`SHM_CODE_FLAG_ADAPTIVE3 (1u << 7)`. For frames the built-in pre3 path does
not cover (tight ROI, huge frames), decode a 1/3 box-average layer first
(GlobalHistogram+denoise, then LocalAverage+denoise - same recipe as pre3);
on a miss the legacy path runs exactly as before. Ignored with FAST (single-
pass contract preserved). Like pre3 it is first-pass-wins for multi-symbol
frames (L5) - documented in shm_api.h. Flag off = byte-identical legacy.

**Gate** (E1 re-run with adaptive3 mode, `dm_exp_e1_crop.py`):

| crop variant | default (flag off) | adaptive3 |
|---|---|---|
| +5% (175 px) | 66/159 @ 24.6 ms | **156/159 @ 0.28 ms** |
| +10% (191 px) | 69/159 @ 26.3 ms | **159/159 @ 0.30 ms** |
| +25% (239 px) | 81/159 @ 32.6 ms | **156/159 @ 0.34 ms** |
| +50% (319 px) | 105/159 @ 53.2 ms | **159/159 @ 0.43 ms** |
| +100% (477 px) | 153/159 @ 2.5 ms | **159/159 @ 0.66 ms** |
| code on 1920x1080 | 150/159 @ 18.7 ms | **153/159 @ 4.7 ms** |

Tight ROI goes from "half the codes at 25 ms" to "all but one at 0.3 ms" -
better than the full-frame default (53/54 @ 1.5 ms) on both axes. The 3 misses
at +5% are quiet-zone artifacts of the harness crop (quad bbox + 5%), not
engine misses. p95 spikes (up to 81 ms) are the few miss frames falling
through to the legacy path - i.e. today's cost, only for frames that need it.
Default-mode numbers and the 53/54 full-frame reference are unchanged from
the pre-change run: flag-off behaviour verified. API test 134/134 (the
reserved-bit case moved off 1<<7); core shm_test 0 failures.

**E4-lite covered**: E1 hits require payload equality with the full-frame
reference (not just "decoded something"), across three modes - 0 payload
disagreements observed (reviewer L4 spot-check).

## 18. One DLL: release/r1-merge integration + E5 multi-code (2026-12-21)

**Merge** (reviewer merge plan): `release/r1-merge` = fast-forward of
`feature/dm-real-robustness` + clean merge of `feature/ocr-ocv` (no conflicts -
the tracks touch disjoint files). Single `shm.dll` (worktree `merge_r1`,
build `build_merge_r1`) passes every gate:

| Gate | Merged DLL |
|---|---|
| shm_test (core shape match) | 0 failures |
| shm_code_api_test | 134/134 |
| shm_ocr_test (pkg_mix3) | 47/47 |
| pattern engine | 15/15 |
| exports | strict superset of both branches (32; shm_find + shm_ocr_verify + shm_code_decode/verify all present) |
| real OCR (33) | exact 5 / concat 14 / contains 18 |
| OCV @ CONFUSABLE+0.72+0.60 | 67/83 lines, 20/33 images |
| cross-product negatives | 0/247 false-PASS |
| DM (54) default | 53/54 @ 2.0 ms med / 5.5 ms p95 |
| DM FAST | 27/54 @ 0.7 ms |
| payload parity default-vs-FAST | 0 disagreements (E4/L4) |

**E5 - multi-symbol frames** (`ocr/bench/dm_exp_e5_multi.py`): 45 synthetic
two-up frames (15 easy+easy, 15 easy+hard, 15 hard+hard; codes pasted on a
1280x800 canvas, max_results=4). Result: **default and adaptive3 identical -
36/45 both-payloads, 9 one, 0 zero.** ADAPTIVE3's first-pass-wins behavior
(L5, documented in shm_api.h) costs nothing on this set; the 9 partials are
the hard codes' standalone difficulty, not a mode regression.

---

## 13. Phantom-tail trim in the CTC decode (2026-12-20)

**The defect.** The variant experiment on the 82 pipeline-domain strips
(probes `dedot_probe.py` / `tail_probe.py` / `tail_safety.py`, temp) showed
most baseline recognizer errors are **phantom tails**: `OK9`, `ASI9`, `1500`,
`8900` — a trailing char the CRNN hallucinates when the last glyph sits at the
crop edge. Those emissions carry low per-char softmax prob (observed
0.16–0.47) while real chars sit >= 0.9. Morphological de-dotting was tested
and **rejected** (all close/dilate variants <= raw); only unsharp mask helped
(43→49/82), and it became redundant once the tail fix landed.

**The fix** (`ocr_read.cpp`, manifest key `rec_tail_trim`, default 0 =
legacy). The greedy decode now records each emitted char's emission prob;
when `rec_tail_trim > 0` it drops trailing emitted chars with prob <
threshold (keeping >= 1 char) and recomputes `line.conf` from the survivors.
The default path is byte-identical (suite unchanged at 45/47 with the flag
off). Verify is covered automatically: its fast path reads the trimmed
`line.text`, and the constrained decode scores on raw logits. Packaged via
`make_package.py --rec-tail-trim`.

**Proxy (82 strips, zero extra inference):**

| rule (raw) | exact | rescue | break |
|---|---|---|---|
| no trim | 43 | — | — |
| trim prob < 0.40 | 55 | 12 | 0 |
| **trim prob < 0.50** | **57** | **14** | **0** |
| trim prob < 0.60 | 54 | 15 | 4 |

T=0.50 is the peak with zero breakages; sharpen-on-top adds nothing after
trimming (57 vs 57), so the confidence-gated variant cascade was **not
shipped** — the trim alone captures the gain.

**End-to-end gates (flag on = 0.5):**

| gate | before | after |
|---|---|---|
| real OCR exact/concat/contains | 5/12/14 | **5/14/18** |
| OCV lines / images @0.72 | 67/83, 20/33 | 67/83, 20/33 (hold) |
| false-PASS (247 wrong-code) | 0 | 0 |
| suite (flag off / on) | 45/47 | 45/47 / **46/47** (glare drift gate recovers: 84%→88%) |
| medium CER (drift gate, still fails) | 0.1333 | 0.1273 |
| pattern | 15/15 | 15/15 |

**Adopted:** champion `pkg_mix3` manifest now carries `rec_tail_trim: 0.5`;
the DLL default stays OFF (legacy packages byte-identical). Artifacts
regenerated with the trim: per-folder OCR CSVs and the `_OCV` evidence pack.

---

## 14. Near-miss negatives: the false-PASS claim does NOT hold for wrong-lot codes (2026-12-20)

**Trigger.** An external review of the pushed branch (Claude, repo-text only)
predicted from `ocr_verify.cpp` that the mean-of-positions evidence score can
be fooled by a single wrong character: a 6-char code with five chars at 0.97
and one at 0.05 scores 0.82 > pass 0.72. The 247 cross-product negatives never
tested this (every character differs there, so the mean is naturally low). The
review's falsification test (P0.1) was run the same day; **the prediction is
confirmed.**

**Harness** (`ocr/bench/ocv_nearmiss.py`): for each of the 83 labeled lines,
verify single-edit mutations of the true string against the SAME image (correct
verdict = NOT PASS): digit->digit and letter->letter substitutions at each
position, the observed dot-matrix confusions 0/8/9, 1/7, 5/6, adjacent
transpositions, deletions, digit insertions. Confusable-policy-equivalent
mutations are excluded when 0x2 is on. Raw per-case rows:
`%TEMP%\ocv_nearmiss_raw.json`.

**Result at the adopted operating point (CONFUSABLE + 0.72 + 0.60):**

| family | false-PASS | total | worst score |
|---|---|---|---|
| sub_num (digit->digit, the wrong-lot case) | 28 | 1188 | **99.2** |
| sub_alpha | 15 | 2375 | 93.1 |
| trans | 0 | 140 | 67.2 |
| del | 160 | 218 | 100.0 |
| ins | 460 | 2968 | 99.4 |
| **total** | **663** | **6889** | |

Mechanism split: 485/663 are **dilution** (the engine's own reading equals the
TRUE string - it had the right answer in hand and still PASSed the wrong
expected string); 25 are recognizer misreads; 153 mixed (phantom-tail logits).
Median false-PASS score ~80, worst 99.2 -> **no pass_thresh can fix this**
(>0.99 would zero coverage).

**Root causes (all in the evidence design, not the model):**
1. mean-of-positions dilutes one weak position (the review's Finding 1);
2. CTC blank-skipping lets the forced path SKIP the disagreeing glyph:
   `890` vs expected `800` scores 98.3 because dot-matrix 9-glyph edge frames
   carry real probability for 0, so both 0s find supporting frames and the 9
   is blanked;
3. subsequence embedding: a shorter expected string embeds in a longer strip
   with score 100 (`A` vs `AH`) - no penalty for unexplained ink;
4. phantom-tail logits still feed the constrained decode (`8905` strip PASSed
   `895` at 99.2).

**Consequence.** The headline "0/247 false-PASS, 5.6 pts margin" is valid ONLY
for cross-product negatives and must not be presented as wrong-lot safety.
Until the scorer is fixed, the honest statement is: assistive OCV; near-miss
false-PASS ~1.2% on same-length substitutions, higher on length-changing edits.

**Fix direction (review P0.2, endorsed):** replace `mean_pos` behind a
default-OFF manifest key with (a) CTC posterior P(expected|strip) via the
forward algorithm, (b) competitor margin vs the recognizer's best free reading
(1-edit neighbors), and (c) free-reading consistency: PASS requires the expected
string to also be the top free reading - which kills the del/ins embedding
class outright. The near-miss harness becomes a CI gate (must be 0 at the
shipped operating point).


---

## 19. L5 multi-symbol merge + L7 buffer bound (2026-12-21, release/r1-merge)

**L7 (reviewer finding, grow-only thread_local buffers).** The 1/3 box layers
reused a thread_local vector that only ever grew: a thread that once scanned a
huge frame pinned that memory forever. Fixed in `downscale_box3`: release the
cache when its capacity exceeds max(4x this call, 8 MB). Behavior-neutral,
no measurable cost (one malloc on the transition).

**L5 (first-pass-wins) - E5 was blind to it, new experiment proves the gap.**
E5 used a 1280x800 canvas: that frame is pre3-eligible, so ADAPTIVE3 was a
no-op and the test could not show the gap. The gap lives on sub-500 px frames
(the adaptive path). `dm_exp_l5_merge.py`: frame 420x420 with (a) a real
dot-matrix crop the 1/3 layer fuses and (b) a dense clean QR that decodes at
full resolution but fails at 1/3 (preconditions asserted per frame).
Measured: **default 20/20 both payloads, ADAPTIVE3 0/20** - the layer found
the DM, first-pass-wins, and the QR was lost.

**Fix: conditional merge.** If the layer finds fewer symbols than
max_results, the full-resolution standard passes now also run and their
results union with the layer's (dedup: same payload, quad centers within
16 px). The single-code dot-matrix rescue sweeps stay gated on a full miss -
the layer is strictly stronger on that domain (E2: 53/53) and running them
would give back the entire latency win. If the layer satisfies max_results
outright, first-pass-wins still applies. `shm_api.h` contract text rewritten
to match.

Post-fix measurements (merged build):

| Case | before | after |
|---|---|---|
| L5 two-code frame (max_results=4) | ADAPTIVE3 0/20 both | **20/20 both** (gap 0) |
| E1 tight crops m25, max_results=1 | 0.28 ms med | **0.15 ms med** (pure fast path kept) |
| E1 m100, max_results=1 | 0.33 ms | **0.33 ms** |
| E1 m25, max_results=4 | 0.28 ms (but incomplete) | 2.79 ms, complete (default: 35.8 ms) |
| E1 canvas1920, max_results=1 | 4.7 ms | **4.0 ms** (153/159 vs default 150/159) |
| E1 canvas1920, max_results=4 | 4.7 ms (incomplete) | 26 ms, complete (default 18.4 ms, 150/159) |

Station guidance: single-code ROIs pass max_results=1 and keep the pure fast
path; multi-symbol callers get completeness at 2-4 ms on tight crops (still
10-20x faster than default).

**New committed harnesses.** `dm_exp_l5_merge.py` (the gap + regression
evidence); `dm_real_full.py` - the DM headline gate finally gets a committed
harness: **53/54 @ 1.52 ms med / 4.10 p95** default, **27/54 @ 0.67 ms**
fastDM, adaptive3 53/54 @ 1.43 ms (full frames are pre3: flag is a no-op,
identical hit set - as designed).

**API tests 134 -> 144**: 7 ADAPTIVE3 contract tests (small-frame decode,
FAST/NO_DOWNSCALE/PURE interactions, pre3 no-op, tight-ROI quad mapping) +
3 merge tests (two-code frame default, ADAPTIVE3 merge returns both, merged
quad in source coordinates). All gates re-run on the rebuilt merged DLL:
core 0 fail, api 144/144, probe 60/60, grade 30/30, pipeline 26/26, baseline
synthetic 144/144, ocr suite 47/47, E5 36/45 unchanged, E3 0 false decodes.


---

## 20. Scorer audit, merged-build reproduction, raw-JSON + gate runner (2026-12-21)

**Margin-scorer audit (suspected CONFUSABLE/wildcard interaction): clean.**
The margin DP runs on pattern_allowed(pat) - per-position class masks - and
parse_pattern() expands confusable partners INTO those masks at parse time
(pattern.cpp expand_confusable) whenever SHM_OCV_FLAG_CONFUSABLE is set. So a
free reading of O against an expected 0 sits inside the allowed set and the
margin is >= 0 by construction - no false blocks. Wildcard patterns are not
fixed-length, skip the constrained path entirely (use_c), and the margin never
applies to them. The -11 recall lines at delta 1.0 remain the documented
model-bound effect, not a scorer defect.

**Merged-DLL reproduction of the margin calibration (completes sec 18):**
near-miss legacy 663/6889, near-miss at delta 1.0 **74/6889**, recall
**56/83 lines, 15/33 images** - identical to the OCR-branch numbers. The
one-DLL merge is scorer-neutral in both flag states.

**Per-run raw JSON (reviewer rule: no reported number without raw evidence).**
ocv_real_eval.py, ocv_real_neg.py and real_eval.py (ocr leg) now dump full
per-check raw JSON next to their summaries (ocv_nearmiss.py already did):
every line/check with state, score, mismatches, actual text, plus the run
configuration (dll, pkg, flags, thresholds).

**run_gates.py: one-command release gate matrix.** Runs pattern 15/15, ocr
suite 47/47, real OCR 5/14/18, OCV 67/83+20/33, cross-neg 0/247, near-miss
legacy 663 and (with --margin-pkg) near-miss margin 74, each PASS/FAIL against
the shipped operating point; exit code for CI. Verified **7/7 green** on the
merged r1-integration build. Thresholds are documented baselines - re-baseline
only with a written rationale, same rule as the suite CER gate.

**Harness robustness:** real_eval.py now skips non-image entries (the OCR
folders gained json sidecars and Line/ crop subfolders) instead of printing
imread warnings. First run_gates run exposed a gate-regex bug of my own
(matching a per-folder line instead of the overall one) - fixed and re-green.

**Post-change equivalence proof + pack refresh.** parity_old_new.py dumps every
real-image result (54 DM x {default, FAST|DM, ADAPTIVE3, ADAPTIVE3|FAST}:
payloads + quads; 33 OCR: read lines + conf + verify verdicts/scores at 0 and
0x2) for two DLLs and diffs the JSON. Run pre-L5/L7 pack DLL vs current merged
build: **0 diffs** - the L5 merge, L7 bound and collect-refactor are provably
behavior-neutral on all real frames (all single-code; the merge only fires on
partial multi-code hits). Release pack rebuilt from the current binary and
re-validated by pack_smoke (DM payload both modes, OCR AH conf 0.98). Exports
re-verified against shm_api.h: 32 declared = 32 exported, none missing, none
extra. Remaining suites re-run post-rebuild: matrix 144/144, ab unchanged
(156/160 classical, 159/160 ai), stress 140/140, vision-stress PASS.
