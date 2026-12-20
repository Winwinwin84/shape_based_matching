# OCR/OCV project status — real-sample validation in progress

Last updated: 2026-12-21 ~12:00 — **pushed to origin** (`feature/ocr-ocv`,
`feature/dm-real-robustness`, `release/r1-merge` + tag `r1-integration`).
New this round: DM **L5 multi-symbol merge** (ADAPTIVE3 partial layer hit now
unions with the full-res passes; gap proven 0/20→20/20, single-code stations
keep the 0.15–0.33 ms fast path, §19); **L7** thread_local buffer bound; code2d
API tests 134→144; margin scorer audited clean for CONFUSABLE/wildcard
interaction (§20); all harnesses dump per-run raw JSON; **`ocr/bench/run_gates.py`
one-command gate matrix — 7/7 green on the merged DLL** (§20). Previous round:
two external reviews (OCR/OCV + DM/QR) incorporated; responses in
`review/RESPONSES.md`.
Near-miss false-PASS harness (`ocr/bench/ocv_nearmiss.py`: single-edit
mutations of the true strings — legacy scorer **663/6889 false-PASS @ 0.72**,
§14); P0.2 fix shipped behind manifest key `rec_verify_margin` (default 0 =
legacy byte-identical): CTC forward-posterior competitor margin, recommended
delta 1.0 → false-PASS **663→74 (−89%)** at −11 lines recall; residual FAs
and recall cost are model-caused (FA=0 needs W1 retraining) — §16.
DM Phase-0 experiments E1/E2/E3 (§15) confirmed the tight-ROI trap
(tight ROI: 22/53 @ 25 ms vs 53/54 @ 1.5 ms full-frame); P1-C fix shipped on
`feature/dm-real-robustness`: `SHM_CODE_FLAG_ADAPTIVE3` → tight ROI
**156/159 @ 0.28 ms**, flag-off byte-identical (§17). Previous: phantom-tail
trim shipped in the CTC decode:
manifest key `rec_tail_trim` (default 0 = legacy byte-identical; champion
`pkg_mix3` now sets 0.5) drops trailing emitted chars whose emission prob <
threshold — proxy 43→57/82 strips (14 rescues, 0 breakages), real OCR
**5/12/14 → 5/14/18**, OCV holds, suite with flag on recovers the glare drift
gate (46/47). De-dotting + variant-cascade experiments rejected (§13).
Previous: OCV candidate-selection + reporting fix:
`shm_ocr_verify` now scores every candidate line against the expected pattern
(best-support wins) instead of testing one highest-confidence line, so `actual`
/`score` describe the string asked about and REJECT/FAIL/PASS stay distinct.
OCV real correct lines **46/83 → 67/83**, images all-PASS **12/33 → 20/33** at
the **adopted operating point CONFUSABLE + pass 0.72 + reject 0.60**
(0/247 false-PASS, 5.6 pts margin to the worst wrong-code negative, cost
< 1 ms) — threshold swept and margin-analyzed in `real_results.md` §12.
Speed
phase done: leg is model-bound (det 8.8 ms + rec 2.5x2.7 ms);
verify-logits-reuse + vectorized blobs shipped; det-shrink/quantization/
batching measured & rejected (§11). User labelme GT ingested (33/33, 83 lines,
0 diffs); rec ft7/ft8 on true pipeline-domain strips still regress end-to-end —
retraining awaits the user's larger labeled batch (§10). DM: pre3 fast path
(`feature/dm-real-robustness`) default 53/54 at ~2.1 ms med /
4–5 ms p95, FAST 27/54 @ 0.7 ms; new opt-in `SHM_CODE_FLAG_ADAPTIVE3` fixes
the tight-ROI trap (§17). All branches pushed to origin.

## Current state

| Item | Value |
|---|---|
| Branch (this work) | `feature/ocr-ocv` (worktree `ocr_ocv`) |
| DM robustness branch | `feature/dm-real-robustness` @ `7a4b659` (worktree `release_r1`, off `release/r1-merge`) |
| Release | `release/r1-merge` @ merge of both tracks — **one DLL** (core+code2d+ocr), all gates green (`real_results.md` §18); tag **`ocr-v1.0.0-synth`** predates it |
| Real OCR samples | `D:\OpenCode\Projects\BitmapAI\Image\OCR` (33 imgs, 4 products) |
| Real DM samples | `D:\OpenCode\Projects\BitmapAI\Image\Datamatrix` (54 imgs) |
| Results tables | `ocr/real_results.md` (authoritative, kept current) |
| Reviewer pack | `review/` (self-contained project/status/bottlenecks per track, for outside review) |
| Training device | RTX 4060 Laptop (torch 2.14.1+cu126); export + ORT eval on CPU |
| Candidate package (real domain) | `pkg_mix3`: textdet_ft + **chiprec_ft3** + embed3 |

## Real-sample results (vs VDM target: OCR/OCV ~2.5 ms, DM ~2 ms)

| Leg | Baseline (synth-trained) | ft1 | **ft3 (dot-matrix, current best)** |
|---|---|---|---|
| OCR exact (33 imgs) | 0/33 | 2/33 | **5/33** (splitter v3 + tail trim: concat **14/33**, contains **18/33**) |
| OCR real-strip exact (83) | 1/83 | 29/83 | **60/83** (CER 0.106); proxy 82 strips: 43→**57/82** with `rec_tail_trim=0.5` |
| OCR contains (33) | — | 5/33 | 5/33 → **18/33** w/ splitter v3 + tail trim |
| OCV verify (real) | — | — | **67/83 lines, 20/33 imgs** (CONFUSABLE+pass 0.72, 0/247 cross-neg; near-miss FA 663 legacy → **74** w/ `rec_verify_margin=1.0`, §16) |
| DM decode (54 imgs) | 29/54 | 37/54 (rescue chain, zxing 2.3.0) | **53/54** (zxing-cpp 3.2.2 + pre3, `734bb8e`) |
| DM latency (idle CPU, default) | 4.4/136 ms (2.3.0) | 13.2/56 ms (3.2.2) | **~2.1/4–5 ms** (DM-only 1.4/3.7 ms) |
| DM FAST path (idle CPU) | 27/54 @ 2.7 ms | 27/54 @ 2.8 ms | **27/54 @ 0.7 ms** (single-pass by design) |
| OCR latency (idle CPU) | — | 13.3/18.0 ms | **10.6/18.0 ms** |

Full per-run numbers, latency, and caveats in `ocr/real_results.md`.

## What was done on real data

1. **Labeling** — 33 manual text-block rects + 83 row-split strips
   (`ocr/tools/real_manual_boxes.json`), visually verified per folder. AHOK
   originals are UPRIGHT (earlier 90CW assumption was rotated glyphs).
2. **Det fine-tune** — `textdet_ft.onnx` (f11e459e…): synth val recall 0.8147 vs
   0.8114 baseline (no regression); localizes real text blocks tightly.
3. **Rec fine-tune round 1** — `chiprec_ft.onnx` (c6c20675…): real-strip CER 0.745→0.288,
   exact 1→29/83; synth no regression. Round-2 (real ×150, 20 ep, lr 3e-4)
   improved synthetic (hold CER 0.051) but REGRESSED real (strip CER 0.482,
   pipeline exact 0/33) → round 2 is a dead-end.
3b. **Rec fine-tune round 3 (dot-matrix) — current best** — `chiprec_ft3.onnx`
   (c76618fbdf29…): added a customer-matched **dot-matrix synthetic generator**
   (`ocr/tools/synth_dotmatrix.py`, 15k strips, both polarities, 5% empty-label
   negatives) to the round-1 mix (real weight unchanged). Real-strip exact
   **29→60/83** (CER 0.366→0.106), pipeline exact **2→5/33**, synth hold CER
   unchanged (0.0533). Warm-start from round-1, 8 ep, lr 1e-4. This is the
   single biggest real-data win — confirms the "matched data, not epochs" thesis.
4. **DM rescue chain** (`code2d/code_decode.cpp`, branch `feature/dm-real-robustness`)
   — on first-pass miss (not FAST): 2x upscale → CLAHE+2x → pitch-matched closings.
   Real DM 29→37/54, payload disagreements 0, FAST unchanged.
5. **code2d real detector** — self-labeled 37 ECC-valid quads (`selflabel_real.py`),
   `detector_real.onnx` (17ab2dd0…): synth eval 152/152, 0 FP, no regression.
6. **DM latency pre3 path** (`734bb8e`, tests `7a4b659`, 2026-12-19) — build
   zxing's 1/3-size pyramid layer once and scan it with `tryDownscale=false`:
   GH+denoise → LA+denoise → close3+LA+denoise → bounded full-res single-layer
   fallback; FAST stays one LA pass. Default median 13.2→~2.1 ms, p95 56→4–5 ms,
   53/54 and 0 payload disagreements; legacy path kept for small/PURE/
   NO_DOWNSCALE/multi-layer frames. Details: `ocr/real_results.md` §9.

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

## Progress 2026-12-18 — rec round-3 shipped candidate

- Rec round-3 (dot-matrix synth) is the current best: pipeline exact 5/33,
  real-strip 60/83, latency 10.6/18.0 ms idle. Candidate package `pkg_mix3`.
- Line-split prototype re-tested with ft3: lifts contains 5→6 but not exact
  (residual phantom chars + DM-code over-segmentation) → NOT shipped to C++.
- OCV (embedding mode) measured on real images for the first time: image-level
  best 87%, strip-level best 61% — below the 90% gate; the rec-domain embed does
  not transfer, needs a dedicated contrastive embed fine-tune on real strips.

### Next actions (forward strategy P2/P3)
1. **Push OCR exact ≥8/33**: the blockers are now specific — (a) AHOK two-line
   merge (split helps but over-segments), (b) phantom chars on det-crops looser
   than training strips, (c) DataMatrix code read as text. Highest-value: a
   det-crop-consistency fine-tune (train rec on det-cropped real strips, not
   just tight manual crops) + more dot-matrix variety.
2. **OCV ≥90% path**: contrastive (triplet/arcface) fine-tune of the embed on the
   83 real strips + dot-matrix synth; enroll multiple references per text.
3. **P1 latency** (idle CPU): det input 320→256/192 (measure recall tradeoff),
   rec batching (one ORT call per image). Already at ORT_ENABLE_ALL/default
   threads (no win there). det/rec profiler `dbg1/ocr_profile.py` (temp).
4. **WS-C** (DM learned sampler) deferred per user: OCR accuracy first, DM later.

## Honest limitations (do not present numbers without these)

1. **OCR real accuracy improved but still low** (5/33 exact). The dot-matrix
   round-3 rec fixed most phantom-char misreads on tight strips (60/83), but
   full-image exact is capped by det line-merge, looser det-crops than training
   strips, and the DataMatrix code being read as text. 33 real images / 83
   strips is a small domain sample — synthetic realism is the main lever.
2. **RESOLVED: the 16 stubborn DM codes were a zxing-cpp VERSION limit.** The
   vendored engine upgrade 2.3.0 → 3.2.2 (`08eaf21`, `feature/dm-real-robustness`)
   decodes 53/54 — the 3.x DM reader handles the sparse dot-matrix grids that
   2.3.0's grid sampler rejected (no learned decoder needed after all). Only
   `113715.87_Fail_Im1.2DID_Cap2_B.png` remains (phone fails on it too).
   Per-image table: `Image\Datamatrix\decode_results.csv`.
3. **DM reaches VDM parity; OCR latency still open.** DM pre3 path is ~2.1 ms
   default med (target ~2 ms) and 0.7 ms FAST, p95 4–5 ms, worst miss ~27–
   42 ms (bounded). `NO_DOWNSCALE`/`PURE`/small legacy path remains slow by
   design. OCR engine is 10.6 ms med vs 2.5 ms target — needs smaller det
   input / ROI / ORT graph opts. All latency re-measured on idle CPU.
4. **Filename `Fail_<reason>`** = rejected by OTHER inspection tests
   (contamination/edge chip/mold void), NOT unreadable markings — every miss is
   an engine failure, not a bad sample (see `real_results.md` §0).
5. GPU pack script ready but untested (no CUDA ORT runtime tree; runtime stays CPU).

## Remaining follow-ups

- OCR real accuracy: dot-matrix synth (round-3) worked — add MORE variety and a
  det-crop-consistency fine-tune; collect MORE real labeled strips if available.
- OCV: contrastive embed fine-tune on real strips to reach ≥90% (currently 87%).
- OCR latency toward VDM parity (det input size / ROI / rec batching) — currently
  10.6 ms vs 2.5 ms target.
- Decide merge of `feature/dm-real-robustness` into release branch; whether to push.
- `feature/shm-dll-api` NOT fast-forwarded (main worktree dirty `line2Dup.cpp`).

Historical session detail (data recipes, gotchas, chain commands): git history
of this file + `ocr/DATASET.md` + `ocr/USAGE.md` + `ocr/real_results.md`.
