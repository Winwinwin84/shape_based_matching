# OCR/OCV — bottlenecks, limitations, and where we want advice

Read `00_PROJECT.md` first. Numbers reproduce as in `10_STATUS.md`.

## B1. The data wall (dominates everything else)

- The real set is **33 images / 83 labeled lines / 247 cross-product
  negatives**. Every lever that could push accuracy further (rec retrain,
  det retrain, threshold recalibration, per-product calibration) needs more
  labeled real data; 7 fine-tune rounds on the current volume regressed
  end-to-end.
- The user is collecting a larger batch (~100+ images) and can also supply
  **deliberately degraded markings** (smudges, missing dots, fade) — until
  then, retraining and the statistical harness (W1) are blocked.
- **Advice wanted**: labeling schema (should we capture per-line quality
  grades / defect classes now?), pseudo-labeling protocol for unlabeled
  production images, active-learning ranking, and how much degraded-mark
  coverage is enough before recalibrating thresholds.

## B2. Statistical confidence for a "near-100% OCV" claim

- We reframed the target as **zero false-PASS at maximum coverage + a
  statistically bounded review bucket** (Clopper–Pearson: ~299 samples per
  class just to bound a 1% miss rate — we have 83/247).
- The margin to the worst of 247 negatives is **5.6 points** (66.4 vs pass
  0.72) — real but thin, and estimated on a small negative set. Below 0.68
  wrong codes start leaking (14/247 at 0.60).
- No structural prior exists in the codes (no check digit/date rule/MES
  value), so nothing outside the image can catch a false PASS.
- **Advice wanted**: is split-conformal risk control (planned W4.2) the right
  formalism at this sample size, or vendor-style "10× error-budget
  validation" (Cognex)? How do suppliers present a defensible near-100% OCV
  number to customers — what evidence do they actually show?

## B3. Recognizer residual errors are now mostly genuine legibility

- After the phantom-tail fix, remaining strip errors are faded/smeared glyphs
  where a human also hesitates. The error taxonomy in the evidence pack
  (`_OCV` pack, `defect_class` column): `rec_char_confusion`, `rec_misread`,
  `legibility`, `no_match`.
- **Advice wanted**: is a **second engine** worth it — Halcon-style character
  segmentation + per-character CNN with an explicit *rejection class*
  (planned W3.3, 4–5 d)? It gives per-character confidence for free and is
  the vendor answer for industrial marks. Alternative backbones (PP-OCRv5 rec,
  TrOCR) are listed in the plan but unproven on dot-matrix.

## B4. Detection granularity

- AHOK's two lines merge into one det box (recognizer then sees two lines in
  one crop); the DataMatrix code on the part is sometimes read as text; det
  crops are looser than training strips.
- Line-split v3 fixed most merges but over-segments elsewhere; it ships as a
  manifest option and is ON in the champion package.
- **Advice wanted**: cheap ways to suppress code-as-text false lines (the code
  region is detectable by the DM engine — cross-track gating?), and whether a
  **ROI fixture** (fixed camera ⇒ fixed marking position; W5.2) is worth
  implementing as an API-level ROI prior.

## B5. Latency is model-bound and 4× off target

- 10.6 ms median idle CPU vs ~2.5 ms VDM target: det 8.8 ms + rec ~2.7 ms per
  line band. Every cheap speed lever was measured and rejected on accuracy
  (det-shrink collapses accuracy, INT8 slower in ORT CPU, batching +3%).
- First `shm_ocr_read` after model load costs ~427 ms (ORT lazy first-Run);
  a warm-up inference in `load_model` would remove it (not implemented).
- **Advice wanted**: realistic paths to ~2.5 ms on CPU for det+rec of a 320 px
  frame — smaller trained-from-scratch det (we only need line blobs, not
  arbitrary text), rec width bucketing, or accepting the target only with an
  ROI fixture?

## B6. Honest caveats about current numbers

- **AZI folder GT artifact**: 4 of 7 AZI images are actually marked
  `AZI/149/229` (folder name says 150) → AZI concat ceiling is 3/7; visible
  in the CSVs. The 5/14/18 headline is therefore pessimistic on that folder.
- The 2 failing suite gates are model drift (synthetic-domain regression of
  the dot-matrix-tuned rec), documented in `10_STATUS.md`.
- Proxy metrics (strip CER) proved non-predictive end-to-end; only the
  33-image run counts. A reviewer will see small numbers — that is the
  honest state of the dataset, not cherry-picking.
- This branch's `shm.dll` is OCR-only; DM must be measured from the
  `release_r1` worktree build.

## Specific questions we would like answered

1. Given ~100 more labeled images + degraded marks: what is the highest-value
   training strategy — continued fine-tune of CRNN, per-character classifier
   with rejection class, or synthetic-defect augmentation (TextSSR/UnionST-style)
   of the existing dot-matrix generator?
2. How should `pass_thresh`/`reject_thresh` be set and *defended* at small N —
   conformal prediction, vendor error-budget rule, or per-product calibration
   tables in the manifest?
3. Is the zero-false-PASS + bounded-review-bucket framing the right commercial
   claim vs a raw read-rate number? What do Cognex/Keyence contracts actually
   guarantee?
4. Second engine (per-char CNN + reject class): worth 4–5 days here, or does
   the evidence-cascade over the existing CRNN dominate?
5. Anything we have not considered for dot-matrix specifically (learned
   de-dotting at this scale? super-resolution before rec? contrastive
   verification instead of CTC evidence?).
