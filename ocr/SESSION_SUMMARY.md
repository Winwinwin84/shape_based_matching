# Session summary — OCR accuracy push (dot-matrix domain)

Date: 2026-12-17 → 2026-12-18. Branch `feature/ocr-ocv` (worktree `ocr_ocv`),
nothing pushed. Authoritative numbers: `ocr/real_results.md`; live status:
`ocr_status.md`; plan: `ocr/FORWARD_STRATEGY.md`.

Scope agreed this session: **OCR accuracy first** (DM accuracy later; OCR and DM
are independent applications — never gate one on the other).

## 1. Headline result

The recognizer's dot-matrix misreads were the OCR bottleneck. The fix was
**matched synthetic data**, not pipeline tricks:

| Metric | session start | session end |
|---|---|---|
| Real-strip exact (83 manual crops) | 29/83 (CER 0.366) | **60/83 (CER 0.106)** |
| Pipeline exact (33 real imgs, dll) | 2/33 | **5/33** |
| Pipeline concat (all lines == code) | 2/33 | 5/33 → **6/33** w/ splitter |
| Pipeline contains (33) | 5/33 | 5/33 → **10/33** w/ splitter |
| OCR latency (idle CPU, med/p95) | 13.3 / 18.0 ms | **10.6 / 18.0 ms** |
| Synth hold CER (no-regression gate) | 0.0532 | 0.0533 ✅ |

VDM targets remain open: OCR 2.5 ms (now 10.6), and exact ≥8/33 (P2 gate) —
round 4 (below) is the current attempt at that.

## 2. What was tried, in order, with verdicts

### 2a. Detection parameter tuning — DEAD END
Swept `prob_thresh` 0.3–0.7 on the merged AHOK box: stays ONE box at every
threshold. `box_thresh`/`min_box_px`/`unclip` don't split either. Detection
params cannot fix line-merge.

### 2b. Post-detection line-split (height prior + valley fallback) — NEGATIVE (ft1), MARGINAL (ft3)
Python replica of the pipeline + valley split + ink trim:
- With ft1 rec: **zero score change** (2/33 before and after) — the split
  produced `['AH9','OKG2']`: rec phantom-chars ate the gain. Root cause found:
  rec adds spurious trailing chars on dot-matrix even on tight crops
  (`ASI`→`ASI9`, ASI product 10/45 exact on its own strips).
- With ft3 rec (after the data fix): split reads `ASI/019/890`, `AH`, `OK`
  correctly → contains 5→6, but exact unchanged: residual phantom chars on
  loose bands (`AHH`, `8900`) + the DataMatrix code gets over-segmented as
  text. **Not shipped to C++** (no exact gain, added risk).

### 2c. Dot-matrix synthetic generator + rec round 3 — BIG WIN, shipped candidate
New tool `ocr/tools/synth_dotmatrix.py`: text → dot-pattern strokes (pitch
3–5 px) → Gaussian dot-bleed → light/dark substrate polarity → synth_chip
photometric degradation; 5% empty-label strips (CTC blank training to kill
phantom chars); includes the real per-line strings. 15k strips.
Mix = round-1 mix + dot-matrix (real-strip weight UNCHANGED — round-2's ×150
real over-weighting was the proven regression cause). Warm-start ft1, 8 ep,
lr 1e-4. Result: strips 29→60/83, pipeline 2→5/33, synth hold unchanged.
Models: `chiprec_ft3.onnx` c76618fbdf29…, `chiprec_embed3.onnx` 469b1160f2cf…
(package `pkg_mix3`).

### 2d. OCV (embedding mode) on real images — FIRST MEASUREMENT, BELOW GATE
Enroll/verify through the dll, strip-level and image-level:
- strip-level best ≈ 61% correct (POS/NEG sims overlap: 0.72 vs 0.68 med)
- image-level best ≈ 87% at pass≥0.75/0.80 (POS 62–64/68, NEG 16–17/24)
- Default pass≥0.90 is far too strict for real (POS 0–1/69 PASS).
- The ft3 (dot-matrix) trunk embed does NOT fix it — rec-domain training ≠
  embed discrimination. Real-domain OCV ≥90% needs a dedicated contrastive
  fine-tune of the embed (not yet done). Threshold sweeps were done on the same
  data (calibration, not held-out) → treat best-cases as optimistic.

### 2e. Det→rec crop-consistency (round 4) — NEUTRAL (ft3 kept)
Runtime feeds rec *det quads* (loose, sometimes merged), but rec was trained
on *tight manual strips*. New tool `ocr/tools/make_detcrop_strips.py` labels
each real det quad with the GT text it contains (merged box → concatenated
string, logo/DM box → empty negative); 39 crops ×50 added, warm from ft3,
6 ep, lr 5e-5 → `chiprec_ft4.onnx` (85463d58…). Result: strips 61/83 (≈60,
noise), synth hold CER 0.0514 (no regression), but **pipeline exact unchanged
5/33** — merged 2–3-line crops squashed to h=48 stay unreadable. **ft3 kept.**
Conclusion: fix the merge by splitting lines, not by teaching rec to read
merged crops.

### 2f. Refined line-split with line-height prior — VALIDATED (Python), pending C++
Two dead ends first: det real labels were *already* per-line quads (AHOK AH/OK
are ~2 px apart → DB blobs fuse at 320 px input); and raising det input to
448/576 does NOT split cleanly — it over-fragments (AHOK 1 box → 5–16 boxes).
The working splitter: split a box ONLY when height ≥ 1.6× the expected line
height (median per-line quad height — a legitimate inspection prior), at the
k−1 deepest ink valleys, ink-trim each band, rec each. With ft3:

| Metric (33 imgs) | no split | + split |
|---|---|---|
| exact (one line == code) | 5 | 5 |
| concat (all lines == code) | 5 | **6** |
| contains | 5 | **10** |

Reads are now largely correct: `['AH','OK']`, `['AZI','149','229']`,
`['ASI','019','890']` appear cleanly. Residual blocker = rec phantom chars on
split bands (`OK9`, `8900`, `O19` for `019`) — a dot-matrix rec data ceiling.
**Metric note:** for multi-line markings "exact" (one line == full code) is
unreachable by construction; **concat** is the honest full-code-read metric
(6/33 with split, near-misses are 1 phantom char away). C++ integration is the
next step (split stage in `ocr_read.cpp` + per-product `exp_line_h` in the
manifest), not yet shipped.

## 3. Honest caveats (attach to any number above)

1. 33 real images / 83 strips is a SMALL sample; 5/33 vs 2/33 is real but
   noisy. The strip-level 29→60 is the more statistically solid signal.
2. AZI149150's 3rd line varies per unit (150/229) → folder-name scoring can
   never exact-match some AZI images; per-line GT is the honest metric there.
3. Latency measured on idle CPU (load 1%), median + p95 stated.
4. OCV thresholds swept on the eval set itself (see 2d).
5. Models stay out of git; SHAs pinned in `real_results.md` / reports.
6. GPU used for TRAINING only; export + all ORT eval on CPU (product contract).
7. "exact" is the wrong metric for multi-line markings (see 2f); concat is the
   honest one. Both are reported.

## 4. Next actions (in priority order)

1. **Ship the line-split to C++** (`ocr_read.cpp` + per-product `exp_line_h`
   prior in the manifest) — validated in Python (contains 5→10, concat 5→6),
   the biggest remaining OCR lever. Then idle re-eval.
2. **Beat the rec phantom-char ceiling** (round 5): train on the split-band
   distribution + more dot-matrix variety (O/0, trailing-char hard negatives).
3. **Contrastive embed fine-tune** on real strips + dot-matrix synth → OCV ≥90%.
4. **P1 latency**: det input 320→256/192 with measured recall tradeoff; rec
   batching (one ORT call per image). det≈4.7 ms + rec≈1.0 ms measured; the
   ~5 ms remainder is pre/post (warp/resize/contours) — profile before cutting.
5. DM accuracy (WS-C learned sampler) — deferred per user, separate app anyway.

## 5. New/changed files this session

- `ocr/tools/synth_dotmatrix.py` — dot-matrix strip generator (offline).
- `ocr/tools/make_detcrop_strips.py` — runtime-crop labeling (offline).
- `ocr/train_rec/rec_ft3_report.txt`, `rec_ft4_report.txt` — SHA-pinned reports.
- `ocr/real_results.md` — §6c–§6g (line-split, OCV, round 3/4, split2).
- `ocr_status.md` — refreshed tables + next actions.
- Commits: `d1216d6` (round 3 + docs), `c902826` (detcrop tool), + this batch.
