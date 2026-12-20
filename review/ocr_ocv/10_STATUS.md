# OCR/OCV — what we did and where we stand

All work on `feature/ocr-ocv` (this worktree). Full measurement log with every
experiment and number: `ocr/real_results.md` (§ references below). Roadmap:
`ocr/ocv_100pct_plan.md`.

## Headline state (2026-12-20)

| metric | start (synth models) | now |
|---|---|---|
| real OCR exact / concat / contains (33 imgs) | 0 / — / — | **5 / 14 / 18** |
| real-strip recognizer exact (83 strips) | 1/83 | **60/83** (CER 0.106) |
| OCV correct lines / images (CONFUSABLE+0.72+0.60) | 46/83, 12/33 @0.80 | **67/83, 20/33** |
| false-PASS on 247 wrong-code checks | 0 | **0** (5.6 pts margin) |
| functional suite / pattern | 47/47 (synth pkg) | **45/47** / 15/15 (see drift note) |
| OCR latency (idle CPU, median/p95) | 13.3/18.0 ms | **10.6/18.0 ms** (target ~2.5) |

## What we did (chronological, with outcomes)

### Models & training
1. **Det fine-tune** (`textdet_ft`): real text blocks localized tightly; synth
   val recall unchanged (0.8147 vs 0.8114). §"Det fine-tune".
2. **Rec fine-tune round 3 — the single biggest win**: added a
   **customer-matched dot-matrix synthetic generator** (`ocr/tools/synth_dotmatrix.py`,
   15k strips, both polarities, 5% empty-label negatives) → real-strip exact
   **29→60/83**, pipeline exact 2→5/33, synth hold unchanged. Confirms
   "matched data, not epochs". Champion package = `pkg_mix3`
   (textdet_ft + chiprec_ft3 + ocv_embed).
3. **7 further rec fine-tune attempts all REGRESSED the end-to-end 33-image
   run** despite better proxy metrics — including fine-tunes on true
   pipeline-domain strips. Retraining is parked until a larger labeled batch
   (~100+ images) exists. §10.

### Engine (C++)
4. **Line splitter v3** (`split_lines`): splits merged multi-line det boxes at
   ink valleys → contains 5→14.
5. **OCV verify rewrite** (`ocr_verify.cpp`): evidence is measured against the
   expected pattern on the best-supporting line (was: one highest-confidence
   line, which reported unrelated lines as `actual` and could theoretically
   false-PASS). Correct OCV lines **46→67/83**, images **12→20/33**, cost
   < 1 ms. §12.
6. **Threshold sweep + margin analysis**: adopted CONFUSABLE + pass 0.72 +
   reject 0.60 (API default stays 0.90). Worst of 247 negatives = 66.4. §12.
7. **Phantom-tail trim** (`rec_tail_trim` manifest key, default off): trailing
   CTC emissions with prob < 0.5 are dropped (they are the dominant error
   class: `OK9`, `ASI9`, `1500`). Proxy 43→57/82 with **0 breakages**;
   end-to-end OCR 5/12/14 → **5/14/18**; with the flag on the suite recovers a
   drift gate (46/47). §13.
8. **Speed phase** (done, §11): leg is model-bound (det 8.8 ms + rec ~2.7 ms
   per band). Shipped: verify-logits reuse, vectorized blob fills. **Measured
   and rejected**: det input shrink (accuracy collapse), INT8 quantization
   (2–3× *slower* in ORT CPU), rec batching (+3%, changes CTC decode), thread
   tuning.

### Tooling & evidence
9. Bench harnesses `real_eval.py` / `ocv_real_eval.py` / `ocv_real_neg.py` /
   `ocv_margin.py`; customer deliverables `real_dump.py` (per-folder CSVs) and
   `ocv_dump.py` (annotated OCV evidence pack with defect taxonomy
   `rec_char_confusion / rec_misread / legibility / no_match`).
10. Vendor research + roadmap (`ocr/ocv_100pct_plan.md`): what Halcon
    (per-character classifier + rejection class + `dot_print`), Cognex
    (trainable OCRMax/OCVMax, 10× error-budget validation rule, cascade),
    Matrox, Keyence, Zebra, IDS actually do; 7 gated workstreams W1–W7.

### Experiments run and REJECTED (so reviewers don't re-suggest them blindly)
- Morphological **de-dotting** (close/dilate before rec): all variants ≤ raw
  (39–42 vs 43/82). Only unsharp mask helped (+6) — and it went to zero once
  the tail trim shipped.
- **Confidence-gated variant cascade** (raw→unsharp): 56/82 < trim-alone 57/82,
  at 1.7× rec cost. Not shipped.
- `best_trunc` style length priors: catastrophic (12/82).
- INT8 / det-shrink / batching: see speed phase above.

## Known-good reproduction

```
suite (pkg_mix3):        45/47   pattern: 15/15
real_eval ocr:           exact=5 concat=14 contains=18
ocv_real_eval 0x2 0.72:  67/83 lines PASS-correct, 20/33 images all-PASS
ocv_real_neg:            false-PASS 0/247
```

The 2 failing suite gates are **documented model drift, not bugs**:
`CER < 0.12 on medium synthetic images` (pkg_mix3 0.1333 vs old pkg_final
0.0848) and `glare blob retains ≥85% of plain read` (84% vs 93%) —
`ocr/ocr_test.cpp:298/:417`. ft3 deliberately traded synthetic smooth-render
performance for real dot-matrix performance (real strips 1/83 → 60/83). Same
binary with `pkg_final` passes 47/47. With `rec_tail_trim=0.5` the glare gate
recovers (88%) → 46/47.
