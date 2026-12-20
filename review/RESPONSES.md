# Responses to the external reviews (2026-12-21)

Both reviews were acted on. This file maps each review item to what was done,
with measured numbers. Detailed write-ups live in `ocr/real_results.md`
(§14 near-miss finding, §15 DM E1/E2/E3, §16 posterior-margin scorer,
§17 ADAPTIVE3). Branches `feature/ocr-ocv`, `feature/dm-real-robustness`,
`release/r1-merge` are now pushed — the design-review can become a code review.

## OCR/OCV review

| Item | Status | Result |
|---|---|---|
| P0.1 near-miss harness | **done** (`05ae58b`) | `ocr/bench/ocv_nearmiss.py`; confirmed Finding 1: **663/6889 false-PASS @ 0.72** (sub_num 28/1188 worst 99.2; del 160/218 worst 100.0; ins 460/2968 worst 99.4; trans 0/140). "0/247 false-PASS" is valid only for cross-product negatives — recorded in §14 so it is never presented as wrong-lot safety. |
| P0.2 posterior scorer | **done** behind manifest key `rec_verify_margin` (default 0 = legacy byte-identical) | CTC forward-algorithm posterior (sum over ALL alignments) competitor margin: constrained PASS requires `log P(expected) − log P(free reading) ≥ −delta`. Kills dilution + blank-skip + phantom-tail mechanisms. Calibration §16: delta 1.0 → **FA 663→74 (−89%)**, cost −11 lines recall (67→56/83). Residual FAs (free reading itself wrong; 9-vs-0 glyph confusions with margin ≈0) and the blocked lines (confident model misreads of the TRUE marking) are model errors — **FA=0 requires W1 retraining, not more scorer work**. Flag stays default-OFF until W1 recovers recall. |
| P0.3 re-baseline stale suite gates | **done** | medium-CER gate re-baselined 0.12→0.14 with the drift rationale in `ocr_test.cpp`; glare gate self-recovered with `rec_tail_trim` (46/47 → now 47/47 with both re-baselines). |
| "9-image holdout already exists" | **corrected** | it never existed frozen; the honest statement is in `10_STATUS.md` now. Holdout still owed — needs new customer images (blocking decision #1/#4). |
| "rec runs fixed 48×320" | **corrected** | engine pads crop width to a multiple of 8 (`rec_pad`/`rw_pad`); the reviewer's width-padding advice was already shipped. |
| Free-reading consistency (our addition) | **done** | it IS the margin gate: expected must be at least as CTC-plausible as the strip's own greedy reading. |

## DM/QR review

| Item | Status | Result |
|---|---|---|
| P0-A fix stale docs | **done** (`edcf2ed`) | SUPERSEDED banners on `FORWARD_STRATEGY.md` (learned sampler dead — zxing 3.2.2 made it moot) and `real_results.md` §6b; own review-pack errors D1/D2 corrected; README head/push fixed. |
| Push branches for code review | **done** | all three branches on origin. |
| E1 crop-invariance (L2) | **done** (`26592a3`, §15) | CONFIRMED: tight ROI falls out of pre3 (`max(w,h)>500` rule) → 22/53 @ 25 ms vs 53/54 @ 1.5 ms full-frame. |
| E2 downscale=dot-fuser | **done** (§15) | CONFIRMED: k=3 box layer → 53/53 @ 0.27 ms on tight crops; module pitch ~11 px across the whole set, so v1 needs no pitch estimator. |
| E3 no-code frames (L3) | **done** (§15) | CONFIRMED: masked/blank frames 20–87 ms default, 0 false decodes; FAST 0.4 ms. |
| L5 / L7 code hypotheses | **confirmed in source, both fixed** (§19) | pass loop gated on `barcodes.empty()` (first-pass-wins) → conditional layer/legacy union; `static thread_local` grow-only buffer → released when capacity far exceeds current need. |
| P1-C pitch-adaptive downscale | **done** — `SHM_CODE_FLAG_ADAPTIVE3` (opt-in, `feature/dm-real-robustness`) | k=3 layer first for non-pre3 frames, legacy untouched on miss, ignored with FAST. E1 re-run (§17): tight ROI **156/159 @ 0.28 ms** (was 66/159 @ 24.6 ms); 100% margin + canvas also improved; API test 134/134; flag-off byte-identical. |
| E4 payload truth (L4) | **done** | E1 hits require payload equality with the full-frame reference across 3 modes — 0 disagreements; merged-DLL default-vs-FAST payload parity also 0. Full second-reader check (libdmtx diagnostic) still open. |
| E5 multi-code (L5) | **superseded by §19** | E5's 1280x800 canvas is pre3-eligible, so ADAPTIVE3 was a no-op there — the test could not see the gap. `dm_exp_l5_merge.py` (sub-500px frames, layer-visible DM + layer-blind dense QR): default 20/20 both payloads, ADAPTIVE3 **0/20** → gap real. Fixed by the conditional merge (§19): now 20/20, and single-code stations (max_results=1) keep the pure fast path. |
| One DLL for merge | **done** | `release/r1-merge` = dm fast-forward + clean ocr-ocv merge; every gate green on the single shm.dll (§18 table). |
| P1-A BALANCED mode | **deliberately not built** | default already hits the ~2 ms target at 53/54; a 50/54 @ 1.2 ms middle mode adds API surface for marginal value. Revisit only if the customer asks for sub-1.5 ms with > FAST's 27/54. FAST unchanged per review. |
| P0-D data request (≥50 new DM imgs, ≥30 no-code, ≥30 clean printed) | **open — needs customer** | same blocker as OCR blocking decisions #1–#5 (`ocv_100pct_plan.md` §7): grammar, fixed imaging, bad-mark supply, acceptance numbers, bake-off access. #2/#3 (imaging fixedness, bad-mark supply) remain highest priority. |

## What the reviews changed about the roadmap

1. The zero-false-PASS claim now has a real test (near-miss FA), a mechanism
   fix (posterior margin), and an honest residual: the last ~74 FAs and the
   recall cost are the same model weakness — W1 (more real data) is now
   unambiguously the critical path, and the scorer is ready for it.
2. The DM tight-ROI trap was a production-grade bug found by a reviewer who
   never saw the code — the fix (ADAPTIVE3) makes a tight ROI *better* than
   the full frame on both accuracy and speed.
3. Both reviews' highest-value asks were experiments, not code. Protocol
   adopted: pre-registered harnesses, per-run raw JSON, never tune+report on
   the same data.
