# DM/QR — bottlenecks, limitations, and where we want advice

Read `00_PROJECT.md` first; numbers in `10_STATUS.md`.

## D1. The last code (`113715.87`) is genuinely hard

- 53/54 decode. The one miss (`113715.87_Fail_Im1.2DID_Cap2_B.png`) also fails
  on a phone scanner — the dot grid is too sparse/damaged for zxing at any
  setting. Note (external review correction): the A-II detector only
  *localizes*; zxing still has to decode the crop, and §6b showed it could
  not (on 2.3.0) — so "the AI path will carry the tail" is NOT established.
  The honest framing is "100% of *decodable*", where decodable = "decoded by
  at least one independent reference reader"; this sample fails that test and
  should be closed as unreadable-by-definition (confirm with a second offline
  reader, e.g. libdmtx as a diagnostic, never linked in).
- **Advice wanted**: is 53/54 the right place to stop on classical, or is the
  customer expecting a 100%-of-decodable guarantee? What is the actual field
  decode-rate requirement?

## D2. FAST is 27/54 by definition — the repo's own profiling already beats it

- FAST is a single 1/3-scale `LocalAverage` pass, **no denoise**, no rescue →
  exactly the 27/54 set that decodes without `tryDenoise`. The other 26 need
  denoise (the dot grid breaks zxing's edge model without it).
- **Answered by `DM_LATENCY_PLAN.md` profiling**: `pre3 + LocalAverage +
  tryDenoise, tryHarder=false` = **50/54 @ 0.95 ms zxing median** (+0.25 ms
  downscale ≈ 1.2 ms total). So 27/54 is a *definition* kept for back-compat,
  not a floor. The right move is a new opt-in mode (working name `BALANCED` =
  pre3 + LA + denoise, single pass, no rescue) — **do not change `FAST`**
  (callers rely on its hit set). External review item P1-A.
- **Advice wanted**: confirm the customer wants a ~50/54 @ ~1.2 ms middle mode
  (vs 27/54 @ 0.7 ms FAST and 53/54 @ ~2 ms default) before building it.

## D3. Latency tail on the fallback and legacy paths

- pre3 targets the common case (>500 px, single pyramid layer). Codes visible
  only at full resolution in such frames fall to the bounded 3-pass full-res
  fallback (~27 ms worst); `NO_DOWNSCALE`/`PURE` and multi-layer giant frames
  keep the slow legacy pipeline (`NO_DOWNSCALE`: 15/54 @ ~300 ms median —
  documented, not a regression).
- **Advice wanted**: should the legacy slow paths be bounded the same way pre3
  bounded the default path, or left as explicit escape hatches?
- **Measured 2026-12-21** (`real_results.md` §15, E1/E3): masked no-code
  frames med 19.9 ms / p95 39 ms default (blank frames up to 87 ms), 0 false
  decodes; and a TIGHT ROI around the code decodes only 22/53 @ 25 ms (the
  pre3 path needs `max(w,h) > 500`). Pre-downscale k=3 fixes tight ROIs:
  53/53 @ 0.27 ms. Pitch-adaptive downscale for any frame size = priority 1.

## D4. Grading is process-control only

- `shm_code_grade` computes ISO/IEC 15415 / 29158-style metrics but is
  **not** a certified verifier and is not calibrated against one. Fine for
  trend/monitoring; not for shipping a printed ISO grade.
- **Advice wanted**: does the customer need a certifiable grade (would require
  reference-verifier calibration), or is process-control grading enough?

## D5. AI pipeline is built but not load-bearing

- A-II (detector → rectify → restore → decode) passes its tests and the real
  detector has 0 FP on synth, but at 53/54 classical it adds maintenance and
  model-package surface without paying for itself on decode rate today. Its
  value is the D1 tail and future degraded-code coverage.
- **Advice wanted**: keep it wired (dormant) or gate it behind an explicit flag
  and defer until the OCR data program yields more labeled code crops?

## D6. Branch topology

- Track A lives on `feature/code2d` / `feature/dm-real-robustness`, separate
  from the OCR branch; the OCR `shm.dll` doesn't export `shm_code_*`. Reviewers
  must build `release_r1` for DM numbers.
- **Advice wanted**: merge plan for `feature/dm-real-robustness` → release, and
  whether OCR + DM should ship as one DLL or stay separately compiled units.

## Specific questions we would like answered

1. What decode-rate + latency contract does the customer actually need for DM
   (default vs FAST)? Is 53/54 @ ~2 ms there?
2. Classical stop-line vs pushing the AI path for the last code (D1)?
3. Is a sub-1 ms FAST above 27/54 achievable, or accept it as the denoise floor?
4. Certifiable ISO grade required, or process-control grade sufficient (D4)?
5. Keep the A-II pipeline wired or defer it (D5)?
6. Merge strategy for the DM branches into release, and one-DLL vs two (D6)?
