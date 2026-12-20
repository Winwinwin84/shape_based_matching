# DM/QR — bottlenecks, limitations, and where we want advice

Read `00_PROJECT.md` first; numbers in `10_STATUS.md`.

## D1. The last code (`113715.87`) is genuinely hard

- 53/54 decode. The one miss (`113715.87_Fail_Im1.2DID_Cap2_B.png`) also fails
  on a phone scanner — the dot grid is too sparse/damaged for zxing at any
  setting. Reaching 54/54 almost certainly needs the learned detector +
  rectification path (A-II), not more classical tuning.
- **Advice wanted**: is 53/54 the right place to stop on classical, or is the
  customer expecting a 100%-of-decodable guarantee where the AI path must
  carry the tail? What is the actual field decode-rate requirement?

## D2. FAST path is 27/54 by design — the gap is denoise

- FAST is a single 1/3-scale `LocalAverage` pass, no denoise, no rescue →
  exactly the 27/54 set that decodes without `tryDenoise`. The other 26 need
  denoise (the dot grid breaks zxing's edge model without it).
- **Advice wanted**: is there a cheap way to recover more of the 26 in a
  sub-1 ms budget (e.g. a fixed pre-denoise the dots survive), or is 27/54
  the honest FAST ceiling? Right now FAST is "best-effort speed point", not a
  guaranteed path.

## D3. Latency tail on the fallback and legacy paths

- pre3 targets the common case (>500 px, single pyramid layer). Codes visible
  only at full resolution in such frames fall to the bounded 3-pass full-res
  fallback (~27 ms worst); `NO_DOWNSCALE`/`PURE` and multi-layer giant frames
  keep the slow legacy pipeline (`NO_DOWNSCALE`: 15/54 @ ~300 ms median —
  documented, not a regression).
- **Advice wanted**: should the legacy slow paths be bounded the same way pre3
  bounded the default path, or left as explicit escape hatches?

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
