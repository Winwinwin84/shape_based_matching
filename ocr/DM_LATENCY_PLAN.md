# DM Latency Plan — under 10 ms, target 2.5 ms

**Date:** 2026-12-19
**Branch:** code on `feature/dm-real-robustness` (worktree `release_r1`, code `734bb8e` + tests `7a4b659`; base `08eaf21` zxing-cpp 3.2.2 upgrade); plan/docs on `feature/ocr-ocv` (worktree `ocr_ocv`).
**Scope:** DataMatrix default decode path (the 54 real customer samples), without regressing decode rate (53/54), public C API behaviour, or other formats/flags.

## Baseline (idle CPU, zxing-cpp 3.2.2, pre-latency dll `08eaf21`)

| Leg | Reads | median | p95 | max |
|---|---:|---:|---:|---:|
| default flags (`real_eval.py dm`) | 53/54 | 13.2 ms | 56.1 ms | ~580 ms |
| default, DM-only mask | 53/54 | 10.8 ms | 45.9 ms | 540 ms |
| FAST (`SHM_CODE_FLAG_FAST`, DM-only) | 27/54 | 2.3 ms | 3.8 ms | 4.7 ms |

Baseline pipeline per call:

1. `read_hard()` on full image: zxing `tryHarder=true` LocalAverage → GlobalHistogram → LocalAverage+denoise (each pass itself scans original + 1/3 downscaled pyramid layers, both polarities, up to `max_symbols` symbols).
2. Rescue chain on full image (2× upscale, CLAHE+2×, close9/5, close3+2×, close9+CLAHE+2×) when nothing found.

## Findings from profiling (before implementation)

- **Almost all decoding happens on zxing's internal 1/3-size pyramid layer.** Pre-downscaling the image once by 3× and calling zxing with `try_downscale=false` produces identical payloads and the same hit set:
  - `pre3 + LocalAverage + tryDenoise + tryHarder=false`: 50/54, zxing 0.95 ms median (p95 2.63 ms).
  - `pre3 + LocalAverage + tryDenoise + tryHarder=true`: 51/54, zxing 1.30 ms median (p95 2.60 ms).
  - `pre3 + LocalAverage, no denoise, tryHarder=false`: 27/54, zxing 0.68 ms median (matches FAST hit set exactly).
  - `pre3 + GlobalHistogram + tryDenoise`: 45/54 in the Python probe (med 0.97 ms); the 6 remaining recoverable misses are then read by `LocalAverage + denoise` (total 51/54).
- Full-res first pass is wasted work for this domain: `tryDownscale=false` on full-res drops decode from 53 to 5–6/54; the 1/3 layer is what succeeds.
- zxing 3.2.2's `tryDenoise` internally runs a close/denoise pass on the binarized bitmap; enabling it is the main reason 3.2.2 hits 50–51/54 (vs 27/54 fast).
- Remaining recoverable misses after `pre3 + GlobalHistogram/LocalAverage + denoise`: `115345.73`, `115406.48` (both recovered by morphology close at 1/3 scale + `LocalAverage+denoise`; kernel 3 works, close9@1x equivalent). `113715.87` is expected unreadable (phone readers fail).
- Rescue chain can therefore run on the **1/3-scale image** (~233–400 px side), not the 700×700/800×1200 original: millisecond-scale instead of hundreds of ms.
- Downscale cost: manual 3×3 box average matches zxing rounding `(sum+4)/9`, 0.250 ms/image vs OpenCV `INTER_AREA` 1.081 ms (max pixel diff 108 due to different averaging; pixel-exact match matters for payload parity). Reusing a thread-local grow-only buffer avoids per-call zero-fill (~0.3–0.4 ms median win).
- `max_symbols` (real_eval passes 4) affects zxing scan work; keep contract intact.

## Implementation (landed)

All pipeline logic stays in `code2d/code_decode.cpp`; vendored zxing remains pure upstream 3.2.2 (`16f1d281`).

### L1 — Pre-downscaled fast path (primary)
- Eligibility `pre3_eligible()` matches zxing's pyramid trigger exactly: `try_downscale && !is_pure && max(w,h) > 500 && min(w,h) >= 3`, and only when zxing would build **exactly one** 1/3 layer (`!(max(w/3,h/3) > 500 && min(w/3,h/3) >= 3)`). Small frames, `NO_DOWNSCALE`, `PURE`, and multi-layer huge frames keep the legacy path unchanged.
- `downscale_box3()` builds the 1/3-size grayscale copy directly from the possibly strided ROI using zxing's `(sum+4)/9` box average into a thread-local reusable `std::vector<uint8_t>`.
- Run zxing on the small copy with `tryDownscale=false`, caller flags preserved (`try_rotate`, `try_invert`, format mask, `max_symbols`):
  - default (`try_harder`): `GlobalHistogram + tryDenoise=true` first, then `LocalAverage + tryDenoise=true` if empty;
  - FAST: single `LocalAverage`, `tryDenoise=false` pass.
- Result quads map back via integer factor `roi_w / small_w` / `roi_h / small_h` (equals 3) plus ROI offset; all metadata/module-grid logic unchanged.

### L2 — Cheap pre3 rescue chain (only on miss, non-FAST)
- 1/3-scale 3×3 rectangular morphological close → `LocalAverage + tryDenoise=true` (recovers `115345.73`, `115406.48`; close9@1x equivalent on the 1/3 layer).
- Never entered by FAST; no full-image upscale/CLAHE morphological sweep on large frames.

### L3 — Bounded full-resolution fallback
- If pre3 rescue still yields nothing, run single-layer full-resolution passes with `tryDownscale=false`: `LocalAverage` no-denoise → `GlobalHistogram` no-denoise → `LocalAverage+denoise`, with caller flags preserved. If one hits, reset quad scale to 1.0.
- Then stop (no legacy upscale chain for pre3-eligible frames). The unreadable `113715.87` completes in ~27 ms (DM-only) / ~38–42 ms (all formats) instead of 540–700 ms.
- Small/ineligible frames retain the legacy full-res `read_hard` + rescue chain unchanged.

## Results (idle CPU, 3 runs each)

| Metric | Baseline | After pre3 path |
|---|---:|---:|
| Default real_eval (`flags=0`) | 53/54, 13.2 / 56 ms | **53/54, 2.0–2.1 / 4.0–5.0 ms** |
| DM-only default (`bench_flags`) | 53/54, 10.8 / 45.9 / 540 ms | **53/54, 1.3–1.5 / 3.4–4.0 / 26.9–30.2 ms** |
| All-format default (`bench_flags`) | 53/54, ~13.2 / 56 / ~580 ms | **53/54, 1.3–1.8 / 3.8–4.3 / 37.9–42.3 ms** |
| FAST DM-only | 27/54, 2.3 / 3.8 / 4.7 ms | **27/54, 0.7 / 1.1–1.6 / 1.2–1.8 ms** |
| Payload disagreements (old DLL, def-vs-fast) | 0 | **0** |

Per-image stages: 45 × pre3 GH+dn, 6 × pre3 LA+dn (`094336.81`, `112446.11`, `113026.10`, `113133.57`, `113232.72`, `115257.49`), 2 × pre3 close3+LA+dn (`115345.73`, `115406.48`), 1 expected miss (`113715.87`). Per-image timings and pass labels appended to `Image\Datamatrix\decode_results.csv` (`pre3_pass`, `pre3_def_ms`, `pre3_fast_ok`, `pre3_fast_ms`).

## Acceptance gates

| Gate | Requirement | Result |
|---|---|---|
| Decode rate (54 real DM, default flags) | 53/54, only miss `113715.87` | **PASS** (53/54) |
| Payload equality vs pre-latency zxing 3.2.2 dll | 0 disagreements on the 53 decoded | **PASS** (0) |
| Default median latency | ≤ 2.5 ms stretch / < 10 ms hard | **PASS** (real_eval 2.0–2.1 ms; DM-only 1.3–1.5 ms) |
| FAST path | 27/54, payload parity, no slower | **PASS** (27/54, 0.7 ms, 0 disagreements) |
| p95 / worst case | report honestly; cap rescue | **PASS** p95 4.0–5.0 ms real_eval (DM-only 3.4–4.0); max 27–42 ms |
| C++ suites | probe 60/60, api 120/120, pipeline 26/26, grade 30/30, `shm_test`, `shm_vision_stress` PASS | **PASS** probe 60/60, api **135/135** (15 new large-frame checks), pipeline 26/26, grade 30/30, pattern 15/15, `shm_test` PASS, `shm_vision_stress` PASS |
| API semantics | flags/ROI/stride/multi-code/quad/meta preserved; no new deps; CPU-only | **PASS** (large-frame tests cover DataMatrix/QR quad mapping, FAST, NO_DOWNSCALE, PURE, ROI, padded stride, two-code; no new deps) |

## Risks / notes

- Pre-downscaling bypasses zxing's full-res layer on eligible frames. Mitigated by exact pyramid-eligibility guard, 3-pass full-res fallback, and API tests; not hit by the 54 real samples.
- Quad coordinates at 1/3 resolution are scaled back by the same integer factor zxing uses internally; validated in large-frame API tests.
- Multi-symbol large-frame coverage passes (two codes). `max_results`/`max_symbols` unchanged.
- `NO_DOWNSCALE`/`PURE`/small/multi-layer frames intentionally keep legacy behavior and remain slow on the 54 real samples (`NO_DOWNSCALE` 15/54 @ ~300 ms med) — documented, not a regression.
- Every phase verified on idle CPU; per-image CSV lives in `BitmapAI\Image\Datamatrix\decode_results.csv`.

## Execution status log

- [x] Baseline + profiling (2026-12-19)
- [x] L1 pre-downscaled fast path (`734bb8e`)
- [x] L2 pre3 rescue chain (`734bb8e`)
- [x] L3 full-res fallback + test sweep (`734bb8e` code, `7a4b659` tests; all suites pass)
- [x] Docs + CSV + commits (this doc, `ocr/real_results.md` §9, `ocr_status.md`, CSV refreshed; committed on `feature/ocr-ocv`, not pushed)
