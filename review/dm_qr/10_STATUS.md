# DM/QR — what we did and where we stand

Branch: `feature/dm-real-robustness` @ `7a4b659` (worktree `release_r1`),
based on `release/r1-merge`. Full write-up: `ocr/real_results.md` §9,
`ocr/DM_LATENCY_PLAN.md`. Nothing pushed.

## Headline state

| metric | before | now |
|---|---|---|
| real DM decode (54 imgs, default flags) | 29/54 (zxing 2.3.0) | **53/54** (zxing-cpp 3.2.2 + pre3) |
| default median / p95 latency | 13.2 / 56 ms | **~2.1 / 4–5 ms** (DM-only 1.4 / 3.7 ms) |
| FAST path | 27/54 @ 2.7 ms | **27/54 @ 0.7 ms** (single-pass by design) |
| worst-case (undecodable image) | 540–700 ms | **~27 ms** (bounded fallback; all-format worst 38–42 ms) |
| payload disagreements vs previous engine | — | **0** |
| suites | green | probe 60/60, API 135/135, pipeline 26/26, grade 30/30 |

## What we did

1. **zxing-cpp upgrade 2.3.0 → 3.2.2** (`08eaf21`) — the single biggest DM
   win: 29 → **53/54**. The 3.x reader handles sparse dot-matrix grids that
   2.3.0's grid sampler rejected; `tryDenoise` is what makes them decode
   (without it: 27/54 — exactly the FAST hit set). No learned decoder was
   needed after all.
2. **Rescue chain** (`code2d/code_decode.cpp`): on first-pass miss (non-FAST):
   2× upscale → CLAHE+2× → pitch-matched morphological closings. Contributed
   29→37/54 pre-upgrade; kept as fallback.
3. **pre3 latency path** (`734bb8e`, tests `7a4b659`): build zxing's 1/3-size
   pyramid layer once (exact same `(sum+4)/9` box average, hand-rolled:
   0.25 ms/img vs OpenCV `INTER_AREA` 1.08 ms) and scan it once with
   `tryDownscale=false`. Order: GlobalHistogram+denoise → LocalAverage+denoise
   → 3×3-close+LA+denoise → bounded full-res single-layer fallback → stop.
   Legacy upscale/CLAHE/close sweep stays only for small/PURE/NO_DOWNSCALE/
   multi-layer frames. Median 13.2 → ~2.1 ms with **identical payloads**.
4. **ISO-style grading** (`shm_code_grade`, ISO/IEC 15415 / 29158 metrics):
   implemented + validated against generated tables (grade suite 30/30).
   Documented as process-control grading, not certified-verifier grade.
5. **AI pipeline (A-II)**: detector → rectification → optional restoration →
   ECC decode, wired and tested (pipeline 26/26). Detector bake-off
   (`code2d/DETECTOR_BAKEOFF.md`) + restoration cost/benefit
   (`code2d/RESTORATION_DECISION.md`) written up. A self-labeled real detector
   (`detector_real.onnx`, 37 ECC-valid self-labeled quads) passes synth eval
   152/152 with 0 FP — but with classical decode at 53/54 the pipeline is
   currently a robustness/coverage option, not a decode-rate necessity.

## Reproduction

From a `release_r1` build (see `review/README.md` for env):

```
python ocr\bench\real_eval.py dm <shm.dll> [pkg] D:\OpenCode\Projects\BitmapAI\Image\Datamatrix
```

Expected: default 53/54 (only miss `113715.87`), FAST 27/54, payload
disagreements 0, per-image table `Image\Datamatrix\decode_results.csv`.
