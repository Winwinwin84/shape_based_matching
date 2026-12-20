# DM/QR — what we did and where we stand

Branch: `feature/dm-real-robustness` @ `307d034` (worktree `release_r1`),
based on `release/r1-merge` — **pushed**, and integrated into
`release/r1-merge` (tag `r1-integration`, one DLL with the OCR track;
all gates green, `real_results.md` §18). Full write-up: `ocr/real_results.md`
§9, §15, §17–18, `ocr/DM_LATENCY_PLAN.md`.

## Headline state

| metric | before | now |
|---|---|---|
| real DM decode (54 imgs, default flags) | 29/54 (zxing 2.3.0) | **53/54** (zxing-cpp 3.2.2 + pre3) |
| default median / p95 latency | 13.2 / 56 ms | **~2.1 / 4–5 ms** (DM-only 1.4 / 3.7 ms) |
| FAST path | 27/54 @ 2.7 ms | **27/54 @ 0.7 ms** (single-pass by design) |
| **tight ROI around the code** | 22/53 @ 25 ms (fell out of pre3) | **52/53 @ 0.15–0.33 ms** with `SHM_CODE_FLAG_ADAPTIVE3` + max_results=1 (§17, §19) |
| worst-case (undecodable image) | 540–700 ms | **~27 ms** (bounded fallback; all-format worst 38–42 ms) |
| no-code frames (masked/blank) | unbounded legacy sweep | 20–87 ms default, **0 false decodes** (E3, §15) |
| payload disagreements vs previous engine | — | **0** (also 0 default-vs-FAST-vs-adaptive3, E1/E4) |
| multi-symbol sub-500px frames (L5) | — | first-pass-wins lost layer-blind codes (0/20 both); **fixed by conditional merge — 20/20** (§19) |
| suites | green | probe 60/60, API 144/144, pipeline 26/26, grade 30/30 |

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
6. **External-review experiments E1/E2/E3/E5 + ADAPTIVE3 fix + L5 merge**
   (§15, §17–19):
   E1 confirmed the **tight-ROI trap** — `pre3_eligible` keys on zxing's 500 px
   pyramid rule (frame size, not code size), so a tight ROI around the code
   fell to the legacy path: 22/53 @ 25 ms vs 53/54 @ 1.5 ms full-frame.
   E2 showed a k=3 box layer fuses dot-matrix dots at the observed module
   pitch (~11 px) → 53/53 @ 0.27 ms on tight crops. Fix shipped as opt-in
   `SHM_CODE_FLAG_ADAPTIVE3` (1<<7): k=3 layer first for non-pre3 frames,
   legacy untouched on a miss, ignored with FAST. E3: no-code frames 20–87 ms
   default (0 false decodes) — the empty-station case is the unbounded one
   today. E5 (large canvas = pre3, flag no-op) missed the real L5 gap;
   `dm_exp_l5_merge.py` proved it on sub-500px frames (default 20/20 both
   payloads, ADAPTIVE3 0/20) and the **conditional merge** fixed it (20/20):
   a partial layer hit now also runs the full-res standard passes and unions
   (dedup by payload + center); rescue sweeps stay gated on a full miss so
   the latency win survives. Single-code stations (max_results=1) keep the
   pure fast path: 0.15–0.33 ms on tight crops.

## Reproduction

From a `release_r1` build (see `review/README.md` for env):

```
python ocr\bench\real_eval.py dm <shm.dll> [pkg] D:\OpenCode\Projects\BitmapAI\Image\Datamatrix
```

Expected: default 53/54 (only miss `113715.87`), FAST 27/54, payload
disagreements 0, per-image table `Image\Datamatrix\decode_results.csv`.
