# 2. What we built (with measured numbers)

Everything below is opt-in on top of the bit-identical default path, and every
item is covered by the stress suite (`shm_stress`, 252 checks) plus the two
regression gates (F435 detection MD5, HSSM recall/FP with byte-identical
poses+scores).

## 2.1 The production wrapper (foundation)

- Flat `__stdcall` C API over the line2Dup detector; per-handle model store
  with save/load (settings persist); thread-safe concurrent `shm_find`
  verified bit-identical under 8-thread contention (stress `[determinism]`,
  `[threads]` blocks); process-wide worker pool (`shm_set_num_threads`).
- Error model: negative `SHM_ERR_*` codes + per-thread `shm_last_error()`,
  no exceptions across the boundary.

## 2.2 Pose quality

| feature | how | measured |
|---|---|---|
| sub-pixel centre | parabolic fit on the 3×3 similarity peak (`shm_set_subpixel`) | synthetic RMS 1.2 px → 0.4 px |
| ICP SE(2) refine | point-to-point ICP on template features vs scene gradient field, SIMD inner loop (`shm_set_refine 2`) | angle error < 0.1° typical, position sub-px; DS6 exact-GT full circle: median 0.04° |
| scale | discrete scale grid at train time (e.g. 0.05 steps); **no continuous scale refinement** (open item Q5) | Pattern02 exercised 0.7–1.5 |

## 2.3 Verification gates (all opt-in, run best-first inside NMS)

| gate | rejects | measured effect |
|---|---|---|
| `shm_set_verify_ncc` | pose whose warped template patch has low NCC (optionally rescores) | HSSM FP 27 → 15 at gate 0.10, recall 88/90 → 90/90 |
| `shm_set_verify_shape` | wrong interior structure | FP reduction on HSSM ring confusers |
| `shm_set_verify_radial` | radial-gradient confusers (dark annulus family) | with orientation term: **HSSM 90/90 with 0 FP** |
| `shm_set_verify_pairs` (v7) | wrong-scale / mosaic instances (edge-pair geometry with tolerance + fraction) | Pattern03: rejects the mosaic false positives at mm=1; **not** a polarity discriminator (see 03 § L3) |
| `shm_set_polarity` | inverted-contrast matches (mean gradient-cosine at strong template edges) | keeps true pose bit-identical, rejects 255−template copies |

Gate cost: ~20–50 µs per returned candidate (NCC); pair gate is heavier
(warp per gated candidate) — see bottleneck B2.

## 2.4 Occlusion-tolerant matching (opt-in `shm_set_occlusion`)

Scene is padded so out-of-frame poses are evaluable; out-of-frame features
score zero; the score denominator is reduced by the tolerated-missing
fraction, so a part with a chunk covered still scores 100. Pattern03 result:
**8/8 true poses at score 100, 0.6–5.9 px from the competitor (VDM) reference**
— closing a gap the default scorer could not. Cost is significant and fully
characterised (bottleneck B1).

## 2.5 Cycle-time and integration levers

| lever | purpose | measured |
|---|---|---|
| `shm_set_search_roi` (L1) | restrict find to a rect (stations with known part arrival zone) | linear scan-cost reduction |
| `shm_set_timeout_ms` (L2) | wall-clock budget per find, measured from call start; tripped budget returns the best-first survivors so far | bounds worst case (occlusion finds can run seconds) |
| `shm_get_model_features` (L9) | export model contours (HALCON `get_shape_model_contours` equivalent) — NULL buffers → count, then fill | enables overlay/debug outside the DLL |
| `shm_get_coverages` (L4) | batch per-match coverage = 100·(matched+adjacent)/total features, quantizes the scene once per batch | 9-pose batch 5.6 ms vs 42.6 ms per-pose diagnostics (**7.6×**); score identity `score=(4m+3a)·100/(4t)` verified per pose |
| `shm_score_visualization` | per-feature credit at one pose + **unmatched feature coordinates** (the occlusion/defect localisation) | reproduces the find score exactly (no occlusion) |

## 2.6 Capability evidence (full-circle rotation test, DS6)

Built from F435 scene 1 — the template's own byte-exact source — so ground
truth is exact (no instance variation): 72 angles (0..355° step 5°) × 4
sub-pixel translation phases = 288 images, truth = the exact affine of the
truth pose through the same warp matrix. Model trained 0–360°/1°
(361 variants):

```
288/288 hits, refine 2: pos err med 0.72 px, ang err med 0.037°
with float points + subpixel correspondence (notes 006/012):
pos med 0.67 px, p95 0.88 px, ICP acceptance 287/288
```

**History (2026-12-21):** the original **DS5** (155 real-instance rotations)
was withdrawn the same day — its images had been generated from the wrong
source folder — and **rebuilt as v2** from the owner's five F435 scenes
(19_142, 28_120, 81_163, 112_46, 209_150; 30 random rotations each = 150
images, truth = F435 pose through the same affine). v2 result with the current
engine (refine 2 + `shm_set_icp_float_points 1` + `shm_set_icp_corr 1`,
min_score 65): **143/150 hits, 0 FP** — the 7 misses are all the weakest
instance (19_142) scoring 63.3–65.0, i.e. below threshold, not a rotation-search
failure (the pose is found at thr 63). pos err med **0.77 px** / p95 2.68 /
max 2.99, ang err med **0.25°** / p95 1.60 / max 2.13°, find med 12.1 ms with
360 variants. DS6 remains the exact-GT engine-error evidence (0.67 px); DS5 v2
adds real-instance variation on top (0.77 px). Overlays + results.csv:
`DS5\images\Results\`.

Scripts: `tools/ds5_make.py`, `tools/ds5_run.py`, `tools/ds6_make.py`,
`tools/ds6_run.py` (paths at top).

## 2.7 Performance summary (Ryzen 7 7940H, 4 workers)

| workload | variants | time/find |
|---|---|---|
| F435 acceptance (±5°/1°) | 16 | ~5–6 ms |
| HSSM (0° only, all gates on) | 1 | p50 ≈ 11 ms |
| Pattern03 occlusion 50% thr 30 | ~3060 | 5.2–6.7 s (see B1) |
| Pattern03 occlusion 50% thr 90 | ~3060 | 284 ms |

## 2.8 Test/acceptance infrastructure

- `shm_test`: happy-path acceptance (train→save→load→concurrent finds).
- `shm_stress` **252 checks**: bit-identical repeats, 8-thread determinism,
  latency-jitter + working-set soak, fuzz, plus a block per opt-in feature
  (`[occlusion] [timeout] [model] [polarity] [coverage] [pairs] …`).
- `shm_prof`: compile-time-gated phase profiler (the tool that produced the
  bottleneck measurements in 03).
- Regression gates on every change: F435 MD5 `3697BD25…`, HSSM 90/90 + 0 FP
  with poses+scores byte-identical.
