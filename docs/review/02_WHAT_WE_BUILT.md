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
| ICP SE(2) refine | point-to-point ICP on template features vs scene gradient field, SIMD inner loop (`shm_set_refine 2`) | angle error < 0.1° typical, position sub-px; DS5: median 0.71° / max 2.30° over full circle |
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

## 2.6 Capability evidence (full-circle rotation test, DS5)

Built from F435: 5 scenes × (original + 30 random rotations), part never
clipped, ground truth through the same affine. Model trained 0–360°/1°
(360 variants), min_score 65 (rationale in the DS5 README: cross-instance
scores land 66–73, confusers ≤ 62):

```
155/155 hits (100%), 0 missed, 0 FP
pos err:  med 1.44 px  p95 2.76  max 3.37
ang err:  med 0.71°    p95 1.92  max 2.30°
find time: med 12.4 ms per 965×1080 scene with 360 variants (4 threads)
no angular dead zone (worst 45°-bucket median 2.13 px / 1.03°)
```

**Caveat (reviewer P0.4):** these errors mix three sources — algorithmic
error, train-grid/seed error, and *instance variation* (the template is
cropped from scene 1 and tested on the other cells). A self-rotation set
(rotating the template's own source scene, where ground truth is exact) is
needed to isolate the algorithmic component before these numbers are read as
engine accuracy limits.

Scripts: `tools/ds5_make.py`, `tools/ds5_run.py` (paths at top).

## 2.7 Performance summary (Ryzen 7 7940H, 4 workers)

| workload | variants | time/find |
|---|---|---|
| F435 acceptance (±5°/1°) | 16 | ~5–6 ms |
| HSSM (0° only, all gates on) | 1 | p50 ≈ 11 ms |
| DS5 full circle | 360 | 12.4 ms |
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
