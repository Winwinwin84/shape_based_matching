# 1. Project overview

## What this is

`shm.dll` is a production shape-based-matching library for machine-vision
stations: given a template crop of a part, it finds the part's pose
(x, y, angle, scale) and a 0–100 score in full scenes, at millisecond latency
on CPU. It is the deliverable of this repo: a hard fork of
[meiqua/shape_based_matching](https://github.com/meiqua/shape_based_matching)
(the LINE-2D / Woodham shape-based-matching algorithm — the same family as
linemod's HOG-based backprojection, 8-bin quantized orientations, per-feature
lookup tables accumulated through "linear memories" with SIMD) wrapped behind
a flat C API (`shm_api.h`) built as a Windows x64 DLL for LabVIEW Call
Library Function Nodes.

The commercial target is the shape-matching tier of HALCON
(`find_shape_model`) and Cognex PatMax: rigid 2-D pose + score on CPU, with
production-grade determinism. We benchmark against those vendors' published
capabilities (see § Competitive position).

## Hard constraints (non-negotiable, they shape every design decision)

1. **CPU-only** — no GPU, no learned models. AVX2 is available (benchmark box:
   Ryzen 7 7940H, 4 worker threads default).
2. **Thread-safe concurrent `shm_find`** — N LabVIEW workers may match on one
   handle concurrently; results must be bit-identical to single-threaded runs.
3. **Flat C ABI**: x64 `__stdcall`, `/MT` static CRT, no C++ exceptions may
   cross the DLL boundary (every export is a try/catch shell returning
   `SHM_ERR_*` + `shm_last_error()`).
4. **Default behaviour is bit-identical forever.** Every new capability is an
   opt-in setter; the acceptance gate is an MD5 over the detection results of
   the F435 dataset (`3697BD259FD93424E5908782F1C9F0F8`) that must never move.
5. **Nothing is claimed without a measurement.** Every lever ships with
   before/after numbers and stress-test coverage.

## Architecture

```
shm_find(handle, scene, class, min_score, max_matches, max_overlap)
 └─ Instance (per-handle: trained template pyramids, settings, rwlock)
    ├─ scene prep: wrap caller buffer (zero-copy), align-pad to 16/64,
    │              optional occlusion pad (opt-in), auto-contrast (opt-in)
    ├─ det.match():  quantize gradient orientations (8 bins) per pyramid level
    │   ├─ phase1 coarse scan: per template variant (angle×scale grid),
    │   │        linear-memory backprojection at the coarsest level
    │   ├─ cap K per spatial group (opt-in)
    │   ├─ phase2 intermediate-level refine (pyramid_depth > 2)
    │   ├─ phase3 level-0 patch build over surviving candidates' windows
    │   ├─ phase4 level-0 refine: localSimilarity16 (256 positions) per cand.
    │   └─ sort + unique → Match list (score = Σ per-feature LUT credit)
    ├─ rotated-rect NMS (max_overlap)
    ├─ optional ICP SE(2) refine (shm_set_refine 2): sub-0.1° angle, sub-px pos
    └─ optional verify gates (all opt-in, run best-first during NMS):
        NCC / interior-shape / radial-falloff / edge-pair / polarity
```

Scoring model (this matters for several open questions): each level-0 template
feature carries a quantized orientation label; the scene is quantized to 8
orientation bins per pixel; a feature's credit is **4** if its own bin is
present in its 4×4 block, **3** if only an adjacent bin is, **0** otherwise.
`score = (4·exact + 3·adjacent)·100 / (4·total)`. The per-feature credit is
exposed (`shm_score_visualization`, `shm_get_coverages`).

Files: `line2Dup.cpp/h` (detector core, coarse-to-fine pipeline, SIMD inner
loops), `shm_api.cpp/h` (the entire public contract — every function is
documented in the header), `icp_refine.cpp` (ICP), `nms.cpp` (rotated NMS),
`scratch_pool.h` (buffer reuse), `shm_test.cpp` / `shm_stress.cpp` /
`shm_prof.cpp` (harnesses), `MIPP/` (SIMD wrapper), `labview/` (integration
notes).

## API surface (shm_api.h — full docs in the header)

- lifecycle/model: `shm_create/destroy`, `shm_add_template` (angle & scale
  grid), `shm_train_from_samples` (multi-sample feature voting),
  `shm_save/load/clear`, `shm_num_templates`, `shm_get_model_features`
  (export model contours — HALCON `get_shape_model_contours` equivalent)
- search: `shm_find`, `shm_set_config` (pyramid depth), `shm_set_subpixel`,
  `shm_set_refine` (0 int / 1 subpixel / 2 subpixel+ICP),
  `shm_set_max_candidates` (per-group cap), `shm_set_max_deformation`,
  `shm_set_search_roi` (restrict find to a rect), `shm_set_timeout_ms`
  (wall-clock budget per find)
- quality: `shm_set_score_relax`, `shm_set_feature_sensitivity`,
  `shm_set_auto_contrast`, verify gates `shm_set_verify_ncc / _shape /
  _radial / _pairs`, `shm_set_polarity` (ignore/same), `shm_set_occlusion`
  (tolerance %, denominator renormalization + scene pad)
- diagnostics: `shm_score_visualization` (per-feature credit at a pose +
  unmatched localisation), `shm_get_coverages` (batch per-match coverage),
  `shm_last_error`; `shm_set_num_threads`
- settings persist in the saved model file (save/load round-trip is tested).

## Build & test

```
cmake -S . -B build            # needs CMake ≥3.20, MSVC (or GCC/Clang), OpenCV 4
cmake --build build --config Release --target shm shm_test shm_stress shm_prof
```

- `shm_test` — acceptance harness (train→save→load→concurrent finds, mimics
  LabVIEW usage). Must print ALL TESTS PASSED.
- `shm_stress` — 252-check robustness suite (determinism, thread races, soak +
  memory growth, fuzz, and a `[block]` per opt-in feature). Must print
  252/252.
- `shm_prof` — phase profiler (`shm_prof occl <pct> <thr>` runs the occlusion
  cost profile). Timers compile out of the shipped DLL.
- Dataset acceptance (images not in repo): F435 detection MD5 gate; HSSM
  recall/FP eval; see 02_WHAT_WE_BUILT.md for the numbers.

## Datasets used for validation (production data, local — not in repo)

| dataset | content | role | key numbers |
|---|---|---|---|
| **F435** | 5 scenes 965×1080, 1 battery-cell part each, template 287×228 (byte-exact crop of scene 1) | bit-identity acceptance gate | 16 variants (−5..+5°/1°), ~5–6 ms/find, MD5 gate |
| **Bitmap_HSSM** | 10 scenes × 9 instances (90) | recall/FP gate with all verify gates | 90/90 recall, 0 FP, p50 ≈ 11 ms |
| **Pattern02** | 1 scene + template | scale-range exercise | scale 0.7–1.5 exercised |
| **Pattern03** | 8 scenes + template, VDM (competitor) reference poses | occlusion + hard-case benchmark | 8/8 true poses, 0.6–5.9 px from VDM; occlusion cost documented in 03 |
| **DS5** | rebuilt v2 (2026-12-21): the five F435 scenes × 30 random rotations = 150 images, truth = F435 pose through the same affine | full-circle angle test on real instances | 143/150 hits, 0 FP (7 misses = weakest instance 19_142 scoring 63.3–65.0 at min_score 65, pose found at thr 63 — cause decomposed in note 013: instance penalty + grid residual, not rotation); pos err med 0.77 px p95 2.68, ang err med 0.25° p95 1.60; results.csv + red-box overlays with angle marker in `DS5\results\`; scripts in `tools/` (the original DS5 was withdrawn same day — wrong source folder — v2 uses the owner's five scenes) |
| **DS6** | built from F435 scene 1 (template's own source): 72 angles × 4 sub-pixel phases = 288 images, exact GT | full-circle angle-test set (exact GT) | refine 2: pos med 0.72 px, ang med 0.037°; + float points + subpixel corr: pos med 0.67 px p95 0.88 px, ICP acceptance 287/288; scripts in `tools/` |
| **DS7** | built from F435 scene 1: scale grid 0.9..1.1 step 0.05 = 68 images, exact GT | scale capability + accuracy | scale err med 0.001 p95 0.002 (context recipe, note 020); scripts in `tools/` |
| **DS8** | built from F435 scene 1: synthetic shear {0..30° both signs} + rot×shear combos = 23 images, exact GT (fixed point + polar-rotation angle) | skew tolerance of the rotation+scale engine | score 100→90 at ~6° shear, →72 at 15°; gate 75 crossing ~11–12°; pos err ≤3 px through 8° then 10–12 px at 10°; 0 FP at every level; note 022; scripts in `tools/` |

## Competitive position (summary)

Against HALCON / Cognex PatMax / Euresys Matrox IMV, shm.dll today matches or
beats on: rigid pose+score speed (ms-class on mid-range CPU), determinism
(bit-identical concurrent finds — not a given in the field), sub-pixel+ICP
refinement, occlusion-tolerant scoring (opt-in), coverage output, model
feature export, and unique gates the vendors lack (edge-pair gate that
rejects wrong-scale mosaics). Known capability gaps and the measured cost
deltas are in `03_BOTTLENECKS_AND_LIMITATIONS.md`.
