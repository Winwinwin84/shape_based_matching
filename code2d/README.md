# `code2d/` — Track A: 2D code decode, AI enhancement, grading (phases A1–A22)

Branch: `feature/code2d`. Public API namespace: `shm_code_*`.

Scope:
- A-I classical baseline — zxing-cpp wrapper, `shm_code_decode`, `shm_code_verify`
- A-II AI-enhanced decoding — detector → rectification → optional restoration → ECC decode
- A-III grading — ISO/IEC 15415 / 29158-style metrics, `shm_code_grade`

Implemented files:
- `code_decode.h/.cpp` (A2): internal exception-isolated zxing-cpp wrapper
  (`decode_gray`, `DecodeOptions`, `DecodeResult` with payload/bytes, format,
  orientation, 4-corner quad in source coordinates, EC level/version/symbology
  metadata, sequence/flags). Supports ROI crop + quad translation, format mask,
  max_symbols, try_harder/rotate/invert/downscale/is_pure; no exception escapes.
- `code_decode_test.cpp` -> `shm_code_probe` (A2 probe: 60 checks across QR
  versions/ECC, DataMatrix sizes, ROI, rotation/inversion, multi-symbol, invalid
  args).
- `code_api.cpp` + `code_api_internal.h` + public declarations in `shm_api.h`
  (A3): `__stdcall`
  `shm_code_decode(handle, gray, w, h, step, flags, roi_x, roi_y, roi_w,
  roi_h, max_results, text_buf, quad_xs, quad_ys, info, out_count)`. Flags:
  NO_ROTATE/NO_INVERT/NO_DOWNSCALE/FAST/PURE + format mask in bits 8..14
  (0 = QR|DataMatrix). Outputs: UTF-8 text slots (`max_results *
  SHM_TEXT_STRIDE`; overflow -> `SHM_ERR_BUFFER_TOO_SMALL`, out_count=0,
  no partial writes), per-result quad TL/TR/BR/BL double arrays,
  fixed-layout `ShmCodeInfo` (128 bytes: format, orientation, flags,
  sequence index/size/id, EC level, version, symbology identifier,
  content type), out_count=0 on all errors, error text via
  `shm_last_error()`, no exception across DLL. Thread-safe on a shared handle.
  `code_api_internal.h::parse_decode_flags` is the shared flags/max_results ->
  `DecodeOptions` translator used by both `shm_code_decode` and
  `shm_code_verify`, so the two entry points can never drift apart.
- `code_verify.cpp` (A7): `__stdcall`
  `shm_code_verify(handle, gray, w, h, step, flags, roi..., max_results,
  expected, ShmVerifyResult* out)` — decode + content check in one call using
  the unified `ShmVerifyResult` (1044 bytes). Pattern language is
  byte-oriented and case-sensitive: literal byte, `?` = exactly one byte,
  `*` = any sequence (including empty); `expected` must be < `SHM_TEXT_STRIDE`
  bytes. Verdicts: PASS if any decoded payload matches (score 100), FAIL with
  the closest payload plus `mismatch_count` / `first_mismatch` /
  `score = 100·(length−mismatch)/length`, REJECT when nothing decodes (empty
  actual, score 0, length 0, `first_mismatch = -1`). Mismatch positions come
  from a DP wildcard alignment that minimises positional differences (ties
  prefer `*` matching empty). Returns `SHM_OK` for all three verdicts;
  `SHM_ERR_INVALID_ARG` / `SHM_ERR_INVALID_HANDLE` /
  `SHM_ERR_BUFFER_TOO_SMALL` (payload longer than `SHM_TEXT_STRIDE`) /
  `SHM_ERR_INTERNAL` for errors. No shared mutable state -> thread-safe.
- `code_api_test.cpp` -> `shm_code_api_test` (public API test, links only
  `shm.dll` + `shm_api.h`, 117 checks: validation/errors, QR/DM metadata, text
  buffer overflow bounds, ROI translation, flags, two-symbol capacity, padded
  raw stride; A4 adds 4-code frames, ROI cropping of multi-symbol scenes, and
  8-thread × 50-iteration concurrent decode on a shared handle; A7 adds 35
  `shm_code_verify` checks — exact/`?`/`*` matching, case sensitivity,
  mismatch_count/first_mismatch/score, REJECT, multi-symbol best-of-N, ROI,
  argument validation, buffer contract, 4-thread concurrent verify).
- `code_matrix.cpp` + `code_matrix_dm_data.h` -> `shm_code_matrix` (A5 synthetic
  stress matrix): QR versions/ECC + square DataMatrix ECC200 fixtures (10×10…
  32×32) under clean/rotation/perspective/blur/noise/low-contrast conditions;
  writes a machine-readable pass/fail + latency baseline
  (`code2d/synthetic_matrix_baseline.txt`).
- `code_synth.h/.cpp` — shared deterministic synthetic generator used by the
  A5 matrix, A6 baseline runner and the A10 dataset tool.  `kConditions` (the
  A5/A6 set) is frozen — the committed baselines were recorded from it — and the
  harder A10 degradations (laser speckle, glare, dot-matrix, low-res pixelation,
  defocus, motion blur, strong perspective, print bleed, speckle+glare) live in
  `kA10Conditions`.  `Variant::symbol`/`modules` plus `render_frame()` carry the
  symbol quad ground truth through the geometric degradations.
- `code_data.cpp` -> `shm_code_data` (A10): quad annotation + dataset tooling.
  `--gen` renders the deterministic set (A5 and/or A10 conditions + clutter
  negatives) to PNGs with `annotations.tsv` (payload, class, condition, TL/TR/
  BR/BL quad, and whether the classical decoder read the frame) and
  `dataset.json`; `--export yolo|coco` emits detector training labels;
  `--overlay` draws quads for visual review; `--validate` checks a manifest
  (readable files, quad inside bounds, convex, non-zero area, known class, no
  duplicates); `--template` writes the hand-annotation schema for real camera
  images; `--selftest` runs 15 geometry/round-trip checks.  Committed
  `a10_dataset_report.txt` records the measured classical read rate per
  condition (320 frames, 259 read; the hard conditions are speckle 12%,
  low_res_x3 38%, speckle_glare 31%, dot_matrix 62%, perspective/glare 88%).
- `code_baseline.cpp` -> `shm_code_baseline` (A6/A7): runs a labelled user sample
  manifest (`image<TAB>payload<TAB>condition`, see
  `samples_manifest.example.tsv`) or a deterministic synthetic fallback and
  writes per-condition read-rate + latency tables.  Committed
  `classical_baseline.txt` is a provisional synthetic freeze because no user
  failing DM/QR images are available yet.  `--verify-bench` (A7) runs
  `shm_code_verify` over the same synthetic frames and asserts the verdicts
  track the decoder (PASS where read, REJECT where not) and reports verify vs
  decode latency (`code2d/verify_benchmark.txt`).
- `code_pipeline.h/.cpp` -> `shm_code2d_pipeline` (A12): AI-assisted decode
  stage chain — classical full-frame first (unless `AI_ONLY`), then detector →
  perspective rectify (`compute_rectification`/`rectify`/`map_back`) →
  pre-filter (none/unsharp/otsu/adaptive/denoise/scale2/morph_close) → zxing
  ECC decode of the crop → quad mapped back to source coordinates.  Detectors
  are pluggable (`IDetector`): `OnnxQuadDetector` (any ONNX model following the
  documented tensor contract — probmap `1x1xHxW` or boxes `1xNx6`, config from
  the model package `config.detector`), `OpenCvBarcodeDetector` (classical
  baseline), or a test oracle.  Reached through `shm_code_decode` with
  `SHM_CODE_FLAG_AI` / `SHM_CODE_FLAG_AI_ONLY`; AI without a loaded code2d
  package returns `SHM_ERR_MODEL` (no silent fallback); AI-stage results carry
  `SHM_CODE_INFO_AI_LOCALISED`.  `code_pipeline_test.cpp` ->
  `shm_code_pipeline_test` (26 checks: rectify round-trip, tensor
  post-processing, config parsing, pre-filters, oracle end-to-end + measured
  oracle lift on the A10 set; `--onnx MODEL [--probmap|--boxes]` measures a
  real detector).
- `code_ab.cpp` -> `shm_code_ab` (A14/A15): public-API A/B benchmark
  (`--ab --package PKG` read-rate + latency classical vs AI vs AI_ONLY,
  `ab_pipeline_baseline.txt`) and fallback/tolerance tests (`--tolerance`:
  −7 policy, forced-CPU, bit-identical repeats + concurrency, GPU
  skipped-with-reason; `tolerance_report.txt`).
- `train/` (A11): `QuadNet` detector training — `model.py` (probmap U-Net),
  `dataset.py` (A10 manifest + augmentation with exact quad transform),
  `train.py` (held-out-variant split, ONNX export matching the C++ tensor
  contract), `eval_detect.py` (localisation recall/IoU mirroring the C++
  post-processing), `make_package.py` (builds the `shm_runtime_load_model`
  package). Trained model + manifest in `train/model/`, numbers in
  `train/train_report.txt`.
- `DETECTOR_BAKEOFF.md` (A9): OSS detector license audit + measured numbers,
  base-architecture decision. `RESTORATION_DECISION.md` + `restoration_sweep.txt`
  (A13): pre-filter/SR evaluation and the no-SR decision.
- `code_grade.h/.cpp` -> `shm_code2d_grade` (A16–A21): ISO 15415 / 29158-style
  grading engine — rectify quad to module grid + sub-pixel sampling (A16),
  SC/MOD/FPD (A17), DEC + estimated UDC/error-margin via the generated RS
  capacity tables `code_grade_tables.h` (A18, regenerate with
  `tools/gen_grade_tables.py`), threshold tables + overall grade (A19),
  PG/NUI/DIS/DMG (A20), standard selector (A21). Process-control estimate,
  not certified ISO (see header disclaimer).
- `code_grade_api.cpp` (A22): public `shm_code_grade` + `ShmCodeGrade`
  (300-byte POD, documented in `labview/README.md`).
- `code_grade_test.cpp` -> `shm_code_grade_test` (A16–A22 validation, 30
  checks: threshold-table boundaries both standards, clean-set grid
  reconstruction 16/16 exact + rotation search, known-defect directionality
  (SC/MOD/NUI/DMG/UDC), public API incl. F-on-no-read + repeatability;
  `--report` writes the per-condition grade matrix `grade_validation.txt`).

Planned files: none outstanding for Track A grading (A16–A22 complete).

Depends on `ai/` (runtime probe, device select, ORT session manager, model loader);
vendor decoder lives in `third_party/zxing/` (A1, v2.3.0 readers core).

Rules:
- Every decoded payload is ECC/Reed–Solomon validated — AI never emits un-validated text.
- Grading is process-control grading, not a certified verifier's grade (state this in API/docs).
- No AGPL code/weights (no Ultralytics YOLO).
