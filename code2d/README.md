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
  args). A3 will add public `shm_code_*` tests through `shm.dll`.

Planned files: `code_grade.h/.cpp`, `code_verify.h/.cpp`, `code_pipeline.h/.cpp`
(AI stages), plus public C API in `shm_api.h` (A3) and test/harness extensions.

Depends on `ai/` (runtime probe, device select, ORT session manager, model loader);
vendor decoder lives in `third_party/zxing/` (A1, v2.3.0 readers core).

Rules:
- Every decoded payload is ECC/Reed–Solomon validated — AI never emits un-validated text.
- Grading is process-control grading, not a certified verifier's grade (state this in API/docs).
- No AGPL code/weights (no Ultralytics YOLO).
