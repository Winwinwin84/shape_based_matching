# `code2d/` — Track A: 2D code decode, AI enhancement, grading (phases A1–A22)

Branch: `feature/code2d`. Public API namespace: `shm_code_*`.

Scope:
- A-I classical baseline — zxing-cpp wrapper, `shm_code_decode`, `shm_code_verify`
- A-II AI-enhanced decoding — detector → rectification → optional restoration → ECC decode
- A-III grading — ISO/IEC 15415 / 29158-style metrics, `shm_code_grade`

Planned files: `code_decode.h/.cpp`, `code_grade.h/.cpp`, `code_verify.h/.cpp`,
`code_pipeline.h/.cpp` (AI stages), plus test/harness extensions.

Depends on `ai/` (runtime probe, device select, ORT session manager, model loader);
vendor decoder lives in `third_party/zxing/`.

Rules:
- Every decoded payload is ECC/Reed–Solomon validated — AI never emits un-validated text.
- Grading is process-control grading, not a certified verifier's grade (state this in API/docs).
- No AGPL code/weights (no Ultralytics YOLO).
