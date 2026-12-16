# `ocr/` — Track B: IC-chip OCR/OCV (phases B1–B15)

Branch: `feature/ocr-ocv`. Public API namespace: `shm_ocr_*`.

Scope:
- B-I AI OCR — PaddleOCR PP-OCRv5 mobile (det+rec) fine-tuned on chip markings, ONNX runtime
- B-II OCV — pattern engine, constrained CTC verification, embedding/template mode,
  3-state result (Pass/Fail/Reject) shared with `shm_code_verify`

Planned files: `ocr_read.h/.cpp`, `ocr_verify.h/.cpp`, `pattern.h/.cpp`,
`ocr_preprocess.h/.cpp`, plus test/harness extensions.

Depends on `ai/` (runtime probe, device select, ORT session manager, model loader);
ROI/deskew reuses `shm_find` pose output.

Rules:
- Training/fine-tuning is offline (Python); runtime is pure C++.
- Output confidence + 3-state result; never silently turn "unreadable" into "Pass".
- No AGPL code/weights; offline per-product fine-tuning is part of the workflow.
