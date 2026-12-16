# Third-party notices

`shm.dll` statically or dynamically links the following third-party work.
Full license texts are available in each project's distribution.

| Component | Version | License | Use |
|---|---|---|---|
| OpenCV (`opencv_world4140.dll`) | 4.14.0 | Apache-2.0 | image I/O, contours, warps, filters |
| ONNX Runtime (`onnxruntime.dll`) | 1.32.0 | MIT | inference engine (CPU build; optional CUDA 12 build for GPU pack) |
| PaddleOCR PP-OCRv5 mobile models + dicts | v5 (RapidOCR ModelScope mirror v3.10.0) | Apache-2.0 | zero-shot baselines (B2/B3/B5 comparison); not required by the shipped OCR package |
| RapidOCR | 3.10.0 | Apache-2.0 | preprocessing-contract reference only (no code shipped) |
| zxing-cpp | 2.x | Apache-2.0 | 1-D/2-D code decoding (Track A entry points) |
| sqlite3 (test fixtures only) | — | Public domain | not linked into shm.dll |

The `shm` library itself is BSD-2-Clause — see `LICENSE`.

Bundled model packages (`models/*/`): the shipped OCR package
(`textdet.onnx`, `chiprec.onnx`, `ocv_embed.onnx`) was trained in-house on
synthetic data produced with the tools in `ocr/tools/` (see
`ocr/DATASET.md` and `ocr/MODELS.md` for provenance and SHA256 pins). No
AGPL components are used anywhere in the runtime path.
