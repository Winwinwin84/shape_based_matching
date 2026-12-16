# A9 — Detector bake-off and base-architecture decision

Goal: pick the 2D-code **localisation** approach behind `shm_code_decode`'s AI
flag (`shm_code2d_pipeline`, A12). Constraints: permissive licenses only (no
AGPL/GPL — Ultralytics YOLO family excluded by project rule), CPU inference
through the bundled ONNX Runtime must work (GPU opt-in), quad output for
rectification, small model footprint for an industrial station.

## License audit (verified against upstream sources, Dec 2026)

| Candidate | Code license | Weights license | Verdict |
|---|---|---|---|
| zxing-cpp classical localisation (already vendored, A1) | Apache-2.0 | n/a | **baseline** — localises while decoding |
| OpenCV `objdetect::barcode::BarcodeDetector` built-in CNN | Apache-2.0 | embedded in OpenCV (Apache-2.0) | allowed, but **measured useless on synthetic frames** (see below) |
| qrdet / QReader (Eric-Canas) | PyPI claims MIT | trained via **Ultralytics YOLOv8 → AGPL-3.0** (stated in the project's own README: "the base qrdet model is YoloV8 … AGPL-3.0 … Be aware of that when using the library") | **excluded** (AGPL weights) |
| Ultralytics YOLOv5/v8/v11 | AGPL-3.0 | AGPL-3.0 | **excluded** by project rule |
| DBNet / DBNet++ (open-mmlab/mmocr) | Apache-2.0 (mmocr + mmcv) | Apache-2.0 (pretrained = scene **text** detectors) | allowed; architecture reference (probmap + quad), weights domain-mismatched (text, not codes) |
| PaddleOCR PP-OCR det/rec | Apache-2.0 | Apache-2.0 | allowed; same text-domain mismatch, heavier runtime |
| RF-DETR (Roboflow) | Apache-2.0 | Apache-2.0 except xlarge/2xlarge (PML-1.0) | allowed; generic detector, no code-specific prior, heavier than needed |
| **In-house `QuadNet`** (A11, `code2d/train/`) | our code (DBNet-style probmap idea only) | trained by us on our synthetic data — no third-party weights | **chosen** |

## Measured on this station (deterministic A10 synthetic set)

Harness: `shm_code_pipeline_test` (oracle + ONNX modes), `shm_code_ab`.

* Classical zxing full-frame read: **119/160 (74.4%)** on the A10-condition
  subset used by the harness.
* Oracle localisation upper bound (ground-truth quad → rectify → decode):
  **124/160 (+5)** — perfect localisation alone buys little on this set; the
  dominant loss is image quality (speckle 2/16, low_res_x3 6/16), which is
  A13's problem, not the detector's.
* `cv::barcode::BarcodeDetector` (built-in CNN): **0 candidates** on a clean
  synthetic QR at 214–856 px, all knob settings, on both the 4.14 C++ build
  and the 5.1 Python wheel; the zbar-based `QRCodeDetector` decodes the same
  frames. Not usable as the station detector.
* In-house QuadNet ONNX (A11, `code2d/train/`, 60 epochs on the 320-frame A10
  set, ~8 min CPU): held-out-variant detection **152/152 located (100%),
  mean IoU 0.947, 0/8 false positives on negatives** (`train/train_report.txt`;
  per-condition IoU 0.84–0.96, weakest = low_contrast). Through the real C++
  pipeline (`shm_code_pipeline_test --onnx`): **119 → 124 (+5)**, identical to
  the oracle upper bound — the detector is at the localisation ceiling for this
  set; the remaining 36 unread frames fail at decode level (speckle, low_res),
  not at localisation. A/B through the public API (`shm_code_ab --ab`,
  `ab_pipeline_baseline.txt`): read rate 74.4% → 77.5%, median frame latency
  0.31 ms → 0.60 ms (≈10 ms only on frames where the ONNX stage actually
  runs). Model: 694,292 bytes, sha256
  `068db9534aa698552d1bff695076b0536e7021263d6b97953e7165fed5606367`.

## Decision

Base architecture = **DBNet-style probability-map segmentation** (Apache-2.0
lineage idea) with our own compact `QuadNet` (≈165k params, ~0.7 MB ONNX,
320×320 in → 80×80 probmap out), trained on the A10 synthetic set and later
fine-tuned on user samples. It matches the A12 tensor contract exactly
(`probmap` mode), needs no third-party weights, and keeps the whole model
chain permissive. Pretrained text detectors (DBNet++/PP-OCR) stay available as
initialisation options if user-domain data ever makes transfer learning
worthwhile; the AGPL YOLO family is not used in any form.
