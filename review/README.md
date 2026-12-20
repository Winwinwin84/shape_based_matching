# Review pack — machine-vision code-marking library (`shm.dll`)

Purpose of this folder: give an outside reviewer (human or coding agent) enough
context to understand the project, reproduce the headline numbers, and give
useful advice. Each track has three docs: **00** what the project is, **10**
what we did and current measured state, **20** bottlenecks and the specific
questions we want advice on.

```
review/
  README.md            <- you are here
  ocr_ocv/             <- Track B: OCR reading + OCV pass/fail verification of
                          dot-matrix part markings (the active work)
  dm_qr/               <- Track A: 2D code decode (DataMatrix/QR) + grading
```

Suggested reading order for a reviewer: this file → `ocr_ocv/00` →
`ocr_ocv/20` (bottlenecks/questions) → `ocr_ocv/10` as needed → same for
`dm_qr/`.

## What the repo is

A fork of the open-source `shape_based_matching` project extended into a
production Windows x64 DLL (`shm.dll`) exposing a **flat `__stdcall` C API**
for industrial-vision hosts (LabVIEW Call Library Function Node, C, C++).
Three functional tracks share the DLL:

| Track | API namespace | Content |
|---|---|---|
| shape matching | `shm_*` (`shm_api.*`) | shape-based matching / ICP (upstream + production wrapper) |
| 2D codes (Track A) | `shm_code_*` (`code2d/`) | zxing-cpp decode, AI-enhanced decode, ISO-style grading |
| OCR / OCV (Track B) | `shm_ocr_*` (`ocr/`) | text-line detection + CRNN recognition + pattern/embedding verification of dot-matrix part markings |

## Branch / worktree map (`feature/ocr-ocv` is pushed to origin; the rest are local-only)

| Branch | Worktree | Role |
|---|---|---|
| `feature/ocr-ocv` | `D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv` | **this worktree** — all OCR/OCV work (head: `git log --oneline -1`) |
| `feature/dm-real-robustness` | `D:\OpenCode\Projects\Bitmap_Vision\release_r1` | DM latency/robustness work (`7a4b659`), based on `release/r1-merge` |
| `feature/code2d` | `D:\OpenCode\Projects\Bitmap_Vision\code2d` | Track A base (decode/grade/verify/pipeline) |
| `release/r1-merge` | — | release line, tag `ocr-v1.0.0-synth` |

Note: the `shm.dll` built from `feature/ocr-ocv` is **OCR-only** —
`shm_code_decode` is not exported there. DM numbers must be re-measured from a
`release_r1` build.

## Hard constraints (every change must respect these)

- **CPU-only inference** (ONNX Runtime CPU EP). No GPU requirement at runtime.
- **Static CRT `/MT`**, flat C ABI, **no exceptions cross the DLL boundary**,
  every entry point argument-validated and exception-safe.
- **Thread-safe / reentrant**: N hosts may call one handle concurrently.
- **No new third-party dependencies** without explicit approval.
- **Behavioral compatibility**: new engine behavior goes behind manifest keys or
  API flags that **default OFF**, so existing packages/callers are
  byte-identical. Public API structs/flags are a caller contract.
- Latency targets (customer VDM): OCR/OCV ~2.5 ms, DM ~2 ms per ROI.

## How to build and reproduce the headline numbers

Build (MSVC, CMake ≥ 3.20; OpenCV 4.x + ONNX Runtime trees at
`D:\OpenCode\deps\opencv\build\x64\vc16\bin` and `D:\OpenCode\deps\onnxruntime\lib`):

```bat
cmake -S . -B ..\build_ocr_ocv
cmake --build ..\build_ocr_ocv --config Release --target shm shm_ocr_test
```

Put the two dependency `bin` dirs on `PATH`, then:

```bat
build_ocr_ocv\Release\shm_ocr_test.exe <model_pkg_dir> <eval_dir>   :: functional suite (45/47 expected)
build_ocr_ocv\Release\shm_ocr_test.exe --pattern                    :: pattern engine (15/15)
```

Real-sample evals (Python env: `D:\OpenVino\yolo_env\Scripts\python.exe`,
`PYTHONIOENCODING=utf-8`):

```bat
python ocr\bench\real_eval.py    ocr <dll> <pkg> D:\OpenCode\Projects\BitmapAI\Image\OCR
python ocr\bench\ocv_real_eval.py <dll> <pkg> 0x2 0.72 0.6
python ocr\bench\ocv_real_neg.py  <dll> <pkg> 0x2 0.72 0.6
```

## What is NOT in git

- **Real sample images + labelme ground truth**: `D:\OpenCode\Projects\BitmapAI\Image\OCR`
  (33 OCR images, 4 products) and `...\Image\Datamatrix` (54 DM images). A
  reviewer needs these to re-run the real evals.
- **Trained model weights** (`.onnx`): the champion OCR package `pkg_mix3`
  (textdet_ft + chiprec_ft3 + ocv_embed) is rebuilt with
  `ocr/train_det/train_det.py`, `ocr/train_rec/train_rec.py`,
  `ocr/train/make_package.py` from the synthetic generators + real strips
  (see `ocr/DATASET.md`); file sha256s are pinned in each package manifest.
- Temp experiment scripts/probes live outside the repo (referenced by name
  where relevant; their conclusions are all written up in the docs).
- **`RESPONSES.md` in this folder maps every review item to what was done.**

## Authoritative in-repo docs (kept current)

| Doc | Content |
|---|---|
| `ocr_status.md` | live status header + summary tables (both tracks) |
| `ocr/real_results.md` | the OCR/OCV measurement log — §0–§17, every experiment with numbers |
| `ocr/ocv_100pct_plan.md` | roadmap: vendor research (Halcon/Cognex/Matrox/Keyence/Zebra/IDS), workstreams W1–W7 with gates |
| `ocr/USAGE.md` | OCR/OCV API usage guide (C + LabVIEW) |
| `ocr/DATASET.md`, `ocr/MODELS.md` | data recipes, model provenance |
| `ocr/DM_LATENCY_PLAN.md` | DM latency plan (Track A) |
| `code2d/README.md` | Track A scope + rules |
