# `ai/` — shared AI runtime layer (CORE, phases C4–C10)

Owned by `feature/vision-core`. Both Track A (`code2d/`) and Track B (`ocr/`) depend on
this layer; neither track duplicates runtime code here.

Contents (added by CORE phases):

- `runtime_info.cpp` — `shm_runtime_info()`: nvcuda.dll probe, free VRAM, active EP, fallback reason (C4)
- `device.cpp` + `shm_internal.h` — `shm_set_device()`, warm-up / auto-fallback contract (C5)
- `ort_runtime.h/.cpp` — ONNX Runtime C-API integration, process-wide thread-safe session manager, explicit bundled DLL loading (C6)
- `model_loader.h/.cpp` + `json.h/.cpp` + `sha256.h/.cpp` — versioned model package loader: `manifest.json` schema/kind/runtime checks, file size + SHA-256 verification, JSON config, `shm_runtime_validate_model` / `shm_runtime_load_model` / `shm_runtime_get_model` and handle-scoped package storage (C7)
- CUDA provider pack loading + bounded-arena profile (C8–C9)

Rules:
- CPU-only default; GPU strictly opt-in auto-detected, silent fallback to CPU.
- No exceptions across the DLL boundary; all failures become error codes + `shm_last_error()`.
- Changes to existing `shm_*` behaviour are forbidden.
