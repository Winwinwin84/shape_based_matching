# `ai/` — shared AI runtime layer (CORE, phases C4–C10)

Owned by `feature/vision-core`. Both Track A (`code2d/`) and Track B (`ocr/`) depend on
this layer; neither track duplicates runtime code here.

Planned contents (added by CORE phases):

- `runtime_info.h/.cpp` — `shm_runtime_info()`: nvcuda.dll probe, free VRAM, active EP, fallback reason (C4)
- `device.h/.cpp` — `shm_set_device()`, warm-up / auto-fallback contract (C5)
- `ort_session.h/.cpp` — ONNX Runtime integration, per-process thread-safe session manager (C6)
- `model_loader.h/.cpp` — versioned model/config dir loader (C7)
- CUDA provider pack loading + bounded-arena profile (C8–C9)

Rules:
- CPU-only default; GPU strictly opt-in auto-detected, silent fallback to CPU.
- No exceptions across the DLL boundary; all failures become error codes + `shm_last_error()`.
- Changes to existing `shm_*` behaviour are forbidden.
