# `ai/` — shared AI runtime layer (CORE, phases C4–C10)

Owned by `feature/vision-core`. Both Track A (`code2d/`) and Track B (`ocr/`) depend on
this layer; neither track duplicates runtime code here.

Contents (added by CORE phases):

- `runtime_info.cpp` — `shm_runtime_info()`: nvcuda.dll probe, free VRAM, active EP, fallback reason (C4); C8 adds the side-effect-free GPU inference readiness check (bundled ORT has `CUDAExecutionProvider`, GPU pack files present, driver >= pinned minimum)
- `device.cpp` + `shm_internal.h` — `shm_set_device()`, warm-up / auto-fallback contract (C5); C8 fills GPU warm-up with one-time CUDA session + embedded tiny-model inference
- `ort_runtime.h/.cpp` — ONNX Runtime C-API integration, process-wide thread-safe session manager, explicit bundled DLL loading (C6); C8 adds optional CUDA execution provider session params (`use_cuda`, `cuda_device_id`, `gpu_mem_limit_bytes`), bounded-arena profile, `ort_has_cuda_provider()`, `warmup_cuda()`
- `model_loader.h/.cpp` + `json.h/.cpp` + `sha256.h/.cpp` — versioned model package loader: `manifest.json` schema/kind/runtime checks, file size + SHA-256 verification, JSON config, `shm_runtime_validate_model` / `shm_runtime_load_model` / `shm_runtime_get_model` and handle-scoped package storage (C7)
- `module_dir.h/.cpp` — shared directory resolution of the current module (`shm.dll` or test exe) for bundled resources (C7/C8)
- `cuda_pack.h/.cpp` — optional CUDA inference pack: file-presence probe (no DLL loads/context), lazy preload of 14 pinned CUDA/cuDNN DLLs from `<module dir>\cuda` with `CUDA_MODULE_LOADING=LAZY`, driver minimum check (`>= 576.02`, or CUDA driver API `>= 12.9`) (C8)
- `gpu_guard.h/.cpp` — free-VRAM threshold guard (`kGpuMinFreeVramMb` 1024 MiB default, env override `SHM_GPU_MIN_FREE_MB`, `0` disables, unknown free VRAM refuses GPU); applied in `shm_runtime_info` readiness and per-index in `shm_set_device` before warm-up (C9)
- `shm_vision_stress.cpp` — C10 end-to-end pipeline stress harness (runtime probe, device select, synthetic `shm_find` stage + Track A/B placeholders, machine-readable baseline log `vision_stress_baseline.txt`); C10 ncnn Vulkan vs ORT CUDA bake-off kept ORT CUDA as the supported GPU backend (decision record `labview/VULKAN_DECISION.md`)

Rules:
- CPU-only default; GPU strictly opt-in auto-detected, silent fallback to CPU.
- No exceptions across the DLL boundary; all failures become error codes + `shm_last_error()`.
- Changes to existing `shm_*` behaviour are forbidden.
