#ifndef SHM_AI_CUDA_PACK_H
#define SHM_AI_CUDA_PACK_H

/* ai/cuda_pack.h — CORE phase C8: optional CUDA inference pack.
 *
 * GPU stations deploy (next to shm.dll):
 *   onnxruntime.dll                    ONNX Runtime 1.32.0 GPU (CUDA 12) build
 *   onnxruntime_providers_shared.dll   ORT provider shared helper
 *   onnxruntime_providers_cuda.dll     ORT CUDA execution provider (loaded by ORT)
 *   cuda\                              pinned CUDA/cuDNN runtime DLLs (below)
 *
 * CPU stations keep the CPU onnxruntime.dll and do not ship provider/cuda\.
 *
 * probe_gpu_pack() checks file presence only: no DLL is loaded and no CUDA
 * context is created. load_gpu_pack() lazily preloads the pinned CUDA/cuDNN
 * DLLs by full path (so system PATH copies can never shadow them) and must be
 * called before ORT appends the CUDA execution provider. The provider DLL
 * itself is loaded by ONNX Runtime from the module directory.
 */

#include <cstdint>
#include <string>

namespace shm_ai
{
/* Minimum NVIDIA display driver for the pinned CUDA 12.9 runtime DLLs
 * (CUDA 12.9 GA: Windows >= 576.02). Compared against NVML's driver version
 * (e.g. "595.79"); the "CUDA X.Y" fallback from cuDriverGetVersion requires
 * driver API >= 12.9. */
const int kCudaMinDriverMajor = 576;
const int kCudaMinDriverMinor = 2;
const int kCudaMinRuntimeMajor = 12;
const int kCudaMinRuntimeMinor = 9;

struct GpuPackInfo
{
    bool available = false;
    std::string dir;     /* UTF-8 <module dir>\cuda */
    std::string missing; /* first missing required file, e.g. "cuda\\cudnn64_9.dll" */
};

/* File-presence check for the GPU pack (no DLL loads, no CUDA context). */
GpuPackInfo probe_gpu_pack();

/* Preload pinned CUDA/cuDNN DLLs from cuda\ (idempotent, thread-safe, lazy).
 * On success CUDA_MODULE_LOADING defaults to LAZY if not already set.
 * On failure returns false and fills *err (if non-null). */
bool load_gpu_pack(std::string *err);

/* True once load_gpu_pack() has succeeded in this process. */
bool gpu_pack_loaded();

enum class DriverCheck
{
    Ok,
    TooOld,
    Unknown
};

/* Parse an NVIDIA display driver version ("595.79") or the driver-API
 * fallback string ("CUDA 12.9") and check it against the pinned CUDA runtime
 * minimum. Fills *detail with a human-readable reason on non-Ok. */
DriverCheck check_driver_version(const std::string &driver_version, std::string *detail);
} // namespace shm_ai

#endif
