/* ai/device.cpp — CORE phase C5: device selection + warm-up
 *
 * Warm-up is where the GPU runtime (C8: lazy GPU pack preload + ORT CUDA EP
 * session creation + tiny embedded-model inference) is initialized once per
 * process inside shm_set_device(), never inside a per-frame AI call. AUTO
 * falls back silently to CPU on any failure; explicit SHM_DEVICE_GPU returns
 * SHM_ERR_DEVICE with the reason.
 */
#define SHM_BUILDING_DLL
#include "shm_internal.h"
#include "gpu_guard.h"
#include "ort_runtime.h"

#include <cstdio>
#include <cstring>

namespace
{
void copy_why(char *why, size_t cap, const char *text)
{
    if (!why || cap == 0)
        return;
    if (!text)
        text = "";
    size_t n = std::strlen(text);
    if (n >= cap)
        n = cap - 1;
    std::memcpy(why, text, n);
    why[n] = '\0';
}

/* C8: real GPU runtime warm-up (lazy CUDA pack preload + tiny CUDA session
 * inference). Returns true when the GPU at index is ready to use. */
bool warmup_gpu(int32_t gpu_index, char *why, size_t why_cap)
{
    std::string err;
    if (!shm_ai::warmup_cuda(gpu_index, &err))
    {
        copy_why(why, why_cap, err.empty() ? "GPU warm-up failed" : err.c_str());
        return false;
    }
    return true;
}
} // namespace

namespace shm_internal
{
int resolve_device(int32_t mode, int32_t index, bool *gpu_active, char *why, size_t why_cap)
{
    if (gpu_active)
        *gpu_active = false;
    if (why && why_cap)
        why[0] = '\0';

    if (mode == SHM_DEVICE_CPU)
        return SHM_OK;

    if (mode != SHM_DEVICE_AUTO && mode != SHM_DEVICE_GPU)
    {
        copy_why(why, why_cap, "mode must be SHM_DEVICE_AUTO, SHM_DEVICE_CPU or SHM_DEVICE_GPU");
        return SHM_ERR_INVALID_ARG;
    }

    ShmRuntimeInfo info;
    if (shm_runtime_info(&info) != SHM_OK)
    {
        copy_why(why, why_cap, "runtime probe failed");
        return mode == SHM_DEVICE_AUTO ? SHM_OK : SHM_ERR_DEVICE;
    }

    if (mode == SHM_DEVICE_AUTO)
    {
        /* Silent fallback to CPU is the contract for AUTO. */
        if (!info.has_nvidia_gpu || info.gpu_count <= 0 || !info.gpu_inference_available)
            return SHM_OK;
        char w[SHM_RUNTIME_REASON_LEN] = {};
        if (!warmup_gpu(0, w, sizeof(w)))
        {
            copy_why(why, why_cap, w);
            return SHM_OK;
        }
        if (gpu_active)
            *gpu_active = true;
        return SHM_OK;
    }

    /* SHM_DEVICE_GPU: explicit request, never silently falls back. */
    if (!info.has_nvidia_gpu || info.gpu_count <= 0)
    {
        copy_why(why, why_cap, info.fallback_reason[0] ? info.fallback_reason : "no NVIDIA GPU available");
        return SHM_ERR_DEVICE;
    }
    if (index < 0 || index >= info.gpu_count)
    {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "GPU index %d out of range (0..%d)", index,
                      info.gpu_count - 1);
        copy_why(why, why_cap, buf);
        return SHM_ERR_DEVICE;
    }
    if (!info.gpu_inference_available)
    {
        copy_why(why, why_cap,
                 info.fallback_reason[0] ? info.fallback_reason : "GPU inference runtime unavailable");
        return SHM_ERR_DEVICE;
    }
    /* C9: per-index free-VRAM guard (the probe above checks GPU 0; explicit
     * index > 0 must also satisfy the reserve before warm-up). */
    {
        std::string guard_detail;
        if (!shm_ai::check_free_vram_guard(info.gpus[index].free_vram_mb, &guard_detail))
        {
            copy_why(why, why_cap, guard_detail.c_str());
            return SHM_ERR_DEVICE;
        }
    }
    if (!warmup_gpu(index, why, why_cap))
        return SHM_ERR_DEVICE;
    if (gpu_active)
        *gpu_active = true;
    return SHM_OK;
}
} // namespace shm_internal
