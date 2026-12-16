/* ai/runtime_info.cpp — CORE phase C4: shm_runtime_info()
 *
 * Probes the NVIDIA driver lazily through nvcuda.dll (driver API, no CUDA
 * toolkit import lib) and optionally nvml.dll for free VRAM. On CPU-only
 * machines the LoadLibrary fails and the function returns a clean CPU-only
 * report — no crash, no side effects, no CUDA context is ever created.
 */
#define SHM_BUILDING_DLL
#include "shm_api.h"
#include "shm_internal.h"
#include "ort_runtime.h"
#include "cuda_pack.h"
#include "gpu_guard.h"

#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace
{
void copy_str(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0)
        return;
    if (!src)
        src = "";
    size_t len = std::strlen(src);
    if (len >= cap)
        len = cap - 1;
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

/* Whether a GPU *inference* runtime can actually be used right now (C8).
 * Checks only cheap, side-effect-free facts: ORT build exposes
 * CUDAExecutionProvider, the GPU pack files exist, and the display driver meets
 * the pinned CUDA 12.9 minimum. No provider DLL is loaded and no CUDA context
 * is created here; the real warm-up happens inside shm_set_device(). */
bool probe_gpu_inference(const ShmRuntimeInfo *info, char *why, size_t why_cap)
{
    if (!shm_ai::ort_available())
    {
        copy_str(why, why_cap, "ONNX Runtime unavailable in this build (AI runtime absent)");
        return false;
    }
    if (!shm_ai::ort_has_cuda_provider())
    {
        copy_str(why, why_cap,
                 "bundled onnxruntime.dll is CPU-only (no CUDA provider; deploy GPU ORT 1.32.0)");
        return false;
    }
    const shm_ai::GpuPackInfo pack = shm_ai::probe_gpu_pack();
    if (!pack.available)
    {
        const std::string msg =
            "GPU pack incomplete: missing " + (pack.missing.empty() ? "files" : pack.missing);
        copy_str(why, why_cap, msg.c_str());
        return false;
    }
    std::string detail;
    const shm_ai::DriverCheck dc =
        shm_ai::check_driver_version(info ? info->driver_version : "", &detail);
    if (dc != shm_ai::DriverCheck::Ok)
    {
        if (detail.empty())
            detail = "NVIDIA driver version not supported";
        copy_str(why, why_cap, detail.c_str());
        return false;
    }
    /* C9: refuse the GPU inference path when free VRAM is unknown or below
     * the configured reserve (refuses before any CUDA context/session). */
    const uint64_t free_mb = (info && info->gpu_count > 0) ? info->gpus[0].free_vram_mb : 0;
    std::string guard_detail;
    if (!shm_ai::check_free_vram_guard(free_mb, &guard_detail))
    {
        copy_str(why, why_cap, guard_detail.c_str());
        return false;
    }
    return true;
}

#if defined(_WIN32)
typedef int(__stdcall *cuInit_t)(unsigned int);
typedef int(__stdcall *cuDeviceGetCount_t)(int *);
typedef int(__stdcall *cuDeviceGet_t)(int *, int);
typedef int(__stdcall *cuDeviceGetName_t)(char *, int, int);
typedef int(__stdcall *cuDeviceGetAttribute_t)(int *, int, int);
typedef int(__stdcall *cuDriverGetVersion_t)(int *);
typedef int(__stdcall *cuDeviceTotalMem_t)(unsigned long long *, int);

static const int kAttrComputeMajor = 75; /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */
static const int kAttrComputeMinor = 76; /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */

struct NvmlMemory
{
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};
typedef int(__stdcall *nvmlInit_t)(void);
typedef int(__stdcall *nvmlShutdown_t)(void);
typedef int(__stdcall *nvmlGetHandle_t)(unsigned int, void **);
typedef int(__stdcall *nvmlGetMemory_t)(void *, NvmlMemory *);
typedef int(__stdcall *nvmlGetDriverVersion_t)(char *, unsigned int);

struct NvmlProbe
{
    HMODULE dll = nullptr;
    nvmlShutdown_t shutdown = nullptr;
    nvmlGetHandle_t get_handle = nullptr;
    nvmlGetMemory_t get_memory = nullptr;
    nvmlGetDriverVersion_t get_driver_version = nullptr;
    bool ok = false;

    NvmlProbe()
    {
        dll = LoadLibraryA("nvml.dll");
        if (!dll)
        {
            /* Some driver installs keep nvml.dll only in NVSMI next to nvidia-smi. */
            dll = LoadLibraryA("nvml.dll");
        }
        if (!dll)
            return;
        nvmlInit_t init = reinterpret_cast<nvmlInit_t>(GetProcAddress(dll, "nvmlInit_v2"));
        if (!init)
            init = reinterpret_cast<nvmlInit_t>(GetProcAddress(dll, "nvmlInit"));
        shutdown = reinterpret_cast<nvmlShutdown_t>(GetProcAddress(dll, "nvmlShutdown"));
        get_handle = reinterpret_cast<nvmlGetHandle_t>(GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2"));
        if (!get_handle)
            get_handle = reinterpret_cast<nvmlGetHandle_t>(GetProcAddress(dll, "nvmlDeviceGetHandleByIndex"));
        get_memory = reinterpret_cast<nvmlGetMemory_t>(GetProcAddress(dll, "nvmlDeviceGetMemoryInfo"));
        get_driver_version = reinterpret_cast<nvmlGetDriverVersion_t>(GetProcAddress(dll, "nvmlSystemGetDriverVersion"));
        ok = init && get_handle && get_memory && init() == 0;
    }
    ~NvmlProbe()
    {
        if (ok && shutdown)
            shutdown();
        if (dll)
            FreeLibrary(dll);
    }
    bool free_mb(unsigned int index, unsigned long long &out_mb) const
    {
        if (!ok)
            return false;
        void *dev = nullptr;
        if (get_handle(index, &dev) != 0 || !dev)
            return false;
        NvmlMemory mem{};
        if (get_memory(dev, &mem) != 0)
            return false;
        out_mb = mem.free >> 20;
        return true;
    }
};
#endif
} // namespace

extern "C" SHM_EXPORT int SHM_CALL shm_runtime_info(ShmRuntimeInfo *out_info)
{
    if (!out_info)
    {
        shm_internal::set_last_error("shm_runtime_info: out_info is NULL");
        return SHM_ERR_INVALID_ARG;
    }

    std::memset(out_info, 0, sizeof(*out_info));
    out_info->active_device = SHM_DEVICE_CPU;
    out_info->active_gpu_index = -1;
    copy_str(out_info->active_ep, sizeof(out_info->active_ep), "cpu");

#if defined(_WIN32)
    HMODULE cuda = LoadLibraryA("nvcuda.dll");
    if (!cuda)
    {
        copy_str(out_info->fallback_reason, sizeof(out_info->fallback_reason),
                 "nvcuda.dll not found (no NVIDIA CUDA driver)");
        return SHM_OK;
    }

    struct CudaApi
    {
        HMODULE mod;
        cuInit_t cuInit;
        cuDeviceGetCount_t cuDeviceGetCount;
        cuDeviceGet_t cuDeviceGet;
        cuDeviceGetName_t cuDeviceGetName;
        cuDeviceGetAttribute_t cuDeviceGetAttribute;
        cuDriverGetVersion_t cuDriverGetVersion;
        cuDeviceTotalMem_t cuDeviceTotalMem;
    };
    CudaApi api{};
    api.mod = cuda;
    api.cuInit = reinterpret_cast<cuInit_t>(GetProcAddress(cuda, "cuInit"));
    api.cuDeviceGetCount = reinterpret_cast<cuDeviceGetCount_t>(GetProcAddress(cuda, "cuDeviceGetCount"));
    api.cuDeviceGet = reinterpret_cast<cuDeviceGet_t>(GetProcAddress(cuda, "cuDeviceGet"));
    api.cuDeviceGetName = reinterpret_cast<cuDeviceGetName_t>(GetProcAddress(cuda, "cuDeviceGetName"));
    api.cuDeviceGetAttribute = reinterpret_cast<cuDeviceGetAttribute_t>(GetProcAddress(cuda, "cuDeviceGetAttribute"));
    api.cuDriverGetVersion = reinterpret_cast<cuDriverGetVersion_t>(GetProcAddress(cuda, "cuDriverGetVersion"));
    api.cuDeviceTotalMem = reinterpret_cast<cuDeviceTotalMem_t>(GetProcAddress(cuda, "cuDeviceTotalMem_v2"));
    if (!api.cuDeviceTotalMem)
        api.cuDeviceTotalMem = reinterpret_cast<cuDeviceTotalMem_t>(GetProcAddress(cuda, "cuDeviceTotalMem"));

    auto release = [&]() { FreeLibrary(cuda); };

    if (!api.cuInit || !api.cuDeviceGetCount || !api.cuDeviceGet || !api.cuDeviceGetName ||
        !api.cuDeviceGetAttribute)
    {
        copy_str(out_info->fallback_reason, sizeof(out_info->fallback_reason),
                 "nvcuda.dll missing required CUDA driver entry points");
        release();
        return SHM_OK;
    }

    int rc = api.cuInit(0);
    if (rc != 0)
    {
        std::snprintf(out_info->fallback_reason, sizeof(out_info->fallback_reason),
                      "cuInit failed (CUDA error %d)", rc);
        release();
        return SHM_OK;
    }

    int count = 0;
    if (api.cuDeviceGetCount(&count) != 0 || count <= 0)
    {
        copy_str(out_info->fallback_reason, sizeof(out_info->fallback_reason),
                 "no CUDA devices found");
        release();
        return SHM_OK;
    }

    NvmlProbe nvml;
    /* Display driver version (e.g. "551.86") comes from NVML; the CUDA driver
     * API version (e.g. 12.4) is only a fallback when NVML is unavailable. */
    bool have_driver = false;
    if (nvml.ok && nvml.get_driver_version &&
        nvml.get_driver_version(out_info->driver_version, SHM_RUNTIME_DRIVER_LEN) == 0)
        have_driver = true;
    if (!have_driver && api.cuDriverGetVersion)
    {
        int ver = 0;
        if (api.cuDriverGetVersion(&ver) == 0 && ver > 0)
        {
            std::snprintf(out_info->driver_version, sizeof(out_info->driver_version),
                          "CUDA %d.%d", ver / 1000, (ver % 1000) / 10);
            have_driver = true;
        }
    }

    out_info->has_nvidia_gpu = 1;
    out_info->gpu_count = count < SHM_RUNTIME_MAX_GPUS ? count : SHM_RUNTIME_MAX_GPUS;

    for (int i = 0; i < out_info->gpu_count; ++i)
    {
        ShmGpuInfo &g = out_info->gpus[i];
        int dev = 0;
        if (api.cuDeviceGet(&dev, i) != 0)
            continue;
        api.cuDeviceGetName(g.name, SHM_RUNTIME_GPU_NAME_LEN, dev);
        g.name[SHM_RUNTIME_GPU_NAME_LEN - 1] = '\0';
        int major = 0, minor = 0;
        if (api.cuDeviceGetAttribute(&major, kAttrComputeMajor, dev) == 0)
            g.compute_major = major;
        if (api.cuDeviceGetAttribute(&minor, kAttrComputeMinor, dev) == 0)
            g.compute_minor = minor;
        if (api.cuDeviceTotalMem)
        {
            unsigned long long total = 0;
            if (api.cuDeviceTotalMem(&total, dev) == 0)
                g.total_vram_mb = total >> 20;
        }
        unsigned long long free_mb = 0;
        if (nvml.free_mb(static_cast<unsigned int>(i), free_mb))
            g.free_vram_mb = free_mb;
    }

    char why[SHM_RUNTIME_REASON_LEN] = {};
    if (probe_gpu_inference(out_info, why, sizeof(why)))
    {
        out_info->gpu_inference_available = 1;
        out_info->active_device = SHM_DEVICE_GPU;
        out_info->active_gpu_index = 0;
        copy_str(out_info->active_ep, sizeof(out_info->active_ep), "cuda");
    }
    else
    {
        out_info->gpu_inference_available = 0;
        out_info->active_device = SHM_DEVICE_CPU;
        out_info->active_gpu_index = -1;
        copy_str(out_info->active_ep, sizeof(out_info->active_ep), "cpu");
        copy_str(out_info->fallback_reason, sizeof(out_info->fallback_reason), why);
    }

    release();
#else
    copy_str(out_info->fallback_reason, sizeof(out_info->fallback_reason),
             "NVIDIA GPU probe implemented on Windows only");
#endif

    return SHM_OK;
}
