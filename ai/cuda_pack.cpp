/* ai/cuda_pack.cpp — CORE phase C8: optional CUDA inference pack probing,
 * lazy pinned-DLL preloading, and driver minimum check. */
#include "cuda_pack.h"
#include "module_dir.h"
#include "path_u8.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace shm_ai
{
namespace
{
/* Pinned CUDA/cuDNN runtime DLLs inside <module dir>\cuda (load order chosen
 * so static/dynamic dependencies are already resident). Versions:
 *   CUDA runtime 12.9.79, cuBLAS 12.9.2.10, cuFFT 11.4.1.4, NVRTC 12.9.86,
 *   cuDNN 9.10.2.21 (split DLLs).
 * The ORT CUDA provider itself (onnxruntime_providers_cuda.dll) is loaded by
 * ONNX Runtime from the module directory, not preloaded here. */
const char *const kCudaPackFiles[] = {
    "cudart64_12.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cufft64_11.dll",
    "nvrtc64_120_0.dll",
    "nvrtc-builtins64_129.dll",
    "cudnn_graph64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_adv64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn64_9.dll",
};

const char *const kRootPackFiles[] = {
    "onnxruntime_providers_cuda.dll",
    "onnxruntime_providers_shared.dll",
};

struct PackLoadState
{
    std::mutex mtx;
    bool loaded = false;
#if defined(_WIN32)
    std::vector<HMODULE> modules; /* kept loaded for process lifetime */
#endif
};

PackLoadState &pack_state()
{
    static PackLoadState *s = new PackLoadState();
    return *s;
}

bool file_exists(const fs::path &p)
{
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
}

std::string trim_copy(const std::string &s)
{
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a])))
        ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
        --b;
    return s.substr(a, b - a);
}

/* Parse "<digits>.<digits>" at the start of p (leading spaces skipped). */
bool parse_uint_pair(const char *p, int &major, int &minor)
{
    if (!p)
        return false;
    while (*p == ' ' || *p == '\t')
        ++p;
    if (!std::isdigit(static_cast<unsigned char>(*p)))
        return false;
    long a = 0;
    while (std::isdigit(static_cast<unsigned char>(*p)))
    {
        a = a * 10 + (*p - '0');
        if (a > 1000000)
            return false;
        ++p;
    }
    if (*p != '.')
        return false;
    ++p;
    if (!std::isdigit(static_cast<unsigned char>(*p)))
        return false;
    long b = 0;
    while (std::isdigit(static_cast<unsigned char>(*p)))
    {
        b = b * 10 + (*p - '0');
        if (b > 1000000)
            return false;
        ++p;
    }
    major = static_cast<int>(a);
    minor = static_cast<int>(b);
    return true;
}

#if defined(_WIN32)
std::string win_error_text(DWORD code)
{
    char buf[512] = {};
    const DWORD n = FormatMessageA(
        FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, buf,
        DWORD(sizeof(buf)), nullptr);
    if (n == 0)
        return std::string();
    std::string s(buf, n);
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '.'))
        s.pop_back();
    return s;
}
#endif
} // namespace

GpuPackInfo probe_gpu_pack()
{
    GpuPackInfo info;
#if defined(_WIN32)
    const std::string base = module_dir();
    if (base.empty())
    {
        info.missing = "module directory unavailable";
        return info;
    }
    try
    {
        const fs::path root = fs::u8path(base);
        info.dir = shm_ai::path_u8(root / "cuda");
        for (const char *name : kRootPackFiles)
        {
            if (!file_exists(root / name))
            {
                info.missing = name;
                return info;
            }
        }
        for (const char *name : kCudaPackFiles)
        {
            if (!file_exists(root / "cuda" / name))
            {
                info.missing = std::string("cuda\\") + name;
                return info;
            }
        }
        info.available = true;
    }
    catch (...)
    {
        info.missing = "GPU pack path error";
    }
#else
    info.missing = "CUDA pack supported on Windows only";
#endif
    return info;
}

bool load_gpu_pack(std::string *err)
{
    if (err)
        err->clear();
    PackLoadState &st = pack_state();
    std::lock_guard<std::mutex> lk(st.mtx);
    if (st.loaded)
        return true;
#if defined(_WIN32)
    try
    {
        const GpuPackInfo pack = probe_gpu_pack();
        if (!pack.available)
        {
            std::string msg = "GPU pack missing or incomplete";
            if (!pack.missing.empty())
                msg += ": missing " + pack.missing;
            if (err)
                *err = msg;
            return false;
        }
        /* CUDA 12 defaults to lazy module loading; make it explicit for the
         * pinned runtime when the operator has not overridden it. */
        if (GetEnvironmentVariableA("CUDA_MODULE_LOADING", nullptr, 0) == 0 &&
            GetLastError() == ERROR_ENVVAR_NOT_FOUND)
        {
            SetEnvironmentVariableA("CUDA_MODULE_LOADING", "LAZY");
        }

        const std::string base = module_dir();
        const fs::path root = fs::u8path(base);
        const fs::path cuda_dir = root / "cuda";

        auto load_one = [&](const fs::path &full) -> bool {
            HMODULE h = LoadLibraryExW(full.wstring().c_str(), nullptr,
                                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                           LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (!h)
            {
                const DWORD code = GetLastError();
                std::string msg = "cannot load " + shm_ai::path_u8(full) + " (Windows error " +
                                  std::to_string(code);
                const std::string detail = win_error_text(code);
                if (!detail.empty())
                    msg += ": " + detail;
                msg += ")";
                if (err)
                    *err = msg;
                return false;
            }
            st.modules.push_back(h);
            return true;
        };

        for (const char *name : kCudaPackFiles)
        {
            if (!load_one(cuda_dir / name))
                return false;
        }
        /* Preload the provider shared helper from the module directory; the
         * provider DLL itself is loaded by ONNX Runtime on CUDA EP append. */
        if (!load_one(root / "onnxruntime_providers_shared.dll"))
            return false;

        st.loaded = true;
        return true;
    }
    catch (const std::exception &e)
    {
        if (err)
            *err = std::string("GPU pack load exception: ") + e.what();
        return false;
    }
    catch (...)
    {
        if (err)
            *err = "GPU pack load unknown exception";
        return false;
    }
#else
    if (err)
        *err = "GPU pack supported on Windows only";
    return false;
#endif
}

bool gpu_pack_loaded()
{
    PackLoadState &st = pack_state();
    std::lock_guard<std::mutex> lk(st.mtx);
    return st.loaded;
}

DriverCheck check_driver_version(const std::string &driver_version, std::string *detail)
{
    if (detail)
        detail->clear();
    const std::string t = trim_copy(driver_version);
    if (t.empty())
    {
        if (detail)
            *detail = "NVIDIA driver version unavailable";
        return DriverCheck::Unknown;
    }

    /* cuDriverGetVersion fallback string ("CUDA 12.9"): compare driver API
     * version against the pinned CUDA runtime version. */
    if (t.size() > 5 && t.compare(0, 5, "CUDA ") == 0)
    {
        int maj = 0, min = 0;
        if (parse_uint_pair(t.c_str() + 5, maj, min))
        {
            if (maj > kCudaMinRuntimeMajor ||
                (maj == kCudaMinRuntimeMajor && min >= kCudaMinRuntimeMinor))
                return DriverCheck::Ok;
            if (detail)
            {
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "CUDA driver API %s older than %d.%d required (NVIDIA driver >= %d.%02d)",
                              t.c_str() + 5, kCudaMinRuntimeMajor, kCudaMinRuntimeMinor,
                              kCudaMinDriverMajor, kCudaMinDriverMinor);
                *detail = buf;
            }
            return DriverCheck::TooOld;
        }
    }

    int maj = 0, min = 0;
    if (!parse_uint_pair(t.c_str(), maj, min))
    {
        if (detail)
            *detail = "cannot parse NVIDIA driver version '" + t + "'";
        return DriverCheck::Unknown;
    }
    if (maj > kCudaMinDriverMajor || (maj == kCudaMinDriverMajor && min >= kCudaMinDriverMinor))
        return DriverCheck::Ok;
    if (detail)
    {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "NVIDIA driver %s is older than required %d.%02d (CUDA %d.%d runtime)",
                      t.c_str(), kCudaMinDriverMajor, kCudaMinDriverMinor, kCudaMinRuntimeMajor,
                      kCudaMinRuntimeMinor);
        *detail = buf;
    }
    return DriverCheck::TooOld;
}
} // namespace shm_ai
