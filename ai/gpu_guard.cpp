/* ai/gpu_guard.cpp — CORE phase C9: free-VRAM threshold guard. */
#include "gpu_guard.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace shm_ai
{
namespace
{
bool parse_mb(const char *s, uint64_t &out)
{
    if (!s)
        return false;
    while (*s && std::isspace(static_cast<unsigned char>(*s)))
        ++s;
    if (!std::isdigit(static_cast<unsigned char>(*s)))
        return false;
    uint64_t v = 0;
    while (std::isdigit(static_cast<unsigned char>(*s)))
    {
        const unsigned d = static_cast<unsigned>(*s - '0');
        if (v > (UINT64_MAX - d) / 10)
            return false;
        v = v * 10 + d;
        ++s;
    }
    while (*s && std::isspace(static_cast<unsigned char>(*s)))
        ++s;
    if (*s != '\0')
        return false;
    out = v;
    return true;
}
} // namespace

uint64_t gpu_min_free_vram_mb()
{
#if defined(_WIN32)
    char buf[64] = {};
    const DWORD n = GetEnvironmentVariableA("SHM_GPU_MIN_FREE_MB", buf, DWORD(sizeof(buf)));
    if (n > 0 && n < sizeof(buf))
    {
        uint64_t v = 0;
        if (parse_mb(buf, v))
            return v; /* 0 = guard disabled */
    }
#endif
    return kGpuMinFreeVramMb;
}

bool check_free_vram_guard(uint64_t free_mb, std::string *detail)
{
    if (detail)
        detail->clear();
    const uint64_t required = gpu_min_free_vram_mb();
    if (required == 0)
        return true;
    char buf[192];
    if (free_mb == 0)
    {
        std::snprintf(buf, sizeof(buf),
                      "free VRAM unavailable (NVML query failed); GPU inference requires >= %llu MB free",
                      static_cast<unsigned long long>(required));
        if (detail)
            *detail = buf;
        return false;
    }
    if (free_mb < required)
    {
        std::snprintf(buf, sizeof(buf),
                      "free VRAM %llu MB below required %llu MB (SHM_GPU_MIN_FREE_MB; free GPU memory or lower threshold)",
                      static_cast<unsigned long long>(free_mb),
                      static_cast<unsigned long long>(required));
        if (detail)
            *detail = buf;
        return false;
    }
    return true;
}
} // namespace shm_ai
