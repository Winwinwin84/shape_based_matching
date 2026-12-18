/* ai/module_dir.cpp — CORE C7/C8: resolve the directory containing the
 * current module (shm.dll or the test executable it was compiled into). */
#include "module_dir.h"
#include "path_u8.h"

#include <filesystem>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace shm_ai
{
std::string module_dir()
{
#if defined(_WIN32)
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&module_dir), &self) ||
        !self)
        return std::string();
    wchar_t buf[32768];
    const DWORD n = GetModuleFileNameW(self, buf, DWORD(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0]))
        return std::string();
    try
    {
        std::filesystem::path p(buf, buf + n);
        return path_u8(p.parent_path());
    }
    catch (...)
    {
        return std::string();
    }
#else
    return std::string();
#endif
}
} // namespace shm_ai
