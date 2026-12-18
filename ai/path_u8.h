#ifndef SHM_AI_PATH_U8_H
#define SHM_AI_PATH_U8_H
/* ai/path_u8.h — UTF-8 std::string from a std::filesystem::path.
 * C++20 changed path::u8string() to return std::u8string (char8_t); this is
 * the byte-preserving cast back to std::string (the bytes are already UTF-8).
 * Needed since the project moved to C++20 for zxing-cpp 3.2.2. */
#include <filesystem>
#include <string>

namespace shm_ai
{
inline std::string path_u8(const std::filesystem::path &p)
{
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char *>(u.data()), u.size());
}
} // namespace shm_ai

#endif /* SHM_AI_PATH_U8_H */
