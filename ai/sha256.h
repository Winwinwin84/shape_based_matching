#ifndef SHM_AI_SHA256_H
#define SHM_AI_SHA256_H

/* ai/sha256.h — CORE phase C7: self-contained SHA-256 (FIPS 180-4).
 * Used by the model loader to verify model package files. No dependencies. */

#include <cstddef>
#include <cstdint>
#include <string>

namespace shm_ai
{
class Sha256
{
public:
    Sha256();
    void update(const void *data, size_t len);
    /* Finalizes and returns the 32-byte digest. The object must not be updated
     * afterwards. */
    void finish(uint8_t out[32]);

    static std::string hex_of(const void *data, size_t len);
    static std::string hex_of(const std::string &data);

private:
    void transform(const uint8_t block[64]);

    uint32_t h_[8];
    uint64_t total_bits_;
    uint8_t buf_[64];
    size_t buf_len_;
    bool finished_;
};

/* Hash a file (chunked read). Returns false and fills *err on I/O failure.
 * hex_out receives 64 lowercase hex chars. */
bool sha256_file(const std::string &path, std::string &hex_out, std::string *err);
} // namespace shm_ai

#endif
