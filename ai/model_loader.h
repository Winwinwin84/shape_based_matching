#ifndef SHM_AI_MODEL_LOADER_H
#define SHM_AI_MODEL_LOADER_H

/* ai/model_loader.h — CORE phase C7: versioned model package loader.
 *
 * Shared by Track A (code2d) and Track B (ocr). A package is a directory
 * with manifest.json (schema 1) listing files with exact size + SHA-256,
 * plus optional free-form JSON "config". load_model_package() validates
 * everything and returns a process-shared, immutable ModelPackage.
 *
 * Paths handled here are UTF-8 directory strings; returning dir/resolve_file
 * results are UTF-8 too. All failures become error codes + *err text; no
 * exceptions escape.
 */

#include "shm_api.h"
#include "json.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shm_ai
{
enum class ModelKind : int32_t
{
    Code2D = SHM_MODEL_KIND_CODE2D,
    Ocr = SHM_MODEL_KIND_OCR
};

const char *model_kind_name(ModelKind kind);
bool model_kind_from_name(const std::string &name, ModelKind &out);
/* Convert public kind integer. allow_any permits SHM_MODEL_KIND_ANY (is_any
 * set true, *out untouched). Returns false for unknown values. */
bool model_kind_from_int(int32_t value, bool allow_any, ModelKind *out, bool *is_any);

struct ModelFile
{
    std::string path;   /* normalized relative path, '/' separators */
    std::string sha256; /* 64 lowercase hex chars */
    uint64_t size = 0;
};

struct ModelPackage
{
    std::string dir;              /* canonical absolute UTF-8 directory */
    int32_t schema_version = 0;
    ModelKind kind = ModelKind::Code2D;
    std::string name;
    std::string version;
    int32_t min_runtime = 1;
    std::vector<ModelFile> files;
    Json config;                  /* always Type::Object (empty if omitted) */
    std::string manifest_sha256;  /* SHA-256 of manifest.json bytes */

    /* Look up a manifest-listed file by relative path (normalized '/'). */
    const ModelFile *find_file(const std::string &rel_path) const;
    /* Absolute UTF-8 path for a listed file, "" if not in manifest. */
    std::string resolve_file(const std::string &rel_path) const;
};

struct ModelLoadOptions
{
    bool verify_checksums = true; /* hash every listed file (default) */
};

/* Validate and build a ModelPackage from a UTF-8 directory path.
 * expected_kind: nullopt = accept any kind; otherwise manifest must match.
 * Returns SHM_OK, SHM_ERR_MODEL, SHM_ERR_UNSUPPORTED, or SHM_ERR_INTERNAL on
 * unexpected exception. Fills *err (if non-null) on failure. Thread-safe. */
int load_model_package(const std::string &dir,
                       std::optional<ModelKind> expected_kind,
                       const ModelLoadOptions &opts,
                       std::shared_ptr<const ModelPackage> *out,
                       std::string *err);

/* Directory containing the current module (shm.dll when called from the DLL,
 * the test executable when compiled into a test). UTF-8. */
std::string dll_dir();

/* Default package directory for a kind: <dll_dir>/models/<kind>. UTF-8. */
std::string default_model_dir(ModelKind kind);
} // namespace shm_ai

#endif
