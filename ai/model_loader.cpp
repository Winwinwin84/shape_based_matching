/* ai/model_loader.cpp — CORE phase C7: versioned model package loader
 * (manifest.json schema 1 + file presence/size/SHA-256 validation + config). */
#define SHM_BUILDING_DLL
#include "model_loader.h"
#include "shm_internal.h"
#include "sha256.h"

#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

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
void set_err(std::string *err, const std::string &msg)
{
    if (err)
        *err = msg;
}

bool has_control_char(const std::string &s)
{
    for (unsigned char c : s)
        if (c < 0x20 || c == 0x7f)
            return true;
    return false;
}

bool valid_hex_digest(const std::string &s)
{
    if (s.size() != 64)
        return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
            return false;
    return true;
}

int hex_val(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return c - 'A' + 10;
}

std::string to_lower_hex(const std::string &s)
{
    std::string out;
    out.reserve(64);
    for (char c : s)
    {
        static const char HEX[] = "0123456789abcdef";
        out.push_back(HEX[hex_val(c)]);
    }
    return out;
}

bool is_reserved_windows_name(const std::string &comp)
{
    /* Device names are reserved regardless of extension (CON, CON.txt, ...). */
    std::string base = comp;
    const size_t dot = base.find('.');
    if (dot != std::string::npos)
        base = base.substr(0, dot);
    for (char &c : base)
        c = char(std::toupper(static_cast<unsigned char>(c)));
    if (base == "CON" || base == "PRN" || base == "AUX" || base == "NUL")
        return true;
    if (base.size() == 4 && (base.compare(0, 3, "COM") == 0 || base.compare(0, 3, "LPT") == 0) &&
        base[3] >= '1' && base[3] <= '9')
        return true;
    return false;
}

/* Validates a manifest-relative file path and returns it normalized with '/'
 * separators. Rejects absolute paths, drive/ADS colons, '.'/'..', empty
 * components, control characters and Windows-reserved names. */
bool normalize_rel_path(const std::string &in, std::string &out, std::string &why)
{
    out.clear();
    if (in.empty())
    {
        why = "empty path";
        return false;
    }
    if (has_control_char(in))
    {
        why = "control character in path";
        return false;
    }
    if (in[0] == '/' || in[0] == '\\')
    {
        why = "absolute paths are not allowed";
        return false;
    }
    size_t start = 0;
    while (start <= in.size())
    {
        size_t end = start;
        while (end < in.size() && in[end] != '/' && in[end] != '\\')
            ++end;
        const std::string comp = in.substr(start, end - start);
        if (comp.empty())
        {
            why = "empty path component";
            return false;
        }
        if (comp == "." || comp == "..")
        {
            why = "path traversal ('" + comp + "') is not allowed";
            return false;
        }
        if (comp.find(':') != std::string::npos)
        {
            why = "colon in path component is not allowed";
            return false;
        }
        if (comp.back() == ' ' || comp.back() == '.')
        {
            why = "path component may not end with space or dot";
            return false;
        }
        if (is_reserved_windows_name(comp))
        {
            why = "Windows reserved device name in path";
            return false;
        }
        if (!out.empty())
            out.push_back('/');
        out += comp;
        if (end == in.size())
            break;
        start = end + 1;
    }
    return true;
}

void copy_field(char *dst, size_t cap, const std::string &src)
{
    if (!dst || cap == 0)
        return;
    size_t n = src.size();
    if (n >= cap)
        n = cap - 1;
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

void fill_model_info(const ModelPackage &pkg, ShmModelInfo *out)
{
    std::memset(out, 0, sizeof(*out));
    out->kind = static_cast<int32_t>(pkg.kind);
    out->schema_version = pkg.schema_version;
    out->file_count = static_cast<int32_t>(pkg.files.size());
    out->reserved = 0;
    copy_field(out->name, sizeof(out->name), pkg.name);
    copy_field(out->version, sizeof(out->version), pkg.version);
    copy_field(out->dir, sizeof(out->dir), pkg.dir);
    copy_field(out->manifest_sha256, sizeof(out->manifest_sha256), pkg.manifest_sha256);
}

std::string path_to_utf8(const fs::path &p)
{
    return p.u8string();
}

/* Public API paths arrive as narrow strings from the caller (LabVIEW ANSI on
 * Windows); convert to UTF-8 for the loader's internal convention. */
std::string input_path_to_utf8(const char *path)
{
    if (!path || !path[0])
        return std::string();
    try
    {
        return fs::path(std::string(path)).u8string();
    }
    catch (...)
    {
        return std::string(path);
    }
}

void set_api_error(const char *fn, const std::string &msg)
{
    std::string full = std::string(fn) + ": " + msg;
    shm_internal::set_last_error(full.c_str());
}
} // namespace

const char *model_kind_name(ModelKind kind)
{
    switch (kind)
    {
    case ModelKind::Code2D:
        return "code2d";
    case ModelKind::Ocr:
        return "ocr";
    }
    return "unknown";
}

bool model_kind_from_name(const std::string &name, ModelKind &out)
{
    if (name == "code2d")
    {
        out = ModelKind::Code2D;
        return true;
    }
    if (name == "ocr")
    {
        out = ModelKind::Ocr;
        return true;
    }
    return false;
}

bool model_kind_from_int(int32_t value, bool allow_any, ModelKind *out, bool *is_any)
{
    if (is_any)
        *is_any = false;
    if (value == SHM_MODEL_KIND_ANY)
    {
        if (!allow_any)
            return false;
        if (is_any)
            *is_any = true;
        return true;
    }
    if (value == SHM_MODEL_KIND_CODE2D)
    {
        if (out)
            *out = ModelKind::Code2D;
        return true;
    }
    if (value == SHM_MODEL_KIND_OCR)
    {
        if (out)
            *out = ModelKind::Ocr;
        return true;
    }
    return false;
}

const ModelFile *ModelPackage::find_file(const std::string &rel_path) const
{
    for (const auto &f : files)
        if (f.path == rel_path)
            return &f;
    return nullptr;
}

std::string ModelPackage::resolve_file(const std::string &rel_path) const
{
    if (!find_file(rel_path))
        return std::string();
    try
    {
        return path_to_utf8(fs::u8path(dir) / fs::u8path(rel_path));
    }
    catch (...)
    {
        return std::string();
    }
}

std::string dll_dir()
{
#if defined(_WIN32)
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&dll_dir), &self) ||
        !self)
        return std::string();
    wchar_t buf[32768];
    const DWORD n = GetModuleFileNameW(self, buf, DWORD(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0]))
        return std::string();
    try
    {
        fs::path p(buf, buf + n);
        return path_to_utf8(p.parent_path());
    }
    catch (...)
    {
        return std::string();
    }
#else
    return std::string();
#endif
}

std::string default_model_dir(ModelKind kind)
{
    const std::string base = dll_dir();
    try
    {
        fs::path p = base.empty() ? fs::path("models") : (fs::u8path(base) / "models");
        p /= model_kind_name(kind);
        return path_to_utf8(p);
    }
    catch (...)
    {
        return std::string("models/") + model_kind_name(kind);
    }
}

int load_model_package(const std::string &dir,
                       std::optional<ModelKind> expected_kind,
                       const ModelLoadOptions &opts,
                       std::shared_ptr<const ModelPackage> *out,
                       std::string *err)
{
    if (err)
        err->clear();
    if (!out)
    {
        set_err(err, "model loader: null output");
        return SHM_ERR_INVALID_ARG;
    }
    out->reset();

    try
    {
        if (dir.empty())
        {
            set_err(err, "model directory is empty");
            return SHM_ERR_MODEL;
        }
        fs::path given = fs::u8path(dir);
        std::error_code ec;
        if (!fs::exists(given, ec) || ec)
        {
            set_err(err, "model directory not found: " + dir);
            return SHM_ERR_MODEL;
        }
        if (!fs::is_directory(given, ec) || ec)
        {
            set_err(err, "model path is not a directory: " + dir);
            return SHM_ERR_MODEL;
        }
        const fs::path cdir = fs::canonical(given, ec);
        if (ec)
        {
            set_err(err, "cannot resolve model directory: " + dir);
            return SHM_ERR_MODEL;
        }
        const std::string cdir_u8 = path_to_utf8(cdir);
        const fs::path manifest_path = cdir / "manifest.json";
        if (!fs::is_regular_file(manifest_path, ec) || ec)
        {
            set_err(err, "manifest.json not found in model directory: " + cdir_u8);
            return SHM_ERR_MODEL;
        }

        /* Read manifest (bounded to 4 MiB). */
        const uint64_t MAX_MANIFEST_BYTES = 4u * 1024u * 1024u;
        std::ifstream mf(manifest_path, std::ios::binary);
        if (!mf)
        {
            set_err(err, "cannot open manifest.json in model directory: " + cdir_u8);
            return SHM_ERR_MODEL;
        }
        mf.seekg(0, std::ios::end);
        const std::streamoff msize = mf.tellg();
        if (msize < 0)
        {
            set_err(err, "cannot determine manifest.json size");
            return SHM_ERR_MODEL;
        }
        if (uint64_t(msize) > MAX_MANIFEST_BYTES)
        {
            set_err(err, "manifest.json is too large (" + std::to_string(msize) +
                             " bytes; limit " + std::to_string(MAX_MANIFEST_BYTES) + ")");
            return SHM_ERR_MODEL;
        }
        mf.seekg(0, std::ios::beg);
        std::string manifest_text(static_cast<size_t>(msize), '\0');
        if (msize > 0)
        {
            mf.read(&manifest_text[0], msize);
            if (!mf || mf.gcount() != msize)
            {
                set_err(err, "cannot read manifest.json");
                return SHM_ERR_MODEL;
            }
        }
        mf.close();

        Json root;
        std::string jerr;
        if (!parse_json(manifest_text, root, &jerr))
        {
            set_err(err, "manifest.json: " + jerr);
            return SHM_ERR_MODEL;
        }
        if (!root.is_object())
        {
            set_err(err, "manifest.json: top-level value must be an object");
            return SHM_ERR_MODEL;
        }

        auto require = [&](const char *key, const Json *&out_j) -> bool
        {
            out_j = root.find(key);
            if (!out_j)
            {
                set_err(err, std::string("manifest.json: missing required field '") + key + "'");
                return false;
            }
            return true;
        };

        /* schema */
        const Json *js = nullptr;
        if (!require("schema", js))
            return SHM_ERR_MODEL;
        if (!js->is_number() || !js->is_integer)
        {
            set_err(err, "manifest.json: field 'schema' must be an integer");
            return SHM_ERR_MODEL;
        }
        if (js->integer < 1)
        {
            set_err(err, "manifest.json: invalid schema " + std::to_string(js->integer));
            return SHM_ERR_MODEL;
        }
        if (js->integer > SHM_MODEL_SCHEMA_VERSION)
        {
            set_err(err, "manifest.json: unsupported schema " + std::to_string(js->integer) +
                             " (this build supports schema " +
                             std::to_string(SHM_MODEL_SCHEMA_VERSION) + ")");
            return SHM_ERR_UNSUPPORTED;
        }
        const int32_t schema_version = int32_t(js->integer);

        /* kind */
        const Json *jk = nullptr;
        if (!require("kind", jk))
            return SHM_ERR_MODEL;
        if (!jk->is_string() || jk->string.empty())
        {
            set_err(err, "manifest.json: field 'kind' must be a non-empty string");
            return SHM_ERR_MODEL;
        }
        ModelKind kind = ModelKind::Code2D;
        if (!model_kind_from_name(jk->string, kind))
        {
            set_err(err, "manifest.json: unknown kind '" + jk->string +
                             "' (expected \"code2d\" or \"ocr\")");
            return SHM_ERR_MODEL;
        }
        if (expected_kind && *expected_kind != kind)
        {
            set_err(err, "model kind '" + jk->string + "' does not match expected kind '" +
                             model_kind_name(*expected_kind) + "'");
            return SHM_ERR_MODEL;
        }

        auto require_text = [&](const char *key, size_t max_len, std::string &out_s) -> bool
        {
            const Json *j = root.find(key);
            if (!j)
            {
                set_err(err, std::string("manifest.json: missing required field '") + key + "'");
                return false;
            }
            if (!j->is_string() || j->string.empty() || has_control_char(j->string))
            {
                set_err(err, std::string("manifest.json: field '") + key +
                                 "' must be a non-empty string without control characters");
                return false;
            }
            if (max_len > 0 && j->string.size() > max_len)
            {
                set_err(err, std::string("manifest.json: field '") + key + "' is too long (" +
                                 std::to_string(j->string.size()) + " bytes; max " +
                                 std::to_string(max_len) + ")");
                return false;
            }
            out_s = j->string;
            return true;
        };

        std::string name, version;
        if (!require_text("name", SHM_MODEL_NAME_LEN - 1, name))
            return SHM_ERR_MODEL;
        if (!require_text("version", SHM_MODEL_VERSION_LEN - 1, version))
            return SHM_ERR_MODEL;

        /* min_runtime */
        int32_t min_runtime = 1;
        if (const Json *jm = root.find("min_runtime"))
        {
            if (!jm->is_number() || !jm->is_integer || jm->integer < 1)
            {
                set_err(err, "manifest.json: field 'min_runtime' must be an integer >= 1");
                return SHM_ERR_MODEL;
            }
            if (jm->integer > SHM_MODEL_RUNTIME_VERSION)
            {
                set_err(err, "model requires runtime version " + std::to_string(jm->integer) +
                                 ", this build is " + std::to_string(SHM_MODEL_RUNTIME_VERSION));
                return SHM_ERR_UNSUPPORTED;
            }
            min_runtime = int32_t(jm->integer);
        }

        /* files */
        const Json *jf = nullptr;
        if (!require("files", jf))
            return SHM_ERR_MODEL;
        if (!jf->is_array() || jf->array.empty())
        {
            set_err(err, "manifest.json: field 'files' must be a non-empty array");
            return SHM_ERR_MODEL;
        }

        std::vector<ModelFile> files;
        files.reserve(jf->array.size());
        for (size_t i = 0; i < jf->array.size(); ++i)
        {
            const std::string prefix = "manifest.json: files[" + std::to_string(i) + "]";
            const Json &entry = jf->array[i];
            if (!entry.is_object())
            {
                set_err(err, prefix + ": entry must be an object");
                return SHM_ERR_MODEL;
            }
            const Json *jp = entry.find("path");
            if (!jp || !jp->is_string())
            {
                set_err(err, prefix + ": missing or non-string 'path'");
                return SHM_ERR_MODEL;
            }
            std::string norm, why;
            if (!normalize_rel_path(jp->string, norm, why))
            {
                set_err(err, prefix + ": invalid path '" + jp->string + "': " + why);
                return SHM_ERR_MODEL;
            }
            for (const auto &f : files)
            {
                if (f.path == norm)
                {
                    set_err(err, prefix + ": duplicate file path '" + norm + "'");
                    return SHM_ERR_MODEL;
                }
            }
            const Json *jh = entry.find("sha256");
            if (!jh || !jh->is_string() || !valid_hex_digest(jh->string))
            {
                set_err(err, prefix + ": 'sha256' must be 64 hex characters");
                return SHM_ERR_MODEL;
            }
            const std::string expected_hex = to_lower_hex(jh->string);
            const Json *jsz = entry.find("size");
            if (!jsz || !jsz->is_number() || !jsz->is_integer || jsz->integer < 0)
            {
                set_err(err, prefix + ": 'size' must be a non-negative integer");
                return SHM_ERR_MODEL;
            }
            const uint64_t expected_size = uint64_t(jsz->integer);

            const fs::path abs = cdir / fs::u8path(norm);
            std::error_code fec;
            if (!fs::is_regular_file(abs, fec) || fec)
            {
                set_err(err, prefix + ": model file '" + norm + "' is missing or not a regular file");
                return SHM_ERR_MODEL;
            }
            const uint64_t actual_size = fs::file_size(abs, fec);
            if (fec)
            {
                set_err(err, prefix + ": cannot stat model file '" + norm + "'");
                return SHM_ERR_MODEL;
            }
            if (actual_size != expected_size)
            {
                set_err(err, prefix + ": model file '" + norm + "': size mismatch (manifest " +
                                 std::to_string(expected_size) + ", actual " +
                                 std::to_string(actual_size) + ")");
                return SHM_ERR_MODEL;
            }
            if (opts.verify_checksums)
            {
                std::string actual_hex, herr;
                if (!sha256_file(path_to_utf8(abs), actual_hex, &herr))
                {
                    set_err(err, prefix + ": model file '" + norm + "': " + herr);
                    return SHM_ERR_MODEL;
                }
                if (actual_hex != expected_hex)
                {
                    set_err(err, prefix + ": model file '" + norm +
                                     "': sha256 mismatch (manifest " + expected_hex +
                                     ", actual " + actual_hex + ")");
                    return SHM_ERR_MODEL;
                }
            }
            ModelFile mf_entry;
            mf_entry.path = norm;
            mf_entry.sha256 = expected_hex;
            mf_entry.size = expected_size;
            files.push_back(std::move(mf_entry));
        }

        /* config (optional object) */
        Json config;
        config.type = Json::Type::Object;
        if (const Json *jc = root.find("config"))
        {
            if (!jc->is_object())
            {
                set_err(err, "manifest.json: field 'config' must be an object");
                return SHM_ERR_MODEL;
            }
            config = *jc;
        }

        auto pkg = std::make_shared<ModelPackage>();
        pkg->dir = cdir_u8;
        pkg->schema_version = schema_version;
        pkg->kind = kind;
        pkg->name = std::move(name);
        pkg->version = std::move(version);
        pkg->min_runtime = min_runtime;
        pkg->files = std::move(files);
        pkg->config = std::move(config);
        pkg->manifest_sha256 = Sha256::hex_of(manifest_text);
        *out = std::move(pkg);
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        set_err(err, std::string("model loader exception: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_err(err, "model loader unknown exception");
        return SHM_ERR_INTERNAL;
    }
}
} // namespace shm_ai

/* ---------------------------------------------------------------------- */
/* Public C API (shm_runtime_* model package functions, CORE C7)          */
/* ---------------------------------------------------------------------- */
extern "C" {

SHM_EXPORT int SHM_CALL shm_runtime_validate_model(const char *model_dir, int32_t expected_kind,
                                                   ShmModelInfo *out_info)
{
    using namespace shm_ai;
    const char *FN = "shm_runtime_validate_model";
    try
    {
        if (!out_info)
        {
            set_api_error(FN, "out_info is NULL");
            return SHM_ERR_INVALID_ARG;
        }
        std::memset(out_info, 0, sizeof(*out_info));

        ModelKind kind = ModelKind::Code2D;
        bool any = false;
        if (!model_kind_from_int(expected_kind, true, &kind, &any))
        {
            set_api_error(FN,
                          "expected_kind must be SHM_MODEL_KIND_ANY, SHM_MODEL_KIND_CODE2D or SHM_MODEL_KIND_OCR");
            return SHM_ERR_INVALID_ARG;
        }

        std::string dir;
        if (model_dir && model_dir[0])
        {
            dir = input_path_to_utf8(model_dir);
        }
        else if (any)
        {
            set_api_error(FN, "model_dir is empty and expected_kind is SHM_MODEL_KIND_ANY");
            return SHM_ERR_INVALID_ARG;
        }
        else
        {
            dir = default_model_dir(kind);
        }

        std::shared_ptr<const ModelPackage> pkg;
        std::string err;
        const std::optional<ModelKind> expected =
            any ? std::nullopt : std::optional<ModelKind>(kind);
        const int rc = load_model_package(dir, expected, ModelLoadOptions(), &pkg, &err);
        if (rc != SHM_OK)
        {
            set_api_error(FN, err.empty() ? "model package invalid" : err);
            return rc;
        }
        fill_model_info(*pkg, out_info);
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        set_api_error(FN, std::string("exception: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_api_error(FN, "unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_runtime_load_model(ShmHandle handle, int32_t kind, const char *model_dir)
{
    using namespace shm_ai;
    const char *FN = "shm_runtime_load_model";
    try
    {
        if (!shm_internal::is_valid_handle(handle))
        {
            set_api_error(FN, "invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        ModelKind mk = ModelKind::Code2D;
        if (!model_kind_from_int(kind, false, &mk, nullptr))
        {
            set_api_error(FN, "kind must be SHM_MODEL_KIND_CODE2D or SHM_MODEL_KIND_OCR");
            return SHM_ERR_INVALID_ARG;
        }
        std::string dir;
        if (model_dir && model_dir[0])
            dir = input_path_to_utf8(model_dir);
        else
            dir = default_model_dir(mk);

        std::shared_ptr<const ModelPackage> pkg;
        std::string err;
        const int rc = load_model_package(dir, std::optional<ModelKind>(mk), ModelLoadOptions(),
                                          &pkg, &err);
        if (rc != SHM_OK)
        {
            set_api_error(FN, err.empty() ? "model package invalid" : err);
            return rc;
        }
        if (!shm_internal::set_model_package(handle, kind, pkg))
        {
            set_api_error(FN, "invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        set_api_error(FN, std::string("exception: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_api_error(FN, "unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_runtime_get_model(ShmHandle handle, int32_t kind, ShmModelInfo *out_info)
{
    using namespace shm_ai;
    const char *FN = "shm_runtime_get_model";
    try
    {
        if (!out_info)
        {
            set_api_error(FN, "out_info is NULL");
            return SHM_ERR_INVALID_ARG;
        }
        std::memset(out_info, 0, sizeof(*out_info));
        if (!shm_internal::is_valid_handle(handle))
        {
            set_api_error(FN, "invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        ModelKind mk = ModelKind::Code2D;
        if (!model_kind_from_int(kind, false, &mk, nullptr))
        {
            set_api_error(FN, "kind must be SHM_MODEL_KIND_CODE2D or SHM_MODEL_KIND_OCR");
            return SHM_ERR_INVALID_ARG;
        }
        auto pkg = shm_internal::get_model_package(handle, kind);
        if (!pkg)
        {
            set_api_error(FN, std::string("no model loaded for kind '") + model_kind_name(mk) + "'");
            return SHM_ERR_MODEL;
        }
        fill_model_info(*pkg, out_info);
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        set_api_error(FN, std::string("exception: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_api_error(FN, "unknown error");
        return SHM_ERR_INTERNAL;
    }
}

} // extern "C"
