/*
 * code2d/code_api.cpp — Track A phase A3: public shm_code_decode C API.
 *
 * Thin exception-isolated adapter from the flat C ABI in shm_api.h onto the
 * internal zxing-cpp wrapper (code_decode.h).  No C++ exception crosses the
 * DLL boundary; failures leave *out_count = 0 and are reported through
 * shm_last_error().
 */
#define SHM_BUILDING_DLL
#include "shm_api.h"
#include "shm_internal.h"
#include "code_api_internal.h"
#include "code_decode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace
{

/* Alternate stable values: the internal enum values must match the public
 * SHM_CODE_FORMAT_* constants (ABI). */
static_assert(shm_code2d::CODE_FMT_UNKNOWN == SHM_CODE_FORMAT_UNKNOWN, "format ABI");
static_assert(shm_code2d::CODE_FMT_QR == SHM_CODE_FORMAT_QR, "format ABI");
static_assert(shm_code2d::CODE_FMT_DATAMATRIX == SHM_CODE_FORMAT_DATAMATRIX, "format ABI");
static_assert(shm_code2d::CODE_FMT_MICRO_QR == SHM_CODE_FORMAT_MICRO_QR, "format ABI");
static_assert(shm_code2d::CODE_FMT_RMQR == SHM_CODE_FORMAT_RMQR, "format ABI");
static_assert(shm_code2d::CODE_FMT_AZTEC == SHM_CODE_FORMAT_AZTEC, "format ABI");
static_assert(shm_code2d::CODE_FMT_PDF417 == SHM_CODE_FORMAT_PDF417, "format ABI");
static_assert(shm_code2d::CODE_FMT_MAXICODE == SHM_CODE_FORMAT_MAXICODE, "format ABI");

void copy_fixed(char *dst, size_t cap, const std::string &src) noexcept
{
    if (!dst || cap == 0)
        return;
    const size_t n = std::min(src.size(), cap - 1);
    if (n > 0)
        std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

int fail(const char *msg, int code) noexcept
{
    try
    {
        shm_internal::set_last_error(msg);
    }
    catch (...)
    {
    }
    return code;
}

} // namespace

namespace shm_code2d
{

bool parse_decode_flags(int32_t flags, int32_t max_results, DecodeOptions *opts,
                        const char **error)
{
    if (!opts)
    {
        if (error)
            *error = "opts pointer is null";
        return false;
    }
    if (max_results < 1 || max_results > 255)
    {
        if (error)
            *error = "max_results must be in 1..255";
        return false;
    }

    const uint32_t uflags = static_cast<uint32_t>(flags);
    const uint32_t allowed = SHM_CODE_FLAG_NO_ROTATE | SHM_CODE_FLAG_NO_INVERT |
                             SHM_CODE_FLAG_NO_DOWNSCALE | SHM_CODE_FLAG_FAST |
                             SHM_CODE_FLAG_PURE | SHM_CODE_FLAG_FORMAT_MASK;
    if ((uflags & ~allowed) != 0)
    {
        if (error)
            *error = "unknown/reserved flag bits set";
        return false;
    }

    uint32_t fmt_mask = (uflags & SHM_CODE_FLAG_FORMAT_MASK) >> SHM_CODE_FLAG_FORMAT_SHIFT;
    if (fmt_mask == 0)
        fmt_mask = SHM_CODE_FORMAT_MASK_DEFAULT;

    opts->format_mask = fmt_mask;
    opts->max_symbols = max_results;
    opts->try_harder = (uflags & SHM_CODE_FLAG_FAST) == 0;
    opts->try_rotate = (uflags & SHM_CODE_FLAG_NO_ROTATE) == 0;
    opts->try_invert = (uflags & SHM_CODE_FLAG_NO_INVERT) == 0;
    opts->try_downscale = (uflags & SHM_CODE_FLAG_NO_DOWNSCALE) == 0;
    opts->is_pure = (uflags & SHM_CODE_FLAG_PURE) != 0;
    if (error)
        *error = nullptr;
    return true;
}

} // namespace shm_code2d

extern "C"
{

SHM_EXPORT int SHM_CALL shm_code_decode(ShmHandle handle,
                                        const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                        int32_t flags,
                                        int32_t roi_x, int32_t roi_y, int32_t roi_width, int32_t roi_height,
                                        int32_t max_results,
                                        char *text_buf,
                                        double *quad_xs, double *quad_ys,
                                        ShmCodeInfo *info,
                                        int32_t *out_count)
{
    if (out_count)
        *out_count = 0;

    try
    {
        if (!out_count)
            return fail("shm_code_decode: out_count pointer is null", SHM_ERR_INVALID_ARG);
        if (!shm_internal::is_valid_handle(handle))
            return fail("shm_code_decode: invalid handle", SHM_ERR_INVALID_HANDLE);
        if (!gray)
            return fail("shm_code_decode: grayscale image pointer is null", SHM_ERR_INVALID_ARG);
        if (!text_buf)
            return fail("shm_code_decode: text_buf is null", SHM_ERR_INVALID_ARG);
        if (!quad_xs || !quad_ys)
            return fail("shm_code_decode: quad_xs/quad_ys is null", SHM_ERR_INVALID_ARG);
        if (!info)
            return fail("shm_code_decode: info is null", SHM_ERR_INVALID_ARG);

        shm_code2d::DecodeOptions opts;
        const char *ferr = nullptr;
        if (!shm_code2d::parse_decode_flags(flags, max_results, &opts, &ferr))
        {
            const std::string msg = std::string("shm_code_decode: ") +
                                    (ferr ? ferr : "invalid flags/max_results");
            return fail(msg.c_str(), SHM_ERR_INVALID_ARG);
        }
        opts.roi_x = roi_x;
        opts.roi_y = roi_y;
        opts.roi_width = roi_width;
        opts.roi_height = roi_height;

        std::vector<shm_code2d::DecodeResult> results;
        std::string err;
        const int rc = shm_code2d::decode_gray(gray, width, height, step, opts, &results, &err);
        if (rc != SHM_OK)
        {
            const std::string msg = "shm_code_decode: " +
                                    (err.empty() ? std::string("decode failed") : err);
            return fail(msg.c_str(), rc);
        }

        const size_t n = std::min(results.size(), static_cast<size_t>(max_results));

        /* Validate all text lengths before writing anything so a too-small
         * text slot never leaves partially written output behind. */
        for (size_t i = 0; i < n; ++i)
        {
            if (results[i].text.size() + 1 > static_cast<size_t>(SHM_TEXT_STRIDE))
            {
                return fail("shm_code_decode: decoded text exceeds SHM_TEXT_STRIDE bytes",
                            SHM_ERR_BUFFER_TOO_SMALL);
            }
        }

        for (size_t i = 0; i < n; ++i)
        {
            const shm_code2d::DecodeResult &r = results[i];

            char *slot = text_buf + i * static_cast<size_t>(SHM_TEXT_STRIDE);
            std::memset(slot, 0, SHM_TEXT_STRIDE);
            if (!r.text.empty())
                std::memcpy(slot, r.text.data(), r.text.size());

            ShmCodeInfo &mi = info[i];
            std::memset(&mi, 0, sizeof(mi));
            mi.format = r.format;
            mi.orientation = r.orientation;
            uint32_t oflags = 0;
            if (r.is_inverted)
                oflags |= SHM_CODE_INFO_INVERTED;
            if (r.is_mirrored)
                oflags |= SHM_CODE_INFO_MIRRORED;
            if (r.has_eci)
                oflags |= SHM_CODE_INFO_HAS_ECI;
            if (r.reader_init)
                oflags |= SHM_CODE_INFO_READER_INIT;
            if (r.sequence_index >= 0 || r.sequence_size >= 0)
                oflags |= SHM_CODE_INFO_HAS_SEQUENCE;
            mi.flags = oflags;
            mi.sequence_index = r.sequence_index;
            mi.sequence_size = r.sequence_size;
            mi.reserved = 0;
            copy_fixed(mi.ec_level, sizeof(mi.ec_level), r.ec_level);
            copy_fixed(mi.version, sizeof(mi.version), r.version);
            copy_fixed(mi.symbology_identifier, sizeof(mi.symbology_identifier),
                       r.symbology_identifier);
            copy_fixed(mi.content_type, sizeof(mi.content_type), r.content_type);
            copy_fixed(mi.sequence_id, sizeof(mi.sequence_id), r.sequence_id);

            for (int k = 0; k < 4; ++k)
            {
                quad_xs[i * 4 + static_cast<size_t>(k)] = r.quad[k].x;
                quad_ys[i * 4 + static_cast<size_t>(k)] = r.quad[k].y;
            }
        }

        *out_count = static_cast<int32_t>(n);
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        if (out_count)
            *out_count = 0;
        const std::string msg = std::string("shm_code_decode: ") +
                                (e.what() ? e.what() : "internal error");
        return fail(msg.c_str(), SHM_ERR_INTERNAL);
    }
    catch (...)
    {
        if (out_count)
            *out_count = 0;
        return fail("shm_code_decode: unknown internal error", SHM_ERR_INTERNAL);
    }
}

} // extern "C"
