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
#include "code_pipeline.h"
#include "model_loader.h"
#include "ort_runtime.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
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

/* Build the A12 AI stage for one shm_code_decode call: resolve the handle's
 * code2d model package, its detector config and ONNX file, and the shared
 * cached ORT session.  Returns SHM_OK or SHM_ERR_MODEL (explicit failure —
 * an AI request never silently falls back to classical-only decode). */
int make_ai_pipeline(ShmHandle handle, const shm_code2d::DecodeOptions &decode_opts,
                     bool ai_only, std::unique_ptr<shm_code2d_pipeline::IDetector> *detector,
                     shm_code2d_pipeline::PipelineOptions *popts, std::string *msg)
{
    auto pkg = shm_internal::get_model_package(handle, SHM_MODEL_KIND_CODE2D);
    if (!pkg)
    {
        *msg = "AI flag set but no code2d model package is loaded (call shm_runtime_load_model "
               "first)";
        return SHM_ERR_MODEL;
    }
    const shm_ai::Json *dcfg = pkg->config.find("detector");
    if (!dcfg || !dcfg->is_object())
    {
        *msg = "code2d model package config has no \"detector\" object";
        return SHM_ERR_MODEL;
    }
    shm_code2d_pipeline::DetectorConfig d;
    std::string err;
    if (!d.from_json(*dcfg, &err))
    {
        *msg = err.empty() ? std::string("invalid detector config") : err;
        return SHM_ERR_MODEL;
    }
    std::string model_file = "detector.onnx";
    if (const shm_ai::Json *mf = dcfg->find("model_file"))
    {
        if (!mf->is_string())
        {
            *msg = "detector config 'model_file' must be a string";
            return SHM_ERR_MODEL;
        }
        model_file = mf->string;
    }
    const std::string model_path = pkg->resolve_file(model_file);
    if (model_path.empty())
    {
        *msg = "detector model file '" + model_file + "' is not listed in the package manifest";
        return SHM_ERR_MODEL;
    }

    shm_ai::SessionParams sp;
    shm_internal::DeviceState ds;
    if (shm_internal::get_device_state(handle, &ds))
    {
        sp.use_cuda = ds.gpu_active;
        sp.cuda_device_id = ds.gpu_active ? ds.gpu_index : 0;
    }
    std::string merr;
    auto model = shm_ai::Model::get_or_load(model_path, sp, &merr);
    if (!model)
    {
        *msg = "detector model load failed: " + (merr.empty() ? std::string("unknown error") : merr);
        return SHM_ERR_MODEL;
    }

    popts->classical_first = !ai_only;
    popts->ai_only = ai_only;
    popts->decode = decode_opts;
    popts->decode.roi_x = popts->decode.roi_y = 0;
    popts->decode.roi_width = popts->decode.roi_height = 0;

    if (const shm_ai::Json *pf = pkg->config.find("prefilter"))
    {
        if (!pf->is_string() ||
            !shm_code2d_pipeline::prefilter_from_name(pf->string, &popts->prefilter))
        {
            *msg = "model package config 'prefilter' must be one of none|unsharp|otsu|"
                   "adaptive|denoise|scale2|morph_close";
            return SHM_ERR_MODEL;
        }
    }
    if (const shm_ai::Json *rp = pkg->config.find("rectify_px"))
    {
        if (!rp->is_number() || rp->number < 32 || rp->number > 4096)
        {
            *msg = "model package config 'rectify_px' must be a number in 32..4096";
            return SHM_ERR_MODEL;
        }
        popts->rectify.out_px = static_cast<int>(rp->number);
    }

    *detector = std::make_unique<shm_code2d_pipeline::OnnxQuadDetector>(model, d);
    return SHM_OK;
}

} // namespace shm_code2d

namespace shm_code2d
{

bool parse_decode_flags(int32_t flags, int32_t max_results, DecodeOptions *opts,
                        const char **error, bool *ai, bool *ai_only)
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
                             SHM_CODE_FLAG_PURE | SHM_CODE_FLAG_AI | SHM_CODE_FLAG_AI_ONLY |
                             SHM_CODE_FLAG_ADAPTIVE3 | SHM_CODE_FLAG_FORMAT_MASK;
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
    opts->adaptive3 = (uflags & SHM_CODE_FLAG_ADAPTIVE3) != 0;
    const bool want_ai = (uflags & SHM_CODE_FLAG_AI) != 0 || (uflags & SHM_CODE_FLAG_AI_ONLY) != 0;
    const bool want_ai_only = (uflags & SHM_CODE_FLAG_AI_ONLY) != 0;
    if (ai)
        *ai = want_ai;
    if (ai_only)
        *ai_only = want_ai_only;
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
        bool want_ai = false, want_ai_only = false;
        if (!shm_code2d::parse_decode_flags(flags, max_results, &opts, &ferr, &want_ai,
                                            &want_ai_only))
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
        bool ai_localised = false;
        int rc = SHM_OK;

        if (!want_ai)
        {
            std::string err;
            rc = shm_code2d::decode_gray(gray, width, height, step, opts, &results, &err);
            if (rc != SHM_OK)
            {
                const std::string msg = "shm_code_decode: " +
                                        (err.empty() ? std::string("decode failed") : err);
                return fail(msg.c_str(), rc);
            }
        }
        else
        {
            /* A12 AI stage: classical full-frame first (unless AI_ONLY), then
             * detector -> rectify -> pre-filter -> ECC decode -> map back. */
            std::unique_ptr<shm_code2d_pipeline::IDetector> detector;
            shm_code2d_pipeline::PipelineOptions popts;
            std::string amsg;
            rc = shm_code2d::make_ai_pipeline(handle, opts, want_ai_only, &detector, &popts,
                                             &amsg);
            if (rc != SHM_OK)
                return fail(("shm_code_decode: " + amsg).c_str(), rc);

            const int32_t stride = (step > 0) ? step : width;
            const cv::Mat full(height, width, CV_8UC1, const_cast<uint8_t *>(gray),
                               static_cast<size_t>(stride));
            cv::Mat view = full;
            if (roi_width > 0 && roi_height > 0)
                view = full(cv::Rect(roi_x, roi_y, roi_width, roi_height));

            shm_code2d_pipeline::PipelineResult pres;
            std::string perr;
            rc = shm_code2d_pipeline::run_pipeline(view, popts, detector.get(), &pres, &perr);
            if (rc != SHM_OK)
            {
                const std::string msg = "shm_code_decode: " +
                                        (perr.empty() ? std::string("pipeline failed") : perr);
                return fail(msg.c_str(), rc);
            }
            results = std::move(pres.results);
            ai_localised = pres.used_ai_stage;
            if (roi_width > 0 && roi_height > 0)
            {
                for (auto &r : results)
                    for (int k = 0; k < 4; ++k)
                    {
                        r.quad[k].x += roi_x;
                        r.quad[k].y += roi_y;
                    }
            }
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
            if (ai_localised)
                oflags |= SHM_CODE_INFO_AI_LOCALISED;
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
