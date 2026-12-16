/*
 * code2d/code_grade_api.cpp — A22: public shm_code_grade entry point.
 *
 * Decodes one frame (classical or AI pipeline, same flag semantics as
 * shm_code_decode) and grades the first ECC-valid symbol with the
 * shm_code2d_grade engine (A16-A21).  Exception-isolated at the DLL boundary.
 */
#define SHM_BUILDING_DLL
#include "shm_api.h"
#include "shm_internal.h"
#include "code_api_internal.h"
#include "code_grade.h"
#include "code_pipeline.h"

#include <opencv2/core.hpp>

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace
{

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

void copy_field(char *dst, size_t cap, const char *src)
{
    std::snprintf(dst, cap, "%s", src ? src : "");
}

} // namespace

extern "C"
{

SHM_EXPORT int SHM_CALL shm_code_grade(ShmHandle handle,
                                       const uint8_t *gray, int32_t width, int32_t height,
                                       int32_t step, int32_t flags,
                                       int32_t roi_x, int32_t roi_y, int32_t roi_width,
                                       int32_t roi_height, int32_t standard,
                                       ShmCodeGrade *out_grade)
{
    if (out_grade)
        std::memset(out_grade, 0, sizeof(*out_grade));
    try
    {
        if (!out_grade)
            return fail("shm_code_grade: out_grade pointer is null", SHM_ERR_INVALID_ARG);
        if (!shm_internal::is_valid_handle(handle))
            return fail("shm_code_grade: invalid handle", SHM_ERR_INVALID_HANDLE);
        if (!gray)
            return fail("shm_code_grade: grayscale image pointer is null", SHM_ERR_INVALID_ARG);
        if (standard != SHM_GRADE_STANDARD_15415 && standard != SHM_GRADE_STANDARD_29158)
            return fail("shm_code_grade: standard must be 0 (ISO 15415) or 1 (ISO 29158)",
                        SHM_ERR_INVALID_ARG);

        shm_code2d::DecodeOptions opts;
        const char *ferr = nullptr;
        bool want_ai = false, want_ai_only = false;
        if (!shm_code2d::parse_decode_flags(flags, 1, &opts, &ferr, &want_ai, &want_ai_only))
            return fail((std::string("shm_code_grade: ") + (ferr ? ferr : "invalid flags")).c_str(),
                        SHM_ERR_INVALID_ARG);
        opts.roi_x = roi_x;
        opts.roi_y = roi_y;
        opts.roi_width = roi_width;
        opts.roi_height = roi_height;

        const int32_t stride = (step > 0) ? step : width;
        const cv::Mat full(height, width, CV_8UC1, const_cast<uint8_t *>(gray),
                           static_cast<size_t>(stride));

        std::vector<shm_code2d::DecodeResult> results;
        int rc = SHM_OK;

        if (!want_ai)
        {
            std::string err;
            rc = shm_code2d::decode_gray(gray, width, height, step, opts, &results, &err);
            if (rc != SHM_OK)
                return fail(("shm_code_grade: " +
                             (err.empty() ? std::string("decode failed") : err))
                                .c_str(),
                            rc);
        }
        else
        {
            /* Same AI stage as shm_code_decode: classical first (unless
             * AI_ONLY), then detector -> rectify -> decode -> map back. */
            std::unique_ptr<shm_code2d_pipeline::IDetector> detector;
            shm_code2d_pipeline::PipelineOptions popts;
            std::string amsg;
            rc = shm_code2d::make_ai_pipeline(handle, opts, want_ai_only, &detector, &popts,
                                             &amsg);
            if (rc != SHM_OK)
                return fail(("shm_code_grade: " + amsg).c_str(), rc);

            cv::Mat view = full;
            if (roi_width > 0 && roi_height > 0)
                view = full(cv::Rect(roi_x, roi_y, roi_width, roi_height));

            shm_code2d_pipeline::PipelineResult pres;
            std::string perr;
            rc = shm_code2d_pipeline::run_pipeline(view, popts, detector.get(), &pres, &perr);
            if (rc != SHM_OK)
                return fail(("shm_code_grade: " +
                             (perr.empty() ? std::string("pipeline failed") : perr))
                                .c_str(),
                            rc);
            results = std::move(pres.results);
            if (roi_width > 0 && roi_height > 0)
                for (auto &r : results)
                    for (int k = 0; k < 4; ++k)
                    {
                        r.quad[k].x += roi_x;
                        r.quad[k].y += roi_y;
                    }
        }

        shm_code2d_grade::GradeOptions gopt;
        gopt.standard = standard;
        shm_code2d_grade::GradeResult gres;
        if (!results.empty())
            shm_code2d_grade::grade_decoded(full, results[0], gopt, &gres);
        else
            shm_code2d_grade::grade_undecoded(gopt, &gres);

        out_grade->standard = gres.standard;
        out_grade->overall = gres.overall;
        copy_field(out_grade->overall_letter, sizeof(out_grade->overall_letter),
                   gres.overall_letter);
        for (int p = 0; p < shm_code2d_grade::PARAM_COUNT; ++p)
        {
            out_grade->param_grade[p] = gres.param_grade[p];
            out_grade->param_value[p] = gres.param_value[p];
            copy_field(out_grade->param_letter[p], sizeof(out_grade->param_letter[p]),
                       gres.param_letter[p]);
        }
        out_grade->modules_x = gres.modules_x;
        out_grade->modules_y = gres.modules_y;
        out_grade->format = gres.format;
        out_grade->error_margin = gres.error_margin;
        copy_field(out_grade->error_margin_letter, sizeof(out_grade->error_margin_letter),
                   gres.error_margin_letter);
        out_grade->reflectance_min = gres.reflectance_min;
        out_grade->reflectance_max = gres.reflectance_max;
        out_grade->module_mismatches = gres.module_mismatches;
        out_grade->rs_capacity = gres.rs_capacity;
        copy_field(out_grade->version, sizeof(out_grade->version), gres.version);
        copy_field(out_grade->ec_level, sizeof(out_grade->ec_level), gres.ec_level);
        copy_field(out_grade->note, sizeof(out_grade->note), gres.note.c_str());
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        return fail(("shm_code_grade: " + std::string(e.what())).c_str(), SHM_ERR_INTERNAL);
    }
    catch (...)
    {
        return fail("shm_code_grade: unknown internal error", SHM_ERR_INTERNAL);
    }
}

} // extern "C"
