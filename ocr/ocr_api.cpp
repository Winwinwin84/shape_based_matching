/* ocr/ocr_api.cpp — Track B phase B8: public shm_ocr_* entry points.

 * Thin adapter: validate arguments, resolve the handle's OCR model package
 * and device binding, run the B7 engine, marshal results into the public
 * POD structs. No exceptions cross the DLL boundary.
 */
#define SHM_BUILDING_DLL
#include "shm_api.h"
#include "ocr_read.h"
#include "ocr_verify.h"
#include "shm_internal.h"
#include "ort_runtime.h"

#include <opencv2/core.hpp>

#include <cstring>
#include <memory>

namespace
{
void set_api_error(const char *fn, const std::string &msg)
{
    shm_internal::set_last_error((std::string(fn) + ": " + msg).c_str());
}

/* Shared preamble for the shm_ocr_* entry points: validate handle + image,
 * resolve the OCR package and engine. Returns nullptr with an error code. */
std::shared_ptr<const shm_ocr::Engine> resolve_engine(ShmHandle handle, const char *FN,
                                                      const uint8_t *gray, int32_t width,
                                                      int32_t height, int32_t step, int *rc)
{
    if (!shm_internal::is_valid_handle(handle))
    {
        set_api_error(FN, "invalid handle");
        *rc = SHM_ERR_INVALID_HANDLE;
        return nullptr;
    }
    if (!gray || width <= 0 || height <= 0 || step < 0)
    {
        set_api_error(FN, "gray NULL or non-positive dimensions");
        *rc = SHM_ERR_INVALID_ARG;
        return nullptr;
    }
    auto pkg = shm_internal::get_model_package(handle, SHM_MODEL_KIND_OCR);
    if (!pkg)
    {
        set_api_error(FN, "no OCR model loaded; call shm_runtime_load_model(kind=OCR) first");
        *rc = SHM_ERR_MODEL;
        return nullptr;
    }
    if (!shm_ai::ort_available())
    {
        set_api_error(FN, "this shm.dll build has no ONNX Runtime");
        *rc = SHM_ERR_UNSUPPORTED;
        return nullptr;
    }
    shm_ai::SessionParams sp; /* CPU defaults */
    shm_internal::DeviceState ds;
    if (shm_internal::get_device_state(handle, &ds) && ds.gpu_active)
    {
        sp.use_cuda = true;
        sp.cuda_device_id = ds.gpu_index;
    }
    std::string err;
    auto eng = shm_ocr::engine_for(pkg, sp, &err);
    if (!eng)
    {
        set_api_error(FN, "engine: " + err);
        *rc = SHM_ERR_MODEL;
        return nullptr;
    }
    *rc = SHM_OK;
    return eng;
}
} // namespace

extern "C"
{
    SHM_EXPORT int SHM_CALL shm_ocr_read(ShmHandle handle, const uint8_t *gray, int32_t width,
                                     int32_t height, int32_t step, ShmOcrResult *out)
{
    const char *FN = "shm_ocr_read";
    try
    {
        if (!out)
        {
            set_api_error(FN, "out is NULL");
            return SHM_ERR_INVALID_ARG;
        }
        std::memset(out, 0, sizeof(*out));
        int rc = SHM_ERR_INTERNAL;
        auto eng = resolve_engine(handle, FN, gray, width, height, step, &rc);
        if (!eng)
            return rc;

        cv::Mat img(height, width, CV_8UC1, const_cast<uint8_t *>(gray),
                    step ? (size_t) step : (size_t) width);
        std::vector<shm_ocr::Line> lines;
        std::string err;
        if (!eng->read(img, lines, &err))
        {
            set_api_error(FN, "read: " + err);
            return SHM_ERR_INTERNAL;
        }

        const size_t n = lines.size() < SHM_OCR_MAX_LINES ? lines.size() : SHM_OCR_MAX_LINES;
        for (size_t i = 0; i < n; i++)
        {
            const shm_ocr::Line &ln = lines[i];
            size_t len = ln.text.size() < SHM_OCR_TEXT_LEN - 1 ? ln.text.size() : SHM_OCR_TEXT_LEN - 1;
            std::memcpy(out->lines[i].text, ln.text.data(), len);
            out->lines[i].text[len] = '\0';
            std::memcpy(out->lines[i].quad, ln.quad, sizeof(ln.quad));
            out->lines[i].conf = ln.conf;
        }
        out->line_count = (int32_t) n;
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

SHM_EXPORT int SHM_CALL shm_ocr_verify(ShmHandle handle, const uint8_t *gray, int32_t width,
                                       int32_t height, int32_t step, const char *pattern,
                                       uint32_t flags, float pass_thresh, float reject_thresh,
                                       ShmVerifyResult *out)
{
    const char *FN = "shm_ocr_verify";
    try
    {
        if (!out)
        {
            set_api_error(FN, "out is NULL");
            return SHM_ERR_INVALID_ARG;
        }
        std::memset(out, 0, sizeof(*out));
        if (!pattern || !pattern[0])
        {
            set_api_error(FN, "pattern is NULL or empty");
            return SHM_ERR_INVALID_ARG;
        }
        int rc = SHM_ERR_INTERNAL;
        auto eng = resolve_engine(handle, FN, gray, width, height, step, &rc);
        if (!eng)
            return rc;

        shm_ocr::VerifyOptions opt;
        opt.constrained = (flags & SHM_OCV_FLAG_TEXT_ONLY) == 0;
        if (pass_thresh <= 0.0f)
            pass_thresh = 0.90f;
        if (reject_thresh <= 0.0f)
            reject_thresh = 0.60f;
        if (pass_thresh > 1.0f || reject_thresh > pass_thresh)
        {
            set_api_error(FN, "thresholds must satisfy 0 < reject <= pass <= 1");
            return SHM_ERR_INVALID_ARG;
        }
        opt.pass_thresh = pass_thresh;
        opt.reject_thresh = reject_thresh;

        shm_ocr::Pattern pat;
        std::string err;
        if (!shm_ocr::parse_pattern(pattern, eng->config().charset,
                                    (flags & SHM_OCV_FLAG_CONFUSABLE) != 0, pat, &err))
        {
            set_api_error(FN, "pattern: " + err);
            return SHM_ERR_INVALID_ARG;
        }

        cv::Mat img(height, width, CV_8UC1, const_cast<uint8_t *>(gray),
                    step ? (size_t) step : (size_t) width);
        if (!shm_ocr::verify(*eng, img, pat, opt, *out, &err))
        {
            set_api_error(FN, "verify: " + err);
            std::memset(out, 0, sizeof(*out));
            return SHM_ERR_INTERNAL;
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

SHM_EXPORT int SHM_CALL shm_ocr_ocv_train(ShmHandle handle, const uint8_t *gray, int32_t width,
                                          int32_t height, int32_t step, const char *text)
{
    const char *FN = "shm_ocr_ocv_train";
    try
    {
        if (!text || !text[0])
        {
            set_api_error(FN, "text is NULL or empty");
            return SHM_ERR_INVALID_ARG;
        }
        int rc = SHM_ERR_INTERNAL;
        auto eng = resolve_engine(handle, FN, gray, width, height, step, &rc);
        if (!eng)
            return rc;
        if (!eng->has_embed())
        {
            set_api_error(FN, "model package has no embed stage (B13 embedding OCV unavailable)");
            return SHM_ERR_MODEL;
        }
        cv::Mat img(height, width, CV_8UC1, const_cast<uint8_t *>(gray),
                    step ? (size_t) step : (size_t) width);
        std::string err;
        if (!shm_ocr::embed_enroll(*eng, img, text, &err))
        {
            set_api_error(FN, "enroll: " + err);
            return SHM_ERR_INTERNAL;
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

SHM_EXPORT int SHM_CALL shm_ocr_ocv_verify(ShmHandle handle, const uint8_t *gray, int32_t width,
                                           int32_t height, int32_t step, const char *text,
                                           float pass_thresh, float reject_thresh,
                                           ShmVerifyResult *out)
{
    const char *FN = "shm_ocr_ocv_verify";
    try
    {
        if (!out)
        {
            set_api_error(FN, "out is NULL");
            return SHM_ERR_INVALID_ARG;
        }
        std::memset(out, 0, sizeof(*out));
        if (!text || !text[0])
        {
            set_api_error(FN, "text is NULL or empty");
            return SHM_ERR_INVALID_ARG;
        }
        int rc = SHM_ERR_INTERNAL;
        auto eng = resolve_engine(handle, FN, gray, width, height, step, &rc);
        if (!eng)
            return rc;
        if (!eng->has_embed())
        {
            set_api_error(FN, "model package has no embed stage (B13 embedding OCV unavailable)");
            return SHM_ERR_MODEL;
        }
        if (pass_thresh <= 0.0f)
            pass_thresh = 0.90f;
        if (reject_thresh <= 0.0f)
            reject_thresh = 0.60f;
        if (pass_thresh > 1.0f || reject_thresh > pass_thresh)
        {
            set_api_error(FN, "thresholds must satisfy 0 < reject <= pass <= 1");
            return SHM_ERR_INVALID_ARG;
        }
        cv::Mat img(height, width, CV_8UC1, const_cast<uint8_t *>(gray),
                    step ? (size_t) step : (size_t) width);
        std::string err;
        if (!shm_ocr::embed_verify(*eng, img, text, pass_thresh, reject_thresh, *out, &err))
        {
            set_api_error(FN, "ocv_verify: " + err);
            std::memset(out, 0, sizeof(*out));
            return std::strstr(err.c_str(), "not enrolled") ? SHM_ERR_MODEL : SHM_ERR_INTERNAL;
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

SHM_EXPORT int SHM_CALL shm_ocr_ocv_save(ShmHandle handle, const char *path)
{
    const char *FN = "shm_ocr_ocv_save";
    try
    {
        if (!shm_internal::is_valid_handle(handle))
        {
            set_api_error(FN, "invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!path || !path[0])
        {
            set_api_error(FN, "path is NULL or empty");
            return SHM_ERR_INVALID_ARG;
        }
        std::string err;
        if (!shm_ocr::embed_save(path, &err))
        {
            set_api_error(FN, err);
            return SHM_ERR_IO;
        }
        return SHM_OK;
    }
    catch (...)
    {
        set_api_error(FN, "unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_ocr_ocv_load(ShmHandle handle, const char *path)
{
    const char *FN = "shm_ocr_ocv_load";
    try
    {
        if (!shm_internal::is_valid_handle(handle))
        {
            set_api_error(FN, "invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!path || !path[0])
        {
            set_api_error(FN, "path is NULL or empty");
            return SHM_ERR_INVALID_ARG;
        }
        std::string err;
        if (!shm_ocr::embed_load(path, &err))
        {
            set_api_error(FN, err);
            return SHM_ERR_IO;
        }
        return SHM_OK;
    }
    catch (...)
    {
        set_api_error(FN, "unknown error");
        return SHM_ERR_INTERNAL;
    }
}
} // extern "C"
