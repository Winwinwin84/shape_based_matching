/* ocr/ocr_api.cpp — Track B phase B8: public shm_ocr_* entry points.

 * Thin adapter: validate arguments, resolve the handle's OCR model package
 * and device binding, run the B7 engine, marshal results into the public
 * POD structs. No exceptions cross the DLL boundary.
 */
#define SHM_BUILDING_DLL
#include "shm_api.h"
#include "ocr_read.h"
#include "shm_internal.h"
#include "ort_runtime.h"

#include <opencv2/core.hpp>

#include <cstring>

namespace
{
void set_api_error(const char *fn, const std::string &msg)
{
    shm_internal::set_last_error((std::string(fn) + ": " + msg).c_str());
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
            if (!shm_internal::is_valid_handle(handle))
            {
                set_api_error(FN, "invalid handle");
                return SHM_ERR_INVALID_HANDLE;
            }
            if (!gray || width <= 0 || height <= 0 || step < 0)
            {
                set_api_error(FN, "gray NULL or non-positive dimensions");
                return SHM_ERR_INVALID_ARG;
            }
            auto pkg = shm_internal::get_model_package(handle, SHM_MODEL_KIND_OCR);
            if (!pkg)
            {
                set_api_error(FN, "no OCR model loaded; call shm_runtime_load_model(kind=OCR) first");
                return SHM_ERR_MODEL;
            }
            if (!shm_ai::ort_available())
            {
                set_api_error(FN, "this shm.dll build has no ONNX Runtime");
                return SHM_ERR_UNSUPPORTED;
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
                return SHM_ERR_MODEL;
            }

            cv::Mat img(height, width, CV_8UC1, const_cast<uint8_t *>(gray),
                        step ? (size_t) step : (size_t) width);
            std::vector<shm_ocr::Line> lines;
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
} // extern "C"
