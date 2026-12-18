/*
 * code2d/code_decode.cpp — Track A phase A2: exception-isolated zxing-cpp
 * decode wrapper.  Internal only; the public C API (A3) calls decode_gray().
 */
#include "code_decode.h"

#include "ReadBarcode.h"
#include "Barcode.h"
#include "ReaderOptions.h"
#include "ImageView.h"
#include "Content.h"
#include "datamatrix/DMVersion.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace shm_code2d
{
namespace
{

/* Never let an allocation failure while recording the error message escape. */
void set_error_safe(std::string *err, const char *msg) noexcept
{
    if (!err)
        return;
    try
    {
        *err = msg ? msg : "";
    }
    catch (...)
    {
    }
}

void clear_error_safe(std::string *err) noexcept
{
    if (!err)
        return;
    try
    {
        err->clear();
    }
    catch (...)
    {
    }
}

void clear_output_safe(std::vector<DecodeResult> *out) noexcept
{
    if (!out)
        return;
    try
    {
        out->clear();
    }
    catch (...)
    {
    }
}

int32_t map_format(ZXing::BarcodeFormat format) noexcept
{
    using Z = ZXing::BarcodeFormat;
    switch (format)
    {
    case Z::QRCode:
        return CODE_FMT_QR;
    case Z::DataMatrix:
        return CODE_FMT_DATAMATRIX;
    case Z::MicroQRCode:
        return CODE_FMT_MICRO_QR;
    case Z::RMQRCode:
        return CODE_FMT_RMQR;
    case Z::Aztec:
        return CODE_FMT_AZTEC;
    case Z::PDF417:
        return CODE_FMT_PDF417;
    case Z::MaxiCode:
        return CODE_FMT_MAXICODE;
    default:
        return CODE_FMT_UNKNOWN;
    }
}

bool build_formats(uint32_t mask, ZXing::BarcodeFormats *formats) noexcept
{
    if (!formats || mask == 0 || (mask & ~uint32_t(CODE_FMT_MASK_ALL)) != 0)
        return false;

    /* zxing-cpp 3.x: BarcodeFormats is an ordered collection, not a flag set. */
    std::vector<ZXing::BarcodeFormat> fs;
    if (mask & CODE_FMT_MASK_QR)
        fs.push_back(ZXing::BarcodeFormat::QRCode);
    if (mask & CODE_FMT_MASK_DATAMATRIX)
        fs.push_back(ZXing::BarcodeFormat::DataMatrix);
    if (mask & CODE_FMT_MASK_MICRO_QR)
        fs.push_back(ZXing::BarcodeFormat::MicroQRCode);
    if (mask & CODE_FMT_MASK_RMQR)
        fs.push_back(ZXing::BarcodeFormat::RMQRCode);
    if (mask & CODE_FMT_MASK_AZTEC)
        fs.push_back(ZXing::BarcodeFormat::Aztec);
    if (mask & CODE_FMT_MASK_PDF417)
        fs.push_back(ZXing::BarcodeFormat::PDF417);
    if (mask & CODE_FMT_MASK_MAXICODE)
        fs.push_back(ZXing::BarcodeFormat::MaxiCode);
    if (fs.empty())
        return false;
    *formats = ZXing::BarcodeFormats(std::move(fs));
    return true;
}

} // namespace

int decode_gray(const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                const DecodeOptions &options, std::vector<DecodeResult> *out,
                std::string *error) noexcept
{
    clear_error_safe(error);
    clear_output_safe(out);

    try
    {
        if (!out)
        {
            set_error_safe(error, "output result vector is null");
            return SHM_ERR_INVALID_ARG;
        }
        if (!gray)
        {
            set_error_safe(error, "grayscale image pointer is null");
            return SHM_ERR_INVALID_ARG;
        }
        if (width <= 0 || height <= 0)
        {
            set_error_safe(error, "image width and height must be positive");
            return SHM_ERR_INVALID_ARG;
        }
        if (width > 65535 || height > 65535)
        {
            set_error_safe(error, "image width/height exceeds zxing-cpp limit of 65535");
            return SHM_ERR_INVALID_ARG;
        }
        const int32_t stride = (step == 0) ? width : step;
        if (stride < width)
        {
            set_error_safe(error, "step must be 0 or >= width");
            return SHM_ERR_INVALID_ARG;
        }
        if (options.max_symbols < 1 || options.max_symbols > 255)
        {
            set_error_safe(error, "max_symbols must be in 1..255");
            return SHM_ERR_INVALID_ARG;
        }

        ZXing::BarcodeFormats formats;
        if (!build_formats(options.format_mask, &formats))
        {
            set_error_safe(error, "format_mask is empty or contains unsupported bits");
            return SHM_ERR_INVALID_ARG;
        }

        /* Optional ROI: all-zero = full image; otherwise width/height > 0. */
        int32_t roi_x = 0;
        int32_t roi_y = 0;
        int32_t roi_w = width;
        int32_t roi_h = height;
        const bool any_roi = options.roi_x != 0 || options.roi_y != 0 ||
                             options.roi_width != 0 || options.roi_height != 0;
        if (any_roi)
        {
            if (options.roi_width <= 0 || options.roi_height <= 0)
            {
                set_error_safe(error, "ROI width and height must be positive");
                return SHM_ERR_INVALID_ARG;
            }
            if (options.roi_x < 0 || options.roi_y < 0)
            {
                set_error_safe(error, "ROI origin must be non-negative");
                return SHM_ERR_INVALID_ARG;
            }
            const int64_t x1 = static_cast<int64_t>(options.roi_x) + options.roi_width;
            const int64_t y1 = static_cast<int64_t>(options.roi_y) + options.roi_height;
            if (x1 > width || y1 > height)
            {
                set_error_safe(error, "ROI rectangle exceeds image bounds");
                return SHM_ERR_INVALID_ARG;
            }
            roi_x = options.roi_x;
            roi_y = options.roi_y;
            roi_w = options.roi_width;
            roi_h = options.roi_height;
        }

        /* Configure zxing-cpp readers only.  returnErrors stays false so a
         * result with a checksum/format error is never returned. */
        ZXing::ReaderOptions zx_opts;
        zx_opts.setFormats(formats)
            .setTryHarder(options.try_harder)
            .setTryRotate(options.try_rotate)
            .setTryInvert(options.try_invert)
            .setTryDownscale(options.try_downscale)
            .setIsPure(options.is_pure)
            .setMaxNumberOfSymbols(static_cast<uint8_t>(options.max_symbols));

        /* zxing-cpp 3.x moved the binarizer sweep out of tryHarder (the option
         * no longer switches binarizers).  Emulate the classic try-harder
         * semantics: after the default LocalAverage pass fails, retry with
         * GlobalHistogram, then with LocalAverage + denoise.  FAST
         * (try_harder = false) stays a single cheap pass. */
        const auto read_hard = [&](ZXing::ImageView v) -> ZXing::Barcodes {
            ZXing::Barcodes r = ZXing::ReadBarcodes(v, zx_opts);
            if (!r.empty() || !options.try_harder)
                return r;
            ZXing::ReaderOptions alt = zx_opts;
            alt.setBinarizer(ZXing::Binarizer::GlobalHistogram);
            r = ZXing::ReadBarcodes(v, alt);
            if (!r.empty())
                return r;
            alt = zx_opts;
            alt.setTryDenoise(true);
            return ZXing::ReadBarcodes(v, alt);
        };

        const uint8_t *roi_data =
            gray + static_cast<size_t>(roi_y) * static_cast<size_t>(stride) +
            static_cast<size_t>(roi_x);
        ZXing::ImageView view(roi_data, roi_w, roi_h, ZXing::ImageFormat::Lum, stride);

        ZXing::Barcodes barcodes = read_hard(view);

        /* Rescue passes for small dot-matrix laser-etched codes (real customer
         * samples decode magnified or with dots merged, not raw): when the
         * first pass found nothing and try_harder is on (i.e. not FAST), retry
         * in order — 2x cubic upscale, CLAHE + 2x upscale, then pitch-matched
         * morphological closings that fuse dot-matrix modules into solid ones
         * (9px and 5px at 1x, 3px + 2x upscale, 9px + CLAHE + 2x upscale).
         * They only ever run on a first-pass miss, so successful-decode
         * latency is unchanged.  Bounded by a pixel budget so huge ROIs cannot
         * blow up the retry cost. */
        double qscale = 1.0;
        const int64_t resort_max_px = 2000000;
        if (barcodes.empty() && options.try_harder &&
            static_cast<int64_t>(roi_w) * roi_h <= resort_max_px)
        {
            const cv::Mat src(roi_h, roi_w, CV_8UC1, const_cast<uint8_t *>(roi_data),
                              static_cast<size_t>(stride));
            const auto decode_mat = [&read_hard](const cv::Mat &m) {
                return read_hard(
                    ZXing::ImageView(m.data, m.cols, m.rows, ZXing::ImageFormat::Lum,
                                     static_cast<int>(m.step)));
            };
            const auto close_k = [&src](cv::Mat *dst, int k) {
                cv::morphologyEx(src, *dst, cv::MORPH_CLOSE,
                                 cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k)));
            };
            cv::Mat v;
            cv::resize(src, v, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
            barcodes = decode_mat(v);
            if (!barcodes.empty())
                qscale = 0.5;
            if (barcodes.empty())
            {
                cv::Mat cl;
                cv::createCLAHE(3.0, cv::Size(8, 8))->apply(src, cl);
                cv::resize(cl, v, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
                barcodes = decode_mat(v);
                if (!barcodes.empty())
                    qscale = 0.5;
            }
            for (int k = 9; k >= 5 && barcodes.empty(); k -= 4)
            {
                close_k(&v, k);
                barcodes = decode_mat(v);
            }
            if (barcodes.empty())
            {
                close_k(&v, 3);
                cv::resize(v, v, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
                barcodes = decode_mat(v);
                if (!barcodes.empty())
                    qscale = 0.5;
            }
            if (barcodes.empty())
            {
                close_k(&v, 9);
                cv::Mat cl9;
                cv::createCLAHE(3.0, cv::Size(8, 8))->apply(v, cl9);
                cv::resize(cl9, v, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
                barcodes = decode_mat(v);
                if (!barcodes.empty())
                    qscale = 0.5;
            }
        }

        std::vector<DecodeResult> results;
        results.reserve(barcodes.size());
        for (const auto &bc : barcodes)
        {
            if (!bc.isValid())
                continue;

            DecodeResult r;
            r.format = map_format(bc.format());
            if (r.format == CODE_FMT_UNKNOWN)
                continue;

            r.text = bc.text();
            const std::vector<uint8_t> &raw = bc.bytes();
            r.bytes.assign(raw.begin(), raw.end());
            r.orientation = bc.orientation();

            const ZXing::Position &pos = bc.position();
            for (int i = 0; i < 4; ++i)
            {
                r.quad[i].x = pos[i].x * qscale + roi_x;
                r.quad[i].y = pos[i].y * qscale + roi_y;
            }

            r.ec_level = bc.ecLevel();
            r.version = bc.version();
            if (r.format == CODE_FMT_DATAMATRIX) {
                /* zxing-cpp 3.x reports the DM version as "HxW"; keep the
                 * public API contract (numeric version string, 2.3.0). */
                int vh = 0, vw = 0;
                if (std::sscanf(r.version.c_str(), "%dx%d", &vh, &vw) == 2)
                    if (const auto *v = ZXing::DataMatrix::VersionForDimensions(vh, vw))
                        r.version = std::to_string(v->versionNumber);
            }
            r.symbology_identifier = bc.symbologyIdentifier();
            r.content_type = ZXing::ToString(bc.contentType());
            r.sequence_index = bc.sequenceIndex();
            r.sequence_size = bc.sequenceSize();
            r.sequence_id = bc.sequenceId();
            r.has_eci = bc.hasECI();
            r.is_mirrored = bc.isMirrored();
            r.is_inverted = bc.isInverted();
            r.reader_init = bc.readerInit();

            /* Decoded module matrix for grading (A16).  Only 2D formats
             * decoded via a detector result carry it; the ImageView is a
             * packed-per-byte 0/1 grid with stride == width. */
            if (r.format == CODE_FMT_QR || r.format == CODE_FMT_MICRO_QR ||
                r.format == CODE_FMT_RMQR || r.format == CODE_FMT_DATAMATRIX ||
                r.format == CODE_FMT_AZTEC)
            {
                const ZXing::ImageView sym = bc.symbol();
                if (sym.width() > 0 && sym.height() > 0 && sym.width() <= 200 &&
                    sym.height() <= 200)
                {
                    r.modules_x = sym.width();
                    r.modules_y = sym.height();
                    r.modules.assign(static_cast<size_t>(sym.width()) * sym.height(), 0);
                    for (int y = 0; y < sym.height(); ++y)
                        for (int x = 0; x < sym.width(); ++x)
                            /* zxing-cpp 3.x: symbol() is a luminance image
                             * (black module == 0), flipped vs the 2.3.0
                             * set-bit matrix.  DecodeResult.modules keeps
                             * 1 == dark. */
                            r.modules[static_cast<size_t>(y) * sym.width() + x] =
                                (*sym.data(x, y)) ? 0 : 1;
                }
            }

            results.push_back(std::move(r));
        }

        out->swap(results);
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        clear_output_safe(out);
        set_error_safe(error, e.what() ? e.what() : "zxing-cpp decode failed");
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        clear_output_safe(out);
        set_error_safe(error, "zxing-cpp decode failed with an unknown exception");
        return SHM_ERR_INTERNAL;
    }
}

} // namespace shm_code2d
