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

#include <cstddef>
#include <cstdint>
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

    ZXing::BarcodeFormats f;
    if (mask & CODE_FMT_MASK_QR)
        f |= ZXing::BarcodeFormat::QRCode;
    if (mask & CODE_FMT_MASK_DATAMATRIX)
        f |= ZXing::BarcodeFormat::DataMatrix;
    if (mask & CODE_FMT_MASK_MICRO_QR)
        f |= ZXing::BarcodeFormat::MicroQRCode;
    if (mask & CODE_FMT_MASK_RMQR)
        f |= ZXing::BarcodeFormat::RMQRCode;
    if (mask & CODE_FMT_MASK_AZTEC)
        f |= ZXing::BarcodeFormat::Aztec;
    if (mask & CODE_FMT_MASK_PDF417)
        f |= ZXing::BarcodeFormat::PDF417;
    if (mask & CODE_FMT_MASK_MAXICODE)
        f |= ZXing::BarcodeFormat::MaxiCode;
    if (f.empty())
        return false;
    *formats = f;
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

        const uint8_t *roi_data =
            gray + static_cast<size_t>(roi_y) * static_cast<size_t>(stride) +
            static_cast<size_t>(roi_x);
        ZXing::ImageView view(roi_data, roi_w, roi_h, ZXing::ImageFormat::Lum, stride);

        ZXing::Barcodes barcodes = ZXing::ReadBarcodes(view, zx_opts);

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
            const ZXing::ByteArray &raw = bc.bytes();
            r.bytes.assign(raw.begin(), raw.end());
            r.orientation = bc.orientation();

            const ZXing::Position &pos = bc.position();
            for (int i = 0; i < 4; ++i)
            {
                r.quad[i].x = static_cast<double>(pos[i].x) + roi_x;
                r.quad[i].y = static_cast<double>(pos[i].y) + roi_y;
            }

            r.ec_level = bc.ecLevel();
            r.version = bc.version();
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
                            r.modules[static_cast<size_t>(y) * sym.width() + x] =
                                (*sym.data(x, y)) ? 1 : 0;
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
