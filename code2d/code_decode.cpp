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

#include <algorithm>
#include <cmath>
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

/* The pre-downscaled fast path is used when zxing-cpp would build exactly one
 * 1/3-size pyramid layer for this ROI (the common >500 px camera-frame case).
 * It is disabled for PURE inputs and NO_DOWNSCALE, and skipped for huge frames
 * where zxing would add another layer (those keep the full legacy pipeline). */
bool pre3_eligible(const DecodeOptions &options, int32_t w, int32_t h) noexcept
{
    if (!options.try_downscale || options.is_pure || w < 3 || h < 3)
        return false;
    if (std::max(w, h) <= 500)
        return false;
    const int32_t nw = w / 3;
    const int32_t nh = h / 3;
    if (std::max(nw, nh) > 500 && std::min(nw, nh) >= 3)
        return false;
    return true;
}

/* Same 3x box average (and rounding) as zxing-cpp's LumImagePyramid, but
 * reading directly from the caller's (possibly strided) ROI. */
bool downscale_box3(const uint8_t *src, int32_t w, int32_t h, size_t stride,
                    int32_t *out_w, int32_t *out_h, std::vector<uint8_t> *out)
{
    if (!src || !out || !out_w || !out_h || w < 3 || h < 3)
        return false;
    const int32_t ow = w / 3;
    const int32_t oh = h / 3;
    if (ow <= 0 || oh <= 0)
        return false;
    const size_t need = static_cast<size_t>(ow) * static_cast<size_t>(oh);
    /* Grow-only size for a thread-local reused buffer: avoids zero-fill on
     * every call while keeping normal vector<uint8_t> storage. L7 bound:
     * a thread that once scanned a huge frame must not pin that layer
     * forever - release the memory when the cached buffer is far larger
     * than what this call needs (transition costs one malloc, then stable). */
    const size_t keep_max = std::max(need * 4, static_cast<size_t>(8) << 20);
    if (out->capacity() > keep_max)
    {
        std::vector<uint8_t>().swap(*out);
    }
    if (out->size() < need)
        out->resize(need);
    uint8_t *dst = out->data();
    for (int32_t y = 0; y < oh; ++y)
    {
        const uint8_t *r0 = src + static_cast<size_t>(y * 3) * stride;
        const uint8_t *r1 = r0 + stride;
        const uint8_t *r2 = r1 + stride;
        uint8_t *d = dst + static_cast<size_t>(y) * ow;
        for (int32_t x = 0; x < ow; ++x)
        {
            const int32_t sx = x * 3;
            int sum = 4; /* (3*3)/2, matches zxing LumImagePyramid rounding */
            sum += r0[sx] + r0[sx + 1] + r0[sx + 2];
            sum += r1[sx] + r1[sx + 1] + r1[sx + 2];
            sum += r2[sx] + r2[sx + 1] + r2[sx + 2];
            d[x] = static_cast<uint8_t>(sum / 9);
        }
    }
    *out_w = ow;
    *out_h = oh;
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

        ZXing::Barcodes barcodes;
        /* P1-C merge (L5): ADAPTIVE3 layer hits kept for the final union when
         * the layer alone did not satisfy max_symbols (see adaptive branch). */
        ZXing::Barcodes layer_extra;
        double layer_qsx = 1.0;
        double layer_qsy = 1.0;
        double qscale_x = 1.0;
        double qscale_y = 1.0;
        bool pre3_handled = false;

        /* Primary path for camera frames with one zxing 1/3-size layer: build
         * the small image once and scan only that layer.  zxing's default
         * pipeline would otherwise scan the full-res image in every binarizer
         * pass first, which is wasted work for this domain.  Caller flags
         * (format mask, rotate, invert, max_results, try_harder) are kept. */
        if (pre3_eligible(options, roi_w, roi_h))
        {
            static thread_local std::vector<uint8_t> small;
            int32_t small_w = 0;
            int32_t small_h = 0;
            if (downscale_box3(roi_data, roi_w, roi_h, static_cast<size_t>(stride),
                               &small_w, &small_h, &small))
            {
                pre3_handled = true;
                qscale_x = static_cast<double>(roi_w / small_w);
                qscale_y = static_cast<double>(roi_h / small_h);

                ZXing::ReaderOptions small_opts = zx_opts;
                small_opts.setTryDownscale(false)
                    .setBinarizer(ZXing::Binarizer::LocalAverage)
                    .setTryDenoise(options.try_harder);
                ZXing::ImageView small_view(small.data(), small_w, small_h,
                                            ZXing::ImageFormat::Lum, small_w);

                /* For default (try-harder) calls GlobalHistogram+denoise is the
                 * cheapest first scan: it reads 45/54 real samples, leaving the
                 * LocalAverage pass only for the frames where it is needed.
                 * FAST keeps its single LocalAverage pass (same hit set as the
                 * pre-optimization FAST path). */
                if (options.try_harder)
                {
                    ZXing::ReaderOptions gh_opts = small_opts;
                    gh_opts.setBinarizer(ZXing::Binarizer::GlobalHistogram);
                    barcodes = ZXing::ReadBarcodes(small_view, gh_opts);
                }
                if (barcodes.empty())
                    barcodes = ZXing::ReadBarcodes(small_view, small_opts);

                if (barcodes.empty() && options.try_harder)
                {
                    /* Cheap rescue on the 1/3-scale image (~233-400 px side):
                     * a 3x3 closing here is the counterpart of close9 on the
                     * full-res image and fuses dot-matrix modules into solid
                     * ones.  Never entered by FAST. */
                    const cv::Mat small_mat(small_h, small_w, CV_8UC1, small.data(),
                                            static_cast<size_t>(small_w));
                    cv::Mat closed;
                    cv::morphologyEx(small_mat, closed, cv::MORPH_CLOSE,
                                     cv::getStructuringElement(cv::MORPH_RECT,
                                                               cv::Size(3, 3)));
                    ZXing::ImageView closed_view(closed.data, closed.cols, closed.rows,
                                                 ZXing::ImageFormat::Lum,
                                                 static_cast<int>(closed.step));
                    barcodes = ZXing::ReadBarcodes(closed_view, small_opts);

                    if (barcodes.empty())
                    {
                        /* Safety fallback: full-resolution single-layer passes
                         * cover symbols that only exist at native resolution.
                         * Unlike the legacy small-image rescue this does not
                         * upscale the full frame or sweep morphology on it, so
                         * even the unreadable sample stays bounded. */
                        ZXing::ImageView full_view(roi_data, roi_w, roi_h,
                                                   ZXing::ImageFormat::Lum, stride);
                        ZXing::ReaderOptions full_opts = zx_opts;
                        full_opts.setTryDownscale(false)
                            .setBinarizer(ZXing::Binarizer::LocalAverage)
                            .setTryDenoise(false);
                        barcodes = ZXing::ReadBarcodes(full_view, full_opts);
                        if (barcodes.empty())
                        {
                            full_opts.setBinarizer(ZXing::Binarizer::GlobalHistogram);
                            barcodes = ZXing::ReadBarcodes(full_view, full_opts);
                        }
                        if (barcodes.empty())
                        {
                            full_opts.setBinarizer(ZXing::Binarizer::LocalAverage)
                                .setTryDenoise(true);
                            barcodes = ZXing::ReadBarcodes(full_view, full_opts);
                        }
                        if (!barcodes.empty())
                        {
                            qscale_x = 1.0;
                            qscale_y = 1.0;
                        }
                    }
                }
            }
        }

        if (!pre3_handled)
        {
            /* P1-C (external DM review, E1/E2 measured): pre3 eligibility is
             * keyed on zxing's 500 px pyramid rule, i.e. on FRAME size, not
             * code size.  A tight ROI around a dot-matrix code falls to the
             * legacy path below, whose rescues only fuse dots when the 2x
             * upscale crosses that threshold - small crops decode fewer codes
             * AND far slower (E1: 22/53 @ 25 ms vs 53/54 @ 1.5 ms full-frame).
             * Opt-in flag: try the same 1/3 box layer the pre3 path uses
             * (E2: k=3 fuses dots at module pitch ~11 px -> 53/53 @ 0.3 ms);
             * on a miss the legacy path runs exactly as before.  FAST keeps
             * its single-pass contract: the flag is ignored there. */
            if (options.adaptive3 && options.try_harder && !options.is_pure &&
                options.try_downscale)
            {
                static thread_local std::vector<uint8_t> small3;
                int32_t small_w = 0;
                int32_t small_h = 0;
                if (downscale_box3(roi_data, roi_w, roi_h, static_cast<size_t>(stride),
                                   &small_w, &small_h, &small3))
                {
                    ZXing::ReaderOptions small_opts = zx_opts;
                    small_opts.setTryDownscale(false)
                        .setBinarizer(ZXing::Binarizer::LocalAverage)
                        .setTryDenoise(true);
                    ZXing::ImageView small_view(small3.data(), small_w, small_h,
                                                ZXing::ImageFormat::Lum, small_w);
                    ZXing::ReaderOptions gh_opts = small_opts;
                    gh_opts.setBinarizer(ZXing::Binarizer::GlobalHistogram);
                    barcodes = ZXing::ReadBarcodes(small_view, gh_opts);
                    if (barcodes.empty())
                        barcodes = ZXing::ReadBarcodes(small_view, small_opts);
                    if (!barcodes.empty() &&
                        static_cast<int32_t>(barcodes.size()) >= options.max_symbols)
                    {
                        /* Layer satisfied the request: first pass wins. */
                        qscale_x = static_cast<double>(roi_w / small_w);
                        qscale_y = static_cast<double>(roi_h / small_h);
                    }
                    else if (!barcodes.empty())
                    {
                        /* L5 merge: the layer found fewer symbols than asked
                         * for, and a second code may only decode at full
                         * resolution (measured: layer-visible DM + layer-blind
                         * QR -> default 20/20 both payloads, first-pass-wins
                         * 0/20; dm_exp_l5_merge.py).  Keep the layer hits for
                         * the final union and let the legacy passes run as if
                         * the layer had missed; the union dedups codes found
                         * by both passes.  Cost: multi-symbol ADAPTIVE3 frames
                         * pay the legacy passes too - single-code stations
                         * (max_results=1) are unaffected. */
                        layer_qsx = static_cast<double>(roi_w / small_w);
                        layer_qsy = static_cast<double>(roi_h / small_h);
                        layer_extra = std::move(barcodes);
                        barcodes.clear();
                    }
                }
            }
            if (barcodes.empty())
            {
                ZXing::ImageView view(roi_data, roi_w, roi_h, ZXing::ImageFormat::Lum, stride);
                barcodes = read_hard(view);
            }

            /* Rescue passes for small dot-matrix laser-etched codes (real customer
             * samples decode magnified or with dots merged, not raw): when the
             * first pass found nothing and try_harder is on (i.e. not FAST), retry
             * in order — 2x cubic upscale, CLAHE + 2x upscale, then pitch-matched
             * morphological closings that fuse dot-matrix modules into solid ones
             * (9px and 5px at 1x, 3px + 2x upscale, 9px + CLAHE + 2x upscale).
             * They only ever run on a first-pass miss, so successful-decode
             * latency is unchanged.  Bounded by a pixel budget so huge ROIs cannot
             * blow up the retry cost.  (Large frames with a single downscale
             * layer took the pre3 path above instead.)
             * L5 merge exception: when the ADAPTIVE3 layer already found a
             * symbol but fewer than max_symbols, these single-code dot-matrix
             * sweeps are skipped - the layer is strictly stronger on that
             * domain (E2: 53/53 real crops) and running them would give back
             * the entire latency win (E1: ~25 ms). */
            const int64_t resort_max_px = 2000000;
            if (barcodes.empty() && layer_extra.empty() && options.try_harder &&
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
                                     cv::getStructuringElement(cv::MORPH_RECT,
                                                               cv::Size(k, k)));
                };
                cv::Mat v;
                cv::resize(src, v, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
                barcodes = decode_mat(v);
                if (!barcodes.empty())
                {
                    qscale_x = 0.5;
                    qscale_y = 0.5;
                }
                if (barcodes.empty())
                {
                    cv::Mat cl;
                    cv::createCLAHE(3.0, cv::Size(8, 8))->apply(src, cl);
                    cv::resize(cl, v, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
                    barcodes = decode_mat(v);
                    if (!barcodes.empty())
                    {
                        qscale_x = 0.5;
                        qscale_y = 0.5;
                    }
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
                    {
                        qscale_x = 0.5;
                        qscale_y = 0.5;
                    }
                }
                if (barcodes.empty())
                {
                    close_k(&v, 9);
                    cv::Mat cl9;
                    cv::createCLAHE(3.0, cv::Size(8, 8))->apply(v, cl9);
                    cv::resize(cl9, v, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
                    barcodes = decode_mat(v);
                    if (!barcodes.empty())
                    {
                        qscale_x = 0.5;
                        qscale_y = 0.5;
                    }
                }
            }
        }

        std::vector<DecodeResult> results;
        results.reserve(barcodes.size() + layer_extra.size());
        /* One barcode -> DecodeResult, quads mapped through (qsx, qsy) plus the
         * ROI offset into source coordinates.  The L5 merge collects the legacy
         * passes first (their quads are native-resolution), then the layer hits;
         * a code both passes found is kept once (same payload, quad centers
         * within 16 px), while two distinct codes carrying the same payload
         * stay separate.  Without a merge (layer_extra empty) this is exactly
         * the old single-loop behavior: zxing never returns duplicate hits
         * within one pass, so the dedup test never fires. */
        const auto collect = [&results, roi_x, roi_y](const ZXing::Barcodes &bcs,
                                                     double qsx, double qsy)
        {
            for (const auto &bc : bcs)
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
                    r.quad[i].x = pos[i].x * qsx + roi_x;
                    r.quad[i].y = pos[i].y * qsy + roi_y;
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

                double cx = 0.0, cy = 0.0;
                for (int i = 0; i < 4; ++i)
                {
                    cx += r.quad[i].x;
                    cy += r.quad[i].y;
                }
                cx *= 0.25;
                cy *= 0.25;
                bool dup = false;
                for (const auto &e : results)
                {
                    if (e.text != r.text)
                        continue;
                    double ex = 0.0, ey = 0.0;
                    for (int i = 0; i < 4; ++i)
                    {
                        ex += e.quad[i].x;
                        ey += e.quad[i].y;
                    }
                    if (std::fabs(cx - ex * 0.25) <= 16.0 && std::fabs(cy - ey * 0.25) <= 16.0)
                    {
                        dup = true;
                        break;
                    }
                }
                if (!dup)
                    results.push_back(std::move(r));
            }
        };
        collect(barcodes, qscale_x, qscale_y);
        collect(layer_extra, layer_qsx, layer_qsy);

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
