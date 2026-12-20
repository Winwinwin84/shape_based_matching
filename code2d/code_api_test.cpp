/*
 * code2d/code_api_test.cpp — Track A phase A3 public API test.
 *
 * Links against shm.dll through only the public shm_api.h and exercises
 * shm_code_decode end-to-end: handle/argument validation, QR and DataMatrix
 * decode + ECC metadata, text-buffer contract, ROI translation, flags,
 * multi-symbol capacity, padded raw stride, error text, N-code frames,
 * ROI cropping of multi-symbol scenes, concurrent decode on a shared
 * handle (A4), and shm_code_verify Pass/Fail/Reject content verification with
 * wildcard patterns (A7).
 */
#include "shm_api.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{
int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string &what)
{
    if (cond)
    {
        ++g_pass;
        std::cout << "  PASS " << what << "\n";
    }
    else
    {
        ++g_fail;
        std::cout << "  FAIL " << what << "\n";
    }
}

cv::Mat make_qr(const std::string &text, int version, int correction_level, int scale = 8)
{
    cv::QRCodeEncoder::Params params;
    params.version = version;
    params.correction_level = static_cast<cv::QRCodeEncoder::CorrectionLevel>(correction_level);
    params.mode = cv::QRCodeEncoder::MODE_AUTO;
    cv::Ptr<cv::QRCodeEncoder> enc = cv::QRCodeEncoder::create(params);
    cv::Mat qr;
    enc->encode(cv::String(text), qr);
    cv::Mat m;
    qr.convertTo(m, CV_8UC1);

    /* OpenCV returns a complete symbol including the 4-module quiet zone:
     * corner (0,0) is the light background, the other level is the dark
     * module colour (0/255 in the current OpenCV). */
    double mn = 0.0, mx = 0.0;
    cv::minMaxLoc(m, &mn, &mx);
    const double mid = (mn + mx) * 0.5;
    const bool cornerIsHigh = m.at<uint8_t>(0, 0) > mid;

    cv::Mat out(m.rows * scale, m.cols * scale, CV_8UC1, cv::Scalar(255));
    for (int y = 0; y < m.rows; ++y)
    {
        for (int x = 0; x < m.cols; ++x)
        {
            const uint8_t v = m.at<uint8_t>(y, x);
            const bool black = cornerIsHigh ? (v < mid) : (v > mid);
            if (!black)
                continue;
            cv::rectangle(out, cv::Rect(x * scale, y * scale, scale, scale),
                          cv::Scalar(0), cv::FILLED);
        }
    }
    return out;
}

cv::Mat make_matrix(const std::vector<std::string> &rows, int scale = 8, int border = 4)
{
    const int mw = static_cast<int>(rows.empty() ? 0 : rows[0].size());
    const int mh = static_cast<int>(rows.size());
    cv::Mat out((mh + 2 * border) * scale, (mw + 2 * border) * scale, CV_8UC1,
                cv::Scalar(255));
    for (int y = 0; y < mh; ++y)
    {
        for (int x = 0; x < mw; ++x)
        {
            if (rows[y][x] != '#')
                continue;
            cv::rectangle(out, cv::Rect((x + border) * scale, (y + border) * scale,
                                        scale, scale),
                          cv::Scalar(0), cv::FILLED);
        }
    }
    return out;
}

const std::vector<std::string> kDmA = {
    "#.#.#.#.#.",
    "##.##...##",
    "#...##.#..",
    "#..##.#.##",
    "#..#.#....",
    "#..#..#.##",
    "##.#..##..",
    "##..####.#",
    "##....#...",
    "##########",
};

const std::vector<std::string> kDmHello = {
    "#.#.#.#.#.#.#.",
    "#.##.#..##.#.#",
    "#....##.#.#.#.",
    "###..#..####.#",
    "##.......#.#..",
    "###.#.#.#.#.##",
    "#.##..###..##.",
    "#.###...###.##",
    "##..##.####...",
    "#...###.##...#",
    "####.#...#..#.",
    "###.###.###..#",
    "#..#.....#.##.",
    "##############",
};

struct Buffers
{
    std::vector<char> text;
    std::vector<double> qx;
    std::vector<double> qy;
    std::vector<ShmCodeInfo> info;
    int32_t count = -123;

    explicit Buffers(int32_t cap)
        : text(static_cast<size_t>(cap) * SHM_TEXT_STRIDE, static_cast<char>(0xAA)),
          qx(static_cast<size_t>(cap) * 4, -999.0),
          qy(static_cast<size_t>(cap) * 4, -999.0),
          info(static_cast<size_t>(cap))
    {
        std::memset(info.data(), 0xAA, info.size() * sizeof(ShmCodeInfo));
    }
};

int decode_mat(ShmHandle h, const cv::Mat &img, int32_t flags, int32_t rx, int32_t ry,
               int32_t rw, int32_t rh, Buffers &b)
{
    return shm_code_decode(h, img.data, img.cols, img.rows, static_cast<int32_t>(img.step),
                           flags, rx, ry, rw, rh, static_cast<int32_t>(b.info.size()),
                           b.text.data(), b.qx.data(), b.qy.data(), b.info.data(), &b.count);
}

bool slot_text_is(const Buffers &b, int i, const char *expected)
{
    return std::strcmp(b.text.data() + static_cast<size_t>(i) * SHM_TEXT_STRIDE, expected) == 0;
}

int verify_mat(ShmHandle h, const cv::Mat &img, int32_t flags, int32_t rx, int32_t ry, int32_t rw,
               int32_t rh, int32_t max_results, const char *expected, ShmVerifyResult *v)
{
    return shm_code_verify(h, img.data, img.cols, img.rows, static_cast<int32_t>(img.step), flags,
                           rx, ry, rw, rh, max_results, expected, v);
}

bool slot_remainder_zero(const Buffers &b, int i)
{
    const char *slot = b.text.data() + static_cast<size_t>(i) * SHM_TEXT_STRIDE;
    const size_t len = std::strlen(slot);
    for (size_t k = len + 1; k < SHM_TEXT_STRIDE; ++k)
    {
        if (slot[k] != 0)
            return false;
    }
    return true;
}

void center_of(const Buffers &b, int i, double *cx, double *cy)
{
    *cx = 0.0;
    *cy = 0.0;
    for (int k = 0; k < 4; ++k)
    {
        *cx += b.qx[static_cast<size_t>(i) * 4 + static_cast<size_t>(k)];
        *cy += b.qy[static_cast<size_t>(i) * 4 + static_cast<size_t>(k)];
    }
    *cx *= 0.25;
    *cy *= 0.25;
}

bool starts_with(const char *s, const char *prefix)
{
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

bool has_payload(const Buffers &b, const std::string &payload)
{
    for (int i = 0; i < b.count; ++i)
    {
        if (std::strcmp(b.text.data() + static_cast<size_t>(i) * SHM_TEXT_STRIDE,
                        payload.c_str()) == 0)
            return true;
    }
    return false;
}

bool last_error_nonempty()
{
    const char *e = shm_last_error();
    return e && e[0] != '\0';
}

} // namespace

int main()
{
    std::cout << std::unitbuf;

    ShmHandle h = shm_create();
    if (!h)
    {
        std::cout << "FATAL: shm_create returned null\n";
        return 1;
    }

    const cv::Mat qr_plain = make_qr("SHM-A3-API-HELLO-123", 0,
                                     cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);

    std::cout << "[A3] handle + pointer/argument validation\n";
    {
        Buffers b(1);
        int rc = shm_code_decode(reinterpret_cast<ShmHandle>(static_cast<uintptr_t>(0xDEADBEEF)),
                                 qr_plain.data, qr_plain.cols, qr_plain.rows,
                                 static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                 b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                 &b.count);
        check(rc == SHM_ERR_INVALID_HANDLE && b.count == 0 && last_error_nonempty(),
              "invalid handle -> SHM_ERR_INVALID_HANDLE, out_count=0, error text");

        b.count = 77;
        rc = shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                             static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                             b.text.data(), b.qx.data(), b.qy.data(), b.info.data(), nullptr);
        check(rc == SHM_ERR_INVALID_ARG && last_error_nonempty(),
              "null out_count -> SHM_ERR_INVALID_ARG + error text");

        auto expect_invalid = [&](const std::string &name, int code) {
            check(code == SHM_ERR_INVALID_ARG && b.count == 0 && last_error_nonempty(),
                  name + " -> SHM_ERR_INVALID_ARG, out_count=0, error text");
        };

        b.count = 77;
        expect_invalid("null gray pointer",
                       shm_code_decode(h, nullptr, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("null text_buf",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                       nullptr, b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("null quad_xs",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                       b.text.data(), nullptr, b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("null quad_ys",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                       b.text.data(), b.qx.data(), nullptr, b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("null info",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), nullptr,
                                       &b.count));

        b.count = 77;
        expect_invalid("max_results=0",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 0,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("max_results=256",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 256,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));

        const int32_t bad_flags[] = {
            /* 1<<7 is SHM_CODE_FLAG_ADAPTIVE3 (valid since P1-C) - not a bad bit */
            static_cast<int32_t>(1u << 15),
            static_cast<int32_t>(1u << 16),
            static_cast<int32_t>(1u << 31),
            -1,
        };
        int bad_idx = 0;
        for (int32_t f : bad_flags)
        {
            b.count = 77;
            expect_invalid("unknown flags case " + std::to_string(bad_idx++),
                           shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                           static_cast<int32_t>(qr_plain.step), f, 0, 0, 0, 0, 1,
                                           b.text.data(), b.qx.data(), b.qy.data(),
                                           b.info.data(), &b.count));
        }

        b.count = 77;
        expect_invalid("width=0",
                       shm_code_decode(h, qr_plain.data, 0, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("height<0",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, -1,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 0, 0, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("step<width",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       qr_plain.cols - 1, 0, 0, 0, 0, 0, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("ROI negative origin",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, -1, 0, 10, 10, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("ROI exceeds image",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0,
                                       qr_plain.cols + 1, 10, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
        b.count = 77;
        expect_invalid("partial ROI with zero height",
                       shm_code_decode(h, qr_plain.data, qr_plain.cols, qr_plain.rows,
                                       static_cast<int32_t>(qr_plain.step), 0, 0, 0, 10, 0, 1,
                                       b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                       &b.count));
    }

    std::cout << "[A3] QR decode + metadata + text buffer contract\n";
    {
        const std::string payload = "SHM-A3-API-HELLO-123";
        Buffers b(2);
        int rc = decode_mat(h, qr_plain, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 1, "QR decodes: SHM_OK, out_count=1");
        check(slot_text_is(b, 0, payload.c_str()), "payload text matches in slot 0");
        check(slot_remainder_zero(b, 0), "text slot remainder zero-filled");
        const ShmCodeInfo &m = b.info[0];
        check(m.format == SHM_CODE_FORMAT_QR, "format = SHM_CODE_FORMAT_QR");
        check(m.orientation == 0, "orientation = 0");
        check(m.flags == 0, "info flags = 0 for clean upright symbol");
        check(m.reserved == 0, "reserved field = 0");
        check(std::strcmp(m.ec_level, "M") == 0, "EC level = M");
        check(m.version[0] != '\0', "version metadata non-empty");
        check(starts_with(m.symbology_identifier, "]Q"), "symbology identifier = ]Q...");
        check(m.content_type[0] != '\0', "content type non-empty");
        check(m.sequence_index == -1 && m.sequence_size == -1, "sequence fields = -1");
        check(m.sequence_id[0] == '\0', "sequence id empty");

        double cx = 0.0, cy = 0.0;
        center_of(b, 0, &cx, &cy);
        check(std::fabs(cx - qr_plain.cols * 0.5) < 3.0 &&
                  std::fabs(cy - qr_plain.rows * 0.5) < 3.0,
              "quad center near image center");
        bool corners_ok = true;
        for (int k = 0; k < 4; ++k)
        {
            const double x = b.qx[static_cast<size_t>(k)];
            const double y = b.qy[static_cast<size_t>(k)];
            if (x < 0.0 || y < 0.0 || x > qr_plain.cols || y > qr_plain.rows)
                corners_ok = false;
        }
        check(corners_ok, "quad corners inside image bounds");
    }

    std::cout << "[A3] QR v3/H metadata\n";
    {
        const std::string payload = "SHM-A3-V3-H-METADATA-CHECK";
        cv::Mat qr = make_qr(payload, 3, cv::QRCodeEncoder::CORRECT_LEVEL_H, 4);
        Buffers b(1);
        int rc = decode_mat(h, qr, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 1 && slot_text_is(b, 0, payload.c_str()),
              "v3-H QR decodes through DLL");
        check(std::strcmp(b.info[0].version, "3") == 0, "version = 3");
        check(std::strcmp(b.info[0].ec_level, "H") == 0, "EC level = H");
    }

    std::cout << "[A3] DataMatrix decode + metadata\n";
    {
        Buffers b(1);
        const cv::Mat dm_a = make_matrix(kDmA);
        int rc = decode_mat(h, dm_a, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 1 && slot_text_is(b, 0, "A"),
              "10x10 DataMatrix decodes 'A'");
        check(b.info[0].format == SHM_CODE_FORMAT_DATAMATRIX,
              "format = SHM_CODE_FORMAT_DATAMATRIX");
        check(std::strcmp(b.info[0].version, "1") == 0, "DataMatrix version = 1");
        check(b.info[0].ec_level[0] == '\0', "DataMatrix EC level empty");
        check(starts_with(b.info[0].symbology_identifier, "]d"),
              "symbology identifier = ]d...");
        check(b.info[0].sequence_index == -1 && b.info[0].sequence_size == -1,
              "DataMatrix sequence fields = -1");

        Buffers b2(1);
        const cv::Mat dm_h = make_matrix(kDmHello);
        rc = decode_mat(h, dm_h, 0, 0, 0, 0, 0, b2);
        check(rc == SHM_OK && b2.count == 1 && slot_text_is(b2, 0, "HELLO-123"),
              "14x14 DataMatrix decodes 'HELLO-123'");
        check(std::strcmp(b2.info[0].version, "3") == 0, "14x14 DataMatrix version = 3");
    }

    std::cout << "[A3] blank image (no code is SHM_OK + 0)\n";
    {
        cv::Mat blank(128, 128, CV_8UC1, cv::Scalar(255));
        Buffers b(2);
        int rc = decode_mat(h, blank, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 0, "blank image: SHM_OK, out_count=0");
    }

    std::cout << "[A3] ROI crop + source-coordinate quads\n";
    {
        const std::string payload = "SHM-A3-ROI-TRANSLATION";
        cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);
        cv::Mat canvas(240, 320, CV_8UC1, cv::Scalar(255));
        qr.copyTo(canvas(cv::Rect(110, 60, qr.cols, qr.rows)));

        Buffers full(1);
        int rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, full);
        check(rc == SHM_OK && full.count == 1 && slot_text_is(full, 0, payload.c_str()),
              "full canvas decodes");
        double fx = 0.0, fy = 0.0;
        center_of(full, 0, &fx, &fy);

        Buffers roi(1);
        rc = decode_mat(h, canvas, 0, 100, 50, 150, 150, roi);
        check(rc == SHM_OK && roi.count == 1 && slot_text_is(roi, 0, payload.c_str()),
              "ROI decode succeeds");
        double rx = 0.0, ry = 0.0;
        center_of(roi, 0, &rx, &ry);
        check(std::fabs(fx - rx) < 2.0 && std::fabs(fy - ry) < 2.0,
              "ROI quad translated to source coordinates");
        check(rx > 100.0 && rx < 250.0 && ry > 50.0 && ry < 200.0,
              "ROI quad center lies inside ROI");

        Buffers empty(1);
        rc = decode_mat(h, canvas, 0, 0, 0, 80, 80, empty);
        check(rc == SHM_OK && empty.count == 0, "ROI without code yields 0 results");
    }

    std::cout << "[A3] decode flags: rotation / inversion / format filter\n";
    {
        const std::string payload = "SHM-A3-FLAGS";
        cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);

        cv::Mat rot;
        cv::rotate(qr, rot, cv::ROTATE_90_CLOCKWISE);
        Buffers b(1);
        int rc = decode_mat(h, rot, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 1 && slot_text_is(b, 0, payload.c_str()),
              "90-degree rotated QR decodes by default");
        check(std::abs(b.info[0].orientation) == 90, "orientation metadata reports 90");

        Buffers no_rot(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_NO_ROTATE, 0, 0, 0, 0, no_rot);
        check(rc == SHM_OK && no_rot.count == 1 && slot_text_is(no_rot, 0, payload.c_str()),
              "NO_ROTATE flag accepted, upright QR decodes");

        cv::Mat inv;
        cv::bitwise_not(qr, inv);
        Buffers invb(1);
        rc = decode_mat(h, inv, 0, 0, 0, 0, 0, invb);
        check(rc == SHM_OK && invb.count == 1 && slot_text_is(invb, 0, payload.c_str()),
              "inverted QR decodes by default");
        check((invb.info[0].flags & SHM_CODE_INFO_INVERTED) != 0,
              "inverted result sets SHM_CODE_INFO_INVERTED");

        Buffers no_inv(1);
        rc = decode_mat(h, inv, SHM_CODE_FLAG_NO_INVERT, 0, 0, 0, 0, no_inv);
        check(rc == SHM_OK && no_inv.count == 0, "NO_INVERT rejects inverted QR");

        const int32_t dm_only = static_cast<int32_t>(SHM_CODE_FORMAT_MASK_DATAMATRIX
                                                     << SHM_CODE_FLAG_FORMAT_SHIFT);
        const int32_t qr_only = static_cast<int32_t>(SHM_CODE_FORMAT_MASK_QR
                                                     << SHM_CODE_FLAG_FORMAT_SHIFT);
        Buffers f1(1);
        rc = decode_mat(h, qr, dm_only, 0, 0, 0, 0, f1);
        check(rc == SHM_OK && f1.count == 0, "format filter DM-only rejects QR");
        Buffers f2(1);
        rc = decode_mat(h, qr, qr_only, 0, 0, 0, 0, f2);
        check(rc == SHM_OK && f2.count == 1 && slot_text_is(f2, 0, payload.c_str()),
              "format filter QR-only accepts QR");

        const cv::Mat dm_a = make_matrix(kDmA);
        Buffers f3(1);
        rc = decode_mat(h, dm_a, qr_only, 0, 0, 0, 0, f3);
        check(rc == SHM_OK && f3.count == 0, "format filter QR-only rejects DataMatrix");
        Buffers f4(1);
        rc = decode_mat(h, dm_a, dm_only, 0, 0, 0, 0, f4);
        check(rc == SHM_OK && f4.count == 1 && slot_text_is(f4, 0, "A"),
              "format filter DM-only accepts DataMatrix");

        Buffers fast(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_FAST, 0, 0, 0, 0, fast);
        check(rc == SHM_OK && fast.count == 1 && slot_text_is(fast, 0, payload.c_str()),
              "FAST flag still decodes clean QR");

        Buffers nodown(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_NO_DOWNSCALE, 0, 0, 0, 0, nodown);
        check(rc == SHM_OK && nodown.count == 1 && slot_text_is(nodown, 0, payload.c_str()),
              "NO_DOWNSCALE flag decodes clean QR");

        Buffers pure(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_PURE, 0, 0, 0, 0, pure);
        check(rc == SHM_OK && pure.count <= 1, "PURE flag accepted (SHM_OK)");

        /* ADAPTIVE3 (P1-C): small frames are not pre3-eligible, so this is
         * the adaptive-layer path itself. */
        Buffers ad(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_ADAPTIVE3, 0, 0, 0, 0, ad);
        check(rc == SHM_OK && ad.count == 1 && slot_text_is(ad, 0, payload.c_str()),
              "ADAPTIVE3 decodes small-frame QR (adaptive layer or legacy fallback)");

        Buffers adf(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_ADAPTIVE3 | SHM_CODE_FLAG_FAST, 0, 0, 0, 0, adf);
        check(rc == SHM_OK && adf.count == 1 && slot_text_is(adf, 0, payload.c_str()),
              "ADAPTIVE3 with FAST keeps the FAST single-pass contract");

        Buffers adnd(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_ADAPTIVE3 | SHM_CODE_FLAG_NO_DOWNSCALE,
                        0, 0, 0, 0, adnd);
        check(rc == SHM_OK && adnd.count == 1 && slot_text_is(adnd, 0, payload.c_str()),
              "ADAPTIVE3 with NO_DOWNSCALE decodes (layer respects the flag)");

        Buffers adpu(1);
        rc = decode_mat(h, qr, SHM_CODE_FLAG_ADAPTIVE3 | SHM_CODE_FLAG_PURE, 0, 0, 0, 0, adpu);
        check(rc == SHM_OK && adpu.count <= 1, "ADAPTIVE3 with PURE accepted (SHM_OK)");
    }

    std::cout << "[A3] multi-symbol capacity\n";
    {
        cv::Mat qr1 = make_qr("LEFT-CODE", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 4);
        cv::Mat qr2 = make_qr("RIGHT-CODE", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 4);
        cv::Mat canvas(220, 330, CV_8UC1, cv::Scalar(255));
        qr1.copyTo(canvas(cv::Rect(16, 40, qr1.cols, qr1.rows)));
        qr2.copyTo(canvas(cv::Rect(176, 40, qr2.cols, qr2.rows)));

        Buffers b(2);
        int rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 2, "two symbols decoded with max_results=2");
        if (b.count == 2)
        {
            const bool l0 = slot_text_is(b, 0, "LEFT-CODE");
            const bool l1 = slot_text_is(b, 1, "LEFT-CODE");
            const bool r0 = slot_text_is(b, 0, "RIGHT-CODE");
            const bool r1 = slot_text_is(b, 1, "RIGHT-CODE");
            check((l0 && r1) || (l1 && r0), "both payloads present in slots 0 and 1");
            check(b.info[0].format == SHM_CODE_FORMAT_QR &&
                      b.info[1].format == SHM_CODE_FORMAT_QR,
                  "both result metadata slots report QR");
            bool quads_ok = true;
            for (int i = 0; i < 2; ++i)
            {
                for (int k = 0; k < 4; ++k)
                {
                    const double x = b.qx[static_cast<size_t>(i) * 4 + static_cast<size_t>(k)];
                    const double y = b.qy[static_cast<size_t>(i) * 4 + static_cast<size_t>(k)];
                    if (x < 0.0 || y < 0.0 || x > canvas.cols || y > canvas.rows)
                        quads_ok = false;
                }
            }
            check(quads_ok, "both result quads lie inside canvas");
        }

        Buffers one(1);
        rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, one);
        check(rc == SHM_OK && one.count == 1, "max_results=1 limits decoding to one symbol");
    }

    std::cout << "[A3] large-frame pre3 path: quads, flags, multi-code, ROI\n";
    {
        const cv::Mat dm_large = make_matrix(kDmHello, 30, 4);
        Buffers b(1);
        int rc = decode_mat(h, dm_large, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 1 && slot_text_is(b, 0, "HELLO-123"),
              "large DataMatrix decodes through pre3 path");
        if (b.count == 1)
        {
            double cx = 0.0, cy = 0.0;
            center_of(b, 0, &cx, &cy);
            check(std::fabs(cx - dm_large.cols * 0.5) < 6.0 &&
                      std::fabs(cy - dm_large.rows * 0.5) < 6.0,
                  "large DataMatrix quad center mapped back to source coordinates");
        }

        const std::string payload = "PRE3-LARGE-QR";
        const cv::Mat qr = make_qr(payload, 1, cv::QRCodeEncoder::CORRECT_LEVEL_L, 8);
        const int qx0 = 120, qy0 = 130;
        cv::Mat canvas(900, 1000, CV_8UC1, cv::Scalar(255));
        qr.copyTo(canvas(cv::Rect(qx0, qy0, qr.cols, qr.rows)));
        const double exp_cx = qx0 + qr.cols * 0.5;
        const double exp_cy = qy0 + qr.rows * 0.5;

        Buffers qb(1);
        rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, qb);
        check(rc == SHM_OK && qb.count == 1 && slot_text_is(qb, 0, payload.c_str()),
              "large-frame QR decodes through pre3 path");
        if (qb.count == 1)
        {
            double cx = 0.0, cy = 0.0;
            center_of(qb, 0, &cx, &cy);
            check(std::fabs(cx - exp_cx) < 6.0 && std::fabs(cy - exp_cy) < 6.0,
                  "large-frame QR quad center mapped back to source coordinates");
        }

        Buffers fast(1);
        rc = decode_mat(h, canvas, SHM_CODE_FLAG_FAST, 0, 0, 0, 0, fast);
        check(rc == SHM_OK && fast.count == 1 && slot_text_is(fast, 0, payload.c_str()),
              "FAST decodes large-frame QR through pre3 path");

        Buffers nodown(1);
        rc = decode_mat(h, canvas, SHM_CODE_FLAG_NO_DOWNSCALE, 0, 0, 0, 0, nodown);
        check(rc == SHM_OK && nodown.count == 1 && slot_text_is(nodown, 0, payload.c_str()),
              "NO_DOWNSCALE decodes large-frame QR through legacy path");

        Buffers pure(1);
        rc = decode_mat(h, canvas, SHM_CODE_FLAG_PURE, 0, 0, 0, 0, pure);
        check(rc == SHM_OK && pure.count == 1 && slot_text_is(pure, 0, payload.c_str()),
              "PURE decodes large-frame QR through legacy path");
        if (pure.count == 1)
        {
            double cx = 0.0, cy = 0.0;
            center_of(pure, 0, &cx, &cy);
            check(std::fabs(cx - exp_cx) < 6.0 && std::fabs(cy - exp_cy) < 6.0,
                  "large-frame PURE quad center mapped back to source coordinates");
        }

        /* ADAPTIVE3 on a pre3-eligible frame must be a no-op (pre3 owns it),
         * and on a tight ROI (sub-500 px, not pre3-eligible) it must decode
         * with quads mapped back to source coordinates. */
        Buffers ad3(1);
        rc = decode_mat(h, canvas, SHM_CODE_FLAG_ADAPTIVE3, 0, 0, 0, 0, ad3);
        check(rc == SHM_OK && ad3.count == 1 && slot_text_is(ad3, 0, payload.c_str()),
              "ADAPTIVE3 on large frame decodes through pre3 (flag is a no-op there)");

        const int32_t rx = qx0 - 15, ry = qy0 - 15;
        const int32_t rw = qr.cols + 30, rh = qr.rows + 30;
        Buffers adroi(1);
        rc = decode_mat(h, canvas, SHM_CODE_FLAG_ADAPTIVE3, rx, ry, rw, rh, adroi);
        check(rc == SHM_OK && adroi.count == 1 && slot_text_is(adroi, 0, payload.c_str()),
              "ADAPTIVE3 decodes a tight ROI below the pre3 size threshold");
        if (adroi.count == 1)
        {
            double cx = 0.0, cy = 0.0;
            center_of(adroi, 0, &cx, &cy);
            check(std::fabs(cx - exp_cx) < 6.0 && std::fabs(cy - exp_cy) < 6.0,
                  "ADAPTIVE3 tight-ROI quad center mapped back to source coordinates");
        }

        {
            const int pad = 37;
            cv::Mat padded(canvas.rows, canvas.cols + pad, CV_8UC1, cv::Scalar(0));
            canvas.copyTo(padded(cv::Rect(0, 0, canvas.cols, canvas.rows)));
            Buffers sb(1);
            rc = shm_code_decode(h, padded.data, canvas.cols, canvas.rows,
                                 static_cast<int32_t>(padded.step), 0, 0, 0, 0, 0, 1,
                                 sb.text.data(), sb.qx.data(), sb.qy.data(), sb.info.data(),
                                 &sb.count);
            check(rc == SHM_OK && sb.count == 1 && slot_text_is(sb, 0, payload.c_str()),
                  "large-frame padded-stride image decodes through pre3 path");
            if (sb.count == 1)
            {
                double cx = 0.0, cy = 0.0;
                center_of(sb, 0, &cx, &cy);
                check(std::fabs(cx - exp_cx) < 6.0 && std::fabs(cy - exp_cy) < 6.0,
                      "large-frame padded-stride quad center mapped back to source coordinates");
            }

            Buffers sbr(1);
            rc = shm_code_decode(h, padded.data, canvas.cols, canvas.rows,
                                 static_cast<int32_t>(padded.step), 0, 100, 100, 700, 700,
                                 1, sbr.text.data(), sbr.qx.data(), sbr.qy.data(),
                                 sbr.info.data(), &sbr.count);
            check(rc == SHM_OK && sbr.count == 1 && slot_text_is(sbr, 0, payload.c_str()),
                  "large-frame padded-stride ROI decodes through pre3 path");
            if (sbr.count == 1)
            {
                double cx = 0.0, cy = 0.0;
                center_of(sbr, 0, &cx, &cy);
                check(std::fabs(cx - exp_cx) < 6.0 && std::fabs(cy - exp_cy) < 6.0,
                      "large-frame padded-stride ROI quad translated to source coordinates");
            }
        }

        cv::Mat canvas2(900, 1000, CV_8UC1, cv::Scalar(255));
        const cv::Mat qr_l = make_qr("PRE3-LEFT", 1, cv::QRCodeEncoder::CORRECT_LEVEL_L, 8);
        const cv::Mat qr_r = make_qr("PRE3-RIGHT", 1, cv::QRCodeEncoder::CORRECT_LEVEL_L, 8);
        qr_l.copyTo(canvas2(cv::Rect(80, 280, qr_l.cols, qr_l.rows)));
        qr_r.copyTo(canvas2(cv::Rect(620, 280, qr_r.cols, qr_r.rows)));
        Buffers mb(2);
        rc = decode_mat(h, canvas2, 0, 0, 0, 0, 0, mb);
        check(rc == SHM_OK && mb.count == 2 && has_payload(mb, "PRE3-LEFT") &&
                  has_payload(mb, "PRE3-RIGHT"),
              "large-frame two-code image returns both payloads");

        Buffers rb(1);
        rc = decode_mat(h, canvas, 0, 100, 100, 700, 700, rb);
        check(rc == SHM_OK && rb.count == 1 && slot_text_is(rb, 0, payload.c_str()),
              "large-frame ROI decodes through pre3 path");
        if (rb.count == 1)
        {
            double cx = 0.0, cy = 0.0;
            center_of(rb, 0, &cx, &cy);
            check(std::fabs(cx - exp_cx) < 6.0 && std::fabs(cy - exp_cy) < 6.0,
                  "large-frame ROI quad translated to source coordinates");
        }
    }

    std::cout << "[A3] ADAPTIVE3 multi-symbol merge (L5)\n";
    {
        /* Sub-500 px frame -> adaptive layer path.  A clean DM the 1/3 layer
         * fuses, plus a dense QR that only decodes at native resolution.
         * First-pass-wins returned only the DM (dm_exp_l5_merge.py: default
         * 20/20 both payloads, ADAPTIVE3 0/20); the merge must return both. */
        const std::string l5_qr = "L5MERGE-QR-42-SERIAL-2026-BATCH-000123";
        const cv::Mat dm = make_matrix(kDmHello, 6, 2);
        const cv::Mat qr = make_qr(l5_qr, 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 2);
        cv::Mat canvas(400, 400, CV_8UC1, cv::Scalar(128));
        dm.copyTo(canvas(cv::Rect(20, 20, dm.cols, dm.rows)));
        const int l5_qx = 400 - qr.cols - 20, l5_qy = 400 - qr.rows - 20;
        qr.copyTo(canvas(cv::Rect(l5_qx, l5_qy, qr.cols, qr.rows)));

        Buffers d2(2);
        int rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, d2);
        check(rc == SHM_OK && d2.count == 2 && has_payload(d2, "HELLO-123") &&
                  has_payload(d2, l5_qr),
              "two-code sub-500px frame decodes both with default flags");

        Buffers a2(2);
        rc = decode_mat(h, canvas, SHM_CODE_FLAG_ADAPTIVE3, 0, 0, 0, 0, a2);
        check(rc == SHM_OK && a2.count == 2 && has_payload(a2, "HELLO-123") &&
                  has_payload(a2, l5_qr),
              "ADAPTIVE3 merges the layer hit with the native-resolution-only code");
        for (int i = 0; i < a2.count; ++i)
        {
            if (slot_text_is(a2, i, l5_qr.c_str()))
            {
                double cx = 0.0, cy = 0.0;
                center_of(a2, i, &cx, &cy);
                check(std::fabs(cx - (l5_qx + qr.cols * 0.5)) < 8.0 &&
                          std::fabs(cy - (l5_qy + qr.rows * 0.5)) < 8.0,
                      "merged native-resolution code keeps source-coordinate quad");
            }
        }
    }

    std::cout << "[A3] text buffer overflow -> SHM_ERR_BUFFER_TOO_SMALL\n";
    {
        const std::string ok_payload(511, 'A');
        const std::string big_payload(512, 'B');

        cv::Mat qr_ok = make_qr(ok_payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 2);
        Buffers ok_buf(1);
        int rc = decode_mat(h, qr_ok, 0, 0, 0, 0, 0, ok_buf);
        check(rc == SHM_OK && ok_buf.count == 1 && slot_text_is(ok_buf, 0, ok_payload.c_str()),
              "511-byte payload fits exactly in 512-byte slot");

        cv::Mat qr_big = make_qr(big_payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 2);
        Buffers big_buf(1);
        big_buf.count = 77;
        rc = decode_mat(h, qr_big, 0, 0, 0, 0, 0, big_buf);
        check(rc == SHM_ERR_BUFFER_TOO_SMALL && big_buf.count == 0,
              "512-byte payload -> SHM_ERR_BUFFER_TOO_SMALL, out_count=0");
        check(last_error_nonempty(), "buffer-too-small error text available");
        check(big_buf.text[0] == static_cast<char>(0xAA),
              "no output written when text buffer is too small");
    }

    std::cout << "[A3] raw stride (step) / padded image\n";
    {
        const std::string payload = "SHM-A3-STRIDE";
        cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);
        const int pad = 29;
        cv::Mat padded(qr.rows, qr.cols + pad, CV_8UC1, cv::Scalar(255));
        qr.copyTo(padded(cv::Rect(0, 0, qr.cols, qr.rows)));
        padded.colRange(qr.cols, padded.cols).setTo(cv::Scalar(0));

        Buffers b(1);
        std::memset(b.info.data(), 0, sizeof(ShmCodeInfo));
        b.count = -1;
        int rc = shm_code_decode(h, padded.data, qr.cols, qr.rows,
                                 static_cast<int32_t>(padded.step), 0, 0, 0, 0, 0, 1,
                                 b.text.data(), b.qx.data(), b.qy.data(), b.info.data(),
                                 &b.count);
        check(rc == SHM_OK && b.count == 1 && slot_text_is(b, 0, payload.c_str()),
              "padded-stride image decodes with step=padded.step");
    }

    std::cout << "[A4] N-code frames + ROI cropping\n";
    {
        const std::vector<std::string> payloads = {"A4-M0", "A4-M1", "A4-M2", "A4-M3"};
        const cv::Point pos[4] = {cv::Point(20, 20), cv::Point(220, 20), cv::Point(20, 220),
                                  cv::Point(220, 220)};
        cv::Mat canvas(400, 400, CV_8UC1, cv::Scalar(255));
        for (int i = 0; i < 4; ++i)
        {
            cv::Mat qr = make_qr(payloads[i], 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 3);
            qr.copyTo(canvas(cv::Rect(pos[i].x, pos[i].y, qr.cols, qr.rows)));
        }

        Buffers all(4);
        int rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, all);
        check(rc == SHM_OK && all.count == 4, "four QR codes decoded with max_results=4");
        bool all_present = all.count == 4;
        for (const auto &p : payloads)
        {
            if (!has_payload(all, p))
                all_present = false;
        }
        check(all_present, "all four payloads present");

        Buffers top(2);
        rc = decode_mat(h, canvas, 0, 0, 0, 400, 160, top);
        check(rc == SHM_OK && top.count == 2 && has_payload(top, payloads[0]) &&
                  has_payload(top, payloads[1]),
              "top ROI crops to the two top codes");

        Buffers left(2);
        rc = decode_mat(h, canvas, 0, 0, 0, 160, 400, left);
        check(rc == SHM_OK && left.count == 2 && has_payload(left, payloads[0]) &&
                  has_payload(left, payloads[2]),
              "left ROI crops to the two left codes");

        Buffers cap2(2);
        rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, cap2);
        check(rc == SHM_OK && cap2.count == 2, "max_results=2 limits a four-code frame to two");
    }

    std::cout << "[A4] concurrent decode on shared handle\n";
    {
        cv::Mat qr1 = make_qr("A4-CONC-L", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 3);
        cv::Mat qr2 = make_qr("A4-CONC-R", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 3);
        cv::Mat canvas(160, 300, CV_8UC1, cv::Scalar(255));
        qr1.copyTo(canvas(cv::Rect(16, 36, qr1.cols, qr1.rows)));
        qr2.copyTo(canvas(cv::Rect(168, 36, qr2.cols, qr2.rows)));

        const int threads = 8;
        const int iterations = 50;
        std::atomic<int> errors{0};
        std::vector<std::thread> workers;
        workers.reserve(threads);
        for (int t = 0; t < threads; ++t)
        {
            workers.emplace_back([&]() {
                Buffers b(2);
                for (int i = 0; i < iterations; ++i)
                {
                    const int rc = decode_mat(h, canvas, 0, 0, 0, 0, 0, b);
                    if (rc != SHM_OK || b.count != 2 || !has_payload(b, "A4-CONC-L") ||
                        !has_payload(b, "A4-CONC-R"))
                    {
                        ++errors;
                    }
                }
            });
        }
        for (auto &th : workers)
            th.join();
        check(errors.load() == 0, "8 threads x 50 concurrent decodes on one handle, all correct");
    }

    std::cout << "[A7] shm_code_verify: exact match + wildcards -> PASS\n";
    {
        const std::string payload = "A7-PART-4471";
        const cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);
        ShmVerifyResult v{};

        int rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, payload.c_str(), &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_PASS, "exact payload match -> PASS");
        check(v.score == 100.0f && v.mismatch_count == 0 && v.first_mismatch == -1 &&
                  v.length == static_cast<int32_t>(payload.size()),
              "PASS score=100, no mismatches, length = payload length");
        check(std::strcmp(v.expected, payload.c_str()) == 0 &&
                  std::strcmp(v.actual, payload.c_str()) == 0,
              "PASS echoes expected and actual");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7-????-4471", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_PASS && v.mismatch_count == 0,
              "'?' wildcard matches one byte each");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7*-4471", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_PASS, "'*' wildcard matches a middle sequence");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "*", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_PASS &&
                  std::strcmp(v.actual, payload.c_str()) == 0,
              "'*' alone matches any payload");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7-PART*", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_PASS, "trailing '*' matches suffix");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "*4471", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_PASS, "leading '*' matches prefix");
    }

    std::cout << "[A7] shm_code_verify: mismatch reporting -> FAIL\n";
    {
        const std::string payload = "A7-PART-4471";
        const cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);
        ShmVerifyResult v{};

        int rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "a7-part-4471", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_FAIL, "comparison is case-sensitive -> FAIL");
        check(v.mismatch_count == 5 && v.first_mismatch == 0,
              "case differences counted per position, first at 0");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7-PART-4472", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_FAIL && v.mismatch_count == 1 &&
                  v.first_mismatch == 11 && v.length == 12,
              "single-char difference: 1 mismatch at position 11");
        check(std::fabs(v.score - (100.0f * 11.0f / 12.0f)) < 0.01f, "FAIL score reflects matches");
        check(std::strcmp(v.actual, payload.c_str()) == 0, "FAIL reports the decoded payload");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7-PART-44711", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_FAIL && v.mismatch_count == 1 &&
                  v.first_mismatch == 12 && v.length == 13,
              "pattern longer than payload: extra byte is the mismatch");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_FAIL && v.mismatch_count == 10 &&
                  v.first_mismatch == 2 && v.length == 12,
              "pattern shorter than payload: leftover bytes are mismatches");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "XXXXXXXXXXXX", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_FAIL && v.mismatch_count == 12 &&
                  v.first_mismatch == 0 && v.score == 0.0f,
              "fully different payload: 0 score, mismatch at 0");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7-*9", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_FAIL && v.mismatch_count == 1 &&
                  v.first_mismatch == 11 && v.length == 12,
              "'*' absorbs the middle, unmatched tail is the only mismatch");
    }

    std::cout << "[A7] shm_code_verify: REJECT when nothing decodes\n";
    {
        const cv::Mat blank(160, 160, CV_8UC1, cv::Scalar(255));
        ShmVerifyResult v{};
        v.state = 77;
        const int rc = verify_mat(h, blank, 0, 0, 0, 0, 0, 1, "ANYTHING", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_REJECT, "no code in image -> REJECT, SHM_OK");
        check(v.actual[0] == '\0' && v.score == 0.0f && v.length == 0 && v.mismatch_count == 0 &&
                  v.first_mismatch == -1,
              "REJECT: empty actual, score 0, length 0, first_mismatch -1");
        check(std::strcmp(v.expected, "ANYTHING") == 0, "REJECT still echoes expected pattern");
    }

    std::cout << "[A7] shm_code_verify: multi-symbol frames\n";
    {
        const std::vector<std::string> payloads = {"A7-M0", "A7-M1"};
        cv::Mat canvas(200, 400, CV_8UC1, cv::Scalar(255));
        cv::Mat a = make_qr(payloads[0], 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 3);
        cv::Mat b = make_qr(payloads[1], 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 3);
        a.copyTo(canvas(cv::Rect(20, 30, a.cols, a.rows)));
        b.copyTo(canvas(cv::Rect(200, 30, b.cols, b.rows)));

        ShmVerifyResult v{};
        int rc = verify_mat(h, canvas, 0, 0, 0, 0, 0, 2, payloads[1].c_str(), &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_PASS &&
                  std::strcmp(v.actual, payloads[1].c_str()) == 0,
              "PASS when any symbol in a multi-code frame matches");

        rc = verify_mat(h, canvas, 0, 0, 0, 0, 0, 2, "A7-M0X", &v);
        check(rc == SHM_OK && v.state == SHM_VERIFY_FAIL &&
                  std::strcmp(v.actual, payloads[0].c_str()) == 0 && v.mismatch_count == 1,
              "FAIL picks the closest of several decoded payloads");

        rc = verify_mat(h, canvas, 0, 0, 0, 0, 0, 1, payloads[1].c_str(), &v);
        check(rc == SHM_OK && (v.state == SHM_VERIFY_PASS || v.state == SHM_VERIFY_FAIL),
              "max_results=1 on a two-code frame still returns a verdict");

        ShmVerifyResult roi{};
        rc = verify_mat(h, canvas, 0, 190, 0, 210, 200, 2, payloads[1].c_str(), &roi);
        check(rc == SHM_OK && roi.state == SHM_VERIFY_PASS &&
                  std::strcmp(roi.actual, payloads[1].c_str()) == 0,
              "ROI restricts verification to the right-hand code");
    }

    std::cout << "[A7] shm_code_verify: argument validation + buffer contract\n";
    {
        const std::string payload = "A7-VALID";
        const cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);
        ShmVerifyResult v{};

        int rc = shm_code_verify(nullptr, qr.data, qr.cols, qr.rows, static_cast<int32_t>(qr.step),
                                 0, 0, 0, 0, 0, 1, payload.c_str(), &v);
        check(rc == SHM_ERR_INVALID_HANDLE && last_error_nonempty(), "null handle rejected");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, payload.c_str(), nullptr);
        check(rc == SHM_ERR_INVALID_ARG && last_error_nonempty(), "null out pointer rejected");

        rc = shm_code_verify(h, nullptr, qr.cols, qr.rows, static_cast<int32_t>(qr.step), 0, 0, 0,
                             0, 0, 1, payload.c_str(), &v);
        check(rc == SHM_ERR_INVALID_ARG, "null image rejected");

        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, nullptr, &v);
        check(rc == SHM_ERR_INVALID_ARG, "null expected pattern rejected");

        v.state = 55;
        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 0, payload.c_str(), &v);
        check(rc == SHM_ERR_INVALID_ARG && v.state == 0, "max_results=0 rejected, out zeroed");
        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 256, payload.c_str(), &v);
        check(rc == SHM_ERR_INVALID_ARG, "max_results=256 rejected");

        rc = verify_mat(h, qr, 1 << 20, 0, 0, 0, 0, 1, payload.c_str(), &v);
        check(rc == SHM_ERR_INVALID_ARG, "reserved flag bits rejected");

        const std::string huge_pattern(512, 'x');
        rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, huge_pattern.c_str(), &v);
        check(rc == SHM_ERR_INVALID_ARG && last_error_nonempty(),
              "expected pattern >= SHM_TEXT_STRIDE rejected");

        const std::string big_payload(512, 'B');
        const cv::Mat qr_big = make_qr(big_payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 2);
        ShmVerifyResult vb{};
        rc = verify_mat(h, qr_big, 0, 0, 0, 0, 0, 1, "BBB*", &vb);
        check(rc == SHM_ERR_BUFFER_TOO_SMALL && last_error_nonempty(),
              "decoded payload longer than SHM_TEXT_STRIDE -> SHM_ERR_BUFFER_TOO_SMALL");

        const cv::Mat dm = make_matrix(kDmHello);
        ShmVerifyResult vd{};
        rc = verify_mat(h, dm, 0, 0, 0, 0, 0, 1, "HELLO*", &vd);
        check(rc == SHM_OK && vd.state == SHM_VERIFY_PASS &&
                  starts_with(vd.actual, "HELLO"),
              "DataMatrix payload verifies with wildcard");
    }

    std::cout << "[A7] concurrent verify on shared handle\n";
    {
        const cv::Mat qr = make_qr("A7-CONC", 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);
        const int threads = 4;
        const int iterations = 50;
        std::atomic<int> errors{0};
        std::vector<std::thread> workers;
        workers.reserve(threads);
        for (int t = 0; t < threads; ++t)
        {
            workers.emplace_back([&]() {
                for (int i = 0; i < iterations; ++i)
                {
                    ShmVerifyResult v{};
                    const int rc = verify_mat(h, qr, 0, 0, 0, 0, 0, 1, "A7-C???", &v);
                    if (rc != SHM_OK || v.state != SHM_VERIFY_PASS ||
                        std::strcmp(v.actual, "A7-CONC") != 0)
                    {
                        ++errors;
                    }
                }
            });
        }
        for (auto &th : workers)
            th.join();
        check(errors.load() == 0, "4 threads x 50 concurrent verifies on one handle, all PASS");
    }

    std::cout << "[A12] AI flag policy (no code2d model package loaded)\n";
    {
        Buffers b(1);
        int rc = decode_mat(h, qr_plain, SHM_CODE_FLAG_AI, 0, 0, 0, 0, b);
        check(rc == SHM_ERR_MODEL && b.count == 0 && last_error_nonempty(),
              "SHM_CODE_FLAG_AI without a model package -> SHM_ERR_MODEL (no silent fallback)");

        b.count = 77;
        rc = decode_mat(h, qr_plain, SHM_CODE_FLAG_AI_ONLY, 0, 0, 0, 0, b);
        check(rc == SHM_ERR_MODEL && b.count == 0 && last_error_nonempty(),
              "SHM_CODE_FLAG_AI_ONLY without a model package -> SHM_ERR_MODEL");

        b.count = 77;
        rc = decode_mat(h, qr_plain, SHM_CODE_FLAG_AI | SHM_CODE_FLAG_FAST, 0, 0, 0, 0, b);
        check(rc == SHM_ERR_MODEL && b.count == 0,
              "AI flag combines with other flags and still requires the package");

        b.count = 77;
        rc = decode_mat(h, qr_plain, 0, 0, 0, 0, 0, b);
        check(rc == SHM_OK && b.count == 1 && (b.info[0].flags & SHM_CODE_INFO_AI_LOCALISED) == 0,
              "classical path unchanged by the new bits: decodes, no AI_LOCALISED flag");
    }

    shm_destroy(h);

    std::cout << "A3 API test: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
