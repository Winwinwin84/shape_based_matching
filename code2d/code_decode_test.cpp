/*
 * code2d/code_decode_test.cpp — phase A2 probe for the internal zxing-cpp
 * decode wrapper (code_decode.h).  Compiles code_decode.cpp directly so the
 * exception-isolated internal functions can be exercised before the public
 * shm_code_decode C API lands in A3.
 */
#include "code_decode.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace shm_code2d;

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
            cv::rectangle(out, cv::Rect(x * scale, y * scale, scale, scale), cv::Scalar(0), cv::FILLED);
        }
    }
    return out;
}

cv::Mat make_matrix(const std::vector<std::string> &rows, int scale = 8, int border = 4)
{
    const int mw = static_cast<int>(rows.empty() ? 0 : rows[0].size());
    const int mh = static_cast<int>(rows.size());
    cv::Mat out((mh + 2 * border) * scale, (mw + 2 * border) * scale, CV_8UC1, cv::Scalar(255));
    for (int y = 0; y < mh; ++y)
    {
        for (int x = 0; x < mw; ++x)
        {
            if (rows[y][x] != '#')
                continue;
            cv::rectangle(out, cv::Rect((x + border) * scale, (y + border) * scale, scale, scale),
                          cv::Scalar(0), cv::FILLED);
        }
    }
    return out;
}

int run_decode(const cv::Mat &gray, const DecodeOptions &opts,
               std::vector<DecodeResult> *out, std::string *err)
{
    return decode_gray(gray.data, gray.cols, gray.rows, static_cast<int32_t>(gray.step),
                       opts, out, err);
}

void center_of(const DecodeResult &r, double *cx, double *cy)
{
    *cx = 0.0;
    *cy = 0.0;
    for (int i = 0; i < 4; ++i)
    {
        *cx += r.quad[i].x;
        *cy += r.quad[i].y;
    }
    *cx *= 0.25;
    *cy *= 0.25;
}

bool starts_with(const std::string &s, const char *prefix)
{
    const std::string p(prefix);
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

} // namespace

int main()
{
    std::cout << std::unitbuf;
    std::vector<DecodeResult> res;
    std::string err;
    DecodeOptions opts;

    std::cout << "[A2] QR default decode + metadata\n";
    {
        const std::string payload = "SHM-CODE2D-A2-HELLO-123";
        cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M);
        int rc = run_decode(qr, opts, &res, &err);
        check(rc == SHM_OK && err.empty(), "decode returns SHM_OK with empty error");
        check(res.size() == 1, "exactly one decoded result");
        if (!res.empty())
        {
            const DecodeResult &r = res[0];
            check(r.text == payload, "payload text matches");
            check(std::string(r.bytes.begin(), r.bytes.end()) == payload, "raw bytes match");
            check(r.format == CODE_FMT_QR, "format is QR");
            check(r.ec_level == "M", "QR EC level metadata is M");
            check(!r.version.empty(), "QR version metadata is non-empty");
            check(starts_with(r.symbology_identifier, "]Q"), "symbology identifier is ]Q...");
            check(!r.content_type.empty(), "content type metadata is populated");
            check(r.orientation == 0, "upright orientation is 0");
            check(!r.has_eci, "has_eci is false for plain ASCII QR");
            check(!r.is_mirrored, "is_mirrored is false");
            check(!r.is_inverted, "is_inverted is false for normal QR");
            check(!r.reader_init, "reader_init is false");
            check(r.sequence_index == -1 && r.sequence_size == -1, "no structured append sequence");
            double cx = 0.0, cy = 0.0;
            center_of(r, &cx, &cy);
            check(std::fabs(cx - qr.cols * 0.5) < 3.0 && std::fabs(cy - qr.rows * 0.5) < 3.0,
                  "quad center is near image center");
            bool corners_valid = true;
            for (int i = 0; i < 4; ++i)
            {
                if (r.quad[i].x < 0 || r.quad[i].y < 0 ||
                    r.quad[i].x >= qr.cols || r.quad[i].y >= qr.rows)
                    corners_valid = false;
            }
            check(corners_valid, "quad corners lie inside the image");
        }
    }

    std::cout << "[A2] QR version/ECC metadata (v3, H)\n";
    {
        const std::string payload = "V3-H-METADATA-CHECK";
        cv::Mat qr = make_qr(payload, 3, cv::QRCodeEncoder::CORRECT_LEVEL_H);
        int rc = run_decode(qr, opts, &res, &err);
        check(rc == SHM_OK && res.size() == 1, "v3-H QR decodes");
        if (!res.empty())
        {
            check(res[0].text == payload, "v3-H payload matches");
            check(res[0].version == "3", "version metadata is '3'");
            check(res[0].ec_level == "H", "EC level metadata is 'H'");
        }
    }

    std::cout << "[A2] DataMatrix decode + metadata\n";
    {
        const std::vector<std::string> dm_a = {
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
        const std::vector<std::string> dm_hello = {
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
        cv::Mat dm1 = make_matrix(dm_a);
        int rc = run_decode(dm1, opts, &res, &err);
        check(rc == SHM_OK && res.size() == 1, "10x10 DataMatrix decodes");
        if (!res.empty())
        {
            const DecodeResult &r = res[0];
            check(r.text == "A", "DataMatrix 10x10 payload is A");
            check(r.format == CODE_FMT_DATAMATRIX, "format is DataMatrix");
            check(r.version == "1", "10x10 DataMatrix version metadata is '1'");
            check(r.ec_level.empty(), "DataMatrix EC level is empty/not applicable");
            check(starts_with(r.symbology_identifier, "]d"), "DM symbology identifier is ]d...");
            double cx = 0.0, cy = 0.0;
            center_of(r, &cx, &cy);
            check(std::fabs(cx - dm1.cols * 0.5) < 3.0 && std::fabs(cy - dm1.rows * 0.5) < 3.0,
                  "DM quad center is near image center");
        }
        cv::Mat dm2 = make_matrix(dm_hello);
        rc = run_decode(dm2, opts, &res, &err);
        check(rc == SHM_OK && res.size() == 1 && res[0].text == "HELLO-123",
              "14x14 DataMatrix decodes HELLO-123");
        if (!res.empty())
            check(res[0].version == "3", "14x14 DataMatrix version metadata is '3'");
    }

    std::cout << "[A2] format filter\n";
    {
        cv::Mat qr = make_qr("FORMAT-FILTER", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L);
        DecodeOptions dm_only = opts;
        dm_only.format_mask = CODE_FMT_MASK_DATAMATRIX;
        int rc = run_decode(qr, dm_only, &res, &err);
        check(rc == SHM_OK && res.empty(), "QR image ignored when only DataMatrix enabled");

        const std::vector<std::string> dm_a = {
            "#.#.#.#.#.", "##.##...##", "#...##.#..", "#..##.#.##", "#..#.#....",
            "#..#..#.##", "##.#..##..", "##..####.#", "##....#...", "##########",
        };
        cv::Mat dm = make_matrix(dm_a);
        DecodeOptions qr_only = opts;
        qr_only.format_mask = CODE_FMT_MASK_QR;
        rc = run_decode(dm, qr_only, &res, &err);
        check(rc == SHM_OK && res.empty(), "DataMatrix image ignored when only QR enabled");
    }

    std::cout << "[A2] no-code / blank input\n";
    {
        cv::Mat blank(128, 128, CV_8UC1, cv::Scalar(255));
        err = "stale";
        res.push_back(DecodeResult{});
        int rc = run_decode(blank, opts, &res, &err);
        check(rc == SHM_OK && res.empty() && err.empty(), "blank image: SHM_OK, zero results, error cleared");
    }

    std::cout << "[A2] ROI crop + coordinate translation\n";
    {
        const std::string payload = "ROI-TRANSLATION-TEST";
        cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M, 4);
        cv::Mat canvas(240, 320, CV_8UC1, cv::Scalar(255));
        const int ox = 110, oy = 60;
        qr.copyTo(canvas(cv::Rect(ox, oy, qr.cols, qr.rows)));

        int rc = run_decode(canvas, opts, &res, &err);
        check(rc == SHM_OK && res.size() == 1 && res[0].text == payload, "full canvas decode");
        DecodeResult full = res.empty() ? DecodeResult{} : res[0];

        DecodeOptions roi = opts;
        roi.roi_x = 100;
        roi.roi_y = 50;
        roi.roi_width = 150;
        roi.roi_height = 150;
        rc = run_decode(canvas, roi, &res, &err);
        check(rc == SHM_OK && res.size() == 1 && res[0].text == payload, "ROI decode");
        if (!res.empty() && full.format == CODE_FMT_QR)
        {
            double fx = 0.0, fy = 0.0, rx = 0.0, ry = 0.0;
            center_of(full, &fx, &fy);
            center_of(res[0], &rx, &ry);
            check(std::fabs(fx - rx) < 2.0 && std::fabs(fy - ry) < 2.0,
                  "ROI quad translated to source coordinates");
            check(rx > 100 && rx < 250 && ry > 50 && ry < 200, "ROI quad lies in ROI region");
        }

        DecodeOptions empty_roi = opts;
        empty_roi.roi_x = 0;
        empty_roi.roi_y = 0;
        empty_roi.roi_width = 80;
        empty_roi.roi_height = 80;
        rc = run_decode(canvas, empty_roi, &res, &err);
        check(rc == SHM_OK && res.empty(), "ROI not containing code yields zero results");
    }

    std::cout << "[A2] rotation + inversion flags\n";
    {
        const std::string payload = "ROTATED-QR-90";
        cv::Mat qr = make_qr(payload, 0, cv::QRCodeEncoder::CORRECT_LEVEL_M);
        cv::Mat rot;
        cv::rotate(qr, rot, cv::ROTATE_90_CLOCKWISE);
        int rc = run_decode(rot, opts, &res, &err);
        check(rc == SHM_OK && res.size() == 1 && res[0].text == payload, "90-degree rotated QR decodes");
        if (!res.empty())
            check(std::abs(res[0].orientation) == 90, "orientation metadata reports 90 degrees");

        cv::Mat inv;
        cv::bitwise_not(qr, inv);
        rc = run_decode(inv, opts, &res, &err);
        check(rc == SHM_OK && res.size() == 1 && res[0].text == payload, "inverted QR decodes with try_invert");
        if (!res.empty())
            check(res[0].is_inverted, "is_inverted metadata is true for inverted image");

        DecodeOptions no_invert = opts;
        no_invert.try_invert = false;
        rc = run_decode(inv, no_invert, &res, &err);
        check(rc == SHM_OK && res.empty(), "inverted QR ignored when try_invert=false");
    }

    std::cout << "[A2] max_symbols / two symbols\n";
    {
        cv::Mat qr1 = make_qr("LEFT-CODE", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 4);
        cv::Mat qr2 = make_qr("RIGHT-CODE", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L, 4);
        cv::Mat canvas(220, 330, CV_8UC1, cv::Scalar(255));
        qr1.copyTo(canvas(cv::Rect(16, 40, qr1.cols, qr1.rows)));
        qr2.copyTo(canvas(cv::Rect(176, 40, qr2.cols, qr2.rows)));

        DecodeOptions two = opts;
        two.max_symbols = 2;
        int rc = run_decode(canvas, two, &res, &err);
        check(rc == SHM_OK && res.size() == 2, "two QR codes decoded with max_symbols=2");
        if (res.size() == 2)
        {
            const bool left = res[0].text == "LEFT-CODE" || res[1].text == "LEFT-CODE";
            const bool right = res[0].text == "RIGHT-CODE" || res[1].text == "RIGHT-CODE";
            check(left && right, "both payloads present");
        }
        rc = run_decode(canvas, opts, &res, &err); /* max_symbols default 1 */
        check(rc == SHM_OK && res.size() == 1, "max_symbols default limits to one result");
    }

    std::cout << "[A2] option validation / exception-isolated error path\n";
    {
        cv::Mat qr = make_qr("VALID-ARG-TESTS", 0, cv::QRCodeEncoder::CORRECT_LEVEL_L);

        auto expect_invalid = [&](const char *name, int rc, const std::string &e) {
            check(rc == SHM_ERR_INVALID_ARG && !e.empty(), std::string(name) + " -> SHM_ERR_INVALID_ARG + message");
        };

        res.assign(1, DecodeResult{});
        err.clear();
        check(decode_gray(nullptr, 100, 100, 100, opts, &res, &err) == SHM_ERR_INVALID_ARG &&
                  res.empty() && !err.empty(),
              "null gray pointer rejected and output cleared");
        check(decode_gray(qr.data, qr.cols, qr.rows, static_cast<int32_t>(qr.step), opts, nullptr, &err) ==
                  SHM_ERR_INVALID_ARG,
              "null output vector rejected");

        err.clear();
        expect_invalid("width=0", decode_gray(qr.data, 0, qr.rows, 0, opts, &res, &err), err);
        expect_invalid("height<0", decode_gray(qr.data, qr.cols, -1, 0, opts, &res, &err), err);
        expect_invalid("width>65535", decode_gray(qr.data, 70000, qr.rows, 70000, opts, &res, &err), err);
        expect_invalid("step<width", decode_gray(qr.data, qr.cols, qr.rows, qr.cols - 1, opts, &res, &err), err);

        DecodeOptions bad = opts;
        bad.max_symbols = 0;
        expect_invalid("max_symbols=0", decode_gray(qr.data, qr.cols, qr.rows, 0, bad, &res, &err), err);
        bad.max_symbols = 256;
        expect_invalid("max_symbols=256", decode_gray(qr.data, qr.cols, qr.rows, 0, bad, &res, &err), err);

        bad = opts;
        bad.format_mask = 0;
        expect_invalid("format_mask=0", decode_gray(qr.data, qr.cols, qr.rows, 0, bad, &res, &err), err);
        bad.format_mask = CODE_FMT_MASK_ALL | (1u << 31);
        expect_invalid("format_mask unknown bits", decode_gray(qr.data, qr.cols, qr.rows, 0, bad, &res, &err), err);

        bad = opts;
        bad.roi_x = -1;
        bad.roi_y = 0;
        bad.roi_width = 10;
        bad.roi_height = 10;
        expect_invalid("ROI negative origin", decode_gray(qr.data, qr.cols, qr.rows, 0, bad, &res, &err), err);
        bad.roi_x = 0;
        bad.roi_width = qr.cols + 1;
        expect_invalid("ROI exceeds image", decode_gray(qr.data, qr.cols, qr.rows, 0, bad, &res, &err), err);
        bad.roi_width = 10;
        bad.roi_height = 0;
        expect_invalid("partial ROI with zero height", decode_gray(qr.data, qr.cols, qr.rows, 0, bad, &res, &err), err);

        /* step = 0 means tightly packed and is accepted. */
        err = "stale";
        check(decode_gray(qr.data, qr.cols, qr.rows, 0, opts, &res, &err) == SHM_OK &&
                  res.size() == 1 && res[0].text == "VALID-ARG-TESTS" && err.empty(),
              "step=0 tightly-packed decode succeeds");
    }

    std::cout << "A2 probe: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
