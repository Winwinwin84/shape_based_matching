/*
 * code2d/code_synth.cpp — shared deterministic synthetic symbol/condition
 * generator (A5/A6).
 */
#include "code_synth.h"
#include "code_matrix_dm_data.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace shm_code2d_synth
{
namespace
{

cv::Mat make_qr(const std::string &text, int version, int correction_level, int scale = 6)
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
            cv::rectangle(out, cv::Rect(x * scale, y * scale, scale, scale), cv::Scalar(0),
                          cv::FILLED);
        }
    }
    return out;
}

cv::Mat make_matrix(const std::vector<std::string> &rows, int scale = 6, int border = 4)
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
            cv::rectangle(out, cv::Rect((x + border) * scale, (y + border) * scale, scale, scale),
                          cv::Scalar(0), cv::FILLED);
        }
    }
    return out;
}

cv::Mat pad_white(const cv::Mat &src, int margin)
{
    cv::Mat out(src.rows + 2 * margin, src.cols + 2 * margin, CV_8UC1, cv::Scalar(255));
    src.copyTo(out(cv::Rect(margin, margin, src.cols, src.rows)));
    return out;
}

cv::Mat rotate_expand(const cv::Mat &src, double angle)
{
    const double rad = angle * CV_PI / 180.0;
    const double abs_cos = std::fabs(std::cos(rad));
    const double abs_sin = std::fabs(std::sin(rad));
    cv::Point2f center(static_cast<float>(src.cols) / 2.0f, static_cast<float>(src.rows) / 2.0f);
    cv::Mat rot = cv::getRotationMatrix2D(center, angle, 1.0);
    const int new_w = static_cast<int>(std::ceil(src.cols * abs_cos + src.rows * abs_sin));
    const int new_h = static_cast<int>(std::ceil(src.cols * abs_sin + src.rows * abs_cos));
    rot.at<double>(0, 2) += new_w / 2.0 - center.x;
    rot.at<double>(1, 2) += new_h / 2.0 - center.y;
    cv::Mat dst;
    cv::warpAffine(src, dst, rot, cv::Size(new_w, new_h), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(255));
    return dst;
}

cv::Mat perspective_mild(const cv::Mat &src)
{
    const float w = static_cast<float>(src.cols);
    const float h = static_cast<float>(src.rows);
    cv::Point2f src_pts[4] = {{0, 0}, {w, 0}, {w, h}, {0, h}};
    cv::Point2f dst_pts[4] = {{0.08f * w, 0.06f * h},
                              {0.92f * w, 0.04f * h},
                              {0.96f * w, 0.94f * h},
                              {0.04f * w, 0.96f * h}};
    cv::Mat M = cv::getPerspectiveTransform(src_pts, dst_pts);
    cv::Mat dst;
    cv::warpPerspective(src, dst, M, cv::Size(src.cols, src.rows), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(255));
    return dst;
}

void add_noise(cv::Mat &img, double sigma, uint64_t seed)
{
    cv::Mat f;
    img.convertTo(f, CV_32F);
    cv::Mat noise(img.size(), CV_32F);
    cv::RNG rng(seed);
    rng.fill(noise, cv::RNG::NORMAL, 0.0, sigma);
    f += noise;
    f.convertTo(img, CV_8U);
}

} // namespace

const Condition kConditions[] = {
    {"clean", COND_CLEAN, 0.0},
    {"rotate_15", COND_ROTATE, 15.0},
    {"rotate_45", COND_ROTATE, 45.0},
    {"perspective", COND_PERSPECTIVE, 0.0},
    {"blur_3", COND_BLUR, 3.0},
    {"blur_5", COND_BLUR, 5.0},
    {"noise_sigma10", COND_NOISE, 10.0},
    {"low_contrast", COND_LOW_CONTRAST, 0.0},
    {"blur3_noise8", COND_BLUR_NOISE, 8.0},
};
const int kConditionCount = static_cast<int>(sizeof(kConditions) / sizeof(kConditions[0]));

std::vector<Variant> build_variants()
{
    std::vector<Variant> v;
    struct QrSpec
    {
        const char *name;
        const char *payload;
        int version;
        int ecl;
    };
    const QrSpec qr_specs[] = {
        {"QR v1-L", "QRV1L", 1, cv::QRCodeEncoder::CORRECT_LEVEL_L},
        {"QR v1-M", "QRV1M", 1, cv::QRCodeEncoder::CORRECT_LEVEL_M},
        {"QR v1-H", "QRV1H", 1, cv::QRCodeEncoder::CORRECT_LEVEL_H},
        {"QR v3-M", "QRV3M-1234567890", 3, cv::QRCodeEncoder::CORRECT_LEVEL_M},
        {"QR v5-Q", "QRV5Q-ABCDEFGHIJKLMNOP", 5, cv::QRCodeEncoder::CORRECT_LEVEL_Q},
        {"QR v7-H", "QRV7H-ABCDEFGHIJKLMNOPQRSTUVWX", 7, cv::QRCodeEncoder::CORRECT_LEVEL_H},
    };
    for (const auto &s : qr_specs)
    {
        Variant var;
        var.name = s.name;
        var.payload = s.payload;
        var.base = make_qr(s.payload, s.version, s.ecl, 6);
        v.push_back(var);
    }

    for (int i = 0; i < shm_code2d_matrix::kDmFixtureCount; ++i)
    {
        const shm_code2d_matrix::DmFixture &f = shm_code2d_matrix::kDmFixtures[i];
        std::vector<std::string> rows;
        rows.reserve(f.size);
        for (int r = 0; r < f.size; ++r)
            rows.push_back(f.rows[r]);
        Variant var;
        var.name = std::string("DM ") + std::to_string(f.size) + "x" + std::to_string(f.size);
        var.payload = f.payload;
        var.base = make_matrix(rows, 6, 4);
        v.push_back(var);
    }
    return v;
}

cv::Mat apply_condition(const cv::Mat &base, const Condition &cond, int variant_idx, int cond_idx)
{
    cv::Mat img = pad_white(base, 32);
    switch (cond.kind)
    {
    case COND_CLEAN:
        break;
    case COND_ROTATE:
        img = rotate_expand(img, cond.p1);
        break;
    case COND_PERSPECTIVE:
        img = perspective_mild(img);
        break;
    case COND_BLUR:
        cv::GaussianBlur(img, img, cv::Size(static_cast<int>(cond.p1), static_cast<int>(cond.p1)),
                         0.0);
        break;
    case COND_NOISE:
        add_noise(img, cond.p1,
                  0xA5A50000ull + static_cast<uint64_t>(variant_idx * 1009 + cond_idx * 17));
        break;
    case COND_LOW_CONTRAST:
        cv::convertScaleAbs(img, img, 0.35, 150.0);
        break;
    case COND_BLUR_NOISE:
        cv::GaussianBlur(img, img, cv::Size(3, 3), 0.0);
        add_noise(img, cond.p1,
                  0xB0B00000ull + static_cast<uint64_t>(variant_idx * 1009 + cond_idx * 17));
        break;
    }
    return img;
}

} // namespace shm_code2d_synth
