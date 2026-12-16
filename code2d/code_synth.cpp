/*
 * code2d/code_synth.cpp — shared deterministic synthetic symbol/condition
 * generator (A5 matrix, A6 baseline, A10 annotated dataset).
 *
 * The A5/A6 conditions and their image output are frozen: kConditions must not
 * change, because code2d/synthetic_matrix_baseline.txt and
 * code2d/classical_baseline.txt were recorded from it.  New degradations are
 * added to kA10Conditions instead.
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

/* White margin added around every symbol before degradation. */
const int kPad = 32;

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

cv::Mat rotation_matrix(const cv::Size &size, double angle)
{
    const double rad = angle * CV_PI / 180.0;
    const double abs_cos = std::fabs(std::cos(rad));
    const double abs_sin = std::fabs(std::sin(rad));
    cv::Point2f center(static_cast<float>(size.width) / 2.0f, static_cast<float>(size.height) / 2.0f);
    cv::Mat rot = cv::getRotationMatrix2D(center, angle, 1.0);
    const int new_w = static_cast<int>(std::ceil(size.width * abs_cos + size.height * abs_sin));
    const int new_h = static_cast<int>(std::ceil(size.width * abs_sin + size.height * abs_cos));
    rot.at<double>(0, 2) += new_w / 2.0 - center.x;
    rot.at<double>(1, 2) += new_h / 2.0 - center.y;
    return rot;
}

cv::Size rotated_size(const cv::Size &size, double angle)
{
    const double rad = angle * CV_PI / 180.0;
    const double abs_cos = std::fabs(std::cos(rad));
    const double abs_sin = std::fabs(std::sin(rad));
    return cv::Size(static_cast<int>(std::ceil(size.width * abs_cos + size.height * abs_sin)),
                    static_cast<int>(std::ceil(size.width * abs_sin + size.height * abs_cos)));
}

cv::Mat rotate_expand(const cv::Mat &src, double angle, cv::Mat *matrix_out)
{
    cv::Mat rot = rotation_matrix(src.size(), angle);
    const cv::Size dst_size = rotated_size(src.size(), angle);
    cv::Mat dst;
    cv::warpAffine(src, dst, rot, dst_size, cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(255));
    if (matrix_out)
        rot.copyTo(*matrix_out);
    return dst;
}

/* strength 0 reproduces the frozen A5 mild perspective exactly. */
cv::Mat perspective_matrix(const cv::Size &size, double strength)
{
    const float w = static_cast<float>(size.width);
    const float h = static_cast<float>(size.height);
    const float s = static_cast<float>(strength);
    cv::Point2f src_pts[4] = {{0, 0}, {w, 0}, {w, h}, {0, h}};
    cv::Point2f dst_pts[4];
    if (strength == 0.0)
    {
        dst_pts[0] = cv::Point2f(0.08f * w, 0.06f * h);
        dst_pts[1] = cv::Point2f(0.92f * w, 0.04f * h);
        dst_pts[2] = cv::Point2f(0.96f * w, 0.94f * h);
        dst_pts[3] = cv::Point2f(0.04f * w, 0.96f * h);
    }
    else
    {
        dst_pts[0] = cv::Point2f((0.08f + s * 0.5f) * w, (0.06f + s * 0.5f) * h);
        dst_pts[1] = cv::Point2f((0.92f - s * 0.4f) * w, (0.04f + s * 0.3f) * h);
        dst_pts[2] = cv::Point2f((0.96f - s * 0.3f) * w, (0.94f + s * 0.4f) * h);
        dst_pts[3] = cv::Point2f((0.04f + s * 0.2f) * w, (0.96f + s * 0.3f) * h);
    }
    return cv::getPerspectiveTransform(src_pts, dst_pts);
}

cv::Mat perspective_warp(const cv::Mat &src, double strength, cv::Mat *matrix_out)
{
    cv::Mat M = perspective_matrix(src.size(), strength);
    cv::Mat dst;
    cv::warpPerspective(src, dst, M, cv::Size(src.cols, src.rows), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(255));
    if (matrix_out)
        M.copyTo(*matrix_out);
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

void add_speckle(cv::Mat &img, double strength, uint64_t seed)
{
    /* Multiplicative laser speckle: correlated grain plus sparse hot pixels. */
    cv::Mat f;
    img.convertTo(f, CV_32F);
    cv::RNG rng(seed);
    const int gw = std::max(2, static_cast<int>(img.cols / 6));
    const int gh = std::max(2, static_cast<int>(img.rows / 6));
    cv::Mat grain(gh, gw, CV_32F);
    rng.fill(grain, cv::RNG::NORMAL, 1.0, strength);
    cv::resize(grain, grain, img.size(), 0, 0, cv::INTER_LINEAR);
    cv::multiply(f, grain, f);
    cv::Mat spikes = cv::Mat::zeros(img.size(), CV_32F);
    const int n_spikes = static_cast<int>(img.total() * 0.0004 * strength * 4.0);
    for (int i = 0; i < n_spikes; ++i)
    {
        const int x = static_cast<int>(rng.uniform(0, img.cols));
        const int y = static_cast<int>(rng.uniform(0, img.rows));
        spikes.at<float>(y, x) = 255.0f * (0.6f + static_cast<float>(rng.uniform(0.0, 0.4)));
    }
    cv::GaussianBlur(spikes, spikes, cv::Size(3, 3), 0.0);
    f += spikes;
    f.convertTo(img, CV_8U);
}

void add_glare(cv::Mat &img, double strength, uint64_t seed)
{
    /* Diagonal specular wash: an elliptical Gaussian added with saturation. */
    cv::RNG rng(seed);
    const double angle = rng.uniform(0.0, CV_PI);
    const double ca = std::cos(angle), sa = std::sin(angle);
    const float cx = static_cast<float>(img.cols) * static_cast<float>(rng.uniform(0.3, 0.7));
    const float cy = static_cast<float>(img.rows) * static_cast<float>(rng.uniform(0.3, 0.7));
    const float sigma = static_cast<float>(img.cols) * 0.16f;
    cv::Mat f;
    img.convertTo(f, CV_32F);
    cv::Mat blob(img.size(), CV_32F);
    for (int y = 0; y < img.rows; ++y)
    {
        float *row = blob.ptr<float>(y);
        for (int x = 0; x < img.cols; ++x)
        {
            const double dx = x - cx;
            const double dy = y - cy;
            const double u = dx * ca + dy * sa;
            const double v = (-dx * sa + dy * ca) * 3.0; /* elongated along u */
            row[x] = static_cast<float>(std::exp(-(u * u + v * v) / (2.0 * sigma * sigma)));
        }
    }
    f += blob * (255.0 * strength);
    f.convertTo(img, CV_8U);
}

void motion_blur(cv::Mat &img, int length, double angle_deg)
{
    const int k = std::max(3, length | 1);
    cv::Mat kern = cv::Mat::zeros(k, k, CV_32F);
    const double rad = angle_deg * CV_PI / 180.0;
    const double ca = std::cos(rad), sa = std::sin(rad);
    const double c = (k - 1) / 2.0;
    int drawn = 0;
    for (int t = -static_cast<int>(c); t <= static_cast<int>(c); ++t)
    {
        const int x = static_cast<int>(std::lround(c + t * ca));
        const int y = static_cast<int>(std::lround(c + t * sa));
        if (x < 0 || y < 0 || x >= k || y >= k)
            continue;
        kern.at<float>(y, x) = 1.0f;
        ++drawn;
    }
    if (drawn == 0)
        kern.at<float>(static_cast<int>(c), static_cast<int>(c)) = 1.0f;
    kern /= static_cast<float>(cv::sum(kern)[0]);
    cv::filter2D(img, img, -1, kern, cv::Point(-1, -1), 0, cv::BORDER_CONSTANT);
}

/* Dot-matrix marking: every module becomes a disc with bare substrate between
 * the dots, which is what a dot-peened / ink-jet printed code looks like. */
void dot_matrix(const cv::Mat &img, const cv::Rect &symbol, int modules, cv::Mat &out)
{
    out = cv::Mat(img.size(), CV_8UC1, cv::Scalar(255));
    if (modules <= 0 || symbol.width <= 0 || symbol.height <= 0)
        return;
    const double mw = static_cast<double>(symbol.width) / modules;
    const double mh = static_cast<double>(symbol.height) / modules;
    const double radius = 0.46 * std::min(mw, mh);
    for (int r = 0; r < modules; ++r)
    {
        for (int c = 0; c < modules; ++c)
        {
            const cv::Rect cell(symbol.x + static_cast<int>(c * mw),
                                symbol.y + static_cast<int>(r * mh),
                                std::max(1, static_cast<int>(mw)),
                                std::max(1, static_cast<int>(mh)));
            const cv::Scalar mean = cv::mean(img(cell));
            if (mean[0] >= 128.0)
                continue; /* light module: bare substrate */
            const cv::Point center(cell.x + cell.width / 2, cell.y + cell.height / 2);
            cv::circle(out, center, static_cast<int>(std::lround(radius)), cv::Scalar(0),
                       cv::FILLED);
        }
    }
}

/* Geometry that a degradation may need in order to keep quad ground truth. */
struct Geo
{
    cv::Rect symbol;
    int modules = 0;
};

void transform_quad(const cv::Mat &m33_or_23, Quad &q, bool perspective)
{
    for (int k = 0; k < 4; ++k)
    {
        const double x = q.x[k], y = q.y[k];
        if (perspective)
        {
            const double w = m33_or_23.at<double>(2, 0) * x + m33_or_23.at<double>(2, 1) * y +
                             m33_or_23.at<double>(2, 2);
            const double nx = m33_or_23.at<double>(0, 0) * x + m33_or_23.at<double>(0, 1) * y +
                              m33_or_23.at<double>(0, 2);
            const double ny = m33_or_23.at<double>(1, 0) * x + m33_or_23.at<double>(1, 1) * y +
                              m33_or_23.at<double>(1, 2);
            q.x[k] = static_cast<float>(nx / w);
            q.y[k] = static_cast<float>(ny / w);
        }
        else
        {
            const double nx = m33_or_23.at<double>(0, 0) * x + m33_or_23.at<double>(0, 1) * y +
                              m33_or_23.at<double>(0, 2);
            const double ny = m33_or_23.at<double>(1, 0) * x + m33_or_23.at<double>(1, 1) * y +
                              m33_or_23.at<double>(1, 2);
            q.x[k] = static_cast<float>(nx);
            q.y[k] = static_cast<float>(ny);
        }
    }
}

/* Applies one condition to a padded image.  `geo` (optional) enables the
 * degradations that need the module grid; `q` (optional) is updated in place so
 * it stays the symbol polygon in the output image's coordinates. */
void degrade(cv::Mat &img, Quad *q, const Geo *geo, const Condition &cond, int variant_idx,
             int cond_idx)
{
    const uint64_t seed = 0xA5A50000ull + static_cast<uint64_t>(variant_idx * 1009 + cond_idx * 17);
    switch (cond.kind)
    {
    case COND_CLEAN:
        break;
    case COND_ROTATE:
    {
        cv::Mat m;
        img = rotate_expand(img, cond.p1, &m);
        if (q)
            transform_quad(m, *q, false);
        break;
    }
    case COND_PERSPECTIVE:
    case COND_PERSPECTIVE_STRONG:
    {
        const double strength = cond.kind == COND_PERSPECTIVE ? 0.0 : cond.p1;
        cv::Mat m;
        img = perspective_warp(img, strength, &m);
        if (q)
            transform_quad(m, *q, true);
        break;
    }
    case COND_BLUR:
        cv::GaussianBlur(img, img, cv::Size(static_cast<int>(cond.p1), static_cast<int>(cond.p1)),
                         0.0);
        break;
    case COND_NOISE:
        add_noise(img, cond.p1, seed);
        break;
    case COND_LOW_CONTRAST:
        cv::convertScaleAbs(img, img, 0.35, 150.0);
        break;
    case COND_BLUR_NOISE:
        cv::GaussianBlur(img, img, cv::Size(3, 3), 0.0);
        add_noise(img, cond.p1, 0xB0B00000ull + static_cast<uint64_t>(variant_idx * 1009 +
                                                                      cond_idx * 17));
        break;
    case COND_MOTION_BLUR:
        motion_blur(img, static_cast<int>(cond.p1), 30.0);
        break;
    case COND_DEFOCUS:
        cv::GaussianBlur(img, img, cv::Size(static_cast<int>(cond.p1), static_cast<int>(cond.p1)),
                         0.0);
        break;
    case COND_SPECKLE:
        add_speckle(img, cond.p1, 0xC1E00000ull + static_cast<uint64_t>(variant_idx * 1009 +
                                                                       cond_idx * 17));
        break;
    case COND_GLARE:
        add_glare(img, cond.p1, 0x611A0000ull + static_cast<uint64_t>(variant_idx * 1009 +
                                                                     cond_idx * 17));
        break;
    case COND_DOT_MATRIX:
        if (geo)
        {
            cv::Mat dots;
            dot_matrix(img, geo->symbol, geo->modules, dots);
            img = dots;
        }
        break;
    case COND_LOW_RES:
    {
        const int f = std::max(2, static_cast<int>(cond.p1));
        cv::Mat small;
        cv::resize(img, small, cv::Size(std::max(1, img.cols / f), std::max(1, img.rows / f)), 0, 0,
                   cv::INTER_AREA);
        cv::resize(small, img, img.size(), 0, 0, cv::INTER_NEAREST);
        break;
    }
    case COND_PRINT_BLEED:
    {
        cv::Mat kern = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::morphologyEx(img, img, cv::MORPH_DILATE, kern, cv::Point(-1, -1), 1);
        cv::GaussianBlur(img, img, cv::Size(3, 3), 0.8);
        break;
    }
    case COND_SPECKLE_GLARE:
        add_speckle(img, cond.p1, 0xC1E00000ull + static_cast<uint64_t>(variant_idx * 1009 +
                                                                       cond_idx * 17));
        add_glare(img, 0.85, 0x611A0000ull + static_cast<uint64_t>(variant_idx * 1009 +
                                                                   cond_idx * 17));
        break;
    }
}

cv::Rect dark_bbox(const cv::Mat &img)
{
    cv::Mat bw;
    cv::threshold(img, bw, 127, 255, cv::THRESH_BINARY_INV);
    if (cv::countNonZero(bw) == 0)
        return cv::Rect();
    return cv::boundingRect(bw);
}

Quad quad_from_rect(const cv::Rect &r)
{
    Quad q;
    q.x[0] = static_cast<float>(r.x);
    q.y[0] = static_cast<float>(r.y);
    q.x[1] = static_cast<float>(r.x + r.width);
    q.y[1] = static_cast<float>(r.y);
    q.x[2] = static_cast<float>(r.x + r.width);
    q.y[2] = static_cast<float>(r.y + r.height);
    q.x[3] = static_cast<float>(r.x);
    q.y[3] = static_cast<float>(r.y + r.height);
    return q;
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

/* A10 hard set: the failure modes the classical decoder is expected to lose on. */
const Condition kA10Conditions[] = {
    {"clean", COND_CLEAN, 0.0},
    {"speckle", COND_SPECKLE, 0.35},
    {"glare", COND_GLARE, 0.85},
    {"dot_matrix", COND_DOT_MATRIX, 0.0},
    {"low_res_x3", COND_LOW_RES, 3.0},
    {"defocus_7", COND_DEFOCUS, 7.0},
    {"motion_blur_9", COND_MOTION_BLUR, 9.0},
    {"perspective_strong", COND_PERSPECTIVE_STRONG, 0.16},
    {"print_bleed", COND_PRINT_BLEED, 0.0},
    {"speckle_glare", COND_SPECKLE_GLARE, 0.25},
};
const int kA10ConditionCount =
    static_cast<int>(sizeof(kA10Conditions) / sizeof(kA10Conditions[0]));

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
        var.modules = 21 + 4 * (s.version - 1);
        var.symbol = dark_bbox(var.base);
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
        var.modules = f.size;
        var.symbol = dark_bbox(var.base);
        v.push_back(var);
    }
    return v;
}

cv::Mat apply_condition(const cv::Mat &base, const Condition &cond, int variant_idx, int cond_idx)
{
    cv::Mat img = pad_white(base, kPad);
    degrade(img, nullptr, nullptr, cond, variant_idx, cond_idx);
    return img;
}

Frame render_frame(const Variant &variant, const Condition &cond, int variant_idx, int cond_idx)
{
    Frame f;
    f.img = pad_white(variant.base, kPad);
    f.quad = quad_from_rect(variant.symbol + cv::Point(kPad, kPad));
    Geo geo;
    geo.symbol = variant.symbol + cv::Point(kPad, kPad);
    geo.modules = variant.modules;
    degrade(f.img, &f.quad, &geo, cond, variant_idx, cond_idx);
    return f;
}

} // namespace shm_code2d_synth
