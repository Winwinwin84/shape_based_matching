/*
 * code2d/code_matrix.cpp — Track A phase A5: synthetic QR / DataMatrix stress
 * matrix generator + baseline recorder.
 *
 * Builds deterministic synthetic symbols (QR versions/ECC via OpenCV, square
 * DataMatrix ECC200 fixtures generated from the pinned zxing-cpp writer) and
 * runs them through the public shm_code_decode API under a fixed set of
 * degradation conditions.  It records a pass/fail matrix and per-case latency
 * so the classical baseline can be compared against later AI stages.
 *
 * Exit code: 0 when every clean symbol decodes and no API errors occur;
 * degraded-condition misses are recorded, not treated as harness failure.
 */
#include "shm_api.h"
#include "code_matrix_dm_data.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

namespace
{
using namespace std::chrono;

double now_ms()
{
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::string utc_timestamp()
{
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_s(&tm, &t);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", tm.tm_year + 1900,
                  tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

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

void add_noise(cv::Mat &img, double sigma, uint64 seed)
{
    cv::Mat f;
    img.convertTo(f, CV_32F);
    cv::Mat noise(img.size(), CV_32F);
    cv::RNG rng(seed);
    rng.fill(noise, cv::RNG::NORMAL, 0.0, sigma);
    f += noise;
    f.convertTo(img, CV_8U);
}

enum ConditionKind
{
    COND_CLEAN,
    COND_ROTATE,
    COND_PERSPECTIVE,
    COND_BLUR,
    COND_NOISE,
    COND_LOW_CONTRAST,
    COND_BLUR_NOISE
};

struct Condition
{
    const char *name;
    ConditionKind kind;
    double p1;
};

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
constexpr int kConditionCount = static_cast<int>(sizeof(kConditions) / sizeof(kConditions[0]));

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
        add_noise(img, cond.p1, 0xA5A50000ull + static_cast<uint64_t>(variant_idx * 1009 +
                                                                      cond_idx * 17));
        break;
    case COND_LOW_CONTRAST:
        cv::convertScaleAbs(img, img, 0.35, 150.0);
        break;
    case COND_BLUR_NOISE:
        cv::GaussianBlur(img, img, cv::Size(3, 3), 0.0);
        add_noise(img, cond.p1, 0xB0B00000ull + static_cast<uint64_t>(variant_idx * 1009 +
                                                                      cond_idx * 17));
        break;
    }
    return img;
}

struct Variant
{
    std::string name;
    std::string payload;
    cv::Mat base;
};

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

struct CaseResult
{
    bool read = false;
    double median_ms = 0.0;
    int api_errors = 0;
};

CaseResult run_case(ShmHandle h, const cv::Mat &img, const std::string &payload, int repeats)
{
    CaseResult r;
    std::vector<double> lat;
    lat.reserve(static_cast<size_t>(repeats));
    int reads = 0;
    char text[SHM_TEXT_STRIDE];
    double qx[4] = {};
    double qy[4] = {};
    ShmCodeInfo info{};
    for (int i = 0; i < repeats; ++i)
    {
        int32_t count = -1;
        std::memset(text, 0, sizeof(text));
        const double t0 = now_ms();
        const int rc = shm_code_decode(h, img.data, img.cols, img.rows,
                                       static_cast<int32_t>(img.step), 0, 0, 0, 0, 0, 1, text, qx,
                                       qy, &info, &count);
        const double t1 = now_ms();
        lat.push_back(t1 - t0);
        if (rc != SHM_OK)
        {
            ++r.api_errors;
            continue;
        }
        if (count == 1 && std::strcmp(text, payload.c_str()) == 0)
            ++reads;
    }
    std::sort(lat.begin(), lat.end());
    r.median_ms = lat.empty() ? 0.0 : lat[lat.size() / 2];
    r.read = repeats > 0 && reads == repeats;
    return r;
}

struct Options
{
    std::string log_path;
    int repeats = 3;
};

bool parse_args(int argc, char **argv, Options &o, bool &help)
{
    help = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h")
        {
            help = true;
            return true;
        }
        if (a == "--log")
        {
            if (i + 1 >= argc)
            {
                std::printf("error: --log requires a value\n");
                return false;
            }
            o.log_path = argv[++i];
        }
        else if (a == "--repeats")
        {
            if (i + 1 >= argc)
            {
                std::printf("error: --repeats requires a value\n");
                return false;
            }
            o.repeats = std::atoi(argv[++i]);
        }
        else
        {
            std::printf("error: unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    if (o.repeats < 1 || o.repeats > 100)
    {
        std::printf("error: --repeats must be 1..100\n");
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    Options opt;
    bool help = false;
    if (!parse_args(argc, argv, opt, help))
    {
        std::printf("usage: shm_code_matrix [--log PATH] [--repeats N]\n");
        return 2;
    }
    if (help)
    {
        std::printf("usage: shm_code_matrix [--log PATH] [--repeats N]\n");
        return 0;
    }

    std::vector<std::string> lines;
    auto emit = [&](const std::string &s) {
        lines.push_back(s);
        std::printf("%s\n", s.c_str());
    };

    ShmHandle h = shm_create();
    if (!h)
    {
        std::printf("stage=matrix status=fail error='shm_create failed'\n");
        return 1;
    }

    const std::vector<Variant> variants = build_variants();
    if (variants.empty())
    {
        emit("stage=matrix status=fail error='no variants built'");
        shm_destroy(h);
        return 1;
    }

    /* Warm up the decoder once before timing the matrix. */
    {
        char text[SHM_TEXT_STRIDE] = {};
        double qx[4] = {};
        double qy[4] = {};
        ShmCodeInfo info{};
        int32_t count = 0;
        const cv::Mat warm = apply_condition(variants[0].base, kConditions[0], 0, 0);
        (void)shm_code_decode(h, warm.data, warm.cols, warm.rows, static_cast<int32_t>(warm.step),
                              0, 0, 0, 0, 0, 1, text, qx, qy, &info, &count);
    }

    emit("# shm_code_matrix A5 synthetic stress matrix");
    emit("timestamp=" + utc_timestamp());
    std::string cond_order = "condition_order=";
    for (int c = 0; c < kConditionCount; ++c)
    {
        if (c)
            cond_order += " ";
        cond_order += kConditions[c].name;
    }
    emit(cond_order);
    char hdr[512];
    std::snprintf(hdr, sizeof(hdr), "args=variants=%d conditions=%d repeats=%d",
                  static_cast<int>(variants.size()), kConditionCount, opt.repeats);
    emit(hdr);

    std::vector<int> cond_total(kConditionCount, 0);
    std::vector<int> cond_read(kConditionCount, 0);
    int total = 0;
    int total_read = 0;
    int api_errors = 0;
    int clean_failures = 0;

    for (size_t vi = 0; vi < variants.size(); ++vi)
    {
        const Variant &var = variants[vi];
        std::string results;
        std::string latencies;
        int variant_read = 0;
        for (int ci = 0; ci < kConditionCount; ++ci)
        {
            const cv::Mat img = apply_condition(var.base, kConditions[ci], static_cast<int>(vi), ci);
            const CaseResult r = run_case(h, img, var.payload, opt.repeats);
            results += r.read ? "1" : "0";
            char buf[32];
            std::snprintf(buf, sizeof(buf), " %.3f", r.median_ms);
            latencies += buf;
            if (r.read)
            {
                ++variant_read;
                ++cond_read[ci];
                ++total_read;
            }
            ++cond_total[ci];
            ++total;
            api_errors += r.api_errors;
            if (ci == 0 && !r.read)
                ++clean_failures;
        }
        std::snprintf(hdr, sizeof(hdr), "matrix_row variant='%s' read=%d/%d results=%s latency_ms=%s",
                      var.name.c_str(), variant_read, kConditionCount, results.c_str(),
                      latencies.empty() ? "" : latencies.c_str() + 1);
        emit(hdr);
    }

    for (int ci = 0; ci < kConditionCount; ++ci)
    {
        const double rate = cond_total[ci] > 0
                                ? 100.0 * static_cast<double>(cond_read[ci]) /
                                      static_cast<double>(cond_total[ci])
                                : 0.0;
        std::snprintf(hdr, sizeof(hdr), "condition_summary condition=%s total=%d read=%d rate=%.1f",
                      kConditions[ci].name, cond_total[ci], cond_read[ci], rate);
        emit(hdr);
    }
    const double overall_rate = total > 0 ? 100.0 * static_cast<double>(total_read) /
                                                static_cast<double>(total)
                                          : 0.0;
    const bool ok = clean_failures == 0 && api_errors == 0;
    std::snprintf(hdr, sizeof(hdr),
                  "overall total=%d read=%d rate=%.1f clean_failures=%d api_errors=%d status=%s",
                  total, total_read, overall_rate, clean_failures, api_errors,
                  ok ? "PASS" : "FAIL");
    emit(hdr);

    shm_destroy(h);

    if (!opt.log_path.empty())
    {
        FILE *f = std::fopen(opt.log_path.c_str(), "wb");
        if (!f)
        {
            std::printf("error: cannot write log file: %s\n", opt.log_path.c_str());
            return 1;
        }
        for (const std::string &l : lines)
        {
            std::fputs(l.c_str(), f);
            std::fputc('\n', f);
        }
        std::fclose(f);
    }

    return ok ? 0 : 1;
}
