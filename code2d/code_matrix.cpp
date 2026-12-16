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
#include "code_synth.h"

#include <opencv2/core.hpp>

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
using shm_code2d_synth::apply_condition;
using shm_code2d_synth::build_variants;
using shm_code2d_synth::Condition;
using shm_code2d_synth::kConditionCount;
using shm_code2d_synth::kConditions;
using shm_code2d_synth::Variant;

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
        std::snprintf(hdr, sizeof(hdr),
                      "matrix_row variant='%s' read=%d/%d results=%s latency_ms=%s",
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
    const double overall_rate =
        total > 0 ? 100.0 * static_cast<double>(total_read) / static_cast<double>(total) : 0.0;
    const bool ok = clean_failures == 0 && api_errors == 0;
    std::snprintf(hdr, sizeof(hdr),
                  "overall total=%d read=%d rate=%.1f clean_failures=%d api_errors=%d status=%s",
                  total, total_read, overall_rate, clean_failures, api_errors, ok ? "PASS" : "FAIL");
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
