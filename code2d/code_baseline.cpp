/*
 * code2d/code_baseline.cpp — Track A phase A6: classical decode baseline runner.
 *
 * Runs shm_code_decode over a labelled sample set and writes a per-condition
 * read-rate + latency table.  Two modes:
 *
 *   --samples PATH   PATH is a tab-separated manifest:
 *                      image_path<TAB>expected_payload<TAB>condition
 *                    Lines starting with '#' are ignored.  Relative image
 *                    paths are resolved against the manifest directory.
 *
 *   --synthetic      Runs the deterministic A5 synthetic symbol/condition set
 *                    as a provisional frozen baseline when no user sample
 *                    images are available.  This is NOT a substitute for the
 *                    real failing-sample run; it is a reproducible reference.
 *
 *   --verify-bench   A7: runs shm_code_verify (expected = exact payload) over
 *                    the same synthetic set and reports Pass/Fail/Reject
 *                    counts and latency next to shm_code_decode latency on the
 *                    identical frames.
 *
 * Exit code: 0 when the run completed without API/IO errors (and, in synthetic
 * mode, every clean symbol decoded).  Read-rate misses are recorded, not
 * treated as harness failure.  In --verify-bench mode 0 additionally requires
 * that every frame the decoder reads verifies PASS and every unreadable frame
 * REJECTs (verify and decode must agree).
 */
#include "shm_api.h"
#include "code_synth.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace
{
using namespace std::chrono;
using shm_code2d_synth::apply_condition;
using shm_code2d_synth::build_variants;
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

double percentile(std::vector<double> sorted, double p)
{
    if (sorted.empty())
        return 0.0;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.size() == 1)
        return sorted[0];
    const double pos = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

double mean_of(const std::vector<double> &v)
{
    if (v.empty())
        return 0.0;
    double s = 0.0;
    for (double x : v)
        s += x;
    return s / static_cast<double>(v.size());
}

struct CaseResult
{
    bool read = false;
    double median_ms = 0.0;
    int api_errors = 0;
};

CaseResult run_decode(ShmHandle h, const cv::Mat &img, const std::string &payload, int repeats)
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

struct CondStats
{
    int total = 0;
    int read = 0;
    std::vector<double> latencies;
};

struct Options
{
    bool synthetic = false;
    bool verify_bench = false;
    std::string samples_path;
    std::string log_path;
    int repeats = 0;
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
        if (a == "--verify-bench")
        {
            o.verify_bench = true;
        }
        else if (a == "--synthetic")
        {
            o.synthetic = true;
        }
        else if (a == "--samples")
        {
            if (i + 1 >= argc)
            {
                std::printf("error: --samples requires a value\n");
                return false;
            }
            o.samples_path = argv[++i];
        }
        else if (a == "--log")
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
    const int modes = (o.synthetic ? 1 : 0) + (!o.samples_path.empty() ? 1 : 0) +
                      (o.verify_bench ? 1 : 0);
    if (modes != 1)
    {
        std::printf("error: choose exactly one of --synthetic, --samples PATH or --verify-bench\n");
        return false;
    }
    if (o.repeats == 0)
        o.repeats = (o.synthetic || o.verify_bench) ? 5 : 3;
    if (o.repeats < 1 || o.repeats > 100)
    {
        std::printf("error: --repeats must be 1..100\n");
        return false;
    }
    return true;
}

std::string trim_cr(const std::string &s)
{
    if (!s.empty() && s.back() == '\r')
        return s.substr(0, s.size() - 1);
    return s;
}

std::vector<std::string> split_tab(const std::string &line)
{
    std::vector<std::string> out;
    size_t start = 0;
    while (true)
    {
        const size_t tab = line.find('\t', start);
        if (tab == std::string::npos)
        {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, tab - start));
        start = tab + 1;
    }
    return out;
}

} // namespace

int main(int argc, char **argv)
{
    Options opt;
    bool help = false;
    if (!parse_args(argc, argv, opt, help))
    {
        std::printf(
            "usage: shm_code_baseline (--synthetic | --samples manifest.tsv | --verify-bench) [--log PATH] [--repeats N]\n");
        return 2;
    }
    if (help)
    {
        std::printf(
            "usage: shm_code_baseline (--synthetic | --samples manifest.tsv | --verify-bench) [--log PATH] [--repeats N]\n");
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
        std::printf("stage=baseline status=fail error='shm_create failed'\n");
        return 1;
    }

    if (opt.verify_bench)
    {
        /* A7: shm_code_verify throughput/verdict check on the deterministic
         * synthetic set, compared against shm_code_decode on the same frames. */
        const std::vector<Variant> variants = build_variants();
        int total = 0;
        int pass = 0;
        int fail_state = 0;
        int reject = 0;
        int decode_read = 0;
        int api_errors = 0;
        std::vector<double> verify_lat;
        std::vector<double> decode_lat;
        char hdr[512];

        for (size_t vi = 0; vi < variants.size(); ++vi)
        {
            const Variant &var = variants[vi];
            for (int ci = 0; ci < kConditionCount; ++ci)
            {
                const cv::Mat img =
                    apply_condition(var.base, kConditions[ci], static_cast<int>(vi), ci);
                const CaseResult d = run_decode(h, img, var.payload, opt.repeats);
                api_errors += d.api_errors;
                decode_lat.push_back(d.median_ms);
                if (d.read)
                    ++decode_read;

                int32_t last_state = -1;
                std::vector<double> lat;
                lat.reserve(static_cast<size_t>(opt.repeats));
                for (int r = 0; r < opt.repeats; ++r)
                {
                    ShmVerifyResult v{};
                    const double t0 = now_ms();
                    const int rc = shm_code_verify(h, img.data, img.cols, img.rows,
                                                   static_cast<int32_t>(img.step), 0, 0, 0, 0, 0, 1,
                                                   var.payload.c_str(), &v);
                    const double t1 = now_ms();
                    lat.push_back(t1 - t0);
                    if (rc != SHM_OK)
                    {
                        ++api_errors;
                        continue;
                    }
                    last_state = v.state;
                }
                std::sort(lat.begin(), lat.end());
                verify_lat.push_back(lat.empty() ? 0.0 : lat[lat.size() / 2]);
                ++total;
                if (last_state == SHM_VERIFY_PASS)
                    ++pass;
                else if (last_state == SHM_VERIFY_FAIL)
                    ++fail_state;
                else
                    ++reject;
            }
        }

        emit("# shm_code_baseline A7 verify benchmark");
        emit("mode=verify_bench");
        emit("source=synthetic:" + std::to_string(variants.size()) + " variants x " +
             std::to_string(kConditionCount) + " conditions");
        emit("timestamp=" + utc_timestamp());
        std::snprintf(hdr, sizeof(hdr), "repeats=%d", opt.repeats);
        emit(hdr);
        const double v_p50 = percentile(verify_lat, 50.0);
        const double d_p50 = percentile(decode_lat, 50.0);
        std::snprintf(hdr, sizeof(hdr),
                      "verify total=%d pass=%d fail=%d reject=%d p50_ms=%.3f mean_ms=%.3f", total,
                      pass, fail_state, reject, v_p50, mean_of(verify_lat));
        emit(hdr);
        std::snprintf(hdr, sizeof(hdr), "decode read=%d/%d p50_ms=%.3f mean_ms=%.3f", decode_read,
                      total, d_p50, mean_of(decode_lat));
        emit(hdr);
        const double overhead = d_p50 > 0.0 ? 100.0 * (v_p50 - d_p50) / d_p50 : 0.0;
        std::snprintf(hdr, sizeof(hdr), "verify_overhead_vs_decode_pct=%.1f", overhead);
        emit(hdr);
        /* Expected pattern is the exact payload, so every frame the decoder
         * reads must verify PASS and every unreadable frame must REJECT; a FAIL
         * here would mean verify and decode disagree. */
        const bool ok = api_errors == 0 && total > 0 && fail_state == 0 &&
                        pass == decode_read && reject == total - decode_read;
        std::snprintf(hdr, sizeof(hdr), "overall total=%d status=%s", total, ok ? "PASS" : "FAIL");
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

    std::map<std::string, CondStats> stats;
    int total = 0;
    int total_read = 0;
    int api_errors = 0;
    int missing = 0;
    int clean_failures = 0;
    std::vector<double> all_latencies;
    std::string source;

    if (opt.synthetic)
    {
        source = "synthetic:16 variants x 9 conditions";
        const std::vector<Variant> variants = build_variants();
        for (size_t vi = 0; vi < variants.size(); ++vi)
        {
            const Variant &var = variants[vi];
            for (int ci = 0; ci < kConditionCount; ++ci)
            {
                const cv::Mat img =
                    apply_condition(var.base, kConditions[ci], static_cast<int>(vi), ci);
                const CaseResult r = run_decode(h, img, var.payload, opt.repeats);
                CondStats &cs = stats[kConditions[ci].name];
                ++cs.total;
                ++total;
                cs.latencies.push_back(r.median_ms);
                all_latencies.push_back(r.median_ms);
                if (r.read)
                {
                    ++cs.read;
                    ++total_read;
                }
                else if (ci == 0)
                {
                    ++clean_failures;
                }
                api_errors += r.api_errors;
            }
        }
    }
    else
    {
        source = "samples:" + opt.samples_path;
        const std::filesystem::path manifest = opt.samples_path;
        const std::filesystem::path manifest_dir =
            manifest.has_parent_path() ? manifest.parent_path() : std::filesystem::path(".");
        std::ifstream in(opt.samples_path);
        if (!in)
        {
            emit("stage=baseline status=fail error='cannot open sample manifest'");
            shm_destroy(h);
            return 1;
        }
        std::string line;
        int line_no = 0;
        while (std::getline(in, line))
        {
            ++line_no;
            line = trim_cr(line);
            if (line.empty() || line[0] == '#')
                continue;
            const std::vector<std::string> f = split_tab(line);
            if (f.size() < 3)
            {
                ++api_errors;
                std::printf("error: manifest line %d is not tab-separated image/payload/condition\n",
                            line_no);
                continue;
            }
            std::filesystem::path img_path = f[0];
            if (!img_path.is_absolute())
            {
                const std::filesystem::path candidate = manifest_dir / img_path;
                if (std::filesystem::exists(candidate))
                    img_path = candidate;
            }
            cv::Mat img = cv::imread(img_path.string(), cv::IMREAD_GRAYSCALE);
            if (img.empty())
            {
                ++missing;
                std::printf("error: cannot read image: %s\n", img_path.string().c_str());
                continue;
            }
            const std::string condition = f[2].empty() ? "user" : f[2];
            const CaseResult r = run_decode(h, img, f[1], opt.repeats);
            CondStats &cs = stats[condition];
            ++cs.total;
            ++total;
            cs.latencies.push_back(r.median_ms);
            all_latencies.push_back(r.median_ms);
            if (r.read)
                ++cs.read;
            ++total_read;
            api_errors += r.api_errors;
        }
    }

    emit("# shm_code_baseline A6 classical decode baseline");
    emit("mode=" + std::string(opt.synthetic ? "synthetic" : "samples"));
    emit("source=" + source);
    emit("timestamp=" + utc_timestamp());
    char hdr[512];
    std::snprintf(hdr, sizeof(hdr), "repeats=%d", opt.repeats);
    emit(hdr);

    for (const auto &kv : stats)
    {
        const CondStats &cs = kv.second;
        const double rate = cs.total > 0 ? 100.0 * static_cast<double>(cs.read) /
                                               static_cast<double>(cs.total)
                                         : 0.0;
        std::snprintf(hdr, sizeof(hdr),
                      "condition=%s total=%d read=%d rate=%.1f p50_ms=%.3f mean_ms=%.3f",
                      kv.first.c_str(), cs.total, cs.read, rate, percentile(cs.latencies, 50.0),
                      mean_of(cs.latencies));
        emit(hdr);
    }

    const double overall_rate =
        total > 0 ? 100.0 * static_cast<double>(total_read) / static_cast<double>(total) : 0.0;
    const bool ok = api_errors == 0 && missing == 0 && total > 0 &&
                    (!opt.synthetic || clean_failures == 0);
    std::snprintf(hdr, sizeof(hdr),
                  "overall total=%d read=%d rate=%.1f p50_ms=%.3f mean_ms=%.3f api_errors=%d "
                  "missing=%d clean_failures=%d status=%s",
                  total, total_read, overall_rate, percentile(all_latencies, 50.0),
                  mean_of(all_latencies), api_errors, missing, clean_failures, ok ? "PASS" : "FAIL");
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
