/*
 * shm_vision_stress.cpp — CORE C10: end-to-end vision pipeline stress harness
 * skeleton + baseline log generator.
 *
 * Runs the shared CORE AI/vision foundation in one process, prints a
 * machine-readable report and can write it to a baseline log file:
 *   1. runtime_probe  — shm_runtime_info() latency + device/EP report (C4/C8/C9)
 *   2. device_select  — shm_set_device() warm-up latency / fallback contract (C5)
 *   3. match_find     — synthetic shape-match stage (shm_find) latency
 *                       percentiles and throughput, optionally with concurrent
 *                       workers sharing one handle
 *   4. Track A / Track B stages are registered placeholders until
 *      shm_code_decode / shm_ocr_read land; the harness output format and
 *      stage registry stay the same when they are added.
 *
 * The scene/template are generated in memory, so the harness has no external
 * data dependency and can run from any working directory.
 *
 * Usage:
 *   shm_vision_stress [--frames N] [--warmup N] [--workers W]
 *                     [--device auto|cpu|gpu[:index]]
 *                     [--scene WxH] [--log PATH]
 *
 * Exit code 0 when all active stages pass, 1 on any failure, 2 on bad args.
 */
#include "shm_api.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

namespace
{
using namespace std::chrono;

double now_ms()
{
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

double working_set_mb()
{
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return pmc.WorkingSetSize / (1024.0 * 1024.0);
    return -1.0;
}

std::string host_name()
{
    char buf[256] = {};
    DWORD n = sizeof(buf);
    if (GetComputerNameA(buf, &n))
        return std::string(buf, n);
    return "unknown";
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

struct Stats
{
    int count = 0;
    double min_ms = 0, mean_ms = 0, p50_ms = 0, p90_ms = 0, p99_ms = 0, max_ms = 0;
};

double percentile(const std::vector<double> &sorted, double p)
{
    if (sorted.empty())
        return 0.0;
    if (sorted.size() == 1)
        return sorted[0];
    const double pos = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

Stats make_stats(const std::vector<double> &samples)
{
    Stats s;
    s.count = static_cast<int>(samples.size());
    if (samples.empty())
        return s;
    std::vector<double> v = samples;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v)
        sum += x;
    s.min_ms = v.front();
    s.max_ms = v.back();
    s.mean_ms = sum / static_cast<double>(v.size());
    s.p50_ms = percentile(v, 50.0);
    s.p90_ms = percentile(v, 90.0);
    s.p99_ms = percentile(v, 99.0);
    return s;
}

struct Options
{
    int frames = 60;
    int warmup = 5;
    int workers = 1;
    int device_mode = SHM_DEVICE_AUTO;
    int device_index = 0;
    bool strict_device = false;
    std::string device_label = "auto";
    int scene_w = 1024;
    int scene_h = 768;
    std::string log_path;
};

void usage()
{
    std::printf(
        "usage: shm_vision_stress [--frames N] [--warmup N] [--workers W]\n"
        "                         [--device auto|cpu|gpu[:index]]\n"
        "                         [--scene WxH] [--log PATH]\n");
}

bool parse_device(Options &o, const std::string &arg)
{
    if (arg == "auto")
    {
        o.device_mode = SHM_DEVICE_AUTO;
        o.device_index = 0;
        o.strict_device = false;
        o.device_label = "auto";
        return true;
    }
    if (arg == "cpu")
    {
        o.device_mode = SHM_DEVICE_CPU;
        o.device_index = 0;
        o.strict_device = false;
        o.device_label = "cpu";
        return true;
    }
    if (arg == "gpu")
    {
        o.device_mode = SHM_DEVICE_GPU;
        o.device_index = 0;
        o.strict_device = true;
        o.device_label = "gpu:0";
        return true;
    }
    if (arg.rfind("gpu:", 0) == 0 && arg.size() > 4)
    {
        char *end = nullptr;
        long idx = std::strtol(arg.c_str() + 4, &end, 10);
        if (!end || *end != '\0' || idx < 0 || idx > 64)
            return false;
        o.device_mode = SHM_DEVICE_GPU;
        o.device_index = static_cast<int>(idx);
        o.strict_device = true;
        o.device_label = "gpu:" + std::to_string(idx);
        return true;
    }
    return false;
}

bool parse_args(int argc, char **argv, Options &o, bool &help)
{
    help = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto need = [&](const char *name) -> const char * {
            if (i + 1 >= argc)
            {
                std::printf("error: %s requires a value\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h")
        {
            help = true;
            return true;
        }
        else if (a == "--frames")
        {
            const char *v = need("--frames");
            if (!v)
                return false;
            o.frames = std::atoi(v);
        }
        else if (a == "--warmup")
        {
            const char *v = need("--warmup");
            if (!v)
                return false;
            o.warmup = std::atoi(v);
        }
        else if (a == "--workers")
        {
            const char *v = need("--workers");
            if (!v)
                return false;
            o.workers = std::atoi(v);
        }
        else if (a == "--device")
        {
            const char *v = need("--device");
            if (!v || !parse_device(o, v))
            {
                std::printf("error: invalid --device value\n");
                return false;
            }
        }
        else if (a == "--scene")
        {
            const char *v = need("--scene");
            if (!v)
                return false;
            int w = 0, h = 0;
            if (std::sscanf(v, "%dx%d", &w, &h) != 2 || w < 256 || h < 256 || w > 8192 ||
                h > 8192)
            {
                std::printf("error: --scene must be WxH with 256..8192\n");
                return false;
            }
            o.scene_w = w;
            o.scene_h = h;
        }
        else if (a == "--log")
        {
            const char *v = need("--log");
            if (!v)
                return false;
            o.log_path = v;
        }
        else
        {
            std::printf("error: unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    if (o.frames < 1 || o.frames > 100000)
    {
        std::printf("error: --frames must be 1..100000\n");
        return false;
    }
    if (o.warmup < 0 || o.warmup > 10000)
    {
        std::printf("error: --warmup must be 0..10000\n");
        return false;
    }
    if (o.workers < 1 || o.workers > 64)
    {
        std::printf("error: --workers must be 1..64\n");
        return false;
    }
    return true;
}

/* Deterministic synthetic scene/template for the shape-matching stage.
 * The template is built from bold geometric edges plus short sharp line
 * texture on a mid-gray base so it has plenty of edge features at every
 * pyramid level. The scene is the template border-replicated to the requested
 * size with the template pasted verbatim (no resampling) at a known,
 * 16-px-aligned location; this avoids artificial crop-boundary edge mismatch
 * and keeps the coarse-pyramid peak phase deterministic. */
bool make_scene_and_template(int sw, int sh, cv::Mat &scene, cv::Mat &tmpl, int &expect_x,
                             int &expect_y)
{
    const int tw = 128, th = 128;
    tmpl.create(th, tw, CV_8U);
    tmpl.setTo(cv::Scalar(40));
    /* Geometric marks plus short sharp line texture; rich enough that the
     * default 64-feature selection stays inside the synthetic object. */
    cv::circle(tmpl, cv::Point(63, 63), 42, cv::Scalar(235), 4, cv::LINE_AA);
    cv::rectangle(tmpl, cv::Rect(46, 22, 36, 86), cv::Scalar(225), 3, cv::LINE_AA);
    cv::line(tmpl, cv::Point(22, 104), cv::Point(104, 22), cv::Scalar(230), 4, cv::LINE_AA);
    cv::rectangle(tmpl, cv::Rect(52, 52, 24, 24), cv::Scalar(215), 2, cv::LINE_AA);
    for (int i = 0; i < 128; i += 16)
    {
        cv::line(tmpl, cv::Point(i, 116), cv::Point(i + 8, 126), cv::Scalar(190), 2, cv::LINE_8);
        cv::line(tmpl, cv::Point(4, i), cv::Point(14, i + 8), cv::Scalar(190), 2, cv::LINE_8);
    }

    /* Align the paste origin to 16 px so the coarse pyramid phase matches the
     * template's local origin (clean deterministic peak). */
    const int x0 = std::max(16, sw / 3) & ~15;
    const int y0 = std::max(16, sh / 3) & ~15;
    /* Fill the scene with the template's border-replicated content so the
     * pasted patch has no artificial crop-boundary edge mismatch. */
    const int padL = x0, padT = y0, padR = sw - x0 - tw, padB = sh - y0 - th;
    cv::copyMakeBorder(tmpl, scene, padT, padB, padL, padR, cv::BORDER_REPLICATE);
    tmpl.copyTo(scene(cv::Rect(x0, y0, tw, th)));
    expect_x = x0 + tw / 2;
    expect_y = y0 + th / 2;
    return true;
}

struct FindBuffers
{
    std::vector<double> xs, ys, angles, scales, scores;
    void init(int cap)
    {
        xs.assign(cap, 0);
        ys.assign(cap, 0);
        angles.assign(cap, 0);
        scales.assign(cap, 0);
        scores.assign(cap, 0);
    }
};

/* One find call; returns rc and count. */
int run_find(ShmHandle h, const cv::Mat &scene, FindBuffers &b, int32_t &count)
{
    count = 0;
    const int cap = static_cast<int>(b.xs.size());
    return shm_find(h, scene.data, scene.cols, scene.rows,
                    static_cast<int32_t>(scene.step), "stress_part", 30.0f, cap, 0.5f,
                    b.xs.data(), b.ys.data(), b.angles.data(), b.scales.data(), b.scores.data(),
                    &count);
}

bool match_near(const FindBuffers &b, int count, int expect_x, int expect_y)
{
    for (int i = 0; i < count; ++i)
    {
        const double dx = b.xs[i] - expect_x;
        const double dy = b.ys[i] - expect_y;
        if (dx * dx + dy * dy <= 8.0 * 8.0)
            return true;
    }
    return false;
}
} // namespace

int main(int argc, char **argv)
{
    Options opt;
    bool help = false;
    if (!parse_args(argc, argv, opt, help))
    {
        usage();
        return 2;
    }
    if (help)
    {
        usage();
        return 0;
    }

    std::vector<std::string> lines;
    auto emit = [&](const std::string &s) {
        lines.push_back(s);
        std::printf("%s\n", s.c_str());
    };

    int stages_pass = 0;
    int stages_fail = 0;
    auto stage_result = [&](bool ok) {
        if (ok)
            ++stages_pass;
        else
            ++stages_fail;
    };

    char hdr[512];
    std::snprintf(hdr, sizeof(hdr), "timestamp=%s", utc_timestamp().c_str());
    emit("# shm_vision_stress baseline log (CORE C10 skeleton)");
    emit(hdr);
    emit("host=" + host_name());
    std::snprintf(hdr, sizeof(hdr), "args=frames=%d warmup=%d workers=%d device=%s scene=%dx%d",
                  opt.frames, opt.warmup, opt.workers, opt.device_label.c_str(), opt.scene_w,
                  opt.scene_h);
    emit(hdr);

    /* --- Stage 1: runtime_probe ------------------------------------------- */
    ShmRuntimeInfo info;
    std::memset(&info, 0, sizeof(info));
    {
        const int samples = std::max(opt.frames, 30);
        std::vector<double> lat;
        lat.reserve(samples);
        int errors = 0;
        int rc = SHM_OK;
        for (int i = 0; i < samples; ++i)
        {
            ShmRuntimeInfo tmp;
            std::memset(&tmp, 0, sizeof(tmp));
            const double t0 = now_ms();
            rc = shm_runtime_info(&tmp);
            const double t1 = now_ms();
            lat.push_back(t1 - t0);
            if (rc != SHM_OK)
                ++errors;
            if (i == 0)
                info = tmp;
        }
        const Stats st = make_stats(lat);
        std::snprintf(hdr, sizeof(hdr),
                      "stage=runtime_probe status=%s samples=%d errors=%d p50_ms=%.3f "
                      "p90_ms=%.3f p99_ms=%.3f mean_ms=%.3f",
                      errors == 0 ? "pass" : "fail", st.count, errors, st.p50_ms, st.p90_ms,
                      st.p99_ms, st.mean_ms);
        emit(hdr);
        std::snprintf(hdr, sizeof(hdr),
                      "runtime_info has_nvidia_gpu=%d gpu_count=%d gpu_inference_available=%d "
                      "active_device=%d active_gpu_index=%d active_ep=%s driver=%s reason='%s'",
                      info.has_nvidia_gpu, info.gpu_count, info.gpu_inference_available,
                      info.active_device, info.active_gpu_index, info.active_ep,
                      info.driver_version, info.fallback_reason);
        emit(hdr);
        stage_result(errors == 0 && rc == SHM_OK);
    }

    /* --- Stage 2: device_select ------------------------------------------- */
    ShmHandle h = shm_create();
    bool handle_ok = h != nullptr;
    bool device_ok = false;
    {
        const std::string last_err_before = handle_ok ? "" : shm_last_error();
        (void)last_err_before;
        double warm_ms = -1.0;
        int drc = SHM_ERR_INVALID_HANDLE;
        std::string derr;
        if (h)
        {
            const double t0 = now_ms();
            drc = shm_set_device(h, opt.device_mode, opt.device_index);
            const double t1 = now_ms();
            warm_ms = t1 - t0;
            if (drc != SHM_OK)
                derr = shm_last_error();
        }
        const bool expect_ok = handle_ok && (drc == SHM_OK || !opt.strict_device);
        device_ok = handle_ok && drc == SHM_OK;
        std::snprintf(hdr, sizeof(hdr),
                      "stage=device_select status=%s requested=%s rc=%d warm_ms=%.2f error='%s'",
                      expect_ok ? "pass" : "fail", opt.device_label.c_str(), drc, warm_ms,
                      derr.c_str());
        emit(hdr);
        stage_result(expect_ok);
    }

    /* --- Stage 3: match_find ---------------------------------------------- */
    bool find_ok = false;
    if (h)
    {
        cv::Mat scene, tmpl;
        int expect_x = 0, expect_y = 0;
        make_scene_and_template(opt.scene_w, opt.scene_h, scene, tmpl, expect_x, expect_y);

        /* The synthetic template has fewer coarse-level edges than a real
         * textured part, so allow the documented coarse-gate relaxation.
         * Final matches still pass the full min_score at level 0. */
        shm_set_score_relax(h, 0.5f);
        const int trc = shm_add_template(h, tmpl.data, tmpl.cols, tmpl.rows,
                                         static_cast<int32_t>(tmpl.step), nullptr, 0.0f, 0.0f,
                                         15.0f, 0.0f, 0.0f, 0.5f, 64, "stress_part");
        const int capacity = 8;
        std::vector<double> warm_lat;
        int warm_errors = 0;
        std::string add_err = trc == SHM_OK ? "" : shm_last_error();
        for (int i = 0; i < opt.warmup && trc == SHM_OK; ++i)
        {
            FindBuffers b;
            b.init(capacity);
            int32_t n = 0;
            const int rc = run_find(h, scene, b, n);
            if (rc != SHM_OK || n < 1 || !match_near(b, n, expect_x, expect_y))
                ++warm_errors;
            warm_lat.push_back(0.0);
        }
        (void)warm_lat;

        const int total_calls = opt.frames * opt.workers;
        std::vector<std::vector<double>> per_worker(static_cast<size_t>(opt.workers));
        std::atomic<int> errors{0};
        std::atomic<int> last_match_count{0};
        double wall_ms = 0.0;
        if (trc == SHM_OK)
        {
            const double w0 = now_ms();
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(opt.workers));
            for (int wkr = 0; wkr < opt.workers; ++wkr)
            {
                threads.emplace_back([&, wkr]() {
                    FindBuffers b;
                    b.init(capacity);
                    per_worker[static_cast<size_t>(wkr)].reserve(static_cast<size_t>(opt.frames));
                    for (int i = 0; i < opt.frames; ++i)
                    {
                        int32_t n = 0;
                        const double t0 = now_ms();
                        const int rc = run_find(h, scene, b, n);
                        const double t1 = now_ms();
                        per_worker[static_cast<size_t>(wkr)].push_back(t1 - t0);
                        last_match_count.store(n);
                        if (rc != SHM_OK || n < 1 || !match_near(b, n, expect_x, expect_y))
                            ++errors;
                    }
                });
            }
            for (auto &t : threads)
                t.join();
            wall_ms = now_ms() - w0;
        }

        std::vector<double> all;
        all.reserve(static_cast<size_t>(total_calls));
        for (auto &v : per_worker)
            all.insert(all.end(), v.begin(), v.end());
        const Stats st = make_stats(all);
        const double wall_sec = wall_ms / 1000.0;
        const double fps = wall_sec > 0.0 ? static_cast<double>(all.size()) / wall_sec : 0.0;
        const int total_errors = errors.load() + (trc != SHM_OK ? 1 : 0);
        find_ok = trc == SHM_OK && warm_errors == 0 && total_errors == 0 && all.size() > 0;
        std::snprintf(hdr, sizeof(hdr),
                      "stage=match_find status=%s workers=%d calls=%d errors=%d warmup_errors=%d "
                      "wall_ms=%.2f throughput_fps=%.2f p50_ms=%.3f p90_ms=%.3f p99_ms=%.3f "
                      "mean_ms=%.3f min_ms=%.3f max_ms=%.3f matches=%d scene=%dx%d template=128x128 "
                      "error='%s'",
                      find_ok ? "pass" : "fail", opt.workers, st.count, total_errors,
                      warm_errors, wall_ms, fps, st.p50_ms, st.p90_ms, st.p99_ms, st.mean_ms,
                      st.min_ms, st.max_ms, last_match_count.load(), opt.scene_w, opt.scene_h,
                      add_err.c_str());
        emit(hdr);
        stage_result(find_ok);
    }
    else
    {
        emit("stage=match_find status=fail workers=0 calls=0 errors=1 error='shm_create failed'");
        stage_result(false);
    }

    /* --- Stage 4/5: Track A / Track B placeholders ----------------------- */
    emit("stage=code_decode status=skipped reason=\"Track A shm_code_decode not available in this build\"");
    emit("stage=ocr_read status=skipped reason=\"Track B shm_ocr_read not available in this build\"");

    /* --- memory / GPU footer --------------------------------------------- */
    std::snprintf(hdr, sizeof(hdr), "memory working_set_mb=%.1f", working_set_mb());
    emit(hdr);
    std::snprintf(hdr, sizeof(hdr),
                  "gpu has_nvidia_gpu=%d gpu_inference_available=%d free_vram_mb=%llu active_ep=%s",
                  info.has_nvidia_gpu, info.gpu_inference_available,
                  info.gpu_count > 0 ? info.gpus[0].free_vram_mb : 0ull, info.active_ep);
    emit(hdr);
    std::snprintf(hdr, sizeof(hdr), "result=%s stages_pass=%d stages_fail=%d",
                  stages_fail == 0 ? "PASS" : "FAIL", stages_pass, stages_fail);
    emit(hdr);

    if (h)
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

    return stages_fail == 0 ? 0 : 1;
}
