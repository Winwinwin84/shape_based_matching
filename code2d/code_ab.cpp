/*
 * code2d/code_ab.cpp — Track A phases A14 + A15: AI fallback/tolerance tests
 * and the classical-vs-AI A/B benchmark, driven through the public C API only.
 *
 * Modes:
 *   shm_code_ab --ab --package PKGDIR [--report PATH]
 *       A15: per-condition read rate + median latency for classical
 *       (flags=0) vs AI (SHM_CODE_FLAG_AI) vs AI_ONLY on the deterministic
 *       A10 condition set, using the model package in PKGDIR.
 *
 *   shm_code_ab --tolerance --package PKGDIR [--report PATH]
 *       A14: determinism (repeat + concurrent decodes bit-identical),
 *       forced-CPU path, AI-without-package policy, GPU leg recorded as
 *       available or skipped-with-reason (CPU-only ONNX Runtime builds).
 *
 * Exit code: 0 when every executed check passes, 1 otherwise.
 */
#include "shm_api.h"
#include "code_synth.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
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
        std::printf("  PASS %s\n", what.c_str());
    }
    else
    {
        ++g_fail;
        std::printf("  FAIL %s\n", what.c_str());
    }
}

using clk = std::chrono::steady_clock;

struct DecodeOut
{
    char text[SHM_TEXT_STRIDE] = {};
    double qx[4] = {}, qy[4] = {};
    ShmCodeInfo info{};
    int32_t count = 0;
    int rc = SHM_OK;
    double ms = 0.0;
};

DecodeOut decode_frame(ShmHandle h, const cv::Mat &img, int32_t flags)
{
    DecodeOut o;
    const auto t0 = clk::now();
    o.rc = shm_code_decode(h, img.data, img.cols, img.rows, static_cast<int32_t>(img.step), flags,
                           0, 0, 0, 0, 1, o.text, o.qx, o.qy, &o.info, &o.count);
    o.ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    return o;
}

bool same_result(const DecodeOut &a, const DecodeOut &b)
{
    if (a.rc != b.rc || a.count != b.count)
        return false;
    if (std::memcmp(a.text, b.text, sizeof(a.text)) != 0)
        return false;
    if (std::memcmp(a.qx, b.qx, sizeof(a.qx)) != 0 || std::memcmp(a.qy, b.qy, sizeof(a.qy)) != 0)
        return false;
    return std::memcmp(&a.info, &b.info, sizeof(a.info)) == 0;
}

double median(std::vector<double> v)
{
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

bool reads(const DecodeOut &o, const std::string &payload)
{
    return o.rc == SHM_OK && o.count >= 1 && std::strcmp(o.text, payload.c_str()) == 0;
}

/* ---------------- A15: A/B benchmark ---------------- */

int run_ab(const std::string &pkg, const std::string &report)
{
    ShmHandle h = shm_create();
    if (!h)
    {
        std::printf("error: shm_create failed\n");
        return 1;
    }
    int rc = shm_runtime_load_model(h, SHM_MODEL_KIND_CODE2D, pkg.c_str());
    if (rc != SHM_OK)
    {
        std::printf("error: shm_runtime_load_model(%s) -> %d: %s\n", pkg.c_str(), rc,
                    shm_last_error());
        shm_destroy(h);
        return 1;
    }

    const auto variants = shm_code2d_synth::build_variants();
    std::vector<std::string> lines;
    auto emit = [&](const std::string &s) {
        lines.push_back(s);
        std::printf("%s\n", s.c_str());
    };
    emit("# A15 classical vs AI A/B benchmark (public API, deterministic A10 set)");
    emit("reads out of frames; t_* median milliseconds");

    int tot = 0, cls = 0, ai = 0, aio = 0, ai_flagged = 0;
    std::vector<double> t_cls, t_ai;
    for (int ci = 0; ci < shm_code2d_synth::kA10ConditionCount; ++ci)
    {
        const auto &cond = shm_code2d_synth::kA10Conditions[ci];
        int f = 0, c = 0, a = 0, o = 0, flagged = 0;
        std::vector<double> tc, ta;
        for (size_t vi = 0; vi < variants.size(); ++vi)
        {
            const auto &var = variants[vi];
            const auto frame =
                shm_code2d_synth::render_frame(var, cond, static_cast<int>(vi), ci);
            ++f;
            const DecodeOut d_cls = decode_frame(h, frame.img, 0);
            const DecodeOut d_ai = decode_frame(h, frame.img, SHM_CODE_FLAG_AI);
            const DecodeOut d_aio = decode_frame(h, frame.img, SHM_CODE_FLAG_AI_ONLY);
            c += reads(d_cls, var.payload) ? 1 : 0;
            a += reads(d_ai, var.payload) ? 1 : 0;
            o += reads(d_aio, var.payload) ? 1 : 0;
            if (d_ai.rc == SHM_OK && (d_ai.info.flags & SHM_CODE_INFO_AI_LOCALISED) && d_ai.count)
                ++flagged;
            tc.push_back(d_cls.ms);
            ta.push_back(d_ai.ms);
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "condition=%-20s frames=%d classical=%2d ai=%2d ai_only=%2d ai_localised=%2d "
                      "t_classical=%.2fms t_ai=%.2fms",
                      cond.name, f, c, a, o, flagged, median(tc), median(ta));
        emit(buf);
        tot += f;
        cls += c;
        ai += a;
        aio += o;
        ai_flagged += flagged;
        t_cls.insert(t_cls.end(), tc.begin(), tc.end());
        t_ai.insert(t_ai.end(), ta.begin(), ta.end());
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "TOTAL frames=%d classical=%d (%.1f%%) ai=%d (%.1f%%) ai_only=%d (%.1f%%) "
                  "ai_localised=%d t_classical=%.2fms t_ai=%.2fms",
                  tot, cls, 100.0 * cls / tot, ai, 100.0 * ai / tot, aio, 100.0 * aio / tot,
                  ai_flagged, median(t_cls), median(t_ai));
    emit(buf);
    shm_destroy(h);
    if (!report.empty())
    {
        std::ofstream rf(report, std::ios::binary);
        for (const auto &l : lines)
            rf << l << "\n";
        std::printf("report written: %s\n", report.c_str());
    }
    return g_fail == 0 ? 0 : 1;
}

/* ---------------- A14: tolerance / fallback ---------------- */

int run_tolerance(const std::string &pkg, const std::string &report)
{
    std::ofstream rf(report.empty() ? "" : report, std::ios::binary);
    auto emit = [&](const std::string &s) {
        std::printf("%s\n", s.c_str());
        if (!report.empty())
            rf << s << "\n";
    };
    emit("# A14 tolerance / fallback tests");

    const auto variants = shm_code2d_synth::build_variants();
    const auto frame = shm_code2d_synth::render_frame(variants[1], shm_code2d_synth::kA10Conditions[1],
                                                      1, 1); /* speckle QR */

    /* AI without a package: explicit failure, no silent fallback. */
    {
        ShmHandle bare = shm_create();
        const DecodeOut d = decode_frame(bare, frame.img, SHM_CODE_FLAG_AI);
        check(d.rc == SHM_ERR_MODEL && d.count == 0,
              "AI flag without package -> SHM_ERR_MODEL on a fresh handle");
        shm_destroy(bare);
    }

    ShmHandle h = shm_create();
    int rc = shm_runtime_load_model(h, SHM_MODEL_KIND_CODE2D, pkg.c_str());
    check(rc == SHM_OK, "shm_runtime_load_model(code2d package) -> SHM_OK");
    if (rc != SHM_OK)
    {
        std::printf("  error text: %s\n", shm_last_error());
        shm_destroy(h);
        return 1;
    }

    /* Bad package path is rejected. */
    {
        ShmHandle h2 = shm_create();
        const int bad = shm_runtime_load_model(h2, SHM_MODEL_KIND_CODE2D, "Z:\\no\\such\\dir");
        check(bad == SHM_ERR_MODEL, "nonexistent package dir -> SHM_ERR_MODEL");
        shm_destroy(h2);
    }

    /* Forced CPU device works for both paths. */
    rc = shm_set_device(h, SHM_DEVICE_CPU, 0);
    check(rc == SHM_OK, "shm_set_device(CPU) -> SHM_OK");
    const DecodeOut cpu_cls = decode_frame(h, frame.img, 0);
    const DecodeOut cpu_ai = decode_frame(h, frame.img, SHM_CODE_FLAG_AI);
    check(cpu_cls.rc == SHM_OK && cpu_ai.rc == SHM_OK,
          "forced-CPU handle decodes classically and through the AI stage");

    /* Determinism: 20 repeats bit-identical, classical and AI stage.
     * (AI_ONLY forces the ONNX stage on every repeat.) */
    {
        const DecodeOut ref_cls = decode_frame(h, frame.img, 0);
        const DecodeOut ref_ai = decode_frame(h, frame.img, SHM_CODE_FLAG_AI_ONLY);
        bool cls_ok = true, ai_ok = true;
        for (int i = 0; i < 20; ++i)
        {
            if (!same_result(ref_cls, decode_frame(h, frame.img, 0)))
                cls_ok = false;
            if (!same_result(ref_ai, decode_frame(h, frame.img, SHM_CODE_FLAG_AI_ONLY)))
                ai_ok = false;
        }
        check(cls_ok, "classical decode bit-identical across 20 repeats");
        check(ai_ok, "AI-stage decode (ONNX detector) bit-identical across 20 repeats");

        /* Concurrency on a shared handle. */
        std::vector<DecodeOut> results(100);
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t)
            th.emplace_back([&, t] {
                for (int i = 0; i < 25; ++i)
                    results[static_cast<size_t>(t) * 25 + static_cast<size_t>(i)] =
                        decode_frame(h, frame.img, SHM_CODE_FLAG_AI_ONLY);
            });
        for (auto &x : th)
            x.join();
        bool all_ok = true;
        for (const auto &r : results)
            if (!same_result(ref_ai, r))
                all_ok = false;
        check(all_ok, "4 threads x 25 concurrent AI decodes on one handle, all identical");
    }

    /* GPU leg: recorded, never silently assumed. */
    {
        const int grc = shm_set_device(h, SHM_DEVICE_GPU, 0);
        if (grc == SHM_OK)
        {
            const DecodeOut d = decode_frame(h, frame.img, SHM_CODE_FLAG_AI_ONLY);
            check(d.rc == SHM_OK, "GPU device active and AI decode succeeds on GPU");
            emit("GPU leg executed on GPU 0");
        }
        else
        {
            emit("GPU leg SKIPPED with reason: shm_set_device(GPU) -> " +
                 std::to_string(grc) + ": " + shm_last_error());
            check(grc == SHM_ERR_DEVICE || grc == SHM_ERR_UNSUPPORTED,
                  "GPU unavailable is reported as SHM_ERR_DEVICE/UNSUPPORTED (explicit, never silent)");
            shm_set_device(h, SHM_DEVICE_CPU, 0);
        }
    }

    shm_destroy(h);
    return g_fail == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
    std::string mode, pkg, report;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--ab")
            mode = "ab";
        else if (a == "--tolerance")
            mode = "tolerance";
        else if (a == "--package" && i + 1 < argc)
            pkg = argv[++i];
        else if (a == "--report" && i + 1 < argc)
            report = argv[++i];
        else
        {
            std::printf("usage: shm_code_ab --ab|--tolerance --package PKGDIR [--report PATH]\n");
            return 2;
        }
    }
    if (mode.empty() || pkg.empty())
    {
        std::printf("usage: shm_code_ab --ab|--tolerance --package PKGDIR [--report PATH]\n");
        return 2;
    }
    if (mode == "ab")
        return run_ab(pkg, report);
    return run_tolerance(pkg, report);
}
