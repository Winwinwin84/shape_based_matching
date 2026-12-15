/*
 * shm_test.cpp — console harness that mimics the LabVIEW integration:
 *   train via the C API -> save -> load -> find, then hammer one shared
 *   handle from N concurrent worker threads (like LabVIEW parallel workers)
 *   checking determinism, runtime and memory.
 *
 * Usage: shm_test [test_data_prefix]   (default: "test/")
 */
#include "shm_api.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static double now_ms()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static double working_set_mb()
{
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return pmc.WorkingSetSize / (1024.0 * 1024.0);
    return -1.0;
}

struct FindResult
{
    std::vector<double> x, y, angle, scale, score;
    int count = 0;
    int rc = -999;
};

static FindResult do_find(ShmHandle h, const cv::Mat &scene, const char *cls,
                          float min_score, int max_matches, float max_overlap)
{
    FindResult r;
    r.x.resize(max_matches); r.y.resize(max_matches);
    r.angle.resize(max_matches); r.scale.resize(max_matches); r.score.resize(max_matches);
    int32_t n = 0;
    r.rc = shm_find(h, scene.data, scene.cols, scene.rows, scene.step, cls,
                    min_score, max_matches, max_overlap,
                    r.x.data(), r.y.data(), r.angle.data(), r.scale.data(), r.score.data(), &n);
    r.count = n;
    return r;
}

static bool same_result(const FindResult &a, const FindResult &b)
{
    if (a.rc != b.rc || a.count != b.count)
        return false;
    for (int i = 0; i < a.count; ++i)
        if (a.x[i] != b.x[i] || a.y[i] != b.y[i] || a.angle[i] != b.angle[i] ||
            a.scale[i] != b.scale[i] || a.score[i] != b.score[i])
            return false;
    return true;
}

static void print_results(const FindResult &r)
{
    printf("  rc=%d count=%d\n", r.rc, r.count);
    for (int i = 0; i < r.count; ++i)
        printf("    [%d] x=%.1f y=%.1f angle=%.1f scale=%.2f score=%.1f\n",
               i, r.x[i], r.y[i], r.angle[i], r.scale[i], r.score[i]);
}

static void annotate(cv::Mat &scene, const FindResult &r)
{
    for (int i = 0; i < r.count; ++i)
    {
        cv::Scalar c(0, 255, 0);
        if (i > 0) c = cv::Scalar(0, 128, 255);
        cv::Point2f ctr(float(r.x[i]), float(r.y[i]));
        cv::RotatedRect rr(ctr, cv::Size2f(120, 120), -float(r.angle[i]));
        cv::Point2f v[4];
        rr.points(v);
        for (int k = 0; k < 4; ++k)
            cv::line(scene, v[k], v[(k + 1) % 4], c, 2);
        cv::putText(scene, cv::format("%.0f", r.score[i]),
                    cv::Point(int(r.x[i]) - 10, int(r.y[i]) - 70),
                    cv::FONT_HERSHEY_PLAIN, 2, c, 2);
    }
}

int main(int argc, char **argv)
{
    std::string prefix = argc > 1 ? argv[1] : "test/";
    int failures = 0;

    cv::Mat train = cv::imread(prefix + "case1/train.png", cv::IMREAD_GRAYSCALE);
    cv::Mat scene = cv::imread(prefix + "case1/test.png", cv::IMREAD_GRAYSCALE);
    if (train.empty() || scene.empty())
    {
        printf("FATAL: cannot read %scase1/{train,test}.png\n", prefix.c_str());
        return 1;
    }
    printf("scene: %dx%d, template source: %dx%d\n",
           scene.cols, scene.rows, train.cols, train.rows);

    // Same ROI the upstream demo uses as template crop
    cv::Mat templ = train(cv::Rect(130, 110, 270, 270)).clone();

    // ---- error-path sanity ----
    {
        int32_t n; double d[1];
        if (shm_find(nullptr, scene.data, scene.cols, scene.rows, 0, nullptr, 90, 1, 0.5f,
                     d, d, d, d, d, &n) != SHM_ERR_INVALID_HANDLE) { printf("FAIL: null handle\n"); ++failures; }
        ShmHandle h = shm_create();
        if (shm_find(h, scene.data, scene.cols, scene.rows, 0, nullptr, 90, 1, 0.5f,
                     d, d, d, d, d, &n) != SHM_ERR_NOT_TRAINED) { printf("FAIL: not-trained\n"); ++failures; }
        shm_destroy(h);
    }

    // ---- train full-angle model via the C API ----
    ShmHandle h = shm_create();
    double t0 = now_ms();
    int rc = shm_add_template(h, templ.data, templ.cols, templ.rows, templ.step, nullptr,
                              0.f, 360.f, 1.f, 0.f, 0.f, 0.f, 128, "rot");
    double train_ms = now_ms() - t0;
    int ntempl = shm_num_templates(h, "rot");
    printf("\n[add_template rot] rc=%d templates=%d train=%.0f ms\n", rc, ntempl, train_ms);
    if (rc != SHM_OK || ntempl < 300) { printf("FAIL: training\n"); ++failures; }

    // ---- find ----
    FindResult base = do_find(h, scene, nullptr, 90.f, 16, 0.5f);
    printf("\n[find rot]\n"); print_results(base);
    if (base.rc != SHM_OK || base.count == 0) { printf("FAIL: no matches\n"); ++failures; }

    // ---- save / load round-trip must reproduce identical results ----
    const char *model_path = "shm_model_test.yml";
    rc = shm_save(h, model_path);
    if (rc != SHM_OK) { printf("FAIL: save (%s)\n", shm_last_error()); ++failures; }
    shm_destroy(h);

    h = shm_create();
    rc = shm_load(h, model_path);
    if (rc != SHM_OK) { printf("FAIL: load (%s)\n", shm_last_error()); ++failures; }
    FindResult loaded = do_find(h, scene, nullptr, 90.f, 16, 0.5f);
    printf("\n[find after save/load] templates=%d\n", shm_num_templates(h, nullptr));
    print_results(loaded);
    if (!same_result(base, loaded)) { printf("FAIL: save/load changed results\n"); ++failures; }

    // ---- scale-capable model (coarse), class-filtered find ----
    rc = shm_add_template(h, templ.data, templ.cols, templ.rows, templ.step, nullptr,
                          0.f, 360.f, 15.f, 0.6f, 1.4f, 0.2f, 128, "rot_scale");
    // Coarse 15 deg step => expect a somewhat lower score than the 1 deg model
    FindResult scaled = do_find(h, scene, "rot_scale", 70.f, 8, 0.5f);
    printf("\n[find rot_scale] rc=%d\n", rc); print_results(scaled);
    if (scaled.count == 0) { printf("FAIL: scale model found nothing\n"); ++failures; }
    else if (scaled.scale[0] < 0.8 || scaled.scale[0] > 1.2)
    { printf("WARN: scale far from 1.0\n"); }

    // ---- concurrent workers on one handle (LabVIEW parallel workers) ----
    const int NTHREAD = 4, ITERS = 10;
    printf("\n[threads] %d workers x %d finds on one handle\n", NTHREAD, ITERS);
    std::vector<FindResult> out(NTHREAD * ITERS);
    std::vector<int> rcs(NTHREAD * ITERS, -1);
    double wall0 = now_ms();
    {
        std::vector<std::thread> threads;
        for (int t = 0; t < NTHREAD; ++t)
            threads.emplace_back([&, t] {
                for (int i = 0; i < ITERS; ++i)
                {
                    out[size_t(t * ITERS + i)] = do_find(h, scene, nullptr, 90.f, 16, 0.5f);
                    rcs[size_t(t * ITERS + i)] = out[size_t(t * ITERS + i)].rc;
                }
            });
        for (auto &th : threads) th.join();
    }
    double wall = now_ms() - wall0;
    int bad = 0;
    for (auto &r : out) if (!same_result(r, base)) ++bad;
    printf("  total=%.0f ms, per-find=%.1f ms, mismatches vs baseline=%d, mem=%.0f MB\n",
           wall, wall / (NTHREAD * ITERS), bad, working_set_mb());
    if (bad) { printf("FAIL: nondeterministic results\n"); ++failures; }

    // ---- timing detail: single-threaded per-call ----
    t0 = now_ms();
    for (int i = 0; i < 10; ++i) do_find(h, scene, nullptr, 90.f, 16, 0.5f);
    printf("\n[single-thread] %.1f ms/find (scene %dx%d, %d templates)\n",
           (now_ms() - t0) / 10, scene.cols, scene.rows, shm_num_templates(h, nullptr));

    // ---- realistic production scenario: one model, one object in scene.
    // Candidates are localized, so the lazy level-0 path should fire.
    {
        ShmHandle h1 = shm_create();
        shm_add_template(h1, templ.data, templ.cols, templ.rows, templ.step, nullptr,
                         0.f, 360.f, 1.f, 0.f, 0.f, 0.f, 128, "rot");
        FindResult one = do_find(h1, scene, "rot", 90.f, 16, 0.5f);
        t0 = now_ms();
        for (int i = 0; i < 10; ++i) do_find(h1, scene, "rot", 90.f, 16, 0.5f);
        printf("[single-class] %.1f ms/find (1 model x %d templates, %d matches)\n",
               (now_ms() - t0) / 10, shm_num_templates(h1, "rot"), one.count);
        if (!same_result(one, base)) { printf("FAIL: single-class differs from baseline\n"); ++failures; }
        shm_destroy(h1);
    }

    // ---- limited-angle model (typical industrial setup: +/-45 deg sweep)
    {
        ShmHandle h2 = shm_create();
        shm_add_template(h2, templ.data, templ.cols, templ.rows, templ.step, nullptr,
                         326.f, 30.f, 1.f, 0.f, 0.f, 0.f, 128, "rot45");
        FindResult lim = do_find(h2, scene, "rot45", 90.f, 16, 0.5f);
        t0 = now_ms();
        for (int i = 0; i < 10; ++i) do_find(h2, scene, "rot45", 90.f, 16, 0.5f);
        printf("[limited-angle] %.1f ms/find (1 model x %d templates, %d matches)\n",
               (now_ms() - t0) / 10, shm_num_templates(h2, "rot45"), lim.count);
        shm_destroy(h2);
    }

    // ---- depth-3 pyramid config: smoke test of the config + save/load path.
    // (For this large template the 1/16 level scores too noisily to be useful;
    // depth 3 only pays off for small objects in large scenes.)
    {
        ShmHandle h3 = shm_create();
        if (shm_set_config(h3, 3) != SHM_OK)
        { printf("FAIL: set_config (%s)\n", shm_last_error()); ++failures; }
        shm_add_template(h3, templ.data, templ.cols, templ.rows, templ.step, nullptr,
                         0.f, 360.f, 1.f, 0.f, 0.f, 0.f, 128, "rot");
        FindResult d3 = do_find(h3, scene, "rot", 90.f, 16, 0.5f);
        printf("\n[depth3] rc=%d count=%d\n", d3.rc, d3.count);
        if (d3.rc != SHM_OK) { printf("FAIL: depth3 find errored\n"); ++failures; }
        // config must survive save/load and reproduce results
        shm_save(h3, "shm_model_d3.yml");
        shm_destroy(h3);
        h3 = shm_create();
        if (shm_load(h3, "shm_model_d3.yml") != SHM_OK)
        { printf("FAIL: d3 load (%s)\n", shm_last_error()); ++failures; }
        FindResult d3b = do_find(h3, scene, "rot", 90.f, 16, 0.5f);
        if (!same_result(d3b, d3)) { printf("FAIL: depth3 after load differs\n"); ++failures; }
        shm_destroy(h3);
    }

    // ---- annotated visual output ----
    cv::Mat vis;
    cv::cvtColor(scene, vis, cv::COLOR_GRAY2BGR);
    annotate(vis, base);
    cv::imwrite("shm_test_result.png", vis);
    printf("\nannotated result -> shm_test_result.png\n");

    shm_destroy(h);
    printf("\n%s (%d failures)\n", failures ? "TEST FAILED" : "ALL TESTS PASSED", failures);
    return failures ? 2 : 0;
}
