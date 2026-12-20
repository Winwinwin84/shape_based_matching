/*
 * shm_prof.cpp — phase-profile harness (SHM_PROFILE build only).
 *
 * Compiles the library sources directly into this executable (with
 * SHM_PROFILE defined) and runs the production HSSM configuration over the
 * Bitmap_HSSM scenes, then dumps the accumulated per-phase wall times.
 * Not part of the shipped DLL; used to decide what is worth precomputing.
 *
 * Usage: shm_prof [noverify] [reps]
 *        shm_prof occl <pct> <threshold> [reps] [scene.png]
 *          -> Pattern03 occlusion profile: big template, one scene, the
 *             production occlusion config (L6 cost investigation).
 */
#include "shm_api.h"
#include "shm_prof.h" // SHM_PROFILE is defined for this target (CMakeLists)

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define TPL_PATH "C:/Users/Winston/AppData/Local/Temp/opencode/hssm_work/tpl_nat_16.png"
#define SCENE_DIR "D:/OpenCode/Projects/BitmapAI/Image/Bitmap_HSSM"
#define OCCL_TPL "C:/Users/Winston/AppData/Local/Temp/opencode/hssm_work/p03_tpl.png"
#define OCCL_SCENE "D:/OpenCode/Projects/BitmapAI/Image/Pattern03/1.png"

// Pattern03 occlusion profile (L6): the production operating point that costs
// seconds, phase-profiled. Returns process exit code.
static int profile_occl(int pct, float threshold, int reps, const char *scene = OCCL_SCENE)
{
    cv::Mat tpl = cv::imread(OCCL_TPL, cv::IMREAD_GRAYSCALE);
    cv::Mat img = cv::imread(scene, cv::IMREAD_GRAYSCALE);
    if (tpl.empty() || img.empty()) { std::printf("cannot read occl inputs\n"); return 1; }
    cv::GaussianBlur(tpl, tpl, cv::Size(0, 0), 4);
    std::printf("occl profile: %s %dx%d tpl %dx%d pct=%d thr=%.0f reps=%d\n",
                scene, img.cols, img.rows, tpl.cols, tpl.rows, pct, threshold, reps);

    ShmHandle h = shm_create();
    shm_set_config(h, 2);
    shm_set_refine(h, 2);
    shm_set_max_candidates(h, 512);
    shm_set_auto_contrast(h, 1);
    if (shm_set_occlusion(h, pct) != SHM_OK) { std::printf("set_occlusion failed\n"); return 1; }
    // P1.3 measurement knob: SHM_GLOBAL_K=<K> applies the global candidate budget.
    if (const char *gk = std::getenv("SHM_GLOBAL_K"))
        shm_set_max_candidates_global(h, std::atoi(gk));
    // No pair gate: the Pattern03 operating point runs without it. The gate
    // combined with the occlusion flood is pathological (every unsuppressed
    // candidate pays the gate warp; see SHM_STATUS occlusion findings).
    int rc = shm_add_template(h, tpl.data, tpl.cols, tpl.rows, (int)tpl.step, NULL,
                              0.f, 360.f, 2.f, 0.7f, 1.5f, 0.05f, 128, "S");
    if (rc != SHM_OK) { std::printf("add_template failed: %s\n", shm_last_error()); return 1; }

    std::vector<double> xs(512), ys(512), an(512), sc(512), sco(512);
    int32_t n = 0;
    // max_matches = 1: the production Pattern03 operating point. The pair-gate
    // loop stops after the first accepted result, so a large max_matches here
    // would gate the whole flood and dominate the profile.
    shm_find(h, img.data, img.cols, img.rows, (int)img.step, "S",
             threshold, 1, 0.5f, xs.data(), ys.data(), an.data(), sc.data(), sco.data(), &n);
    shm_profile_reset();
    // P0.2/P0.3: with env SHM_PROF_DUMP=<path>, match() dumps every coarse and
    // level-0 candidate of the measured finds to that file (20 B/record).
    // Use reps 1 so the file holds exactly one find's candidates.
    if (const char *dp = std::getenv("SHM_PROF_DUMP")) shmprof::dump = std::fopen(dp, "wb");
    for (int rep = 0; rep < reps; ++rep)
        shm_find(h, img.data, img.cols, img.rows, (int)img.step, "S",
                 threshold, 1, 0.5f, xs.data(), ys.data(), an.data(), sc.data(), sco.data(), &n);
    if (shmprof::dump) { std::fclose(shmprof::dump); shmprof::dump = nullptr; }
    std::printf("detections: %d\n", n);
    shm_profile_dump();
    shm_destroy(h);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && std::strcmp(argv[1], "occl") == 0)
    {
        const int pct = argc > 2 ? std::atoi(argv[2]) : 50;
        const float thr = argc > 3 ? (float)std::atof(argv[3]) : 30.f;
        const int reps = argc > 4 ? std::atoi(argv[4]) : 3;
        const char *scene = argc > 5 ? argv[5] : OCCL_SCENE;
        return profile_occl(pct, thr, reps, scene);
    }
    const bool noverify = (argc > 1 && std::strcmp(argv[1], "noverify") == 0);
    const int reps = argc > 2 ? std::atoi(argv[2]) : 5;

    cv::Mat tpl = cv::imread(TPL_PATH, cv::IMREAD_GRAYSCALE);
    if (tpl.empty()) { std::printf("cannot read template %s\n", TPL_PATH); return 1; }
    std::vector<std::string> scenes;
    for (auto &e : std::filesystem::directory_iterator(SCENE_DIR))
        if (e.path().extension() == ".png")
            scenes.push_back(e.path().string());
    std::sort(scenes.begin(), scenes.end());
    if (scenes.empty()) { std::printf("no scenes in %s\n", SCENE_DIR); return 1; }
    std::printf("template %dx%d, %zu scenes, %d reps, verify %s\n",
                tpl.cols, tpl.rows, (size_t)scenes.size(), reps, noverify ? "OFF" : "ON");

    ShmHandle h = shm_create();
    shm_set_config(h, 2);
    shm_set_refine(h, 2);
    shm_set_max_candidates(h, 96);
    shm_set_score_relax(h, 0.3f);
    shm_set_feature_sensitivity(h, 25.f, 3);
    if (!noverify)
    {
        shm_set_verify_ncc(h, 1, 0.10f, 1);
        shm_set_verify_shape(h, 1, 4.0f, 0.3f, 8.0f, 12.0f, 20.0f);
        shm_set_verify_radial(h, 1, 10.0f, 0.6f, 16.0f, 22.0f, 30.0f, 16.0f, 0.10f);
    }
    int rc = shm_add_template(h, tpl.data, tpl.cols, tpl.rows, (int)tpl.step, NULL,
                              0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 128, "T");
    if (rc != SHM_OK) { std::printf("add_template failed: %s\n", shm_last_error()); return 1; }

    std::vector<double> xs(96), ys(96), an(96), sc(96), sco(96);
    int32_t n = 0;
    cv::Mat first = cv::imread(scenes[0], cv::IMREAD_GRAYSCALE);
    // warmup (allocator pools, code paths)
    shm_find(h, first.data, first.cols, first.rows, (int)first.step, "T",
             25.f, 96, 0.5f, xs.data(), ys.data(), an.data(), sc.data(), sco.data(), &n);
    shm_profile_reset();

    int total_det = 0;
    for (int rep = 0; rep < reps; ++rep)
        for (size_t si = 0; si < scenes.size(); ++si)
        {
            cv::Mat img = cv::imread(scenes[si], cv::IMREAD_GRAYSCALE);
            shm_find(h, img.data, img.cols, img.rows, (int)img.step, "T",
                     25.f, 96, 0.5f, xs.data(), ys.data(), an.data(), sc.data(), sco.data(), &n);
            if (rep == reps - 1) total_det += n;
        }
    std::printf("last pass detections: %d over %zu scenes\n", total_det, scenes.size());
    shm_profile_dump();
    shm_destroy(h);
    return 0;
}
