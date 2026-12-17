/*
 * shm_prof.cpp — phase-profile harness (SHM_PROFILE build only).
 *
 * Compiles the library sources directly into this executable (with
 * SHM_PROFILE defined) and runs the production HSSM configuration over the
 * Bitmap_HSSM scenes, then dumps the accumulated per-phase wall times.
 * Not part of the shipped DLL; used to decide what is worth precomputing.
 *
 * Usage: shm_prof [noverify] [reps]
 */
#include "shm_api.h"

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

int main(int argc, char **argv)
{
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
