/* ocr/ocr_test.cpp — Track B phases B8/B9: functional + robustness harness
 * for shm_ocr_read.
 *
 * Usage: shm_ocr_test <ocr_package_dir> <eval_dir> [count]
 *   <eval_dir> = synth_chip.py --mode full output (images/ + annotations.jsonl)
 *
 * Checks: error paths (no package, bad args), package load, read accuracy
 * (exact-line read rate + CER vs annotations), determinism (5x identical),
 * concurrency (8 threads, identical results), robustness (uniform image,
 * stride padding, mild rotation), latency median.
 */
#include "shm_api.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, name)                                                                        \
    do                                                                                           \
    {                                                                                            \
        if (cond)                                                                                \
            g_pass++;                                                                            \
        else                                                                                     \
        {                                                                                        \
            g_fail++;                                                                            \
            printf("FAIL: %s (last_error=%s)\n", name, shm_last_error());                       \
        }                                                                                        \
    } while (0)

struct GtLine
{
    std::string text;
};

/* minimal annotations.jsonl reader: extracts "text":"..." values per line */
static std::vector<std::vector<std::string>> load_ann(const std::string &dir, size_t limit)
{
    std::vector<std::vector<std::string>> out;
    std::ifstream f(dir + "/annotations.jsonl");
    std::string line;
    while (std::getline(f, line) && out.size() < limit)
    {
        std::vector<std::string> texts;
        size_t pos = 0;
        while ((pos = line.find("\"text\":\"", pos)) != std::string::npos)
        {
            pos += 8;
            size_t end = line.find('"', pos);
            texts.push_back(line.substr(pos, end - pos));
            pos = end;
        }
        out.push_back(texts);
    }
    return out;
}

static size_t edit_distance(const std::string &a, const std::string &b)
{
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); j++)
        prev[j] = j;
    for (size_t i = 1; i <= a.size(); i++)
    {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); j++)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])});
        prev = cur;
    }
    return prev[b.size()];
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        printf("usage: shm_ocr_test <package_dir> <eval_dir> [count]\n");
        return 2;
    }
    const std::string pkg_dir = argv[1], eval_dir = argv[2];
    const int count = argc > 3 ? atoi(argv[3]) : 60;

    ShmHandle h = shm_create();
    CHECK(h != nullptr, "shm_create");

    /* ---- error paths ---- */
    ShmOcrResult res;
    std::vector<uint8_t> dummy(64 * 64, 128);
    CHECK(shm_ocr_read(h, dummy.data(), 64, 64, 0, &res) == SHM_ERR_MODEL, "read without package -> MODEL");
    CHECK(shm_ocr_read(nullptr, dummy.data(), 64, 64, 0, &res) == SHM_ERR_INVALID_HANDLE, "bad handle");
    CHECK(shm_ocr_read(h, nullptr, 64, 64, 0, &res) == SHM_ERR_INVALID_ARG, "null image");
    CHECK(shm_ocr_read(h, dummy.data(), 0, 64, 0, &res) == SHM_ERR_INVALID_ARG, "zero width");
    CHECK(shm_ocr_read(h, dummy.data(), 64, 64, 0, nullptr) == SHM_ERR_INVALID_ARG, "null result");

    /* ---- package load ---- */
    int rc = shm_runtime_load_model(h, SHM_MODEL_KIND_OCR, pkg_dir.c_str());
    if (rc != SHM_OK)
    {
        printf("load package failed: %s\n", shm_last_error());
        return 1;
    }
    CHECK(rc == SHM_OK, "load ocr package");
    ShmModelInfo mi;
    CHECK(shm_runtime_get_model(h, SHM_MODEL_KIND_OCR, &mi) == SHM_OK && mi.kind == SHM_MODEL_KIND_OCR,
          "get_model ocr");

    /* ---- accuracy on eval set ---- */
    auto gt = load_ann(eval_dir, (size_t) count);
    size_t gt_lines = 0, exact = 0, edits = 0, gt_chars = 0;
    std::vector<double> lat_ms;
    int imgs = 0;
    for (size_t i = 0; i < gt.size(); i++)
    {
        char path[1024];
        snprintf(path, sizeof(path), "%s/images/img_%05zu.png", eval_dir.c_str(), i);
        cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (img.empty())
            continue;
        auto t0 = std::chrono::steady_clock::now();
        rc = shm_ocr_read(h, img.data, img.cols, img.rows, (int32_t) img.step, &res);
        auto t1 = std::chrono::steady_clock::now();
        if (rc != SHM_OK)
        {
            printf("FAIL: read img %zu rc=%d\n", i, rc);
            g_fail++;
            continue;
        }
        lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        imgs++;
        /* greedy match by order (both sorted top->bottom): compare texts */
        std::vector<std::string> got;
        for (int k = 0; k < res.line_count; k++)
            got.push_back(res.lines[k].text);
        for (const auto &t : gt[i])
        {
            gt_lines++;
            gt_chars += t.size();
            auto it = std::find(got.begin(), got.end(), t);
            if (it != got.end())
                exact++;
            size_t best = (size_t) -1;
            size_t bestd = (size_t) -1;
            for (size_t k = 0; k < got.size(); k++)
            {
                size_t d = edit_distance(t, got[k]);
                if (d < bestd)
                    bestd = d, best = k;
            }
            edits += bestd == (size_t) -1 ? t.size() : bestd;
        }
    }
    CHECK(imgs > 0, "eval images read");
    double read_rate = gt_lines ? (double) exact / gt_lines : 0.0;
    double cer = gt_chars ? (double) edits / gt_chars : 1.0;
    printf("eval: %d imgs, %zu gt lines, read=%.3f CER=%.4f\n", imgs, gt_lines, read_rate, cer);
    CHECK(read_rate > 0.85, "read rate > 0.85 on eval set");
    CHECK(cer < 0.05, "CER < 0.05 on eval set");

    /* ---- determinism: 5x identical on first image ---- */
    ShmOcrResult ref;
    {
        cv::Mat img = cv::imread(eval_dir + "/images/img_00000.png", cv::IMREAD_GRAYSCALE);
        ShmOcrResult b;
        shm_ocr_read(h, img.data, img.cols, img.rows, (int32_t) img.step, &ref);
        bool same = true;
        for (int rep = 0; rep < 4; rep++)
        {
            shm_ocr_read(h, img.data, img.cols, img.rows, (int32_t) img.step, &b);
            same &= (memcmp(&ref, &b, sizeof(b)) == 0);
        }
        CHECK(same, "determinism 5x byte-identical");
    }

    /* ---- concurrency: 8 threads on shared handle ---- */
    {
        cv::Mat img = cv::imread(eval_dir + "/images/img_00000.png", cv::IMREAD_GRAYSCALE);
        ShmOcrResult refc;
        shm_ocr_read(h, img.data, img.cols, img.rows, (int32_t) img.step, &refc);
        std::vector<std::thread> th;
        std::vector<int> ok(8, 0);
        for (int t = 0; t < 8; t++)
            th.emplace_back([&, t] {
                for (int i = 0; i < 5; i++)
                {
                    ShmOcrResult r;
                    if (shm_ocr_read(h, img.data, img.cols, img.rows, (int32_t) img.step, &r) == SHM_OK &&
                        memcmp(&r, &refc, sizeof(r)) == 0)
                        ok[t]++;
                }
            });
        for (auto &x : th)
            x.join();
        int tot = 0;
        for (int t = 0; t < 8; t++)
            tot += ok[t];
        CHECK(tot == 40, "concurrency 8x5 identical results");
    }

    /* ---- robustness ---- */
    {
        std::vector<uint8_t> flat(256 * 256, 90);
        ShmOcrResult r;
        CHECK(shm_ocr_read(h, flat.data(), 256, 256, 0, &r) == SHM_OK && r.line_count == 0,
              "uniform image -> 0 lines");
        /* stride padding: copy img_00000 into a padded buffer */
        cv::Mat img = cv::imread(eval_dir + "/images/img_00000.png", cv::IMREAD_GRAYSCALE);
        std::vector<uint8_t> pad((img.cols + 7) * img.rows);
        for (int y = 0; y < img.rows; y++)
            memcpy(&pad[(size_t) y * (img.cols + 7)], img.ptr(y), img.cols);
        ShmOcrResult r2;
        CHECK(shm_ocr_read(h, pad.data(), img.cols, img.rows, img.cols + 7, &r2) == SHM_OK &&
                  r2.line_count == ref.line_count && memcmp(&r2, &ref, sizeof(r2)) == 0,
              "padded stride same result");

        /* mild rotation (+3 deg): >=80% of the GT lines still read exactly */
        cv::Mat rot;
        cv::Point2f c(img.cols / 2.0f, img.rows / 2.0f);
        cv::warpAffine(img, rot, cv::getRotationMatrix2D(c, 3.0, 1.0), img.size(),
                       cv::BORDER_REPLICATE);
        ShmOcrResult r3;
        int hits = 0;
        if (shm_ocr_read(h, rot.data, rot.cols, rot.rows, (int32_t) rot.step, &r3) == SHM_OK)
            for (const auto &t : gt[0])
                for (int k = 0; k < r3.line_count; k++)
                    if (t == r3.lines[k].text)
                    {
                        hits++;
                        break;
                    }
        CHECK(!gt[0].empty() && hits * 5 >= (int) gt[0].size() * 4, "rotation +3deg >=80% lines read");

        /* glare blob: >=80% of the GT lines still read exactly */
        cv::Mat glare = img.clone();
        cv::Point2f gc(img.cols * 0.45f, img.rows * 0.4f);
        for (int y = 0; y < glare.rows; y++)
            for (int x = 0; x < glare.cols; x++)
            {
                float d2 = ((x - gc.x) * (x - gc.x) + (y - gc.y) * (y - gc.y));
                glare.at<uint8_t>(y, x) =
                    (uint8_t) std::min(255.0f, glare.at<uint8_t>(y, x) + 90.0f * std::exp(-d2 / 2200.0f));
            }
        ShmOcrResult r4;
        hits = 0;
        if (shm_ocr_read(h, glare.data, glare.cols, glare.rows, (int32_t) glare.step, &r4) == SHM_OK)
            for (const auto &t : gt[0])
                for (int k = 0; k < r4.line_count; k++)
                    if (t == r4.lines[k].text)
                    {
                        hits++;
                        break;
                    }
        CHECK(!gt[0].empty() && hits * 5 >= (int) gt[0].size() * 4, "glare blob >=80% lines read");
    }

    /* ---- latency ---- */
    if (!lat_ms.empty())
    {
        std::sort(lat_ms.begin(), lat_ms.end());
        printf("latency ms: median=%.1f p95=%.1f\n", lat_ms[lat_ms.size() / 2],
               lat_ms[(size_t) (lat_ms.size() * 0.95)]);
    }

    shm_destroy(h);
    printf("\n==== shm_ocr_test: %d/%d checks passed ====\n", g_pass, g_pass + g_fail);
    return g_fail ? 1 : 0;
}
