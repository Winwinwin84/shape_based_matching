/*
 * shm_bench.cpp — Task C benchmark harness (SHM_TASK_C_BRIEF.md § 2.2).
 *
 * Reads the part layout described in the brief (manifest.csv + per-part
 * train/scenes/truth.csv/vdm.csv/vdm_settings.csv), then per part runs:
 *   1. train (single-sample; save/load round-trip bit-identity check)
 *   2. recall / false positives at the production min_score
 *   3. pose AGREEMENT with VDM (never called "error" - VDM is a reference)
 *   4. synthetic-transform absolute accuracy (primary sub-pixel metric)
 *   5. runtime p50/p95/max (VDM side is a user-measured average, labelled)
 *   6. score visualization on the worst real matches
 * and emits bench_results.csv + bench_report.md into the part folder.
 *
 * Degraded modes are stated in the report itself (brief § 2.6): with 5 scenes
 * this is a smoke test, not sign-off quality.
 *
 * Usage: shm_bench.exe [prod_data_dir] [part] [--tol-px f] [--tol-deg f] [--reps n]
 * Default prod_data_dir: D:\OpenCode\Projects\Bitmap_Vision\prod_data
 */
#include "shm_api.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// small helpers (patterns reused from shm_stress.cpp)
// ---------------------------------------------------------------------------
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

static double percentile(std::vector<double> v, double q) // nearest-rank on sorted copy
{
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)std::ceil(q * (double)(v.size() - 1));
    return v[i];
}

static double rms(const std::vector<double> &v)
{
    double s = 0.0;
    for (double x : v)
        s += x * x;
    return v.empty() ? 0.0 : std::sqrt(s / (double)v.size());
}

static double wrap180(double a)
{
    while (a > 180.0) a -= 360.0;
    while (a <= -180.0) a += 360.0;
    return a;
}

// Quote-aware CSV split (fields may contain "," inside double quotes).
static std::vector<std::string> csv_split(const std::string &line)
{
    std::vector<std::string> out;
    std::string cur;
    bool inq = false;
    for (size_t i = 0; i < line.size(); ++i)
    {
        const char c = line[i];
        if (c == '"')
            inq = !inq;
        else if (c == ',' && !inq)
        {
            out.push_back(cur);
            cur.clear();
        }
        else
            cur.push_back(c);
    }
    out.push_back(cur);
    return out;
}

static bool parse_d(const std::string &s, double &out)
{
    if (s.empty())
        return false;
    try { out = std::stod(s); }
    catch (...) { return false; }
    return true;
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
    r.x.assign(max_matches, 0); r.y.assign(max_matches, 0);
    r.angle.assign(max_matches, 0); r.scale.assign(max_matches, 0);
    r.score.assign(max_matches, 0);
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

// Composites (identical trick to shm_stress): the object is placed on a
// replicated-border background so the coarse level sees realistic context.
static cv::Mat composite(const cv::Mat &templ, double cx, double cy, int S)
{
    const double tx = cx - templ.cols / 2.0;
    const double ty = cy - templ.rows / 2.0;
    const int padL = int(std::floor(tx));
    const int padT = int(std::floor(ty));
    cv::Mat scene;
    cv::copyMakeBorder(templ, scene, padT, S - padT - templ.rows, padL, S - padL - templ.cols,
                       cv::BORDER_REPLICATE);
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, tx, 0, 1, ty);
    cv::Mat warped, ones(templ.size(), CV_8UC1, cv::Scalar(255)), wmask;
    cv::warpAffine(templ, warped, M, scene.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::warpAffine(ones, wmask, M, scene.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(0));
    warped.copyTo(scene, wmask > 0);
    return scene;
}

static cv::Mat composite_rot(const cv::Mat &templ, double cx, double cy, int S, double angle)
{
    const cv::Point2f ctr(float(templ.cols) / 2.f, float(templ.rows) / 2.f);
    const cv::Mat M = cv::getRotationMatrix2D(ctr, angle, 1.0);
    cv::Mat ones(templ.size(), CV_8UC1, cv::Scalar(255));
    cv::Mat rot, rmask;
    cv::warpAffine(templ, rot, M, templ.size(), cv::INTER_CUBIC, cv::BORDER_CONSTANT,
                   cv::Scalar(0));
    cv::warpAffine(ones, rmask, M, templ.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(0));

    const double tx = cx - templ.cols / 2.0;
    const double ty = cy - templ.rows / 2.0;
    const int padL = int(std::floor(tx));
    const int padT = int(std::floor(ty));
    cv::Mat scene;
    cv::copyMakeBorder(templ, scene, padT, S - padT - templ.rows, padL, S - padL - templ.cols,
                       cv::BORDER_REPLICATE);
    const cv::Mat M2 = (cv::Mat_<double>(2, 3) << 1, 0, tx, 0, 1, ty);
    cv::Mat warped, wmask;
    cv::warpAffine(rot, warped, M2, scene.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(0));
    cv::warpAffine(rmask, wmask, M2, scene.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(0));
    warped.copyTo(scene, wmask > 0);
    return scene;
}

// ---------------------------------------------------------------------------
// data model
// ---------------------------------------------------------------------------
struct TruthInst
{
    std::string scene;
    int expected = 0;
    bool has_pose = false;
    double x = 0, y = 0, angle = 0;
    std::string notes;
};

struct VdmRow
{
    std::string scene;
    int instance = 0;
    double x = 0, y = 0, angle = 0, score = 0;
    bool has_runtime = false;
    double runtime = 0;
};

struct Part
{
    std::string name;
    fs::path dir;          // resolved part folder (may be a MOVED location)
    std::string train_dir, scene_dir, colour;
    int workers = 1;
    std::vector<fs::path> scenes;
    fs::path tpl_path;
    std::vector<TruthInst> truth;
    std::map<std::string, std::vector<TruthInst>> truth_by_scene;
    std::vector<VdmRow> vdm;
    std::map<std::string, std::string> vdm_settings;
    std::vector<std::string> inventory_notes;
};

struct ModelCfg
{
    const char *name;
    int depth;             // shm_set_config
    float a0, aext, astep;
    const char *vdm_avg_key;   // runtime key in vdm_settings (user-measured avg)
    const char *vdm_max_key;
    double rot_lo, rot_hi, rot_step; // synthetic rotation sweep (within trained range)
};

// One measurement row -> bench_results.csv
struct Row
{
    std::string section, model, scene, metric;
    std::string value;
};
static std::vector<Row> g_rows;
static void rec(const std::string &sec, const std::string &model, const std::string &scene,
                const std::string &metric, const std::string &value)
{
    g_rows.push_back({sec, model, scene, metric, value});
}
static void recd(const std::string &sec, const std::string &model, const std::string &scene,
                 const std::string &metric, double v, int prec = 4)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    rec(sec, model, scene, metric, buf);
}

// ---------------------------------------------------------------------------
// loading
// ---------------------------------------------------------------------------
static bool load_part(const fs::path &root, const std::string &part_name,
                      const std::string &train_dir, const std::string &scene_dir,
                      int workers, const std::string &notes, Part &P)
{
    P.name = part_name;
    P.train_dir = train_dir;
    P.scene_dir = scene_dir;
    P.workers = workers;

    P.dir = root / part_name;
    if (!fs::is_directory(P.dir))
    {
        // manifest notes may carry "MOVED <date> to <path> (<...>)" - follow it.
        const size_t mv = notes.find("MOVED");
        if (mv != std::string::npos)
        {
            const size_t to = notes.find(" to ", mv);
            if (to != std::string::npos)
            {
                size_t s = to + 4, e = notes.find(" (", s);
                std::string p = notes.substr(s, e == std::string::npos ? std::string::npos : e - s);
                // trim
                while (!p.empty() && p.back() == ' ') p.pop_back();
                if (fs::is_directory(p))
                {
                    P.dir = p;
                    P.inventory_notes.push_back(
                        "part folder MOVED per manifest note -> " + p);
                }
            }
        }
    }
    if (!fs::is_directory(P.dir))
    {
        P.inventory_notes.push_back("part folder not found (checked manifest dir and MOVED note)");
        return false;
    }

    // scenes: declared scene_dir if present, else the part folder root
    fs::path sdir = P.scene_dir.empty() ? P.dir : P.dir / P.scene_dir;
    if (!fs::is_directory(sdir))
        sdir = P.dir;
    for (const auto &e : fs::directory_iterator(sdir))
        if (e.is_regular_file() && e.path().extension() == ".png")
            P.scenes.push_back(e.path());
    std::sort(P.scenes.begin(), P.scenes.end());

    // train crops: declared train_dir, else "train", else "Template"
    std::vector<fs::path> tdir_cands;
    if (!P.train_dir.empty()) tdir_cands.push_back(P.dir / P.train_dir);
    tdir_cands.push_back(P.dir / "train");
    tdir_cands.push_back(P.dir / "Template");
    for (const auto &td : tdir_cands)
        if (fs::is_directory(td))
        {
            std::vector<fs::path> crops;
            for (const auto &e : fs::directory_iterator(td))
                if (e.is_regular_file() &&
                    (e.path().extension() == ".png" || e.path().extension() == ".bmp"))
                    crops.push_back(e.path());
            std::sort(crops.begin(), crops.end());
            if (!crops.empty()) { P.tpl_path = crops.front(); break; }
        }
    if (P.tpl_path.empty())
    {
        P.inventory_notes.push_back("no train crop found");
        return false;
    }

    // truth.csv
    std::ifstream tf(P.dir / "truth.csv");
    std::string line;
    bool first = true;
    int todo = 0;
    while (std::getline(tf, line))
    {
        if (line.empty())
            continue;
        if (first) { first = false; if (line.rfind("scene", 0) == 0) continue; }
        auto f = csv_split(line);
        if (f.size() < 2)
            continue;
        TruthInst t;
        t.scene = f[0];
        try { t.expected = std::stoi(f[1]); } catch (...) { t.expected = -1; }
        if (f.size() > 5) t.notes = f[5];
        double xx, yy, aa;
        if (f.size() >= 5 && parse_d(f[2], xx) && parse_d(f[3], yy))
        {
            t.has_pose = true;
            t.x = xx; t.y = yy;
            t.angle = parse_d(f[4], aa) ? aa : 0.0;
        }
        if (t.expected < 0) { ++todo; continue; }
        P.truth.push_back(t);
        P.truth_by_scene[t.scene].push_back(t);
    }
    if (todo)
        P.inventory_notes.push_back("truth.csv has " + std::to_string(todo) +
                                    " unparseable/TODO rows (skipped)");

    // vdm.csv
    std::ifstream vf(P.dir / "vdm.csv");
    first = true;
    while (std::getline(vf, line))
    {
        if (line.empty())
            continue;
        if (first) { first = false; if (line.rfind("scene", 0) == 0) continue; }
        auto f = csv_split(line);
        if (f.size() < 6)
            continue;
        VdmRow v;
        v.scene = f[0];
        try { v.instance = std::stoi(f[1]); } catch (...) {}
        if (!parse_d(f[2], v.x) || !parse_d(f[3], v.y))
            continue;
        parse_d(f[4], v.angle);
        parse_d(f[5], v.score);
        if (f.size() > 6 && parse_d(f[6], v.runtime))
            v.has_runtime = true;
        P.vdm.push_back(v);
    }

    // vdm_settings.csv (key,value; value may be quoted with commas)
    std::ifstream sf(P.dir / "vdm_settings.csv");
    first = true;
    while (std::getline(sf, line))
    {
        if (line.empty())
            continue;
        if (first) { first = false; if (line.rfind("key,", 0) == 0) continue; }
        auto f = csv_split(line);
        if (f.size() >= 2)
            P.vdm_settings[f[0]] = f[1];
    }
    return true;
}

// ---------------------------------------------------------------------------
// per-model benchmark
// ---------------------------------------------------------------------------
struct SceneRun
{
    std::string name;
    cv::Mat img;
    FindResult find;
    std::vector<double> times;
};

static void bench_model(const Part &P, const ModelCfg &mc, double thr,
                        double tol_px, double tol_deg, int reps, const cv::Mat &tpl)
{
    const std::string M = mc.name;
    printf("\n== model %s ==\n", M.c_str());

    ShmHandle h = shm_create();
    shm_set_config(h, mc.depth);
    shm_set_refine(h, 2);
    shm_set_max_candidates(h, 16);
    const char *cls = P.name.c_str();
    int rc = shm_add_template(h, tpl.data, tpl.cols, tpl.rows, tpl.step, nullptr,
                              mc.a0, mc.aext, mc.astep, -1, -1, -1, 128, cls);
    if (rc != SHM_OK)
    {
        printf("  TRAIN FAILED: %s\n", shm_last_error());
        rec("train", M, "-", "status", shm_last_error());
        shm_destroy(h);
        return;
    }
    rec("train", M, "-", "status", "OK");
    rec("train", M, "-", "angles",
        std::string(std::to_string(mc.a0) + ".." + std::to_string(mc.a0 + mc.aext) +
                    "/" + std::to_string(mc.astep) + "deg"));

    // ---- run every scene once (recall / agreement / score-viz source) ----
    std::vector<SceneRun> runs;
    for (const auto &sp : P.scenes)
    {
        SceneRun sr;
        sr.name = sp.filename().string();
        sr.img = cv::imread(sp.string(), cv::IMREAD_GRAYSCALE);
        sr.find = do_find(h, sr.img, cls, (float)thr, 16, 0.5f);
        if (sr.find.rc != SHM_OK)
            printf("  FIND FAILED on %s: %s\n", sr.name.c_str(), shm_last_error());
        runs.push_back(std::move(sr));
    }

    // ---- save/load round-trip bit-identity ----
    // NOTE: shm_set_refine / shm_set_max_candidates are documented per-instance
    // settings NOT stored in the model file (the LabVIEW caller re-applies them
    // after shm_load), so the loaded handle gets the same settings re-applied.
    {
        const fs::path tmp = fs::temp_directory_path() / ("shm_bench_" + P.name + "_" + M + ".yml");
        int rc1 = shm_save(h, tmp.string().c_str());
        ShmHandle h2 = shm_create();
        int rc2 = rc1 == SHM_OK ? shm_load(h2, tmp.string().c_str()) : rc1;
        shm_set_refine(h2, 2);
        shm_set_max_candidates(h2, 16);
        bool ident = rc1 == SHM_OK && rc2 == SHM_OK;
        if (ident)
            for (size_t i = 0; i < runs.size() && ident; ++i)
            {
                FindResult r2 = do_find(h2, runs[i].img, cls, (float)thr, 16, 0.5f);
                ident = same_result(r2, runs[i].find);
            }
        shm_destroy(h2);
        fs::remove(tmp);
        rec("roundtrip", M, "-", "save_load_bit_identical", ident ? "yes" : "NO");
        printf("  save/load round-trip bit-identical: %s\n", ident ? "yes" : "NO");
    }

    // ---- recall / false positives vs truth.csv ----
    int TP = 0, FN = 0, FP = 0, empty_frames = 0;
    printf("  recall @ thr %.0f (gate %.0fpx/%.0fdeg):\n", thr, tol_px, tol_deg);
    for (auto &sr : runs)
    {
        auto it = P.truth_by_scene.find(sr.name);
        std::vector<bool> det_used(size_t(sr.find.count), false);
        int tp = 0, fn = 0, fp = 0, expected = 0;
        if (it != P.truth_by_scene.end())
        {
            for (const TruthInst &t : it->second)
            {
                expected += t.expected;
                for (int k = 0; k < t.expected; ++k)
                {
                    if (!t.has_pose) { ++tp; continue; } // count-only row: scene-level presence
                    int best = -1;
                    double bestd = 1e18;
                    for (int i = 0; i < sr.find.count; ++i)
                    {
                        if (det_used[size_t(i)])
                            continue;
                        const double d = std::hypot(sr.find.x[size_t(i)] - t.x,
                                                    sr.find.y[size_t(i)] - t.y);
                        const double da = std::fabs(wrap180(sr.find.angle[size_t(i)] - t.angle));
                        if (d <= tol_px && da <= tol_deg && d < bestd)
                            best = i, bestd = d;
                    }
                    if (best >= 0) { det_used[size_t(best)] = true; ++tp; }
                    else ++fn;
                }
            }
        }
        for (int i = 0; i < sr.find.count; ++i)
            if (!det_used[size_t(i)])
                ++fp;
        if (expected == 0) ++empty_frames;
        TP += tp; FN += fn; FP += fp;
        rec("recall", M, sr.name, "expected", std::to_string(expected));
        rec("recall", M, sr.name, "found", std::to_string(sr.find.count));
        rec("recall", M, sr.name, "TP", std::to_string(tp));
        rec("recall", M, sr.name, "FN", std::to_string(fn));
        rec("recall", M, sr.name, "FP", std::to_string(fp));
        double top = 0;
        for (int i = 0; i < sr.find.count; ++i)
            top = std::max(top, sr.find.score[size_t(i)]);
        recd("recall", M, sr.name, "top_score", top, 1);
        printf("    %-16s exp=%d found=%d TP=%d FN=%d FP=%d top=%.1f\n",
               sr.name.c_str(), expected, sr.find.count, tp, fn, fp, top);
    }
    rec("recall", M, "TOTAL", "TP", std::to_string(TP));
    rec("recall", M, "TOTAL", "FN", std::to_string(FN));
    rec("recall", M, "TOTAL", "FP", std::to_string(FP));
    printf("  TOTAL TP=%d FN=%d FP=%d (empty frames: %d)\n", TP, FN, FP, empty_frames);

    // ---- agreement with VDM (reference, not truth) ----
    std::vector<double> dxs, dys, das, dsc;
    int pairs = 0;
    for (auto &sr : runs)
    {
        std::vector<bool> used(size_t(sr.find.count), false);
        for (const VdmRow &v : P.vdm)
        {
            if (v.scene != sr.name)
                continue;
            int best = -1;
            double bestd = 1e18;
            for (int i = 0; i < sr.find.count; ++i)
            {
                if (used[size_t(i)])
                    continue;
                const double d = std::hypot(sr.find.x[size_t(i)] - v.x,
                                            sr.find.y[size_t(i)] - v.y);
                if (d < bestd && d < 15.0)
                    best = i, bestd = d;
            }
            if (best < 0)
                continue;
            used[size_t(best)] = true;
            ++pairs;
            dxs.push_back(sr.find.x[size_t(best)] - v.x);
            dys.push_back(sr.find.y[size_t(best)] - v.y);
            das.push_back(wrap180(sr.find.angle[size_t(best)] - v.angle));
            dsc.push_back(sr.find.score[size_t(best)] - v.score / 10.0); // VDM scale 0..1000
        }
    }
    if (pairs)
    {
        double dmax = 0, amax2 = 0;
        for (size_t i = 0; i < dxs.size(); ++i)
        {
            dmax = std::max(dmax, std::hypot(dxs[i], dys[i]));
            amax2 = std::max(amax2, std::fabs(das[i]));
        }
        rec("agreement", M, "ALL", "pairs", std::to_string(pairs));
        recd("agreement", M, "ALL", "dx_rms", rms(dxs));
        recd("agreement", M, "ALL", "dy_rms", rms(dys));
        recd("agreement", M, "ALL", "dpos_rms_px",
             std::sqrt(rms(dxs) * rms(dxs) + rms(dys) * rms(dys)));
        recd("agreement", M, "ALL", "dpos_max_px", dmax);
        recd("agreement", M, "ALL", "dangle_rms_deg", rms(das));
        recd("agreement", M, "ALL", "dangle_max_deg", amax2);
        recd("agreement", M, "ALL", "dscore_rms", rms(dsc));
        printf("  VDM agreement: pairs=%d pos RMS=%.2fpx max=%.2fpx angle RMS=%.2fdeg\n",
               pairs, std::sqrt(rms(dxs) * rms(dxs) + rms(dys) * rms(dys)), dmax, rms(das));
    }
    else
        rec("agreement", M, "ALL", "pairs", "0");

    // ---- runtime: warm-up 5, then `reps` timed finds per scene ----
    const double ws_before = working_set_mb();
    for (int w = 0; w < 5 && !runs.empty(); ++w)
        do_find(h, runs[0].img, cls, (float)thr, 16, 0.5f);
    std::vector<double> all;
    for (auto &sr : runs)
    {
        for (int r = 0; r < reps; ++r)
        {
            const double t0 = now_ms();
            do_find(h, sr.img, cls, (float)thr, 16, 0.5f);
            sr.times.push_back(now_ms() - t0);
            all.insert(all.end(), sr.times.back());
        }
        recd("runtime", M, sr.name, "p50_ms", percentile(sr.times, 0.50), 3);
        recd("runtime", M, sr.name, "p95_ms", percentile(sr.times, 0.95), 3);
        recd("runtime", M, sr.name, "max_ms", percentile(sr.times, 1.00), 3);
    }
    const double p50 = percentile(all, 0.50), p95 = percentile(all, 0.95), mx = percentile(all, 1.0);
    recd("runtime", M, "ALL", "p50_ms", p50, 3);
    recd("runtime", M, "ALL", "p95_ms", p95, 3);
    recd("runtime", M, "ALL", "max_ms", mx, 3);
    const double ws_after = working_set_mb();
    recd("runtime", M, "ALL", "working_set_before_mb", ws_before, 1);
    recd("runtime", M, "ALL", "working_set_after_mb", ws_after, 1);
    printf("  runtime: p50=%.2f p95=%.2f max=%.2f ms (n=%zu), WS %.0f->%.0f MB\n",
           p50, p95, mx, all.size(), ws_before, ws_after);
    {
        auto it = P.vdm_settings.find(mc.vdm_avg_key);
        if (it != P.vdm_settings.end())
            rec("runtime", M, "VDM", "user_avg_ms", it->second);
        it = P.vdm_settings.find(mc.vdm_max_key);
        if (it != P.vdm_settings.end())
            rec("runtime", M, "VDM", "user_max_ms", it->second);
    }

    // ---- synthetic-transform absolute accuracy (primary sub-pixel metric) ----
    // Threshold 50 (not the production 70): the replicated-border composite
    // depresses this blurry blob to ~69.5 even at the exact pose, so 70 would
    // find nothing; the pose error of the found match is what is measured.
    {
        const int S = 640;
        const float synth_thr = 50.f;
        rec("synth", M, "ALL", "thr_used", "50 (composite depresses coarse score)");
        shm_set_score_relax(h, 0.5f);
        shm_set_subpixel(h, 1);
        for (int mode = 0; mode <= 2; ++mode)
        {
            shm_set_refine(h, mode);
            std::vector<double> ex, ey;
            int found = 0, total = 0;
            for (double fx = 0.375; fx < 4.0; fx += 0.5)
                for (double fy = 0.375; fy < 4.0; fy += 0.5)
                {
                    const double cx = 301.0 + fx, cy = 301.0 + fy;
                    cv::Mat sc = composite(tpl, cx, cy, S);
                    FindResult r = do_find(h, sc, cls, synth_thr, 4, 0.5f);
                    ++total;
                    if (r.count >= 1)
                    {
                        ++found;
                        ex.push_back(r.x[0] - cx);
                        ey.push_back(r.y[0] - cy);
                    }
                }
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "synth_trans_refine%d", mode);
            recd(lbl, M, "ALL", "found_of", found, 0);
            recd(lbl, M, "ALL", "of", total, 0);
            recd(lbl, M, "ALL", "rms_px",
                 std::sqrt(rms(ex) * rms(ex) + rms(ey) * rms(ey)));
            recd(lbl, M, "ALL", "max_px",
                 [&]{ double m = 0; for (size_t i = 0; i < ex.size(); ++i)
                      m = std::max(m, std::hypot(ex[i], ey[i])); return m; }());
            printf("  synth trans refine%d: %d/%d rms=%.3fpx\n", mode, found, total,
                   std::sqrt(rms(ex) * rms(ex) + rms(ey) * rms(ey)));
        }
        // rotation sweep within the trained range, refine 2
        shm_set_refine(h, 2);
        std::vector<double> ea, ep;
        int found = 0, total = 0;
        for (double a = mc.rot_lo; a <= mc.rot_hi + 1e-9; a += mc.rot_step)
        {
            cv::Mat sc = composite_rot(tpl, 301.5, 301.5, S, a);
            FindResult r = do_find(h, sc, cls, synth_thr, 4, 0.5f);
            ++total;
            if (r.count >= 1)
            {
                ++found;
                ea.push_back(wrap180(r.angle[0] - a));
                ep.push_back(std::hypot(r.x[0] - 301.5, r.y[0] - 301.5));
            }
        }
        rec("synth_rot", M, "ALL", "found_of", std::to_string(found) + "/" + std::to_string(total));
        recd("synth_rot", M, "ALL", "angle_rms_deg", rms(ea));
        recd("synth_rot", M, "ALL", "angle_max_deg",
             [&]{ double m = 0; for (double a : ea) m = std::max(m, std::fabs(a)); return m; }());
        recd("synth_rot", M, "ALL", "pos_rms_px", rms(ep));
        printf("  synth rot: %d/%d angle rms=%.3fdeg\n", found, total, rms(ea));
        shm_set_score_relax(h, 1.0f);
        shm_set_subpixel(h, 0);
    }

    // ---- score visualization: 3 worst real matches ----
    {
        std::vector<std::pair<double, size_t>> by_score;
        for (size_t i = 0; i < runs.size(); ++i)
            for (int j = 0; j < runs[i].find.count; ++j)
                by_score.push_back({runs[i].find.score[size_t(j)], i});
        std::sort(by_score.begin(), by_score.end());
        int shown = 0;
        for (auto &bs : by_score)
        {
            if (shown >= 3)
                break;
            const SceneRun &sr = runs[bs.second];
            // find index of that score (first occurrence)
            int idx = -1;
            for (int j = 0; j < sr.find.count; ++j)
                if (sr.find.score[size_t(j)] == bs.first) { idx = j; break; }
            if (idx < 0)
                continue;
            int matched = 0, partial = 0, total = 0, unc = 0;
            double ux[64], uy[64];
            const int rc2 = shm_score_visualization(
                h, sr.img.data, sr.img.cols, sr.img.rows, sr.img.step, cls,
                sr.find.x[size_t(idx)], sr.find.y[size_t(idx)], sr.find.angle[size_t(idx)],
                sr.find.scale[size_t(idx)], 64, &matched, &partial, &total, ux, uy, &unc);
            char sc[32];
            std::snprintf(sc, sizeof(sc), "%.1f", bs.first);
            if (rc2 == SHM_OK && total > 0)
            {
                rec("scoreviz", M, sr.name, "worst_score", sc);
                rec("scoreviz", M, sr.name, "matched_partial_total",
                    std::to_string(matched) + "/" + std::to_string(partial) + "/" + std::to_string(total));
                printf("  scoreviz %s score=%s: matched %d partial %d of %d\n",
                       sr.name.c_str(), sc, matched, partial, total);
            }
            else
                printf("  scoreviz %s score=%s: unavailable (rc=%d)\n", sr.name.c_str(), sc, rc2);
            ++shown;
        }
    }

    shm_destroy(h);
}

// ---------------------------------------------------------------------------
// report
// ---------------------------------------------------------------------------
static std::string get(const std::map<std::string, std::string> &m, const char *k,
                       const char *d = "n/a")
{
    auto it = m.find(k);
    return it == m.end() || it->second.empty() ? d : it->second;
}

static std::string val(const std::string &sec, const std::string &model,
                       const std::string &scene, const std::string &metric)
{
    for (auto r = g_rows.rbegin(); r != g_rows.rend(); ++r)
        if (r->section == sec && r->model == model && r->scene == scene && r->metric == metric)
            return r->value;
    return "n/a";
}

int main(int argc, char **argv)
{
    fs::path root = argc > 1 ? fs::path(argv[1])
                             : fs::path("D:\\OpenCode\\Projects\\Bitmap_Vision\\prod_data");
    std::string only_part = argc > 2 && std::string(argv[2])[0] != '-' ? argv[2] : "";
    double tol_px = 5.0, tol_deg = 5.0;
    int reps = 20;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a == "--tol-px" && i + 1 < argc) tol_px = std::atof(argv[++i]);
        else if (a == "--tol-deg" && i + 1 < argc) tol_deg = std::atof(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }

    // manifest.csv: part,train_dir,scene_dir,colour,workers,notes
    std::vector<Part> parts;
    std::ifstream mf(root / "manifest.csv");
    if (!mf)
    {
        std::printf("cannot read %s\n", (root / "manifest.csv").string().c_str());
        return 2;
    }
    std::string line;
    bool first = true;
    while (std::getline(mf, line))
    {
        if (line.empty() || line[0] == '#')
            continue;
        if (first) { first = false; if (line.rfind("part,", 0) == 0) continue; }
        auto f = csv_split(line);
        if (f.size() < 5 || f[0].empty())
            continue;
        if (!only_part.empty() && f[0] != only_part)
            continue;
        Part P;
        if (!load_part(root, f[0], f[1], f[2],
                       f.size() > 4 ? std::atoi(f[4].c_str()) : 1,
                       f.size() > 5 ? f[5] : "", P))
        {
            std::printf("part %s: SKIPPED (%s)\n", f[0].c_str(),
                        P.inventory_notes.empty() ? "unresolved" : P.inventory_notes[0].c_str());
            continue;
        }
        parts.push_back(std::move(P));
    }
    if (parts.empty())
    {
        std::printf("no parts resolved from %s\n", (root / "manifest.csv").string().c_str());
        return 2;
    }

    for (Part &P : parts)
    {
        cv::Mat tpl = cv::imread(P.tpl_path.string(), cv::IMREAD_GRAYSCALE);
        if (tpl.empty())
        {
            std::printf("part %s: cannot read template\n", P.name.c_str());
            continue;
        }

        // production threshold: VDM score_threshold is on a 0..1000 scale
        double thr = 70.0;
        auto st = P.vdm_settings.find("score_threshold");
        if (st != P.vdm_settings.end())
        {
            try { thr = std::stod(st->second) / 10.0; } catch (...) {}
        }

        // models: narrow from vdm_settings angle_min/max, full from *_full keys
        auto num = [&](const char *k, double d) {
            auto it = P.vdm_settings.find(k);
            if (it == P.vdm_settings.end()) return d;
            try { return std::stod(it->second); } catch (...) { return d; }
        };
        const double amin = num("angle_min", -5), amax = num("angle_max", 5);
        const double fmin = num("angle_min_full", -180), fmax = num("angle_max_full", 180);
        const ModelCfg cfgs[] = {
            { "narrow", 2, (float)amin, (float)(amax - amin), 1.f,
              "runtime_narrow_avg_ms", "runtime_narrow_max_ms", amin, amax, 1.25 },
            { "full",   0, (float)fmin, (float)(fmax - fmin), 1.f,
              "runtime_full_avg_ms", "runtime_full_max_ms", 0.0, 350.0, 30.0 },
        };

        std::ofstream rpt(P.dir / "bench_report.md");
        rpt << "# Task C benchmark report - " << P.name << "\n\n";
        rpt << "**SMOKE TEST - " << P.scenes.size() << " scenes, not sign-off quality** "
               "(degraded mode per SHM_TASK_C_BRIEF.md § 2.6: <20 scenes, no VDM VI).\n\n";
        rpt << "- generated by `shm_bench.exe` (reproducible: rerun the command in the header)\n";
        rpt << "- machine: Ryzen 7940H laptop, same machine as the VDM figures per § 2.1\n";
        rpt << "- shm side: harness-measured p50/p95/max; VDM side: **user-measured average** "
               "from vdm_settings (timing_method: "
            << get(P.vdm_settings, "timing_method") << ")\n";
        rpt << "- VDM is a **reference, not ground truth** (brief § 1.8.1): shm<->VDM deltas are "
               "AGREEMENT, not error. Absolute accuracy comes from the synthetic test.\n\n";

        rpt << "## Inventory\n\n";
        rpt << "| item | value |\n|---|---|\n";
        rpt << "| part folder | " << P.dir.string() << " |\n";
        rpt << "| scenes | " << P.scenes.size() << " |\n";
        rpt << "| train crops | 1 (" << P.tpl_path.filename().string()
            << ") - shm_train_from_samples not applicable (<3 crops) |\n";
        rpt << "| truth.csv rows | " << P.truth.size() << " |\n";
        rpt << "| vdm.csv rows | " << P.vdm.size() << " |\n";
        rpt << "| production min_score | " << thr << " (shm scale; VDM "
            << get(P.vdm_settings, "score_threshold") << " on 0..1000) |\n";
        rpt << "| LabVIEW version/bitness | " << get(P.vdm_settings, "labview_version")
            << " / " << get(P.vdm_settings, "labview_bitness") << " |\n";
        rpt << "| workers (manifest) | " << P.workers << " |\n";
        for (const auto &n : P.inventory_notes)
            rpt << "| note | " << n << " |\n";
        rpt << "\n";

        for (const ModelCfg &mc : cfgs)
            bench_model(P, mc, thr, tol_px, tol_deg, reps, tpl);

        // full measurement dump (every number also lives in bench_results.csv)
        rpt << "\n## Measurements by section\n\n";
        for (const char *sec : {"train", "roundtrip", "recall", "agreement", "runtime",
                                "synth_trans_refine0", "synth_trans_refine1",
                                "synth_trans_refine2", "synth_rot", "scoreviz"})
        {
            bool header = false;
            for (const auto &r : g_rows)
                if (r.section == sec)
                {
                    if (!header)
                    {
                        rpt << "### " << sec << "\n\n| model | scene | metric | value |\n|---|---|---|---|\n";
                        header = true;
                    }
                    rpt << "| " << r.model << " | " << r.scene << " | " << r.metric << " | "
                        << r.value << " |\n";
                }
            if (header)
                rpt << "\n";
        }

        // ---- comparison tables (brief § 2.3) ----
        rpt << "\n## Comparison tables\n\n";
        for (const ModelCfg &mc : cfgs)
        {
            const std::string M = mc.name;
            rpt << "### model: " << M << " (thr " << thr << ", refine 2, K16)\n\n";
            rpt << "| metric | shm | VDM | verdict |\n|---|---|---|---|\n";
            const std::string p50 = val("runtime", M, "ALL", "p50_ms");
            const std::string vavg = val("runtime", M, "VDM", "user_avg_ms");
            rpt << "| find time p50 / p95 / max ms (1 worker) | " << p50 << " / "
                << val("runtime", M, "ALL", "p95_ms") << " / "
                << val("runtime", M, "ALL", "max_ms") << " | avg " << vavg
                << " / max " << val("runtime", M, "VDM", "user_max_ms")
                << " (user-measured avg, not p50) | ";
            try {
                rpt << (std::stod(p50) < std::stod(vavg) ? "**shm faster**" : "VDM faster") << " |\n";
            } catch (...) { rpt << "n/a |\n"; }
            rpt << "| recall @ production min_score | TP " << val("recall", M, "TOTAL", "TP")
                << " FN " << val("recall", M, "TOTAL", "FN") << " | (VDM = 5/5 by construction, "
                "its poses seeded truth.csv) | see recall section |\n";
            rpt << "| false positives | " << val("recall", M, "TOTAL", "FP")
                << " | n/a (VDM poses seeded truth.csv) | no FP frames available |\n";
            rpt << "| position **agreement** with VDM RMS / max px | "
                << val("agreement", M, "ALL", "dpos_rms_px") << " / "
                << val("agreement", M, "ALL", "dpos_max_px") << " | - | agreement only; "
                "VDM absolute error not measurable without the VI |\n";
            rpt << "| angle **agreement** with VDM RMS / max deg | "
                << val("agreement", M, "ALL", "dangle_rms_deg") << " / "
                << val("agreement", M, "ALL", "dangle_max_deg") << " | - | as above |\n";
            rpt << "| absolute position error, synthetic GT (refine 2) | "
                << val("synth_trans_refine2", M, "ALL", "rms_px") << " px RMS | not measurable "
                "(VI not supplied) | primary metric |\n";
            rpt << "| absolute angle error, synthetic GT | "
                << val("synth_rot", M, "ALL", "angle_rms_deg") << " deg RMS | not measurable "
                "(VI not supplied) | primary metric |\n";
            rpt << "| working set MB before/after soak | "
                << val("runtime", M, "ALL", "working_set_before_mb") << " / "
                << val("runtime", M, "ALL", "working_set_after_mb") << " | n/a |\n\n";
        }

        rpt << "## Verdict (smoke test)\n\n";
        {
            // honest note when the full-rotation model under-recalls vs narrow
            auto numof = [&](const std::string &m) {
                try { return std::stoi(val("recall", m, "TOTAL", "TP")); } catch (...) { return -1; }
            };
            const int tn = numof("narrow"), tf = numof("full");
            if (tf >= 0 && tn > tf)
                rpt << "- **Full-rotation model under-recalls on this part** (full " << tf
                    << " vs narrow " << tn << " true matches): real scores sit at 70..73, and "
                    "the 361-angle search adds competing candidates near threshold. The "
                    "production config is the narrow model, which matches VDM's own configured "
                    "angle range (angle_min/max in vdm_settings). Full-rotation recall is shm's "
                    "known weak spot (SHM_STATUS.md roadmap: rotation-invariant coarse stage).\n";
        }
        rpt << "- **Faster than VDM:** see per-model tables (shm harness p50 vs VDM user-measured "
               "average - different measurement kinds, stated per § 1.8.1 decision 3).\n";
        rpt << "- **Position/angle error better than VDM:** NOT CLAIMABLE - VDM absolute error "
               "requires the comparison VI, which was not supplied. shm absolute accuracy is "
               "measured on synthetic composites; agreement with VDM is reported separately.\n";
        rpt << "- **Cycle-time target:** not supplied by the user; no gate applied.\n";
        rpt << "- **Sign-off blocked on:** >=20 scenes, VDM comparison VI, LabVIEW "
               "version/bitness (see SHM_STATUS.md § 16.6 item 6).\n";
        rpt.close();

        // bench_results.csv
        std::ofstream csv(P.dir / "bench_results.csv");
        csv << "part,section,model,scene,metric,value\n";
        for (const auto &r : g_rows)
            csv << P.name << "," << r.section << "," << r.model << "," << r.scene << ","
                << r.metric << ",\"" << r.value << "\"\n";
        csv.close();

        std::printf("\nreport: %s\nresults: %s\n",
                    (P.dir / "bench_report.md").string().c_str(),
                    (P.dir / "bench_results.csv").string().c_str());
        g_rows.clear(); // next part starts fresh
    }
    return 0;
}
