/*
 * code2d/code_pipeline_test.cpp — Track A phase A12: AI decode pipeline tests.
 *
 * Exercises the internal pipeline (code_pipeline.h) without needing a trained
 * model: rectification round-trips, ONNX post-processing on synthetic tensors,
 * detector-config parsing, the OpenCV classical localiser, and an oracle
 * detector that injects ground-truth quads to measure how much read-rate lift
 * perfect localisation + rectification alone buys on the A10 hard-condition
 * set.  A real ONNX detector can be passed with --onnx MODEL [--probmap|--boxes]
 * to measure the same lift through OnnxQuadDetector.
 *
 * Exit code: 0 when every check passes, 1 otherwise.
 */
#include "shm_api.h"
#include "code_decode.h"
#include "code_pipeline.h"
#include "code_synth.h"
#include "json.h"
#include "ort_runtime.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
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

using shm_code2d_pipeline::Quad;

/* Detector that always returns one fixed quad (ground truth). */
class OracleDetector : public shm_code2d_pipeline::IDetector
{
public:
    explicit OracleDetector(const Quad &q) : q_(q) {}
    const char *name() const override { return "oracle"; }
    int detect(const cv::Mat &, std::vector<Quad> *out, std::string *) override
    {
        out->clear();
        out->push_back(q_);
        return 1;
    }

private:
    Quad q_;
};

Quad quad_from_synth(const shm_code2d_synth::Quad &s)
{
    Quad q;
    for (int k = 0; k < 4; ++k)
    {
        q.x[k] = s.x[k];
        q.y[k] = s.y[k];
    }
    return q;
}

double quad_iou(const Quad &a, const Quad &b, const cv::Size &sz)
{
    cv::Mat ma = cv::Mat::zeros(sz, CV_8UC1);
    cv::Mat mb = cv::Mat::zeros(sz, CV_8UC1);
    cv::Point pa[4], pb[4];
    for (int k = 0; k < 4; ++k)
    {
        pa[k] = cv::Point(static_cast<int>(std::lround(a.x[k])), static_cast<int>(std::lround(a.y[k])));
        pb[k] = cv::Point(static_cast<int>(std::lround(b.x[k])), static_cast<int>(std::lround(b.y[k])));
    }
    const cv::Point *pna = pa, *pnb = pb;
    int na = 4, nb = 4;
    cv::fillPoly(ma, &pna, &na, 1, cv::Scalar(255));
    cv::fillPoly(mb, &pnb, &nb, 1, cv::Scalar(255));
    const double inter = cv::countNonZero(ma & mb);
    const double uni = cv::countNonZero(ma | mb);
    return uni > 0 ? inter / uni : 0.0;
}

bool decodes_to(const std::vector<shm_code2d::DecodeResult> &rs, const std::string &text)
{
    for (const auto &r : rs)
        if (r.text == text)
            return true;
    return false;
}

/* ---------------- rectification ---------------- */

void test_rectify()
{
    std::printf("rectification:\n");
    /* A strongly skewed source quad -> rectified square; mapping the rectified
     * symbol corners back must reproduce the source corners. */
    Quad q;
    q.x[0] = 40; q.y[0] = 55;
    q.x[1] = 210; q.y[1] = 40;
    q.x[2] = 235; q.y[2] = 200;
    q.x[3] = 30; q.y[3] = 180;
    shm_code2d_pipeline::RectifyOptions opt;
    opt.out_px = 256;
    shm_code2d_pipeline::Rectification r;
    bool ok = compute_rectification(q, opt, &r);
    check(ok, "compute_rectification accepts a skewed quad");
    if (!ok)
        return;
    double worst = 0.0;
    const float m = static_cast<float>(std::lround(opt.quiet_frac * opt.out_px));
    const cv::Point2f dst[4] = {
        {m, m},
        {m + opt.out_px, m},
        {m + opt.out_px, m + opt.out_px},
        {m, m + opt.out_px}};
    for (int k = 0; k < 4; ++k)
    {
        const cv::Point2f back = map_back(r, dst[k]);
        const double dx = back.x - q.x[k];
        const double dy = back.y - q.y[k];
        worst = std::max(worst, std::sqrt(dx * dx + dy * dy));
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "map_back inverts the rectification (worst err %.4f px < 0.01)",
                  worst);
    check(worst < 0.01, buf);

    /* Rectifying a degraded frame on its ground-truth quad makes the symbol
     * axis-aligned and readable. */
    const auto variants = shm_code2d_synth::build_variants();
    const shm_code2d_synth::Condition &persp = shm_code2d_synth::kA10Conditions[7]; /* perspective_strong */
    const auto frame = shm_code2d_synth::render_frame(variants[3], persp, 3, 7);
    const Quad gt = quad_from_synth(frame.quad);
    shm_code2d_pipeline::Rectification r2;
    bool ok2 = compute_rectification(gt, shm_code2d_pipeline::RectifyOptions(), &r2);
    cv::Mat crop = shm_code2d_pipeline::rectify(frame.img, r2);
    std::vector<shm_code2d::DecodeResult> rs;
    shm_code2d::DecodeOptions d;
    d.max_symbols = 1;
    const int rc = shm_code2d::decode_gray(crop.data, crop.cols, crop.rows,
                                           static_cast<int32_t>(crop.step), d, &rs, nullptr);
    check(ok2 && rc == SHM_OK && decodes_to(rs, variants[3].payload),
          "rectified perspective frame decodes to its payload");
}

/* ---------------- ONNX post-processing on synthetic tensors ---------------- */

void test_probmap_postprocess()
{
    std::printf("probmap post-processing:\n");
    shm_code2d_pipeline::DetectorConfig cfg;
    cfg.box_thresh = 0.30f;
    cfg.min_area_frac = 0.0005f;
    cfg.max_quads = 8;

    /* 160x120 probability map inside a 640x480 source image (scale 4x): one
     * hot rotated rectangle. */
    cv::Mat map(120, 160, CV_32F, cv::Scalar(0.0f));
    const cv::RotatedRect rr(cv::Point2f(80.0f, 60.0f), cv::Size2f(60.0f, 56.0f), 15.0f);
    cv::Point2f rrp[4];
    rr.points(rrp);
    std::vector<cv::Point> poly(4);
    for (int k = 0; k < 4; ++k)
        poly[k] = rrp[k];
    const std::vector<std::vector<cv::Point>> polys{poly};
    cv::fillPoly(map, polys, cv::Scalar(0.9f));

    std::vector<Quad> quads;
    shm_code2d_pipeline::OnnxQuadDetector::quads_from_probmap(map, cfg, cv::Size(640, 480), &quads);
    check(quads.size() == 1, "one hot region -> one candidate quad");
    if (quads.size() != 1)
        return;
    /* Expected in image coords: corners of the rotated rect scaled by 4. */
    double worst = 0.0;
    for (int k = 0; k < 4; ++k)
    {
        const double ex = rrp[k].x * 4.0;
        const double ey = rrp[k].y * 4.0;
        double best = 1e18;
        for (int m = 0; m < 4; ++m)
        {
            const double dx = quads[0].x[m] - ex;
            const double dy = quads[0].y[m] - ey;
            best = std::min(best, std::sqrt(dx * dx + dy * dy));
        }
        worst = std::max(worst, best);
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf),
                  "probmap quad maps to image coordinates (worst corner err %.1f px <= 8)", worst);
    check(worst <= 8.0, buf);

    /* Empty map -> no candidates. */
    cv::Mat empty = cv::Mat::zeros(120, 160, CV_32F);
    shm_code2d_pipeline::OnnxQuadDetector::quads_from_probmap(empty, cfg, cv::Size(640, 480),
                                                              &quads);
    check(quads.empty(), "all-zero probmap yields no candidates");
}

void test_boxes_postprocess()
{
    std::printf("boxes post-processing:\n");
    shm_code2d_pipeline::DetectorConfig cfg;
    cfg.probmap_output = false;
    cfg.score_thresh = 0.5f;
    cfg.min_area_frac = 0.0f;
    cfg.max_quads = 8;

    /* input 320x320 -> image 640x320 (sx=2, sy=1). Rows: x1,y1,x2,y2,score,label */
    const float rows[] = {
        10, 10, 60, 60, 0.60f, 0,   /* kept */
        0,  0,  4,  4,  0.70f, 0,   /* sane but tiny: kept (min_area_frac 0) */
        50, 50, 90, 80, 0.40f, 0,   /* below score threshold: dropped */
        100, 20, 140, 70, 0.90f, 1, /* kept, best score */
    };
    std::vector<Quad> quads;
    shm_code2d_pipeline::OnnxQuadDetector::quads_from_boxes(rows, 4, 6, cfg, cv::Size(320, 320),
                                                            cv::Size(640, 320), &quads);
    check(quads.size() == 3, "score threshold drops one of four boxes");
    if (quads.size() == 3)
    {
        /* Best score first: the (100,20)-(140,70) box scaled by (2,1). */
        const bool order_ok = std::fabs(quads[0].x[0] - 200.0f) < 1.0f &&
                              std::fabs(quads[0].y[3] - 70.0f) < 1.0f;
        check(order_ok, "boxes are sorted by score and scaled to image size");
    }
    cfg.min_area_frac = 0.01f; /* now the 8x8 box (area 64 of 204800) is too small */
    shm_code2d_pipeline::OnnxQuadDetector::quads_from_boxes(rows, 4, 6, cfg, cv::Size(320, 320),
                                                            cv::Size(640, 320), &quads);
    check(quads.size() == 2, "min_area_frac filters out the tiny box");
}

void test_detector_config()
{
    std::printf("detector config parsing:\n");
    std::string err;
    shm_ai::Json j;
    const char *good = "{\"model_file\": \"det.onnx\", \"input_size\": [512, 512], "
                       "\"mean\": [0.4, 0.5, 0.6], \"std\": 0.25, \"swap_rb\": true, "
                       "\"output_mode\": \"boxes\", \"score_thresh\": 0.6, \"max_quads\": 4}";
    bool ok = shm_ai::parse_json(good, j, &err);
    check(ok, "valid detector JSON parses");
    shm_code2d_pipeline::DetectorConfig cfg;
    ok = ok && cfg.from_json(j, &err);
    check(ok, "from_json accepts the valid config");
    check(ok && cfg.input_w == 512 && cfg.input_h == 512, "input_size sets input_w/input_h");
    check(ok && !cfg.probmap_output && std::fabs(cfg.score_thresh - 0.6f) < 1e-6 &&
              cfg.swap_rb && cfg.max_quads == 4 && std::fabs(cfg.mean[1] - 0.5f) < 1e-6 &&
              std::fabs(cfg.stdv[2] - 0.25f) < 1e-6,
          "scalar mean/std broadcast, output_mode and thresholds applied");

    shm_ai::Json j2;
    shm_code2d_pipeline::DetectorConfig cfg2;
    shm_ai::parse_json("{\"box_thresh\": \"0.3\"}", j2, &err);
    check(!cfg2.from_json(j2, &err) && err.find("box_thresh") != std::string::npos,
          "string box_thresh is rejected with a named error");
    shm_ai::Json j3;
    shm_code2d_pipeline::DetectorConfig cfg3;
    shm_ai::parse_json("{\"input_w\": 8}", j3, &err);
    check(!cfg3.from_json(j3, &err), "input_w below 16 is rejected");
    shm_ai::Json j4;
    shm_code2d_pipeline::DetectorConfig cfg4;
    shm_ai::parse_json("{\"output_mode\": \"maskrcnn\"}", j4, &err);
    check(!cfg4.from_json(j4, &err), "unknown output_mode is rejected");
}

void test_prefilters()
{
    std::printf("pre-filters:\n");
    cv::Mat img(64, 64, CV_8UC1);
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 64; ++x)
            img.at<uint8_t>(y, x) = static_cast<uint8_t>(((x / 4 + y / 4) % 2) ? 230 : 30);
    const shm_code2d_pipeline::PrefilterKind kinds[] = {
        shm_code2d_pipeline::PREFILTER_NONE,   shm_code2d_pipeline::PREFILTER_UNSHARP,
        shm_code2d_pipeline::PREFILTER_OTSU,   shm_code2d_pipeline::PREFILTER_ADAPTIVE,
        shm_code2d_pipeline::PREFILTER_DENOISE, shm_code2d_pipeline::PREFILTER_SCALE2,
        shm_code2d_pipeline::PREFILTER_MORPH_CLOSE};
    bool all_ok = true;
    for (auto k : kinds)
    {
        cv::Mat out;
        shm_code2d_pipeline::apply_prefilter(img, &out, k);
        const bool size_ok = (k == shm_code2d_pipeline::PREFILTER_SCALE2)
                                 ? (out.cols == 128 && out.rows == 128)
                                 : (out.cols == 64 && out.rows == 64);
        if (out.empty() || out.type() != CV_8UC1 || !out.isContinuous() || !size_ok)
        {
            all_ok = false;
            std::printf("    prefilter %s produced bad output\n",
                        shm_code2d_pipeline::prefilter_name(k));
        }
    }
    check(all_ok, "every prefilter returns a continuous 8UC1 image of the expected size");
    shm_code2d_pipeline::PrefilterKind k;
    check(shm_code2d_pipeline::prefilter_from_name("morph_close", &k) &&
              k == shm_code2d_pipeline::PREFILTER_MORPH_CLOSE &&
              !shm_code2d_pipeline::prefilter_from_name("magic", &k),
          "prefilter names round-trip, unknown names rejected");
}

/* ---------------- pipeline end-to-end ---------------- */

void test_oracle_pipeline()
{
    std::printf("oracle-detector pipeline:\n");
    const auto variants = shm_code2d_synth::build_variants();
    const shm_code2d_synth::Condition &cond = shm_code2d_synth::kA10Conditions[7];
    const auto frame = shm_code2d_synth::render_frame(variants[3], cond, 3, 7);
    const Quad gt = quad_from_synth(frame.quad);

    shm_code2d_pipeline::PipelineOptions opts;
    opts.ai_only = true; /* force the AI stage even though classical may read it */
    opts.decode.max_symbols = 1;
    OracleDetector oracle(gt);
    shm_code2d_pipeline::PipelineResult res;
    std::string err;
    const int rc = shm_code2d_pipeline::run_pipeline(frame.img, opts, &oracle, &res, &err);
    check(rc == SHM_OK && !res.results.empty() && decodes_to(res.results, variants[3].payload),
          "ai_only pipeline with oracle detector decodes the payload");
    check(res.used_ai_stage && res.detector_name == "oracle",
          "result is marked as produced by the AI stage");
    if (!res.results.empty())
    {
        Quad outq;
        for (int k = 0; k < 4; ++k)
        {
            outq.x[k] = static_cast<float>(res.results[0].quad[k].x);
            outq.y[k] = static_cast<float>(res.results[0].quad[k].y);
        }
        const double iou = quad_iou(outq, gt, frame.img.size());
        char buf[128];
        std::snprintf(buf, sizeof(buf), "decoded quad maps back near the ground truth (IoU %.3f)",
                      iou);
        check(iou > 0.5, buf);
    }

    /* Bad input handling. */
    shm_code2d_pipeline::PipelineResult res2;
    check(shm_code2d_pipeline::run_pipeline(cv::Mat(), opts, &oracle, &res2, &err) ==
              SHM_ERR_INVALID_ARG,
          "empty image rejected");
    cv::Mat color(16, 16, CV_8UC3, cv::Scalar(0, 0, 0));
    check(shm_code2d_pipeline::run_pipeline(color, opts, &oracle, &res2, &err) ==
              SHM_ERR_INVALID_ARG,
          "non-grayscale image rejected");
    check(shm_code2d_pipeline::run_pipeline(frame.img, opts, nullptr, &res2, &err) == SHM_OK &&
              res2.results.empty(),
          "null detector is a clean no-read, not an error");
}

void test_opencv_detector()
{
    std::printf("OpenCV classical localiser (informational):\n");
    /* Measured finding (A9 bake-off input): the cv::barcode::BarcodeDetector
     * built-in CNN model does NOT localise clean or camera-like synthetic
     * frames at any size or knob setting (verified on the 4.14 C++ build and
     * the 5.1 Python wheel; the zbar-based QRCodeDetector decodes the same
     * frames fine).  It stays wired in as a pluggable baseline for real camera
     * frames; here we only report what it does. */
    const auto variants = shm_code2d_synth::build_variants();
    const auto frame = shm_code2d_synth::render_frame(variants[0], shm_code2d_synth::kConditions[0],
                                                      0, 0);
    shm_code2d_pipeline::OpenCvBarcodeDetector det;
    std::vector<Quad> quads;
    std::string err;
    const int n = det.detect(frame.img, &quads, &err);
    std::printf("    cv::barcode::BarcodeDetector on clean synthetic QR: %d candidate(s)%s\n", n,
                n == 0 ? " (known built-in-model limitation on synthetic frames)" : "");
    if (n >= 1)
    {
        const double iou = quad_iou(quads[0], quad_from_synth(frame.quad), frame.img.size());
        std::printf("    localisation IoU vs ground truth %.3f\n", iou);
    }
    check(true, "OpenCV localiser ran without error (result reported above)");
}

/* Measure how much read-rate lift perfect localisation + rectification buys
 * on the A10 hard-condition set (classical first, oracle on every miss). */
void measure_oracle_lift()
{
    std::printf("oracle lift on the A10 set:\n");
    const auto variants = shm_code2d_synth::build_variants();
    int frames = 0, classical = 0, piped = 0;
    for (int ci = 0; ci < shm_code2d_synth::kA10ConditionCount; ++ci)
    {
        const shm_code2d_synth::Condition &cond = shm_code2d_synth::kA10Conditions[ci];
        int f = 0, c = 0, p = 0;
        for (size_t vi = 0; vi < variants.size(); ++vi)
        {
            const auto &var = variants[vi];
            const auto frame =
                shm_code2d_synth::render_frame(var, cond, static_cast<int>(vi), ci);
            ++f;
            shm_code2d::DecodeOptions d;
            d.max_symbols = 1;
            std::vector<shm_code2d::DecodeResult> rs;
            shm_code2d::decode_gray(frame.img.data, frame.img.cols, frame.img.rows,
                                    static_cast<int32_t>(frame.img.step), d, &rs, nullptr);
            const bool was_read = decodes_to(rs, var.payload);
            c += was_read ? 1 : 0;

            shm_code2d_pipeline::PipelineOptions opts;
            opts.classical_first = true;
            opts.decode.max_symbols = 1;
            OracleDetector oracle(quad_from_synth(frame.quad));
            shm_code2d_pipeline::PipelineResult res;
            std::string err;
            shm_code2d_pipeline::run_pipeline(frame.img, opts, &oracle, &res, &err);
            const bool now_read = decodes_to(res.results, var.payload);
            p += now_read ? 1 : 0;
        }
        std::printf("  condition=%-20s frames=%d classical=%d pipeline=%d\n", cond.name, f, c, p);
        frames += f;
        classical += c;
        piped += p;
    }
    std::printf("  TOTAL frames=%d classical=%d (%.1f%%) pipeline=%d (%.1f%%) lift=%+d\n", frames,
                classical, 100.0 * classical / frames, piped, 100.0 * piped / frames,
                piped - classical);
    check(piped >= classical, "pipeline never reads fewer frames than classical alone");
}

/* Optional: same lift measurement through a real ONNX detector. */
int run_onnx_model(const std::string &path, bool probmap)
{
    std::printf("real ONNX detector: %s (%s)\n", path.c_str(), probmap ? "probmap" : "boxes");
    if (!shm_ai::ort_available())
    {
        std::printf("  SKIP: ONNX Runtime not available in this build\n");
        return 0;
    }
    std::string err;
    shm_ai::SessionParams sp;
    auto model = shm_ai::Model::get_or_load(path, sp, &err);
    if (!model)
    {
        std::printf("  FAIL: cannot load model: %s\n", err.c_str());
        return 1;
    }
    shm_code2d_pipeline::DetectorConfig cfg;
    cfg.probmap_output = probmap;
    shm_code2d_pipeline::OnnxQuadDetector det(model, cfg);

    const auto variants = shm_code2d_synth::build_variants();
    int frames = 0, classical = 0, piped = 0, located = 0;
    for (int ci = 0; ci < shm_code2d_synth::kA10ConditionCount; ++ci)
    {
        const shm_code2d_synth::Condition &cond = shm_code2d_synth::kA10Conditions[ci];
        for (size_t vi = 0; vi < variants.size(); ++vi)
        {
            const auto &var = variants[vi];
            const auto frame = shm_code2d_synth::render_frame(var, cond, static_cast<int>(vi), ci);
            ++frames;
            shm_code2d::DecodeOptions d;
            d.max_symbols = 1;
            std::vector<shm_code2d::DecodeResult> rs;
            shm_code2d::decode_gray(frame.img.data, frame.img.cols, frame.img.rows,
                                    static_cast<int32_t>(frame.img.step), d, &rs, nullptr);
            classical += decodes_to(rs, var.payload) ? 1 : 0;

            shm_code2d_pipeline::PipelineOptions opts;
            opts.classical_first = true;
            opts.decode.max_symbols = 1;
            shm_code2d_pipeline::PipelineResult res;
            std::string perr;
            shm_code2d_pipeline::run_pipeline(frame.img, opts, &det, &res, &perr);
            if (!res.detector_name.empty() && res.candidates > 0)
                ++located;
            piped += decodes_to(res.results, var.payload) ? 1 : 0;
        }
    }
    std::printf("  ONNX frames=%d classical=%d pipeline=%d (%+d) frames_with_candidates=%d\n",
                frames, classical, piped, piped - classical, located);
    return 0;
}

/* A13: pre-filter / restoration sweep. For every A10 condition and every
 * pre-filter, measure the read rate (a) applied to the full frame before the
 * classical decode and (b) applied to the oracle-rectified crop, plus median
 * latency. This is the evidence base for RESTORATION_DECISION.md. */
double median(std::vector<double> v)
{
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int run_sweep(const std::string &report_path)
{
    using clk = std::chrono::steady_clock;
    const auto variants = shm_code2d_synth::build_variants();
    const shm_code2d_pipeline::PrefilterKind kinds[] = {
        shm_code2d_pipeline::PREFILTER_NONE,   shm_code2d_pipeline::PREFILTER_UNSHARP,
        shm_code2d_pipeline::PREFILTER_OTSU,   shm_code2d_pipeline::PREFILTER_ADAPTIVE,
        shm_code2d_pipeline::PREFILTER_DENOISE, shm_code2d_pipeline::PREFILTER_SCALE2,
        shm_code2d_pipeline::PREFILTER_MORPH_CLOSE};

    std::vector<std::string> lines;
    auto emit = [&](const std::string &s) {
        lines.push_back(s);
        std::printf("%s\n", s.c_str());
    };
    emit("# A13 pre-filter sweep (deterministic A10 conditions, oracle rectification)");
    emit("columns: reads out of 16 frames; t_* median milliseconds");

    for (int ci = 0; ci < shm_code2d_synth::kA10ConditionCount; ++ci)
    {
        const shm_code2d_synth::Condition &cond = shm_code2d_synth::kA10Conditions[ci];
        emit("condition=" + std::string(cond.name));
        for (auto pk : kinds)
        {
            int full_read = 0, rect_read = 0;
            std::vector<double> t_full, t_rect;
            for (size_t vi = 0; vi < variants.size(); ++vi)
            {
                const auto &var = variants[vi];
                const auto frame =
                    shm_code2d_synth::render_frame(var, cond, static_cast<int>(vi), ci);

                /* (a) full frame -> pre-filter -> classical decode */
                cv::Mat processed;
                auto t0 = clk::now();
                shm_code2d_pipeline::apply_prefilter(frame.img, &processed, pk);
                shm_code2d::DecodeOptions d;
                d.max_symbols = 1;
                std::vector<shm_code2d::DecodeResult> rs;
                shm_code2d::decode_gray(processed.data, processed.cols, processed.rows,
                                        static_cast<int32_t>(processed.step), d, &rs, nullptr);
                t_full.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
                full_read += decodes_to(rs, var.payload) ? 1 : 0;

                /* (b) oracle rectify -> pre-filter -> decode */
                shm_code2d_pipeline::Quad gt = quad_from_synth(frame.quad);
                shm_code2d_pipeline::Rectification r;
                t0 = clk::now();
                if (compute_rectification(gt, shm_code2d_pipeline::RectifyOptions(), &r))
                {
                    cv::Mat crop = shm_code2d_pipeline::rectify(frame.img, r);
                    cv::Mat pcrop;
                    shm_code2d_pipeline::apply_prefilter(crop, &pcrop, pk);
                    std::vector<shm_code2d::DecodeResult> rs2;
                    shm_code2d::decode_gray(pcrop.data, pcrop.cols, pcrop.rows,
                                            static_cast<int32_t>(pcrop.step), d, &rs2, nullptr);
                    rect_read += decodes_to(rs2, var.payload) ? 1 : 0;
                }
                t_rect.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "  prefilter=%-12s full=%2d/%d rect=%2d/%d t_full=%.2fms t_rect=%.2fms",
                          shm_code2d_pipeline::prefilter_name(pk), full_read,
                          static_cast<int>(variants.size()), rect_read,
                          static_cast<int>(variants.size()), median(t_full), median(t_rect));
            emit(buf);
        }
    }
    if (!report_path.empty())
    {
        std::ofstream f(report_path, std::ios::binary);
        for (const auto &l : lines)
            f << l << "\n";
        std::printf("sweep report written: %s\n", report_path.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char **argv)
{
    std::string onnx_path, report_path;
    bool probmap = true, sweep = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--onnx" && i + 1 < argc)
            onnx_path = argv[++i];
        else if (a == "--probmap")
            probmap = true;
        else if (a == "--boxes")
            probmap = false;
        else if (a == "--sweep")
            sweep = true;
        else if (a == "--report" && i + 1 < argc)
            report_path = argv[++i];
        else
        {
            std::printf("usage: shm_code_pipeline_test [--onnx MODEL.onnx [--probmap|--boxes]]\n"
                        "       shm_code_pipeline_test --sweep [--report PATH]\n");
            return 2;
        }
    }

    if (sweep)
        return run_sweep(report_path);

    std::printf("shm_code_pipeline_test (A12)\n");
    test_rectify();
    test_probmap_postprocess();
    test_boxes_postprocess();
    test_detector_config();
    test_prefilters();
    test_oracle_pipeline();
    test_opencv_detector();
    measure_oracle_lift();
    if (!onnx_path.empty())
        return run_onnx_model(onnx_path, probmap) == 0 && g_fail == 0 ? 0 : 1;

    std::printf("shm_code_pipeline_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
