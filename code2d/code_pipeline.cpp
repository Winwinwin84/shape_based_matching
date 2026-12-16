/*
 * code2d/code_pipeline.cpp — Track A phase A12: AI-assisted decode pipeline.
 *
 * Stage chain implementation (see code_pipeline.h for the contract):
 * detector -> perspective rectify -> pre-filter -> zxing ECC decode -> quad
 * mapped back to source coordinates.  Nothing here ever produces text: the only
 * text producer is zxing-cpp, so every returned payload is ECC-validated.
 */
#include "code_pipeline.h"

#include "json.h"
#include "ort_runtime.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/objdetect/barcode.hpp>
#include <opencv2/photo.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <utility>

namespace shm_code2d_pipeline
{

/* ---------------- quad helpers ---------------- */

double quad_area(const Quad &q)
{
    double a = 0.0;
    for (int i = 0; i < 4; ++i)
    {
        const int j = (i + 1) & 3;
        a += static_cast<double>(q.x[i]) * q.y[j] - static_cast<double>(q.x[j]) * q.y[i];
    }
    return std::fabs(a) * 0.5;
}

bool quad_sane(const Quad &q, double min_area)
{
    double lo_x = q.x[0], hi_x = q.x[0], lo_y = q.y[0], hi_y = q.y[0];
    for (int k = 0; k < 4; ++k)
    {
        if (!std::isfinite(q.x[k]) || !std::isfinite(q.y[k]))
            return false;
        lo_x = std::min(lo_x, static_cast<double>(q.x[k]));
        hi_x = std::max(hi_x, static_cast<double>(q.x[k]));
        lo_y = std::min(lo_y, static_cast<double>(q.y[k]));
        hi_y = std::max(hi_y, static_cast<double>(q.y[k]));
    }
    if (hi_x - lo_x < 4.0 || hi_y - lo_y < 4.0)
        return false;
    return quad_area(q) >= min_area;
}

Quad order_quad(const cv::Point2f pts[4])
{
    /* Robust cyclic ordering: sort corners by polar angle about the centroid
     * (image coords, y down -> ascending angle is clockwise), then rotate the
     * cycle so the top-left-most corner is first.  The usual sum/difference
     * corner heuristic degenerates on a 45-degree diamond (tied sums produce
     * a repeated corner and a bow-tie quad), which is a real symbol pose here,
     * so it is not used. */
    const float cx = 0.25f * (pts[0].x + pts[1].x + pts[2].x + pts[3].x);
    const float cy = 0.25f * (pts[0].y + pts[1].y + pts[2].y + pts[3].y);
    int idx[4] = {0, 1, 2, 3};
    std::sort(idx, idx + 4, [&](int a, int b) {
        return std::atan2(pts[a].y - cy, pts[a].x - cx) <
               std::atan2(pts[b].y - cy, pts[b].x - cx);
    });
    int start = 0;
    for (int k = 1; k < 4; ++k)
        if (pts[idx[k]].x + pts[idx[k]].y < pts[idx[start]].x + pts[idx[start]].y)
            start = k;
    Quad q;
    for (int k = 0; k < 4; ++k)
    {
        const cv::Point2f &p = pts[idx[(start + k) % 4]];
        q.x[k] = p.x;
        q.y[k] = p.y;
    }
    return q;
}

/* ---------------- pre-filters ---------------- */

namespace
{
struct PrefilterName
{
    PrefilterKind kind;
    const char *name;
};
const PrefilterName kPrefilterNames[] = {
    {PREFILTER_NONE, "none"},       {PREFILTER_UNSHARP, "unsharp"},
    {PREFILTER_OTSU, "otsu"},       {PREFILTER_ADAPTIVE, "adaptive"},
    {PREFILTER_DENOISE, "denoise"}, {PREFILTER_SCALE2, "scale2"},
    {PREFILTER_MORPH_CLOSE, "morph_close"},
};
} // namespace

const char *prefilter_name(PrefilterKind kind)
{
    for (const auto &p : kPrefilterNames)
        if (p.kind == kind)
            return p.name;
    return "none";
}

bool prefilter_from_name(const std::string &name, PrefilterKind *out)
{
    for (const auto &p : kPrefilterNames)
    {
        if (name == p.name)
        {
            *out = p.kind;
            return true;
        }
    }
    return false;
}

void apply_prefilter(const cv::Mat &in, cv::Mat *out, PrefilterKind kind)
{
    switch (kind)
    {
    case PREFILTER_UNSHARP:
    {
        cv::Mat blur;
        cv::GaussianBlur(in, blur, cv::Size(0, 0), 2.0);
        cv::addWeighted(in, 1.8, blur, -0.8, 0.0, *out);
        break;
    }
    case PREFILTER_OTSU:
        cv::threshold(in, *out, 0.0, 255.0, cv::THRESH_BINARY | cv::THRESH_OTSU);
        break;
    case PREFILTER_ADAPTIVE:
        cv::adaptiveThreshold(in, *out, 255.0, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY,
                              25, 5.0);
        break;
    case PREFILTER_DENOISE:
        cv::fastNlMeansDenoising(in, *out, 10.0f, 7, 21);
        break;
    case PREFILTER_SCALE2:
        cv::resize(in, *out, cv::Size(in.cols * 2, in.rows * 2), 0.0, 0.0, cv::INTER_CUBIC);
        break;
    case PREFILTER_MORPH_CLOSE:
    {
        const cv::Mat kern = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::morphologyEx(in, *out, cv::MORPH_CLOSE, kern);
        break;
    }
    case PREFILTER_NONE:
    default:
        in.copyTo(*out);
        break;
    }
    if (!out->isContinuous())
    {
        cv::Mat cont;
        out->copyTo(cont);
        *out = cont;
    }
}

/* ---------------- OpenCV classical localiser ---------------- */

struct OpenCvBarcodeDetector::Impl
{
    cv::barcode::BarcodeDetector det;
};

OpenCvBarcodeDetector::OpenCvBarcodeDetector() : impl_(std::make_unique<Impl>()) {}
OpenCvBarcodeDetector::~OpenCvBarcodeDetector() = default;

int OpenCvBarcodeDetector::detect(const cv::Mat &gray, std::vector<Quad> *out, std::string *err)
{
    (void)err;
    if (!out)
        return -1;
    out->clear();
    std::vector<cv::Point2f> pts;
    try
    {
        const bool found = impl_->det.detectMulti(gray, pts);
        if (!found || pts.size() < 4)
            return 0;
        const size_t groups = pts.size() / 4;
        for (size_t g = 0; g < groups; ++g)
        {
            const cv::Point2f corners[4] = {pts[g * 4 + 0], pts[g * 4 + 1], pts[g * 4 + 2],
                                            pts[g * 4 + 3]};
            const Quad q = order_quad(corners);
            if (quad_sane(q))
                out->push_back(q);
        }
    }
    catch (const std::exception &e)
    {
        if (err)
            *err = std::string("opencv_barcode: ") + e.what();
        return -1;
    }
    catch (...)
    {
        if (err)
            *err = "opencv_barcode: unknown failure";
        return -1;
    }
    return static_cast<int>(out->size());
}

/* ---------------- detector config ---------------- */

namespace
{
bool json_float(const shm_ai::Json &j, float *dst)
{
    if (!j.is_number())
        return false;
    *dst = static_cast<float>(j.number);
    return true;
}

bool json_bool(const shm_ai::Json &j, bool *dst)
{
    if (!j.is_bool())
        return false;
    *dst = j.boolean;
    return true;
}

bool json_string(const shm_ai::Json &j, std::string *dst)
{
    if (!j.is_string())
        return false;
    *dst = j.string;
    return true;
}

bool json_float3(const shm_ai::Json &j, float *dst)
{
    if (j.is_number())
    {
        dst[0] = dst[1] = dst[2] = static_cast<float>(j.number);
        return true;
    }
    if (!j.is_array() || j.array.size() != 3)
        return false;
    for (int i = 0; i < 3; ++i)
        if (!json_float(j.array[i], &dst[i]))
            return false;
    return true;
}
} // namespace

bool DetectorConfig::from_json(const shm_ai::Json &cfg, std::string *err)
{
    auto bad = [&](const char *key, const char *want) {
        if (err)
            *err = std::string("detector config '") + key + "' must be " + want;
        return false;
    };
    if (!cfg.is_object())
        return bad("detector", "an object");

    const shm_ai::Json *j = nullptr;
    if ((j = cfg.find("input_name")) && !json_string(*j, &input_name))
        return bad("input_name", "a string");
    if ((j = cfg.find("output_name")) && !json_string(*j, &output_name))
        return bad("output_name", "a string");
    if ((j = cfg.find("input_w")))
    {
        float v = 0.0f;
        if (!json_float(*j, &v))
            return bad("input_w", "a number");
        input_w = static_cast<int>(v);
    }
    if ((j = cfg.find("input_h")))
    {
        float v = 0.0f;
        if (!json_float(*j, &v))
            return bad("input_h", "a number");
        input_h = static_cast<int>(v);
    }
    if ((j = cfg.find("input_size")))
    {
        float wh[2] = {0, 0};
        if (!j->is_array() || j->array.size() != 2 || !json_float(j->array[0], &wh[0]) ||
            !json_float(j->array[1], &wh[1]))
            return bad("input_size", "[w, h]");
        input_w = static_cast<int>(wh[0]);
        input_h = static_cast<int>(wh[1]);
    }
    if ((j = cfg.find("mean")) && !json_float3(*j, mean))
        return bad("mean", "a number or [r,g,b]");
    if ((j = cfg.find("std")) && !json_float3(*j, stdv))
        return bad("std", "a number or [r,g,b]");
    if ((j = cfg.find("swap_rb")) && !json_bool(*j, &swap_rb))
        return bad("swap_rb", "a bool");
    if ((j = cfg.find("output_mode")))
    {
        if (!j->is_string())
            return bad("output_mode", "\"probmap\" or \"boxes\"");
        if (j->string == "probmap")
            probmap_output = true;
        else if (j->string == "boxes")
            probmap_output = false;
        else
            return bad("output_mode", "\"probmap\" or \"boxes\"");
    }
    if ((j = cfg.find("box_thresh")) && !json_float(*j, &box_thresh))
        return bad("box_thresh", "a number");
    if ((j = cfg.find("score_thresh")) && !json_float(*j, &score_thresh))
        return bad("score_thresh", "a number");
    if ((j = cfg.find("min_area_frac")) && !json_float(*j, &min_area_frac))
        return bad("min_area_frac", "a number");
    if ((j = cfg.find("max_quads")))
    {
        float v = 0.0f;
        if (!json_float(*j, &v))
            return bad("max_quads", "a number");
        max_quads = static_cast<int>(v);
    }
    if (input_w < 16 || input_h < 16)
    {
        if (err)
            *err = "detector config input_w/input_h must be >= 16";
        return false;
    }
    if (max_quads < 1)
        max_quads = 1;
    if (err)
        err->clear();
    return true;
}

/* ---------------- ONNX detector ---------------- */

struct OnnxQuadDetector::Impl
{
    std::shared_ptr<const shm_ai::Model> model;
    DetectorConfig cfg;
};

OnnxQuadDetector::OnnxQuadDetector(std::shared_ptr<const shm_ai::Model> model,
                                   const DetectorConfig &cfg)
    : impl_(std::make_unique<Impl>())
{
    impl_->model = std::move(model);
    impl_->cfg = cfg;
}

OnnxQuadDetector::~OnnxQuadDetector() = default;

void OnnxQuadDetector::quads_from_probmap(const cv::Mat &probmap_f32, const DetectorConfig &cfg,
                                          const cv::Size &image_size, std::vector<Quad> *out)
{
    out->clear();
    if (probmap_f32.empty() || probmap_f32.type() != CV_32F)
        return;
    cv::Mat bin;
    cv::threshold(probmap_f32, bin, cfg.box_thresh, 1.0, cv::THRESH_BINARY);
    cv::Mat bin8;
    bin.convertTo(bin8, CV_8U, 255.0);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin8, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double map_area = static_cast<double>(probmap_f32.cols) * probmap_f32.rows;
    const double sx = static_cast<double>(image_size.width) / probmap_f32.cols;
    const double sy = static_cast<double>(image_size.height) / probmap_f32.rows;
    std::vector<std::pair<double, Quad>> scored;
    for (const auto &c : contours)
    {
        if (c.size() < 3)
            continue;
        const double area = cv::contourArea(c);
        if (area < cfg.min_area_frac * map_area)
            continue;
        const cv::RotatedRect rr = cv::minAreaRect(c);
        cv::Point2f pts[4];
        rr.points(pts);
        Quad q = order_quad(pts);
        for (int k = 0; k < 4; ++k)
        {
            q.x[k] = std::min<float>(q.x[k] * static_cast<float>(sx),
                                      static_cast<float>(image_size.width));
            q.y[k] = std::min<float>(q.y[k] * static_cast<float>(sy),
                                      static_cast<float>(image_size.height));
        }
        if (!quad_sane(q))
            continue;
        scored.emplace_back(area, q);
    }
    std::sort(scored.begin(), scored.end(),
              [](const std::pair<double, Quad> &a, const std::pair<double, Quad> &b) {
                  return a.first > b.first;
              });
    for (size_t i = 0; i < scored.size() && static_cast<int>(i) < cfg.max_quads; ++i)
        out->push_back(scored[i].second);
}

void OnnxQuadDetector::quads_from_boxes(const float *rows, size_t count, size_t stride,
                                        const DetectorConfig &cfg, const cv::Size &input_size,
                                        const cv::Size &image_size, std::vector<Quad> *out)
{
    out->clear();
    if (!rows || count == 0 || stride < 5)
        return;
    const double sx = static_cast<double>(image_size.width) / input_size.width;
    const double sy = static_cast<double>(image_size.height) / input_size.height;
    const double min_area =
        cfg.min_area_frac * static_cast<double>(image_size.width) * image_size.height;
    std::vector<std::pair<float, Quad>> scored;
    for (size_t i = 0; i < count; ++i)
    {
        const float *r = rows + i * stride;
        const float score = r[4];
        if (score < cfg.score_thresh)
            continue;
        const float x0 = r[0] * static_cast<float>(sx);
        const float y0 = r[1] * static_cast<float>(sy);
        const float x1 = r[2] * static_cast<float>(sx);
        const float y1 = r[3] * static_cast<float>(sy);
        const cv::Point2f pts[4] = {{std::min(x0, x1), std::min(y0, y1)},
                                    {std::max(x0, x1), std::min(y0, y1)},
                                    {std::max(x0, x1), std::max(y0, y1)},
                                    {std::min(x0, x1), std::max(y0, y1)}};
        Quad q = order_quad(pts);
        if (!quad_sane(q))
            continue;
        if (quad_area(q) < min_area)
            continue;
        scored.emplace_back(score, q);
    }
    std::sort(scored.begin(), scored.end(),
              [](const std::pair<float, Quad> &a, const std::pair<float, Quad> &b) {
                  return a.first > b.first;
              });
    for (size_t i = 0; i < scored.size() && static_cast<int>(i) < cfg.max_quads; ++i)
        out->push_back(scored[i].second);
}

int OnnxQuadDetector::detect(const cv::Mat &gray, std::vector<Quad> *out, std::string *err)
{
    if (!out)
        return -1;
    out->clear();
    if (!impl_->model)
    {
        if (err)
            *err = "onnx detector: no model loaded";
        return -1;
    }
    const DetectorConfig &cfg = impl_->cfg;
    if (impl_->model->input_names().empty() || impl_->model->output_names().empty())
    {
        if (err)
            *err = "onnx detector: model has no inputs/outputs";
        return -1;
    }
    const std::string in_name =
        cfg.input_name.empty() ? impl_->model->input_names().front() : cfg.input_name;
    const std::string out_name =
        cfg.output_name.empty() ? impl_->model->output_names().front() : cfg.output_name;

    cv::Mat resized, bgr;
    cv::resize(gray, resized, cv::Size(cfg.input_w, cfg.input_h));
    cv::cvtColor(resized, bgr, cv::COLOR_GRAY2BGR);
    if (cfg.swap_rb)
        cv::cvtColor(bgr, bgr, cv::COLOR_BGR2RGB);

    const size_t plane = static_cast<size_t>(cfg.input_w) * cfg.input_h;
    std::vector<float> data(3 * plane);
    for (int y = 0; y < cfg.input_h; ++y)
    {
        const cv::Vec3b *row = bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < cfg.input_w; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                const float v = row[x][c] / 255.0f;
                data[static_cast<size_t>(c) * plane + static_cast<size_t>(y) * cfg.input_w + x] =
                    (v - cfg.mean[c]) / (cfg.stdv[c] == 0.0f ? 1.0f : cfg.stdv[c]);
            }
        }
    }

    std::vector<shm_ai::Tensor> inputs;
    inputs.push_back(shm_ai::Tensor::floats(in_name, {1, 3, cfg.input_h, cfg.input_w},
                                            std::move(data)));
    std::vector<shm_ai::Tensor> outputs;
    if (!impl_->model->run(inputs, outputs, err))
        return -1;

    const shm_ai::Tensor *want = nullptr;
    for (const auto &t : outputs)
    {
        if (t.name == out_name)
        {
            want = &t;
            break;
        }
    }
    if (!want && !outputs.empty())
        want = &outputs.front();
    if (!want)
    {
        if (err)
            *err = "onnx detector: model produced no output";
        return -1;
    }
    if (want->type != shm_ai::TensorType::Float32)
    {
        if (err)
            *err = "onnx detector: output tensor is not float32";
        return -1;
    }

    const std::vector<int64_t> &shape = want->shape;
    const float *base = reinterpret_cast<const float *>(want->bytes.data());
    const size_t avail = want->bytes.size() / sizeof(float);

    if (cfg.probmap_output)
    {
        int h = 0, w = 0;
        if (shape.size() == 4)
        {
            h = static_cast<int>(shape[2]);
            w = static_cast<int>(shape[3]);
        }
        else if (shape.size() == 3)
        {
            h = static_cast<int>(shape[1]);
            w = static_cast<int>(shape[2]);
        }
        if (h <= 0 || w <= 0 || static_cast<size_t>(h) * w > avail)
        {
            if (err)
                *err = "onnx detector: probmap output shape is not usable";
            return -1;
        }
        cv::Mat map(h, w, CV_32F, const_cast<float *>(base));
        quads_from_probmap(map.clone(), cfg, gray.size(), out);
    }
    else
    {
        size_t count = 0, stride = 0;
        if (shape.size() == 3)
        {
            count = static_cast<size_t>(shape[1]);
            stride = static_cast<size_t>(shape[2]);
        }
        else if (shape.size() == 2)
        {
            count = static_cast<size_t>(shape[0]);
            stride = static_cast<size_t>(shape[1]);
        }
        if (stride < 5 || count * stride > avail)
        {
            if (err)
                *err = "onnx detector: boxes output shape is not usable";
            return -1;
        }
        quads_from_boxes(base, count, stride, cfg, cv::Size(cfg.input_w, cfg.input_h),
                         gray.size(), out);
    }
    return static_cast<int>(out->size());
}

/* ---------------- rectification ---------------- */

bool compute_rectification(const Quad &q, const RectifyOptions &opt, Rectification *out)
{
    if (!out || !quad_sane(q))
        return false;
    const int S = std::max(32, opt.out_px);
    const int m = std::max(4, static_cast<int>(std::lround(opt.quiet_frac * S)));
    const cv::Point2f src[4] = {{q.x[0], q.y[0]}, {q.x[1], q.y[1]}, {q.x[2], q.y[2]},
                                {q.x[3], q.y[3]}};
    const cv::Point2f dst[4] = {
        {static_cast<float>(m), static_cast<float>(m)},
        {static_cast<float>(S + m), static_cast<float>(m)},
        {static_cast<float>(S + m), static_cast<float>(S + m)},
        {static_cast<float>(m), static_cast<float>(S + m)},
    };
    out->H = cv::getPerspectiveTransform(src, dst);
    out->Hinv = cv::getPerspectiveTransform(dst, src);
    out->rect_size = cv::Size(S + 2 * m, S + 2 * m);
    out->symbol_rect = cv::Rect2f(static_cast<float>(m), static_cast<float>(m),
                                  static_cast<float>(S), static_cast<float>(S));
    return true;
}

cv::Mat rectify(const cv::Mat &gray, const Rectification &r)
{
    cv::Mat out;
    cv::warpPerspective(gray, out, r.H, r.rect_size, cv::INTER_CUBIC, cv::BORDER_CONSTANT,
                        cv::Scalar(255));
    return out;
}

cv::Point2f map_back(const Rectification &r, const cv::Point2f &p)
{
    const cv::Mat &M = r.Hinv;
    const double w = M.at<double>(2, 0) * p.x + M.at<double>(2, 1) * p.y + M.at<double>(2, 2);
    if (std::fabs(w) < 1e-12)
        return p;
    const double x = M.at<double>(0, 0) * p.x + M.at<double>(0, 1) * p.y + M.at<double>(0, 2);
    const double y = M.at<double>(1, 0) * p.x + M.at<double>(1, 1) * p.y + M.at<double>(1, 2);
    return cv::Point2f(static_cast<float>(x / w), static_cast<float>(y / w));
}

/* ---------------- pipeline ---------------- */

namespace
{
bool has_payload(const std::vector<shm_code2d::DecodeResult> &v, const std::string &text)
{
    for (const auto &r : v)
        if (r.text == text)
            return true;
    return false;
}
} // namespace

int run_pipeline(const cv::Mat &gray, const PipelineOptions &opts, IDetector *detector,
                 PipelineResult *out, std::string *err) noexcept
{
    if (!out)
        return SHM_ERR_INVALID_ARG;
    out->results.clear();
    out->used_ai_stage = false;
    out->candidates = 0;
    out->detector_name.clear();
    out->note.clear();
    try
    {
        if (gray.empty() || gray.type() != CV_8UC1)
        {
            if (err)
                *err = "pipeline: gray must be a non-empty 8-bit single-channel image";
            return SHM_ERR_INVALID_ARG;
        }
        const int max_symbols = std::max(1, opts.decode.max_symbols);

        if (!opts.ai_only && opts.classical_first)
        {
            std::vector<shm_code2d::DecodeResult> direct;
            std::string derr;
            const int rc = shm_code2d::decode_gray(gray.data, gray.cols, gray.rows,
                                                   static_cast<int32_t>(gray.step), opts.decode,
                                                   &direct, &derr);
            if (rc != SHM_OK)
            {
                if (err)
                    *err = derr.empty() ? "pipeline: classical decode failed" : derr;
                return rc;
            }
            if (!direct.empty())
            {
                out->results = std::move(direct);
                out->note = "classical";
                return SHM_OK;
            }
        }

        if (!detector)
        {
            out->note = "no detector available";
            return SHM_OK;
        }
        out->detector_name = detector->name();

        std::vector<Quad> quads;
        const int found = detector->detect(gray, &quads, err);
        if (found < 0)
            return SHM_ERR_INTERNAL;
        out->candidates = std::min(static_cast<int>(quads.size()), opts.max_candidates);

        for (int i = 0; i < out->candidates; ++i)
        {
            if (static_cast<int>(out->results.size()) >= max_symbols)
                break;
            Rectification r;
            if (!compute_rectification(quads[i], opts.rectify, &r))
                continue;
            cv::Mat crop = rectify(gray, r);
            cv::Mat processed;
            apply_prefilter(crop, &processed, opts.prefilter);

            shm_code2d::DecodeOptions sub = opts.decode;
            sub.max_symbols = 1;
            sub.roi_x = sub.roi_y = sub.roi_width = sub.roi_height = 0;

            std::vector<shm_code2d::DecodeResult> crops;
            std::string cerr;
            const int rc = shm_code2d::decode_gray(processed.data, processed.cols, processed.rows,
                                                   static_cast<int32_t>(processed.step), sub,
                                                   &crops, &cerr);
            if (rc != SHM_OK)
                continue;
            for (auto &res : crops)
            {
                if (has_payload(out->results, res.text))
                    continue;
                for (int k = 0; k < 4; ++k)
                {
                    const cv::Point2f src =
                        map_back(r, cv::Point2f(static_cast<float>(res.quad[k].x),
                                                static_cast<float>(res.quad[k].y)));
                    res.quad[k].x = src.x;
                    res.quad[k].y = src.y;
                }
                out->results.push_back(res);
                out->used_ai_stage = true;
                if (static_cast<int>(out->results.size()) >= max_symbols)
                    break;
            }
        }
        if (out->note.empty())
            out->note = out->used_ai_stage ? "ai_stage" : "not_read";
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        if (err)
            *err = std::string("pipeline: ") + (e.what() ? e.what() : "internal error");
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        if (err)
            *err = "pipeline: unknown internal error";
        return SHM_ERR_INTERNAL;
    }
}

} // namespace shm_code2d_pipeline
