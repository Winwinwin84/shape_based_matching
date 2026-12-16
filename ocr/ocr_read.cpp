/* ocr/ocr_read.cpp — B7 implementation. See ocr_read.h for the contract. */
#include "ocr_read.h"
#include "json.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace shm_ocr
{
namespace
{
/* Canonical TL,TR,BR,BL order (cv2.boxPoints order is arbitrary) — must match
 * order_quad() in ocr/bench/ocr_pipeline.py. */
void order_quad(const float in[8], float out[8])
{
    float s[4], d[4];
    for (int i = 0; i < 4; i++)
    {
        s[i] = in[2 * i] + in[2 * i + 1];
        d[i] = in[2 * i] - in[2 * i + 1];
    }
    int tl = (int) (std::min_element(s, s + 4) - s);
    int tr = (int) (std::max_element(d, d + 4) - d);
    int br = (int) (std::max_element(s, s + 4) - s);
    int bl = (int) (std::min_element(d, d + 4) - d);
    const int idx[4] = {tl, tr, br, bl};
    for (int i = 0; i < 4; i++)
    {
        out[2 * i] = in[2 * idx[i]];
        out[2 * i + 1] = in[2 * idx[i] + 1];
    }
}

} // namespace

std::shared_ptr<const Engine> Engine::create(const shm_ai::ModelPackage &pkg,
                                             const shm_ai::SessionParams &sp, std::string *err)
{
    auto fail = [&](const std::string &m) -> std::shared_ptr<const Engine> {
        if (err)
            *err = m;
        return nullptr;
    };

    auto eng = std::shared_ptr<Engine>(new Engine());
    Config &cfg = eng->cfg_;

    /* optional "ocr" config object in the manifest */
    const shm_ai::Json *oc = pkg.config.find("ocr");
    if (oc && oc->is_object())
    {
        auto get_str = [&](const char *key, std::string &dst) -> bool {
            const shm_ai::Json *j = oc->find(key);
            if (!j)
                return true;
            if (!j->is_string())
                return false;
            dst = j->string;
            return true;
        };
        auto get_num = [&](const char *key, double &dst) -> bool {
            const shm_ai::Json *j = oc->find(key);
            if (!j)
                return true;
            if (!j->is_number())
                return false;
            dst = j->number;
            return true;
        };
        double v = 0;
        bool ok = get_str("det_file", cfg.det_file) && get_str("det_input", cfg.det_input) &&
                  get_str("det_output", cfg.det_output) && get_str("rec_file", cfg.rec_file) &&
                  get_str("rec_input", cfg.rec_input) && get_str("rec_output", cfg.rec_output) &&
                  get_str("charset", cfg.charset) && get_num("max_side", v);
        if (ok && v)
            cfg.max_side = (int32_t) v;
        v = 0;
        ok = ok && get_num("prob_thresh", v);
        if (ok && v)
            cfg.prob_thresh = (float) v;
        v = 0;
        ok = ok && get_num("min_box_px", v);
        if (ok && v)
            cfg.min_box_px = (int32_t) v;
        v = 0;
        ok = ok && get_num("rec_h", v);
        if (ok && v)
            cfg.rec_h = (int32_t) v;
        v = 0;
        ok = ok && get_num("rec_w_max", v);
        if (ok && v)
            cfg.rec_w_max = (int32_t) v;
        if (!ok)
            return fail("ocr config: bad type for a key");
    }

    if (cfg.charset.empty())
        return fail("ocr config: charset missing or empty");
    if (cfg.max_side < 64 || cfg.rec_h < 16 || cfg.rec_w_max < cfg.rec_h)
        return fail("ocr config: out-of-range sizes");

    std::string e;
    eng->det_ = shm_ai::Model::get_or_load(pkg.resolve_file(cfg.det_file), sp, &e);
    if (!eng->det_)
        return fail("det model: " + e);
    eng->rec_ = shm_ai::Model::get_or_load(pkg.resolve_file(cfg.rec_file), sp, &e);
    if (!eng->rec_)
        return fail("rec model: " + e);

    return std::shared_ptr<const Engine>(std::move(eng));
}

bool Engine::read(const cv::Mat &bgr, std::vector<Line> &out, std::string *err) const
{
    out.clear();
    auto fail = [&](const std::string &m) -> bool {
        if (err)
            *err = m;
        return false;
    };
    if (bgr.empty())
        return fail("read: empty image");
    cv::Mat img = bgr;
    if (img.channels() == 1)
        cv::cvtColor(img, img, cv::COLOR_GRAY2BGR);
    if (img.channels() != 3)
        return fail("read: need 1- or 3-channel 8-bit image");

    /* ---- detection stage ---- */
    const int h = img.rows, w = img.cols;
    double scale = std::min(1.0, (double) cfg_.max_side / std::max(h, w));
    int rh = std::max(16, (int) (h * scale) / 16 * 16);
    int rw = std::max(16, (int) (w * scale) / 16 * 16);
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(rw, rh));
    std::vector<float> blob((size_t) 3 * rh * rw);
    for (int y = 0; y < rh; y++)
        for (int x = 0; x < rw; x++)
        {
            const cv::Vec3b &px = resized.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; c++)
                blob[(size_t) c * rh * rw + (size_t) y * rw + x] = (px[c] / 255.0f - 0.5f) / 0.5f;
        }
    std::vector<shm_ai::Tensor> ins {shm_ai::Tensor::floats(cfg_.det_input, {1, 3, rh, rw}, blob)};
    std::vector<shm_ai::Tensor> outs;
    if (!det_->run(ins, outs, err))
        return false;
    if (outs.size() != 1 || outs[0].shape.size() != 4)
        return fail("det: unexpected output");
    const int ph = (int) outs[0].shape[2], pw = (int) outs[0].shape[3];
    if (outs[0].bytes.size() != (size_t) ph * pw * sizeof(float))
        return fail("det: output size mismatch");
    cv::Mat prob(ph, pw, CV_32FC1, outs[0].bytes.data());

    cv::Mat mask;
    cv::compare(prob, cv::Scalar(cfg_.prob_thresh), mask, cv::CMP_GT); // CV_8U 0/255
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double sx = (double) w / rw, sy = (double) h / rh;
    std::vector<std::pair<float, std::array<float, 8>>> boxes;
    for (const auto &cnt : contours)
    {
        if (cnt.size() < 4)
            continue;
        cv::RotatedRect rr = cv::minAreaRect(cnt);
        if (rr.size.width * sx < cfg_.min_box_px || rr.size.height * sy < cfg_.min_box_px)
            continue;
        cv::Point2f pts[4];
        rr.points(pts);
        float raw[8];
        for (int i = 0; i < 4; i++)
        {
            raw[2 * i] = pts[i].x * sx;
            raw[2 * i + 1] = pts[i].y * sy;
        }
        std::array<float, 8> q;
        order_quad(raw, q.data());
        float cy = (q[1] + q[3] + q[5] + q[7]) / 4.0f;
        float cx = (q[0] + q[2] + q[4] + q[6]) / 4.0f;
        boxes.emplace_back((float) ((int) cy / 16) * 16.0f + cx / 100000.0f, q);
    }
    std::sort(boxes.begin(), boxes.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    /* ---- recognition stage ---- */
    for (auto &entry : boxes)
    {
        const float *q = entry.second.data();
        float bw = std::max(std::hypot(q[2] - q[0], q[3] - q[1]), std::hypot(q[4] - q[6], q[5] - q[7]));
        float bh = std::max(std::hypot(q[6] - q[0], q[7] - q[1]), std::hypot(q[2] - q[4], q[3] - q[5]));
        if (bh < 1.0f)
            continue;
        int rw_rec = (int) std::ceil(cfg_.rec_h * bw / bh);
        rw_rec = std::min(cfg_.rec_w_max, std::max(8, (rw_rec + 7) / 8 * 8));
        cv::Point2f src[4] {{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}};
        cv::Point2f dst[4] {cv::Point2f(0, 0), cv::Point2f((float) rw_rec, 0),
                            cv::Point2f((float) rw_rec, (float) cfg_.rec_h), cv::Point2f(0, (float) cfg_.rec_h)};
        cv::Mat m = cv::getPerspectiveTransform(src, dst), crop;
        cv::warpPerspective(img, crop, m, cv::Size(rw_rec, cfg_.rec_h));

        std::vector<float> rblob((size_t) 3 * cfg_.rec_h * rw_rec);
        for (int y = 0; y < cfg_.rec_h; y++)
            for (int x = 0; x < rw_rec; x++)
            {
                const cv::Vec3b &px = crop.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; c++)
                    rblob[(size_t) c * cfg_.rec_h * rw_rec + (size_t) y * rw_rec + x] =
                        (px[c] / 255.0f - 0.5f) / 0.5f;
            }
        std::vector<shm_ai::Tensor> rins {
            shm_ai::Tensor::floats(cfg_.rec_input, {1, 3, cfg_.rec_h, rw_rec}, rblob)};
        std::vector<shm_ai::Tensor> routs;
        if (!rec_->run(rins, routs, err))
            return false;
        if (routs.size() != 1 || routs[0].shape.size() != 3)
            return fail("rec: unexpected output");
        const int T = (int) routs[0].shape[1], NC = (int) routs[0].shape[2];
        if (routs[0].bytes.size() != (size_t) T * NC * sizeof(float))
            return fail("rec: output size mismatch");
        const float *lg = reinterpret_cast<const float *>(routs[0].bytes.data());

        /* greedy CTC decode; conf = mean softmax prob of emitted chars */
        Line line;
        double conf_sum = 0.0;
        int emitted = 0, prev = -1;
        for (int t = 0; t < T; t++)
        {
            const float *row = lg + (size_t) t * NC;
            int best = 0;
            float bestv = row[0];
            for (int c = 1; c < NC; c++)
                if (row[c] > bestv)
                    bestv = row[c], best = c;
            if (best != prev && best != 0)
            {
                double mx = -1e30;
                for (int c = 0; c < NC; c++)
                    mx = std::max(mx, (double) row[c]);
                double sum = 0.0;
                for (int c = 0; c < NC; c++)
                    sum += std::exp(row[c] - mx);
                conf_sum += std::exp(row[best] - mx) / sum;
                emitted++;
                size_t ci = (size_t) best - 1;
                if (ci < cfg_.charset.size())
                    line.text.push_back(cfg_.charset[ci]);
            }
            prev = best;
        }
        if (emitted == 0)
            continue;
        line.conf = (float) (conf_sum / emitted);
        std::memcpy(line.quad, q, sizeof(line.quad));
        out.push_back(std::move(line));
    }
    return true;
}

/* ---- process-wide engine cache ---- */
std::shared_ptr<const Engine> engine_for(const std::shared_ptr<const shm_ai::ModelPackage> &pkg,
                                         const shm_ai::SessionParams &sp, std::string *err)
{
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<const Engine>> cache;
    if (!pkg)
    {
        if (err)
            *err = "engine_for: null package";
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    std::string key = pkg->dir + "|" + pkg->manifest_sha256;
    auto it = cache.find(key);
    if (it != cache.end())
        return it->second;
    auto eng = Engine::create(*pkg, sp, err);
    if (eng)
        cache.emplace(key, eng);
    return eng;
}
} // namespace shm_ocr
