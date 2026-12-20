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

/* Perspective-crop a quad (TL,TR,BR,BL px) to the rec input size; width is
 * rounded up to a multiple of 8 and capped. Shared by rec_logits and embed. */
bool crop_line(const cv::Mat &img, const Config &cfg, const float quad[8], cv::Mat &crop,
               int *rw_out, std::string *err)
{
    const float *q = quad;
    float bw = std::max(std::hypot(q[2] - q[0], q[3] - q[1]), std::hypot(q[4] - q[6], q[5] - q[7]));
    float bh = std::max(std::hypot(q[6] - q[0], q[7] - q[1]), std::hypot(q[2] - q[4], q[3] - q[5]));
    if (bh < 1.0f)
    {
        if (err)
            *err = "rec: degenerate quad";
        return false;
    }
    int rw_rec = (int) std::ceil(cfg.rec_h * bw / bh);
    rw_rec = std::min(cfg.rec_w_max, std::max(8, (rw_rec + 7) / 8 * 8));
    cv::Point2f src[4] {{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}};
    cv::Point2f dst[4] {cv::Point2f(0, 0), cv::Point2f((float) rw_rec, 0),
                        cv::Point2f((float) rw_rec, (float) cfg.rec_h), cv::Point2f(0, (float) cfg.rec_h)};
    cv::Mat m = cv::getPerspectiveTransform(src, dst);
    cv::warpPerspective(img, crop, m, cv::Size(rw_rec, cfg.rec_h));
    *rw_out = rw_rec;
    return true;
}

/* Upright-warp a quad and return its smoothed ink row profile (for split). */
void quad_ink_profile(const cv::Mat &img, const float q[8], cv::Mat &up,
                      std::vector<double> &prof)
{
    float bw = std::max(std::hypot(q[2] - q[0], q[3] - q[1]), std::hypot(q[4] - q[6], q[5] - q[7]));
    float bh = std::max(std::hypot(q[6] - q[0], q[7] - q[1]), std::hypot(q[2] - q[4], q[3] - q[5]));
    int W = std::max(4, (int) std::lround(bw)), H = std::max(4, (int) std::lround(bh));
    cv::Point2f src[4] {{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}};
    cv::Point2f dst[4] {{0, 0}, {(float) W, 0}, {(float) W, (float) H}, {0, (float) H}};
    cv::warpPerspective(img, up, cv::getPerspectiveTransform(src, dst), cv::Size(W, H));
    cv::Mat g, th;
    cv::cvtColor(up, g, cv::COLOR_BGR2GRAY);
    cv::threshold(g, th, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (cv::countNonZero(th) > (int) (th.total() / 2)) // white = background -> invert
        th = 255 - th;
    std::vector<double> raw(H, 0.0);
    for (int y = 0; y < H; y++)
        raw[y] = cv::countNonZero(th.row(y));
    prof.assign(H, 0.0);
    for (int y = 0; y < H; y++)
    {
        double s = 0.0;
        int n = 0;
        for (int d = -1; d <= 1; d++)
        {
            int yy = y + d;
            if (yy >= 0 && yy < H)
                s += raw[yy], n++;
        }
        prof[y] = s / n;
    }
}

/* Count ink runs in a smoothed row profile: ink segments above thr_frac of the
 * peak, separated by gaps of >= max(2, H/25) rows whose floor also dips below
 * depth_frac of the peak. Dot-matrix glyphs have shallow intra-glyph gaps;
 * the depth requirement keeps them from counting as line breaks. */
int count_ink_runs(const std::vector<double> &prof, double thr_frac, double depth_frac)
{
    const int H = (int) prof.size();
    double peak = 0.0;
    for (double v : prof)
        peak = std::max(peak, v);
    if (peak <= 0.0)
        return 1;
    const double thr = thr_frac * peak;
    const int min_valley = std::max(2, H / 25);
    std::vector<std::pair<int, int>> segs; /* ink segments [first,last] */
    int start = -1, end = -1, below = 0;
    for (int y = 0; y < H; y++)
    {
        if (prof[y] > thr)
        {
            if (start < 0)
                start = y;
            end = y;
            below = 0;
        }
        else if (++below >= min_valley && start >= 0)
        {
            segs.push_back({start, end});
            start = -1;
        }
    }
    if (start >= 0)
        segs.push_back({start, end});
    if (segs.empty())
        return 1;
    int runs = 1;
    for (size_t i = 1; i < segs.size(); i++)
    {
        double vmin = peak;
        for (int y = segs[i - 1].second; y <= segs[i].first; y++)
            vmin = std::min(vmin, prof[y]);
        if (vmin < depth_frac * peak)
            runs++;
    }
    return std::max(1, runs);
}

/* Split a quad into horizontal line bands at ink valleys. exp_h is the expected
 * single-line height (0 = unknown, fall back to aspect ratio). Returns the box
 * unchanged when it is not a merged multi-line box. */
void split_quad_bands(const cv::Mat &img, const float q[8], float exp_h,
                      std::vector<std::array<float, 8>> &out)
{
    cv::Mat up;
    std::vector<double> prof;
    quad_ink_profile(img, q, up, prof);
    const int H = up.rows, W = up.cols;
    const int k_runs = count_ink_runs(prof, 0.45, 0.20);
    int k = 0;
    if (exp_h > 8.0f && H >= 1.6f * exp_h)
        k = std::max(2, (int) std::lround(H / exp_h));
    else if (exp_h <= 8.0f && k_runs >= 2 && H >= 2 * k_runs * 12)
        k = std::min(4, k_runs); /* no single-line reference: count deep ink valleys */
    else if (exp_h <= 8.0f && H > W) // legacy fallback: taller-than-wide box = 2 lines
        k = 2;
    std::array<float, 8> whole {q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]};
    if (k < 2)
    {
        out.push_back(whole);
        return;
    }
    std::vector<int> cuts {0};
    for (int j = 1; j < k; j++)
    {
        int c0 = j * H / k;
        int lo = std::max(1, c0 - H / (2 * k)), hi = std::min(H - 1, c0 + H / (2 * k));
        int best = lo;
        for (int y = lo; y < hi; y++)
            if (prof[y] < prof[best])
                best = y;
        cuts.push_back(best);
    }
    cuts.push_back(H);
    auto lerp = [](float ax, float ay, float bx, float by, float f) {
        return std::array<float, 2> {ax + f * (bx - ax), ay + f * (by - ay)};
    };
    for (size_t i = 0; i + 1 < cuts.size(); i++)
    {
        int a = cuts[i], b = cuts[i + 1];
        if (b - a < 12)
            continue;
        float f0 = (float) a / H, f1 = (float) b / H;
        auto TL = lerp(q[0], q[1], q[6], q[7], f0);
        auto TR = lerp(q[2], q[3], q[4], q[5], f0);
        auto BR = lerp(q[2], q[3], q[4], q[5], f1);
        auto BL = lerp(q[0], q[1], q[6], q[7], f1);
        out.push_back({TL[0], TL[1], TR[0], TR[1], BR[0], BR[1], BL[0], BL[1]});
    }
    if (out.empty())
        out.push_back(whole);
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
                  get_str("charset", cfg.charset) && get_str("embed_file", cfg.embed_file) &&
                  get_str("embed_input", cfg.embed_input) && get_str("embed_output", cfg.embed_output) &&
                  get_num("max_side", v);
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
        v = 0;
        ok = ok && get_num("rec_pad", v);
        if (ok && v)
            cfg.rec_pad = (int32_t) v;
        v = 0;
        ok = ok && get_num("rec_tail_trim", v);
        if (ok && v)
            cfg.rec_tail_trim = (float) v;
        v = 0;
        ok = ok && get_num("rec_verify_margin", v);
        if (ok && v)
            cfg.rec_verify_margin = (float) v;
        v = 0;
        ok = ok && get_num("box_thresh", v);
        if (ok && v)
            cfg.box_thresh = (float) v;
        v = 0;
        ok = ok && get_num("unclip", v);
        if (ok && v >= 0.0)
            cfg.unclip = (float) v;
        {
            const shm_ai::Json *j = oc->find("rec_probs");
            if (j && j->is_bool())
                cfg.rec_probs = j->boolean;
            else if (j && j->is_number())
                cfg.rec_probs = j->number != 0;
        }
        {
            const shm_ai::Json *j = oc->find("split_lines");
            if (j && j->is_bool())
                cfg.split_lines = j->boolean;
            else if (j && j->is_number())
                cfg.split_lines = j->number != 0;
        }
        if (!ok)
            return fail("ocr config: bad type for a key");
    }

    if (cfg.charset.empty())
        return fail("ocr config: charset missing or empty");
    if (cfg.max_side < 64 || cfg.rec_h < 16 || cfg.rec_w_max < cfg.rec_h)
        return fail("ocr config: out-of-range sizes");
    if (cfg.rec_pad < 0 || cfg.rec_pad > 128)
        return fail("ocr config: rec_pad out of range");
    if (cfg.rec_tail_trim < 0.0f || cfg.rec_tail_trim > 1.0f)
        return fail("ocr config: rec_tail_trim out of range");
    if (cfg.rec_verify_margin < 0.0f || cfg.rec_verify_margin > 20.0f)
        return fail("ocr config: rec_verify_margin out of range");

    std::string e;
    eng->det_ = shm_ai::Model::get_or_load(pkg.resolve_file(cfg.det_file), sp, &e);
    if (!eng->det_)
        return fail("det model: " + e);
    eng->rec_ = shm_ai::Model::get_or_load(pkg.resolve_file(cfg.rec_file), sp, &e);
    if (!eng->rec_)
        return fail("rec model: " + e);
    if (!cfg.embed_file.empty())
    {
        const std::string path = pkg.resolve_file(cfg.embed_file);
        if (path.empty())
            return fail("embed_file not listed in the package manifest");
        eng->embed_ = shm_ai::Model::get_or_load(path, sp, &e);
        if (!eng->embed_)
            return fail("embed model: " + e);
    }

    return std::shared_ptr<const Engine>(std::move(eng));
}

bool Engine::read(const cv::Mat &bgr, std::vector<Line> &out, std::string *err,
                  std::vector<std::vector<float>> *logits,
                  std::vector<std::array<int, 2>> *dims) const
{
    out.clear();
    if (logits)
        logits->clear();
    if (dims)
        dims->clear();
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
    /* planar fill via row pointers (same float ops as before, vectorizable) */
    for (int c = 0; c < 3; c++)
    {
        float *dst = blob.data() + (size_t) c * rh * rw;
        for (int y = 0; y < rh; y++)
        {
            const cv::Vec3b *src = resized.ptr<cv::Vec3b>(y);
            float *drow = dst + (size_t) y * rw;
            for (int x = 0; x < rw; x++)
                drow[x] = (src[x][c] / 255.0f - 0.5f) / 0.5f;
        }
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

    /* contours live in PROBMAP space (may be 4x smaller than the resized
     * input, e.g. TextNet; PP-OCR exports a full-res probmap) */
    const double sx = (double) w / pw, sy = (double) h / ph;
    std::vector<std::pair<float, std::array<float, 8>>> boxes;
    for (const auto &cnt : contours)
    {
        if (cnt.size() < 4)
            continue;
        /* mean probmap value inside the contour (PP-OCR box score) */
        cv::Mat cnt_mask = cv::Mat::zeros(prob.size(), CV_8U);
        std::vector<std::vector<cv::Point>> one {cnt};
        cv::fillPoly(cnt_mask, one, cv::Scalar(255));
        const cv::Scalar mean_prob = cv::mean(prob, cnt_mask);
        if (mean_prob[0] < cfg_.box_thresh)
            continue;
        cv::RotatedRect rr = cv::minAreaRect(cnt);
        if (rr.size.width * sx < cfg_.min_box_px || rr.size.height * sy < cfg_.min_box_px)
            continue;
        /* unclip: grow the rect by d = unclip * area / perimeter */
        if (cfg_.unclip > 0.0f)
        {
            const double d = cfg_.unclip * (rr.size.width * rr.size.height) /
                             (2.0 * (rr.size.width + rr.size.height));
            rr.size.width += (float) (2 * d);
            rr.size.height += (float) (2 * d);
        }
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

    /* ---- optional line-split stage (merged multi-line boxes) ---- */
    if (cfg_.split_lines && boxes.size() >= 1)
    {
        /* expected single-line height = median height of clearly-wide boxes.
         * Boxes below 32 px are tray clutter / noise at this scale and would
         * poison the prior (a 27 px noise line split a 220 px 2-line marking
         * into 8 bands), so they do not contribute. */
        std::vector<float> hs;
        for (const auto &e : boxes)
        {
            const float *q = e.second.data();
            float bw = std::max(std::hypot(q[2] - q[0], q[3] - q[1]),
                                std::hypot(q[4] - q[6], q[5] - q[7]));
            float bh = std::max(std::hypot(q[6] - q[0], q[7] - q[1]),
                                std::hypot(q[2] - q[4], q[3] - q[5]));
            if (bw > 1.3f * bh && bh >= 32.0f)
                hs.push_back(bh);
        }
        float exp_h = 0.0f;
        if (!hs.empty())
        {
            std::sort(hs.begin(), hs.end());
            exp_h = hs[hs.size() / 2];
        }
        std::vector<std::pair<float, std::array<float, 8>>> split_boxes;
        for (const auto &e : boxes)
        {
            std::vector<std::array<float, 8>> subs;
            split_quad_bands(img, e.second.data(), exp_h, subs);
            for (auto &s : subs)
                split_boxes.emplace_back(e.first, s);
        }
        boxes.swap(split_boxes);
    }

    /* ---- recognition stage ---- */
    for (auto &entry : boxes)
    {
        const float *q = entry.second.data();
        float bh = std::max(std::hypot(q[6] - q[0], q[7] - q[1]), std::hypot(q[2] - q[4], q[3] - q[5]));
        if (bh < 1.0f)
            continue;
        std::vector<float> lg;
        int T = 0, NC = 0;
        std::string rerr;
        if (!rec_logits(img, q, lg, &T, &NC, &rerr))
        {
            if (rerr != "rec: degenerate quad")
            {
                if (err)
                    *err = rerr;
                return false;
            }
            continue;
        }

        /* greedy CTC decode; conf = mean softmax prob of emitted chars */
        Line line;
        double conf_sum = 0.0;
        int emitted = 0, prev = -1;
        std::vector<double> probs; /* per-emitted-char prob (for rec_tail_trim) */
        std::vector<char> chars;   /* emitted char, 0 when not in charset */
        for (int t = 0; t < T; t++)
        {
            const float *row = lg.data() + (size_t) t * NC;
            int best = 0;
            float bestv = row[0];
            for (int c = 1; c < NC; c++)
                if (row[c] > bestv)
                    bestv = row[c], best = c;
            if (best != prev && best != 0)
            {
                double prob;
                if (cfg_.rec_probs)
                    prob = row[best];
                else
                {
                    double mx = -1e30;
                    for (int c = 0; c < NC; c++)
                        mx = std::max(mx, (double) row[c]);
                    double sum = 0.0;
                    for (int c = 0; c < NC; c++)
                        sum += std::exp(row[c] - mx);
                    prob = std::exp(row[best] - mx) / sum;
                }
                conf_sum += prob;
                emitted++;
                probs.push_back(prob);
                size_t ci = (size_t) best - 1;
                const char ch = ci < cfg_.charset.size() ? cfg_.charset[ci] : 0;
                chars.push_back(ch);
                if (ch)
                    line.text.push_back(ch);
            }
            prev = best;
        }
        if (emitted == 0)
            continue;
        /* optional phantom-tail trim (manifest rec_tail_trim): the CRNN hallucinates
         * a trailing char when the last glyph sits at the crop edge; those emissions
         * carry low probability, so drop trailing chars below the threshold, always
         * keeping >= 1 char. */
        if (cfg_.rec_tail_trim > 0.0f)
        {
            while (probs.size() > 1 && probs.back() < (double) cfg_.rec_tail_trim)
            {
                if (chars.back())
                    line.text.pop_back();
                probs.pop_back();
                chars.pop_back();
            }
            conf_sum = 0.0;
            for (double p : probs)
                conf_sum += p;
            emitted = (int) probs.size();
        }
        line.conf = (float) (conf_sum / emitted);
        std::memcpy(line.quad, q, sizeof(line.quad));
        out.push_back(std::move(line));
        if (logits)
            logits->push_back(std::move(lg));
        if (dims)
            dims->push_back({T, NC});
    }
    return true;
}

bool Engine::rec_logits(const cv::Mat &bgr, const float quad[8], std::vector<float> &logits,
                        int *T, int *NC, std::string *err) const
{
    auto fail = [&](const std::string &m) -> bool {
        if (err)
            *err = m;
        return false;
    };
    cv::Mat img = bgr;
    if (img.channels() == 1)
        cv::cvtColor(img, img, cv::COLOR_GRAY2BGR);
    if (img.channels() != 3)
        return fail("rec: need 1- or 3-channel 8-bit image");
    cv::Mat crop;
    int rw_rec = 0;
    if (!crop_line(img, cfg_, quad, crop, &rw_rec, err))
        return false;

    /* optional trailing black padding (manifest rec_pad): the CRNN emits phantom
     * tail characters when the last glyph sits at the blob edge; training strips
     * always carry black bucket-padding, so replicate >= rec_pad px of it. */
    int rw_pad = rw_rec;
    if (cfg_.rec_pad > 0)
        rw_pad = std::min(cfg_.rec_w_max, (rw_rec + cfg_.rec_pad + 7) / 8 * 8);

    std::vector<float> rblob((size_t) 3 * cfg_.rec_h * rw_pad, -1.0f); // black = -1 normalized
    for (int c = 0; c < 3; c++)
    {
        float *dst = rblob.data() + (size_t) c * cfg_.rec_h * rw_pad;
        for (int y = 0; y < cfg_.rec_h; y++)
        {
            const cv::Vec3b *src = crop.ptr<cv::Vec3b>(y);
            float *drow = dst + (size_t) y * rw_pad;
            for (int x = 0; x < rw_rec; x++)
                drow[x] = (src[x][c] / 255.0f - 0.5f) / 0.5f;
        }
    }
    std::vector<shm_ai::Tensor> rins {
        shm_ai::Tensor::floats(cfg_.rec_input, {1, 3, cfg_.rec_h, rw_pad}, rblob)};
    std::vector<shm_ai::Tensor> routs;
    if (!rec_->run(rins, routs, err))
        return false;
    if (routs.size() != 1 || routs[0].shape.size() != 3)
        return fail("rec: unexpected output");
    const int t = (int) routs[0].shape[1], nc = (int) routs[0].shape[2];
    if (routs[0].bytes.size() != (size_t) t * nc * sizeof(float))
        return fail("rec: output size mismatch");
    logits.resize((size_t) t * nc);
    std::memcpy(logits.data(), routs[0].bytes.data(), routs[0].bytes.size());
    *T = t;
    *NC = nc;
    return true;
}

bool Engine::embed(const cv::Mat &bgr, const float quad[8], std::vector<float> &vec,
                   std::string *err) const
{
    auto fail = [&](const std::string &m) -> bool {
        if (err)
            *err = m;
        return false;
    };
    if (!embed_)
        return fail("embed: no embedding model in package");
    cv::Mat img = bgr;
    if (img.channels() == 1)
        cv::cvtColor(img, img, cv::COLOR_GRAY2BGR);
    if (img.channels() != 3)
        return fail("embed: need 1- or 3-channel 8-bit image");
    cv::Mat crop;
    int rw_rec = 0;
    if (!crop_line(img, cfg_, quad, crop, &rw_rec, err))
        return false;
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
        shm_ai::Tensor::floats(cfg_.embed_input, {1, 3, cfg_.rec_h, rw_rec}, rblob)};
    std::vector<shm_ai::Tensor> routs;
    if (!embed_->run(rins, routs, err))
        return false;
    if (routs.size() != 1 || routs[0].bytes.size() % sizeof(float) != 0)
        return fail("embed: unexpected output");
    const float *v = reinterpret_cast<const float *>(routs[0].bytes.data());
    const size_t n = routs[0].bytes.size() / sizeof(float);
    vec.assign(v, v + n);
    double norm = 0.0;
    for (float f : vec)
        norm += (double) f * f;
    norm = std::sqrt(norm);
    if (norm > 1e-9)
        for (float &f : vec)
            f = (float) (f / norm);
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
