#define SHM_BUILDING_DLL
#include "shm_prof.h" // before shm_api.h: that header opens extern "C"
#include "shm_api.h"
#include "line2Dup.h"
#include "icp_refine.h"
#include "nms.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp> // shm_setup reads template/source images
#include <filesystem>
#include <fstream>
#include <sstream>
#ifdef __AVX2__
#include <immintrin.h> // orient-gate gather fast path (build sets /arch:AVX2)
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#ifdef SHM_PROFILE
#include <cstdio>
#endif
#include <limits>
#include <numeric>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

namespace
{
/* Per-template metadata recorded at training time, indexed by template_id.
 * line2Dup::Detector only knows (x, y, template_id); we map template_id back
 * to the (angle, scale) it was trained with, plus the anchor point (the center
 * of the template image the user passed in, in padded-template coordinates). */
struct TemplateInfo
{
    float angle = 0.f;
    float scale = 1.f;
    float anchor_x = 0.f;
    float anchor_y = 0.f;
};

struct ClassData
{
    std::vector<TemplateInfo> infos;
    cv::Mat tpl_img;   // padded training image (CV_8U) for NCC verification; empty = unavailable
    cv::Mat tpl_valid; // CV_8U mask over tpl_img: 255 where the template is valid (ROI & user mask)
    cv::Rect tpl_roi;  // bounding box of tpl_valid (the original template rectangle)
    // Training completeness (shm_get_train_report): variants requested at
    // train time vs actually trained. -1 = unknown (model loaded from file).
    int32_t expected_variants = -1;
    int32_t trained_variants = -1;
};

struct Instance
{
    line2Dup::Detector det; // default: 2 pyramid levels, T = {4, 8}
    std::map<std::string, ClassData> classes;
    int pyramid_depth = 2;
    int refine_mode = 0; // 0 off, 1 parabolic position, 2 ICP SE(2)
    float score_relax = 1.0f;
    float max_deformation = 3.0f; // ICP correspondence cap, px (see shm_set_max_deformation)
    bool auto_contrast = false;   // estimate gradient thresholds from the template (see shm_set_auto_contrast)
    int max_cands = 0;            // per-template candidate cap; 0 = unlimited (see shm_set_max_candidates)
    int max_cands_global = 0;     // global candidate budget; 0 = unlimited (see shm_set_max_candidates_global)
    int icp_float_points = 0;     // ICP fits exact float model points (see shm_set_icp_float_points)
    int icp_scale = 0;            // ICP additionally fits scale (see shm_set_icp_scale)
    int icp_corr = 0;             // ICP subpixel correspondence target (see shm_set_icp_corr)
    int subpix_est = 0;           // sub-pixel estimator: 0 parabola, 1 centroid (see shm_set_subpixel_estimator)
    int occlusion = 0;            // occlusion tolerance percent; 0 = off (see shm_set_occlusion)
    float feat_strong = 0.f;      // feature-extraction strong-threshold override; 0 = default (see shm_set_feature_sensitivity)
    int feat_nms = 0;             // feature NMS kernel override (odd); 0 = default (see shm_set_feature_sensitivity)
    int verify_ncc = 0;           // NCC pose verification: 0 off (see shm_set_verify_ncc)
    float verify_min = 0.f;       // NCC gate in [-1,1]
    int verify_rescore = 0;       // non-zero: report ncc*100 as the score
    int verify_shape = 0;         // interior-structure verification: 0 off (see shm_set_verify_shape)
    float shape_hole_margin = 4.f;  // gray-level tolerance on hole-vs-annulus contrast deficit
    float shape_dark_margin = 0.3f; // fraction tolerance on annulus dark-fraction deficit
    float shape_hole_r = 0.f;     // region radii, template px (0 = unset; required when enabling)
    float shape_ann_r0 = 0.f;
    float shape_ann_r1 = 0.f;
    int verify_radial = 0;          // radial-falloff verification: 0 off (see shm_set_verify_radial)
    int pipeline = 0;               // 0 = ICP then verify (default), 1 = verify gates before ICP
    float radial_drop_margin = 10.f;  // gray-level tolerance on the core-vs-outer drop deficit
    float radial_core_r = 0.f;      // region radii, template px (required when enabling)
    float radial_out_r0 = 0.f;
    float radial_out_r1 = 0.f;
    float radial_snap_ncc = 0.f;    // >0: NCC-max translation snap on failures, gate on snap NCC
    float radial_snap_rad = 16.f;   // snap search radius, scene px
    float radial_orient_gate = -1.f; // edge-orientation gate in [-1,1]; < 0 = off
    int verify_pairs = 0;           // edge-pair consistency verification: 0 off (see shm_set_verify_pairs)
    float pair_tol = 4.f;           // pair spacing tolerance, template px
    float pair_min_frac = 0.5f;     // required consistent fraction in (0,1]
    int roi_on = 0;                 // search domain restriction: 0 off (see shm_set_search_roi)
    int roi_x = 0, roi_y = 0;       // search rectangle, scene px
    int roi_w = 0, roi_h = 0;
    double timeout_ms = 0.0;        // wall-clock budget for the per-candidate pipeline; 0 = off (see shm_set_timeout_ms)
    int polarity = 0;               // edge-polarity requirement: 0 ignore (see shm_set_polarity)
    std::shared_mutex mtx; // exclusive: train/load/clear; shared: find
};

/* Normalize an angle in degrees to [0, 360). */
static double wrap_angle_deg(double a)
{
    a = std::fmod(a, 360.0);
    if (a < 0.0)
        a += 360.0;
    return a;
}

std::shared_mutex g_handles_mtx;
std::map<uintptr_t, std::shared_ptr<Instance>> g_handles;
uintptr_t g_next_handle = 1;

thread_local std::string g_last_error;

void set_error(const std::string &msg) { g_last_error = msg; }

std::shared_ptr<Instance> lookup(ShmHandle handle)
{
    if (!handle)
        return nullptr;
    std::shared_lock<std::shared_mutex> lk(g_handles_mtx);
    auto it = g_handles.find(reinterpret_cast<uintptr_t>(handle));
    return it == g_handles.end() ? std::shared_ptr<Instance>() : it->second;
}

cv::Mat wrap(const uint8_t *data, int width, int height, int step)
{
    return cv::Mat(height, width, CV_8UC1, const_cast<uint8_t *>(data),
                   step > 0 ? static_cast<size_t>(step) : static_cast<size_t>(width));
}

/* angle_start .. angle_start+angle_extent, endpoints inclusive, signed extent.
 * A full-circle extent (multiple of 360) repeats the start angle at the
 * endpoint: 0..360 step 1 would train 361 variants where 360 deg is a
 * byte-identical duplicate of 0 deg (same features, same score, same pose
 * modulo the label). The duplicate is dropped - it costs a full variant of
 * training and search time and cannot affect any result (note 021: DS5 v3
 * re-run bit-identical; no detection in any gate ever reported >= 359 deg). */
std::vector<float> make_angles(float start, float extent, float step)
{
    std::vector<float> out;
    if (extent == 0.f)
    {
        out.push_back(start);
        return out;
    }
    if (step <= 0.f)
        step = 15.f;
    const float sign = extent > 0.f ? 1.f : -1.f;
    const float eps = 1e-4f;
    const float end = start + extent;
    for (float a = start; (sign > 0.f) ? (a <= end + eps) : (a >= end - eps); a += sign * step)
        out.push_back(a);
    if (out.size() > 1)
    {
        const double span = std::fabs(static_cast<double>(out.back()) - static_cast<double>(out.front()));
        const double rem = std::fmod(span, 360.0);
        if (rem < 1e-3 || 360.0 - rem < 1e-3)
            out.pop_back();
    }
    return out;
}

std::vector<float> make_scales(float scale_min, float scale_max, float scale_step)
{
    std::vector<float> out;
    if (scale_min <= 0.f)
    {
        out.push_back(1.f);
        return out;
    }
    if (scale_max < scale_min)
        scale_max = scale_min;
    if (scale_step <= 0.f)
        scale_step = 0.5f;
    const float eps = 1e-5f;
    for (float s = scale_min; s <= scale_max + eps; s += scale_step)
        out.push_back(s);
    return out;
}

cv::Mat warp(const cv::Mat &src, cv::Point2f center, float angle, float scale)
{
    cv::Mat rot = cv::getRotationMatrix2D(center, angle, scale);
    cv::Mat dst;
    cv::warpAffine(src, dst, rot, src.size());
    return dst;
}

// Estimate the gradient thresholds from a template's own gradient distribution
// (HALCON-style automatic contrast). `magnitude` is dx^2+dy^2 (CV_32F); the
// thresholds are in linear-gradient units (compared as threshold^2). Returns
// false when the image has too little gradient structure to estimate from.
bool estimateThresholds(line2Dup::Detector &det, const cv::Mat &base, const cv::Mat &mask,
                        float &weak_out, float &strong_out)
{
    cv::Ptr<line2Dup::ColorGradientPyramid> qp = det.getModalities()->process(base, mask);
    const cv::Mat mag = qp->magnitude;
    std::vector<float> vals;
    vals.reserve(size_t(mag.rows) * mag.cols);
    for (int r = 0; r < mag.rows; ++r)
    {
        const float *p = mag.ptr<float>(r);
        for (int c = 0; c < mag.cols; ++c)
            if (p[c] > 0.f)
                vals.push_back(p[c]);
    }
    if (vals.size() < 16)
        return false;
    std::sort(vals.begin(), vals.end());
    auto pct = [&](double q) -> float {
        size_t i = static_cast<size_t>(q * (vals.size() - 1));
        return vals[i];
    };
    // percentiles of squared magnitude -> linear-gradient thresholds
    float strong = std::sqrt(pct(0.90));
    float weak = std::sqrt(pct(0.55));
    strong = std::min(std::max(strong, 10.f), 200.f);
    weak = std::min(std::max(weak, 10.f), 200.f);
    if (weak >= strong)
        weak = strong * 0.6f;
    weak_out = weak;
    strong_out = strong;
    return true;
}

/* Sample the scene onto the template ROI grid at the given pose. Deterministic
 * (bilinear inverse mapping); read-only on all shared state.
 * Returns false when the class has no stored image. */
bool warpAtPose(const cv::Mat &scene, const ClassData &cd, double x, double y,
                double angle, double scale, double anchor_x, double anchor_y,
                cv::Mat &E)
{
    if (cd.tpl_img.empty())
        return false;
    const cv::Rect &roi = cd.tpl_roi;
    const double a = angle * CV_PI / 180.0;
    const double al = scale * std::cos(a), be = scale * std::sin(a);
    // getRotationMatrix2D(anchor, angle, scale) maps template pixel p to scene
    // q = A*(p - anchor) + (x, y) with A = [[al, be], [-be, al]]. The output
    // grid is the ROI, so p = p' + roi.tl and the anchor in output coords is
    // ac = anchor - roi.tl. Passed to warpAffine as the dst->src map.
    const double acx = anchor_x - roi.x, acy = anchor_y - roi.y;
    cv::Mat M(2, 3, CV_64F);
    M.at<double>(0, 0) = al; M.at<double>(0, 1) = be;  M.at<double>(0, 2) = x - (al * acx + be * acy);
    M.at<double>(1, 0) = -be; M.at<double>(1, 1) = al; M.at<double>(1, 2) = y - (-be * acx + al * acy);
    cv::warpAffine(scene, E, M, roi.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                   cv::BORDER_REPLICATE);
    return true;
}

/* Masked NCC between a warped scene patch E and the training image T (V = valid
 * mask). Fused integer accumulation: exact NCC, one pass, no temporaries (this
 * runs per candidate inside shm_find's hot path). */
void nccFromPatch(const cv::Mat &E, const cv::Mat &T, const cv::Mat &V, double &ncc_out)
{
    int64 cnt = 0, st = 0, se = 0, stt = 0, see = 0, ste = 0;
    for (int r = 0; r < T.rows; ++r)
    {
        const uchar *tr = T.ptr<uchar>(r);
        const uchar *er = E.ptr<uchar>(r);
        const uchar *vr = V.ptr<uchar>(r);
        for (int c = 0; c < T.cols; ++c)
        {
            if (!vr[c])
                continue;
            const int64 t = tr[c], e = er[c];
            ++cnt; st += t; se += e; stt += t * t; see += e * e; ste += t * e;
        }
    }
    if (cnt < 16)
    {
        ncc_out = 0.0; // too little valid overlap to verify
        return;
    }
    const double num = double(cnt * ste - st * se);
    const double den = std::sqrt(double(cnt * stt - st * st) * double(cnt * see - se * se));
    ncc_out = den > 0.0 ? num / den : 0.0;
}

/* Template-relative interior-structure reference (see shm_set_verify_shape):
 * hole-vs-annulus contrast and annulus dark fraction measured on the template
 * itself, so the check adapts to any part with a distinct interior. */
struct ShapeRef
{
    double contrast_t;  // p25(hole) - mean(annulus) on the template
    double ann_thr_t;   // annulus mean + 40 gray levels: "dark" cutoff
    double dark_t;      // fraction of template annulus below ann_thr_t
    bool   ok;          // false when the annulus region has too few valid pixels
};

/* 25th percentile of a small pixel set (nth_element; deterministic). The hole
 * must be bright THROUGHOUT: a mean would be fooled by a bright slot crossing
 * an otherwise dark blob, the 25th percentile is not. */
double p25_of(std::vector<uchar> &v)
{
    const size_t k = v.size() / 4;
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return double(v[k]);
}

void shapeRefOf(const cv::Mat &T, const cv::Mat &V, double acx, double acy,
                double hr, double ar0, double ar1, ShapeRef &ref)
{
    const double hr2 = hr * hr, ar02 = ar0 * ar0, ar12 = ar1 * ar1;
    std::vector<uchar> hv; int64 na = 0; double sa = 0.0;
    for (int r = 0; r < T.rows; ++r)
    {
        const uchar *tr = T.ptr<uchar>(r);
        const uchar *vr = V.ptr<uchar>(r);
        const double dy = r - acy;
        for (int c = 0; c < T.cols; ++c)
        {
            if (!vr[c])
                continue;
            const double dx = c - acx, d2 = dx * dx + dy * dy;
            if (d2 <= hr2)
                hv.push_back(tr[c]);
            else if (d2 >= ar02 && d2 <= ar12)
                { ++na; sa += tr[c]; }
        }
    }
    ref.ok = hv.size() >= 16 && na >= 16;
    if (!ref.ok)
        return;
    const double am = sa / double(na);
    ref.contrast_t = p25_of(hv) - am;
    ref.ann_thr_t = am + 40.0;
    int64 dark = 0;
    for (int r = 0; r < T.rows; ++r)
    {
        const uchar *tr = T.ptr<uchar>(r);
        const uchar *vr = V.ptr<uchar>(r);
        const double dy = r - acy;
        for (int c = 0; c < T.cols; ++c)
        {
            if (!vr[c])
                continue;
            const double dx = c - acx, d2 = dx * dx + dy * dy;
            if (d2 >= ar02 && d2 <= ar12 && tr[c] < ref.ann_thr_t)
                ++dark;
        }
    }
    ref.dark_t = double(dark) / double(na);
}

/* Apply the two shape checks to a warped candidate patch. pass=false when the
 * candidate's interior structure deviates from the template's beyond margins.
 * Patches with too little valid annulus pass (cannot verify). */
void shapeCheck(const cv::Mat &E, const cv::Mat &V, double acx, double acy,
                double hr, double ar0, double ar1, const ShapeRef &ref,
                double hole_margin, double dark_margin, bool &pass)
{
    if (!ref.ok)
    {
        pass = true;
        return;
    }
    const double hr2 = hr * hr, ar02 = ar0 * ar0, ar12 = ar1 * ar1;
    std::vector<uchar> hv; int64 na = 0, dark = 0; double sa = 0.0;
    // Restrict the scan to the annulus bounding box: same pixels, same
    // row-major order, so hv, the sums and the counts are bit-identical.
    const int r0 = std::max(0, int(std::ceil(acy - ar1)));
    const int r1 = std::min(E.rows - 1, int(std::floor(acy + ar1)));
    const int c0 = std::max(0, int(std::ceil(acx - ar1)));
    const int c1 = std::min(E.cols - 1, int(std::floor(acx + ar1)));
    for (int r = r0; r <= r1; ++r)
    {
        const uchar *er = E.ptr<uchar>(r);
        const uchar *vr = V.ptr<uchar>(r);
        const double dy = r - acy;
        for (int c = c0; c <= c1; ++c)
        {
            if (!vr[c])
                continue;
            const double dx = c - acx, d2 = dx * dx + dy * dy;
            if (d2 <= hr2)
                hv.push_back(er[c]);
            else if (d2 >= ar02 && d2 <= ar12)
            {
                ++na; sa += er[c];
                if (er[c] < ref.ann_thr_t)
                    ++dark;
            }
        }
    }
    if (hv.size() < 16 || na < 16)
    {
        pass = true;
        return;
    }
    const double contrast_c = p25_of(hv) - sa / double(na);
    const double dark_c = double(dark) / double(na);
    pass = contrast_c >= ref.contrast_t - hole_margin &&
           dark_c >= ref.dark_t - dark_margin;
}

/* Template-relative radial-falloff reference (see shm_set_verify_radial):
 * how much brighter the part core is than the background band around it,
 * measured on the template itself. Also carries the template's own edge
 * points (position + gradient, relative to the anchor) for the optional
 * edge-orientation gate. */
struct RadialRef
{
    double drop_t; // mean(core disk) - mean(outer band) on the template
    bool   ok;
    std::vector<float> edx, edy; // edge-point offsets from the anchor (grid px)
    std::vector<float> egx, egy; // template gradient at those points
    std::vector<float> einv;     // 1 / |gradient|
    double cx, cy;               // anchor these indices were rounded for
    std::vector<int> pidx;       // py*cols+px per edge point at (cx,cy), -1 = outside patch
};

void radialRefOf(const cv::Mat &Tin, const cv::Mat &V, double acx, double acy,
                 double core_r, double o0, double o1, RadialRef &ref)
{
    // Same non-continuous-ROI Sobel artifact as pairRefOf: the stored training
    // image is padded, so the ROI view is not continuous and cv::Sobel reads the
    // pad instead of reflecting the ROI border, inventing edge landmarks on the
    // border. Work on a continuous copy.
    const cv::Mat T = Tin.isContinuous() ? Tin : Tin.clone();
    const double c02 = core_r * core_r, o02 = o0 * o0, o12 = o1 * o1;
    int64 nc = 0, no = 0; double sc = 0.0, so = 0.0;
    for (int r = 0; r < T.rows; ++r)
    {
        const uchar *tr = T.ptr<uchar>(r);
        const uchar *vr = V.ptr<uchar>(r);
        const double dy = r - acy;
        for (int c = 0; c < T.cols; ++c)
        {
            if (!vr[c])
                continue;
            const double dx = c - acx, d2 = dx * dx + dy * dy;
            if (d2 <= c02)
                { ++nc; sc += tr[c]; }
            else if (d2 >= o02 && d2 <= o12)
                { ++no; so += tr[c]; }
        }
    }
    ref.ok = nc >= 16 && no >= 16;
    ref.drop_t = ref.ok ? sc / double(nc) - so / double(no) : 0.0;
    cv::Mat gx, gy;
    cv::Sobel(T, gx, CV_32F, 1, 0, 3);
    cv::Sobel(T, gy, CV_32F, 0, 1, 3);
    for (int r = 0; r < T.rows; ++r)
    {
        const uchar *vr = V.ptr<uchar>(r);
        const float *gr = gx.ptr<float>(r);
        const float *gi = gy.ptr<float>(r);
        for (int c = 0; c < T.cols; ++c)
        {
            if (!vr[c])
                continue;
            const float gxx = gr[c], gyy = gi[c];
            const float mag = std::sqrt(gxx * gxx + gyy * gyy);
            if (mag <= 30.f) // below the template's edge band: not a landmark
                continue;
            ref.edx.push_back(float(c - acx));
            ref.edy.push_back(float(r - acy));
            ref.egx.push_back(gxx);
            ref.egy.push_back(gyy);
            ref.einv.push_back(1.f / mag);
        }
    }
    // Pre-round the sample grid for the main gate call (cx,cy == anchor): the
    // orient fast path gathers scene gradients by linear index into the
    // same-size warped patch. Computed with the exact expression the scalar
    // path uses, so both paths sample identical pixels.
    ref.cx = acx; ref.cy = acy;
    ref.pidx.resize(ref.edx.size());
    for (size_t i = 0; i < ref.edx.size(); ++i)
    {
        const int px = int(std::lround(acx + ref.edx[i]));
        const int py = int(std::lround(acy + ref.edy[i]));
        ref.pidx[i] = (px >= 0 && py >= 0 && px < T.cols && py < T.rows)
                          ? py * T.cols + px : -1;
    }
}

/* mean(core) - mean(outer band) of patch E around center (cx, cy); V empty =
 * all pixels valid. Returns +inf (passes any gate) when the regions are too
 * small to measure, mirroring shapeCheck's fail-open. */
double radialDrop(const cv::Mat &E, const cv::Mat &V, double cx, double cy,
                  double core_r, double o0, double o1)
{
    const double c02 = core_r * core_r, o02 = o0 * o0, o12 = o1 * o1;
    int64 nc = 0, no = 0; double sc = 0.0, so = 0.0;
    // Only pixels inside the outer band box can pass either radius test; the
    // restricted row/col range visits the same pixels in the same row-major
    // order, so the double sums are bit-identical to a full-patch scan.
    const int r0 = std::max(0, int(std::ceil(cy - o1)));
    const int r1 = std::min(E.rows - 1, int(std::floor(cy + o1)));
    const int c0 = std::max(0, int(std::ceil(cx - o1)));
    const int c1 = std::min(E.cols - 1, int(std::floor(cx + o1)));
    for (int r = r0; r <= r1; ++r)
    {
        const uchar *er = E.ptr<uchar>(r);
        const uchar *vr = V.empty() ? nullptr : V.ptr<uchar>(r);
        const double dy = r - cy;
        for (int c = c0; c <= c1; ++c)
        {
            if (vr && !vr[c])
                continue;
            const double dx = c - cx, d2 = dx * dx + dy * dy;
            if (d2 <= c02)
                { ++nc; sc += er[c]; }
            else if (d2 >= o02 && d2 <= o12)
                { ++no; so += er[c]; }
        }
    }
    if (nc < 16 || no < 16)
        return std::numeric_limits<double>::infinity();
    return sc / double(nc) - so / double(no);
}

/* Mean cosine between the candidate's gradient vectors and the template's at
 * the template's own edge points, sampled around (cx, cy) in patch E. +inf
 * when there is nothing to compare (check passes). */
#ifdef __AVX2__
/* Gather-based fast path for the main gate call (cx,cy == anchor): samples the
 * precomputed point indices 8 at a time. The per-point arithmetic matches the
 * scalar path exactly (float gx*egx+gy*egy, double einv mul, double sqrt/div);
 * only the summation order differs (8-lane partial sums), i.e. the returned
 * mean moves by ~1e-13 - five orders of magnitude below the gate margins. */
void orientSumAvx2(const float *gxd, const float *gyd, const RadialRef &ref,
                   double &sum, int &n)
{
    const int np = (int)ref.pidx.size();
    const __m256i m1 = _mm256_set1_epi32(-1);
    const __m256d one6 = _mm256_set1_pd(1e-6);
    __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 8 <= np; i += 8)
    {
        const __m256i idx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&ref.pidx[i]));
        const __m256i validi = _mm256_cmpgt_epi32(idx, m1);
        const __m256i safe = _mm256_max_epi32(idx, _mm256_setzero_si256());
        const __m256 f_gx = _mm256_i32gather_ps(gxd, safe, 4);
        const __m256 f_gy = _mm256_i32gather_ps(gyd, safe, 4);
        const __m256 vmask = _mm256_castsi256_ps(validi);
        const __m256 p = _mm256_and_ps(
            _mm256_add_ps(_mm256_mul_ps(f_gx, _mm256_loadu_ps(&ref.egx[i])),
                          _mm256_mul_ps(f_gy, _mm256_loadu_ps(&ref.egy[i]))),
            vmask);
        const __m256 einv = _mm256_and_ps(_mm256_loadu_ps(&ref.einv[i]), vmask);
        const __m256d gx0 = _mm256_cvtps_pd(_mm256_castps256_ps128(f_gx));
        const __m256d gx1 = _mm256_cvtps_pd(_mm256_extractf128_ps(f_gx, 1));
        const __m256d gy0 = _mm256_cvtps_pd(_mm256_castps256_ps128(f_gy));
        const __m256d gy1 = _mm256_cvtps_pd(_mm256_extractf128_ps(f_gy, 1));
        const __m256d p0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(p)),
                                         _mm256_cvtps_pd(_mm256_castps256_ps128(einv)));
        const __m256d p1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)),
                                         _mm256_cvtps_pd(_mm256_extractf128_ps(einv, 1)));
        acc0 = _mm256_add_pd(acc0, _mm256_div_pd(p0,
            _mm256_max_pd(_mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(gx0, gx0),
                                                       _mm256_mul_pd(gy0, gy0))), one6)));
        acc1 = _mm256_add_pd(acc1, _mm256_div_pd(p1,
            _mm256_max_pd(_mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(gx1, gx1),
                                                       _mm256_mul_pd(gy1, gy1))), one6)));
        n += _mm_popcnt_u32((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(validi)));
    }
    __m256d t = _mm256_add_pd(acc0, acc1);
    __m128d h = _mm_add_pd(_mm256_castpd256_pd128(t), _mm256_extractf128_pd(t, 1));
    sum = _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
    for (; i < np; ++i)
    {
        const int pi = ref.pidx[i];
        if (pi < 0) continue;
        const float gxx = gxd[pi], gyy = gyd[pi];
        const double mag = std::sqrt(double(gxx) * gxx + double(gyy) * gyy);
        sum += double(gxx * ref.egx[i] + gyy * ref.egy[i]) * ref.einv[i] / std::max(mag, 1e-6);
        ++n;
    }
}
#endif

double orientScoreAt(const cv::Mat &E, const RadialRef &ref, double cx, double cy)
{
    if (ref.edx.empty())
        return std::numeric_limits<double>::infinity();
    // Full-patch SIMD Sobel beats on-demand per-point gradients here: the
    // template carries ~4k edge points (|grad| > 30), and cv::Sobel resolves
    // the whole 86x88 patch vectorized in less time than a scalar loop spends
    // visiting them one by one.
    cv::Mat gx, gy;
    cv::Sobel(E, gx, CV_32F, 1, 0, 3);
    cv::Sobel(E, gy, CV_32F, 0, 1, 3);
#ifdef __AVX2__
    if (cx == ref.cx && cy == ref.cy && !ref.pidx.empty() &&
        gx.isContinuous() && gy.isContinuous())
    {
        double sum = 0.0; int n = 0;
        orientSumAvx2(gx.ptr<float>(), gy.ptr<float>(), ref, sum, n);
        return n ? sum / n : std::numeric_limits<double>::infinity();
    }
#endif
    double sum = 0.0; int n = 0;
    for (size_t i = 0; i < ref.edx.size(); ++i)
    {
        const int px = int(std::lround(cx + ref.edx[i]));
        const int py = int(std::lround(cy + ref.edy[i]));
        if (px < 0 || py < 0 || px >= E.cols || py >= E.rows)
            continue;
        const float gxx = gx.at<float>(py, px), gyy = gy.at<float>(py, px);
        const double mag = std::sqrt(double(gxx) * gxx + double(gyy) * gyy);
        sum += double(gxx * ref.egx[i] + gyy * ref.egy[i]) * ref.einv[i] / std::max(mag, 1e-6);
        ++n;
    }
    return n ? sum / n : std::numeric_limits<double>::infinity();
}

/* Edge-pair reference and check (see shm_set_verify_pairs). A strong edge
 * pixel is walked along its gradient direction for up to 48 px looking for
 * an opposing edge (strong gradient pointing back within 60 deg: dot > 0.5).
 * Returns the distance, 0 when none was found inside the patch, -1 when the
 * walk left the patch (unknown). Integer steps, lround: fully deterministic. */
static const double kPairMaxR = 48.0;
static int pairWalk(const float *gxd, const float *gyd, int cols, int rows,
                    int px, int py, double ux, double uy)
{
    for (int k = 2; k <= int(kPairMaxR); ++k)
    {
        const int qx = int(std::lround(px + ux * k));
        const int qy = int(std::lround(py + uy * k));
        if (qx < 0 || qy < 0 || qx >= cols || qy >= rows)
            return -1;
        const float gxx = gxd[size_t(qy) * cols + qx], gyy = gyd[size_t(qy) * cols + qx];
        const double mag = std::sqrt(double(gxx) * gxx + double(gyy) * gyy);
        if (mag > 30.0 && -(gxx * ux + gyy * uy) / mag > 0.5)
            return k;
    }
    return 0;
}

static void sobelGF(const cv::Mat &m, cv::Mat &gx, cv::Mat &gy)
{
    cv::Sobel(m, gx, CV_32F, 1, 0, 3);
    cv::Sobel(m, gy, CV_32F, 0, 1, 3);
}

struct PairRef
{
    cv::Mat Dp, Dm;   // CV_8U per side (walk along +grad / -grad): distance 2..48, 0 = none
    int count = 0;    // pixels with at least one side >= kPairMinD
};

static const int kPairMinD = 6; // pairs closer than this cannot discriminate scale

/* Template-side precompute: per-side pair distance maps from the training image.
 * T must be sampled with its OWN borders: the stored training image is a padded
 * Mat and the ROI view of it is non-continuous, and cv::Sobel reads the memory
 * just outside a non-continuous ROI instead of reflecting it - that put a fake
 * edge on the ROI's first row (measured: gy = 120 along a flat ROI border over a
 * black pad) and produced pair references that no candidate can reproduce.
 * Cloning a non-continuous ROI makes the border handling match the candidate
 * side, which is always a freshly allocated warp. */
void pairRefOf(const cv::Mat &T, const cv::Mat &V, PairRef &ref)
{
    const cv::Mat Tc = T.isContinuous() ? T : T.clone();
    cv::Mat gx, gy;
    sobelGF(Tc, gx, gy);
    const int cols = Tc.cols, rows = Tc.rows;
    const float *gxd = gx.ptr<float>();
    const float *gyd = gy.ptr<float>();
    ref.Dp = cv::Mat::zeros(Tc.size(), CV_8U);
    ref.Dm = cv::Mat::zeros(Tc.size(), CV_8U);
    ref.count = 0;
    for (int py = 1; py < rows - 1; py += 3)
    {
        const uchar *vr = V.ptr<uchar>(py);
        for (int px = 1; px < cols - 1; px += 3)
        {
            if (!vr[px])
                continue;
            const size_t i = size_t(py) * cols + px;
            const double mag = std::sqrt(double(gxd[i]) * gxd[i] + double(gyd[i]) * gyd[i]);
            if (mag <= 30.0)
                continue;
            const double ux = gxd[i] / mag, uy = gyd[i] / mag;
            const int dp = pairWalk(gxd, gyd, cols, rows, px, py, ux, uy);
            const int dm = pairWalk(gxd, gyd, cols, rows, px, py, -ux, -uy);
            if (std::max(dp, dm) >= kPairMinD)
            {
                ref.Dp.at<uchar>(py, px) = uchar(dp > 0 ? dp : 0);
                ref.Dm.at<uchar>(py, px) = uchar(dm > 0 ? dm : 0);
                ++ref.count;
            }
        }
    }
}

/* Candidate-side check. E is the scene warped to the template grid at the
 * pose; the warp cancels the pose scale, so a correct pose reproduces the
 * template's pair spacings and a mosaic (parts at their own scale) does not.
 *
 * EVERY template pair is its own observation (PatMax scores per pair, not per
 * point): a pixel whose +grad pair matches but whose -grad pair does not gets
 * half credit, not full credit. An "any side matches" rule was measured weaker:
 * on a two-bar test part the 6 px bar-thickness pair matches even when the
 * 34 px gap was moved to 54 px, so the wrong-spacing fake passed at frac 1.0.
 * A pair matches within tol_px + 0.12*D: the relative term is what rejects
 * wrong-scale mosaics (a 20% scale error on a 40 px pair is 8 px - far beyond
 * any absolute tol that still tolerates pose jitter on small features).
 *
 * Walk origin: the model pixel, or - when the candidate has no gradient there -
 * the strongest candidate gradient within +-2 px. The reported pose is quantized
 * to whole pixels, so on a thin (6 px) feature the model's edge row can miss the
 * sampled pixel entirely; without this search a true pose 1 px off had NOTHING
 * checkable and passed vacuously at frac 1.0 (measured on the two-bar test).
 * A model pair with no candidate gradient even within +-2 px is a FAILED
 * observation (the model's edge is absent), not an excluded one: that is what
 * makes the wrong-spacing fake score 0.0 instead of 1.0.
 *
 * valid (nullable, true frame in scene coords) marks the occlusion case: a
 * pixel whose scene position is within margin of the frame, or whose found
 * pair lands outside the frame, is unverifiable and excluded from both counts
 * (clipping is excused, absence is not). q(p) maps ROI coords to scene coords
 * via the pose forward map (c0/c1 fold in the offsets). frac_out is
 * consistent/total; total==0 sets frac 1 (nothing to check at all).
 *
 * Known limit (measured on Pattern03 4.png, a part lit bright-on-dark in the
 * template but dark-on-bright in the scene): the pair spacings survive that
 * partial polarity flip only partly, so this TRUE pose scores 0.44 while the
 * best wrong candidate in the set scores 0.39 - a real but thin margin. The
 * gate is a wrong-scale/mosaic discriminator, not a polarity discriminator;
 * for polarity-inverted parts the detector is already polarity-invariant, so
 * train the matching-polarity template and calibrate min_frac on the real
 * scenes rather than raising it to a value that rejects them. */
void pairFrac(const cv::Mat &E, const PairRef &ref, double tol,
              const cv::Rect *valid, double al, double be,
              double c0, double c1, double margin, double &frac_out)
{
    cv::Mat gx, gy;
    sobelGF(E, gx, gy);
    const int cols = E.cols, rows = E.rows;
    const float *gxd = gx.ptr<float>();
    const float *gyd = gy.ptr<float>();
    int total = 0, ok = 0;
    for (int py = 1; py < rows - 1; py += 3)
    {
        for (int px = 1; px < cols - 1; px += 3)
        {
            const int Dp = ref.Dp.at<uchar>(py, px), Dm = ref.Dm.at<uchar>(py, px);
            if (Dp == 0 && Dm == 0)
                continue;
            int sx = px, sy = py;
            size_t i = size_t(py) * cols + px;
            double mag = std::sqrt(double(gxd[i]) * gxd[i] + double(gyd[i]) * gyd[i]);
            if (mag <= 30.0)
            {
                double best = 0.0;
                int bx = -1, by = -1;
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx)
                    {
                        const int qx = px + dx, qy = py + dy;
                        if (qx < 1 || qy < 1 || qx >= cols - 1 || qy >= rows - 1)
                            continue;
                        const size_t j = size_t(qy) * cols + qx;
                        const double m = std::sqrt(double(gxd[j]) * gxd[j] +
                                                   double(gyd[j]) * gyd[j]);
                        if (m > best)
                        {
                            best = m;
                            bx = qx;
                            by = qy;
                        }
                    }
                if (best <= 30.0)
                {
                    ++total; // model edge absent in the candidate: failed observation
                    continue;
                }
                sx = bx;
                sy = by;
                i = size_t(sy) * cols + sx;
                mag = best;
            }
            if (valid)
            {
                const double qx = al * px + be * py + c0;
                const double qy = -be * px + al * py + c1;
                if (qx < valid->x + margin || qx >= valid->x + valid->width - margin ||
                    qy < valid->y + margin || qy >= valid->y + valid->height - margin)
                    continue; // unverifiable near the frame
            }
            const double ux = gxd[i] / mag, uy = gyd[i] / mag;
            const int dp = pairWalk(gxd, gyd, cols, rows, sx, sy, ux, uy);
            const int dm = pairWalk(gxd, gyd, cols, rows, sx, sy, -ux, -uy);
            for (int side = 0; side < 2; ++side)
            {
                const int D = side ? Dm : Dp;
                const int d = side ? dm : dp;
                if (D == 0)
                    continue;                     // no template pair on this side
                if (d < 0)
                    continue;                     // pair may lie outside the ROI: unaskable
                if (valid && d > 0)
                {
                    const double sgn = side ? -1.0 : 1.0;
                    const double ex = al * (sx + sgn * ux * d) + be * (sy + sgn * uy * d) + c0;
                    const double ey = -be * (sx + sgn * ux * d) + al * (sy + sgn * uy * d) + c1;
                    if (ex < valid->x || ex >= valid->x + valid->width ||
                        ey < valid->y || ey >= valid->y + valid->height)
                        continue; // the found pair is outside the true frame
                }
                ++total;
                if (d > 0 && std::fabs(double(d) - double(D)) <= tol + 0.12 * double(D))
                    ++ok;
            }
        }
    }
    frac_out = total > 0 ? double(ok) / double(total) : 1.0;
}

/* Full radial verification for one candidate (see shm_set_verify_radial):
 * drop + optional orientation gate at the reported pose; on failure an
 * NCC-max translation snap is attempted and the gates re-run at the snapped
 * centre, moving (x, y) on success. Returns false to reject. */
bool radialVerify(const cv::Mat &scene, const cv::Mat &E, const cv::Mat &V,
                  const ClassData &cd, const RadialRef &ref,
                  double acx, double acy, double &x, double &y,
                  double angle, double scale, double drop_margin,
                  double core_r, double o0, double o1,
                  double snap_ncc, double snap_rad, double orient_gate)
{
    if (!ref.ok)
        return true;
    const double thr = ref.drop_t - drop_margin;
    // Cheapest gate first: the Sobel-based orientation check only runs for
    // candidates whose drop already passed (flat confusers fail the drop).
    {
        double dropv;
        { PROF(t_d, v_drop); dropv = radialDrop(E, V, acx, acy, core_r, o0, o1); }
        if (dropv >= thr)
        {
            if (orient_gate < 0.0)
                return true;
            double ov;
            { PROF(t_o, v_orient); ov = orientScoreAt(E, ref, acx, acy); }
            if (ov >= orient_gate)
                return true;
        }
    }
    if (snap_ncc <= 0.0)
        return false;
    PROF(t_snap, v_snap);
    // NCC-max translation snap: warp a window around the pose onto the
    // template frame, locate the template's core crop by normalized
    // correlation, re-run both gates at the found centre.
    const int half = int(std::lround(o1));
    const int side = 2 * half + 2 * int(std::lround(snap_rad));
    const cv::Mat T = cd.tpl_img(cd.tpl_roi);
    const int cx = int(std::lround(acx)), cy = int(std::lround(acy));
    if (cx - half < 0 || cy - half < 0 || cx + half >= T.cols || cy + half >= T.rows)
        return false;
    const cv::Mat core = T(cv::Rect(cx - half, cy - half, 2 * half + 1, 2 * half + 1));
    const double a = angle * CV_PI / 180.0;
    const double al = scale * std::cos(a), be = scale * std::sin(a);
    const double bc = side / 2.0; // anchor lands at the window centre
    cv::Mat M(2, 3, CV_64F);
    M.at<double>(0, 0) = al; M.at<double>(0, 1) = be;  M.at<double>(0, 2) = x - (al * bc + be * bc);
    M.at<double>(1, 0) = -be; M.at<double>(1, 1) = al; M.at<double>(1, 2) = y - (-be * bc + al * bc);
    cv::Mat W;
    cv::warpAffine(scene, W, M, cv::Size(side, side), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                   cv::BORDER_REPLICATE);
    // Two-stage correlation: a full-resolution sweep of the whole window is
    // the single most expensive step of verification (~1.5 ms), so locate the
    // optimum on a 2x-downsampled copy first (~6x cheaper) and refine at full
    // resolution in a +-4 px box around it. The gate value is the full-res
    // correlation at the refined position, as before.
    const int S = 2 * half + 1;
    const int rf = 4;
    int ox = 0, oy = 0;
    cv::Mat corr;
    if (side >= S + 2 * rf)
    {
        cv::Mat W2, core2;
        cv::resize(W, W2, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        cv::resize(core, core2, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        cv::Mat corr2;
        cv::matchTemplate(W2, core2, corr2, cv::TM_CCOEFF_NORMED);
        double mv2 = 0.0;
        cv::Point ml2;
        cv::minMaxLoc(corr2, nullptr, &mv2, nullptr, &ml2);
        const int ccx = 2 * ml2.x + core.cols / 2, ccy = 2 * ml2.y + core.rows / 2;
        ox = std::min(std::max(ccx - half - rf, 0), side - S - 2 * rf);
        oy = std::min(std::max(ccy - half - rf, 0), side - S - 2 * rf);
        cv::matchTemplate(W(cv::Rect(ox, oy, S + 2 * rf, S + 2 * rf)), core, corr,
                          cv::TM_CCOEFF_NORMED);
    }
    else
        cv::matchTemplate(W, core, corr, cv::TM_CCOEFF_NORMED);
    double max_v = 0.0;
    cv::Point max_l;
    cv::minMaxLoc(corr, nullptr, &max_v, nullptr, &max_l);
    if (max_v < snap_ncc)
        return false;
    const double ncx = ox + max_l.x + half, ncy = oy + max_l.y + half;
    if (radialDrop(W, cv::Mat(), ncx, ncy, core_r, o0, o1) < thr)
        return false;
    if (orient_gate >= 0.0 && orientScoreAt(W, ref, ncx, ncy) < orient_gate)
        return false;
    const double gx = ncx - bc, gy = ncy - bc;
    x += al * gx + be * gy;
    y += -be * gx + al * gy;
    return true;
}

/* ------------------------------------------------------------- polarity gate */
struct PolarityRef
{
    cv::Mat gx, gy; // CV_32F template gradients (ROI size)
    cv::Mat strong; // CV_8U: 1 at strong template edge pixels (|grad| > 30)
};

void polarityRefOf(const cv::Mat &T, PolarityRef &ref)
{
    const cv::Mat Tc = T.isContinuous() ? T : T.clone(); // see the pairRefOf note
    sobelGF(Tc, ref.gx, ref.gy);
    ref.strong = cv::Mat::zeros(Tc.size(), CV_8U);
    const int cols = Tc.cols, rows = Tc.rows;
    const float *gxd = ref.gx.ptr<float>();
    const float *gyd = ref.gy.ptr<float>();
    for (int r = 0; r < rows; ++r)
    {
        uchar *sr = ref.strong.ptr<uchar>(r);
        const size_t row0 = size_t(r) * cols;
        for (int c = 0; c < cols; ++c)
        {
            const size_t i = row0 + size_t(c);
            if (std::sqrt(double(gxd[i]) * gxd[i] + double(gyd[i]) * gyd[i]) > 30.0)
                sr[c] = 1;
        }
    }
}

/* Mean cosine between the scene-patch gradient and the template gradient over
 * strong template edge pixels: +1 same polarity, -1 fully inverted. Flat scene
 * regions contribute ~0 to both sums and self-exclude; out-of-frame replicated
 * border (shm_set_occlusion) is flat, so clipped areas self-exclude too.
 * Nothing to judge (no strong edges / flat patch) passes: vacuous, documented. */
bool polarityCheck(const cv::Mat &E, const PolarityRef &ref, double &cos_mean)
{
    cv::Mat gx, gy;
    sobelGF(E, gx, gy);
    const int cols = E.cols, rows = E.rows;
    const float *sxd = gx.ptr<float>();
    const float *syd = gy.ptr<float>();
    const float *txd = ref.gx.ptr<float>();
    const float *tyd = ref.gy.ptr<float>();
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r)
    {
        const uchar *sr = ref.strong.ptr<uchar>(r);
        const size_t row0 = size_t(r) * cols;
        for (int c = 0; c < cols; ++c)
        {
            if (!sr[c])
                continue;
            const size_t i = row0 + size_t(c);
            const double dot = double(sxd[i]) * txd[i] + double(syd[i]) * tyd[i];
            const double ms = std::sqrt(double(sxd[i]) * sxd[i] + double(syd[i]) * syd[i]);
            const double mt = std::sqrt(double(txd[i]) * txd[i] + double(tyd[i]) * tyd[i]);
            num += dot;
            den += ms * mt;
        }
    }
    cos_mean = den > 1e-6 ? num / den : 1.0;
    return cos_mean >= 0.0;
}
} // namespace

extern "C" {

SHM_EXPORT ShmHandle SHM_CALL shm_create(void)
{
    try
    {
        auto inst = std::make_shared<Instance>();
        std::unique_lock<std::shared_mutex> lk(g_handles_mtx);
        uintptr_t id = g_next_handle++;
        g_handles[id] = inst;
        return reinterpret_cast<ShmHandle>(id);
    }
    catch (...)
    {
        set_error("shm_create: allocation failure");
        return nullptr;
    }
}

SHM_EXPORT int SHM_CALL shm_set_config(ShmHandle handle, int32_t pyramid_depth)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_config: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (pyramid_depth != 0 && pyramid_depth != 2 && pyramid_depth != 3)
        {
            set_error("shm_set_config: pyramid_depth must be 0 (auto), 2 or 3");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        if (inst->det.numTemplates() > 0)
        {
            set_error("shm_set_config: call before shm_add_template/shm_load");
            return SHM_ERR_INVALID_ARG;
        }
        inst->pyramid_depth = pyramid_depth;
        if (pyramid_depth != 0)
            inst->det.setPyramidDepth(pyramid_depth);
        // 0 = auto: resolved from the first shm_add_template's template size
        // (the detector keeps its default depth until then).
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_set_config: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_set_config: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_subpixel(ShmHandle handle, int32_t enable)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_subpixel: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->refine_mode = (enable != 0) ? 1 : 0;
        inst->det.setRefineMode(inst->refine_mode);
        inst->det.setSubpixelEstimator(inst->subpix_est);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_subpixel: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_refine(ShmHandle handle, int32_t mode)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_refine: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (mode != 0 && mode != 1 && mode != 2)
        {
            set_error("shm_set_refine: mode must be 0, 1 or 2");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->refine_mode = mode;
        inst->det.setRefineMode(mode);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_refine: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_max_deformation(ShmHandle handle, float px)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_max_deformation: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        // negated form also rejects NaN
        if (!(px >= 0.5f && px <= 8.0f))
        {
            set_error("shm_set_max_deformation: px must be in [0.5, 8.0]");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->max_deformation = px;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_max_deformation: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_score_relax(ShmHandle handle, float factor)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_score_relax: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!(factor >= 0.3f && factor <= 1.0f))
        {
            set_error("shm_set_score_relax: factor must be in [0.3, 1.0]");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->score_relax = factor;
        inst->det.setCoarseScoreFactor(inst->score_relax);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_score_relax: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_auto_contrast(ShmHandle handle, int32_t enable)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_auto_contrast: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->auto_contrast = (enable != 0);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_auto_contrast: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_feature_sensitivity(ShmHandle handle,
                                                    float strong_threshold,
                                                    int32_t nms_kernel)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_feature_sensitivity: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        // nms_kernel: 0 = default, else an odd value in [1, 15].
        if (nms_kernel != 0 && (nms_kernel < 1 || nms_kernel > 15 || (nms_kernel % 2) == 0))
        {
            set_error("shm_set_feature_sensitivity: nms_kernel must be 0 or an odd value in [1,15]");
            return SHM_ERR_INVALID_ARG;
        }
        // strong_threshold: 0 = default, else a linear-gradient magnitude in [1, 255].
        if (strong_threshold != 0.f && !(strong_threshold >= 1.f && strong_threshold <= 255.f))
        {
            set_error("shm_set_feature_sensitivity: strong_threshold must be 0 or in [1,255]");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->feat_strong = strong_threshold;
        inst->feat_nms = nms_kernel;
        inst->det.setFeatureSensitivity(strong_threshold, nms_kernel);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_feature_sensitivity: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_max_candidates(ShmHandle handle, int32_t per_template)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_max_candidates: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (per_template < 0)
        {
            set_error("shm_set_max_candidates: per_template must be >= 0 (0 = unlimited)");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->max_cands = per_template;
        inst->det.setMaxCandidatesPerTemplate(inst->max_cands);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_max_candidates: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_max_candidates_global(ShmHandle handle, int32_t k)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_max_candidates_global: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (k < 0)
        {
            set_error("shm_set_max_candidates_global: k must be >= 0 (0 = unlimited)");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->max_cands_global = k;
        inst->det.setMaxCandidatesGlobal(inst->max_cands_global);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_max_candidates_global: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_icp_float_points(ShmHandle handle, int32_t enable)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_icp_float_points: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->icp_float_points = enable ? 1 : 0;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_icp_float_points: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_icp_corr(ShmHandle handle, int32_t mode)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_icp_corr: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->icp_corr = mode > 0 ? 1 : 0; // 0 = integer winner (default), 1 = subpixel centroid
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_icp_corr: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_icp_scale(ShmHandle handle, int32_t enable)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_icp_scale: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->icp_scale = enable ? 1 : 0;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_icp_scale: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_subpixel_estimator(ShmHandle handle, int32_t mode)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_subpixel_estimator: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (mode < 0 || mode > 1)
        {
            set_error("shm_set_subpixel_estimator: mode must be 0 (parabola) or 1 (centroid)");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->subpix_est = mode;
        inst->det.setSubpixelEstimator(inst->subpix_est);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_subpixel_estimator: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_verify_ncc(ShmHandle handle, int32_t enable,
                                           float min_ncc, int32_t rescore)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_verify_ncc: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (enable != 0 && enable != 1)
        {
            set_error("shm_set_verify_ncc: enable must be 0 or 1");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(min_ncc >= -1.f && min_ncc <= 1.f))
        {
            set_error("shm_set_verify_ncc: min_ncc must be in [-1,1]");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->verify_ncc = enable;
        inst->verify_min = min_ncc;
        inst->verify_rescore = rescore ? 1 : 0;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_verify_ncc: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_verify_shape(ShmHandle handle, int32_t enable,
                                             float hole_margin, float dark_margin,
                                             float hole_r, float ann_r0, float ann_r1)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_verify_shape: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (enable != 0 && enable != 1)
        {
            set_error("shm_set_verify_shape: enable must be 0 or 1");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(hole_margin >= 0.f))
        {
            set_error("shm_set_verify_shape: hole_margin must be >= 0");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(dark_margin >= 0.f && dark_margin <= 1.f))
        {
            set_error("shm_set_verify_shape: dark_margin must be in [0,1]");
            return SHM_ERR_INVALID_ARG;
        }
        if (enable && !(hole_r > 0.f && hole_r < ann_r0 && ann_r0 < ann_r1))
        {
            set_error("shm_set_verify_shape: require 0 < hole_r < ann_r0 < ann_r1");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->verify_shape = enable;
        inst->shape_hole_margin = hole_margin;
        inst->shape_dark_margin = dark_margin;
        inst->shape_hole_r = hole_r;
        inst->shape_ann_r0 = ann_r0;
        inst->shape_ann_r1 = ann_r1;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_verify_shape: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_verify_radial(ShmHandle handle, int32_t enable,
                                              float drop_margin, float snap_ncc,
                                              float core_r, float out_r0, float out_r1,
                                              float snap_radius, float orient_gate)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_verify_radial: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (enable != 0 && enable != 1)
        {
            set_error("shm_set_verify_radial: enable must be 0 or 1");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(drop_margin >= 0.f))
        {
            set_error("shm_set_verify_radial: drop_margin must be >= 0");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(snap_ncc >= 0.f && snap_ncc <= 1.f))
        {
            set_error("shm_set_verify_radial: snap_ncc must be in [0,1]");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(orient_gate < 0.f || orient_gate <= 1.f))
        {
            set_error("shm_set_verify_radial: orient_gate must be < 0 (off) or in [0,1]");
            return SHM_ERR_INVALID_ARG;
        }
        if (enable && !(core_r > 0.f && core_r < out_r0 && out_r0 < out_r1))
        {
            set_error("shm_set_verify_radial: require 0 < core_r < out_r0 < out_r1");
            return SHM_ERR_INVALID_ARG;
        }
        if (enable && snap_ncc > 0.f && !(snap_radius >= 1.f && snap_radius <= 64.f))
        {
            set_error("shm_set_verify_radial: snap_radius must be in [1,64] when snapping");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->verify_radial = enable;
        inst->radial_drop_margin = drop_margin;
        inst->radial_snap_ncc = snap_ncc;
        inst->radial_core_r = core_r;
        inst->radial_out_r0 = out_r0;
        inst->radial_out_r1 = out_r1;
        inst->radial_snap_rad = snap_radius;
        inst->radial_orient_gate = orient_gate;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_verify_radial: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_verify_pairs(ShmHandle handle, int32_t enable,
                                             float tol_px, float min_frac)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_verify_pairs: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (enable != 0 && enable != 1)
        {
            set_error("shm_set_verify_pairs: enable must be 0 or 1");
            return SHM_ERR_INVALID_ARG;
        }
        if (enable && (tol_px < 0.5f || tol_px > 32.f))
        {
            set_error("shm_set_verify_pairs: tol_px must be in [0.5,32]");
            return SHM_ERR_INVALID_ARG;
        }
        if (enable && (min_frac <= 0.f || min_frac > 1.f))
        {
            set_error("shm_set_verify_pairs: min_frac must be in (0,1]");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->verify_pairs = enable;
        if (enable)
        {
            inst->pair_tol = tol_px;
            inst->pair_min_frac = min_frac;
        }
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_verify_pairs: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_pipeline(ShmHandle handle, int32_t mode)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_pipeline: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (mode != 0 && mode != 1)
        {
            set_error("shm_set_pipeline: mode must be 0 (ICP then verify) or 1 (verify then ICP)");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->pipeline = mode;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_pipeline: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_occlusion(ShmHandle handle, int32_t percent)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_occlusion: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (percent < 0 || percent > 75)
        {
            set_error("shm_set_occlusion: percent must be in [0,75] (0 = off)");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->occlusion = percent;
        inst->det.setOcclusion(percent);
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_occlusion: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_search_roi(ShmHandle handle, int32_t x, int32_t y,
                                           int32_t w, int32_t h)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_search_roi: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        const int off = (x < 0 || y < 0 || w <= 0 || h <= 0);
        if (!off && (w > (1 << 24) || h > (1 << 24)))
        {
            set_error("shm_set_search_roi: w/h out of range");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->roi_on = off ? 0 : 1;
        inst->roi_x = off ? 0 : x;
        inst->roi_y = off ? 0 : y;
        inst->roi_w = off ? 0 : w;
        inst->roi_h = off ? 0 : h;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_search_roi: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_timeout_ms(ShmHandle handle, double ms)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_timeout_ms: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (ms < 0.0 || ms > 3.6e6)
        {
            set_error("shm_set_timeout_ms: ms must be in [0, 3.6e6] (0 = off)");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->timeout_ms = ms;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_timeout_ms: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_set_polarity(ShmHandle handle, int32_t mode)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_set_polarity: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (mode != 0 && mode != 1)
        {
            set_error("shm_set_polarity: mode must be 0 (ignore) or 1 (same)");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->polarity = mode;
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_set_polarity: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT void SHM_CALL shm_destroy(ShmHandle handle)
{
    if (!handle)
        return;
    std::unique_lock<std::shared_mutex> lk(g_handles_mtx);
    g_handles.erase(reinterpret_cast<uintptr_t>(handle));
    // Any in-flight shm_find() still holds a shared_ptr copy; the instance
    // dies when the last one returns.
}

SHM_EXPORT int SHM_CALL shm_add_template(ShmHandle handle,
                                         const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                         const uint8_t *mask,
                                         float angle_start, float angle_extent, float angle_step,
                                         float scale_min, float scale_max, float scale_step,
                                         int32_t num_features, const char *class_id)
{
    Instance *inst = nullptr;
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_add_template: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        inst = sp.get();

        if (width < 4 || height < 4)
        {
            set_error("shm_add_template: image too small");
            return SHM_ERR_INVALID_ARG;
        }
        if (!gray || !class_id || !class_id[0])
        {
            set_error("shm_add_template: null image/class");
            return SHM_ERR_INVALID_ARG;
        }

        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        if (inst->classes.count(class_id))
        {
            set_error(std::string("shm_add_template: class '") + class_id + "' already trained");
            return SHM_ERR_INVALID_ARG;
        }

        cv::Mat img = wrap(gray, width, height, step);

        // Pad so rotated variants never clip the object (mirror of the manual
        // padding in test.cpp). The padded image center is the anchor that
        // shm_find() reports as (x, y).
        const int pad = static_cast<int>(std::ceil(
            (std::sqrt(double(width) * width + double(height) * height) - std::min(width, height)) / 2.0)) + 1;
        const int W = width + 2 * pad;
        const int H = height + 2 * pad;

        cv::Mat padded_img = cv::Mat::zeros(H, W, CV_8UC1);
        img.copyTo(padded_img(cv::Rect(pad, pad, width, height)));

        cv::Mat padded_mask = cv::Mat::ones(H, W, CV_8UC1) * 255;
        if (mask)
        {
            padded_mask.setTo(0);
            wrap(mask, width, height, step).copyTo(padded_mask(cv::Rect(pad, pad, width, height)));
        }

        // Auto pyramid depth (shm_set_config 0): inspect how many features the
        // template still yields at the coarsest searched level and pick the deepest
        // level that keeps enough model points (HALCON NumLevels='auto'). The
        // resolved value is stored so shm_save / shm_clear see a concrete depth.
        //
        // min_points: 8 at the very least, num_features/16 for feature-rich
        // templates. Measured on the acceptance template: a 270 px template keeps
        // 24-32 features at 1/4 res (depth 3 is safe and ~2.7x faster), a 90 px
        // crop keeps 11 (depth 3 safe, ~7x faster), a 64 px crop keeps NONE - the
        // coarse similarity map would be identically zero and the object could
        // never be found, so depth 2 is mandatory there.
        if (inst->pyramid_depth == 0)
        {
            const int nf_eff = num_features > 0 ? num_features : 63; // 63 = library default
            const int mp = std::max(8, nf_eff / 16);
            inst->pyramid_depth = inst->det.inspectPyramidDepth(padded_img, padded_mask, num_features, mp);
            inst->det.setPyramidDepth(inst->pyramid_depth);
        }

        // Automatic gradient-threshold estimation (opt-in, off by default).
        if (inst->auto_contrast)
        {
            float wk, st;
            if (estimateThresholds(inst->det, padded_img, padded_mask, wk, st))
                inst->det.setThresholds(wk, st);
        }

        const std::vector<float> angles = make_angles(angle_start, angle_extent, angle_step);
        const std::vector<float> scales = make_scales(scale_min, scale_max, scale_step);
        const cv::Point2f center(W / 2.0f, H / 2.0f);
        ClassData &cd = inst->classes[class_id];

        // Keep the padded training image for NCC verification (shm_set_verify_ncc).
        cd.tpl_img = padded_img;
        cd.tpl_valid = cv::Mat::zeros(H, W, CV_8UC1);
        if (mask)
            padded_mask(cv::Rect(pad, pad, width, height)).copyTo(cd.tpl_valid(cv::Rect(pad, pad, width, height)));
        else
            cd.tpl_valid(cv::Rect(pad, pad, width, height)).setTo(255);
        cd.tpl_roi = cv::Rect(pad, pad, width, height);

        int trained = 0;
        for (float scale : scales)
        {
            int base_id = -1;
            float base_angle = 0.f;
            for (float angle : angles)
            {
                int tid;
                if (base_id < 0)
                {
                    // Re-extract features from the warped image for the first
                    // angle of this scale group (scale changes feature content).
                    cv::Mat ws = warp(padded_img, center, angle, scale);
                    cv::Mat wm = warp(padded_mask, center, angle, scale) > 0;
                    tid = inst->det.addTemplate(ws, class_id, wm, num_features);
                    if (tid < 0)
                        break; // no features at this scale, try next scale
                    base_id = tid;
                    base_angle = angle;
                }
                else
                {
                    // Cheap variant: rotate the extracted feature points.
                    tid = inst->det.addTemplate_rotate(class_id, base_id, angle - base_angle, center);
                }

                if (tid >= 0)
                {
                    // Keep infos aligned with template ids even if an earlier
                    // addTemplate failed and left a gap.
                    cd.infos.resize(size_t(inst->det.numTemplates(class_id)));
                    TemplateInfo ti;
                    ti.angle = angle;
                    ti.scale = scale;
                    ti.anchor_x = center.x;
                    ti.anchor_y = center.y;
                    cd.infos[size_t(tid)] = ti;
                    ++trained;
                }
            }
        }

        cd.expected_variants = static_cast<int32_t>(angles.size() * scales.size());
        cd.trained_variants = trained;
        if (trained == 0)
        {
            inst->classes.erase(class_id);
            set_error("shm_add_template: no features extracted (template too small or too flat?)");
            return SHM_ERR_TRAIN_FAILED;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_add_template: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_add_template: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_add_template: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_add_template_roi(ShmHandle handle,
                                             const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                             int32_t roi_x, int32_t roi_y, int32_t roi_w, int32_t roi_h,
                                             int32_t context_pad,
                                             float angle_start, float angle_extent, float angle_step,
                                             float scale_min, float scale_max, float scale_step,
                                             int32_t num_features, const char *class_id)
{
    try
    {
        if (!gray || !class_id || !class_id[0])
        {
            set_error("shm_add_template_roi: null image/class");
            return SHM_ERR_INVALID_ARG;
        }
        if (roi_w < 4 || roi_h < 4 || context_pad < 0 ||
            roi_x < 0 || roi_y < 0 || roi_x + roi_w > width || roi_y + roi_h > height)
        {
            set_error("shm_add_template_roi: ROI out of image or too small");
            return SHM_ERR_INVALID_ARG;
        }

        // Build the context-padded template: ROI expanded by context_pad, filled
        // with the real scene pixels where they exist (zero elsewhere), and a
        // mask that is non-zero only inside the ROI. Features are then extracted
        // only from the object, but their gradient support (blur+Sobel+vote)
        // reads real surrounding pixels instead of BORDER_REPLICATE padding -
        // which is what caps a tight-crop self-match near 70 (note 014).
        const int pad = context_pad;
        const int W = roi_w + 2 * pad;
        const int H = roi_h + 2 * pad;
        cv::Mat src = wrap(gray, width, height, step);
        cv::Mat canvas = cv::Mat::zeros(H, W, CV_8UC1);

        const int sx0 = roi_x - pad, sy0 = roi_y - pad; // scene coord of canvas (0,0)
        const int ix0 = std::max(0, sx0), iy0 = std::max(0, sy0);
        const int ix1 = std::min(width, sx0 + W), iy1 = std::min(height, sy0 + H);
        if (ix1 > ix0 && iy1 > iy0)
            src(cv::Rect(ix0, iy0, ix1 - ix0, iy1 - iy0))
                .copyTo(canvas(cv::Rect(ix0 - sx0, iy0 - sy0, ix1 - ix0, iy1 - iy0)));

        cv::Mat mask = cv::Mat::zeros(H, W, CV_8UC1);
        mask(cv::Rect(pad, pad, roi_w, roi_h)).setTo(255);

        // Delegate: the canvas center == ROI center, so the reported pose is the
        // ROI center, identical to shm_add_template on the tight crop.
        return shm_add_template(handle, canvas.data, W, H, static_cast<int32_t>(canvas.step), mask.data,
                                angle_start, angle_extent, angle_step,
                                scale_min, scale_max, scale_step, num_features, class_id);
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_add_template_roi: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_add_template_roi: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_add_template_roi: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_train_from_samples(ShmHandle handle, int32_t num_samples,
                                               const uint8_t *gray_stack, int32_t width, int32_t height, int32_t step,
                                               const uint8_t *mask_stack,
                                               float angle_start, float angle_extent, float angle_step,
                                               float scale_min, float scale_max, float scale_step,
                                               int32_t num_features, float min_support, const char *class_id)
{
    Instance *inst = nullptr;
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_train_from_samples: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        inst = sp.get();

        if (num_samples < 1)
        {
            set_error("shm_train_from_samples: num_samples must be >= 1");
            return SHM_ERR_INVALID_ARG;
        }
        if (width < 4 || height < 4)
        {
            set_error("shm_train_from_samples: image too small");
            return SHM_ERR_INVALID_ARG;
        }
        if (!gray_stack || !class_id || !class_id[0])
        {
            set_error("shm_train_from_samples: null image/class");
            return SHM_ERR_INVALID_ARG;
        }
        if (!(min_support > 0.f) || min_support > 1.f)
        {
            set_error("shm_train_from_samples: min_support must be in (0,1]");
            return SHM_ERR_INVALID_ARG;
        }

        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        if (inst->classes.count(class_id))
        {
            set_error(std::string("shm_train_from_samples: class '") + class_id + "' already trained");
            return SHM_ERR_INVALID_ARG;
        }

        const int N = static_cast<int>(num_samples);
        const int K = std::max(1, std::min(N, static_cast<int>(std::lround(min_support * N))));
        const size_t step_eff = step > 0 ? static_cast<size_t>(step) : static_cast<size_t>(width);
        const size_t img_stride = static_cast<size_t>(height) * step_eff;

        // Pad every sample with the same geometry (same size => same anchor), so the
        // vote compares features in a common frame and the reported (x,y) matches
        // shm_add_template's convention.
        const int pad = static_cast<int>(std::ceil(
            (std::sqrt(double(width) * width + double(height) * height) - std::min(width, height)) / 2.0)) + 1;
        const int W = width + 2 * pad;
        const int H = height + 2 * pad;
        const cv::Point2f center(W / 2.0f, H / 2.0f);

        std::vector<cv::Mat> padded_imgs(N), padded_masks(N);
        for (int s = 0; s < N; ++s)
        {
            const uint8_t *base = gray_stack + static_cast<size_t>(s) * img_stride;
            cv::Mat img = wrap(base, width, height, step);
            cv::Mat pi = cv::Mat::zeros(H, W, CV_8UC1);
            img.copyTo(pi(cv::Rect(pad, pad, width, height)));
            padded_imgs[s] = pi;

            cv::Mat pm = cv::Mat::ones(H, W, CV_8UC1) * 255;
            if (mask_stack)
            {
                const uint8_t *mbase = mask_stack + static_cast<size_t>(s) * img_stride;
                pm.setTo(0);
                wrap(mbase, width, height, step).copyTo(pm(cv::Rect(pad, pad, width, height)));
            }
            padded_masks[s] = pm;
        }

        // Auto pyramid depth (mirrors shm_add_template): inspect the first sample.
        if (inst->pyramid_depth == 0)
        {
            const int nf_eff = num_features > 0 ? num_features : 63; // 63 = library default
            const int mp = std::max(8, nf_eff / 16);
            inst->pyramid_depth = inst->det.inspectPyramidDepth(padded_imgs[0], padded_masks[0], num_features, mp);
            inst->det.setPyramidDepth(inst->pyramid_depth);
        }

        // Automatic gradient-threshold estimation (opt-in, off by default).
        if (inst->auto_contrast)
        {
            float wk, st;
            if (estimateThresholds(inst->det, padded_imgs[0], padded_masks[0], wk, st))
                inst->det.setThresholds(wk, st);
        }

        const std::vector<float> angles = make_angles(angle_start, angle_extent, angle_step);
        const std::vector<float> scales = make_scales(scale_min, scale_max, scale_step);
        ClassData &cd = inst->classes[class_id];

        // NCC verification uses the first sample (samples are pre-aligned).
        cd.tpl_img = padded_imgs[0];
        cd.tpl_valid = cv::Mat::zeros(H, W, CV_8UC1);
        if (mask_stack)
            padded_masks[0](cv::Rect(pad, pad, width, height)).copyTo(cd.tpl_valid(cv::Rect(pad, pad, width, height)));
        else
            cd.tpl_valid(cv::Rect(pad, pad, width, height)).setTo(255);
        cd.tpl_roi = cv::Rect(pad, pad, width, height);

        int trained = 0;
        for (float scale : scales)
        {
            int base_id = -1;
            float base_angle = 0.f;
            for (float angle : angles)
            {
                int tid;
                if (base_id < 0)
                {
                    // Warp every aligned sample to this (scale, angle) and vote.
                    std::vector<cv::Mat> ws_samples(N), wm_samples(N);
                    for (int s = 0; s < N; ++s)
                    {
                        ws_samples[s] = warp(padded_imgs[s], center, angle, scale);
                        wm_samples[s] = warp(padded_masks[s], center, angle, scale) > 0;
                    }
                    if (N == 1)
                        tid = inst->det.addTemplate(ws_samples[0], class_id, wm_samples[0], num_features);
                    else
                        tid = inst->det.addTemplateMulti(ws_samples, class_id, wm_samples, num_features, K);
                    if (tid < 0)
                        break; // no stable features at this scale, try next scale
                    base_id = tid;
                    base_angle = angle;
                }
                else
                {
                    tid = inst->det.addTemplate_rotate(class_id, base_id, angle - base_angle, center);
                }

                if (tid >= 0)
                {
                    cd.infos.resize(size_t(inst->det.numTemplates(class_id)));
                    TemplateInfo ti;
                    ti.angle = angle;
                    ti.scale = scale;
                    ti.anchor_x = center.x;
                    ti.anchor_y = center.y;
                    cd.infos[size_t(tid)] = ti;
                    ++trained;
                }
            }
        }

        cd.expected_variants = static_cast<int32_t>(angles.size() * scales.size());
        cd.trained_variants = trained;
        if (trained == 0)
        {
            inst->classes.erase(class_id);
            set_error("shm_train_from_samples: no features survived the cross-sample vote");
            return SHM_ERR_TRAIN_FAILED;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_train_from_samples: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_train_from_samples: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_train_from_samples: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_save(ShmHandle handle, const char *path)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_save: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!path || !path[0])
        {
            set_error("shm_save: null path");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        cv::FileStorage fs(path, cv::FileStorage::WRITE);
        if (!fs.isOpened())
        {
            set_error(std::string("shm_save: cannot open '") + path + "'");
            return SHM_ERR_IO;
        }
        fs << "shm_model" << 1
           << "pyramid_depth" << (inst->pyramid_depth == 0 ? 2 : inst->pyramid_depth)
           << "polarity" << inst->polarity
           << "verify_ncc" << inst->verify_ncc
           << "verify_min" << inst->verify_min
           << "verify_rescore" << inst->verify_rescore
           << "verify_shape" << inst->verify_shape
           << "shape_hole_margin" << inst->shape_hole_margin
           << "shape_dark_margin" << inst->shape_dark_margin
           << "shape_hole_r" << inst->shape_hole_r
           << "shape_ann_r0" << inst->shape_ann_r0
           << "shape_ann_r1" << inst->shape_ann_r1
           << "verify_radial" << inst->verify_radial
           << "radial_drop_margin" << inst->radial_drop_margin
           << "radial_snap_ncc" << inst->radial_snap_ncc
           << "radial_core_r" << inst->radial_core_r
           << "radial_out_r0" << inst->radial_out_r0
           << "radial_out_r1" << inst->radial_out_r1
           << "radial_snap_rad" << inst->radial_snap_rad
           << "radial_orient_gate" << inst->radial_orient_gate
           << "verify_pairs" << inst->verify_pairs
           << "pair_tol" << inst->pair_tol
           << "pair_min_frac" << inst->pair_min_frac
           << "pipeline" << inst->pipeline
           << "classes" << "[";
        for (const auto &kv : inst->classes)
        {
            fs << "{";
            inst->det.writeClass(kv.first, fs);
            fs << "infos"
              << "[";
            for (const TemplateInfo &ti : kv.second.infos)
                fs << "{" << "angle" << ti.angle << "scale" << ti.scale
                   << "anchor_x" << ti.anchor_x << "anchor_y" << ti.anchor_y << "}";
            fs << "]";
            // Template image for NCC verification (base64 in YAML); absent in
            // files from older libraries, which shm_set_verify_ncc then rejects.
            if (!kv.second.tpl_img.empty())
                fs << "tpl_img" << kv.second.tpl_img << "tpl_valid" << kv.second.tpl_valid;
            fs << "}";
        }
        fs << "]";
        return SHM_OK;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_save: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_load(ShmHandle handle, const char *path)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_load: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!path || !path[0])
        {
            set_error("shm_load: null path");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);

        cv::FileStorage fs(path, cv::FileStorage::READ);
        if (!fs.isOpened())
        {
            set_error(std::string("shm_load: cannot open '") + path + "'");
            return SHM_ERR_IO;
        }

        inst->det = line2Dup::Detector();
        inst->classes.clear();

        // Restore search configuration (older files lack this field)
        cv::FileNode pd = fs["pyramid_depth"];
        inst->pyramid_depth = pd.empty() ? 2 : static_cast<int>(pd);
        if (inst->pyramid_depth != 2 && inst->pyramid_depth != 3)
            inst->pyramid_depth = 2;
        inst->det.setPyramidDepth(inst->pyramid_depth);
        inst->det.setRefineMode(inst->refine_mode);
        inst->det.setSubpixelEstimator(inst->subpix_est);
        inst->det.setCoarseScoreFactor(inst->score_relax);
        inst->det.setMaxCandidatesPerTemplate(inst->max_cands);
        inst->det.setMaxCandidatesGlobal(inst->max_cands_global);
        inst->det.setFeatureSensitivity(inst->feat_strong, inst->feat_nms);
        // Occlusion is a search-time knob (not stored in the file), but the pad
        // bookkeeping lives in the API while the score budget lives in the
        // detector: rebuilding the detector above without re-applying it would
        // leave a loaded handle padding the scene while scoring against the
        // FULL feature budget (clipped parts then score far too low).
        inst->det.setOcclusion(inst->occlusion);
        // NCC verification configuration (older files lack these fields)
        cv::FileNode pol = fs["polarity"];
        inst->polarity = pol.empty() ? 0 : static_cast<int>(pol);
        cv::FileNode vn = fs["verify_ncc"];
        inst->verify_ncc = vn.empty() ? 0 : static_cast<int>(vn);
        cv::FileNode vm = fs["verify_min"];
        inst->verify_min = vm.empty() ? 0.f : static_cast<float>(vm);
        cv::FileNode vr = fs["verify_rescore"];
        inst->verify_rescore = vr.empty() ? 0 : static_cast<int>(vr);
        // Shape verification configuration (older files lack these fields)
        cv::FileNode vs = fs["verify_shape"];
        inst->verify_shape = vs.empty() ? 0 : static_cast<int>(vs);
        cv::FileNode shm_ = fs["shape_hole_margin"];
        inst->shape_hole_margin = shm_.empty() ? 4.f : static_cast<float>(shm_);
        cv::FileNode sdm = fs["shape_dark_margin"];
        inst->shape_dark_margin = sdm.empty() ? 0.3f : static_cast<float>(sdm);
        cv::FileNode shr = fs["shape_hole_r"];
        inst->shape_hole_r = shr.empty() ? 0.f : static_cast<float>(shr);
        cv::FileNode sa0 = fs["shape_ann_r0"];
        inst->shape_ann_r0 = sa0.empty() ? 0.f : static_cast<float>(sa0);
        cv::FileNode sa1 = fs["shape_ann_r1"];
        inst->shape_ann_r1 = sa1.empty() ? 0.f : static_cast<float>(sa1);
        // A shape config that cannot be applied (older/partial file) must never
        // silently gate: disable rather than run with inconsistent radii.
        if (inst->verify_shape &&
            !(inst->shape_hole_r > 0.f && inst->shape_hole_r < inst->shape_ann_r0 &&
              inst->shape_ann_r0 < inst->shape_ann_r1))
            inst->verify_shape = 0;
        // Radial verification configuration (older files lack these fields)
        cv::FileNode vr2 = fs["verify_radial"];
        inst->verify_radial = vr2.empty() ? 0 : static_cast<int>(vr2);
        cv::FileNode rdm = fs["radial_drop_margin"];
        inst->radial_drop_margin = rdm.empty() ? 10.f : static_cast<float>(rdm);
        cv::FileNode rsn = fs["radial_snap_ncc"];
        inst->radial_snap_ncc = rsn.empty() ? 0.f : static_cast<float>(rsn);
        cv::FileNode rcr = fs["radial_core_r"];
        inst->radial_core_r = rcr.empty() ? 0.f : static_cast<float>(rcr);
        cv::FileNode rr0 = fs["radial_out_r0"];
        inst->radial_out_r0 = rr0.empty() ? 0.f : static_cast<float>(rr0);
        cv::FileNode rr1 = fs["radial_out_r1"];
        inst->radial_out_r1 = rr1.empty() ? 0.f : static_cast<float>(rr1);
        cv::FileNode rsr = fs["radial_snap_rad"];
        inst->radial_snap_rad = rsr.empty() ? 16.f : static_cast<float>(rsr);
        cv::FileNode rog = fs["radial_orient_gate"];
        inst->radial_orient_gate = rog.empty() ? -1.f : static_cast<float>(rog);
        cv::FileNode pl = fs["pipeline"];
        inst->pipeline = pl.empty() ? 0 : static_cast<int>(pl);
        cv::FileNode vp = fs["verify_pairs"];
        inst->verify_pairs = vp.empty() ? 0 : static_cast<int>(vp);
        cv::FileNode pt = fs["pair_tol"];
        inst->pair_tol = pt.empty() ? 4.f : static_cast<float>(pt);
        cv::FileNode pmf = fs["pair_min_frac"];
        inst->pair_min_frac = pmf.empty() ? 0.5f : static_cast<float>(pmf);
        if (inst->verify_pairs && !(inst->pair_tol >= 0.5f && inst->pair_tol <= 32.f &&
                                    inst->pair_min_frac > 0.f && inst->pair_min_frac <= 1.f))
            inst->verify_pairs = 0;
        if (inst->verify_radial &&
            !(inst->radial_core_r > 0.f && inst->radial_core_r < inst->radial_out_r0 &&
              inst->radial_out_r0 < inst->radial_out_r1))
            inst->verify_radial = 0;

        cv::FileNode classes = fs["classes"];
        for (cv::FileNodeIterator it = classes.begin(); it != classes.end(); ++it)
        {
            std::string class_id = inst->det.readClass(*it);
            ClassData cd;
            cv::FileNode infos = (*it)["infos"];
            for (cv::FileNodeIterator iit = infos.begin(); iit != infos.end(); ++iit)
            {
                TemplateInfo ti;
                (*iit)["angle"] >> ti.angle;
                (*iit)["scale"] >> ti.scale;
                (*iit)["anchor_x"] >> ti.anchor_x;
                (*iit)["anchor_y"] >> ti.anchor_y;
                cd.infos.push_back(ti);
            }
            cv::FileNode tim = (*it)["tpl_img"];
            if (!tim.empty())
            {
                tim >> cd.tpl_img;
                (*it)["tpl_valid"] >> cd.tpl_valid;
                cd.tpl_roi = cv::boundingRect(cd.tpl_valid);
            }
            inst->classes[class_id] = cd;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_load: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_load: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_clear(ShmHandle handle)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_clear: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::unique_lock<std::shared_mutex> lk(inst->mtx);
        inst->det = line2Dup::Detector();
        // Re-apply instance-level config that the fresh detector lost
        // (same as shm_load does after replacing the detector). Depth 0 = auto
        // not yet resolved: leave the fresh detector's default; the next
        // shm_add_template resolves it.
        if (inst->pyramid_depth == 2 || inst->pyramid_depth == 3)
            inst->det.setPyramidDepth(inst->pyramid_depth);
        inst->det.setRefineMode(inst->refine_mode);
        inst->det.setSubpixelEstimator(inst->subpix_est);
        inst->det.setCoarseScoreFactor(inst->score_relax);
        inst->det.setMaxCandidatesPerTemplate(inst->max_cands);
        inst->det.setMaxCandidatesGlobal(inst->max_cands_global);
        inst->det.setFeatureSensitivity(inst->feat_strong, inst->feat_nms);
        inst->det.setOcclusion(inst->occlusion); // see shm_load: budget lives in the detector
        inst->classes.clear();
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_clear: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

/* shm_setup: one-call station bring-up from a setup file (written by
 * docs/review/tools/tuner.py or by hand). The YAML carries the template image
 * (or a source image + ROI for the context recipe), the training parameters,
 * the production settings, and the calibrated min_score. Order of operations
 * is fixed: pre-train settings (pyramid depth, auto_contrast, feature
 * sensitivity) -> train -> post-train settings (refine, ICP knobs, candidate
 * caps, occlusion, polarity). Every step reuses the exported functions, so
 * all their validation and error strings apply unchanged. Relative image
 * paths resolve against the config file's directory. out_min_score (nullable)
 * receives the calibrated threshold so the caller can pass it to shm_find.
 * Returns SHM_ERR_IO (file/template unreadable), SHM_ERR_INVALID_ARG (missing
 * keys, bad ROI), or the training error code. */
SHM_EXPORT int SHM_CALL shm_setup(ShmHandle handle, const char *config_path,
                                  double *out_min_score)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_setup: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!config_path || !config_path[0])
        {
            set_error("shm_setup: null config path");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();

        // Read the config into memory: the bundled YAML parser requires the
        // %YAML:1.0 directive, so plain hand-written files get it prepended
        // (shm_save-written files already carry it and pass through untouched).
        std::string text;
        {
            std::ifstream in(config_path, std::ios::binary);
            if (!in)
            {
                set_error(std::string("shm_setup: cannot open '") + config_path + "'");
                return SHM_ERR_IO;
            }
            std::ostringstream ss;
            ss << in.rdbuf();
            text = ss.str();
        }
        if (text.compare(0, 6, "%YAML:") != 0)
            text = "%YAML:1.0\n" + text;
        cv::FileStorage fs(text, cv::FileStorage::READ | cv::FileStorage::MEMORY);
        if (!fs.isOpened())
        {
            set_error(std::string("shm_setup: cannot parse '") + config_path + "' as YAML");
            return SHM_ERR_IO;
        }
        auto rd_str = [&](const char *key, std::string &dst) {
            cv::FileNode n = fs[key];
            if (!n.empty())
                n >> dst;
        };
        auto rd_int = [&](const char *key, int def) {
            cv::FileNode n = fs[key];
            return n.empty() ? def : static_cast<int>(n);
        };
        auto rd_flt = [&](const char *key, float def) {
            cv::FileNode n = fs[key];
            return n.empty() ? def : static_cast<float>(n);
        };
        cv::FileNode st = fs["settings"];
        auto st_int = [&](const char *key, int def) {
            if (st.empty())
                return def;
            cv::FileNode n = st[key];
            return n.empty() ? def : static_cast<int>(n);
        };
        auto st_flt = [&](const char *key, float def) {
            if (st.empty())
                return def;
            cv::FileNode n = st[key];
            return n.empty() ? def : static_cast<float>(n);
        };

        std::string class_id, tpl_name, src_name;
        rd_str("class_id", class_id);
        rd_str("template", tpl_name);
        rd_str("source", src_name);
        if (class_id.empty())
        {
            set_error("shm_setup: config needs class_id");
            return SHM_ERR_INVALID_ARG;
        }
        std::filesystem::path dir = std::filesystem::path(config_path).parent_path();
        auto resolve = [&](const std::string &p) {
            std::filesystem::path f(p);
            return f.is_absolute() ? f : dir / f;
        };

        // ROI (context) training when source+roi are given; tight template otherwise.
        std::vector<int> roi;
        cv::FileNode rn = fs["roi"];
        if (!rn.empty())
            rn >> roi;
        const bool use_roi = !src_name.empty();
        if (use_roi && (roi.size() != 4 || roi[2] <= 0 || roi[3] <= 0))
        {
            set_error("shm_setup: roi must be [x, y, w, h] with w,h > 0");
            return SHM_ERR_INVALID_ARG;
        }
        if (!use_roi && tpl_name.empty())
        {
            set_error("shm_setup: config needs template (or source + roi)");
            return SHM_ERR_INVALID_ARG;
        }

        // Pre-train settings (order matters: depth and feature knobs must be
        // set before training).
        int rc = shm_set_config(handle, st_int("pyramid_depth", 2));
        if (rc != SHM_OK)
            return rc;
        const int autoc = st_int("auto_contrast", 0);
        if (autoc)
        {
            rc = shm_set_auto_contrast(handle, autoc);
            if (rc != SHM_OK)
                return rc;
        }
        const float feat_strong = st_flt("feature_strong", 0.f);
        const int feat_nms = st_int("feature_nms", 0);
        if (feat_strong != 0.f || feat_nms != 0)
        {
            rc = shm_set_feature_sensitivity(handle, feat_strong, feat_nms);
            if (rc != SHM_OK)
                return rc;
        }

        const float astart = rd_flt("angle_start", 0.f);
        const float aextent = rd_flt("angle_extent", 0.f);
        const float astep = rd_flt("angle_step", 0.f);
        const float smin = rd_flt("scale_min", 0.f);
        const float smax = rd_flt("scale_max", 0.f);
        const float sstep = rd_flt("scale_step", 0.f);
        const int nfeat = rd_int("num_features", 128);

        if (use_roi)
        {
            cv::Mat src = cv::imread(resolve(src_name).string(), cv::IMREAD_GRAYSCALE);
            if (src.empty())
            {
                set_error(std::string("shm_setup: cannot read source image '") + src_name + "'");
                return SHM_ERR_IO;
            }
            if (roi[0] < 0 || roi[1] < 0 || roi[2] > src.cols || roi[3] > src.rows ||
                roi[0] + roi[2] > src.cols || roi[1] + roi[3] > src.rows)
            {
                set_error("shm_setup: roi outside the source image");
                return SHM_ERR_INVALID_ARG;
            }
            const int pad = rd_int("context_pad", 12);
            rc = shm_add_template_roi(handle, src.data, src.cols, src.rows, static_cast<int>(src.step[0]),
                                      roi[0], roi[1], roi[2], roi[3], pad,
                                      astart, aextent, astep, smin, smax, sstep, nfeat,
                                      class_id.c_str());
        }
        else
        {
            cv::Mat tpl = cv::imread(resolve(tpl_name).string(), cv::IMREAD_GRAYSCALE);
            if (tpl.empty())
            {
                set_error(std::string("shm_setup: cannot read template image '") + tpl_name + "'");
                return SHM_ERR_IO;
            }
            rc = shm_add_template(handle, tpl.data, tpl.cols, tpl.rows, static_cast<int>(tpl.step[0]),
                                  nullptr, astart, aextent, astep, smin, smax, sstep, nfeat,
                                  class_id.c_str());
        }
        if (rc != SHM_OK)
            return rc;

        // Post-train settings (all callable any time; applied for convenience).
        // refine family: shm_set_subpixel is an alias for refine 1 (and 0
        // resets refine to 0), so resolve the two keys here rather than
        // replaying both: an explicit refine wins; subpixel alone means 1.
        const int refine = st["refine"].empty() ? (st_int("subpixel", 0) ? 1 : 0)
                                                : static_cast<int>(st["refine"]);
        if ((rc = shm_set_refine(handle, refine)) != SHM_OK) return rc;
        if ((rc = shm_set_subpixel_estimator(handle, st_int("subpixel_estimator", 0))) != SHM_OK) return rc;
        if ((rc = shm_set_icp_float_points(handle, st_int("icp_float_points", 0))) != SHM_OK) return rc;
        if ((rc = shm_set_icp_corr(handle, st_int("icp_corr", 0))) != SHM_OK) return rc;
        if ((rc = shm_set_icp_scale(handle, st_int("icp_scale", 0))) != SHM_OK) return rc;
        if ((rc = shm_set_max_deformation(handle, st_flt("max_deformation", 3.f))) != SHM_OK) return rc;
        if ((rc = shm_set_score_relax(handle, st_flt("score_relax", 1.f))) != SHM_OK) return rc;
        if ((rc = shm_set_max_candidates(handle, st_int("max_candidates", 0))) != SHM_OK) return rc;
        if ((rc = shm_set_max_candidates_global(handle, st_int("max_candidates_global", 0))) != SHM_OK) return rc;
        if ((rc = shm_set_occlusion(handle, st_int("occlusion", 0))) != SHM_OK) return rc;
        if ((rc = shm_set_polarity(handle, st_int("polarity", 0))) != SHM_OK) return rc;

        if (out_min_score)
            *out_min_score = rd_flt("min_score", 0.f);
        (void)inst; // settings applied through the exported setters (each locks)
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_setup: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_num_templates(ShmHandle handle, const char *class_id)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_num_templates: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx);
        if (!class_id || !class_id[0])
            return inst->det.numTemplates();
        return inst->det.numTemplates(class_id);
    }
    catch (...)
    {
        set_error("shm_num_templates: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_get_train_report(ShmHandle handle, const char *class_id,
                                             int32_t *out_expected, int32_t *out_trained)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_get_train_report: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!class_id || !class_id[0] || !out_expected || !out_trained)
        {
            set_error("shm_get_train_report: class_id and both outputs required");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx);
        auto it = inst->classes.find(class_id);
        if (it == inst->classes.end())
        {
            set_error(std::string("shm_get_train_report: class '") + class_id + "' not trained");
            return SHM_ERR_NOT_TRAINED;
        }
        const ClassData &cd = it->second;
        if (cd.expected_variants < 0)
        {
            // Model loaded from file: per-variant provenance is not stored, so
            // report the loaded variant count for both (no degradation claim).
            int32_t n = inst->det.numTemplates(class_id);
            *out_expected = n;
            *out_trained = n;
        }
        else
        {
            *out_expected = cd.expected_variants;
            *out_trained = cd.trained_variants;
        }
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_get_train_report: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_get_model_features(ShmHandle handle, const char *class_id,
                                               int32_t template_id,
                                               double *xs, double *ys, double *angles,
                                               int32_t max_features, int32_t *out_count)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_get_model_features: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!class_id || !class_id[0] || !out_count || max_features < 0)
        {
            set_error("shm_get_model_features: class_id and out_count are required");
            return SHM_ERR_INVALID_ARG;
        }
        const bool want = xs && ys && angles;
        if (!want && (xs || ys || angles))
        {
            set_error("shm_get_model_features: xs/ys/angles must all be buffers or all NULL");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx);
        if (!inst->classes.count(class_id))
        {
            set_error(std::string("shm_get_model_features: unknown class '") + class_id + "'");
            return SHM_ERR_INVALID_ARG;
        }
        const int n = inst->det.numTemplates(class_id);
        if (template_id < 0 || template_id >= n)
        {
            set_error("shm_get_model_features: template_id out of range");
            return SHM_ERR_INVALID_ARG;
        }
        const std::vector<line2Dup::Template> &tp = inst->det.getTemplates(class_id, template_id);
        if (tp.empty())
        {
            set_error("shm_get_model_features: template has no levels");
            return SHM_ERR_INTERNAL;
        }
        const std::vector<line2Dup::Feature> &feats = tp[0].features;
        *out_count = static_cast<int32_t>(feats.size());
        if (want)
        {
            if (max_features < static_cast<int32_t>(feats.size()))
            {
                set_error("shm_get_model_features: buffers smaller than feature count");
                return SHM_ERR_INVALID_ARG;
            }
            for (size_t i = 0; i < feats.size(); ++i)
            {
                xs[i] = feats[i].x;
                ys[i] = feats[i].y;
                angles[i] = feats[i].theta;
            }
        }
        return SHM_OK;
    }
    catch (...)
    {
        set_error("shm_get_model_features: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_find(ShmHandle handle,
                                 const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                 const char *class_id,
                                 float min_score, int32_t max_matches, float max_overlap,
                                 double *xs, double *ys, double *angles, double *scales, double *scores,
                                 int32_t *out_count)
{
    try
    {
        PROF(t_tot, api_total);
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_find: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!gray || width <= 0 || height <= 0 || max_matches <= 0 || !out_count ||
            !xs || !ys || !angles || !scales || !scores)
        {
            set_error("shm_find: null buffer or bad argument");
            return SHM_ERR_INVALID_ARG;
        }
        *out_count = 0;

        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx); // concurrent finds allowed

        if (inst->det.numTemplates() == 0)
        {
            set_error("shm_find: no templates trained/loaded");
            return SHM_ERR_NOT_TRAINED;
        }

        // Wall-clock budget (shm_set_timeout_ms): bounds the per-candidate
        // pipeline (verification gates, pair gate, ICP refinement). Checked
        // between candidates, never mid-candidate; the coarse scan is not
        // interrupted (its cost is bounded by the search space, not by this
        // knob). On expiry the find returns what it already accepted, so
        // results depend on machine load - inherent to wall-clock timeouts
        // (Cognex/HALCON document the same). 0 (default) = off = bit-identical.
        const auto t_deadline =
            inst->timeout_ms > 0.0
                ? std::chrono::steady_clock::now() +
                      std::chrono::duration<double, std::milli>(inst->timeout_ms)
                : std::chrono::steady_clock::time_point::max();
        const auto timed_out = [&t_deadline]
        { return std::chrono::steady_clock::now() > t_deadline; };

        cv::Mat img = wrap(gray, width, height, step);

        // Search domain (shm_set_search_roi): crop the scene to the rectangle the
        // part may appear in BEFORE any preprocessing, so the coarse scan (the
        // dominant cost: scan area x features x templates) only covers that
        // region. Everything downstream - alignment padding, the occlusion pad
        // and its "true frame", the verification warps - works on the crop, so
        // the ROI also defines the frame that clipping is measured against.
        // Output x/y are shifted back to the caller's coordinate system.
        int roi_ox = 0, roi_oy = 0;
        if (inst->roi_on)
        {
            cv::Rect r(inst->roi_x, inst->roi_y, inst->roi_w, inst->roi_h);
            r &= cv::Rect(0, 0, width, height);
            if (r.empty())
            {
                *out_count = 0; // ROI misses the image: zero matches, not an error
                return SHM_OK;
            }
            img = img(r);
            roi_ox = r.x;
            roi_oy = r.y;
            width = r.width;
            height = r.height;
        }

        // line2Dup requires (rows*cols) % 16 (SIMD: % mipp width) and each
        // pyramid level divisible by its T. Padding every dimension up to a
        // multiple of 16 satisfies all of it for the 2-level pyramid; the
        // 3-level pyramid (T=16 at 1/16 scale) needs multiples of 64.
        cv::Mat scene = img;
        const int align = inst->pyramid_depth >= 3 ? 64 : 16;
        const int W2 = (width + align - 1) & ~(align - 1);
        const int H2 = (height + align - 1) & ~(align - 1);
        if (W2 != width || H2 != height || !img.isContinuous())
        {
            // Build the padded buffer as a FRESH Mat, never by assigning the
            // zeros MatExpr to scene: `scene = cv::Mat::zeros(H2, W2, t)` is a
            // MatExpr assignment that REUSES scene's current buffer when the
            // size and type already match (documented OpenCV behaviour). When
            // the scene is a non-continuous view of the caller's image with
            // aligned dimensions (a shm_set_search_roi crop), that buffer is
            // the caller's memory and the zeros fill erases the caller's
            // image in place (measured: the ROI region came back zeroed).
            cv::Mat padded = cv::Mat::zeros(H2, W2, CV_8UC1);
            img.copyTo(padded(cv::Rect(0, 0, width, height)));
            scene = padded;
        }

        std::vector<std::string> class_ids;
        if (class_id && class_id[0])
        {
            if (!inst->classes.count(class_id))
            {
                set_error(std::string("shm_find: unknown class '") + class_id + "'");
                return SHM_ERR_INVALID_ARG;
            }
            class_ids.push_back(class_id);
        }

        // Occlusion tolerance (shm_set_occlusion): pad the scene so poses whose
        // template bounding box extends beyond the true frame are evaluated at
        // all (partially out-of-frame parts). The border REPLICATES the frame
        // content: a constant border would create a step edge along the true
        // frame that straight model edges harvest for free credit (measured:
        // ~84 raw credit on the torture set). Out-of-frame features find no
        // real edge in the replicated band, so they simply fail to contribute,
        // while the detector's budget denominator (numFeatures - allowed)
        // implements the PatMax-style "up to percent% may be missing" scoring.
        // The pad is sized from the largest level-0 template bbox among the
        // searched classes and rounded up to the pyramid alignment. Internal
        // coordinates stay in padded space; the output loop shifts x/y back.
        int occl_pad = 0;
        if (inst->occlusion > 0)
        {
            int max_ext = 0;
            for (const auto &kv : inst->classes)
            {
                if (!class_ids.empty() && kv.first != class_ids[0])
                    continue;
                for (size_t t = 0; t < kv.second.infos.size(); ++t)
                {
                    const std::vector<line2Dup::Template> &tp =
                        inst->det.getTemplates(kv.first, int(t));
                    if (!tp.empty())
                        max_ext = std::max(max_ext, std::max(tp[0].width, tp[0].height));
                }
            }
            occl_pad = int(std::ceil(inst->occlusion / 100.0 * max_ext));
            occl_pad = (occl_pad + align - 1) & ~(align - 1);
            if (occl_pad > 0)
            {
                // REPLICATE, not constant: a black border creates a strong step
                // edge along the true frame (a "seam") that straight model edges
                // near the boundary harvest for free credit - measured on the
                // Cognex torture set: a false out-of-frame pose earned ~84 raw
                // credit from the seam alone. Replicated border content produces
                // no step, so out-of-frame features see a content continuation
                // (mostly flat) instead of an artificial straight edge. Padded
                // straight from the true image so the alignment pad adds no seam.
                cv::Mat padded;
                cv::copyMakeBorder(img, padded, occl_pad, occl_pad + (H2 - height),
                                   occl_pad, occl_pad + (W2 - width), cv::BORDER_REPLICATE);
                scene = padded;
            }
        }

        std::vector<line2Dup::Match> matches;
        // Per-pose occlusion normalization: the true frame inside the padded
        // scene (see padding above). Features clipped by it are excused exactly,
        // separate from the in-frame occlusion budget in the detector.
        line2Dup::OcclInfo occl_info;
        const line2Dup::OcclInfo *occl = nullptr;
        if (inst->occlusion > 0)
        {
            occl_info.valid = cv::Rect(occl_pad, occl_pad, width, height);
            occl = &occl_info;
        }
        { PROF(t_m, api_match); matches = inst->det.match(scene, min_score, class_ids, cv::Mat(), occl); }

        struct Result
        {
            double x, y, angle, scale, score;
            cv::RotatedRect rect;
            size_t match_idx = 0;              // index into matches (for ICP)
            const line2Dup::Template *tp0 = nullptr; // level-0 template (for ICP)
            const TemplateInfo *ti = nullptr;  // training-time metadata (for ICP)
            const ClassData *cd = nullptr;     // class data (for NCC verification)
        };
        std::vector<Result> results;
        results.reserve(matches.size());
        std::vector<int> keep;
        {
        PROF(t_n, api_nms);

        for (size_t mi = 0; mi < matches.size(); ++mi)
        {
            const line2Dup::Match &m = matches[mi];
            auto cd = m.class_id ? inst->classes.find(*m.class_id) : inst->classes.end();
            if (cd == inst->classes.end() || m.template_id < 0 ||
                size_t(m.template_id) >= cd->second.infos.size())
                continue; // defensive: template without recorded info
            const TemplateInfo &ti = cd->second.infos[size_t(m.template_id)];
            const std::vector<line2Dup::Template> &tp = inst->det.getTemplates(*m.class_id, m.template_id);

            Result r;
            r.x = double(m.x) + double(m.dx) - tp[0].tl_x + ti.anchor_x;
            r.y = double(m.y) + double(m.dy) - tp[0].tl_y + ti.anchor_y;
            // ICP (refine mode 2) may have corrected the template angle; the
            // score stays the template-match score and the scale is not refined.
            r.angle = wrap_angle_deg(double(ti.angle) + double(m.dangle));
            r.scale = ti.scale;
            r.score = m.similarity;
            r.rect = cv::RotatedRect(cv::Point2f(float(r.x), float(r.y)),
                                     cv::Size2f(float(tp[0].width) * ti.scale,
                                                float(tp[0].height) * ti.scale),
                                     -float(r.angle));
            r.match_idx = mi;
            r.tp0 = &tp[0];
            r.ti = &ti;
            r.cd = &cd->second;
            results.push_back(r);
        }

        // match() returns best-first; NMS keeps the best of each cluster.
        // Edge-pair gate (see shm_set_verify_pairs): run lazily IN best-first
        // order during NMS. The raw above-threshold list is huge (measured:
        // 13,315 raw results for one clean 1336x871 scene at the unified
        // setting; gating them all cost 85 s/find), so:
        //  - a candidate suppressed (same overlap test as nms_rotated) by an
        //    already accepted, gate-passing result can never be returned and
        //    is skipped without a gate;
        //  - the first max_matches accepted results are the complete output
        //    (all later raw candidates have lower score), so the loop stops.
        // This returns exactly what gate-all + NMS + top-max_matches returns
        // without paying for suppressed candidates. It is also why a mosaic's
        // huge footprint cannot hide the true pose: a failed candidate is
        // never accepted, so it never suppresses anything.
        if (inst->verify_pairs)
        {
            PROF(t_vp, v_pairs);
            std::map<const ClassData *, PairRef> prefs;
            // True frame inside the (possibly padded) scene, for the occlusion
            // handling of pairFrac.
            const cv::Rect occl_valid(occl_pad, occl_pad, width, height);
            const cv::Rect *const valid_ptr = occl_pad > 0 ? &occl_valid : nullptr;
            cv::Mat E; // warp target reused across candidates (same ROI size)
            size_t w = 0;
            std::vector<cv::RotatedRect> accepted_rects;
            accepted_rects.reserve(size_t(max_matches));
            for (size_t i = 0; i < results.size(); ++i)
            {
                if (timed_out())
                    break; // budget spent: gate-passing survivors so far are the result
                Result &r = results[i];
                if (max_overlap > 0.f)
                {
                    bool suppressed = false;
                    for (size_t j = 0; j < accepted_rects.size(); ++j)
                        if (shm::rotated_overlap(r.rect, accepted_rects[j]) > max_overlap)
                        {
                            suppressed = true;
                            break;
                        }
                    if (suppressed)
                        continue;
                }
                bool warp_ok = false;
                if (r.cd && r.ti)
                    warp_ok = warpAtPose(scene, *r.cd, r.x, r.y, r.angle, r.scale,
                                         r.ti->anchor_x, r.ti->anchor_y, E);
                if (!r.cd || !r.ti || !warp_ok)
                {
                    set_error("shm_find: pose verification unavailable: the model was loaded from a file "
                              "without template images; retrain and save with the current library");
                    return SHM_ERR_NOT_TRAINED;
                }
                auto it = prefs.find(r.cd);
                if (it == prefs.end())
                {
                    PairRef ref;
                    pairRefOf(r.cd->tpl_img(r.cd->tpl_roi), r.cd->tpl_valid(r.cd->tpl_roi), ref);
                    it = prefs.emplace(r.cd, std::move(ref)).first;
                }
                // Forward map template-grid -> scene (inverse of warpAtPose):
                // q = A*(p_roi + roi.tl - anchor) + (x, y).
                const double a = r.angle * CV_PI / 180.0;
                const double al = r.scale * std::cos(a), be = r.scale * std::sin(a);
                const double dx0 = double(r.cd->tpl_roi.x) - r.ti->anchor_x;
                const double dy0 = double(r.cd->tpl_roi.y) - r.ti->anchor_y;
                double frac = 1.0;
                pairFrac(E, it->second, inst->pair_tol, valid_ptr, al, be,
                         al * dx0 + be * dy0 + r.x, -be * dx0 + al * dy0 + r.y,
                         kPairMaxR * r.scale + 2.0, frac);
                const bool pass = frac >= inst->pair_min_frac;
                if (pass)
                {
                    results[w++] = r;
                    if (max_overlap > 0.f)
                        accepted_rects.push_back(r.rect);
                    if (int32_t(w) >= max_matches)
                        break;
                }
            }
            results.resize(w);
        }
        std::vector<float> scores_v(results.size());
        std::vector<cv::RotatedRect> rects_v(results.size());
        for (size_t i = 0; i < results.size(); ++i)
        {
            scores_v[i] = float(results[i].score);
            rects_v[i] = results[i].rect;
        }
        if (max_overlap > 0.f && !results.empty())
            keep = shm::nms_rotated(rects_v, scores_v, max_overlap);
        else
            keep.resize(results.size());
        if (max_overlap <= 0.f)
            std::iota(keep.begin(), keep.end(), 0);

        // NMS kept indices are in best-first order already (nms processes best-first)
        std::sort(keep.begin(), keep.end(),
                  [&](int a, int b) { return results[size_t(a)].score > results[size_t(b)].score; });
        }

        const int32_t n = std::min<int32_t>(int32_t(keep.size()), max_matches);
        const bool any_verify = inst->verify_ncc || inst->verify_shape || inst->verify_radial ||
                                inst->polarity == 1;
        // Pipeline modes (shm_set_pipeline). Mode 1 runs the verification gates
        // on the pre-ICP (parabolic) poses and refines only the survivors:
        // same gates, same code, but they judge a different pose, so a dataset
        // must re-validate recall with the mode on. Mode 0 (default) keeps the
        // historical order: ICP first, gates on the refined poses.
        const bool verify_first = inst->pipeline == 1 && any_verify;

        // Opt-in pose verification. shm_set_verify_ncc: masked NCC re-check of
        // each candidate at its current pose; drop below gate, optionally
        // rescore to ncc*100 and re-sort. shm_set_verify_shape:
        // template-relative interior-structure check (hole/annulus contrast and
        // annulus dark fraction) that rejects ring-vs-blob style confusers.
        // shm_set_verify_radial: template-relative radial-falloff check with an
        // optional NCC-max translation snap (writes the snapped pose back into
        // r.x/r.y). All share one scene->template warp per candidate. Returns
        // the survivor count, or a negative error code (set_error already done).
        auto run_verify = [&](int32_t n_in) -> int32_t
        {
            PROF(t_v, api_verify);
            std::map<std::pair<const ClassData *, std::pair<int, int>>, ShapeRef> refs;
            std::map<std::pair<const ClassData *, std::pair<int, int>>, RadialRef> rrefs;
            std::map<const ClassData *, PolarityRef> prefs_pol;
            std::vector<int> passed;
            passed.reserve(size_t(n_in));
            cv::Mat E; // warp target reused across candidates (same ROI size):
                       // warpAffine rewrites it fully, only the allocation is shared
            for (int32_t i = 0; i < n_in; ++i)
            {
                if (timed_out())
                    break; // budget spent: survivors so far are the result
                Result &r = results[size_t(keep[size_t(i)])];
                PROF_COUNT(cnt_verify);
                bool warp_ok = false;
                if (r.cd && r.ti)
                { PROF(t_w, v_warp); warp_ok = warpAtPose(scene, *r.cd, r.x, r.y, r.angle, r.scale,
                                r.ti->anchor_x, r.ti->anchor_y, E); }
                if (!r.cd || !r.ti || !warp_ok)
                {
                    set_error("shm_find: pose verification unavailable: the model was loaded from a file "
                              "without template images; retrain and save with the current library");
                    return SHM_ERR_NOT_TRAINED;
                }
                if (inst->verify_ncc)
                {
                    PROF(t_nc, v_ncc);
                    const cv::Mat T = r.cd->tpl_img(r.cd->tpl_roi);
                    const cv::Mat V = r.cd->tpl_valid(r.cd->tpl_roi);
                    double ncc = 0.0;
                    nccFromPatch(E, T, V, ncc);
                    if (ncc < double(inst->verify_min))
                        continue;
                    if (inst->verify_rescore)
                        r.score = std::max(0.0, std::min(100.0, ncc * 100.0));
                }
                if (inst->polarity == 1)
                {
                    PROF(t_pol, v_pol);
                    auto pit = prefs_pol.find(r.cd);
                    if (pit == prefs_pol.end())
                    {
                        PolarityRef ref;
                        polarityRefOf(r.cd->tpl_img(r.cd->tpl_roi), ref);
                        pit = prefs_pol.emplace(r.cd, ref).first;
                    }
                    double cos_pol = 0.0;
                    if (!polarityCheck(E, pit->second, cos_pol))
                        continue; // gradient field opposes the template: inverted
                }
                if (inst->verify_shape || inst->verify_radial)
                {
                    const cv::Mat V = r.cd->tpl_valid(r.cd->tpl_roi);
                    const double acx = r.ti->anchor_x - r.cd->tpl_roi.x;
                    const double acy = r.ti->anchor_y - r.cd->tpl_roi.y;
                    auto key = std::make_pair(
                        static_cast<const ClassData *>(r.cd),
                        std::make_pair(int(std::lround(acx * 16)), int(std::lround(acy * 16))));
                    if (inst->verify_shape)
                    {
                        auto it = refs.find(key);
                        if (it == refs.end())
                        {
                            ShapeRef ref;
                            shapeRefOf(r.cd->tpl_img(r.cd->tpl_roi), V, acx, acy,
                                       inst->shape_hole_r, inst->shape_ann_r0, inst->shape_ann_r1, ref);
                            it = refs.emplace(key, ref).first;
                        }
                        bool pass = true;
                        { PROF(t_sh, v_shape);
                        shapeCheck(E, V, acx, acy, inst->shape_hole_r, inst->shape_ann_r0,
                                   inst->shape_ann_r1, it->second, inst->shape_hole_margin,
                                   inst->shape_dark_margin, pass); }
                        if (!pass)
                            continue;
                    }
                    if (inst->verify_radial)
                    {
                        auto it = rrefs.find(key);
                        if (it == rrefs.end())
                        {
                            RadialRef ref;
                            radialRefOf(r.cd->tpl_img(r.cd->tpl_roi), V, acx, acy,
                                        inst->radial_core_r, inst->radial_out_r0,
                                        inst->radial_out_r1, ref);
                            it = rrefs.emplace(key, ref).first;
                        }
                        if (!radialVerify(scene, E, V, *r.cd, it->second, acx, acy,
                                          r.x, r.y, r.angle, r.scale,
                                          inst->radial_drop_margin, inst->radial_core_r,
                                          inst->radial_out_r0, inst->radial_out_r1,
                                          inst->radial_snap_ncc, inst->radial_snap_rad,
                                          inst->radial_orient_gate))
                            continue;
                    }
                }
                passed.push_back(keep[size_t(i)]);
            }
            if (inst->verify_rescore)
                std::sort(passed.begin(), passed.end(),
                          [&](int a, int b) { return results[size_t(a)].score > results[size_t(b)].score; });
            keep.swap(passed);
            return int32_t(keep.size());
        };

        int32_t n_out = n;
        if (verify_first)
        {
            const int32_t v = run_verify(n);
            if (v < 0)
                return v;
            n_out = v;
        }

        // Opt-in ICP SE(2) pose refinement (refine mode 2), applied only to
        // the matches that are actually returned, after NMS. Runs in the
        // template frame; the score is untouched, and the scale only when
        // shm_set_icp_scale is on (similarity ICP: the reported scale becomes
        // grid scale x fitted correction). Sequential on purpose: shm_find()
        // is called concurrently from LabVIEW workers, so the refinement must
        // stay per-call local. Rejections fall back to the un-refined
        // (parabolic) result (dangle stays 0). In pipeline mode 1 only the
        // verify survivors are refined, seeded from their (possibly snapped)
        // verified pose.
        if (inst->det.refineMode() == 2)
        {
            PROF(t_icp, api_icp);
            line2Dup::IcpParams ip; // defaults; only the cap is user-tunable
            ip.max_corr_dist = inst->max_deformation;
            ip.use_float_points = inst->icp_float_points;
            ip.use_scale = inst->icp_scale;
            ip.corr_mode = inst->icp_corr;
            const int32_t n_icp = verify_first ? n_out : n;
            for (int32_t i = 0; i < n_icp; ++i)
            {
                if (timed_out())
                    break; // budget spent: remaining candidates keep their pre-ICP pose
                Result &r = results[size_t(keep[size_t(i)])];
                if (!r.tp0 || !r.ti)
                    continue;
                line2Dup::Match &m = matches[r.match_idx];
                // ICP works in absolute scene coords: seed with the current
                // result pose (parabolic in mode 0, verified/snapped pose in
                // mode 1), write the refined absolute pose back as offsets
                // from the integer peak.
                float dX, dY;
                if (verify_first)
                {
                    dX = static_cast<float>(r.x + r.tp0->tl_x - r.ti->anchor_x);
                    dY = static_cast<float>(r.y + r.tp0->tl_y - r.ti->anchor_y);
                }
                else
                {
                    dX = static_cast<float>(m.x) + m.dx;
                    dY = static_cast<float>(m.y) + m.dy;
                }
                float dA = 0.f;
                float dS = 1.f;
                if (inst->icp_scale)
                {
                    // Scale about the REPORTED anchor (template frame =
                    // padded coords - crop origin): the anchor's scene
                    // position stays X + anchor at any fitted scale, so the
                    // pose conversion below is exact unchanged.
                    ip.anchor_x = static_cast<float>(r.ti->anchor_x) - float(r.tp0->tl_x);
                    ip.anchor_y = static_cast<float>(r.ti->anchor_y) - float(r.tp0->tl_y);
                }
                PROF_COUNT(cnt_icp);
                if (line2Dup::icpSe2Refine(scene, *r.tp0, dX, dY, dA, ip, &dS))
                {
                    m.dx = dX - static_cast<float>(m.x);
                    m.dy = dY - static_cast<float>(m.y);
                    m.dangle = dA;
                    r.x = double(m.x) + double(m.dx) - r.tp0->tl_x + r.ti->anchor_x;
                    r.y = double(m.y) + double(m.dy) - r.tp0->tl_y + r.ti->anchor_y;
                    r.angle = wrap_angle_deg(double(r.ti->angle) + double(m.dangle));
                    if (inst->icp_scale)
                        r.scale = double(r.ti->scale) * double(dS);
                }
            }
        }

        if (!verify_first && any_verify)
        {
            const int32_t v = run_verify(n);
            if (v < 0)
                return v;
            n_out = v;
        }

        for (int32_t i = 0; i < n_out; ++i)
        {
            const Result &r = results[size_t(keep[size_t(i)])];
            xs[i] = r.x - occl_pad + roi_ox; // back to the caller's coordinates
            ys[i] = r.y - occl_pad + roi_oy;
            angles[i] = r.angle;
            scales[i] = r.scale;
            // Occlusion renormalization can push the raw score above 100
            // (fewer missing features than the budget allows); the API score
            // stays in [0,100]. With occlusion off this min() is a no-op.
            scores[i] = std::min(100.0, r.score);
        }
        *out_count = n_out;
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_find: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_find: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_find: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

// Resolve the trained template a reported pose came from: nearest trained angle
// (circular), ties broken by nearest scale. shm_find reports angle = ti.angle +
// dangle (dangle ~ 0, small after ICP) and scale = ti.scale, so the nearest
// template is the right one; a pose far from every template is a caller error.
// `who` prefixes the error message with the calling API name. Shared by
// shm_score_visualization and shm_get_coverages.
static int resolve_pose_template(Instance *inst, const char *class_id,
                                 double angle, double scale, const char *who,
                                 const TemplateInfo **out_ti,
                                 const std::vector<line2Dup::Template> **out_tp)
{
    auto cd = inst->classes.find(class_id);
    if (cd == inst->classes.end())
    {
        set_error(std::string(who) + ": unknown class '" + class_id + "'");
        return SHM_ERR_INVALID_ARG;
    }
    const ClassData &cls = cd->second;
    if (cls.infos.empty())
    {
        set_error(std::string(who) + ": class has no templates");
        return SHM_ERR_NOT_TRAINED;
    }
    int best = -1;
    double best_da = 1e300, best_ds = 1e300;
    for (size_t i = 0; i < cls.infos.size(); ++i)
    {
        double da = std::fabs(wrap_angle_deg(angle - cls.infos[i].angle));
        if (da > 180.0)
            da = 360.0 - da;
        const double ds = std::fabs(scale - cls.infos[i].scale);
        if (da < best_da || (da == best_da && ds < best_ds))
        {
            best_da = da;
            best_ds = ds;
            best = static_cast<int>(i);
        }
    }
    if (best < 0 || best_da > 10.0 || best_ds > 0.25 * std::max(1.0, std::fabs(scale)))
    {
        set_error(std::string(who) + ": pose matches no trained template of this class");
        return SHM_ERR_INVALID_ARG;
    }
    const std::vector<line2Dup::Template> &tp = inst->det.getTemplates(class_id, best);
    if (tp.empty() || tp[0].features.empty())
    {
        set_error(std::string(who) + ": template has no level-0 features");
        return SHM_ERR_NOT_TRAINED;
    }
    *out_ti = &cls.infos[size_t(best)];
    *out_tp = &tp;
    return SHM_OK;
}

// Pad the scene exactly like shm_find so the quantized orientation map is
// pixel-aligned with the one the scorer used, then quantize it (CV_8U, one
// orientation bit per pixel, 0 = no edge). The modality carries the gradient
// thresholds shm_find used (incl. shm_set_auto_contrast's estimates).
//
// C4190 suppression: this helper is `static` (internal linkage - no C caller
// can exist), but it sits inside the file-wide extern "C" block, so MSVC warns
// that it returns cv::Mat "with C linkage". The warning is spurious here.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4190)
#endif
static cv::Mat quantize_scene(Instance *inst, const cv::Mat &img, int width, int height)
{
    cv::Mat scene = img;
    const int align = inst->pyramid_depth >= 3 ? 64 : 16;
    const int W2 = (width + align - 1) & ~(align - 1);
    const int H2 = (height + align - 1) & ~(align - 1);
    if (W2 != width || H2 != height || !img.isContinuous())
    {
        // Fresh Mat, not `scene = cv::Mat::zeros(...)`: the MatExpr
        // assignment reuses scene's buffer when size/type match, which
        // for a non-continuous view of the caller's image would zero the
        // caller's memory in place (see the identical note in shm_find).
        cv::Mat padded = cv::Mat::zeros(H2, W2, CV_8UC1);
        img.copyTo(padded(cv::Rect(0, 0, width, height)));
        scene = padded;
    }
    cv::Ptr<line2Dup::ColorGradientPyramid> qp = inst->det.getModalities()->process(scene);
    cv::Mat quantized;
    qp->quantize(quantized);
    return quantized;
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// Per-feature credit of the level-0 template at one pose, against a scene
// quantized by quantize_scene(). The scorer's per-feature response
// (SIMILARITY_LUT, applied to the spread orientation map) is 4 when the
// feature's own orientation is present, 3 when only an ADJACENT one is
// (orientations are quantized to 8 bins, so a bin either side still earns
// most of the credit), and 0 when no usable edge is there. So
// score = (4*matched + 3*partial) / (4*total) * 100 exactly.
// Verified: this reproduces shm_find's score to the last integer for every
// pose on the acceptance scene.
//
// Level-0 geometry. match() scores feature f against scene pixel
// (m.x + f.x - off, m.y + f.y - off) with off = T/2 + (T%2-1) and
// T = T_at_level[0] = 4 (setPyramidDepth). shm_find reports
// x = m.x + m.dx - tl_x + anchor_x, so the integer-plus-refined match
// position is m.x + m.dx = x + tl_x - anchor_x.
static void count_features_at_pose(const line2Dup::Template &tp0, const TemplateInfo &ti,
                                   double x, double y, const cv::Mat &quantized,
                                   int32_t max_unmatched,
                                   int32_t &matched, int32_t &partial, int32_t &total,
                                   double *out_unmatched_x, double *out_unmatched_y,
                                   int32_t &written)
{
    const int T = 4;
    const int off = T / 2 + (T % 2 - 1);
    const long long bx = std::llround(x + double(tp0.tl_x) - double(ti.anchor_x)) - off;
    const long long by = std::llround(y + double(tp0.tl_y) - double(ti.anchor_y)) - off;

    matched = 0;
    partial = 0;
    total = 0;
    written = 0;
    for (const line2Dup::Feature &f : tp0.features)
    {
        ++total;
        const long long sx = bx + f.x;
        const long long sy = by + f.y;
        const int bit_exact = 1 << f.label;
        const int bit_adj = (1 << ((f.label + 1) & 7)) | (1 << ((f.label + 7) & 7));

        // The scorer OR-s the quantized orientations over the T x T block that
        // STARTS at the feature pixel (spread()) and reads one bit out of it.
        // A feature outside the image can never match, which is also what the
        // scorer does (it skips it, but it still counts in the denominator).
        bool exact = false, adj = false;
        for (long long r = sy; r < sy + T && !exact; ++r)
        {
            if (r < 0 || r >= quantized.rows)
                continue;
            const uchar *qr = quantized.ptr<uchar>(static_cast<int>(r));
            for (long long c = sx; c < sx + T; ++c)
            {
                if (c < 0 || c >= quantized.cols)
                    continue;
                const int v = qr[c];
                if (!v)
                    continue;
                if (v & bit_exact)
                {
                    exact = true;
                    break;
                }
                if (v & bit_adj)
                    adj = true;
            }
        }

        if (exact)
        {
            ++matched;
            continue;
        }
        if (adj)
        {
            ++partial;
            continue; // present but rotated: costs score, but it is not missing
        }

        // No usable edge here: this model contour is missing from the scene.
        // That is the occlusion / defect signal, so it gets a coordinate.
        if (written < max_unmatched)
        {
            out_unmatched_x[written] = double(sx);
            out_unmatched_y[written] = double(sy);
            ++written;
        }
    }
}

SHM_EXPORT int SHM_CALL shm_score_visualization(ShmHandle handle,
                                                const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                                const char *class_id,
                                                double x, double y, double angle, double scale,
                                                int32_t max_unmatched,
                                                int32_t *out_matched, int32_t *out_partial,
                                                int32_t *out_total,
                                                double *out_unmatched_x, double *out_unmatched_y,
                                                int32_t *out_unmatched_count)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_score_visualization: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!gray || width <= 0 || height <= 0 || !class_id || !class_id[0] ||
            !out_matched || !out_total || !out_unmatched_count ||
            (max_unmatched > 0 && (!out_unmatched_x || !out_unmatched_y)))
        {
            set_error("shm_score_visualization: null buffer or bad argument");
            return SHM_ERR_INVALID_ARG;
        }
        if (max_unmatched < 0)
            max_unmatched = 0;
        *out_matched = 0;
        *out_total = 0;
        *out_unmatched_count = 0;

        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx); // read-only, like shm_find

        const TemplateInfo *ti = nullptr;
        const std::vector<line2Dup::Template> *tp = nullptr;
        const int rc = resolve_pose_template(inst, class_id, angle, scale,
                                             "shm_score_visualization", &ti, &tp);
        if (rc != SHM_OK)
            return rc;

        cv::Mat img = wrap(gray, width, height, step);
        cv::Mat quantized = quantize_scene(inst, img, width, height);

        int32_t matched, partial, total, written;
        count_features_at_pose((*tp)[0], *ti, x, y, quantized, max_unmatched,
                               matched, partial, total,
                               out_unmatched_x, out_unmatched_y, written);

        *out_matched = matched;
        if (out_partial)
            *out_partial = partial;
        *out_total = total;
        *out_unmatched_count = written;
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_score_visualization: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_score_visualization: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_score_visualization: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_get_coverages(ShmHandle handle,
                                          const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                          const char *class_id,
                                          int32_t count,
                                          const double *xs, const double *ys,
                                          const double *angles, const double *scales,
                                          double *out_coverage, int32_t *out_matched,
                                          int32_t *out_partial, int32_t *out_total)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_get_coverages: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!gray || width <= 0 || height <= 0 || !class_id || !class_id[0] || count < 0 ||
            (count > 0 && (!xs || !ys || !angles || !scales)))
        {
            set_error("shm_get_coverages: null buffer or bad argument");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx); // read-only, like shm_find

        // Quantize once for the whole batch (this is what makes the batch call
        // cheaper than calling shm_score_visualization per pose).
        cv::Mat img = wrap(gray, width, height, step);
        cv::Mat quantized = quantize_scene(inst, img, width, height);

        for (int32_t i = 0; i < count; ++i)
        {
            const TemplateInfo *ti = nullptr;
            const std::vector<line2Dup::Template> *tp = nullptr;
            const int rc = resolve_pose_template(inst, class_id, angles[i], scales[i],
                                                 "shm_get_coverages", &ti, &tp);
            if (rc != SHM_OK)
            {
                set_error(std::string(shm_last_error()) + " (pose " + std::to_string(i) + ")");
                return rc; // all-or-nothing: outputs are undefined after a failure
            }
            int32_t matched, partial, total, written;
            count_features_at_pose((*tp)[0], *ti, xs[i], ys[i], quantized, 0,
                                   matched, partial, total, nullptr, nullptr, written);
            const double cov = total > 0 ? 100.0 * double(matched + partial) / double(total) : 0.0;
            if (out_coverage)
                out_coverage[i] = cov;
            if (out_matched)
                out_matched[i] = matched;
            if (out_partial)
                out_partial[i] = partial;
            if (out_total)
                out_total[i] = total;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_get_coverages: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_get_coverages: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_get_coverages: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_measure_null_score(ShmHandle handle,
                                               const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                               const char *class_id,
                                               int32_t step_px, double angle_step_deg,
                                               double *out_mean, double *out_p99, double *out_max,
                                               int32_t *out_poses)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_measure_null_score: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!gray || width <= 0 || height <= 0 || !class_id || !class_id[0] ||
            step_px < 1 || !out_mean || !out_p99 || !out_max)
        {
            set_error("shm_measure_null_score: null buffer or bad argument");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx); // read-only, like shm_find

        auto cd = inst->classes.find(class_id);
        if (cd == inst->classes.end() || cd->second.infos.empty())
        {
            set_error("shm_measure_null_score: class has no templates");
            return SHM_ERR_NOT_TRAINED;
        }
        const ClassData &cls = cd->second;
        const int step_l = std::max(4, step_px); // level-0 lattice: finer adds no information

        cv::Mat img = wrap(gray, width, height, step);
        cv::Mat quantized = quantize_scene(inst, img, width, height);

        // Enumerate the search space the coarse pass would explore: every
        // trained variant at every lattice position. Angle thinning is greedy
        // in training order (make_angles is monotone), deterministic.
        std::vector<double> scores;
        double last_kept = -1e30;
        for (size_t vi = 0; vi < cls.infos.size(); ++vi)
        {
            const TemplateInfo &ti = cls.infos[vi];
            if (angle_step_deg > 0.0)
            {
                if (double(ti.angle) - last_kept < angle_step_deg)
                    continue;
                last_kept = double(ti.angle);
            }
            const std::vector<line2Dup::Template> &tp =
                inst->det.getTemplates(class_id, int(vi));
            if (tp.empty() || tp[0].features.empty())
                continue;
            for (int y = 0; y < height; y += step_l)
                for (int x = 0; x < width; x += step_l)
                {
                    int32_t matched, partial, total, written;
                    count_features_at_pose(tp[0], ti, double(x), double(y), quantized, 0,
                                           matched, partial, total, nullptr, nullptr, written);
                    scores.push_back(total > 0
                                         ? (4.0 * matched + 3.0 * partial) * 100.0 / (4.0 * total)
                                         : 0.0);
                }
        }
        if (scores.empty())
        {
            set_error("shm_measure_null_score: no trained variant was scored");
            return SHM_ERR_NOT_TRAINED;
        }
        double sum = 0.0, mx = 0.0;
        for (double s : scores)
        {
            sum += s;
            if (s > mx) mx = s;
        }
        std::sort(scores.begin(), scores.end());
        size_t i99 = (size_t)std::ceil(0.99 * double(scores.size())) - 1; // exact p99
        if (i99 >= scores.size())
            i99 = scores.size() - 1;
        *out_mean = sum / double(scores.size());
        *out_p99 = scores[i99];
        *out_max = mx;
        if (out_poses)
            *out_poses = int32_t(scores.size());
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_measure_null_score: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_measure_null_score: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_measure_null_score: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT int SHM_CALL shm_measure_clutter(ShmHandle handle,
                                            const uint8_t *gray, int32_t width, int32_t height, int32_t step,
                                            const char *class_id,
                                            int32_t count,
                                            const double *xs, const double *ys,
                                            const double *angles, const double *scales,
                                            int32_t radius_px,
                                            double *out_clutter, double *out_contrast,
                                            int32_t *out_edge_px, int32_t *out_total)
{
    try
    {
        auto sp = lookup(handle);
        if (!sp)
        {
            set_error("shm_measure_clutter: invalid handle");
            return SHM_ERR_INVALID_HANDLE;
        }
        if (!gray || width <= 0 || height <= 0 || !class_id || !class_id[0] || count < 0 ||
            (count > 0 && (!xs || !ys || !angles || !scales)))
        {
            set_error("shm_measure_clutter: null buffer or bad argument");
            return SHM_ERR_INVALID_ARG;
        }
        Instance *inst = sp.get();
        std::shared_lock<std::shared_mutex> lk(inst->mtx); // read-only, like shm_find

        cv::Mat img = wrap(gray, width, height, step);
        cv::Mat quantized = quantize_scene(inst, img, width, height);

        const int T = 4;
        const int off = T / 2 + (T % 2 - 1); // scorer's block offset (see count_features_at_pose)
        const int R = radius_px > 0 ? std::min(radius_px, 32) : 10; // footprint dilation + "nearby" radius

        for (int32_t i = 0; i < count; ++i)
        {
            const TemplateInfo *ti = nullptr;
            const std::vector<line2Dup::Template> *tp = nullptr;
            const int rc = resolve_pose_template(inst, class_id, angles[i], scales[i],
                                                 "shm_measure_clutter", &ti, &tp);
            if (rc != SHM_OK)
            {
                set_error(std::string(shm_last_error()) + " (pose " + std::to_string(i) + ")");
                return rc; // all-or-nothing, like shm_get_coverages
            }
            const line2Dup::Template &tp0 = (*tp)[0];
            const long long bx = std::llround(xs[i] + double(tp0.tl_x) - double(ti->anchor_x)) - off;
            const long long by = std::llround(ys[i] + double(tp0.tl_y) - double(ti->anchor_y)) - off;

            // Dilated-footprint bbox.
            long long x0 = INT64_MAX, x1 = INT64_MIN, y0 = INT64_MAX, y1 = INT64_MIN;
            for (const line2Dup::Feature &f : tp0.features)
            {
                const long long sx = bx + f.x, sy = by + f.y;
                if (sx - R < x0) x0 = sx - R;
                if (sx + R > x1) x1 = sx + R;
                if (sy - R < y0) y0 = sy - R;
                if (sy + R > y1) y1 = sy + R;
            }
            const int cx0 = int(std::max(0LL, x0)), cx1 = int(std::min((long long)width - 1, x1));
            const int cy0 = int(std::max(0LL, y0)), cy1 = int(std::min((long long)height - 1, y1));
            const int bw = cx1 - cx0 + 1, bh = cy1 - cy0 + 1;
            const int32_t nfeat = int32_t(tp0.features.size());

            long long clutter = 0;
            double contrast = 0.0;
            if (bw > 0 && bh > 0)
            {
                // Per-pixel allowed orientation bits: union over model features
                // within R of the pixel of {label-1, label, label+1} (the same
                // +/-1 bin tolerance the scorer grants).
                std::vector<uint8_t> allowed(size_t(bw) * size_t(bh), 0);
                for (const line2Dup::Feature &f : tp0.features)
                {
                    const int bits = (1 << f.label) | (1 << ((f.label + 1) & 7)) | (1 << ((f.label + 7) & 7));
                    const long long sx = bx + f.x, sy = by + f.y;
                    const int r0 = int(std::max((long long)cy0, sy - R)) - cy0;
                    const int r1 = int(std::min((long long)cy1, sy + R)) - cy0;
                    const int c0 = int(std::max((long long)cx0, sx - R)) - cx0;
                    const int c1 = int(std::min((long long)cx1, sx + R)) - cx0;
                    for (int r = r0; r <= r1; ++r)
                        for (int c = c0; c <= c1; ++c)
                            allowed[size_t(r) * bw + c] |= uint8_t(bits);
                }
                // Scan: unexplained edge pixels + local gradient-magnitude p99.
                std::vector<long long> hist(1444, 0); // |grad| <= sqrt(2)*1020 < 1443
                long long npix = 0;
                for (int r = cy0; r <= cy1; ++r)
                {
                    const uchar *qrow = quantized.ptr<uchar>(r);
                    const bool sobel_ok = (r >= 1 && r <= height - 2);
                    const uchar *up = sobel_ok ? img.ptr<uchar>(r - 1) : nullptr;
                    const uchar *md = sobel_ok ? img.ptr<uchar>(r) : nullptr;
                    const uchar *dn = sobel_ok ? img.ptr<uchar>(r + 1) : nullptr;
                    for (int c = cx0; c <= cx1; ++c)
                    {
                        const uchar b = qrow[c];
                        if (b && !(b & allowed[size_t(r - cy0) * bw + (c - cx0)]))
                            ++clutter;
                        if (sobel_ok && c >= 1 && c <= width - 2)
                        {
                            const int gx = up[c + 1] + 2 * md[c + 1] + dn[c + 1]
                                           - up[c - 1] - 2 * md[c - 1] - dn[c - 1];
                            const int gy = dn[c - 1] + 2 * dn[c] + dn[c + 1]
                                           - up[c - 1] - 2 * up[c] - up[c + 1];
                            const int mag = int(std::lround(std::sqrt(double(gx) * gx + double(gy) * gy)));
                            ++hist[size_t(mag)];
                            ++npix;
                        }
                    }
                }
                if (npix > 0)
                {
                    const long long want = (npix * 99 + 99) / 100; // ceil(0.99 * npix)
                    long long cum = 0;
                    while (contrast < 1443.0 && (cum += hist[size_t(contrast)]) < want)
                        ++contrast;
                }
            }
            const double cp = nfeat > 0 ? 100.0 * double(clutter) / double(nfeat) : 0.0;
            if (out_clutter)
                out_clutter[i] = cp;
            if (out_contrast)
                out_contrast[i] = contrast;
            if (out_edge_px)
                out_edge_px[i] = int32_t(std::min<long long>(clutter, INT32_MAX));
            if (out_total)
                out_total[i] = nfeat;
        }
        return SHM_OK;
    }
    catch (const cv::Exception &e)
    {
        set_error(std::string("shm_measure_clutter: OpenCV: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (const std::exception &e)
    {
        set_error(std::string("shm_measure_clutter: ") + e.what());
        return SHM_ERR_INTERNAL;
    }
    catch (...)
    {
        set_error("shm_measure_clutter: unknown error");
        return SHM_ERR_INTERNAL;
    }
}

SHM_EXPORT const char *SHM_CALL shm_last_error(void)
{
    return g_last_error.c_str();
}

SHM_EXPORT int SHM_CALL shm_set_num_threads(int32_t n)
{
    line2Dup::setParallelism(n <= 0 ? 4 : n);
    return SHM_OK;
}

#ifdef SHM_PROFILE
/* Phase-profile dump (shm_prof diagnostic build only; absent from shm.dll).
 * Prints accumulated wall time per instrumented phase, averaged per find(). */
SHM_EXPORT void SHM_CALL shm_profile_reset(void)
{
    using namespace shmprof;
    pyrdown.clear(); grad.clear(); quant.clear(); lm.clear();
    l0_grad.clear(); l0_quant.clear(); l0_lm.clear();
    coarse.clear(); coarse_sim.clear(); coarse_scan.clear();
    cap.clear(); gcap.clear(); inter.clear(); l0build.clear(); l0ref.clear(); sortfin.clear();
    match_total.clear(); finds.clear();
    cnt_coarse_hits.clear(); cnt_l0_cands.clear();
    api_match.clear(); api_nms.clear(); api_icp.clear(); api_verify.clear(); api_total.clear();
    cnt_icp.clear(); cnt_verify.clear();
    icp_setup.clear(); icp_corr.clear();
    icp_win.clear(); icp_sincos.clear();
    cnt_icp_vec.clear(); cnt_icp_scalar.clear();
    cnt_icp_iters.clear(); cnt_icp_feat.clear();
    v_warp.clear(); v_ncc.clear(); v_shape.clear(); v_drop.clear(); v_orient.clear(); v_snap.clear(); v_pairs.clear(); v_pol.clear();
}

SHM_EXPORT void SHM_CALL shm_profile_dump(void)
{
    using namespace shmprof;
    const double f = (double)(finds.get() ? finds.get() : 1);
    const double us = 1e-3; // ns -> us
    printf("\n=== shm phase profile (%lld finds) ===\n", finds.get());
    printf("shm_find total          %8.2f us\n", api_total.get() * us / f);
    printf("  det.match total       %8.2f us\n", api_match.get() * us / f);
    printf("    pyrdown (levels)    %8.2f us\n", pyrdown.get() * us / f);
    printf("    gradient (levels)   %8.2f us\n", grad.get() * us / f);
    printf("    quantize (levels)   %8.2f us\n", quant.get() * us / f);
    printf("    lin-mem (levels)    %8.2f us\n", lm.get() * us / f);
    printf("    phase1 coarse       %8.2f us   [sim %7.2f scan %7.2f]\n",
           coarse.get() * us / f, coarse_sim.get() * us / f, coarse_scan.get() * us / f);
    printf("    cap K               %8.2f us\n", cap.get() * us / f);
    printf("    global budget K     %8.2f us\n", gcap.get() * us / f);
    printf("    phase2 inter-ref    %8.2f us\n", inter.get() * us / f);
    printf("    phase3 l0 build     %8.2f us   [grad %7.2f quant %7.2f lm %7.2f]\n",
           l0build.get() * us / f, l0_grad.get() * us / f, l0_quant.get() * us / f, l0_lm.get() * us / f);
    printf("    phase4 l0 refine    %8.2f us\n", l0ref.get() * us / f);
    printf("    final sort/unique   %8.2f us\n", sortfin.get() * us / f);
    printf("  nms + result build    %8.2f us\n", api_nms.get() * us / f);
    printf("  icp refine            %8.2f us   [setup %6.2f corr %8.2f sincos %7.2f]\n",
           api_icp.get() * us / f, icp_setup.get() * us / f, icp_corr.get() * us / f,
           icp_sincos.get() * us / f);
    printf("  verify (ncc/shape/rad)%8.2f us\n", api_verify.get() * us / f);
    printf("    warp %6.2f ncc %6.2f shape %6.2f drop %6.2f orient %6.2f snap %6.2f pol %6.2f\n",
           v_warp.get() * us / f, v_ncc.get() * us / f, v_shape.get() * us / f,
           v_drop.get() * us / f, v_orient.get() * us / f, v_snap.get() * us / f,
           v_pol.get() * us / f);
    printf("counts/find: coarse-hits %.1f  l0-cands %.1f  icp %.1f  verify %.1f  icp-iters %.1f  icp-feats %.1f  vec %.1f scalar %.1f\n",
           cnt_coarse_hits.get() / f, cnt_l0_cands.get() / f,
           cnt_icp.get() / f, cnt_verify.get() / f, cnt_icp_iters.get() / f,
           cnt_icp_feat.get() / f, cnt_icp_vec.get() / f, cnt_icp_scalar.get() / f);
    fflush(stdout);
}
#endif

} // extern "C"
