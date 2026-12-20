/*
 * icp_refine.cpp — point-to-line ICP SE(2)/similarity pose refinement for shm.dll.
 *
 * Refines a final match to continuous pose (X, Y, dtheta) in the template
 * frame: template points are rotated by dtheta around the template centre
 * and translated to (X, Y), then matched against image gradients with a
 * point-to-line error and a Gauss-Newton solve. Scale is not refined unless
 * IcpParams::use_scale (opt-in), which adds a 4th DOF: an isotropic scale
 * correction s about the caller's anchor (similarity transform); at s = 1
 * the model is exactly the SE(2) model.
 *
 * Angle convention: th is the CCW-on-screen angle in the cv::
 * getRotationMatrix2D(center, +deg, 1) convention — the same one used to
 * produce the rotated training variants (shapeInfo_producer::transform).
 * Model point: q = S(th)*(p - c) + (X + c, Y + c) with
 * S(th) = [[cos th, sin th], [-sin th, cos th]]. An image rotated by S(th)
 * has its gradient orientations shifted by -th, so the model gradient for
 * template feature angle phi is phi' = phi - th. The returned dangle is
 * therefore the CCW correction to add directly to the template's nominal
 * angle.
 *
 * Cost: correspondences score a 5x5 window per feature with the scene
 * gradient computed INLINE (same 3x3 Sobel kernel as cv::Sobel, evaluated
 * on demand — no full-image gradient raster), using the atan2-free form
 * mag*cos^2(dpsi) = dot^2/mag with dot = g . (cos phi', sin phi'). One call
 * touches at most max_iters * n * 25 pixels, i.e. well under a millisecond
 * for a ~128-feature template.
 *
 * Acceptance additionally requires a converged residual: the mean
 * point-to-line residual of the final correspondence pass must be small and
 * most correspondences must be inliers (|e| <= kInlierPx). Without this,
 * ICP "converges" on pure-noise or textureless regions — random gradient
 * pixels give bounded, finite, plentiful correspondences but meaningless
 * corrections. The residual guard is what makes the caller fall back to the
 * parabolic result there.
 *
 * Deterministic by construction: fixed iteration order, fixed tie-breaks
 * (first pixel in row-major order wins). No shared mutable state.
 */

#include "icp_refine.h"
#include "shm_prof.h" // no-op unless SHM_PROFILE is defined

#include <cmath>
#include <vector>
#include <algorithm>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace line2Dup
{

namespace
{

const double kPi = 3.14159265358979323846;

inline double deg2rad(double d) { return d * (kPi / 180.0); }
inline double rad2deg(double r) { return r * (180.0 / kPi); }

inline bool isFinite(double v) { return std::isfinite(v); }

#ifdef __AVX2__
/**
 * AVX2 correspondence-window search: identical result to the scalar loop,
 * scoring 4 window pixels per vector step. Bit-identical by construction:
 * the Sobel values are the same exact integers (int16 lanes, |v| <= 1020),
 * the dot/mag2/score expressions use the same separate mul/add/sqrt/div
 * (IEEE-exact vector sqrt/div; /fp:precise forbids FMA contraction), and
 * the winner is the first lane holding the vector max (tzcnt over an
 * equality mask) combined with a strict > against the running best, which
 * reproduces the scalar row-major first-pixel-wins tie-break exactly.
 * Returns false when the window is too close to the scene's left/right
 * border for the 8-byte loads or rad is huge; the caller then runs the
 * scalar loop for that window (rare).
 */
inline bool icpWindowBestAvx2(const cv::Mat &scene, int qi, int qj, int rad,
                              double qx, double qy, double maxDist2,
                              double cs, double sn, double minMag2, double cos2Max,
                              int xmax, int ymax, double &bestScore, int &bx, int &by)
{
    const int nvec = (2 * rad + 1 + 3) / 4; // 4-lane slots covering di in [-rad, rad]
    if (qi - rad - 1 < 0 || qi + rad + 8 >= scene.cols || nvec > 8)
        return false;
    // Per-slot constants (independent of the row): ddx^2 and the x-bounds mask.
    // Invalid lanes get ddx2 = +inf and drop out of every gate.
    __m256d ddx2_v[8], sxok_v[8];
    int slot_lane[8][4];
    for (int s = 0; s < nvec; ++s)
    {
        const int x0 = qi - rad + 4 * s;
        alignas(32) double ddx2[4], sxok[4];
        for (int k = 0; k < 4; ++k)
        {
            const int sx = x0 + k;
            const bool in = (sx >= 1) && (sx <= xmax) && (sx <= qi + rad);
            const double ddx = double(sx) - qx;
            ddx2[k] = in ? ddx * ddx : INFINITY;
            sxok[k] = in ? 1.0 : 0.0;
            slot_lane[s][k] = sx;
        }
        ddx2_v[s] = _mm256_load_pd(ddx2);
        sxok_v[s] = _mm256_cmp_pd(_mm256_load_pd(sxok), _mm256_setzero_pd(), _CMP_GT_OQ);
    }
    const __m256d cs_v = _mm256_set1_pd(cs);
    const __m256d sn_v = _mm256_set1_pd(sn);
    const __m256d minmag2_v = _mm256_set1_pd(minMag2);
    const __m256d cos2_v = _mm256_set1_pd(cos2Max);
    const __m256d zero_v = _mm256_setzero_pd();
    const __m256d neg1_v = _mm256_set1_pd(-1.0);
    const __m256d maxd2_v = _mm256_set1_pd(maxDist2);
    for (int dj = -rad; dj <= rad; ++dj)
    {
        const int sy = qj + dj;
        if (sy < 1 || sy > ymax) continue;
        const uchar *up = scene.ptr<uchar>(sy - 1);
        const uchar *md = scene.ptr<uchar>(sy);
        const uchar *dn = scene.ptr<uchar>(sy + 1);
        const __m256d ddy2_v = _mm256_set1_pd((sy - qy) * (sy - qy));
        for (int s = 0; s < nvec; ++s)
        {
            const int x0 = qi - rad + 4 * s;
            __m256d ok = _mm256_and_pd(sxok_v[s], _mm256_cmp_pd(
                _mm256_add_pd(ddx2_v[s], ddy2_v), maxd2_v, _CMP_LE_OQ));
            const __m256i up_l = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(up + x0 - 1)));
            const __m256i up_c = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(up + x0)));
            const __m256i up_r = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(up + x0 + 1)));
            const __m256i md_l = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(md + x0 - 1)));
            const __m256i md_r = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(md + x0 + 1)));
            const __m256i dn_l = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dn + x0 - 1)));
            const __m256i dn_c = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dn + x0)));
            const __m256i dn_r = _mm256_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(dn + x0 + 1)));
            const __m256i gx16 = _mm256_sub_epi16(
                _mm256_add_epi16(_mm256_add_epi16(up_r, _mm256_slli_epi16(md_r, 1)), dn_r),
                _mm256_add_epi16(_mm256_add_epi16(up_l, _mm256_slli_epi16(md_l, 1)), dn_l));
            const __m256i gy16 = _mm256_sub_epi16(
                _mm256_add_epi16(_mm256_add_epi16(dn_l, _mm256_slli_epi16(dn_c, 1)), dn_r),
                _mm256_add_epi16(_mm256_add_epi16(up_l, _mm256_slli_epi16(up_c, 1)), up_r));
            const __m256d gxd = _mm256_cvtepi32_pd(_mm256_castsi256_si128(
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(gx16))));
            const __m256d gyd = _mm256_cvtepi32_pd(_mm256_castsi256_si128(
                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(gy16))));
            const __m256d dot = _mm256_add_pd(_mm256_mul_pd(gxd, cs_v), _mm256_mul_pd(gyd, sn_v));
            const __m256d mag2 = _mm256_add_pd(_mm256_mul_pd(gxd, gxd), _mm256_mul_pd(gyd, gyd));
            const __m256d dot2 = _mm256_mul_pd(dot, dot);
            ok = _mm256_and_pd(ok, _mm256_and_pd(
                _mm256_and_pd(_mm256_cmp_pd(dot, zero_v, _CMP_GT_OQ),
                              _mm256_cmp_pd(mag2, minmag2_v, _CMP_GE_OQ)),
                _mm256_cmp_pd(dot2, _mm256_mul_pd(cos2_v, mag2), _CMP_GE_OQ)));
            const __m256d score = _mm256_blendv_pd(
                neg1_v, _mm256_div_pd(dot2, _mm256_sqrt_pd(mag2)), ok);
            // Vector max, then the FIRST lane equal to it (first-pixel-wins).
            __m256d t = _mm256_max_pd(score, _mm256_permute4x64_pd(score, 0x4E));
            t = _mm256_max_pd(t, _mm256_permute4x64_pd(t, 0xB1));
            const double maxv = _mm_cvtsd_f64(_mm256_castpd256_pd128(t));
            if (maxv > bestScore)
            {
                const unsigned eq =
                    (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(score, t, _CMP_EQ_OQ));
                unsigned long lane;
                _BitScanForward(&lane, eq);
                bestScore = maxv;
                bx = slot_lane[s][lane];
                by = sy;
            }
        }
    }
    return true;
}
#endif // __AVX2__

// Converged-residual acceptance (see file header). Tuned on the stress
// harness: real composites land at mean |e| ~0.2-0.4 px and inlier ratio
// ~0.9; pure noise lands far outside these bounds.
const double kMaxMeanResid = 0.8;    // px
const double kInlierPx = 0.75;       // px
const double kMinInlierRatio = 0.60;

/**
 * Solve a 3x3 system A*x = b by hand-rolled Gaussian elimination with
 * partial pivoting. Returns false if the matrix is (near-)singular.
 * A/b may point at larger buffers (the caller's 4-DOF storage); only the
 * leading 3x3 block / 3-vector is read.
 */
bool solve3x3(const double A[4][4], const double b[4], double x[4])
{
    double M[3][4];
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];
        M[r][3] = b[r];
    }
    for (int col = 0; col < 3; ++col)
    {
        int piv = col;
        for (int r = col + 1; r < 3; ++r)
            if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) piv = r;
        if (std::fabs(M[piv][col]) < 1e-12) return false;
        if (piv != col)
            for (int c = col; c < 4; ++c)
            {
                double t = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = t;
            }
        for (int r = col + 1; r < 3; ++r)
        {
            double f = M[r][col] / M[col][col];
            for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    x[2] = M[2][3] / M[2][2];
    x[1] = (M[1][3] - M[1][2] * x[2]) / M[1][1];
    x[0] = (M[0][3] - M[0][1] * x[1] - M[0][2] * x[2]) / M[0][0];
    return isFinite(x[0]) && isFinite(x[1]) && isFinite(x[2]);
}

/**
 * Solve the 4x4 similarity normal equations A*x = b (same partial-pivoting
 * elimination as solve3x3) with a relative conditioning guard: a pivot far
 * below the largest pivot means the scale column is (near-)collinear with
 * the translation columns — e.g. all features on one straight edge, where a
 * scale about any centre cannot be observed from point-to-line residuals.
 * The Levenberg damping (1e-6) would otherwise let a wild scale through.
 * Returns false on (near-)singularity; the caller then retries the pass with
 * the scale column fixed (pose-only step) or rejects if that fails too.
 */
bool solve4x4(const double A[4][4], const double b[4], double x[4])
{
    double M[4][5];
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c) M[r][c] = A[r][c];
        M[r][4] = b[r];
    }
    double piv[4], pivmax = 0.0;
    for (int col = 0; col < 4; ++col)
    {
        int p = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(M[r][col]) > std::fabs(M[p][col])) p = r;
        if (std::fabs(M[p][col]) < 1e-12) return false;
        if (p != col)
            for (int c = col; c < 5; ++c)
            {
                double t = M[col][c]; M[col][c] = M[p][c]; M[p][c] = t;
            }
        piv[col] = std::fabs(M[col][col]);
        if (piv[col] > pivmax) pivmax = piv[col];
        for (int r = col + 1; r < 4; ++r)
        {
            double f = M[r][col] / M[col][col];
            for (int c = col; c < 5; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int col = 0; col < 4; ++col)
        if (piv[col] < 1e-8 * pivmax) return false;
    x[3] = M[3][4] / M[3][3];
    x[2] = (M[2][4] - M[2][3] * x[3]) / M[2][2];
    x[1] = (M[1][4] - M[1][2] * x[2] - M[1][3] * x[3]) / M[1][1];
    x[0] = (M[0][4] - M[0][1] * x[1] - M[0][2] * x[2] - M[0][3] * x[3]) / M[0][0];
    return isFinite(x[0]) && isFinite(x[1]) && isFinite(x[2]) && isFinite(x[3]);
}

/**
 * 3x3 Sobel gradients at scene pixel (x, y), identical values to
 * cv::Sobel(..., CV_32F, ksize=3) on 8U input (scale 1, delta 0).
 * Caller guarantees 1 <= x <= cols-2, 1 <= y <= rows-2.
 */
inline void sobelAt(const uchar *up, const uchar *mid, const uchar *dn,
                    int x, float &gx, float &gy)
{
    gx = float(up[x + 1] + 2 * mid[x + 1] + dn[x + 1]
               - up[x - 1] - 2 * mid[x - 1] - dn[x - 1]);
    gy = float(dn[x - 1] + 2 * dn[x] + dn[x + 1]
               - up[x - 1] - 2 * up[x] - up[x + 1]);
}

} // namespace

bool icpSe2Refine(const cv::Mat &scene, const Template &tp0,
                  float &dx, float &dy, float &dangle, const IcpParams &p,
                  float *dscale)
{
    if (scene.empty() || scene.type() != CV_8UC1)
        return false;
    if (tp0.features.empty() || tp0.width <= 0 || tp0.height <= 0)
        return false;

    const size_t n = tp0.features.size();

    // Template-frame points and nominal gradient directions (radians).
    // Features are already in cropped-bbox coordinates (cropTemplates
    // subtracted tl at training time), and the caller seeds (dx, dy) with
    // the scene position of that same frame origin, so no further offset:
    // at th = 0 a feature p lands at p + (dx, dy). (Subtracting tl here
    // would double-shift the model points by the crop origin.)
    const double cx = 0.5 * tp0.width;
    const double cy = 0.5 * tp0.height;
    // Template-frame point scratch: reused across calls (values are rebuilt
    // every call; only the heap allocation is avoided). thread_local keeps
    // concurrent shm_find() calls independent.
    thread_local std::vector<double> px, py, phi;
    px.assign(n, 0.0); py.assign(n, 0.0); phi.assign(n, 0.0);
    const bool use_f = p.use_float_points && tp0.feats_f.size() == n;
    { PROF(t_setup, icp_setup);
    for (size_t i = 0; i < n; ++i)
    {
        px[i] = use_f ? static_cast<double>(tp0.feats_f[i].x) : static_cast<double>(tp0.features[i].x);
        py[i] = use_f ? static_cast<double>(tp0.feats_f[i].y) : static_cast<double>(tp0.features[i].y);
        phi[i] = deg2rad(tp0.features[i].theta);
    }
    PROF_ADD(cnt_icp_feat, (long long)n);
    }

    // Initial pose in the template frame: centre at (X0, Y0), zero correction.
    const double X0 = static_cast<double>(dx);
    const double Y0 = static_cast<double>(dy);
    const double th0 = deg2rad(static_cast<double>(dangle));
    double X = X0, Y = Y0, th = th0;

    // Similarity mode (opt-in): scale correction s about the anchor a in the
    // template frame. The anchor is the REPORTED point, so the caller's pose
    // conversion (anchor scene position = X + a) is unchanged at any s.
    // anchor < 0 = template centre (the SE(2) rotation centre).
    const bool use_scale = p.use_scale != 0;
    const double ax = use_scale && p.anchor_x >= 0.f ? double(p.anchor_x) : cx;
    const double ay = use_scale && p.anchor_y >= 0.f ? double(p.anchor_y) : cy;
    const int dof = use_scale ? 4 : 3;
    double sc = 1.0;

    const double maxDist = p.max_corr_dist;
    // Correspondence window half-size: stays 2 (5x5, bit-identical default)
    // unless the caller raised max_deformation above its 3 px default, in
    // which case the window must grow or the cap would never bind.
    const int rad = maxDist > 3.0 ? static_cast<int>(std::ceil(maxDist)) : 2;
    const double minMag2 = double(p.min_grad_mag) * double(p.min_grad_mag);
    const double cos2Max = 0.75; // cos^2(30 deg): |dpsi| <= 30 deg gate
    const bool want_centroid = p.corr_mode != 0; // subpixel target (see header)
    const size_t minCorr = std::max<size_t>(16, static_cast<size_t>(0.3 * n));
    const int xmax = scene.cols - 2, ymax = scene.rows - 2;

    int lastNcorr = 0;       // correspondences in the most recent pass
    double lastMeanE = 1e9;  // mean |point-to-line residual| of that pass
    double lastInlier = 0.0; // fraction of |e| <= kInlierPx in that pass
    double prevMeanE = 1e9;  // previous pass's mean residual (plateau detect)
    for (int iter = 0; iter < p.max_iters; ++iter)
    {
        PROF_COUNT(cnt_icp_iters);
        const double cth = std::cos(th), sth = std::sin(th);

        // Gauss-Newton system for this iteration.
        double A[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        double rhs[4] = {0, 0, 0, 0};
        int ncorr = 0;
        double sumAbsE = 0.0;
        int nInlier = 0;

        PROF(t_corr, icp_corr);
        for (size_t i = 0; i < n; ++i)
        {
            // Model point q_i = s*S(th)*(p_i - a) + (X + ax, Y + ay), with
            // S(th) = [[cos th, sin th], [-sin th, cos th]] (CCW-on-screen,
            // getRotationMatrix2D convention — see file header). Default path
            // (s = 1, a = c) is exactly the SE(2) model, same arithmetic.
            double rx = px[i] - ax, ry = py[i] - ay;
            double ux = cth * rx + sth * ry, uy = -sth * rx + cth * ry;
            double qx = sc * ux + X + ax;
            double qy = sc * uy + Y + ay;

            // Correspondence: (2*rad+1)^2 window around round(q_i),
            // row-major; maximise mag*cos^2(psi - phi'); first pixel wins
            // ties. rad = 2 for the default cap (3 px) so the default search
            // is bit-identical; a larger max_deformation widens the window so
            // the cap actually has candidates to reject. The circular
            // maxDist check below is what bounds the correspondence distance.
            // Image rotated by S(th) shifts gradient angles by -th.
            const double phiI = phi[i] - th;
            double cs, sn;
            { PROF(t_sc, icp_sincos); cs = std::cos(phiI); sn = std::sin(phiI); }
            const int qi = static_cast<int>(std::lround(qx));
            const int qj = static_cast<int>(std::lround(qy));
            double bestScore = -1.0;
            int bx = -1, by = -1;
            double csw = 0.0, csx = 0.0, csy = 0.0; // centroid accumulators (corr_mode 1)
#ifdef __AVX2__
            // The vector path scores the winner only; the centroid mode runs
            // the scalar loop, which accumulates the weighted sums in one pass.
            const bool vec_done = !want_centroid && icpWindowBestAvx2(scene, qi, qj, rad, qx, qy,
                                                                      maxDist * maxDist, cs, sn,
                                                                      minMag2, cos2Max, xmax, ymax,
                                                                      bestScore, bx, by);
            if (vec_done) PROF_COUNT(cnt_icp_vec); else PROF_COUNT(cnt_icp_scalar);
            if (!vec_done)
#endif
            for (int dj = -rad; dj <= rad; ++dj)
            {
                const int sy = qj + dj;
                if (sy < 1 || sy > ymax) continue;
                const uchar *up = scene.ptr<uchar>(sy - 1);
                const uchar *md = scene.ptr<uchar>(sy);
                const uchar *dn = scene.ptr<uchar>(sy + 1);
                const double ddy = sy - qy;
                for (int di = -rad; di <= rad; ++di)
                {
                    const int sx = qi + di;
                    if (sx < 1 || sx > xmax) continue;
                    const double ddx = sx - qx;
                    if (ddx * ddx + ddy * ddy > maxDist * maxDist) continue;
                    float gx, gy;
                    sobelAt(up, md, dn, sx, gx, gy);
                    double dot = double(gx) * cs + double(gy) * sn;
                    if (dot <= 0.0) continue; // |dpsi| >= 90 deg
                    double mag2 = double(gx) * gx + double(gy) * gy;
                    if (mag2 < minMag2) continue;
                    if (dot * dot < cos2Max * mag2) continue; // |dpsi| > 30 deg
                    double score = dot * dot / std::sqrt(mag2); // = mag*cos^2
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bx = sx; by = sy;
                    }
                    if (want_centroid)
                    {
                        csw += score;
                        csx += score * double(sx);
                        csy += score * double(sy);
                    }
                }
            }
            if (bx < 0) continue;
            ++ncorr;

            // Subpixel target (corr_mode 1): the score-weighted centroid of
            // the gate-passing candidates estimates the continuous edge; the
            // integer winner quantizes it to the grid by a per-(angle,feature)
            // offset (experiment 008's systematic). Only the component along
            // the correspondence normal matters for the point-to-line error;
            // the tangential centroid spread is noise-free but irrelevant.
            double tx = double(bx), ty = double(by);
            if (want_centroid && csw > 0.0)
            {
                tx = csx / csw;
                ty = csy / csw;
            }

            // Point-to-line error and Jacobian row J = [n_x, n_y, (dS/dth*(p-a)).n,
            // (s*S(th)(p-a)).n/s] with dS/dth = [[-sin th, cos th], [-cos th, -sin th]]
            // (standard point-to-line approximation: ignore d(n)/d(th)). The 4th
            // column (scale) is only built in similarity mode.
            double e = (qx - tx) * cs + (qy - ty) * sn;
            double jr = sc * ((-sth * rx + cth * ry) * cs + (-cth * rx - sth * ry) * sn);
            const double js = use_scale ? ux * cs + uy * sn : 0.0;
            double w = 1.0;
            double absE = std::fabs(e);
            if (absE > p.huber_delta)
                w = p.huber_delta / absE;
            if (absE <= kInlierPx) ++nInlier;
            sumAbsE += absE;
            double J[4] = {cs, sn, jr, js};
            for (int a = 0; a < dof; ++a)
            {
                rhs[a] -= w * J[a] * e;
                for (int b = 0; b < dof; ++b)
                    A[a][b] += w * J[a] * J[b];
            }
        }

        lastNcorr = ncorr;
        lastMeanE = ncorr > 0 ? sumAbsE / ncorr : 1e9;
        lastInlier = ncorr > 0 ? double(nInlier) / ncorr : 0.0;
        if (ncorr < static_cast<int>(minCorr))
            break; // not enough correspondences this iteration

        for (int a = 0; a < dof; ++a) A[a][a] += 1e-6; // Levenberg damping

        double d[4] = {0, 0, 0, 0};
        bool solved = false;
        if (use_scale)
        {
            solved = solve4x4(A, rhs, d);
            if (!solved && solve3x3(A, rhs, d))
            {
                // Scale column (near-)degenerate this pass (e.g. seed scale
                // error pushed the far features out of the correspondence
                // window, or the part is one straight edge): take a pose-only
                // step (ds = 0 is the correct GN step with scale fixed)
                // instead of throwing away the pose refinement too.
                solved = true;
                d[3] = 0.0;
            }
        }
        else
            solved = solve3x3(A, rhs, d);
        if (!solved)
            return false;
        if (!isFinite(d[0]) || !isFinite(d[1]) || !isFinite(d[2]))
            return false;
        if (use_scale && (!isFinite(d[3]) || std::fabs(d[3]) > 0.5))
            return false; // runaway scale step

        X += d[0];
        Y += d[1];
        th += d[2];
        if (use_scale)
            sc += d[3];
        if (!isFinite(X) || !isFinite(Y) || !isFinite(th))
            return false;

        if (std::fabs(d[0]) < 1e-3 && std::fabs(d[1]) < 1e-3 && std::fabs(d[2]) < 1.75e-4 &&
            (!use_scale || std::fabs(d[3]) < 1e-4))
            break; // converged
        if (lastMeanE > kMaxMeanResid && lastMeanE >= prevMeanE)
            break; // residual plateaued above the acceptance bound: further
                   // iterations cannot turn this into an accept
        prevMeanE = lastMeanE;
    }

    // Acceptance: enough correspondences in the final pass, converged
    // residual (this is the noise/textureless guard), bounded correction,
    // all finite. Reject leaves the inputs untouched.
    bool ok = true;
    if (lastNcorr < static_cast<int>(minCorr)) ok = false;
    if (lastMeanE > kMaxMeanResid) ok = false;
    if (lastInlier < kMinInlierRatio) ok = false;
    if (std::fabs(X - X0) > p.max_pos_corr || std::fabs(Y - Y0) > p.max_pos_corr) ok = false;
    if (std::fabs(rad2deg(th - th0)) > p.max_angle_corr) ok = false;
    if (!isFinite(X) || !isFinite(Y) || !isFinite(th)) ok = false;
    if (use_scale && (std::fabs(sc - 1.0) > double(p.max_scale_corr) || !isFinite(sc)))
        ok = false; // correction beyond the caller's grid half-step: wrong fit

    if (!ok)
        return false;

    dx = static_cast<float>(X);
    dy = static_cast<float>(Y);
    dangle = static_cast<float>(rad2deg(th));
    if (use_scale && dscale)
        *dscale = static_cast<float>(sc);
    return true;
}

} // namespace line2Dup
