/*
 * icp_refine.cpp — point-to-line ICP SE(2) pose refinement for shm.dll.
 *
 * Refines a final match to continuous pose (X, Y, dtheta) in the template
 * frame: template points are rotated by dtheta around the template centre
 * and translated to (X, Y), then matched against image gradients with a
 * point-to-line error and a Gauss-Newton solve. Scale is NOT refined.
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

#include <cmath>
#include <vector>

namespace line2Dup
{

namespace
{

const double kPi = 3.14159265358979323846;

inline double deg2rad(double d) { return d * (kPi / 180.0); }
inline double rad2deg(double r) { return r * (180.0 / kPi); }

inline bool isFinite(double v) { return std::isfinite(v); }

// Converged-residual acceptance (see file header). Tuned on the stress
// harness: real composites land at mean |e| ~0.2-0.4 px and inlier ratio
// ~0.9; pure noise lands far outside these bounds.
const double kMaxMeanResid = 0.8;    // px
const double kInlierPx = 0.75;       // px
const double kMinInlierRatio = 0.60;

/**
 * Solve a 3x3 system A*x = b by hand-rolled Gaussian elimination with
 * partial pivoting. Returns false if the matrix is (near-)singular.
 */
bool solve3x3(double A[3][3], double b[3], double x[3])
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
                  float &dx, float &dy, float &dangle, const IcpParams &p)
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
    std::vector<double> px(n), py(n), phi(n);
    for (size_t i = 0; i < n; ++i)
    {
        px[i] = tp0.features[i].x;
        py[i] = tp0.features[i].y;
        phi[i] = deg2rad(tp0.features[i].theta);
    }

    // Initial pose in the template frame: centre at (X0, Y0), zero correction.
    const double X0 = static_cast<double>(dx);
    const double Y0 = static_cast<double>(dy);
    const double th0 = deg2rad(static_cast<double>(dangle));
    double X = X0, Y = Y0, th = th0;

    const double maxDist = p.max_corr_dist;
    // Correspondence window half-size: stays 2 (5x5, bit-identical default)
    // unless the caller raised max_deformation above its 3 px default, in
    // which case the window must grow or the cap would never bind.
    const int rad = maxDist > 3.0 ? static_cast<int>(std::ceil(maxDist)) : 2;
    const double minMag2 = double(p.min_grad_mag) * double(p.min_grad_mag);
    const double cos2Max = 0.75; // cos^2(30 deg): |dpsi| <= 30 deg gate
    const size_t minCorr = std::max<size_t>(16, static_cast<size_t>(0.3 * n));
    const int xmax = scene.cols - 2, ymax = scene.rows - 2;

    int lastNcorr = 0;       // correspondences in the most recent pass
    double lastMeanE = 1e9;  // mean |point-to-line residual| of that pass
    double lastInlier = 0.0; // fraction of |e| <= kInlierPx in that pass
    double prevMeanE = 1e9;  // previous pass's mean residual (plateau detect)
    for (int iter = 0; iter < p.max_iters; ++iter)
    {
        const double cth = std::cos(th), sth = std::sin(th);

        // Gauss-Newton system for this iteration.
        double A[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        double rhs[3] = {0, 0, 0};
        int ncorr = 0;
        double sumAbsE = 0.0;
        int nInlier = 0;

        for (size_t i = 0; i < n; ++i)
        {
            // Model point q_i = S(th)*(p_i - c) + (X + c, Y + c), with
            // S(th) = [[cos th, sin th], [-sin th, cos th]] (CCW-on-screen,
            // getRotationMatrix2D convention — see file header).
            double rx = px[i] - cx, ry = py[i] - cy;
            double qx = cth * rx + sth * ry + X + cx;
            double qy = -sth * rx + cth * ry + Y + cy;

            // Correspondence: (2*rad+1)^2 window around round(q_i),
            // row-major; maximise mag*cos^2(psi - phi'); first pixel wins
            // ties. rad = 2 for the default cap (3 px) so the default search
            // is bit-identical; a larger max_deformation widens the window so
            // the cap actually has candidates to reject. The circular
            // maxDist check below is what bounds the correspondence distance.
            // Image rotated by S(th) shifts gradient angles by -th.
            const double phiI = phi[i] - th;
            const double cs = std::cos(phiI), sn = std::sin(phiI);
            const int qi = static_cast<int>(std::lround(qx));
            const int qj = static_cast<int>(std::lround(qy));
            double bestScore = -1.0;
            int bx = -1, by = -1;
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
                }
            }
            if (bx < 0) continue;
            ++ncorr;

            // Point-to-line error and Jacobian row J = [n_x, n_y, (dS/dth*(p-c)).n]
            // with dS/dth = [[-sin th, cos th], [-cos th, -sin th]]
            // (standard point-to-line approximation: ignore d(n)/d(th)).
            double e = (qx - bx) * cs + (qy - by) * sn;
            double jr = (-sth * rx + cth * ry) * cs + (-cth * rx - sth * ry) * sn;
            double w = 1.0;
            double absE = std::fabs(e);
            if (absE > p.huber_delta)
                w = p.huber_delta / absE;
            if (absE <= kInlierPx) ++nInlier;
            sumAbsE += absE;
            double J[3] = {cs, sn, jr};
            for (int a = 0; a < 3; ++a)
            {
                rhs[a] -= w * J[a] * e;
                for (int b = 0; b < 3; ++b)
                    A[a][b] += w * J[a] * J[b];
            }
        }

        lastNcorr = ncorr;
        lastMeanE = ncorr > 0 ? sumAbsE / ncorr : 1e9;
        lastInlier = ncorr > 0 ? double(nInlier) / ncorr : 0.0;
        if (ncorr < static_cast<int>(minCorr))
            break; // not enough correspondences this iteration

        for (int a = 0; a < 3; ++a) A[a][a] += 1e-6; // Levenberg damping

        double d[3];
        if (!solve3x3(A, rhs, d))
            return false;
        if (!isFinite(d[0]) || !isFinite(d[1]) || !isFinite(d[2]))
            return false;

        X += d[0];
        Y += d[1];
        th += d[2];
        if (!isFinite(X) || !isFinite(Y) || !isFinite(th))
            return false;

        if (std::fabs(d[0]) < 1e-3 && std::fabs(d[1]) < 1e-3 && std::fabs(d[2]) < 1.75e-4)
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

    if (!ok)
        return false;

    dx = static_cast<float>(X);
    dy = static_cast<float>(Y);
    dangle = static_cast<float>(rad2deg(th));
    return true;
}

} // namespace line2Dup
