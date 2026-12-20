#ifndef SHM_ICP_REFINE_H
#define SHM_ICP_REFINE_H

#include "line2Dup.h"

namespace line2Dup
{

/**
 * Parameters for point-to-line ICP SE(2) pose refinement.
 * All distances in image pixels, angles in degrees.
 */
struct IcpParams
{
    int   max_iters = 8;
    float max_corr_dist = 3.0f;   // px; correspondence cap (shm_set_max_deformation).
                                  // > 3.0 also widens the search window (see icp_refine.cpp)
    float min_grad_mag = 15.0f;
    float huber_delta = 1.5f;     // px
    float max_angle_corr = 3.0f;  // deg; bounded-correction guard
    float max_pos_corr = 3.0f;    // px
    // Non-zero: fit against Template::feats_f (exact float model points for
    // rotated variants) when the template carries them; 0 (default) = the
    // int-rounded feature points (bit-identical legacy behaviour).
    // See shm_set_icp_float_points.
    int use_float_points = 0;
    // Non-zero: additionally fit an isotropic scale correction s about
    // (anchor_x, anchor_y) — similarity transform, 4 DOF (opt-in; 0 = SE(2)
    // = bit-identical legacy behaviour). See shm_set_icp_scale.
    int use_scale = 0;
    // Scale centre in template (cropped-bbox) coordinates. The caller passes
    // the reported anchor (anchor - tl) so its scene position stays exactly
    // (X + anchor) at any fitted scale; negative = fall back to the template
    // centre (0.5*w, 0.5*h).
    float anchor_x = -1.f;
    float anchor_y = -1.f;
    // Reject the fit when |s - 1| exceeds this: a correction larger than the
    // caller's scale-grid half-step means a wrong fit, not a refinement.
    float max_scale_corr = 0.25f;
    // Correspondence target mode:
    //   0 (default) = the integer winner pixel (bit-identical legacy).
    //   1 = subpixel: score-weighted centroid of the gate-passing window
    //       candidates replaces the winner as the point-to-line target. The
    //       integer winner quantizes the edge to the pixel grid by an amount
    //       fixed per (angle, feature) - the per-angle systematic measured
    //       in experiment 008; the centroid estimates the continuous edge.
    //       See shm_set_icp_corr.
    int corr_mode = 0;
};

/**
 * Point-to-line ICP over SE(2) (translation + rotation; scale NOT refined
 * unless p.use_scale) in the template frame. dx/dy are the ABSOLUTE scene
 * coordinates of the model anchor (seed with the parabolic result, e.g.
 * m.x + m.dx), dangle is the rotation correction in degrees applied to the
 * matched template's nominal angle. The refined absolute pose is written
 * back to dx/dy on success; the caller converts to offsets (m.dx = X - m.x)
 * if needed.
 *
 * When p.use_scale the model becomes q = s*S(th)*(p - a) + (X + a) with a =
 * (p.anchor_x, p.anchor_y) and the fitted multiplicative scale correction
 * is written to *dscale (left untouched when dscale is null). At s = 1 the
 * model is exactly the SE(2) model above. A near-degenerate normal matrix
 * (scale column collinear with the translation columns — e.g. features on a
 * single straight edge, where scale cannot be observed) rejects the fit.
 *
 * On success the refined values are written to dx/dy/dangle and true is
 * returned. On any reject (too few correspondences, unbounded correction,
 * non-finite values) the inputs are left untouched and false is returned —
 * the caller falls back to the un-refined (parabolic) result.
 *
 * Deterministic: fixed iteration order, first pixel in row-major order wins
 * ties. No shared state; safe to call from multiple threads.
 */
bool icpSe2Refine(const cv::Mat &scene, const Template &tp0,
                  float &dx, float &dy, float &dangle, const IcpParams &p = IcpParams(),
                  float *dscale = nullptr);

} // namespace line2Dup

#endif