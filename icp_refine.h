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
};

/**
 * Point-to-line ICP over SE(2) (translation + rotation; scale NOT refined)
 * in the template frame. dx/dy are the ABSOLUTE scene coordinates of the
 * model anchor (seed with the parabolic result, e.g. m.x + m.dx), dangle is
 * the rotation correction in degrees applied to the matched template's
 * nominal angle. The refined absolute pose is written back to dx/dy on
 * success; the caller converts to offsets (m.dx = X - m.x) if needed.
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
                  float &dx, float &dy, float &dangle, const IcpParams &p = IcpParams());

} // namespace line2Dup

#endif