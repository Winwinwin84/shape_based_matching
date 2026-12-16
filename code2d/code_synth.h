#ifndef SHM_CODE2D_SYNTH_H
#define SHM_CODE2D_SYNTH_H
/*
 * code2d/code_synth.h — shared deterministic synthetic symbol/condition
 * generator for Track A benchmarks (A5 matrix, A6 baseline, A10 dataset).
 *
 * NOT part of the public DLL ABI.  All generation is deterministic (fixed
 * seeds, fixed transforms) so committed baselines are reproducible.
 *
 * A10 adds symbol-rectangle / quad ground truth so the same generator can
 * produce annotated detector-training data: `Variant::symbol` is the module
 * area of the symbol inside `base` (quiet zone excluded, matching what a
 * decoder reports as the symbol quad), and `render_frame()` carries that quad
 * through the geometric degradations.
 */

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace shm_code2d_synth
{

/* Symbol corner polygon in pixel coordinates, order TL, TR, BR, BL. */
struct Quad
{
    float x[4];
    float y[4];
};

struct Variant
{
    std::string name;
    std::string payload;
    cv::Mat base;
    cv::Rect symbol; /* module area inside base (quiet zone excluded) */
    int modules = 0; /* modules per symbol side (base is square) */
};

enum ConditionKind
{
    COND_CLEAN,
    COND_ROTATE,
    COND_PERSPECTIVE,
    COND_BLUR,
    COND_NOISE,
    COND_LOW_CONTRAST,
    COND_BLUR_NOISE,
    /* A10 additions (appended so the A5/A6 condition set stays frozen). */
    COND_MOTION_BLUR,
    COND_DEFOCUS,
    COND_SPECKLE,
    COND_GLARE,
    COND_DOT_MATRIX,
    COND_LOW_RES,
    COND_PERSPECTIVE_STRONG,
    COND_PRINT_BLEED,
    COND_SPECKLE_GLARE
};

struct Condition
{
    const char *name;
    ConditionKind kind;
    double p1;
};

/* A5/A6 frozen set — never append to this array, use kA10Conditions. */
extern const Condition kConditions[];
extern const int kConditionCount;

/* A10 hard-degradation set (laser speckle, glare, dot-matrix gaps, ...). */
extern const Condition kA10Conditions[];
extern const int kA10ConditionCount;

/* QR versions/ECC + square DataMatrix ECC200 fixtures (zxing-cpp writer). */
std::vector<Variant> build_variants();

/* Pads the symbol on white, then applies the degradation condition. */
cv::Mat apply_condition(const cv::Mat &base, const Condition &cond, int variant_idx,
                        int cond_idx);

/* A rendered frame plus the symbol quad in output-image coordinates.
 * `variant.symbol` must be set (build_variants() does this). */
struct Frame
{
    cv::Mat img;
    Quad quad;
};

Frame render_frame(const Variant &variant, const Condition &cond, int variant_idx, int cond_idx);

} // namespace shm_code2d_synth

#endif /* SHM_CODE2D_SYNTH_H */
