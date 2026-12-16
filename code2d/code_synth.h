/*
 * code2d/code_synth.h — shared deterministic synthetic symbol/condition
 * generator for Track A benchmarks (A5 matrix, A6 baseline).
 *
 * NOT part of the public DLL ABI.  All generation is deterministic (fixed
 * seeds, fixed transforms) so committed baselines are reproducible.
 */
#ifndef SHM_CODE2D_SYNTH_H
#define SHM_CODE2D_SYNTH_H

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace shm_code2d_synth
{

struct Variant
{
    std::string name;
    std::string payload;
    cv::Mat base;
};

enum ConditionKind
{
    COND_CLEAN,
    COND_ROTATE,
    COND_PERSPECTIVE,
    COND_BLUR,
    COND_NOISE,
    COND_LOW_CONTRAST,
    COND_BLUR_NOISE
};

struct Condition
{
    const char *name;
    ConditionKind kind;
    double p1;
};

extern const Condition kConditions[];
extern const int kConditionCount;

/* QR versions/ECC + square DataMatrix ECC200 fixtures (zxing-cpp writer). */
std::vector<Variant> build_variants();

/* Pads the symbol on white, then applies the degradation condition. */
cv::Mat apply_condition(const cv::Mat &base, const Condition &cond, int variant_idx,
                        int cond_idx);

} // namespace shm_code2d_synth

#endif /* SHM_CODE2D_SYNTH_H */
