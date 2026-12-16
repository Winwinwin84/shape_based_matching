#ifndef SHM_SCRATCH_POOL_H
#define SHM_SCRATCH_POOL_H

#include <opencv2/core.hpp>

namespace line2Dup
{

/**
 * One reusable cv::Mat buffer (Task D: kill the per-find allocation churn).
 * get() returns a Mat referencing the pooled buffer, reallocating only when
 * the requested size or type differs from the previous request.
 *
 * IMPORTANT: pooled memory is NOT zeroed on reuse. Callers must either fully
 * overwrite the returned buffer (Sobel / cv::phase / cv::pyrDown / linearize
 * outputs do) or explicitly setTo(0) first (spread, hysteresisGradient and
 * the masked quantize branch do).
 *
 * A slot is owned by exactly one thread: slots live in thread_local structs
 * used from the shm_find caller thread. The threads spawned by
 * parallel_for_items only ever write disjoint pixel regions of an
 * already-sized buffer; they never call get().
 *
 * Retention: buffers live until the owning thread exits (LabVIEW workers are
 * long-lived - that is the point). Worst case per worker is one scene's
 * working set per pyramid level plus the level-0 window, i.e. roughly the
 * peak memory the unpooled path already needed during a single find.
 */
class ScratchSlot
{
public:
    cv::Mat &get(cv::Size size, int type)
    {
        if (buf_.size() != size || buf_.type() != type)
            buf_.create(size, type); // frees the old buffer, allocates a new one
        return buf_;
    }

private:
    cv::Mat buf_;
};

/**
 * Named slots for one quantizedOrientations() call (grayscale path):
 * GaussianBlur output, the two Sobel outputs, the phase output, the
 * unfiltered quantization map, and the magnitude / angle outputs that
 * ColorGradientPyramid exposes as members.
 */
struct GradScratch
{
    ScratchSlot smoothed, dx, dy, ag, qu, magnitude, angle;
};

/**
 * All pooled buffers for one pyramid level of one match() call. match()
 * indexes one instance per pyramid level (max depth 3) from a thread_local
 * array; level 0 (full-res or windowed pass) gets its own instance because
 * its sizes differ from the coarse passes and both are live at once.
 */
struct LevelScratch
{
    GradScratch grad;
    ScratchSlot pyr;        // pyrDown output feeding this level
    ScratchSlot quantized;  // quantize() output
    ScratchSlot spread;     // spread() output
    ScratchSlot lsb4, msb4; // computeResponseMaps nibble maps
    ScratchSlot resp[8];    // response maps
    ScratchSlot lm[8];      // linearized memories (T^2 x area/T^2 each)
};

/** Pooled buffer when a slot is available, plain fresh Mat otherwise
 *  (training path and any caller that does not pass scratch). */
inline cv::Mat scratchMat(ScratchSlot *slot, cv::Size size, int type)
{
    return slot ? slot->get(size, type) : cv::Mat(size, type);
}

} // namespace line2Dup

#endif
