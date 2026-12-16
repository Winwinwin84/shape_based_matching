#ifndef SHM_OCR_READ_H
#define SHM_OCR_READ_H
/* ocr/ocr_read.h — Track B phase B7: C++ OCR pipeline (det -> crop -> rec).

 * Pure C++ (no Python at runtime), built on the CORE shared ORT session
 * manager (ai/ort_runtime) and model package loader (ai/model_loader).
 * Mirrors the Python reference pipeline ocr/bench/ocr_pipeline.py:
 *
 *   det: float32 [1,3,H,W] BGR (u8/255-0.5)/0.5, H,W multiples of 16
 *        -> probmap [1,1,H/4,W/4]; boxes = contours > prob_thresh
 *   rec: float32 [N,3,48,W] BGR (u8/255-0.5)/0.5, W multiple of 8
 *        -> CTC logits [N,T,NC]; greedy decode, class 0 = blank,
 *          class i>=1 -> charset[i-1]
 *
 * Engine is immutable after create(); read() is const and thread-safe
 * (ORT sessions support concurrent Run). No exceptions escape: all failures
 * return false and fill *err.
 */

#include "model_loader.h"
#include "ort_runtime.h"

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace shm_ocr
{
struct Line
{
    std::string text;  /* decoded text (charset chars, UTF-8 safe) */
    float quad[8];     /* TL,TR,BR,BL corners in source-image px */
    float conf;        /* mean softmax prob of the emitted chars, 0..1 */
};

struct Config
{
    /* det stage */
    std::string det_file = "textdet.onnx";
    std::string det_input = "input";
    std::string det_output = "probmap";
    int32_t max_side = 320;      /* image long side downscaled to <= this (training size) */
    float prob_thresh = 0.50f;   /* probmap binarisation threshold */
    int32_t min_box_px = 6;      /* ignore boxes with a side below this (px) */

    /* rec stage */
    std::string rec_file = "chiprec.onnx";
    std::string rec_input = "input";
    std::string rec_output = "logits";
    int32_t rec_h = 48;
    int32_t rec_w_max = 320;
    std::string charset;         /* class i>=1 -> charset[i-1] */
};

class Engine
{
public:
    /* Build from a validated model package (manifest config section "ocr"
     * optional; defaults above). Loads both ONNX sessions through the shared
     * session manager. Returns nullptr + *err on any problem. */
    static std::shared_ptr<const Engine> create(const shm_ai::ModelPackage &pkg,
                                                const shm_ai::SessionParams &sp,
                                                std::string *err);

    /* bgr: 8-bit 3-channel source image (grayscale may be split3-replicated).
     * Fills lines sorted top->bottom, left->right. Clears out first. */
    bool read(const cv::Mat &bgr, std::vector<Line> &out, std::string *err) const;

    const Config &config() const { return cfg_; }

private:
    Engine() = default;
    Config cfg_;
    std::shared_ptr<const shm_ai::Model> det_, rec_;
};

/* Process-wide engine cache: one Engine per (package dir + manifest sha256),
 * shared across handles/threads. Returns nullptr + *err on failure. */
std::shared_ptr<const Engine> engine_for(const std::shared_ptr<const shm_ai::ModelPackage> &pkg,
                                         const shm_ai::SessionParams &sp, std::string *err);
} // namespace shm_ocr

#endif