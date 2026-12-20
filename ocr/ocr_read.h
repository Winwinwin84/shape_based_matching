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
#include <array>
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
    float box_thresh = 0.60f;    /* mean-prob filter on the box interior (PP-OCR style) */
    float unclip = 1.6f;         /* rect growth d = unclip * area / perimeter */
    bool split_lines = false;    /* split merged multi-line boxes at ink valleys */

    /* rec stage */
    std::string rec_file = "chiprec.onnx";
    std::string rec_input = "input";
    std::string rec_output = "logits";
    bool rec_probs = false;      /* true = rec output is already softmax probs (PP-OCR) */
    int32_t rec_h = 48;
    int32_t rec_w_max = 320;
    int32_t rec_pad = 0;         /* trailing black px appended before rec (0 = legacy);
                                    the CRNN emits phantom tail chars when the strip
                                    has < ~8 px of black context after the last glyph */
    float rec_tail_trim = 0.0f;  /* 0 = legacy; >0 = drop trailing emitted chars whose
                                    emission prob < this (phantom-tail suppression,
                                    keeps >= 1 char) */
    float rec_verify_margin = 0.0f;
                                 /* 0 = legacy verify scoring (mean-position only);
                                    >0 = a constrained-decode PASS additionally requires the
                                    CTC posterior margin log P(expected|strip) -
                                    log P(free reading|strip) >= -this (nats). Kills
                                    near-miss false-PASS (real_results.md sec 14). */
    std::string charset;         /* class i>=1 -> charset[i-1] */

    /* optional B13 line-embedding stage (template OCV) */
    std::string embed_file;      /* empty = embedding mode unavailable */
    std::string embed_input = "input";
    std::string embed_output = "embed";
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
    bool read(const cv::Mat &bgr, std::vector<Line> &out, std::string *err) const
    {
        return read(bgr, out, err, nullptr, nullptr);
    }

    /* Overload also returning the raw CTC logits per emitted line (row-major
     * T x NC) and their dims, aligned with `out`. Lets the B12 verifier reuse
     * the recognition run instead of re-running rec on the best quad.
     * Pass nullptr for either to skip. */
    bool read(const cv::Mat &bgr, std::vector<Line> &out, std::string *err,
              std::vector<std::vector<float>> *logits,
              std::vector<std::array<int, 2>> *dims) const;

    /* Recognition stage only: perspective-crop quad (TL,TR,BR,BL px) to the
     * rec input, run the CTC model, return raw logits [T*NC] with dims.
     * Used by the B12 constrained verifier. Thread-safe like read(). */
    bool rec_logits(const cv::Mat &bgr, const float quad[8], std::vector<float> &logits,
                    int *T, int *NC, std::string *err) const;

    /* B13 embedding stage: same crop, run the line-embedding model, return
     * the L2-normalized vector. Requires embed_file in the package config. */
    bool has_embed() const { return embed_ != nullptr; }
    bool embed(const cv::Mat &bgr, const float quad[8], std::vector<float> &vec,
               std::string *err) const;

    const Config &config() const { return cfg_; }

private:
    Engine() = default;
    Config cfg_;
    std::shared_ptr<const shm_ai::Model> det_, rec_, embed_;
};

/* Process-wide engine cache: one Engine per (package dir + manifest sha256),
 * shared across handles/threads. Returns nullptr + *err on failure. */
std::shared_ptr<const Engine> engine_for(const std::shared_ptr<const shm_ai::ModelPackage> &pkg,
                                         const shm_ai::SessionParams &sp, std::string *err);
} // namespace shm_ocr

#endif