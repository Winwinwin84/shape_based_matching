#ifndef SHM_CODE2D_PIPELINE_H
#define SHM_CODE2D_PIPELINE_H
/*
 * code2d/code_pipeline.h — Track A phase A12: AI-assisted 2D code decode pipeline.
 *
 * NOT part of the public DLL ABI.  The public entry point stays
 * shm_code_decode (shm_api.h); this module implements the stage chain that runs
 * behind its AI flag:
 *
 *   classical full-frame decode  (optional, tried first)
 *     └─ if nothing read →  detector  →  perspective rectify  →  pre-filter
 *                          →  zxing ECC decode of the crop  →  quad mapped
 *                          back to source coordinates
 *
 * Every payload still comes out of zxing-cpp, so every result is ECC/Reed–
 * Solomon validated: the AI stage may make a symbol readable, it can never
 * invent text.
 *
 * Detector backends are pluggable (IDetector):
 *   - OnnxQuadDetector: any ONNX detector that follows the tensor contract
 *     below, loaded through the shared ai/ ORT session cache.
 *   - OpenCvBarcodeDetector: the classical OpenCV graphical-code localiser
 *     (Apache-2.0, already linked) — useful as a baseline and as a working
 *     non-ONNX detector for pipeline tests.
 *   - tests inject an oracle detector that returns ground-truth quads, which
 *     measures how much read rate perfect localisation alone would buy.
 *
 * ONNX detector tensor contract (config comes from the model package
 * "config"."detector" object, see DETECTOR_BAKEOFF.md):
 *   input  : float32 NCHW 1x3xHxW, HxW = input_h x input_w, pixel =
 *            (u8/255 - mean)/std, channel order BGR unless swap_rb.
 *   output : output_mode "probmap" — float32 1x1xHxW probability map
 *            (DBNet/DBNet++ style); contours above box_thresh become quads.
 *            output_mode "boxes"   — float32 1xNx6 rows
 *            x1,y1,x2,y2,score,label in input-pixel coordinates
 *            (YOLO style).
 */

#include "code_decode.h"

#include <opencv2/core.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shm_ai
{
class Model;
struct Json;
} // namespace shm_ai

namespace shm_code2d_pipeline
{

/* Symbol corner polygon, order TL, TR, BR, BL, in pixel coordinates. */
struct Quad
{
    float x[4] = {0, 0, 0, 0};
    float y[4] = {0, 0, 0, 0};
};

double quad_area(const Quad &q);
bool quad_sane(const Quad &q, double min_area = 16.0);
/* Reorders four unordered corner points into TL,TR,BR,BL. */
Quad order_quad(const cv::Point2f pts[4]);

/* ---- pre-filters (A13 restoration candidates) -------------------------- */

enum PrefilterKind : int32_t
{
    PREFILTER_NONE = 0,
    PREFILTER_UNSHARP = 1,    /* unsharp mask, recovers defocus/motion softness */
    PREFILTER_OTSU = 2,       /* global Otsu binarisation */
    PREFILTER_ADAPTIVE = 3,   /* local adaptive threshold (illumination gradients) */
    PREFILTER_DENOISE = 4,    /* fast non-local means (speckle) */
    PREFILTER_SCALE2 = 5,     /* 2x cubic upscale (tiny / pixelated symbols) */
    PREFILTER_MORPH_CLOSE = 6 /* closes dot-matrix gaps */
};

const char *prefilter_name(PrefilterKind kind);
bool prefilter_from_name(const std::string &name, PrefilterKind *out);
void apply_prefilter(const cv::Mat &in, cv::Mat *out, PrefilterKind kind);

/* ---- detector abstraction --------------------------------------------- */

class IDetector
{
public:
    virtual ~IDetector() = default;
    virtual const char *name() const = 0;
    /* Fills *out with candidate symbol quads in gray coordinates, best first.
     * Returns the number of candidates (>= 0) or a negative error code. */
    virtual int detect(const cv::Mat &gray, std::vector<Quad> *out, std::string *err) = 0;
};

/* Classical OpenCV graphical-code localiser (cv::BarcodeDetector). */
class OpenCvBarcodeDetector : public IDetector
{
public:
    OpenCvBarcodeDetector();
    ~OpenCvBarcodeDetector() override;
    const char *name() const override { return "opencv_barcode"; }
    int detect(const cv::Mat &gray, std::vector<Quad> *out, std::string *err) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct DetectorConfig
{
    std::string input_name;   /* empty = first model input */
    std::string output_name;  /* empty = first model output */
    int input_w = 320;
    int input_h = 320;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float stdv[3] = {0.5f, 0.5f, 0.5f};
    bool swap_rb = false;
    bool probmap_output = true; /* true = probmap, false = boxes */
    float box_thresh = 0.30f;   /* probmap binarisation threshold */
    float score_thresh = 0.50f; /* boxes: minimum score */
    float min_area_frac = 0.0005f; /* candidate quad area / image area */
    int max_quads = 8;

    /* Reads the "detector" config object of a model package. Unknown keys are
     * ignored; wrong types are reported. Returns false and fills *err on a
     * bad value. */
    bool from_json(const shm_ai::Json &cfg, std::string *err);
};

class OnnxQuadDetector : public IDetector
{
public:
    OnnxQuadDetector(std::shared_ptr<const shm_ai::Model> model, const DetectorConfig &cfg);
    ~OnnxQuadDetector() override;
    const char *name() const override { return "onnx"; }
    int detect(const cv::Mat &gray, std::vector<Quad> *out, std::string *err) override;

    /* Post-processing helpers, exposed for unit tests (no ORT needed). */
    static void quads_from_probmap(const cv::Mat &probmap_f32, const DetectorConfig &cfg,
                                   const cv::Size &image_size, std::vector<Quad> *out);
    static void quads_from_boxes(const float *rows, size_t count, size_t stride,
                                 const DetectorConfig &cfg, const cv::Size &input_size,
                                 const cv::Size &image_size, std::vector<Quad> *out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* ---- rectification ----------------------------------------------------- */

struct RectifyOptions
{
    int out_px = 320; /* side of the rectified symbol in pixels */
    float quiet_frac = 0.12f; /* white margin added per side, as a fraction of out_px */
};

struct Rectification
{
    cv::Mat H;    /* 3x3 double, source -> rectified */
    cv::Mat Hinv; /* 3x3 double, rectified -> source */
    cv::Size rect_size;
    cv::Rect2f symbol_rect; /* symbol area inside the rectified image */
};

bool compute_rectification(const Quad &q, const RectifyOptions &opt, Rectification *out);
cv::Mat rectify(const cv::Mat &gray, const Rectification &r);
/* Maps a point from rectified crop coordinates back to source coordinates. */
cv::Point2f map_back(const Rectification &r, const cv::Point2f &p);

/* ---- pipeline ---------------------------------------------------------- */

struct PipelineOptions
{
    bool classical_first = true; /* try full-frame decode before the AI stage */
    bool ai_only = false;        /* never decode the full frame */
    RectifyOptions rectify;
    PrefilterKind prefilter = PREFILTER_NONE;
    int max_candidates = 8;
    shm_code2d::DecodeOptions decode; /* forwarded to the ECC decoder */
};

struct PipelineResult
{
    std::vector<shm_code2d::DecodeResult> results;
    bool used_ai_stage = false;
    int candidates = 0;
    std::string detector_name;
    std::string note;
};

/* Runs the stage chain. Exception-isolated. Returns SHM_OK when the chain ran
 * (results may be empty), SHM_ERR_INVALID_ARG for bad input, or the detector's
 * error code when the detector itself failed. */
int run_pipeline(const cv::Mat &gray, const PipelineOptions &opts, IDetector *detector,
                 PipelineResult *out, std::string *err) noexcept;

} // namespace shm_code2d_pipeline

#endif /* SHM_CODE2D_PIPELINE_H */
