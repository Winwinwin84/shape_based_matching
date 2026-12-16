#ifndef SHM_CODE2D_GRADE_H
#define SHM_CODE2D_GRADE_H
/*
 * code2d/code_grade.h — Track A phases A16–A21: ISO/IEC 15415 (print) and
 * ISO/IEC 29158 (DPM) style symbol quality grading.
 *
 * NOT part of the public DLL ABI (the public entry point is shm_code_grade in
 * shm_api.h, A22).  This module implements the measurement engine:
 *
 *   A16  module grid sampling: the decoder's symbol quad + the decoded module
 *        matrix define a module grid; each module's reflectance is measured by
 *        sub-pixel sampling of the centre 50% of the module (3x3 bilinear
 *        aperture), plus a background ring for illumination statistics.
 *   A17  SC (symbol contrast), MOD (modulation), FPD (fixed pattern damage)
 *        per the ISO formulas, using the known reference pattern modules
 *        (QR finder + timing, DM L-path + timing).
 *   A18  DEC (decode) + estimated UDC / error margin: optically anomalous
 *        modules (reflectance far from their class mean) converted to
 *        codewords against the Reed-Solomon capacity tables generated from
 *        the vendored zxing sources (code_grade_tables.h).  zxing exposes the
 *        detected (binarised) matrix, not corrected-codeword counts, so UDC
 *        and error margin are documented estimates, never certified values.
 *   A19  per-parameter grades 0..4 -> overall grade + letter (A..F).
 *   A20  PG (print growth), NUI (non-uniform illumination), DMG (damage);
 *        DIS (discolouration) requires colour and is reported not-measured
 *        for 8-bit grayscale input.
 *   A21  standard selector: same engine, ISO 15415 vs ISO 29158 thresholds.
 *
 * DISCLAIMER (must stay in all user-facing output): results are a PROCESS
 * CONTROL quality estimate computed from the camera image, NOT a certified
 * ISO verification.  Thresholds follow the published ISO/IEC 15415:2011 and
 * ISO/IEC 29158:2017 grade tables; UDC and error margin are estimates because
 * the decoder does not expose corrected-codeword counts.
 */

#include "code_decode.h"

#include <opencv2/core.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace shm_code2d_grade
{

/* Parameter slots (fixed order, used by the public ShmCodeGrade arrays). */
enum Param : int32_t
{
    PARAM_SC = 0,  /* symbol contrast            (0..1)          */
    PARAM_MOD = 1, /* modulation                 (0..1)          */
    PARAM_FPD = 2, /* fixed pattern damage       (0..1)          */
    PARAM_DEC = 3, /* decode                     (1 ok / 0 fail) */
    PARAM_PG = 4,  /* print growth               (modules)       */
    PARAM_UDC = 5, /* undecoded codewords        (fraction)      */
    PARAM_NUI = 6, /* non-uniform illumination   (0..1)          */
    PARAM_DIS = 7, /* discolouration             (not measured)  */
    PARAM_DMG = 8, /* damage                     (0..1)          */
    PARAM_COUNT = 9
};

/* Grade letters per ISO: 4=A 3=B 2=C 1=D 0=F, -1 = not measured. */
const char *grade_letter(int32_t grade);

struct GradeOptions
{
    int32_t standard = 0; /* 0 = ISO 15415 (print), 1 = ISO 29158 (DPM) */
};

struct GradeResult
{
    int32_t standard = 0;
    int32_t overall = -1;                    /* min of measured grades; -1 none */
    char overall_letter[4] = "--";
    int32_t param_grade[PARAM_COUNT] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
    float param_value[PARAM_COUNT] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
    char param_letter[PARAM_COUNT][4] = {"--", "--", "--", "--", "--",
                                         "--", "--", "--", "--"};
    int32_t modules_x = 0;
    int32_t modules_y = 0;
    int32_t format = 0;
    float error_margin = -1.0f; /* fraction of RS capacity remaining, -1 unknown */
    char error_margin_letter[4] = "--";
    float reflectance_min = -1.0f;
    float reflectance_max = -1.0f;
    int32_t module_mismatches = -1; /* sampled-vs-detected grid disagreements */
    int32_t rs_capacity = -1;       /* correctable codeword errors t */
    char version[8] = "";
    char ec_level[8] = "";
    std::string note;
};

/* A16: sampled module reflectances + background statistics.
 * `modules` is the decoded module matrix (modules_y x modules_x, 1 = dark),
 * `quad` the symbol corners TL,TR,BR,BL in image pixels. */
struct GridSample
{
    std::vector<float> reflectance; /* rectified-frame order: [r*n + c] */
    cv::Mat grid;                   /* rectified symbol image (CV_8U)     */
    int32_t s_px = 0;               /* pixels per module in `grid`        */
    int32_t margin_px = 0;          /* quiet-zone margin in `grid`        */
    float rmin = 0, rmax = 0;       /* module reflectance range           */
    float bg_mean = 0, bg_std = 0;  /* background ring statistics         */
    int32_t bg_samples = 0;
    int32_t rotation = 0;           /* 90deg matrix rotation that matched best */
    int32_t mirror = 0;             /* matrix was mirrored to match       */
    int32_t mismatches = 0;         /* sampled-vs-detected grid disagreements */
};

/* Map aligned rectified cell (r,c) -> decoded matrix value under the chosen
 * dihedral transform (rot 0..3 clockwise, mirror applied first). */
uint8_t decoded_at(const std::vector<uint8_t> &modules, int n, int rot, int mirror, int r,
                   int c);

/* Sample the module grid (sub-pixel, centre 50% aperture) and the background
 * ring.  Chooses the module-matrix rotation (0/90/180/270) that best matches
 * the image. Returns false if the geometry is degenerate. */
bool sample_grid(const cv::Mat &gray, const shm_code2d::DecodeResult &dec, GridSample *out);

/* A17/A18/A20: compute all measurable parameters into `res` (given a fresh
 * sample). Exception-isolated by the caller. */
void compute_metrics(const cv::Mat &gray, const shm_code2d::DecodeResult &dec,
                     const GridSample &sample, const GradeOptions &opt, GradeResult *res);

/* A19: threshold tables -> per-parameter grades + letters + overall.
 * Reads param_value[], writes param_grade[], param_letter[], overall. */
void assign_grades(GradeResult *res);

/* One-shot: decode result must already exist (grading needs a decoded symbol
 * to know the module grid).  Decodes that failed cannot be graded beyond
 * DEC = 0. */
void grade_decoded(const cv::Mat &gray, const shm_code2d::DecodeResult &dec,
                   const GradeOptions &opt, GradeResult *res);

/* Grade a failed decode: everything unknown, DEC = 0, overall = 0 (F). */
void grade_undecoded(const GradeOptions &opt, GradeResult *res);

} // namespace shm_code2d_grade

#endif /* SHM_CODE2D_GRADE_H */
