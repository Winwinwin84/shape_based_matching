#ifndef SHM_OCR_VERIFY_H
#define SHM_OCR_VERIFY_H
/* ocr/ocr_verify.h — Track B phase B12: constrained OCV verification.

 * Two decoders per detected line, then a 3-state decision:
 *   unconstrained CTC greedy  -> what the recognizer actually reads
 *   constrained CTC beam      -> best path forced to emit the expected
 *                                pattern (fixed-length patterns only); its
 *                                mean per-position similarity measures how
 *                                well the image supports the expected text
 *
 * Decision (conf = chosen line confidence, c = constrained similarity):
 *   PASS    unconstrained text matches pattern AND conf >= pass_thresh,
 *           OR constrained similarity >= pass_thresh
 *   REJECT  no line, or best evidence < reject_thresh (could not read)
 *   FAIL    readable but does not match the expected pattern
 *
 * With manifest key rec_verify_margin > 0, a constrained PASS additionally
 * requires log P(expected|strip) - log P(free reading|strip) >= -margin
 * (CTC forward posterior): a strip that reads X can never certify a mutated
 * expected Y. Default 0 = legacy behaviour, byte-identical.
 *
 * Results go into the unified ShmVerifyResult (shared with shm_code_verify).
 */

#include "ocr_read.h"
#include "pattern.h"
#include "shm_api.h"

#include <opencv2/core.hpp>

#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace shm_ocr
{
struct VerifyOptions
{
    bool constrained = true;    /* run the constrained beam for fixed patterns */
    float pass_thresh = 0.90f;  /* mean char confidence for PASS */
    float reject_thresh = 0.60f; /* below this everything is REJECT */
    int beam_width = 12;
};

/* Verify one image against one pattern (parsed against the engine charset).
 * Returns false only on pipeline errors (fills *err); a 3-state verdict is
 * always written to `out` on success. Thread-safe (Engine is immutable). */
bool verify(const Engine &eng, const cv::Mat &bgr, const Pattern &pat, const VerifyOptions &opt,
            ShmVerifyResult &out, std::string *err);

/* ---- B13: embedding / template OCV (fixed font + layout products) ----
 *
 * Enrollment stores one L2-normalized line embedding per expected text in a
 * process-wide table (keyed by the upper-cased text). Verification embeds the
 * best-matching detected line and compares cosine similarity:
 *   PASS sim >= pass_thresh | REJECT no line or sim < reject_thresh | FAIL else
 * Requires a package with an embed_file stage (Engine::has_embed()). */
bool embed_enroll(const Engine &eng, const cv::Mat &bgr, const std::string &text, std::string *err);
bool embed_verify(const Engine &eng, const cv::Mat &bgr, const std::string &text,
                  float pass_thresh, float reject_thresh, ShmVerifyResult &out, std::string *err);
bool embed_save(const std::string &path, std::string *err);
bool embed_load(const std::string &path, std::string *err);
} // namespace shm_ocr

#endif