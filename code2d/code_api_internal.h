#ifndef SHM_CODE2D_API_INTERNAL_H
#define SHM_CODE2D_API_INTERNAL_H
/*
 * code2d/code_api_internal.h — shared internal helpers for the public
 * shm_code_* C API adapters.  NOT part of the DLL ABI.
 */

#include "code_decode.h"
#include "code_pipeline.h"

#include <cstdint>
#include <memory>
#include <string>

namespace shm_code2d
{

/*
 * Translate the public shm_code_decode/shm_code_verify flag bitfield and
 * max_results into DecodeOptions.  Returns false and sets *error to a static
 * message on invalid flags or max_results.  When non-null, *ai and *ai_only
 * receive the SHM_CODE_FLAG_AI / SHM_CODE_FLAG_AI_ONLY state (AI_ONLY
 * implies ai).
 */
bool parse_decode_flags(int32_t flags, int32_t max_results, DecodeOptions *opts,
                        const char **error, bool *ai = nullptr, bool *ai_only = nullptr);

/*
 * Build the A12 AI stage for one public API call (shm_code_decode /
 * shm_code_grade): resolve the handle's code2d model package, its detector
 * config and ONNX file, and the shared cached ORT session.  Returns SHM_OK or
 * SHM_ERR_MODEL (explicit failure — an AI request never silently falls back).
 * Defined in code_api.cpp.
 */
int make_ai_pipeline(ShmHandle handle, const DecodeOptions &decode_opts, bool ai_only,
                     std::unique_ptr<shm_code2d_pipeline::IDetector> *detector,
                     shm_code2d_pipeline::PipelineOptions *popts, std::string *msg);

} // namespace shm_code2d

#endif /* SHM_CODE2D_API_INTERNAL_H */
