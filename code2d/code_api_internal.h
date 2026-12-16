#ifndef SHM_CODE2D_API_INTERNAL_H
#define SHM_CODE2D_API_INTERNAL_H
/*
 * code2d/code_api_internal.h — shared internal helpers for the public
 * shm_code_* C API adapters.  NOT part of the DLL ABI.
 */

#include "code_decode.h"

#include <cstdint>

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

} // namespace shm_code2d

#endif /* SHM_CODE2D_API_INTERNAL_H */
