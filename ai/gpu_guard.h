#ifndef SHM_AI_GPU_GUARD_H
#define SHM_AI_GPU_GUARD_H

/* ai/gpu_guard.h — CORE phase C9: GPU safety guardrails.
 *
 * Free-VRAM threshold guard: the GPU inference path is refused when the GPU
 * has less free memory than the configured reserve, so a busy/OOM-prone GPU
 * degrades cleanly to CPU instead of failing mid-inference. The default
 * reserve is kGpuMinFreeVramMb (1024 MiB); stations can tune it with the
 * environment variable SHM_GPU_MIN_FREE_MB (decimal MiB, 0 disables the
 * guard). Unknown free VRAM (NVML unavailable) is treated as unsafe and
 * refuses the GPU path.
 */

#include <cstdint>
#include <string>

namespace shm_ai
{
const uint64_t kGpuMinFreeVramMb = 1024;

/* Effective threshold in MiB (env override SHM_GPU_MIN_FREE_MB; 0 = disabled;
 * unparsable/negative values fall back to the default). */
uint64_t gpu_min_free_vram_mb();

/* True when free_mb (NVML free VRAM for the GPU, 0 = unknown/unavailable)
 * satisfies the threshold. On refusal fills *detail with a human-readable
 * reason. */
bool check_free_vram_guard(uint64_t free_mb, std::string *detail);

} // namespace shm_ai

#endif
