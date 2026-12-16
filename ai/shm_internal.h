#ifndef SHM_INTERNAL_H
#define SHM_INTERNAL_H

#include "shm_api.h"
#include <cstddef>

/* Private helpers shared between shm_api.cpp and the ai/ module.
 * NOT part of the public DLL ABI. */
namespace shm_internal
{
void set_last_error(const char *msg);

/* Resolved compute-device binding for one handle (C5). */
struct DeviceState
{
    int32_t mode = SHM_DEVICE_AUTO; /* requested mode: AUTO / CPU / GPU */
    int32_t gpu_index = 0;          /* GPU index when gpu_active (else 0) */
    bool gpu_active = false;        /* true when the warm-up succeeded on GPU */
};

/* Snapshot the device state of a handle (thread-safe). Returns false on bad handle. */
bool get_device_state(ShmHandle handle, DeviceState *out);

/* Resolve + warm up a device selection (C5; GPU runtime hook filled by C6/C8).
 *   mode SHM_DEVICE_AUTO : GPU if usable (warm-up ok), else CPU (never an error)
 *   mode SHM_DEVICE_CPU  : CPU, no probe side effects
 *   mode SHM_DEVICE_GPU  : requires usable GPU at index; SHM_ERR_DEVICE + why on failure
 * Returns SHM_OK, SHM_ERR_DEVICE or SHM_ERR_INVALID_ARG. */
int resolve_device(int32_t mode, int32_t index, bool *gpu_active, char *why, size_t why_cap);
} // namespace shm_internal

#endif
