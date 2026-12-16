#ifndef SHM_INTERNAL_H
#define SHM_INTERNAL_H

/* Private helpers shared between shm_api.cpp and the ai/ module.
 * NOT part of the public DLL ABI. */
namespace shm_internal
{
void set_last_error(const char *msg);
}

#endif
