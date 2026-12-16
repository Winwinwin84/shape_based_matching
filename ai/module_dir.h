#ifndef SHM_AI_MODULE_DIR_H
#define SHM_AI_MODULE_DIR_H

/* ai/module_dir.h — directory of the current module (CORE C7/C8 helper).
 * Shared by the model loader and the CUDA pack loader so both resolve bundled
 * resources relative to the same module directory (shm.dll when linked into
 * the DLL, the test executable when compiled into a test). UTF-8 path. */

#include <string>

namespace shm_ai
{
std::string module_dir();
} // namespace shm_ai

#endif
