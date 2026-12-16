#ifndef SHM_AI_ORT_RUNTIME_H
#define SHM_AI_ORT_RUNTIME_H

/* ai/ort_runtime.h — CORE phase C6: shared ONNX Runtime session manager.
 *
 * Internal C++ API used by both Track A (code2d) and Track B (ocr). The C++
 * types here are ORT-free so consumers never need the ONNX Runtime include
 * path; all ORT calls live in ort_runtime.cpp behind the C API (no exceptions
 * cross the DLL boundary; all failures become error strings).
 *
 * Process-wide state:
 *   - one OrtEnv, created lazily on first use, never destroyed (process lifetime)
 *   - one cached session per (canonical model path + SessionParams); the same
 *     shared_ptr<const Model> is handed to every caller/handle, so both tracks
 *     share one ONNX Runtime instance and one loaded model per process.
 *   - Model::run() is const and thread-safe: any number of workers may call it
 *     concurrently on the same Model (ORT sessions support concurrent Run; all
 *     input/output OrtValues are per call).
 */

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace shm_ai
{
/* Element type values match ONNX TensorProto / ONNXTensorElementDataType. */
enum class TensorType : int32_t
{
    Float32 = 1,
    UInt8 = 2,
    Int8 = 3,
    Int32 = 6,
    Int64 = 7,
};

struct Tensor
{
    std::string name;            /* filled by Model::run for outputs */
    TensorType type = TensorType::Float32;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;  /* raw little-endian element data */

    static Tensor floats(const std::string &name, const std::vector<int64_t> &shape,
                         std::vector<float> data);
    static Tensor u8(const std::string &name, const std::vector<int64_t> &shape,
                     const uint8_t *data, size_t count);
};

/* Default bounded CUDA BFC arena per session (1 GiB). */
const uint64_t kDefaultGpuMemLimitBytes = 1024ull * 1024ull * 1024ull;

struct SessionParams
{
    int32_t intra_threads = 0;          /* 0 = ORT default */
    int32_t inter_threads = 0;          /* 0 = ORT default */
    bool optimize_graphs = true;        /* ORT_ENABLE_ALL vs ORT_ENABLE_BASIC */
    std::map<std::string, std::string> options; /* extra ORT session config entries */

    /* C8 CUDA execution provider (GPU). false = CPU-only session that never
     * touches CUDA/cuDNN. When true the session is created with a bounded
     * CUDA arena (kSameAsRequested, gpu_mem_limit_bytes, heuristic cuDNN algo
     * search, no CUDA graph) after lazily preloading the pinned GPU pack. */
    bool use_cuda = false;
    int32_t cuda_device_id = 0;
    uint64_t gpu_mem_limit_bytes = kDefaultGpuMemLimitBytes; /* 0 = default 1 GiB */
};

class Model
{
public:
    /* Load (or return the cached) session for model_path.
     * Thread-safe. On failure returns nullptr and fills *err (if non-null). */
    static std::shared_ptr<const Model> get_or_load(const std::string &model_path,
                                                    const SessionParams &params,
                                                    std::string *err);

    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    const std::string &path() const { return path_; }
    const std::vector<std::string> &input_names() const { return input_names_; }
    const std::vector<std::string> &output_names() const { return output_names_; }

    /* inputs are matched by position to input_names().
     * On success fills outputs (one per output_names() entry, same order).
     * Thread-safe / const. Returns false and fills *err on failure. */
    bool run(const std::vector<Tensor> &inputs, std::vector<Tensor> &outputs,
             std::string *err) const;

private:
    struct Impl;
    explicit Model(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
    std::string path_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
};

/* Runtime status (pure, thread-safe, no side effects beyond lazy init). */
bool ort_available();
std::string ort_version();

/* True when the loaded ONNX Runtime build exposes CUDAExecutionProvider.
 * Cheap; does not load the CUDA provider DLL or create a CUDA context. */
bool ort_has_cuda_provider();

/* C8: one-time CUDA warm-up on device_id. Lazily preloads the pinned GPU pack,
 * creates a tiny embedded-model CUDA session with the production bounded-arena
 * profile and verifies one inference. Called from shm_set_device(), never per
 * frame. Returns false and fills *err on any failure. */
bool warmup_cuda(int32_t device_id, std::string *err);

/* Number of live cached sessions (diagnostics/tests). */
size_t ort_cache_size();
} // namespace shm_ai

#endif
