/* ai/ort_runtime.cpp — CORE phase C6: ONNX Runtime (C API) session manager */
#include "ort_runtime.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <mutex>

#ifdef SHM_HAVE_ONNXRUNTIME
#include <onnxruntime_c_api.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#else
typedef struct OrtStatus OrtStatus;
typedef struct OrtEnv OrtEnv;
typedef struct OrtSession OrtSession;
typedef struct OrtAllocator OrtAllocator;
typedef int ONNXTensorElementDataType;
#endif

namespace shm_ai
{
namespace
{
#ifdef SHM_HAVE_ONNXRUNTIME

/* ONNX Runtime element types we convert (values mirror our TensorType). */
bool to_ort_type(TensorType t, ONNXTensorElementDataType &out)
{
    switch (t)
    {
    case TensorType::Float32: out = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; return true;
    case TensorType::UInt8:   out = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8; return true;
    case TensorType::Int8:    out = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;  return true;
    case TensorType::Int32:   out = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32; return true;
    case TensorType::Int64:   out = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; return true;
    }
    return false;
}

bool from_ort_type(ONNXTensorElementDataType t, TensorType &out)
{
    switch (t)
    {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: out = TensorType::Float32; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: out = TensorType::UInt8;   return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:  out = TensorType::Int8;    return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: out = TensorType::Int32;   return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: out = TensorType::Int64;   return true;
    default: return false;
    }
}

size_t type_size(TensorType t)
{
    switch (t)
    {
    case TensorType::Float32: return 4;
    case TensorType::UInt8:   return 1;
    case TensorType::Int8:    return 1;
    case TensorType::Int32:   return 4;
    case TensorType::Int64:   return 8;
    }
    return 0;
}

#if defined(_WIN32)
void ort_module_anchor() {}
typedef const OrtApiBase *(ORT_API_CALL *OrtGetApiBaseFn)(void);

/* Never rely on the default DLL search: Windows 11 ships an inbox
 * C:\Windows\System32\onnxruntime.dll (v1.17.x) which would shadow our pinned
 * runtime. Load the onnxruntime.dll bundled next to shm.dll explicitly and
 * pin its own directory for its dependency search (providers_shared.dll). */
HMODULE load_bundled_ort(std::string &err)
{
    HMODULE self = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(&ort_module_anchor), &self) ||
        !self)
    {
        err = "ONNX Runtime: GetModuleHandleEx failed";
        return nullptr;
    }
    char modpath[MAX_PATH] = {};
    if (!GetModuleFileNameA(self, modpath, MAX_PATH))
    {
        err = "ONNX Runtime: GetModuleFileName failed";
        return nullptr;
    }
    std::filesystem::path dll_path =
        std::filesystem::path(modpath).parent_path() / "onnxruntime.dll";
    HMODULE h = LoadLibraryExA(dll_path.string().c_str(), nullptr,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!h)
    {
        err = "ONNX Runtime: bundled onnxruntime.dll not loadable at '" + dll_path.string() + "'";
        return nullptr;
    }
    return h;
}
#endif

/* Process-lifetime ORT state: deliberately never destroyed (leaked singleton)
 * so cached sessions are never torn down in an unpredictable DLL-unload order. */
struct ProcessState
{
    const OrtApi *api = nullptr;
    OrtEnv *env = nullptr;
    bool ok = false;
    std::string init_error;
    std::mutex mtx;
    std::map<std::string, std::shared_ptr<const Model>> cache;
#if defined(_WIN32)
    HMODULE ort_dll = nullptr;
#endif
    std::string version;

    ProcessState()
    {
        try
        {
            const OrtApiBase *base = nullptr;
#if defined(_WIN32)
            ort_dll = load_bundled_ort(init_error);
            if (!ort_dll)
                return;
            auto get_base = reinterpret_cast<OrtGetApiBaseFn>(GetProcAddress(ort_dll, "OrtGetApiBase"));
            if (!get_base)
            {
                init_error = "ONNX Runtime: OrtGetApiBase not found in bundled onnxruntime.dll";
                return;
            }
            base = get_base();
#else
            base = OrtGetApiBase();
#endif
            if (!base)
            {
                init_error = "ONNX Runtime: OrtGetApiBase() returned NULL";
                return;
            }
            const char *ver = base->GetVersionString();
            version = ver ? ver : "";
            api = base->GetApi(ORT_API_VERSION);
            if (!api)
            {
                init_error = "ONNX Runtime: bundled DLL version '" + version +
                             "' does not support API version " + std::to_string(ORT_API_VERSION);
                return;
            }
            OrtStatus *st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "shm_vision", &env);
            if (st)
            {
                init_error = std::string("ONNX Runtime: CreateEnv failed: ") + api->GetErrorMessage(st);
                api->ReleaseStatus(st);
                api = nullptr;
                return;
            }
            ok = true;
        }
        catch (const std::exception &e)
        {
            init_error = std::string("ONNX Runtime: init exception: ") + e.what();
            api = nullptr;
            ok = false;
        }
        catch (...)
        {
            init_error = "ONNX Runtime: init unknown exception";
            api = nullptr;
            ok = false;
        }
    }
};

ProcessState &state()
{
    static ProcessState *s = new ProcessState();
    return *s;
}

void set_err(std::string *err, const std::string &msg)
{
    if (err)
        *err = msg;
}

bool check_status(const OrtApi *api, OrtStatus *st, std::string *err, const char *where)
{
    if (!st)
        return true;
    if (err)
        *err = std::string(where) + ": " + api->GetErrorMessage(st);
    api->ReleaseStatus(st);
    return false;
}

struct ValueList
{
    const OrtApi *api = nullptr;
    std::vector<OrtValue *> vals;
    ~ValueList()
    {
        if (api)
            for (OrtValue *v : vals)
                if (v)
                    api->ReleaseValue(v);
    }
};

#endif // SHM_HAVE_ONNXRUNTIME
} // namespace

Tensor Tensor::floats(const std::string &name, const std::vector<int64_t> &shape,
                      std::vector<float> data)
{
    Tensor t;
    t.name = name;
    t.type = TensorType::Float32;
    t.shape = shape;
    t.bytes.resize(data.size() * sizeof(float));
    if (!data.empty())
        std::memcpy(t.bytes.data(), data.data(), t.bytes.size());
    return t;
}

Tensor Tensor::u8(const std::string &name, const std::vector<int64_t> &shape,
                  const uint8_t *data, size_t count)
{
    Tensor t;
    t.name = name;
    t.type = TensorType::UInt8;
    t.shape = shape;
    t.bytes.resize(count);
    if (count && data)
        std::memcpy(t.bytes.data(), data, count);
    return t;
}

struct Model::Impl
{
#ifdef SHM_HAVE_ONNXRUNTIME
    const OrtApi *api = nullptr;
    OrtSession *session = nullptr;
    ~Impl()
    {
        if (api && session)
            api->ReleaseSession(session);
    }
#else
    int unused = 0;
#endif
};

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;

std::shared_ptr<const Model> Model::get_or_load(const std::string &model_path,
                                                const SessionParams &params, std::string *err)
{
    if (err)
        err->clear();
#ifdef SHM_HAVE_ONNXRUNTIME
    try
    {
        ProcessState &ps = state();
        if (!ps.ok)
        {
            set_err(err, ps.init_error.empty() ? "ONNX Runtime unavailable" : ps.init_error);
            return nullptr;
        }

        std::error_code ec;
        std::filesystem::path fs_path(model_path);
        if (!std::filesystem::exists(fs_path, ec) || ec)
        {
            set_err(err, "ONNX Runtime: model file not found: " + model_path);
            return nullptr;
        }
        std::filesystem::path abs = std::filesystem::absolute(fs_path, ec);
        if (ec)
            abs = fs_path;
        abs = abs.lexically_normal();
        const std::string key_path = abs.u8string();

        std::string key = key_path;
        key += "|it=" + std::to_string(params.intra_threads);
        key += "|et=" + std::to_string(params.inter_threads);
        key += "|opt=" + std::string(params.optimize_graphs ? "1" : "0");
        for (const auto &kv : params.options)
            key += "|" + kv.first + "=" + kv.second;

        std::lock_guard<std::mutex> lk(ps.mtx);
        auto it = ps.cache.find(key);
        if (it != ps.cache.end())
            return it->second;

        const OrtApi *api = ps.api;
        OrtSessionOptions *opts = nullptr;
        if (!check_status(api, api->CreateSessionOptions(&opts), err, "CreateSessionOptions"))
            return nullptr;
        struct OptGuard
        {
            const OrtApi *a;
            OrtSessionOptions *o;
            ~OptGuard()
            {
                if (o)
                    a->ReleaseSessionOptions(o);
            }
        } og{api, opts};

        if (params.intra_threads > 0)
        {
            if (!check_status(api, api->SetIntraOpNumThreads(opts, params.intra_threads), err,
                              "SetIntraOpNumThreads"))
                return nullptr;
        }
        if (params.inter_threads > 0)
        {
            if (!check_status(api, api->SetInterOpNumThreads(opts, params.inter_threads), err,
                              "SetInterOpNumThreads"))
                return nullptr;
        }
        const GraphOptimizationLevel gopt =
            params.optimize_graphs ? ORT_ENABLE_ALL : ORT_ENABLE_BASIC;
        if (!check_status(api, api->SetSessionGraphOptimizationLevel(opts, gopt), err,
                          "SetSessionGraphOptimizationLevel"))
            return nullptr;
        for (const auto &kv : params.options)
        {
            if (!check_status(api, api->AddSessionConfigEntry(opts, kv.first.c_str(), kv.second.c_str()),
                              err, "AddSessionConfigEntry"))
                return nullptr;
        }

        auto impl = std::make_unique<Impl>();
        impl->api = api;
        std::wstring wpath = abs.wstring();
        if (!check_status(api, api->CreateSession(ps.env, wpath.c_str(), opts, &impl->session), err,
                          "CreateSession"))
            return nullptr;
        if (!impl->session)
        {
            set_err(err, "ONNX Runtime: CreateSession returned NULL session");
            return nullptr;
        }

        OrtAllocator *alloc = nullptr;
        if (!check_status(api, api->GetAllocatorWithDefaultOptions(&alloc), err,
                          "GetAllocatorWithDefaultOptions"))
            return nullptr;

        size_t n_in = 0, n_out = 0;
        if (!check_status(api, api->SessionGetInputCount(impl->session, &n_in), err,
                          "SessionGetInputCount"))
            return nullptr;
        if (!check_status(api, api->SessionGetOutputCount(impl->session, &n_out), err,
                          "SessionGetOutputCount"))
            return nullptr;

        std::vector<std::string> in_names, out_names;
        in_names.reserve(n_in);
        out_names.reserve(n_out);
        for (size_t i = 0; i < n_in; ++i)
        {
            char *nm = nullptr;
            if (!check_status(api, api->SessionGetInputName(impl->session, i, alloc, &nm), err,
                              "SessionGetInputName"))
                return nullptr;
            in_names.emplace_back(nm ? nm : "");
            if (nm)
                alloc->Free(alloc, nm);
        }
        for (size_t i = 0; i < n_out; ++i)
        {
            char *nm = nullptr;
            if (!check_status(api, api->SessionGetOutputName(impl->session, i, alloc, &nm), err,
                              "SessionGetOutputName"))
                return nullptr;
            out_names.emplace_back(nm ? nm : "");
            if (nm)
                alloc->Free(alloc, nm);
        }

        auto model = std::shared_ptr<Model>(new Model(std::move(impl)));
        model->path_ = key_path;
        model->input_names_ = std::move(in_names);
        model->output_names_ = std::move(out_names);
        ps.cache[key] = model;
        return model;
    }
    catch (const std::exception &e)
    {
        set_err(err, std::string("ONNX Runtime: load exception: ") + e.what());
        return nullptr;
    }
    catch (...)
    {
        set_err(err, "ONNX Runtime: load unknown exception");
        return nullptr;
    }
#else
    (void)model_path;
    (void)params;
    set_err(err, "ONNX Runtime not available in this build (SHM_HAVE_ONNXRUNTIME not set)");
    return nullptr;
#endif
}

bool Model::run(const std::vector<Tensor> &inputs, std::vector<Tensor> &outputs, std::string *err) const
{
    if (err)
        err->clear();
#ifdef SHM_HAVE_ONNXRUNTIME
    try
    {
        outputs.clear();
        const Impl &im = *impl_;
        const OrtApi *api = im.api;
        if (!im.session)
        {
            set_err(err, "Model::run: no session");
            return false;
        }
        if (inputs.size() != input_names_.size())
        {
            set_err(err, "Model::run: expected " + std::to_string(input_names_.size()) +
                             " input(s), got " + std::to_string(inputs.size()));
            return false;
        }

        OrtMemoryInfo *mem_info = nullptr;
        struct MemGuard
        {
            const OrtApi *a;
            OrtMemoryInfo *m;
            ~MemGuard()
            {
                if (m)
                    a->ReleaseMemoryInfo(m);
            }
        } mg{api, nullptr};
        if (!check_status(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info),
                          err, "CreateCpuMemoryInfo"))
            return false;
        mg.m = mem_info;

        std::vector<const char *> in_name_ptrs;
        in_name_ptrs.reserve(input_names_.size());
        for (const auto &n : input_names_)
            in_name_ptrs.push_back(n.c_str());

        ValueList in_vals;
        in_vals.api = api;
        in_vals.vals.assign(inputs.size(), nullptr);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const Tensor &t = inputs[i];
            ONNXTensorElementDataType ot;
            if (!to_ort_type(t.type, ot))
            {
                set_err(err, "Model::run: unsupported input tensor type for input " + std::to_string(i));
                return false;
            }
            const size_t expect = type_size(t.type);
            int64_t count = 1;
            for (int64_t d : t.shape)
                count *= d;
            if (count < 0 || (size_t)count * expect != t.bytes.size())
            {
                set_err(err, "Model::run: input " + std::to_string(i) +
                                 " byte size does not match shape/type");
                return false;
            }
            void *data = const_cast<uint8_t *>(t.bytes.data());
            OrtValue *v = nullptr;
            if (!check_status(api, api->CreateTensorWithDataAsOrtValue(
                                       mem_info, data, t.bytes.size(), t.shape.data(),
                                       t.shape.size(), ot, &v),
                              err, "CreateTensorWithDataAsOrtValue"))
                return false;
            in_vals.vals[i] = v;
        }

        std::vector<const char *> out_name_ptrs;
        out_name_ptrs.reserve(output_names_.size());
        for (const auto &n : output_names_)
            out_name_ptrs.push_back(n.c_str());

        ValueList out_vals;
        out_vals.api = api;
        out_vals.vals.assign(output_names_.size(), nullptr);
        if (!check_status(api, api->Run(im.session, nullptr, in_name_ptrs.data(), in_vals.vals.data(),
                                        in_vals.vals.size(), out_name_ptrs.data(),
                                        out_vals.vals.size(), out_vals.vals.data()),
                          err, "Run"))
            return false;

        outputs.reserve(output_names_.size());
        for (size_t i = 0; i < output_names_.size(); ++i)
        {
            OrtValue *v = out_vals.vals[i];
            if (!v)
            {
                set_err(err, "Model::run: NULL output value " + std::to_string(i));
                return false;
            }
            OrtTensorTypeAndShapeInfo *tinfo = nullptr;
            if (!check_status(api, api->GetTensorTypeAndShape(v, &tinfo), err, "GetTensorTypeAndShape"))
                return false;
            struct InfoGuard
            {
                const OrtApi *a;
                OrtTensorTypeAndShapeInfo *t;
                ~InfoGuard()
                {
                    if (t)
                        a->ReleaseTensorTypeAndShapeInfo(t);
                }
            } ig{api, tinfo};

            ONNXTensorElementDataType ot = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            if (!check_status(api, api->GetTensorElementType(tinfo, &ot), err, "GetTensorElementType"))
                return false;
            TensorType tt;
            if (!from_ort_type(ot, tt))
            {
                set_err(err, "Model::run: unsupported output tensor element type " +
                                 std::to_string((int)ot));
                return false;
            }
            size_t ndim = 0;
            if (!check_status(api, api->GetDimensionsCount(tinfo, &ndim), err, "GetDimensionsCount"))
                return false;
            std::vector<int64_t> shape(ndim, 0);
            if (ndim > 0 && !check_status(api, api->GetDimensions(tinfo, shape.data(), ndim), err,
                                          "GetDimensions"))
                return false;
            size_t elem_count = 0;
            if (!check_status(api, api->GetTensorShapeElementCount(tinfo, &elem_count), err,
                              "GetTensorShapeElementCount"))
                return false;
            void *data = nullptr;
            if (!check_status(api, api->GetTensorMutableData(v, &data), err, "GetTensorMutableData"))
                return false;

            Tensor out;
            out.name = output_names_[i];
            out.type = tt;
            out.shape = std::move(shape);
            out.bytes.resize(elem_count * type_size(tt));
            if (!out.bytes.empty())
            {
                if (!data)
                {
                    set_err(err, "Model::run: NULL output data");
                    return false;
                }
                std::memcpy(out.bytes.data(), data, out.bytes.size());
            }
            outputs.push_back(std::move(out));
        }
        return true;
    }
    catch (const std::exception &e)
    {
        set_err(err, std::string("Model::run exception: ") + e.what());
        return false;
    }
    catch (...)
    {
        set_err(err, "Model::run unknown exception");
        return false;
    }
#else
    (void)inputs;
    (void)outputs;
    set_err(err, "ONNX Runtime not available in this build (SHM_HAVE_ONNXRUNTIME not set)");
    return false;
#endif
}

bool ort_available()
{
#ifdef SHM_HAVE_ONNXRUNTIME
    return state().ok;
#else
    return false;
#endif
}

std::string ort_version()
{
#ifdef SHM_HAVE_ONNXRUNTIME
    ProcessState &ps = state();
    if (ps.ok && ps.api)
        return ps.version;
#endif
    return std::string();
}

size_t ort_cache_size()
{
#ifdef SHM_HAVE_ONNXRUNTIME
    ProcessState &ps = state();
    std::lock_guard<std::mutex> lk(ps.mtx);
    return ps.cache.size();
#else
    return 0;
#endif
}
} // namespace shm_ai
