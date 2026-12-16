#ifndef SHM_API_H
#define SHM_API_H
/*
 * shm_api.h — flat C API for HALCON-style shape-based matching, callable from
 * LabVIEW's Call Library Function Node.
 *
 * Threading model:
 *   - One handle can be shared by many threads.
 *   - shm_find() is safe to call concurrently from any number of threads
 *     (read-only access to trained templates).
 *   - shm_add_template()/shm_load()/shm_clear() take an exclusive lock: they
 *     serialize against concurrent shm_find() calls internally, but for
 *     deterministic behavior train/load once at startup, then only find().
 *
 * All functions return SHM_OK (0) or a negative error code and never let a
 * C++ exception cross the DLL boundary. Call shm_last_error() for details.
 *
 * Images: 8-bit grayscale, row-major. `step` is the byte distance between
 * rows (pass 0 for tightly packed arrays; IMAQ mono8 images are packed).
 * Pixel buffers are wrapped zero-copy when no alignment padding is needed.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define SHM_CALL __stdcall
#ifdef SHM_BUILDING_DLL
#define SHM_EXPORT __declspec(dllexport)
#else
#define SHM_EXPORT __declspec(dllimport)
#endif
#else
#define SHM_CALL
#define SHM_EXPORT
#endif

/* Opaque instance handle. Valid until shm_destroy(). */
typedef void* ShmHandle;

/* Return codes */
#define SHM_OK 0
#define SHM_ERR_INVALID_HANDLE (-1)
#define SHM_ERR_INVALID_ARG (-2)
#define SHM_ERR_TRAIN_FAILED (-3)   /* no features could be extracted from template */
#define SHM_ERR_IO (-4)             /* save/load failure */
#define SHM_ERR_NOT_TRAINED (-5)    /* find() called on a handle with no templates */
#define SHM_ERR_INTERNAL (-6)       /* unexpected internal error (see shm_last_error) */
#define SHM_ERR_MODEL (-7)          /* model/config missing, invalid or version mismatch */
#define SHM_ERR_UNSUPPORTED (-8)    /* option or format not supported by this build */
#define SHM_ERR_DEVICE (-9)         /* requested device unavailable or init failed */
#define SHM_ERR_BUFFER_TOO_SMALL (-10) /* caller-provided output buffer too small */

/*
 * Create an empty matcher instance.
 * Returns NULL only on allocation failure.
 */
SHM_EXPORT ShmHandle SHM_CALL shm_create(void);

/* Destroy an instance. Safe even if other threads are inside shm_find():
 * in-flight calls finish on a still-valid object. */
SHM_EXPORT void SHM_CALL shm_destroy(ShmHandle handle);

/*
 * Train one model: generate rotated/scaled template variants and extract
 * edge features from each.
 *
 * gray, mask   : 8-bit images of size width x height. mask may be NULL
 *                (whole template is the object). Non-zero mask pixels mark
 *                the object region.
 * step         : row stride in bytes of gray and mask, 0 = width.
 * angle_start, angle_extent, angle_step : degrees. angle_extent 0 => single
 *                angle (angle_start). Extent may be negative (step is applied
 *                in the direction of the extent). Endpoints are inclusive.
 *                angle_step <= 0 selects the default of 15 degrees.
 * scale_min, scale_max, scale_step : scale_min <= 0 => single scale of 1.0.
 *                Endpoints inclusive. scale_step <= 0 selects 0.5.
 * num_features : number of edge features per template, 0 = library default.
 *                More features = more accurate, slower. 64..256 typical.
 * class_id     : name of this model, e.g. "part_a". Must be unique per model.
 *
 * Returns SHM_OK, or SHM_ERR_TRAIN_FAILED if no template could be extracted
 * (template too small / too little edge content).
 */
SHM_EXPORT int SHM_CALL shm_add_template(ShmHandle handle,
                                         const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                         const uint8_t* mask /* nullable */,
                                         float angle_start, float angle_extent, float angle_step,
                                         float scale_min, float scale_max, float scale_step,
                                         int32_t num_features, const char* class_id);

/*
 * Serialize all trained models to a single YAML file, and load them back.
 * Loading replaces everything currently in the instance.
 */
SHM_EXPORT int SHM_CALL shm_save(ShmHandle handle, const char* path);
SHM_EXPORT int SHM_CALL shm_load(ShmHandle handle, const char* path);

/* Remove all trained models. */
SHM_EXPORT int SHM_CALL shm_clear(ShmHandle handle);

/* Number of templates trained for a class (empty/NULL class_id = total).
 * Returns a negative error code on bad arguments. */
SHM_EXPORT int SHM_CALL shm_num_templates(ShmHandle handle, const char* class_id /* nullable */);

/*
 * Find instances of all (or one) trained model(s) in a scene image.
 * Thread-safe: any number of threads may call this concurrently on the same
 * handle. Results are written into caller-provided arrays of length
 * max_matches, sorted by score descending. *out_count receives the number of
 * results written (may be 0).
 *
 * gray, step   : as in shm_add_template.
 * class_id     : restrict search to one model; NULL or "" = all models.
 * min_score    : minimum match score, 0..100 (e.g. 90).
 * max_matches  : capacity of the output arrays, > 0.
 * max_overlap  : non-maximum suppression. Two matches whose rotated template
 *                rectangles overlap by more than this fraction of the smaller
 *                rectangle are considered duplicates; the lower-scoring one
 *                is dropped. 0.5 is a good default; 0 disables suppression.
 * xs, ys       : center of the matched object in scene pixel coordinates
 *                (0-based, pixel centers), corresponding to the center of the
 *                template image passed to shm_add_template.
 * angles       : degrees, same convention as angle_start.
 * scales       : scale factor relative to the template image.
 * scores       : match score, min_score..100.
 */
SHM_EXPORT int SHM_CALL shm_find(ShmHandle handle,
                                 const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                 const char* class_id /* nullable */,
                                 float min_score, int32_t max_matches, float max_overlap,
                                 double* xs, double* ys, double* angles, double* scales, double* scores,
                                 int32_t* out_count);

/* Human-readable message for the most recent error on this thread. */
SHM_EXPORT const char* SHM_CALL shm_last_error(void);

/*
 * Set the number of worker threads the library may use inside one shm_find()
 * (process-wide). Default is 4. Useful when LabVIEW itself already runs N
 * parallel workers: set 1 to avoid oversubscription. Clamped to
 * [1, number of CPU cores]. Call at startup before any finds.
 * n <= 0 means "restore default (4)".
 */
SHM_EXPORT int SHM_CALL shm_set_num_threads(int32_t n);

/*
 * Tune the search pyramid for this instance. Call after shm_create() and
 * before shm_add_template()/shm_load().
 *
 * pyramid_depth    2 (default): search at 1/8 resolution, refine at full res.
 *                  3: adds a 1/16-resolution pass. Only helps when the object
 *                  is small relative to the scene (large templates score too
 *                  noisily at 1/16). Scenes must be at least 128x128.
 *
 * The setting is stored with shm_save() and restored by shm_load().
 */
SHM_EXPORT int SHM_CALL shm_set_config(ShmHandle handle, int32_t pyramid_depth);

/*
 * Enable sub-pixel refinement of the reported centre (default off). After the
 * integer match is found, a parabola is fitted to the response surface around
 * it to estimate a continuous (x, y) offset, typically reducing position error
 * from ~0.5 px to ~0.1-0.3 px. Angle and scale remain at the trained template
 * resolution. Adds negligible time. Call any time (per-instance, not stored in
 * the model file). enable: 0 = off, non-zero = on.
 */
SHM_EXPORT int SHM_CALL shm_set_subpixel(ShmHandle handle, int32_t enable);

/*
 * Relax the score gate at the lowest (coarse) pyramid level only (opt-in).
 * factor: 0.3..1.0 inclusive, default 1.0 = full min_score at every level
 * (current behaviour). Coarse-level scores are systematically lower than
 * full-resolution scores, so a genuine object may be dropped by the coarse
 * pass before level-0 refinement ever sees it; factors < 1.0 let those
 * candidates through. Every returned match still passes the FULL min_score
 * at level 0, so relaxation can only add candidates, never lower quality.
 * Call any time (per-instance, not stored in the model file; re-applied
 * automatically after shm_load/shm_clear).
 */
SHM_EXPORT int SHM_CALL shm_set_score_relax(ShmHandle handle, float factor);

/* ======================================================================
 * Vision module conventions (code2d + OCR/OCV)  — CODE_OCR_ROADMAP.md
 * ======================================================================
 * Function namespaces (all __stdcall, flat C, no exceptions across DLL):
 *   shm_runtime_*  shared CORE: runtime probe, device selection (both tracks)
 *   shm_code_*     Track A: shm_code_decode, shm_code_grade, shm_code_verify
 *   shm_ocr_*      Track B: shm_ocr_read, shm_ocr_verify
 * Existing shm_* (matching) functions are unchanged.
 *
 * Common rules:
 *   - Images are 8-bit grayscale, row-major, as for shm_find (IMAQ mono8
 *     pixel pointer or packed U8 array). step = 0 means tightly packed.
 *   - A decode/read call that finds nothing is NOT an error: it returns
 *     SHM_OK with *out_count == 0. Negative returns are reserved for real
 *     failures (bad args, model load, buffer too small, internal, ...).
 *   - Output arrays + counts follow shm_find: caller pre-allocates capacity
 *     max_results, library writes <= max_results entries sorted by confidence
 *     descending, *out_count receives the number written.
 *
 * String-buffer contract (variable-length text outputs):
 *   Caller provides a contiguous byte buffer of
 *       max_results * SHM_TEXT_STRIDE  bytes
 *   The library writes each result as a NUL-terminated string at slot
 *       text_buf + i * SHM_TEXT_STRIDE   (i = 0 .. out_count-1)
 *   and zero-fills the remainder of each slot. Text is ASCII/UTF-8.
 *   If any output string (including its NUL terminator) does not fit in
 *   SHM_TEXT_STRIDE bytes, the call returns SHM_ERR_BUFFER_TOO_SMALL and
 *   *out_count is 0 (caller may then retry with a larger stride if the API
 *   accepts one, or the payload is rejected as out of contract).
 *   LabVIEW: allocate a pre-sized U8 array of max_results * SHM_TEXT_STRIDE
 *   bytes and pass its data pointer ("Array Data Pointer" / Initialize Array).
 *
 * Unified verification result (shared by shm_code_verify and shm_ocr_verify):
 *   state         SHM_VERIFY_PASS   read and matches the expected pattern
 *                 SHM_VERIFY_FAIL   read clearly, does NOT match the pattern
 *                 SHM_VERIFY_REJECT could not read with confidence (quality)
 *   score         0..100 similarity/match score of the best match
 *   length        number of characters compared (0 if unreadable)
 *   mismatch_count / first_mismatch  positional differences vs pattern
 *                 (first_mismatch is 0-based, -1 when none)
 *   expected/actual  NUL-terminated strings (actual is the read text; may be
 *                 empty on REJECT)
 *   'expected' stores the pattern that was verified against; '*' and '?'
 *   wildcards are expanded against 'actual' before comparison so per-position
 *   mismatch indices refer to the compared string positions.
 *   Layout is fixed and naturally aligned (no compiler padding; see
 *   static_assert in this header). 1044 bytes. LabVIEW reads it via a
 *   flattened top-level cluster or a byte buffer + field offsets.
 *
 * Device selection modes (shm_runtime_*):
 *   SHM_DEVICE_AUTO  auto-detect: GPU if usable, else CPU (default)
 *   SHM_DEVICE_CPU   force CPU (bit-reproducible on every machine)
 *   SHM_DEVICE_GPU   use GPU index selected via API device_index parameter
 *                    (valid only when shm_runtime_info reports it usable;
 *                    open failure returns SHM_ERR_DEVICE instead of silently
 *                    falling back when explicitly requested)
 * ====================================================================== */

#define SHM_TEXT_STRIDE 512
#define SHM_VERSION_STRING "shm vision-core 1" /* bumped only when conventions change */

#define SHM_DEVICE_AUTO 0
#define SHM_DEVICE_CPU 1
#define SHM_DEVICE_GPU 2

#define SHM_VERIFY_PASS 0
#define SHM_VERIFY_FAIL 1
#define SHM_VERIFY_REJECT 2

typedef struct ShmVerifyResult
{
    int32_t state;          /* SHM_VERIFY_* (offset 0) */
    float score;            /* 0..100 match confidence (offset 4) */
    int32_t length;         /* characters compared (offset 8) */
    int32_t mismatch_count; /* positional differences (offset 12) */
    int32_t first_mismatch; /* 0-based position, -1 if none (offset 16) */
    char expected[SHM_TEXT_STRIDE]; /* pattern / expected payload (offset 20) */
    char actual[SHM_TEXT_STRIDE];   /* read / decoded text (offset 532) */
} ShmVerifyResult;

/* ---- Runtime probe (CORE C4) ----------------------------------------- */

#define SHM_RUNTIME_MAX_GPUS 8
#define SHM_RUNTIME_GPU_NAME_LEN 64
#define SHM_RUNTIME_DRIVER_LEN 32
#define SHM_RUNTIME_EP_LEN 32
#define SHM_RUNTIME_REASON_LEN 128

typedef struct ShmGpuInfo
{
    char name[SHM_RUNTIME_GPU_NAME_LEN]; /* e.g. "NVIDIA GeForce RTX 4060 Laptop GPU" */
    int32_t compute_major;               /* compute capability, e.g. 8 */
    int32_t compute_minor;               /* e.g. 9 */
    uint64_t total_vram_mb;              /* device memory, MiB (0 if unknown) */
    uint64_t free_vram_mb;               /* free device memory, MiB (0 if unknown) */
} ShmGpuInfo;

typedef struct ShmRuntimeInfo
{
    int32_t has_nvidia_gpu;          /* 1 if nvcuda.dll usable and >=1 CUDA device */
    int32_t gpu_count;               /* 0..SHM_RUNTIME_MAX_GPUS */
    int32_t gpu_inference_available; /* 1 if a GPU inference runtime is usable right now */
    int32_t active_device;           /* SHM_DEVICE_CPU or SHM_DEVICE_GPU (what AUTO would pick) */
    int32_t active_gpu_index;        /* -1 when active_device == SHM_DEVICE_CPU */
    char driver_version[SHM_RUNTIME_DRIVER_LEN]; /* e.g. "551.86" */
    char active_ep[SHM_RUNTIME_EP_LEN];          /* execution provider name: "cpu", "cuda", ... */
    char fallback_reason[SHM_RUNTIME_REASON_LEN];/* "" when GPU active, else why not */
    ShmGpuInfo gpus[SHM_RUNTIME_MAX_GPUS];
} ShmRuntimeInfo;

/*
 * Probe acceleration devices (no handle required, thread-safe, callable before
 * shm_create). Never throws, never fails hard: fills *out_info with zeros /
 * gpu_count=0 / active_device=SHM_DEVICE_CPU + a fallback_reason on CPU-only
 * machines where nvcuda.dll is absent. Requires only the NVIDIA display
 * driver (no CUDA toolkit); never creates a CUDA context.
 * Returns SHM_OK or SHM_ERR_INVALID_ARG (out_info == NULL).
 */
SHM_EXPORT int SHM_CALL shm_runtime_info(ShmRuntimeInfo* out_info);

/*
 * Select the compute device for the AI-enhanced vision modules (2D decode,
 * OCR/OCV) on this handle. Shape matching (shm_find) always stays on CPU.
 *
 * Per-instance, callable any time, NOT stored in model files; the selection
 * survives shm_load()/shm_clear(). Default after shm_create(): SHM_DEVICE_AUTO
 * (GPU used only when the GPU inference runtime is usable, else CPU).
 *
 *   mode         SHM_DEVICE_AUTO (0): GPU if usable, silently falls back to
 *                CPU — never fails because of a missing/unusable GPU.
 *                SHM_DEVICE_CPU  (1): force CPU (bit-reproducible).
 *                SHM_DEVICE_GPU  (2): require GPU `device_index`; returns
 *                SHM_ERR_DEVICE and leaves the previous selection untouched
 *                if the GPU, index, or inference runtime is unusable.
 *   device_index 0-based GPU index; used only for SHM_DEVICE_GPU (must be
 *                < ShmRuntimeInfo.gpu_count), ignored otherwise.
 *
 * Warm-up (session/runtime initialization) happens inside this call when a
 * GPU is selected, never inside a per-frame decode/OCR call.
 */
SHM_EXPORT int SHM_CALL shm_set_device(ShmHandle handle, int32_t mode, int32_t device_index);

/* ---- Versioned model package loader (CORE C7) -------------------------- */
/*
 * Shared by Track A (code2d) and Track B (ocr). A model package is a
 * directory containing "manifest.json" plus the files it lists:
 *
 *   <model_dir>/manifest.json
 *   <model_dir>/<file listed in manifest.json> ...
 *
 * Manifest schema 1 (UTF-8 JSON object):
 *   {
 *     "schema": 1,                  required integer (current schema = 1)
 *     "kind": "code2d" | "ocr",     required string (SHM_MODEL_KIND_*)
 *     "name": "chip-ocr-v1",        required non-empty, <= 63 bytes
 *     "version": "1.0.0",           required non-empty, <= 31 bytes
 *     "min_runtime": 1,             optional integer >= 1 (default 1; must be
 *                                   <= SHM_MODEL_RUNTIME_VERSION)
 *     "files": [                    required non-empty array
 *       { "path": "rec.onnx",       required relative path (no .., no drive)
 *         "sha256": "<64 hex>",     required SHA-256 of the file
 *         "size": 123456 }          required exact byte size
 *     ],
 *     "config": { ... }             optional object, free-form model config
 *   }
 * Unknown top-level keys are ignored for forward compatibility. Validation
 * checks the manifest, every listed file's presence, size and SHA-256, and
 * that config/name/version are well-formed.
 *
 * Default package location (when model_dir is NULL or ""):
 *   <directory of shm.dll>/models/code2d   or   .../models/ocr
 *
 * Errors: SHM_ERR_MODEL for missing/invalid manifest, wrong kind, missing
 * file, size/checksum mismatch, bad paths; SHM_ERR_UNSUPPORTED when the
 * manifest schema or min_runtime is newer than this build supports;
 * SHM_ERR_INVALID_ARG / SHM_ERR_INVALID_HANDLE for bad arguments.
 * Human-readable reason is always available from shm_last_error().
 */

#define SHM_MODEL_KIND_ANY 0     /* validate/expected-kind wildcard only */
#define SHM_MODEL_KIND_CODE2D 1
#define SHM_MODEL_KIND_OCR 2

#define SHM_MODEL_SCHEMA_VERSION 1  /* manifest schema this build understands */
#define SHM_MODEL_RUNTIME_VERSION 1 /* min_runtime ceiling of this build */

#define SHM_MODEL_NAME_LEN 64
#define SHM_MODEL_VERSION_LEN 32
#define SHM_MODEL_PATH_LEN 512
#define SHM_MODEL_SHA256_LEN 65 /* 64 hex chars + NUL */

typedef struct ShmModelInfo
{
    int32_t kind;                               /* offset 0: SHM_MODEL_KIND_* */
    int32_t schema_version;                     /* offset 4: manifest schema */
    int32_t file_count;                         /* offset 8: verified files */
    int32_t reserved;                           /* offset 12: 0 */
    char name[SHM_MODEL_NAME_LEN];              /* offset 16: manifest name */
    char version[SHM_MODEL_VERSION_LEN];        /* offset 80: manifest version */
    char dir[SHM_MODEL_PATH_LEN];               /* offset 112: canonical dir */
    char manifest_sha256[SHM_MODEL_SHA256_LEN]; /* offset 624: manifest.json digest */
} ShmModelInfo;

/*
 * Validate a model package without a handle (startup / diagnostics).
 * model_dir: package directory (NULL or "" = default location for
 *            expected_kind; not allowed when expected_kind is ANY).
 * expected_kind: SHM_MODEL_KIND_ANY (0), SHM_MODEL_KIND_CODE2D (1) or
 *            SHM_MODEL_KIND_OCR (2). A mismatch with manifest kind is
 *            SHM_ERR_MODEL. Fills *out_info on success (zeroed on failure).
 * Returns SHM_OK or a negative error code; reason in shm_last_error().
 * Thread-safe; may be called before shm_create().
 */
SHM_EXPORT int SHM_CALL shm_runtime_validate_model(const char* model_dir,
                                                   int32_t expected_kind,
                                                   ShmModelInfo* out_info);

/*
 * Validate and register a model package for AI modules on this handle.
 * kind: SHM_MODEL_KIND_CODE2D or SHM_MODEL_KIND_OCR (ANY is rejected).
 * model_dir: package directory; NULL or "" selects the default location
 *            (<shm.dll dir>/models/<kind>).
 * On success the previous package of the same kind is replaced; packages of
 * the other kind are untouched. On failure the previous package stays.
 * The registration persists across shm_load()/shm_clear() (shape matching
 * model files do not affect AI model packages). Thread-safe.
 * Returns SHM_OK or a negative error code; reason in shm_last_error().
 */
SHM_EXPORT int SHM_CALL shm_runtime_load_model(ShmHandle handle, int32_t kind,
                                               const char* model_dir);

/*
 * Query the model package currently registered on this handle for kind.
 * Fills *out_info (zeroed if none). Returns SHM_OK, SHM_ERR_MODEL when no
 * package of that kind is registered, or invalid handle/arg/kind errors.
 */
SHM_EXPORT int SHM_CALL shm_runtime_get_model(ShmHandle handle, int32_t kind,
                                              ShmModelInfo* out_info);

/* =========================================================================
 * Track B - OCR on IC chip markings (shm_ocr_*, phase B8).
 *
 * Requires an OCR model package on the handle (shm_runtime_load_model with
 * SHM_MODEL_KIND_OCR). Calling shm_ocr_read without one returns SHM_ERR_MODEL:
 * there is deliberately no silent fallback to a non-AI path.
 * ========================================================================= */

#define SHM_OCR_MAX_LINES 16   /* capacity of ShmOcrResult.lines */
#define SHM_OCR_TEXT_LEN 48    /* bytes per line text incl. NUL */

typedef struct ShmOcrLine
{
    char text[SHM_OCR_TEXT_LEN]; /* offset 0: NUL-terminated, model charset */
    float quad[8];               /* offset 48: TL,TR,BR,BL corners, source px */
    float conf;                  /* offset 80: mean char confidence 0..1 */
    int32_t reserved;            /* offset 84: 0 */
} ShmOcrLine;                    /* 88 bytes */

typedef struct ShmOcrResult
{
    int32_t line_count;          /* offset 0: lines written (<= SHM_OCR_MAX_LINES) */
    int32_t flags;               /* offset 4: reserved, 0 */
    ShmOcrLine lines[SHM_OCR_MAX_LINES];
} ShmOcrResult;                  /* 1416 bytes */

/*
 * Read text lines from an 8-bit image (AI OCR pipeline: text-line detection
 * + CTC recognition). gray/step: as in shm_find (step 0 = width). The whole
 * image is searched; pass a sub-buffer + step to restrict to an ROI, and
 * offset the returned quads yourself.
 *
 * Lines are sorted top->bottom, left->right; at most SHM_OCR_MAX_LINES are
 * returned (extra detections dropped). line_count 0 with SHM_OK means
 * "no text found" - never an error by itself.
 *
 * Returns SHM_OK, SHM_ERR_MODEL (no OCR package), SHM_ERR_UNSUPPORTED
 * (build without ONNX Runtime), invalid handle/arg, or SHM_ERR_INTERNAL
 * (pipeline failure; details via shm_last_error()).
 * Thread-safe: any number of threads may call this on the same handle.
 */
SHM_EXPORT int SHM_CALL shm_ocr_read(ShmHandle handle,
                                     const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                     ShmOcrResult* out);

/* ---- OCV (B11-B14): verify marks against an expected pattern ---- */

#define SHM_OCV_FLAG_TEXT_ONLY 0x0001u  /* skip the constrained CTC beam (text match only) */
#define SHM_OCV_FLAG_CONFUSABLE 0x0002u /* treat 0/O 1/I 5/S 8/B as equivalent */

/*
 * Verify the text lines in an image against an expected pattern (OCV).
 * Pattern language (see ocr/pattern.h): literals, '?' any char, '*' zero or
 * more chars, classes like [A-Z0-9#-]; upper-cased, must fit the model
 * charset. The best-scoring detected line is verified.
 *
 * flags: 0 = defaults (constrained CTC beam on, confusable policy off).
 *        SHM_OCV_FLAG_TEXT_ONLY disables the constrained beam;
 *        SHM_OCV_FLAG_CONFUSABLE enables the confusable-character policy.
 * pass_thresh / reject_thresh: mean per-character confidence (0..1) gates
 * for PASS and against REJECT; <= 0 selects defaults (0.90 / 0.60).
 * reject_thresh must be <= pass_thresh.
 *
 * out receives the unified ShmVerifyResult: state PASS/FAIL/REJECT, score
 * 0..100, length, positional mismatch info, expected (pattern) and actual
 * (decoded text). Same error codes as shm_ocr_read; a bad pattern returns
 * SHM_ERR_INVALID_ARG. Thread-safe on a shared handle.
 */
SHM_EXPORT int SHM_CALL shm_ocr_verify(ShmHandle handle,
                                       const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                       const char* pattern, uint32_t flags,
                                       float pass_thresh, float reject_thresh,
                                       ShmVerifyResult* out);

/* ---- B13 embedding/template OCV (fixed font + layout products) ----
 *
 * Enroll one or more reference images per expected text (shm_ocr_ocv_train),
 * then verify production marks against the enrolled glyph appearance
 * (shm_ocr_ocv_verify) using a learned line embedding + cosine similarity:
 * PASS sim >= pass_thresh, REJECT sim < reject_thresh or nothing found,
 * FAIL in between. Requires a model package with an embed stage; otherwise
 * SHM_ERR_MODEL. Enrollments are process-wide (shared by all handles) and can
 * be persisted with shm_ocr_ocv_save / reloaded with shm_ocr_ocv_load
 * (binary file, "SHMOCV1" format). Thresholds <= 0 select 0.90 / 0.60. */
SHM_EXPORT int SHM_CALL shm_ocr_ocv_train(ShmHandle handle,
                                          const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                          const char* text);
SHM_EXPORT int SHM_CALL shm_ocr_ocv_verify(ShmHandle handle,
                                           const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                           const char* text, float pass_thresh, float reject_thresh,
                                           ShmVerifyResult* out);
SHM_EXPORT int SHM_CALL shm_ocr_ocv_save(ShmHandle handle, const char* path);
SHM_EXPORT int SHM_CALL shm_ocr_ocv_load(ShmHandle handle, const char* path);

#ifdef __cplusplus
static_assert(sizeof(ShmVerifyResult) == 1044, "ShmVerifyResult ABI layout changed");
static_assert(sizeof(ShmGpuInfo) == 88, "ShmGpuInfo ABI layout changed");
static_assert(sizeof(ShmRuntimeInfo) == 920, "ShmRuntimeInfo ABI layout changed");
static_assert(sizeof(ShmModelInfo) == 692, "ShmModelInfo ABI layout changed");
static_assert(sizeof(ShmOcrLine) == 88, "ShmOcrLine ABI layout changed");
static_assert(sizeof(ShmOcrResult) == 1416, "ShmOcrResult ABI layout changed");
}
#endif

#endif /* SHM_API_H */
