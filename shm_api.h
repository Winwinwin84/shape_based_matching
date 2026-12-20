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
 * Train one model from several aligned samples of the same object, keeping only
 * the edge features that recur across the samples (automatic contour pruning).
 * Reflections, shadows and noise that hit the object in only some samples drive
 * features at different pixels per sample and are dropped; stable object-boundary
 * features survive.
 *
 * num_samples  : >= 1. With 1 this is equivalent to shm_add_template on that image.
 * gray_stack   : num_samples grayscale images of width x height laid out back to
 *                back; image s starts at gray_stack + s * height * step_eff, where
 *                step_eff = (step > 0 ? step : width).
 * mask_stack   : NULL (whole object) or the same stacked layout as gray_stack;
 *                non-zero pixels mark the object region (as in shm_add_template).
 * min_support  : fraction in (0,1]. A feature is kept only if it appears in at least
 *                K = clamp(round(min_support * num_samples), 1, num_samples) samples.
 *                1.0 = must appear in every sample (strictest pruning). Pruning only
 *                bites for num_samples >= 3 (with N=2 and min_support<1, K rounds to
 *                1 and nothing is dropped).
 * angle/scale/num_features/class_id: identical meaning to shm_add_template.
 *
 * SAMPLES MUST BE PRE-ALIGNED: same size, object at the same position, orientation
 * and scale in every sample. This function does not register/align samples.
 *
 * Returns SHM_OK, or SHM_ERR_TRAIN_FAILED if no feature survived the vote.
 */
SHM_EXPORT int SHM_CALL shm_train_from_samples(ShmHandle handle, int32_t num_samples,
                                               const uint8_t* gray_stack, int32_t width, int32_t height, int32_t step,
                                               const uint8_t* mask_stack /* nullable */,
                                               float angle_start, float angle_extent, float angle_step,
                                               float scale_min, float scale_max, float scale_step,
                                               int32_t num_features, float min_support, const char* class_id);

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

/*
 * Score visualization / occlusion estimate for one pose returned by shm_find()
 * (opt-in diagnostic; it does not change shm_find() in any way).
 *
 * Re-checks every level-0 model feature at the supplied pose and reports how
 * many of them actually find their edge in the scene. The counts say WHERE the
 * model contour is present and where it is missing, which a single scalar score
 * cannot tell you: a part with a chunk missing, or covered by a shadow or by
 * another part, drops exactly the features of that region.
 *
 * x, y, angle, scale : one pose from shm_find() (same conventions).
 * max_unmatched      : capacity of out_unmatched_x/y; 0 is allowed (counts only).
 * out_matched        : features whose edge was found with the modelled orientation.
 * out_partial        : features that found an edge one orientation bin off
 *                      (nullable). Orientation is quantized to 8 bins of 45 deg,
 *                      so these are present-but-rotated contours.
 * out_total          : all level-0 model features.
 * out_unmatched_x/y  : scene coordinates of the features that found NO usable edge
 *                      (the missing contour = the occlusion / defect signal), up to
 *                      max_unmatched of them; *out_unmatched_count receives how
 *                      many were written. The full missing count is
 *                      out_total - out_matched - out_partial.
 *
 * The three counts reproduce shm_find's score EXACTLY:
 *      score == (4*out_matched + 3*out_partial) * 100 / (4*out_total)
 * because that is the scorer's own per-feature credit (4 = right orientation,
 * 3 = adjacent one, 0 = no edge). Note that out_matched/out_total*100 alone sits
 * BELOW the score by 3*out_partial/(4*out_total)*100 - the score deliberately
 * gives most of its credit to a contour whose orientation is one bin off.
 *
 * Returns SHM_ERR_INVALID_ARG if the pose does not correspond to a trained
 * template of this class (angle more than 10 deg or scale more than 25% off).
 */
SHM_EXPORT int SHM_CALL shm_score_visualization(ShmHandle handle,
                                                const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                                const char* class_id,
                                                double x, double y, double angle, double scale,
                                                int32_t max_unmatched,
                                                int32_t* out_matched, int32_t* out_partial /* nullable */,
                                                int32_t* out_total,
                                                double* out_unmatched_x, double* out_unmatched_y,
                                                int32_t* out_unmatched_count);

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
 * The search runs on a down-sampled copy of the scene first (level 0 = full
 * resolution, level 1 = 1/2, level 2 = 1/4) and refines only the surviving
 * candidates at full resolution.
 *
 * pyramid_depth    2 (default): coarsest search image is 1/2 resolution.
 *                  3: adds the 1/4-resolution pass. Usually faster, because the
 *                  coarser first pass prunes far more full-resolution
 *                  refinements (measured on the test scene: identical match and
 *                  score, ~2.7x faster for a 270 px template, ~7x for a 90 px
 *                  one) - but only if the template still has enough edges at
 *                  that scale to match reliably.
 *                  0 (auto): inspected at shm_add_template time - the deepest
 *                  level is used whose coarsest template still yields at least
 *                  max(8, num_features/16) model points. A template too small
 *                  to survive the coarse pass stays at depth 2 instead of being
 *                  missed entirely (with zero features at the coarsest level the
 *                  coarse similarity map is identically zero and nothing can
 *                  ever be found). Measured on the test template: 64 px -> 2,
 *                  90 px -> 3, 270 px -> 3.
 *
 * Scenes are padded automatically to a multiple of 16 (depth 2) or 64 (depth 3)
 * pixels per side; a scene smaller than the template cannot produce a match.
 * The resolved value (2 or 3) is what shm_save() stores, so a loaded model always
 * has a concrete depth regardless of how it was trained, and shm_load() restores
 * it.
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
 * Select the final-pose refinement mode for this instance (default 0).
 *   0 = off: integer peak position, trained-template angle only.
 *       Bit-identical to the original detector.
 *   1 = parabolic sub-pixel position fit (alias of shm_set_subpixel(enable=1)):
 *       continuous (x, y); angle stays at the trained template resolution.
 *   2 = parabolic fit PLUS a point-to-line ICP SE(2) refinement of position
 *       and angle: reports a continuous (x, y) and an angle correction of up
 *       to +/-3 degrees around the matched template's nominal angle. Scale is
 *       never refined and the score is always the template-match score.
 *       Refinements that fail its safety guards (too few correspondences,
 *       unbounded correction, ... ) fall back to the mode-1 result.
 * Last call wins; per-instance, NOT stored in the model file; callable any
 * time; re-applied after shm_load()/shm_clear(). Mode 2 adds measurable time
 * per find (see benchmark in the stress harness).
 */
SHM_EXPORT int SHM_CALL shm_set_refine(ShmHandle handle, int32_t mode);

/*
 * Set the ICP correspondence distance cap in pixels (refine mode 2 only;
 * default 3.0 = current behaviour, bit-identical). A correspondence may not
 * sit further than px from its model point, so this bounds how far local
 * deformation can pull the fit: smaller = stricter (better on clean edges),
 * larger = more tolerant of deformed/cluttered parts (values > 3 widen the
 * correspondence search window and cost proportionally more time).
 * Caveat measured on clean parts: a larger cap can REDUCE accuracy — distant
 * parallel edges can win the correspondence test, and the fit is then either
 * pulled off or rejected (un-refined fallback). Raise it only when parts are
 * actually deformed; 3.0 is the tuned default.
 * px: 0.5..8.0 inclusive. Last call wins; per-instance, not stored in the
 * model file; callable any time.
 */
SHM_EXPORT int SHM_CALL shm_set_max_deformation(ShmHandle handle, float px);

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

/*
 * Estimate the gradient-magnitude thresholds from each template's own gradient
 * distribution at training time, instead of the fixed defaults (weak 30 /
 * strong 60, squared-gradient units). Helps low-contrast or reflective parts
 * that the fixed thresholds under- or over-segment. enable: 0 = off (default,
 * bit-identical), non-zero = on. Per-instance, not stored in the model file;
 * call before shm_add_template / shm_train_from_samples.
 */
SHM_EXPORT int SHM_CALL shm_set_auto_contrast(ShmHandle handle, int32_t enable);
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
 *     max_results, library writes <= max_results entries (shape matching
 *     sorted by score descending; code/OCR in decoder order) and *out_count
 *     receives the number written.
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

/* ---- Track A: 2D code decode (A3) ------------------------------------ */
/*
 * shm_code_decode(handle, gray, width, height, step, flags,
 *                 roi_x, roi_y, roi_width, roi_height, max_results,
 *                 text_buf, quad_xs, quad_ys, info, out_count)
 *
 * Classical QR / DataMatrix (and zxing-cpp 2D formats) decoding.  Every
 * returned payload has passed the symbology's Reed-Solomon/ECC check; AI
 * stages (A12) never emit unvalidated text either.  Thread-safe: any number
 * of threads may call this concurrently on a shared handle.
 *
 * Input image: 8-bit grayscale row-major, width/height 1..65535, step = row
 * stride in bytes (0 = width, else >= width).  A call that finds no code is
 * SHM_OK with *out_count == 0, never an error.
 *
 * ROI: all four values zero = whole image; otherwise roi_width/roi_height
 * > 0 and the rectangle must lie inside the image.  Returned quads are in
 * full source-image coordinates.
 *
 * flags: bitfield, 0 = defaults (try harder, rotate, invert, downscale on;
 * format filter QR|DataMatrix):
 *   SHM_CODE_FLAG_NO_ROTATE     (1<<0) disable 90/180/270 rotation attempts
 *   SHM_CODE_FLAG_NO_INVERT     (1<<1) disable light-on-dark attempts
 *   SHM_CODE_FLAG_NO_DOWNSCALE  (1<<2) disable downscaled scan pass
 *   SHM_CODE_FLAG_FAST          (1<<3) disable try-harder (faster, weaker)
 *   SHM_CODE_FLAG_ADAPTIVE3     (1<<7) on frames the internal 1/3-scale fast
 *                               path does not cover (tight ROI, huge frames),
 *                               decode a 1/3 box-average layer first and fall
 *                               back to the standard pipeline on a miss.
 *                               Dot-matrix codes in tight ROIs decode far more
 *                               and ~17x faster; clean-code cost is the extra
 *                               layer only on a miss. Ignored with FAST (which
 *                               keeps its single-pass hit set).
 *                               MULTI-symbol frames: if the layer finds at
 *                               least max_results symbols, it wins outright
 *                               (fast path); otherwise the standard
 *                               full-resolution passes also run and their
 *                               results merge with the layer's (a code both
 *                               found counts once), so a second code that
 *                               only decodes at native resolution is not
 *                               lost (L5).  The single-code dot-matrix
 *                               rescue sweeps still run only when nothing
 *                               was found at all.  Single-code stations
 *                               (max_results=1) keep the pure fast path.
 *   SHM_CODE_FLAG_PURE          (1<<4) input is a pure/clean symbol image
 *   SHM_CODE_FLAG_AI            (1<<5) enable the AI localisation stage: when
 *                               the classical full-frame decode reads nothing,
 *                               the loaded code2d model package's detector
 *                               localises candidate symbols, each candidate is
 *                               perspective-rectified and decoded, and quads
 *                               are mapped back to source coordinates.
 *                               Requires a code2d model package
 *                               (shm_runtime_load_model); without one the
 *                               call fails with SHM_ERR_MODEL
 *                               (-7) — there is no silent fallback.  Results
 *                               produced through this stage carry
 *                               SHM_CODE_INFO_AI_LOCALISED.
 *   SHM_CODE_FLAG_AI_ONLY       (1<<6) AI stage only: skip the classical
 *                               full-frame attempt (implies SHM_CODE_FLAG_AI)
 *   bits 8..14                  format filter mask: 0 = default
 *                               (SHM_CODE_FORMAT_MASK_DEFAULT); else one of
 *                               SHM_CODE_FORMAT_MASK_* (shifted by
 *                               SHM_CODE_FLAG_FORMAT_SHIFT)
 * Unknown/reserved bits are rejected with SHM_ERR_INVALID_ARG.
 *
 * Large-frame fast path: when SHM_CODE_FLAG_NO_DOWNSCALE is not set and the
 * (ROI) image would produce a single zxing-cpp 1/3-size pyramid layer, decoding
 * starts on a 1/3-size copy (GlobalHistogram+denoise first by default,
 * LocalAverage for FAST).  On a non-FAST miss the small image gets a 3x3
 * closing rescue (the 1/3-scale counterpart of close9), then bounded
 * single-layer full-resolution fallback passes.  This is transparent to
 * callers; returned quads are still in source-image pixels.
 *
 * Legacy rescue (small/ineligible frames, unless SHM_CODE_FLAG_FAST): when
 * the classical full-frame pass finds nothing, the (ROI) image is retried on
 * 2x cubic upscale, CLAHE + 2x upscale, and pitch-matched closings; this
 * recovers small dot-matrix laser-etched codes that need magnification.  It
 * runs only on a first-pass miss, bounded to ROIs of 2 MP and below.
 *
 * max_results: output capacity AND maximum symbols decoded, 1..255.
 *
 * Outputs (all caller-allocated, max_results slots each):
 *   text_buf : max_results * SHM_TEXT_STRIDE bytes, each result written as
 *              NUL-terminated UTF-8 in its own slot (text_buf + i *
 *              SHM_TEXT_STRIDE), remainder of the written slot zero-filled.
 *              If any decoded text does not fit in SHM_TEXT_STRIDE bytes
 *              including NUL, the call returns SHM_ERR_BUFFER_TOO_SMALL,
 *              *out_count = 0, and no output is written.
 *   quad_xs  : max_results * 4 doubles, corner X coordinates; order
 *              top-left, top-right, bottom-right, bottom-left (result i at
 *              [i*4 + k]).
 *   quad_ys  : max_results * 4 doubles, corner Y coordinates, same order.
 *   info     : max_results ShmCodeInfo (format, orientation, flags, ECC /
 *              symbol metadata; reserved = 0).  Fixed-width metadata strings
 *              are truncated with NUL if longer than their field.
 *   out_count: number of results written (0..max_results); set to 0 on any
 *              error.  Results are in decoder order.
 *
 * Returns SHM_OK, SHM_ERR_INVALID_HANDLE, SHM_ERR_INVALID_ARG,
 * SHM_ERR_BUFFER_TOO_SMALL, SHM_ERR_MODEL (AI flag without a loaded code2d
 * model package), or SHM_ERR_INTERNAL.  Error detail via
 * shm_last_error().  No C++ exception crosses the DLL boundary.
 */

/* 2D symbologies (ShmCodeInfo.format) */
#define SHM_CODE_FORMAT_UNKNOWN 0
#define SHM_CODE_FORMAT_QR 1
#define SHM_CODE_FORMAT_DATAMATRIX 2
#define SHM_CODE_FORMAT_MICRO_QR 3
#define SHM_CODE_FORMAT_RMQR 4
#define SHM_CODE_FORMAT_AZTEC 5
#define SHM_CODE_FORMAT_PDF417 6
#define SHM_CODE_FORMAT_MAXICODE 7

/* Format filter mask bits (order matches SHM_CODE_FORMAT_* - 1) */
#define SHM_CODE_FORMAT_MASK_QR (1u << 0)
#define SHM_CODE_FORMAT_MASK_DATAMATRIX (1u << 1)
#define SHM_CODE_FORMAT_MASK_MICRO_QR (1u << 2)
#define SHM_CODE_FORMAT_MASK_RMQR (1u << 3)
#define SHM_CODE_FORMAT_MASK_AZTEC (1u << 4)
#define SHM_CODE_FORMAT_MASK_PDF417 (1u << 5)
#define SHM_CODE_FORMAT_MASK_MAXICODE (1u << 6)
#define SHM_CODE_FORMAT_MASK_ALL 0x7Fu
#define SHM_CODE_FORMAT_MASK_DEFAULT (SHM_CODE_FORMAT_MASK_QR | SHM_CODE_FORMAT_MASK_DATAMATRIX)

/* shm_code_decode flags (input) */
#define SHM_CODE_FLAG_NO_ROTATE (1u << 0)
#define SHM_CODE_FLAG_NO_INVERT (1u << 1)
#define SHM_CODE_FLAG_NO_DOWNSCALE (1u << 2)
#define SHM_CODE_FLAG_FAST (1u << 3)
#define SHM_CODE_FLAG_PURE (1u << 4)
#define SHM_CODE_FLAG_AI (1u << 5)
#define SHM_CODE_FLAG_AI_ONLY (1u << 6)
#define SHM_CODE_FLAG_ADAPTIVE3 (1u << 7)
#define SHM_CODE_FLAG_FORMAT_SHIFT 8
#define SHM_CODE_FLAG_FORMAT_MASK (0x7Fu << SHM_CODE_FLAG_FORMAT_SHIFT)

/* ShmCodeInfo.flags (output) */
#define SHM_CODE_INFO_INVERTED (1u << 0)    /* symbol read inverted */
#define SHM_CODE_INFO_MIRRORED (1u << 1)    /* symbol read mirrored */
#define SHM_CODE_INFO_HAS_ECI (1u << 2)     /* ECI designator present */
#define SHM_CODE_INFO_READER_INIT (1u << 3) /* reader-initialisation symbol */
#define SHM_CODE_INFO_HAS_SEQUENCE (1u << 4) /* structured-append symbol */
#define SHM_CODE_INFO_AI_LOCALISED (1u << 5) /* found via the AI localisation stage */

#define SHM_CODE_EC_LEVEL_LEN 8
#define SHM_CODE_VERSION_LEN 8
#define SHM_CODE_SYMBOLOGY_ID_LEN 8
#define SHM_CODE_CONTENT_TYPE_LEN 16
#define SHM_CODE_SEQUENCE_ID_LEN 64

typedef struct ShmCodeInfo
{
    int32_t format;                     /* offset 0:  SHM_CODE_FORMAT_* */
    int32_t orientation;                /* offset 4:  degrees (-180..180) */
    uint32_t flags;                     /* offset 8:  SHM_CODE_INFO_* */
    int32_t sequence_index;             /* offset 12: structured append index, -1 none */
    int32_t sequence_size;              /* offset 16: structured append count, -1 none */
    int32_t reserved;                   /* offset 20: 0 */
    char ec_level[SHM_CODE_EC_LEVEL_LEN];               /* offset 24: QR "L"/"M"/"Q"/"H", DM "" */
    char version[SHM_CODE_VERSION_LEN];                 /* offset 32: symbol version */
    char symbology_identifier[SHM_CODE_SYMBOLOGY_ID_LEN]; /* offset 40: e.g. "]Q1", "]d1" */
    char content_type[SHM_CODE_CONTENT_TYPE_LEN];       /* offset 48: "Text"/"Binary"/... */
    char sequence_id[SHM_CODE_SEQUENCE_ID_LEN];         /* offset 64: structured append id */
} ShmCodeInfo;

SHM_EXPORT int SHM_CALL shm_code_decode(ShmHandle handle,
                                        const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                        int32_t flags,
                                        int32_t roi_x, int32_t roi_y, int32_t roi_width, int32_t roi_height,
                                        int32_t max_results,
                                        char* text_buf,
                                        double* quad_xs, double* quad_ys,
                                        ShmCodeInfo* info,
                                        int32_t* out_count);

/*
 * shm_code_verify(handle, gray, width, height, step, flags,
 *                 roi_x, roi_y, roi_width, roi_height, max_results,
 *                 expected, out)
 *
 * Decode + content verification in one call, using the unified
 * ShmVerifyResult (Pass / Fail / Reject).  Thread-safe on a shared handle.
 *
 * The image, flags, ROI and max_results (1..255) are interpreted exactly as
 * in shm_code_decode.  The decoder is run with max_results symbols; the
 * expected pattern is compared against every decoded payload:
 *   - if any payload matches, state = SHM_VERIFY_PASS and 'actual' is that
 *     matching payload;
 *   - if symbols were decoded but none match, state = SHM_VERIFY_FAIL and
 *     'actual' is the best (fewest positional mismatches) decoded payload;
 *   - if no symbol is decoded, state = SHM_VERIFY_REJECT and 'actual' is empty.
 *
 * Pattern language (byte-oriented, case-sensitive):
 *   literal byte  must match the same byte
 *   '?'           matches exactly one byte
 *   '*'           matches any sequence of bytes (including empty)
 * The expected pattern must be shorter than SHM_TEXT_STRIDE bytes.
 *
 * ShmVerifyResult fields:
 *   expected        the pattern that was verified against (NUL-terminated)
 *   actual          decoded payload (empty on REJECT)
 *   state           SHM_VERIFY_PASS / FAIL / REJECT
 *   score           0..100 similarity of the compared expansion (100 on PASS,
 *                   0 on REJECT)
 *   length          number of compared positions (0 on REJECT)
 *   mismatch_count  positional differences after wildcard expansion
 *   first_mismatch  0-based first difference, -1 when none
 *
 * Returns SHM_OK for PASS/FAIL/REJECT, SHM_ERR_INVALID_HANDLE,
 * SHM_ERR_INVALID_ARG, SHM_ERR_BUFFER_TOO_SMALL (decoded payload longer than
 * SHM_TEXT_STRIDE), or SHM_ERR_INTERNAL.  Error detail via shm_last_error().
 */
SHM_EXPORT int SHM_CALL shm_code_verify(ShmHandle handle,
                                        const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                        int32_t flags,
                                        int32_t roi_x, int32_t roi_y, int32_t roi_width, int32_t roi_height,
                                        int32_t max_results,
                                        const char* expected,
                                        ShmVerifyResult* out);

/* ---- A22: symbol quality grading --------------------------------------- */

/* Grading standard selector (shm_code_grade `standard` parameter). */
#define SHM_GRADE_STANDARD_15415 0 /* ISO/IEC 15415 (print, e.g. labels)    */
#define SHM_GRADE_STANDARD_29158 1 /* ISO/IEC 29158 (DPM, direct part mark) */

/* Parameter array indices (param_grade / param_value / param_letter). */
#define SHM_GRADE_PARAM_SC  0 /* symbol contrast          (0..1)           */
#define SHM_GRADE_PARAM_MOD 1 /* modulation               (0..1)           */
#define SHM_GRADE_PARAM_FPD 2 /* fixed pattern damage     (0..1)           */
#define SHM_GRADE_PARAM_DEC 3 /* decode                   (1 ok / 0 fail)  */
#define SHM_GRADE_PARAM_PG  4 /* print growth             (modules)        */
#define SHM_GRADE_PARAM_UDC 5 /* undecoded codewords      (fraction)       */
#define SHM_GRADE_PARAM_NUI 6 /* non-uniform illumination (0..1)           */
#define SHM_GRADE_PARAM_DIS 7 /* discolouration           (never measured) */
#define SHM_GRADE_PARAM_DMG 8 /* damage                   (0..1)           */
#define SHM_GRADE_PARAM_COUNT 9

/*
 * One grading result.  Grades: 4=A 3=B 2=C 1=D 0=F; -1 / "--" = not measured.
 *
 * DISCLAIMER: these are PROCESS CONTROL quality estimates computed from the
 * camera image with the published ISO/IEC 15415 / ISO/IEC 29158 grade
 * thresholds — NOT a certified ISO verification.  UDC and error_margin are
 * estimates (the decoder does not expose corrected-codeword counts); DIS
 * needs colour input and is never measured from grayscale.
 */
typedef struct ShmCodeGrade_
{
    int32_t standard;              /* SHM_GRADE_STANDARD_* used            */
    int32_t overall;               /* worst measured parameter; -1 none   */
    char overall_letter[4];        /* "A".."F" or "--"                    */
    int32_t param_grade[9];        /* per SHM_GRADE_PARAM_* indices       */
    float param_value[9];          /* measured values; -1 = not measured  */
    char param_letter[9][4];       /* per-parameter letters               */
    int32_t modules_x;             /* symbol module grid size             */
    int32_t modules_y;
    int32_t format;                /* SHM_CODE_FORMAT_* of graded symbol  */
    float error_margin;            /* fraction of RS correctable capacity */
                                   /* remaining (estimate); -1 unknown    */
    char error_margin_letter[4];   /* derived diagnostic, not an ISO item */
    float reflectance_min;         /* module reflectance range (0..255)   */
    float reflectance_max;
    int32_t module_mismatches;     /* sampled-vs-decoded disagreements    */
    int32_t rs_capacity;           /* correctable symbol errors t; -1     */
    char version[8];               /* QR version / DM grid size           */
    char ec_level[8];              /* "L"/"M"/"Q"/"H" (QR); empty else    */
    char note[128];                /* measurement caveats (UTF-8)         */
} ShmCodeGrade;

/*
 * Decode one frame and grade the first ECC-valid symbol found, in the style
 * of ISO/IEC 15415 (standard 0) or ISO/IEC 29158 (standard 1).
 *
 *   shm_code_grade(handle, gray, width, height, step, flags,
 *                  roi_x, roi_y, roi_width, roi_height, standard, &grade);
 *
 * `flags` are the same decode flag bits as shm_code_decode (including the AI
 * stage bits; AI without a loaded code2d model package returns SHM_ERR_MODEL,
 * no silent fallback).  max_results is fixed at 1: the first decoded symbol
 * is graded.  A frame with no readable symbol is NOT an error: it returns
 * SHM_OK with DEC = 0 (grade F) and every other parameter not measured.
 * Grading requires the decoded module matrix, so only QR / MicroQR / square
 * DataMatrix symbols are fully graded; other cases report DEC only.
 *
 * Returns SHM_OK, SHM_ERR_INVALID_HANDLE, SHM_ERR_INVALID_ARG (bad pointer /
 * dimensions / flags / standard), SHM_ERR_MODEL (AI flag, no package) or
 * SHM_ERR_INTERNAL.  Error detail via shm_last_error().  Thread-safe on a
 * shared handle; no C++ exception crosses the DLL boundary.
 */
SHM_EXPORT int SHM_CALL shm_code_grade(ShmHandle handle,
                                       const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                       int32_t flags,
                                       int32_t roi_x, int32_t roi_y, int32_t roi_width, int32_t roi_height,
                                       int32_t standard,
                                       ShmCodeGrade* out_grade);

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
static_assert(sizeof(ShmCodeInfo) == 128, "ShmCodeInfo ABI layout changed");
static_assert(sizeof(ShmCodeGrade) == 300, "ShmCodeGrade ABI layout changed");
static_assert(sizeof(ShmOcrLine) == 88, "ShmOcrLine ABI layout changed");
static_assert(sizeof(ShmOcrResult) == 1416, "ShmOcrResult ABI layout changed");
}
#endif

#endif /* SHM_API_H */
