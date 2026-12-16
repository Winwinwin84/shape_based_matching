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
 *                  0 (auto): the depth is chosen from the first template's
 *                  size at shm_add_template time -- templates with any side
 *                  < 96 px use depth 3 (the extra coarse level is a large
 *                  speed win for small templates -- measured ~7x faster than
 *                  depth 2 at identical score), larger ones keep depth 2 (the
 *                  conservative default). The resolved value (2 or 3) is what
 *                  shm_save() stores, so a loaded model always has a concrete
 *                  depth regardless of how it was trained.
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

#ifdef __cplusplus
}
#endif

#endif /* SHM_API_H */
