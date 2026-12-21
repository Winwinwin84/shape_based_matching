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
 * Train one model from a ROI cut out of a larger source image, automatically
 * giving every template feature its real scene context. This is the
 * recommended training path when the template is a crop of a scene: a tight
 * crop has no pixels beyond its border, so features within ~5 px of the crop
 * edge are extracted from a BORDER_REPLICATE gradient that does not exist in
 * the scene and can never match - capping the self-match score near 70 instead
 * of ~100 (see docs/review/experiments/014_border_ceiling_audit.md).
 *
 * gray, step   : the FULL source image (width x height), not the crop.
 * roi_x, roi_y, roi_w, roi_h : the object rectangle inside that image.
 * context_pad  : how many pixels of real scene around the ROI to keep as
 *                gradient context. Use >= 6 (quantization support radius:
 *                blur 7x7 + Sobel + 3x3 vote); 12 is safe. The ROI should be
 *                at least context_pad from the source edge for full benefit;
 *                where it is not, the missing side is zero-filled (features
 *                there degrade as in a tight crop).
 * The trained template is the ROI expanded by context_pad, masked to the ROI
 * (so features come only from the object, but their gradients see the real
 * surroundings). angle/scale/num_features/class_id: as shm_add_template.
 *
 * Pose convention: shm_find reports the ROI center (roi_x + roi_w/2,
 * roi_y + roi_h/2) - identical to shm_add_template on the tight crop, so this
 * is a drop-in that only improves score quality, never the reported position.
 *
 * Returns SHM_OK, or SHM_ERR_INVALID_ARG (bad ROI / args), or SHM_ERR_TRAIN_FAILED.
 */
SHM_EXPORT int SHM_CALL shm_add_template_roi(ShmHandle handle,
                                             const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                             int32_t roi_x, int32_t roi_y, int32_t roi_w, int32_t roi_h,
                                             int32_t context_pad,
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

/*
 * One-call station bring-up from a setup file (YAML, written by
 * docs/review/tools/tuner.py or by hand). Applies the production settings,
 * trains the template, and returns the calibrated threshold - so production
 * is: shm_create -> shm_setup -> shm_find(min_score from the return).
 *
 * Format (relative image paths resolve against the config file's folder):
 *
 *   class_id: part_a
 *   template: part_a.png            # tight-crop training
 *   source:   frame.png             # OR context training from the full frame...
 *   roi:      [x, y, w, h]          # ...object rect in the source
 *   context_pad: 12                 # with source+roi
 *   angle_start: 0
 *   angle_extent: 360               # 0 = single angle (start)
 *   angle_step: 1
 *   scale_min: 0                    # 0 = single scale 1.0
 *   scale_max: 0
 *   scale_step: 0
 *   num_features: 128
 *   min_score: 78.5                 # calibrated gate, returned via out_min_score
 *   settings:                       # all optional; defaults = library defaults
 *     pyramid_depth: 2
 *     refine: 2
 *     subpixel: 0                   # alias for refine 1; ignored when refine is given
 *     subpixel_estimator: 0
 *     icp_float_points: 1
 *     icp_corr: 1
 *     icp_scale: 0
 *     max_deformation: 3.0
 *     score_relax: 1.0
 *     max_candidates: 16
 *     max_candidates_global: 0
 *     occlusion: 0
 *     auto_contrast: 0
 *     feature_strong: 0
 *     feature_nms: 0
 *     polarity: 0
 *
 * Order: pre-train settings -> train -> post-train settings; every step runs
 * through the normal exported functions, so their validation and error
 * messages apply. out_min_score may be NULL. Returns SHM_ERR_IO if the config
 * or an image cannot be read, SHM_ERR_INVALID_ARG for missing keys or a bad
 * ROI, or the training error (e.g. SHM_ERR_TRAIN_FAILED). Not stored anywhere
 * by the DLL - the file IS the station configuration.
 */
SHM_EXPORT int SHM_CALL shm_setup(ShmHandle handle, const char* config_path,
                                  double* out_min_score /* nullable */);

/* Number of templates trained for a class (empty/NULL class_id = total).
 * Returns a negative error code on bad arguments. */
SHM_EXPORT int SHM_CALL shm_num_templates(ShmHandle handle, const char* class_id /* nullable */);

/*
 * Training completeness report (silent degradation is a bug - CLAUDE.md).
 *
 * shm_add_template()/shm_train_from_samples() return SHM_OK if at least one
 * (angle, scale) variant trained; a variant whose feature extraction fails is
 * skipped (e.g. a scale that shrinks the part below the feature floor). This
 * query reports how many variants were REQUESTED vs actually TRAINED so the
 * caller can detect that partial coverage: out_trained < out_expected means
 * degraded angular/scale coverage even though training returned SHM_OK.
 *
 * class_id must name a trained class. For a model restored by shm_load the
 * requested count is not stored, so both outputs report the loaded variant
 * count (no degradation claim either way). Read-only; safe concurrently with
 * shm_find. Returns SHM_ERR_NOT_TRAINED for an unknown class,
 * SHM_ERR_INVALID_ARG for NULL outputs.
 */
SHM_EXPORT int SHM_CALL shm_get_train_report(ShmHandle handle, const char* class_id,
                                             int32_t* out_expected, int32_t* out_trained);

/*
 * Export the level-0 features of one trained template - the edge points the
 * scorer actually uses - for visualization and debugging (the equivalent of
 * HALCON's get_shape_model_contours: draw each feature as a short tick along
 * its orientation and you see the model the matcher sees).
 *
 * class_id must name a trained class; template_id is in
 * [0, shm_num_templates(handle, class_id)). Each trained template is one
 * (angle, scale) variant; positions x/y are in that template's own level-0
 * image (its rotated bounding box: 0..width, 0..height), and angle is the
 * continuous gradient orientation in degrees as stored (orientations are
 * quantized mod 180 deg, so values identify an axis, not a direction).
 *
 * Query pattern: call once with xs=ys=angles=NULL to get the feature count
 * in *out_count, allocate, then call again with buffers of at least that
 * size. A non-NULL buffer set with max_features below the count returns
 * SHM_ERR_INVALID_ARG (no partial write). Read-only; safe concurrently with
 * shm_find.
 */
SHM_EXPORT int SHM_CALL shm_get_model_features(ShmHandle handle, const char* class_id,
                                               int32_t template_id,
                                               double* xs, double* ys, double* angles,
                                               int32_t max_features, int32_t* out_count);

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

/*
 * Coverage for poses returned by shm_find() (opt-in; it does not change
 * shm_find() in any way) - the fraction of the model the scene actually
 * contains, as a per-match number an integrator can threshold ("found 62%
 * of the part") instead of reading it out of the blended score.
 *
 * The scene is quantized ONCE for the whole batch, so this is much cheaper
 * than calling shm_score_visualization per pose. Same per-feature credit as
 * shm_score_visualization (exact / adjacent-bin / missing), so for each pose:
 *      out_coverage[i] = 100 * (matched + partial) / total
 * and the shm_find score identity (without occlusion tolerance) still holds:
 *      score == (4*matched + 3*partial) * 100 / (4*total)
 * With shm_set_occlusion() active the score divides by the reduced
 * denominator instead of the full feature count, so score and coverage
 * diverge by design: coverage is always the raw fraction of model contours
 * found in the scene, including for poses whose template footprint leaves
 * the frame (out-of-frame contours count as not found).
 *
 * xs/ys/angles/scales : count poses, exactly as returned by shm_find()
 *                       (any subset, in any order).
 * out_coverage        : 0..100 per pose (nullable).
 * out_matched/partial/total : the raw counts per pose (all nullable);
 *                       100*matched/total is the strict (exact-orientation)
 *                       coverage if that is what the station wants.
 *
 * Fails with SHM_ERR_INVALID_ARG if any pose matches no trained template of
 * this class (same rule as shm_score_visualization); outputs are then
 * undefined. count == 0 is a no-op success.
 */
SHM_EXPORT int SHM_CALL shm_get_coverages(ShmHandle handle,
                                          const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                          const char* class_id,
                                          int32_t count,
                                          const double* xs, const double* ys,
                                          const double* angles, const double* scales,
                                          double* out_coverage /* nullable */, int32_t* out_matched /* nullable */,
                                          int32_t* out_partial /* nullable */, int32_t* out_total /* nullable */);

/*
 * Null (chance) score calibration tool (pure query; changes nothing).
 * Scores the class's model at EVERY pose of a regular grid - positions on a
 * step_px lattice x the class's trained angle variants (greedily thinned to
 * angle_step_deg, <= 0 = all) - using the exact scorer identity
 * score = (4*matched + 3*partial)*100/(4*total), and reports the resulting
 * distribution's mean, 99th percentile and max. Pass a NEGATIVE scene
 * (background without instances: a masked or empty production frame) and the
 * numbers describe what the score reaches by chance: a detection threshold
 * above out_max cannot be crossed by random edges, and out_p99 is the
 * practical chance floor. A calibrated score the caller can compare across
 * deployments is then  (raw - out_mean) / (out_p99 - out_mean).
 *
 * Cost: trained_variants x ceil(W/step_px) x ceil(H/step_px) pose scorings
 * (scalar per-feature loop; step_px = 8, angle_step_deg = 10 on a 1 MP scene
 * with 360 variants is ~1 s). step_px is clamped to >= 4 (the level-0
 * lattice). Poses whose footprint leaves the frame are included (their
 * out-of-frame features count as not found, exactly as in shm_find).
 * Deterministic: fixed enumeration order, exact p99 (sorted).
 *
 * out_mean/out_p99/out_max required, out_poses optional. step_px < 1 or a
 * null required output -> SHM_ERR_INVALID_ARG.
 */
SHM_EXPORT int SHM_CALL shm_measure_null_score(ShmHandle handle,
                                               const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                               const char* class_id,
                                               int32_t step_px, double angle_step_deg,
                                               double* out_mean, double* out_p99, double* out_max,
                                               int32_t* out_poses /* nullable */);

/*
 * Clutter + local contrast as a SEPARATE per-pose output (pure query; the
 * score is never touched) - the second axis for thin-margin decisions.
 * For each pose (typically the matches shm_find returned; any subset, any
 * order):
 *
 * out_clutter[i] = 100 * C / F where F = level-0 model feature count and C
 * is the number of strong scene edge pixels inside the model footprint
 * dilated by radius_px whose orientation bin is NOT within one bin (+/-1)
 * of any model feature within radius_px. ~0 = the scene around the part is
 * explained by the part; high = unexplained edges (neighbours, structure,
 * dirt) surround the match. It is a RELATIVE measure: calibrate it on your
 * own known-good poses. WARNING (measured, exp 011): on structured
 * substrates the confuser population reads ~1.8x the true-instance
 * population (HSSM medians ~1050-1450 vs ~590-800 at r=16) but the
 * distributions overlap - usable for ranking/tie-breaks, not as a hard gate
 * on that data.
 *
 * out_contrast[i] = 99th percentile of the 3x3 Sobel gradient magnitude
 * (integer, 0..1443) inside the same dilated footprint: the local scene
 * contrast. A min_score that works at contrast 900 may be dead at 150;
 * measure once per line and adapt.
 *
 * radius_px: the "nearby" radius of the explanation rule (feature explains
 * scene pixels within radius_px, both for the footprint dilation and the
 * bin match). 0 = default 10. The plan proposed 3 px, but measured: a
 * perfectly clean synthetic part at its exact pose reads 250% at r=3 (the
 * gradient ridge is wider than the model's feature spacing, so ridge pixels
 * are "unexplained" - a radius artifact, not scene clutter); at r=10 the
 * same part reads ~1-7%. r=10 keeps the confuser/true separation ratio
 * (~1.8x on HSSM) while making the clean-part baseline ~0. Use 3 only if
 * you want the strictest reading and will calibrate the baseline yourself.
 * See docs/review/experiments/011.
 *
 * Quantizes the scene once for the whole batch (like shm_get_coverages).
 * All outputs nullable; count == 0 is a no-op success. Deterministic.
 */
SHM_EXPORT int SHM_CALL shm_measure_clutter(ShmHandle handle,
                                            const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                                            const char* class_id,
                                            int32_t count,
                                            const double* xs, const double* ys,
                                            const double* angles, const double* scales,
                                            int32_t radius_px,
                                            double* out_clutter /* nullable */,
                                            double* out_contrast /* nullable */,
                                            int32_t* out_edge_px /* nullable */,
                                            int32_t* out_total /* nullable */);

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

/*
 * Override the feature-extraction parameters used at training time (opt-in;
 * defaults reproduce the library behaviour exactly). Two independent knobs,
 * either may be left at its default by passing 0:
 *   strong_threshold  linear-gradient magnitude a candidate must exceed to
 *                     become a template feature (default 60). Lower it to
 *                     admit weaker edges from low-contrast or blurry parts,
 *                     raising the feature count and the achievable score.
 *                     Ignored when shm_set_auto_contrast is on (that path
 *                     derives the threshold per template instead).
 *   nms_kernel        odd size of the non-maximum-suppression window that
 *                     spaces candidate features (default 5). A smaller kernel
 *                     packs features more densely on small parts.
 * Affects templates trained AFTER the call; existing templates are unchanged.
 * Per-instance, not stored in the model file; re-applied automatically after
 * shm_load/shm_clear. Returns SHM_ERR_INVALID_ARG if strong_threshold is not
 * 0 or in [1,255], or nms_kernel is not 0 or an odd value in [1,15].
 */
SHM_EXPORT int SHM_CALL shm_set_feature_sensitivity(ShmHandle handle,
                                                    float strong_threshold,
                                                    int32_t nms_kernel);

/*
 * Cap the number of candidate positions kept per template at each pyramid
 * funnel stage (opt-in runtime knob for wide search spaces). After the coarse
 * search and after intermediate refinement, only the K highest-scoring
 * candidates of each template are kept; K = 0 (default) keeps all of them
 * (bit-identical to earlier behaviour). Bounds the per-candidate cost of
 * intermediate/level-0 refinement when a low min_score or a wide angle range
 * lets many false candidates through, and shrinks the full-resolution patch
 * that must be built. Risk: a true match whose coarse score is not in the top-K
 * of its own template is dropped before refinement; K >= 16 is safe in practice
 * because the true match dominates its own angle template. Typical: 32..128.
 * per_template >= 0. Last call wins; per-instance, not stored in the model
 * file; callable any time.
 */
SHM_EXPORT int SHM_CALL shm_set_max_candidates(ShmHandle handle, int32_t per_template);

/*
 * Global candidate budget across ALL templates (opt-in runtime knob; K = 0
 * default = unlimited = bit-identical behaviour). The per-template cap bounds
 * each angle/scale variant's candidate flood but not the total: with
 * shm_set_occlusion the reduced score denominator lets millions of positions
 * through the coarse gate in aggregate (measured 1.57 M level-0 candidates on
 * a 3060-variant model), and level-0 refinement then dominates the find
 * (62% of runtime). This knob keeps only the K highest-scoring coarse
 * candidates across all variants combined; refinement and the verify gates
 * then see at most K candidates.
 *
 * Determinism: the kept set is defined by a strict total order (score, then
 * template group, then raster position), so results depend on neither the
 * selection algorithm nor thread scheduling, and concurrent shm_find calls
 * stay bit-identical to single-threaded ones.
 *
 * Risk: a true match whose coarse score falls outside the global top-K is
 * dropped before refinement. Measured recall-vs-K on the Pattern03 occlusion
 * set (8 scenes, 50% tolerance, thr 30): the true pose's coarse rank is 0-1
 * in 7 scenes and 138 in the hardest (72.8% occluded) -> K = 512 carries a
 * 3.7x margin over the worst observed rank while cutting the level-0 flood
 * ~3000x. Lower K trades recall for time; raise it for very low thresholds.
 * K >= 0. Last call wins; per-instance, not stored in the model file;
 * callable any time. Applies after shm_set_max_candidates (per-template caps
 * first, then the global budget on the survivors).
 */
SHM_EXPORT int SHM_CALL shm_set_max_candidates_global(ShmHandle handle, int32_t k);

/*
 * Make the ICP refinement (shm_set_refine mode 2) fit against the EXACT float
 * model points of rotated template variants instead of the integer-rounded
 * ones (opt-in; default 0 = bit-identical legacy behaviour).
 *
 * Rotated variants are built by rotating the zero-angle feature points and
 * rounding each result to an integer pixel: the model the ICP fits against
 * then carries up to 0.5 px of per-point rounding noise that varies with the
 * variant angle, which shows up as a pose-dependent position bias in the
 * refined result. Training stores the pre-rounding float points alongside the
 * int ones (rotated variants only; zero-angle extraction is already integer);
 * this knob makes the ICP use them. The coarse search and scoring are
 * untouched - only the refine-2 correction changes.
 *
 * Effect: measured on the DS6 self-rotation set (exact ground truth, full
 * circle): see docs/review/experiments/006_icp_float_points.md. Models saved
 * before this feature carry no float points; for those the ICP falls back to
 * the int points regardless of this setting. enable != 0 turns it on. Last
 * call wins; per-instance; not stored in the model file; callable any time.
 */
SHM_EXPORT int SHM_CALL shm_set_icp_float_points(ShmHandle handle, int32_t enable);

/*
 * Let the refine-mode-2 ICP additionally fit an isotropic SCALE correction
 * (similarity transform: translation + rotation + scale; opt-in, default 0 =
 * SE(2) only = bit-identical legacy behaviour). The reported scale becomes
 * trained grid scale x fitted correction; the scale is centred on the
 * reported anchor, so the reported position keeps its exact meaning.
 *
 * Purpose: the coarse search can only report a trained scale-grid point, so
 * the scale error floor is half the training grid step (0.025 for the
 * production step 0.05) and SE(2) cannot absorb the mismatch (measured: DS6
 * self-scale set, pos p95 identical with and without refine 2). With scale
 * refinement the ICP recovers the true scale between grid points - and a
 * coarser scale grid becomes viable, cutting training time.
 *
 * Guards: a normal matrix whose scale column is (near-)degenerate (e.g.
 * features on one straight edge, where scale is unobservable) takes a
 * pose-only step that pass; a fitted correction |s-1| > 0.25 rejects the
 * fit. Rejection keeps the grid scale and the un-refined pose.
 * Score is never affected. Interacts with shm_set_pipeline 0 + verification:
 * the gates then judge the refined (scaled) pose.
 *
 * Requires refine mode 2. Default 0 = bit-identical. Last call wins;
 * per-instance; not stored in the model file; callable any time.
 */
SHM_EXPORT int SHM_CALL shm_set_icp_scale(ShmHandle handle, int32_t enable);

/*
 * Choose the refine-mode-2 ICP correspondence TARGET (opt-in; default 0 =
 * bit-identical legacy behaviour). The correspondence search (unchanged in
 * both modes) picks the window pixel whose scene gradient best matches the
 * model feature orientation; mode 0 uses that integer pixel as the
 * point-to-line target, mode 1 replaces it with the score-weighted centroid
 * of all gate-passing window candidates - a subpixel estimate of the
 * continuous edge.
 *
 * Purpose: the integer winner quantizes the edge to the pixel grid by an
 * offset that is FIXED per (angle, feature), so it does not average out over
 * features and shows up as a per-angle systematic pose bias (measured: 0.65
 * px median on the exact-GT DS6 set, experiment 008 - the residual refine-2
 * budget). The centroid along the correspondence normal estimates the true
 * edge position and should remove that floor.
 *
 * Cost: mode 1 runs the scalar window loop (no vector path) - refine applies
 * only to returned matches, so the cost is bounded and small. Score is never
 * affected; acceptance rules are unchanged.
 *
 * Requires refine mode 2. Default 0 = bit-identical. Last call wins;
 * per-instance; not stored in the model file; callable any time.
 */
SHM_EXPORT int SHM_CALL shm_set_icp_corr(ShmHandle handle, int32_t mode);

/*
 * Choose the sub-pixel position estimator for the level-0 response peak
 * (opt-in; default 0 = parabola = bit-identical legacy behaviour). Applies
 * to refine modes 1 and 2 (in mode 2 it also improves the ICP seed); never
 * changes the score.
 *
 * mode 0 (default): parabola through the 3 response samples at stride T
 * around the peak. On a response wider than the sampling lattice (blurred
 * or rounded parts) the 3-point vertex is spread-biased: measured per-angle
 * systematic bias 1.38 px on the exact-GT self-rotation set (DS6).
 * mode 1: pedestal-subtracted centroid of the 5x5 response window around the
 * peak - unbiased for any symmetric response regardless of spread, and free
 * (integer adds on the already-computed similarity map; no extra similarity
 * evaluations). Falls back to the parabola near map edges.
 *
 * Measured on DS6 (exact GT, refine 1): see
 * docs/review/experiments/007_subpixel_centroid_estimator.md. mode < 0 or
 * > 1 -> SHM_ERR_INVALID_ARG. Last call wins; per-instance; not stored in
 * the model file (re-applied by shm_load); callable any time.
 */
SHM_EXPORT int SHM_CALL shm_set_subpixel_estimator(ShmHandle handle, int32_t mode);

/*
 * Opt-in normalized-correlation verification of the returned poses (opt-in;
 * default off = bit-identical behaviour). After refinement, each candidate
 * pose is re-checked by sampling the scene onto the template grid at that
 * pose (bilinear, deterministic) and computing the masked normalized
 * cross-correlation (NCC, -1..1) against the training image. This rejects
 * candidates whose gradient features happen to match but whose gray
 * appearance does not (textured clutter, partial edge overlaps).
 *   enable    0 = off (default). 1 = on: candidates with ncc < min_ncc are
 *             dropped from the results.
 *   min_ncc   gate in [-1,1]; 0 is a sensible default for well-lit parts.
 *   rescore   non-zero: the reported score becomes ncc*100 (clamped to
 *             0..100) instead of the feature-match score, and the results
 *             are re-sorted accordingly. Use it when NCC, not feature
 *             coverage, is the ranking you want.
 * Verification needs the training image: it is stored with the model by
 * shm_save() and restored by shm_load(); model files written by older
 * libraries do not contain it, and shm_find() then fails with
 * SHM_ERR_NOT_TRAINED while verification is enabled. Requires the template
 * image at shm_add_template()/shm_train_from_samples() time (always true).
 * Last call wins; per-instance; the enable/min_ncc/rescore values ARE stored
 * in the model file and restored by shm_load(). Cost: roughly 20-50 us per
 * returned candidate.
 */
SHM_EXPORT int SHM_CALL shm_set_verify_ncc(ShmHandle handle, int32_t enable,
                                           float min_ncc, int32_t rescore);

/*
 * Opt-in interior-structure verification of the returned poses (opt-in;
 * default off = bit-identical behaviour). Rejects candidates that match the
 * template's edge silhouette but not its interior structure: the classic
 * ring-vs-blob confusion (a filled dark blob matches a ring's outer edge but
 * has no bright center hole; a rounded rectangle matches the center but not
 * the closed dark annulus). Two template-relative checks run on the scene
 * patch sampled onto the template grid at the final pose (same warp as
 * shm_set_verify_ncc, so combining them costs little):
 *   contrast: p25(hole disk) - mean(annulus band). The 25th percentile (not
 *             the mean) is used so a bright slot crossing an otherwise dark
 *             blob cannot fake a bright hole: most of the hole must be bright.
 *             A candidate must show the template's own hole-vs-annulus contrast
 *             within hole_margin gray levels.
 *   darkfrac: fraction of the annulus band darker than (template annulus
 *             mean + 40). A candidate must reach the template's own fraction
 *             within dark_margin.
 *   enable      0 = off (default). 1 = on: failing candidates are dropped.
 *   hole_margin gray-level tolerance, >= 0; typical 3..6.
 *   dark_margin fraction tolerance in [0,1]; typical 0.2..0.3.
 *   hole_r, ann_r0, ann_r1
 *               region radii in TEMPLATE pixels, centered on the template
 *               anchor: hole = disk r <= hole_r, annulus = band
 *               ann_r0 <= r <= ann_r1. Require 0 < hole_r < ann_r0 < ann_r1.
 *               For a ring part trained from a crop of width W: hole_r is the
 *               hole radius, ann_r0/ann_r1 bound the dark ring itself.
 * Needs the training image like shm_set_verify_ncc (same failure mode for
 * model files without it). Last call wins; per-instance; values ARE stored
 * in the model file and restored by shm_load(). Cost: one extra pass over the
 * template ROI per candidate (~10 us).
 */
SHM_EXPORT int SHM_CALL shm_set_verify_shape(ShmHandle handle, int32_t enable,
                                             float hole_margin, float dark_margin,
                                             float hole_r, float ann_r0, float ann_r1);

/*
 * Opt-in radial-falloff verification of the returned poses (opt-in; default
 * off = bit-identical behaviour). Checks that the candidate reproduces the
 * template's own brightness step from part to background: a part that sits
 * brighter than its surroundings must stay brighter, by the same margin. This
 * rejects flat textured confusers and blobs whose edges happen to line up
 * with the template's but whose surround is wrong (the confuser class that
 * survives NCC and shm_set_verify_shape because their interior is similar).
 * Runs on the same scene->template warp as shm_set_verify_ncc/shape.
 *   enable      0 = off (default). 1 = on: failing candidates are dropped.
 *   drop_margin gray-level tolerance, >= 0: the candidate's drop may fall this
 *               far below the template's own drop. Typical 8..12.
 *   core_r, out_r0, out_r1
 *               region radii in TEMPLATE pixels, centered on the template
 *               anchor: core = disk r <= core_r (the part), background band =
 *               out_r0 <= r <= out_r1 (must be outside the part). Require
 *               0 < core_r < out_r0 < out_r1, and out_r1 inside the template.
 *   snap_ncc    0 = pure gate. > 0 (in (0,1]): when a candidate FAILS the drop
 *               check, first try a translation snap: the scene is re-sampled
 *               in a window around the pose, the template's core crop is
 *               located by normalized correlation, and the drop is re-measured
 *               at that spot; the candidate is kept (with its reported position
 *               moved to the snapped centre) only if the correlation reaches
 *               snap_ncc AND the re-measured drop passes. Recovers true parts
 *               whose refined pose drifted a few px; 0.6..0.8 typical.
 *   snap_radius snap search radius in scene px, [1,64]; 16 typical.
 *   orient_gate edge-orientation gate in [-1,1]; < 0 = off. At the (possibly
 *               snapped) centre the mean cosine between candidate and template
 *               gradient vectors is computed over the template's own edge
 *               pixels (|grad T| > 30); the candidate must reach orient_gate.
 *               This is the PatMax-style discriminator: confusers whose edge
 *               radii or shapes differ (a larger blob, a rounded rectangle)
 *               have misaligned or missing gradients there even when their
 *               gray appearance passes. 0.10..0.20 typical on noisy scenes.
 * Needs the training image like shm_set_verify_ncc. Last call wins;
 * per-instance; values ARE stored in the model file and restored by
 * shm_load(). Cost: one extra pass over the template ROI per candidate
 * (~10 us) plus one Sobel (~30 us, only when the drop gate passed); the snap
 * path adds one warp + a two-stage (coarse 2x + full-res refine)
 * matchTemplate per failing candidate (~0.5 ms) and only runs when
 * snap_ncc > 0.
 */
SHM_EXPORT int SHM_CALL shm_set_verify_radial(ShmHandle handle, int32_t enable,
                                              float drop_margin, float snap_ncc,
                                              float core_r, float out_r0, float out_r1,
                                              float snap_radius, float orient_gate);

/*
 * shm_set_verify_pairs: opt-in edge-pair consistency verification of the
 * returned poses (opt-in; default off = bit-identical behaviour). This is the
 * PatMax-style discriminator against MOSAIC false matches: poses where the
 * model overlaps several similar parts at once and harvests genuine edge
 * credit from all of them (typically at a wrong scale, where straight model
 * edges still locally align with the parts' edges). Feature scoring cannot
 * reject those - the edges really are there. Edge PAIRS can: a model edge
 * that sits d px from its opposing edge in the template expects the same
 * spacing in the scene. A mosaic warped back to the template grid has the
 * parts' spacing, not the model's, so its pair distances mismatch.
 *
 * Mechanism: at training-image level, every strong template edge pixel
 * (|grad| > 30, sampled on a 3-px grid) is walked along its gradient
 * direction up to 48 px to find an opposing edge (strong gradient pointing
 * back within 60 deg); the distance D is stored per pixel, per side (+grad
 * and -grad are separate pairs, each its own observation - a pixel whose
 * +grad pair matches but whose -grad pair does not gets half credit). Per
 * candidate the scene is warped to the template grid at the pose (same warp
 * as the other verification gates) and walked identically: the walk starts
 * at the model pixel, or at the strongest candidate gradient within +-2 px
 * when the candidate has none there (reported poses are quantized to whole
 * pixels, so on thin features the model's edge row can miss the sampled
 * pixel). An edge counts consistent when |d_scene - D| <= tol_px (+12% of
 * D, see tol_px); a model pair with no candidate edge even within +-2 px is
 * a FAILED observation (the model's edge is absent), not an excluded one.
 * Candidates with consistent/total < min_frac are dropped. Pixels whose walk
 * would leave the true frame are unverifiable under shm_set_occlusion and
 * excluded (a heavily clipped pose is judged only on its in-frame edges;
 * with nothing checkable it passes).
 *   enable    0 = off (default). 1 = on: gate runs on the raw candidate list
 *             before NMS and before the other verification gates.
 *   tol_px    spacing tolerance in template px, [0.5, 32]; 4 is a sensible
 *             default. A pair counts consistent when its spacing differs
 *             from the template's by at most tol_px + 12% of the template
 *             distance: the relative term is what rejects wrong-scale
 *             mosaics (a 20% scale error on a 40 px pair is 8 px), while
 *             the absolute part absorbs warp/interpolation noise on small
 *             features. A pose refined within ~3% scale still passes.
 *   min_frac  required consistent fraction in (0,1]. Measured on a
 *             multi-part torture set: correct poses score 0.83-0.91,
 *             wrong-scale mosaics 0.62-0.66, so 0.7-0.8 separates cleanly;
 *             0.75 is a good default. Lower it for parts with few paired
 *             edges (thin parts), raise it to reject stronger mosaics.
 *             CAVEAT (measured on Pattern03): a part whose polarity is
 *             partially inverted between template and scene (the detector
 *             itself is polarity-invariant, so such poses match at score
 *             100) can score as low as ~0.44 as a TRUE pose, with plausible
 *             wrong candidates at ~0.39 - calibrate min_frac on the real
 *             scenes; the gate is a wrong-scale/mosaic discriminator, not a
 *             polarity discriminator.
 * NOTE: the gate judges the RAW candidate list BEFORE non-maximum suppression,
 * which is essential: a mosaic's huge footprint suppresses the true pose
 * buried under it, so a post-NMS gate would never see it. It is applied
 * lazily in best-first order while NMS runs: a candidate already overlapping
 * an accepted (gate-passing) result by more than max_overlap is skipped
 * without gating, and the loop ends once max_matches candidates have passed.
 * The result equals gate-all + NMS + top max_matches, so the caller does NOT
 * need a large max_matches buffer for this gate (and a typical
 * max_matches=1 find gates only the candidates ahead of the first passing
 * one). Needs the training image like shm_set_verify_ncc. Last call wins;
 * per-instance; values ARE stored in the model file and restored by
 * shm_load(). Cost: one pair-reference precompute per class per find call,
 * then one Sobel + ~1k walks per gated candidate (typical pose ~1-6 ms).
 */
SHM_EXPORT int SHM_CALL shm_set_verify_pairs(ShmHandle handle, int32_t enable,
                                             float tol_px, float min_frac);

/*
 * shm_set_pipeline: choose the refine/verify order for shm_find().
 *
 *   mode 0 (default): ICP pose refinement first, then the verification gates
 *       judge the refined poses. This is the historical behaviour; every
 *       validated dataset uses it.
 *   mode 1: the verification gates judge the raw (pre-ICP) match poses and
 *       only the survivors are ICP-refined, seeded from the (possibly
 *       snapped) verified pose. When most candidates are rejected this skips
 *       ICP on the rejects (~0.12 ms/candidate saved) at the cost of the
 *       gates seeing a slightly worse pose; the radial snap absorbs most of
 *       that difference. Datasets MUST be re-validated with the mode on
 *       (recall can shift: gates see different pixels than in mode 0).
 *
 * Only meaningful when at least one verifier is enabled; with no verifiers
 * the mode has no effect. Last call wins; per-instance; the value IS stored
 * in the model file and restored by shm_load().
 */
SHM_EXPORT int SHM_CALL shm_set_pipeline(ShmHandle handle, int32_t mode);

/*
 * shm_set_occlusion: occlusion tolerance for shm_find() (opt-in).
 *
 * percent = 0 (default): every model feature must find an edge; a score is a
 *   fraction of the FULL model. This is the historical, validated behaviour.
 * percent = 1..75: up to this percent of the model's features may be missing
 *   (hidden by another object, or outside the scene) and the score is
 *   renormalized over the rest: score = raw*100 / (4*(features - allowed)).
 *   A pose whose visible features match perfectly scores 100 even when 75% of
 *   the part is hidden. This mirrors the occlusion tolerance of HALCON
 *   find_shape_models / Cognex PatMax occlusion settings.
 *
 * With percent > 0, shm_find() additionally searches poses whose template
 * bounding box extends beyond the scene frame: the scene is padded with a
 * replicated border (a black border would create a step edge along the frame
 * that straight model edges could harvest for free credit), and features
 * CLIPPED BY THE FRAME simply find no edge there, so they lower the raw score
 * without renormalizing it: the denominator stays 4*(features - allowed) with
 * allowed = features * percent / 100. A pose with more of the model clipped
 * than the budget allows scores below 100 accordingly; poses with less than
 * 25% of the model inside the frame score 0. So a part partially OUT OF FRAME
 * can be found at its true pose as long as the visible portion matches well.
 * Reported x/y remain in true scene coordinates (a part centre may be outside
 * the frame). Cost: the padded scene is larger, so the coarse search slows
 * down roughly with the padded area (a 50% setting on a large template can
 * multiply find time), and renormalization lowers the bar for EVERY pose -
 * false-positive pressure rises with the percent, so raise min_score
 * accordingly (a heavily renormalized false match can otherwise pass a low
 * threshold). The opt-in verification gates judge occluded poses against the
 * padded border and will typically reject them; disable them or accept the
 * stricter behaviour. ICP refinement may decline a heavily occluded pose
 * (too few correspondences) and fall back to the un-refined pose.
 *
 * Last call wins; per-instance; NOT stored in the model file (re-apply after
 * shm_load(), like shm_set_refine / shm_set_max_candidates).
 */
SHM_EXPORT int SHM_CALL shm_set_occlusion(ShmHandle handle, int32_t percent);

/*
 * Restrict the search to a rectangle of the scene (opt-in; default off =
 * bit-identical behaviour). This is the vendor-standard "search ROI" /
 * "domain": the part is only looked for inside (x, y, w, h) in scene
 * coordinates, and the coarse scan - which costs scan area x features x
 * templates - shrinks with it, so a tight ROI is the cheapest large speedup
 * available (and the standard way to keep an occlusion-tolerant search cheap).
 *
 * Semantics:
 *  - The scene is cropped to the intersection of (x,y,w,h) with the image
    * before anything else. Poses whose model box reaches outside the ROI are
 *    still evaluated (the model is not clipped by the ROI), but features
 *    outside the ROI find no image content there: with shm_set_occlusion off
 *    that lowers the score, with occlusion on the ROI is the frame that
 *    clipping is measured against.
 *  - Returned x/y are in the CALLER's scene coordinates (the crop offset is
 *    added back), so results are directly comparable with a ROI-off find.
 *  - A ROI that does not intersect the image returns zero matches and SHM_OK.
 *  - A ROI smaller than a template's bounding box simply cannot produce that
 *    template's matches; if the ROI is smaller than every template box the find
 *    returns zero matches (SHM_OK).
 * Disable with any negative x/y or w/h <= 0 (e.g. shm_set_search_roi(h, -1, 0,
 * 0, 0)). Last call wins; per-instance; NOT stored in the model file (a search
 * domain belongs to the station, not to the model), and left untouched by
 * shm_load()/shm_clear() - a handle keeps the ROI its station configured.
 */
SHM_EXPORT int SHM_CALL shm_set_search_roi(ShmHandle handle, int32_t x, int32_t y,
                                           int32_t w, int32_t h);

/*
 * Wall-clock budget for shm_find: ms = 0 (default) is off and leaves
 * behaviour bit-identical; otherwise, once ms milliseconds have elapsed
 * since the call STARTED, no further candidate is gated (verification
 * gates / edge-pair gate) or refined (ICP), and the find returns what it
 * already accepted (possibly fewer than max_matches, possibly zero if the
 * budget died before the first candidate passed). The coarse scan is
 * never interrupted, but its time COUNTS against the budget - the knob
 * bounds total cycle time, which is what a station actually needs.
 * Checks happen between candidates, never mid-candidate, so the real
 * return time can overshoot by one candidate's cost. Because the budget is
 * wall-clock, WHICH results come back can depend on machine load: use it
 * as a cycle-time guard, not as a deterministic filter. ICP-refinement
 * expiry leaves the remaining candidates at their pre-ICP (parabolic)
 * pose rather than dropping them. ms in [0, 3.6e6]. Not stored in the
 * model file (a cycle-time budget belongs to the station).
 */
SHM_EXPORT int SHM_CALL shm_set_timeout_ms(ShmHandle handle, double ms);

/*
 * Edge-polarity requirement. The detector is polarity-invariant by
 * construction (gradient orientation is quantized mod 180 deg), so a
 * dark-on-light template matches a light-on-dark instance at full score -
 * by design, and today's default. mode:
 *   0 ignore (default): polarity is not checked; bit-identical.
 *   1 same: reject candidates whose scene gradient field at the model's
 *     strong edge pixels is on average OPPOSITE to the template's (mean
 *     cosine < 0). A polarity-inverted match is dropped; ambiguous
 *     candidates (near-zero mean cosine) pass - this is a same/inverted
 *     discriminator, not a contrast gate. Candidates with nothing to judge
 *     (flat patch) pass vacuously. Runs as part of the verification family:
 *     it needs the same scene->template warp as the other gates and costs
 *     one extra gradient pair per candidate. A scene whose polarity is
 *     PARTIALLY inverted (some edges flipped, some not - e.g. Pattern03
 *     4.png, NCC(E,T) = -0.86 at the true pose) sits near mean cosine 0 and
 *     is NOT reliably separable; calibrate on real scenes.
 * Persisted in the model file.
 */
SHM_EXPORT int SHM_CALL shm_set_polarity(ShmHandle handle, int32_t mode);

#ifdef SHM_PROFILE
/* Diagnostics only: these exist solely in builds that define SHM_PROFILE
 * (the shm_prof harness). They accumulate wall time per pipeline phase and
 * print a summary; the shipped shm.dll never compiles them. */
SHM_EXPORT void SHM_CALL shm_profile_reset(void);
SHM_EXPORT void SHM_CALL shm_profile_dump(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SHM_API_H */
