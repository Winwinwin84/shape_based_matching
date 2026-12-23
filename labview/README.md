# LabVIEW integration — shm.dll Call Library Function Node

Target: LabVIEW 2020+ (64-bit). Deploy `shm.dll` + `opencv_world4140.dll` in one
folder (same directory, or on PATH). `shm.dll` is /MT (static CRT);
`opencv_world4140.dll` needs the **VC++ 2015-2022 x64 redistributable**
(already present on any machine that has run LabVIEW 2020+).

All functions are `__stdcall`, reentrant ("Run in any thread" in the CLFN
thread usage dropdown). No function may be called after `shm_destroy`.

## Data type mapping

| C type        | LabVIEW CLFN type                                  |
|---------------|----------------------------------------------------|
| `void*`       | Pointer (the ShmHandle)                            |
| `int32_t`     | 4-byte signed integer                              |
| `float`       | Single (4-byte float)                              |
| `double`      | Double                                             |
| `const char*` | C string pointer (ANSI)                            |
| `uint8_t*`    | Array handle → pass 2D U8 array or IMAQ pixel ptr  |
| return int    | 4-byte signed integer                              |

Pass `0` for `step` when the image is tightly packed (normal case, including
IMAQ mono8 images).

## shm_create / shm_destroy

```
shm_create(void) -> Pointer            (call once at startup)
shm_destroy(Pointer)                    (call at shutdown)
```

## Optional startup config

```
shm_set_num_threads(I32 n) -> I32
    Internal worker threads used inside one shm_find for per-image work
    (gradient quantization, response maps). Default 4. If LabVIEW already
    runs N parallel workers, set 1 to avoid oversubscribing the CPU.
    Process-wide; call once at startup before any finds. n<=0 restores 4.

shm_set_config(handle, I32 pyramid_depth) -> I32
    pyramid_depth 2 (default), 3, or 0 (auto). Depth 3 adds a coarser
    (1/4-resolution) first pass that prunes far more full-resolution refinements,
    so it is usually faster - but only if the template still has enough edges at
    that scale to match reliably. With 0 (auto) the depth is inspected at
    shm_add_template time: the deepest level is chosen whose coarsest template
    still yields at least max(8, num_features/16) model points, so a template too
    small to survive the coarse pass stays at depth 2 instead of being missed.
    The model file always stores the resolved concrete depth (2 or 3), never 0.
    Call before shm_add_template / shm_load. Stored in the model file and
    restored by shm_load.

shm_set_subpixel(handle, I32 enable) -> I32
    enable 0 (default) or 1. With 1, the reported x/y get a sub-pixel
    correction fitted to the response surface around the integer match
    (measured: position error RMS ~1.2 px -> ~0.4 px). Angle/scale stay at the
    trained template resolution; score, count and determinism are unchanged,
    and the time cost is negligible. Not stored in the model file — call it
    after shm_load too (any time is safe; per-instance). This is an alias for
    shm_set_refine(handle, enable ? 1 : 0); last call of the two wins.

shm_set_refine(handle, I32 mode) -> I32
    mode 0 (default) = report the integer template match unchanged;
    mode 1 = parabolic sub-pixel position (identical to shm_set_subpixel(1));
    mode 2 = ICP SE(2) refinement: sub-pixel position AND sub-degree angle.
    Mode 2 fits the template's edge points to the scene gradients around the
    match (translation + rotation only; scale is NOT refined and the score
    stays the template-match score). Measured on rotated synthetic
    composites: angle RMS 1.68 deg -> 0.09 deg, position RMS 0.76 px ->
    0.08 px. Corrections are bounded (+-3 deg / +-3 px) and rejected
    silently — falling back to the mode-1 result — when the fit is not
    trustworthy (pure-noise scene, heavy occlusion). Cost <= 1 ms per
    returned match. mode < 0 or > 2 -> SHM_ERR_INVALID_ARG. Last call wins
    (over shm_set_subpixel too); not stored in the model file; re-applied
    automatically after shm_load / shm_clear; per-instance; callable any
    time (does not invalidate templates).

shm_set_max_deformation(handle, Single px) -> I32
    Correspondence distance cap in pixels for the ICP refinement (mode 2
    only). Default 3.0 = current behaviour, bit-identical. Each template
    edge point may only pair with a scene gradient pixel within px of its
    predicted position, so this bounds how far local deformation can pull
    the fit: smaller = stricter (clean edges, resists clutter), larger =
    more tolerant of deformed parts (values > 3 widen the correspondence
    search window and cost proportionally more time). On clean parts a
    larger cap can REDUCE accuracy (distant parallel edges can win the
    correspondence test -> pulled-off or rejected fit); raise it only for
    genuinely deformed parts. px in [0.5, 8.0];
    outside -> SHM_ERR_INVALID_ARG. Last call wins; not stored in the model
    file; per-instance; callable any time.

shm_set_score_relax(handle, Single factor) -> I32
    factor 0.3..1.0, default 1.0 = current behavior (full min_score at every
    pyramid level). Coarse-level scores are systematically lower than
    full-resolution scores (the coarsest search image is 1/2 resolution at
    depth 2, 1/4 at depth 3), so a genuine object can be dropped by the
    coarse pass before level-0 refinement ever sees it — symptom: the part is
    found at a low min_score but not at the one you want. 0.7 is a good
    starting point; the relaxation only adds coarse-level candidates, every
    returned match still passes the FULL min_score at level 0. No measurable
    runtime cost when results are unchanged (measured on the test scene).
    Not stored in the model file; re-applied automatically after shm_load /
    shm_clear, but per-instance — set it again after shm_create in a new
    session. Any time is safe (does not invalidate templates).

shm_set_auto_contrast(handle, I32 enable) -> I32
    enable 0 (default) keeps the fixed gradient thresholds (weak 30 / strong 60,
    squared-gradient units). With 1, both thresholds are estimated from each
    template's own gradient histogram at training time (strong = 90th percentile
    of the gradient magnitude, weak = 55th, clamped to [10, 200]), which suits
    low-contrast or reflective parts the fixed values under- or over-segment.
    Call BEFORE shm_add_template / shm_train_from_samples — it affects training,
    not matching, so it has no effect on an already-trained model. Per-instance,
    not stored in the model file, so re-apply it after shm_create in a new
    session if you rely on it. Default 0 is bit-identical to earlier builds.

shm_set_max_candidates_global(handle, I32 K) -> I32
     Bounds the TOTAL number of coarse candidates that reach full-resolution
     refinement, across all trained angle/scale variants together (default
     0 = unlimited = bit-identical). shm_set_max_candidates caps each variant
     separately, which does not bound the aggregate: a low min_score or
     shm_set_occlusion can let millions of positions through the coarse gate
     in total, and level-0 refinement then dominates the find. Measured on the
     occlusion benchmark (2534 templates, 50% tolerance, threshold 30):
     9548 ms -> 1021 ms per find at K = 512, same recall and same scores.
     Choose K with margin over the worst coarse rank your scenes can produce
     (512 covered a worst observed rank of 138; very low thresholds on
     cluttered scenes want more). K < 0 -> SHM_ERR_INVALID_ARG. Applies after
     the per-template caps. The kept set is a strict total order (score, then
     template, then raster position), so results stay deterministic and
     concurrent finds stay bit-identical to single-threaded. Last call wins;
     not stored in the model file; per-instance; callable any time.

shm_set_icp_float_points(handle, I32 enable) -> I32
     Refine mode 2 only (ICP SE(2)). Rotated template variants store their
     feature points rounded to integer pixels, so the ICP model carries up
     to 0.5 px of per-point rounding noise that changes with the variant
     angle. enable != 0 makes the ICP fit the exact float points instead
     (stored in the model file since this feature; older model files simply
     keep the old behaviour). Measured on the exact-GT self-rotation set:
     position p95 2.33 -> 1.28 px, angle p95 1.00 -> 0.15 deg; the coarse
     search and score are untouched. Default 0 = bit-identical. Last call
     wins; not stored in the model file; per-instance; callable any time.

shm_set_subpixel_estimator(handle, I32 mode) -> I32
     Sub-pixel peak estimator for refine modes 1 and 2 (mode 2: also the ICP
     seed). 0 (default) = parabola through the 3 coarse response samples
     around the peak - bit-identical legacy. 1 = pedestal-subtracted centroid
     of the 5x5 response window: unbiased for symmetric responses of any
     width (the parabola is spread-biased on blurred/rounded parts) and
     costs nothing extra. Measured on the exact-GT self-rotation set:
     refine-1 median 1.48 -> 1.41 px, p95 2.78 -> 2.66 px; as ICP seed p95
     1.28 -> 1.18 px. mode < 0 or > 1 -> SHM_ERR_INVALID_ARG. Last call
     wins; not stored in the model file; per-instance; callable any time.

shm_set_icp_scale(handle, I32 enable) -> I32
     Refine mode 2 only: the ICP additionally fits an isotropic SCALE
     correction (similarity transform), reported as grid scale x fitted
     correction; the scale is centred on the reported anchor so positions
     keep their exact meaning. Use when instance scale varies between the
     trained scale-grid points: exact-GT self-scale set scale error median
     0.0125 -> 0.0016, pos median 0.73 -> 0.57 px; a coarser scale grid
     (step 0.1) + this flag beats the fine grid (0.05) without it at ~half
     the scale-axis training cost. Leave OFF if scale never varies (small
     tail cost on scale-1 parts). Score never affected. enable = 0 (default)
     = bit-identical legacy. Last call wins; not stored in the model file;
     per-instance; callable any time.

shm_set_icp_corr(handle, I32 mode) -> I32
     Refine mode 2 only: the correspondence TARGET (the scene pixel each
     model point is pulled toward). mode 0 (default) = the best integer
     pixel; mode 1 = the score-weighted centroid of the accepted window
     candidates (a subpixel estimate of the true edge). The integer target
     carries up to 0.5 px quantization noise per correspondence that tripped
     the acceptance guards on borderline poses and dropped them to the coarse
     seed; the centroid removes it. Exact-GT self-rotation set: ICP
     acceptance 263 -> 287 of 288, position p95 ~2.5 -> 0.88 px, max 3.46 ->
     3.01 px; F435 median 1.27 -> 0.88 px. The search and the score are
     untouched. mode 0 (default) = bit-identical legacy. Last call wins; not
     stored in the model file; per-instance; callable any time.
```

## shm_add_template (training VI — run once, or at startup after shm_load)

```
shm_add_template(
  handle            Pointer
  gray              Pointer  <- U8 2D array or IMAQ pixel ptr
  width  height     I32      <- cols, rows
  step              I32      <- 0 = packed
  mask              Pointer  <- pass a NULL constant pointer if unused
  angle_start       Single   e.g. 0
  angle_extent      Single   e.g. 360 (0 = no rotation invariance)
  angle_step        Single   e.g. 1  (<=0 -> 15)
  scale_min         Single   0 = single scale 1.0
  scale_max         Single   0
  scale_step        Single   0
  num_features      I32      0 = default; 128 recommended
  class_id          C string "part_a"
) -> I32 error (0 = OK)
```

For IMAQ images: `IMAQ GetImagePixelPtr` (U8) + `IMAQ GetImageSize` (cols/rows)
— zero copy into the DLL.

## shm_add_template_roi (training from a ROI in a larger image — recommended when the template is a crop)

Same role as `shm_add_template`, but you pass the **whole source image** plus the
object rectangle; the DLL keeps `context_pad` px of real surroundings as gradient
context and masks training to the ROI. This removes the ~70 self-match ceiling a
tight crop hits (features at the crop border can never match in the field) — true
instances score ~90–100 instead. Reported pose is the ROI centre, identical to a
tight-crop model, so it is a drop-in.

```
shm_add_template_roi(
  handle            Pointer
  gray              Pointer  <- the FULL source image (U8 2D array / IMAQ ptr)
  width  height     I32      <- source cols, rows
  step              I32      <- 0 = packed
  roi_x roi_y       I32      <- object rectangle top-left in the source
  roi_w roi_h       I32      <- object rectangle size
  context_pad       I32      <- 12 recommended (min ~6)
  angle_start       Single   e.g. 0
  angle_extent      Single   e.g. 360 (0 = no rotation invariance)
  angle_step        Single   e.g. 1  (<=0 -> 15)
  scale_min         Single   0 = single scale 1.0
  scale_max         Single   0
  scale_step        Single   0
  num_features      I32      0 = default; 128 recommended
  class_id          C string "part_a"
) -> I32 error (0 = OK)
```

For IMAQ: pass the full image's pixel pointer + size, and wire the ROI rectangle
as four I32s. If the ROI is nearer an image edge than `context_pad`, that side is
zero-filled (features there degrade like a tight crop) — keep margin where you can.

## shm_train_from_samples (multi-sample training — optional, replaces shm_add_template for a class)

Trains one class from several **pre-aligned** crops of the same object and keeps only
the edge features that recur across them (automatic contour pruning): reflections,
shadows and noise that hit the object in only some samples are dropped.

```
shm_train_from_samples(
  handle            Pointer
  num_samples       I32      >= 1 (1 == shm_add_template on that image)
  gray_stack        Pointer  <- num_samples U8 images of width*height laid out back
                                to back; image s starts at gray_stack + s*height*step
  width  height     I32      cols, rows (same for every sample)
  step              I32      0 = packed
  mask_stack        Pointer  NULL if unused, else same stacked layout as gray_stack
  angle_start       Single   e.g. 0
  angle_extent      Single   e.g. 360 (0 = no rotation invariance)
  angle_step        Single   e.g. 1  (<=0 -> 15)
  scale_min         Single   0 = single scale 1.0
  scale_max         Single   0
  scale_step        Single   0
  num_features      I32      0 = default; 128 recommended
  min_support       Single   (0,1]; a feature is kept if it appears in at least
                             round(min_support*num_samples) samples. 1.0 = every
                             sample (strictest). Pruning bites for num_samples >= 3.
  class_id          C string "part_a"
) -> I32 error (0 = OK)
```

Samples must be the same size with the object at the same position/orientation/scale
in each (this function does not register them). In LabVIEW, stack the per-sample U8
arrays into one 1D byte array (or a 3D U8 array flattened) and pass its pointer.

## shm_find (run in every worker — thread-safe, any number of workers)

```
shm_find(
  handle        Pointer
  gray          Pointer   <- IMAQ pixel ptr or U8 array
  width height  I32
  step          I32       <- 0
  class_id      C string  <- "" = search all models
  min_score     Single    e.g. 90
  max_matches   I32       <- capacity of output arrays, e.g. 16
  max_overlap   Single    0.5 (0 disables duplicate suppression)
  xs ys angles scales scores
                Double arrays, pre-allocated to max_matches
                (Array handle, "Pass as pointer")
  out_count     I32*      <- pointer to an I32
) -> I32 error
```

`xs/ys` are the center of the template image you trained with, in scene pixel
coordinates (0-based; fractional when `shm_set_subpixel` is on). `angles` uses
the same sign convention as `angle_start/angle_extent`. `scales` is relative to
the trained template.

## shm_score_visualization (optional diagnostic — why did it score what it scored?)

Takes one pose back from `shm_find` and reports which model features actually found
their edge in the scene. Use it to find out *where* a match is weak (shadow, texture,
a neighbouring part covering it) instead of guessing from a single scalar score, and
as a free occlusion / missing-part measure.

```
shm_score_visualization(
  handle            Pointer
  gray              Pointer   <- same image shm_find was called on
  width height      I32
  step              I32       <- 0
  class_id          C string
  x y angle scale   Double    <- one pose from shm_find
  max_unmatched     I32       <- capacity of the two arrays below (0 = counts only)
  out_matched       I32*      <- features found with the modelled orientation
  out_partial       I32*      <- found one orientation bin off (pass NULL if unused)
  out_total         I32*      <- all level-0 model features
  out_unmatched_x   Double array  <- scene coords of features with NO edge found
  out_unmatched_y   Double array
  out_unmatched_count I32*    <- how many coordinates were written
) -> I32 error
```

The counts reproduce the score exactly, because they *are* the score's own per-feature
credit (4 = right orientation, 3 = adjacent bin, 0 = no edge):

```
score = (4*out_matched + 3*out_partial) * 100 / (4*out_total)
```

So `out_matched/out_total*100` alone sits *below* the score whenever some contours are
one bin off — that is expected, not a bug. The occlusion signal is
`out_total - out_matched - out_partial` (features with no edge at all) together with
their coordinates. Read-only: safe to call from a worker thread alongside `shm_find`.
Measured on the test scene: reported 98.0469 vs recomputed 98.0469; with a patch of
background painted over the part, presence drops 100% -> 89.8% and all 13 missing
features land inside the painted patch.

## shm_measure_null_score (threshold calibration from a negative scene)

```
shm_measure_null_score(
  handle          Pointer
  gray            Pointer   <- a NEGATIVE frame: no instances (empty line, or
                              instances painted out)
  width height    I32
  step            I32       <- 0
  class_id        C string
  step_px         I32       <- pose lattice step (>= 4; 8 is a good default)
  angle_step_deg  Double    <- angle thinning (<= 0 = all trained variants)
  out_mean        Double*   <- mean chance score
  out_p99         Double*   <- 99th percentile chance score
  out_max         Double*   <- max chance score (hard ceiling)
  out_poses       I32*      <- poses scored (nullable)
) -> I32 error
```

Scores the model at every lattice pose x trained angle and reports what the
score reaches by chance. Set `min_score` above `out_max` and chance can never
cross it. On clean backgrounds the gap to true instances is wide (F435: null
max 51-56 vs TP >= 68). On structured substrates the ceiling can sit above
the weakest true instance (HSSM: null max ~51-55 vs TP min 30-46) - then no
raw threshold separates and the verification gates carry the load; this call
quantifies that before deployment. One-off cost ~0.1-4 s per scene. Read-only:
thread-safe alongside `shm_find`.

## shm_measure_clutter (second axis: is the scene around the match explained?)

```
shm_measure_clutter(
  handle          Pointer
  gray            Pointer   <- same image shm_find was called on
  width height    I32
  step            I32       <- 0
  class_id        C string
  count           I32       <- number of poses below (0 = no-op success)
  xs ys angles scales       <- Double arrays, poses from shm_find (any subset)
  radius_px       I32       <- 0 = default 10 (explanation radius, see manual)
  out_clutter     Double*   <- 100 * unexplained edge px / model feature count
  out_contrast    Double*   <- local gradient-magnitude p99 (0..1443)
  out_edge_px     I32*      <- raw unexplained pixel count (nullable)
  out_total       I32*      <- model feature count used (nullable)
) -> I32 error
```

`clutter` counts strong scene edges near the part that NO model feature
claims (orientation not within +/-1 bin of any feature within the radius):
~0 when the part explains its surroundings, high when neighbours, structure
or dirt surround the match. `contrast` is the local scene gradient level -
thresholds tuned at contrast 900 can be dead at 150. Both are RELATIVE:
calibrate on your own known-good poses, never compare absolute values across
parts. Measured (exp 011): on HSSM, where the raw score cannot separate
confusers from true instances, a score+clutter gate removed 55.5% of
confusers at zero true-instance cost vs 26.7% for score alone. Cost ~7-13 ms
per batch of 1-32 poses (one quantize pass dominates). Read-only: thread-safe
alongside `shm_find`.

## shm_get_train_report (did every variant actually train?)

```
shm_get_train_report(
  handle          Pointer
  class_id        C string    <- trained class (required, not nullable)
  out_expected    I32*        <- (angle, scale) variants requested at train time
  out_trained     I32*        <- variants actually trained
) -> I32 error
```

`shm_add_template` returns SHM_OK when at least one variant trained - a variant
whose feature extraction fails (e.g. a scale that shrinks the part below the
feature floor) is skipped silently. Call this right after training:
`out_trained < out_expected` means degraded angular/scale coverage despite
SHM_OK (e.g. scale grid 0.05..1.0 trains only the 1.0 variant: expected 2,
trained 1). After `shm_load` the requested count is not stored in the model
file, so both outputs report the loaded variant count. Read-only; thread-safe
alongside `shm_find`. See `docs/review/experiments/021_housekeeping_train_report.md`.

## shm_save / shm_load

```
shm_save (handle, path C string) -> I32
shm_load (handle, path C string) -> I32   (replaces all models)
```

Typical production startup: `shm_create` → `shm_load("models.yml")` →
spawn workers → each worker runs `shm_find` per frame.

## shm_setup (one-call bring-up from a setup file)

```
shm_setup (handle, path C string, out_min_score Double* ) -> I32
```

`out_min_score` is a **Double** passed by reference (a 1-element Double control
wired as a pointer, like `shm_find`'s `out_count`); read it after the call and
feed it to `shm_find`'s `min_score`. Pass a NULL pointer to ignore it.

Reads a YAML setup file (written by `docs/review/tools/tuner.py` or by hand),
applies the production settings, trains the template, and returns the
calibrated threshold — so a tuned station's whole startup is
`shm_create` → `shm_setup("setup_best.yml", &gate)` → workers run
`shm_find(..., gate, ...)`. Relative image paths in the file resolve against
the file's folder, so keep `setup_best.yml` next to its `template.png` /
`source.png`. It replaces any models on the handle (call before spawning
workers). Errors: -4 file/image unreadable, -2 missing key or bad ROI, -3
training failed. See USER_MANUAL § 13.10 for the tuner workflow. The tuner's
Template constraints (min/max angle) become `angle_start` / `angle_extent` in
the yml; `target qty` is a tuner validation setting and is not stored there.

## Error handling

Any negative return is an error; wire `shm_last_error() -> C string` to a
one-shot error cluster. Codes: -1 bad handle, -2 bad args, -3 training failed
(no features), -4 file I/O, -5 find before training, -6 internal.

## Threading rules

- Train/load on one thread before starting workers (or serialize training).
- `shm_find` is fully concurrent — N workers on one handle is the intended
  usage. Each call allocates ~20–30 MB at 1024×1024; budget RAM per worker.
- Batch all models into ONE `shm_find` call per image (response maps are
  shared across models within a call).
