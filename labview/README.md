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
    pyramid_depth 2 (default), 3, or 0 (auto). Depth 3 adds a 1/16-resolution
    pass that only helps when the object is small relative to the scene; leave
    at 2 for large templates. With 0 (auto) the depth is chosen from the first
    template's size at shm_add_template time: any side < 96 px -> depth 3,
    otherwise depth 2; the model file always stores the resolved concrete depth
    (2 or 3), never 0. Call before shm_add_template / shm_load. Stored in the
    model file and restored by shm_load.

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
    pyramid level). Coarse-level (1/8-res) scores are systematically lower
    than full-resolution scores, so a genuine object can be dropped by the
    coarse pass before level-0 refinement ever sees it — symptom: the part is
    found at a low min_score but not at the one you want. 0.7 is a good
    starting point; the relaxation only adds coarse-level candidates, every
    returned match still passes the FULL min_score at level 0. No measurable
    runtime cost when results are unchanged (measured on the test scene).
    Not stored in the model file; re-applied automatically after shm_load /
    shm_clear, but per-instance — set it again after shm_create in a new
    session. Any time is safe (does not invalidate templates).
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

## shm_save / shm_load

```
shm_save (handle, path C string) -> I32
shm_load (handle, path C string) -> I32   (replaces all models)
```

Typical production startup: `shm_create` → `shm_load("models.yml")` →
spawn workers → each worker runs `shm_find` per frame.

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
