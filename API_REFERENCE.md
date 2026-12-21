# shm.dll — API Reference

Complete per-function reference for the `shm.dll` shape-based matching library:
every export, its arguments, outputs, defaults, thread-safety and persistence.

* **Companion documents:** [USER_MANUAL.md](USER_MANUAL.md) (task-oriented guide:
  "how do I train a part that rotates?", recipes, diagnostics) and
  [labview/README.md](labview/README.md) (per-function CLFN wiring). The
  authoritative source is [shm_api.h](shm_api.h) — this document mirrors it.
* **Scope:** `shm.dll` version on branch `feature/shm-dll-api`, 2026-12-21.

---

## Contents

1. [General model](#1-general-model) — ABI, handles, images, errors, threading, persistence
2. [Return codes](#2-return-codes)
3. [Function reference](#3-function-reference)
   - [Lifecycle](#lifecycle) · [Training](#training) · [Model management](#model-management)
   - [Search](#search) · [Pose accuracy](#pose-accuracy) · [Speed & candidates](#speed--candidates)
   - [Image adaptation](#image-adaptation) · [Verification gates](#verification-gates) · [Measurement & diagnostics](#measurement--diagnostics)
4. [LabVIEW integration](#4-labview-integration)
5. [Typical call sequences](#5-typical-call-sequences)
6. [Settings quick table](#6-settings-quick-table)

---

## 1. General model

### 1.1 Binary and ABI

| property | value |
|---|---|
| platform | Windows x64 only |
| calling convention | `__stdcall` (LabVIEW: *Standard Windows*) |
| C runtime | `/MT` static — no CRT DLL dependency |
| dependencies | `opencv_world4140.dll` (same folder or on PATH; needs the VC++ 2015-2022 x64 redistributable) |
| boundary rule | no C++ exception ever crosses the API; every call returns `SHM_OK` or a negative code |

### 1.2 Handles

`ShmHandle` (a `void*`) is one matcher instance: a set of trained models plus
per-instance settings. Create once at startup (`shm_create`), share with all
worker threads, destroy at shutdown (`shm_destroy`). Never construct a handle
yourself; never use one after `shm_destroy`.

### 1.3 Images

All image arguments are **8-bit grayscale, row-major**. `step` is the byte
distance between rows: pass **0** for tightly packed buffers (the normal case,
including IMAQ mono8 images and LabVIEW 2D U8 arrays). Colour and 16-bit
images must be converted by the caller first. Buffers are wrapped zero-copy
when no alignment padding is needed — the DLL never copies your scene unless it
must pad for the pyramid.

### 1.4 Errors

Every function returns `int` (`SHM_OK` = 0 or a negative code). On any negative
return call `shm_last_error()` for a human-readable message naming the function
and reason. The message is **per thread**: a worker only ever sees its own last
error.

### 1.5 Threading

* One handle can be shared by any number of threads.
* `shm_find` and all read-only queries (`shm_score_visualization`,
  `shm_get_coverages`, `shm_measure_*`, `shm_num_templates`,
  `shm_get_train_report`, `shm_get_model_features`) are safe to call
  concurrently — results are bit-identical to single-thread calls.
* `shm_add_template` / `shm_add_template_roi` / `shm_train_from_samples` /
  `shm_load` / `shm_clear` take an exclusive lock (they serialize against
  finds). Recommended pattern: **train/load once at startup, then only find**.
* `shm_set_*` calls are cheap stores; last call wins. Call them at startup for
  determinism. `shm_set_num_threads` is process-wide — call before any finds.

### 1.6 What a model file stores

`shm_save` serializes the trained models, the training image (for the
verification gates), the resolved pyramid depth, and the **verification-family
settings** (`verify_ncc`, `verify_shape`, `verify_radial`, `verify_pairs`,
`pipeline`, `polarity`). Everything else is a *station* setting and must be
re-applied after `shm_load` — see the [quick table](#6-settings-quick-table).

### 1.7 The score

`score = (4·matched + 3·partial) · 100 / (4·total)` — per model feature: 4
credit if the scene shows an edge with the modelled orientation, 3 if the edge
is found one orientation bin off, 0 if no edge. With `shm_set_occlusion(p)` the
denominator becomes `4·(total − allowed)`, `allowed = total·p/100`.

---

## 2. Return codes

| code | value | meaning |
|---|---|---|
| `SHM_OK` | 0 | success |
| `SHM_ERR_INVALID_HANDLE` | −1 | NULL or destroyed handle |
| `SHM_ERR_INVALID_ARG` | −2 | bad argument (size, ROI, range, undersized output…) |
| `SHM_ERR_TRAIN_FAILED` | −3 | no features could be extracted (template too small/flat, mask excludes everything) |
| `SHM_ERR_IO` | −4 | save/load failure (path, unreadable/corrupt file) |
| `SHM_ERR_NOT_TRAINED` | −5 | find/query on a class with no templates, or a gate needs the training image and the model file lacks it |
| `SHM_ERR_INTERNAL` | −6 | unexpected internal error — read `shm_last_error()` |

Functions returning `int` (e.g. `shm_num_templates`) return one of these
negative codes on error instead of a value.

---

## 3. Function reference

Format: C signature, then arguments, then returns/notes. "Stored" = the value
is written to the model file by `shm_save` and restored by `shm_load`.

### Lifecycle

#### `shm_create`

```c
ShmHandle shm_create(void);
```

Create an empty matcher instance. Returns `NULL` only on allocation failure.
All per-instance settings start at their documented defaults.

#### `shm_destroy`

```c
void shm_destroy(ShmHandle handle);
```

Destroy an instance. Safe even while other threads are inside `shm_find`:
in-flight calls finish on a still-valid object. No return value.

---

### Training

#### `shm_add_template`

```c
int shm_add_template(ShmHandle handle,
                     const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                     const uint8_t* mask /* nullable */,
                     float angle_start, float angle_extent, float angle_step,
                     float scale_min, float scale_max, float scale_step,
                     int32_t num_features, const char* class_id);
```

Train one model: generate rotated/scaled variants of the template and extract
edge features from each.

| argument | type | meaning |
|---|---|---|
| `handle` | ShmHandle | instance |
| `gray` | uint8_t* | template image, `width × height` |
| `width, height` | int32 | template size |
| `step` | int32 | row stride bytes; 0 = packed |
| `mask` | uint8_t* / NULL | NULL = whole image is the object; non-zero pixels mark the object region |
| `angle_start` | float | first angle, degrees |
| `angle_extent` | float | extent from start (may be negative); **0 = single angle**; endpoints inclusive; a full-circle extent does not duplicate 0°/360° |
| `angle_step` | float | degrees between variants; ≤0 → default 15°. Finer = more accurate, slower find and bigger model |
| `scale_min` | float | ≤0 → single scale 1.0 |
| `scale_max, scale_step` | float | scale grid, endpoints inclusive; step ≤0 → 0.5 |
| `num_features` | int32 | edge features per variant; 0 = library default; 64–256 typical (128 is the usual choice). More = more accurate, slower |
| `class_id` | const char* | model name, e.g. `"part_a"`; unique per model |

Returns `SHM_OK` or `SHM_ERR_TRAIN_FAILED`. **Note:** OK means *at least one*
variant trained — call `shm_get_train_report` to detect silently skipped
variants. If the template is a crop of a larger scene, prefer
`shm_add_template_roi` (border-ceiling effect, see its entry).

#### `shm_add_template_roi`

```c
int shm_add_template_roi(ShmHandle handle,
                         const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                         int32_t roi_x, int32_t roi_y, int32_t roi_w, int32_t roi_h,
                         int32_t context_pad,
                         float angle_start, float angle_extent, float angle_step,
                         float scale_min, float scale_max, float scale_step,
                         int32_t num_features, const char* class_id);
```

**Recommended training path when the template is a crop of a scene.** Trains
from the ROI *inside its real scene context*: a tight crop has no pixels
beyond its border, so features within ~5 px of the crop edge are extracted
from replicated gradients that do not exist in the scene and can never match —
capping the achievable score near 70 instead of ~100. This export keeps the
real surroundings as gradient context while restricting features to the ROI.

| argument | meaning |
|---|---|
| `gray, width, height, step` | the **full source image**, not the crop |
| `roi_x, roi_y, roi_w, roi_h` | object rectangle inside the source |
| `context_pad` | pixels of real scene kept around the ROI as context. ≥6 required (gradient support radius), **12 recommended**. Where the ROI is closer than `pad` to the source edge, that side is zero-filled |

Pose convention: `shm_find` reports the ROI centre `(roi_x + roi_w/2, roi_y +
roi_h/2)` — identical to `shm_add_template` on the tight crop, so this is a
drop-in that improves scores, never the reported position. Returns `SHM_OK`,
`SHM_ERR_INVALID_ARG` (bad ROI), or `SHM_ERR_TRAIN_FAILED`.

#### `shm_train_from_samples`

```c
int shm_train_from_samples(ShmHandle handle, int32_t num_samples,
                           const uint8_t* gray_stack, int32_t width, int32_t height, int32_t step,
                           const uint8_t* mask_stack /* nullable */,
                           float angle_start, float angle_extent, float angle_step,
                           float scale_min, float scale_max, float scale_step,
                           int32_t num_features, float min_support, const char* class_id);
```

Train from several **pre-aligned** samples of the same object; keeps only edge
features that recur across samples (automatic pruning of reflections,
shadows, noise that appear in some samples only).

| argument | meaning |
|---|---|
| `num_samples` | ≥1 (1 ≡ `shm_add_template`) |
| `gray_stack` | samples laid out back-to-back; sample *s* starts at `gray_stack + s·height·step_eff`, `step_eff = (step>0 ? step : width)` |
| `mask_stack` | NULL or same stacked layout |
| `min_support` | (0,1]: a feature is kept if present in ≥ `clamp(round(min_support·num_samples),1,N)` samples. Pruning only bites for N ≥ 3 |

**Samples must be pre-aligned** (same position/orientation/scale in every
sample) — this function does not register them. Returns `SHM_ERR_TRAIN_FAILED`
if no feature survives the vote.

---

### Model management

#### `shm_save` / `shm_load`

```c
int shm_save(ShmHandle handle, const char* path);
int shm_load(ShmHandle handle, const char* path);
```

Serialize all trained models to a single YAML file / load them back. Loading
**replaces** everything currently in the instance. Stored: models, training
images, resolved pyramid depth, verification-family settings. Not stored:
refine/ICP knobs, candidate caps, occlusion, auto_contrast, feature
sensitivity, score relax, sub-pixel estimator (see [§6](#6-settings-quick-table)).
Returns `SHM_ERR_IO` on path/format failure.

#### `shm_clear`

```c
int shm_clear(ShmHandle handle);
```

Remove all trained models. Settings behave as documented per setter (most are
re-applied automatically; the search ROI is untouched).

#### `shm_setup`

```c
int shm_setup(ShmHandle handle, const char* config_path,
              double* out_min_score /* nullable */);
```

One-call station bring-up from a **setup file** (YAML — the format written by
`docs/review/tools/tuner.py`, or by hand). The file carries the template image
(or a source image + ROI for the context recipe), the training parameters, the
production settings, and the calibrated `min_score`. Fixed order of
operations: pre-train settings (pyramid depth, auto_contrast, feature
sensitivity) → train → post-train settings (refine family, candidate caps,
occlusion, polarity). Every step runs through the normal exported functions,
so their validation and error messages apply unchanged. Relative image paths
resolve against the config file's directory. `out_min_score` (nullable)
receives the calibrated threshold to pass to `shm_find`.

Production sequence becomes: `shm_create → shm_setup → shm_find(min_score)`.
Full key list in `shm_api.h`. Notes: plain hand-written YAML is accepted (the
`%YAML:1.0` directive is added automatically when missing); the `subpixel` key
is an alias for `refine: 1` and is ignored when `refine` is present. Returns
`SHM_ERR_IO` (config/image unreadable), `SHM_ERR_INVALID_ARG` (missing keys,
bad ROI), or the training error code. Takes an exclusive lock like training —
call at startup, not per frame. See USER_MANUAL §13.10 for the tuner workflow
that produces the file.

---

#### `shm_num_templates`

```c
int shm_num_templates(ShmHandle handle, const char* class_id /* nullable */);
```

Number of trained variants for a class (NULL/"" = total across classes).
Negative = error code. 0 means the class was never trained/loaded. Read-only,
thread-safe.

#### `shm_get_train_report`

```c
int shm_get_train_report(ShmHandle handle, const char* class_id,
                         int32_t* out_expected, int32_t* out_trained);
```

Training completeness: `out_expected` = (angle × scale) variants **requested**
at train time, `out_trained` = variants actually trained. `trained < expected`
means degraded angular/scale coverage despite `SHM_OK` (e.g. a scale that
shrinks the part below the feature floor). For a model restored by `shm_load`
both report the loaded count (requested count is not stored). `SHM_ERR_NOT_TRAINED`
for unknown class, `SHM_ERR_INVALID_ARG` for NULL outputs. Read-only, thread-safe.

#### `shm_get_model_features`

```c
int shm_get_model_features(ShmHandle handle, const char* class_id, int32_t template_id,
                           double* xs, double* ys, double* angles,
                           int32_t max_features, int32_t* out_count);
```

Export the level-0 features (the edge points the scorer actually uses) of one
trained variant — the equivalent of HALCON's `get_shape_model_contours`.
`template_id` ∈ [0, `shm_num_templates`). `x/y` are in that variant's own
level-0 image; `angle` is the stored gradient orientation (quantized mod 180°,
an axis not a direction). **Query pattern:** call once with
`xs=ys=angles=NULL` to get the count in `*out_count`, allocate, call again;
a buffer set smaller than the count returns `SHM_ERR_INVALID_ARG` (no partial
write). Read-only, thread-safe.

---

### Search

#### `shm_find`

```c
int shm_find(ShmHandle handle,
             const uint8_t* gray, int32_t width, int32_t height, int32_t step,
             const char* class_id /* nullable */,
             float min_score, int32_t max_matches, float max_overlap,
             double* xs, double* ys, double* angles, double* scales, double* scores,
             int32_t* out_count);
```

Find instances of one or all trained models in a scene. **Thread-safe: any
number of threads may call concurrently on one handle.**

| argument | type | meaning |
|---|---|---|
| `gray, width, height, step` | | scene image |
| `class_id` | const char* | restrict to one model; NULL/"" = all models |
| `min_score` | float | acceptance threshold 0..100 (see USER_MANUAL §7 for calibration; `shm_measure_null_score` gives the chance floor) |
| `max_matches` | int32 | capacity of every output array, >0 |
| `max_overlap` | float | non-maximum suppression: matches whose rotated boxes overlap by more than this fraction of the smaller box are duplicates; the lower-scoring is dropped. 0.5 good default; 0 disables |
| `xs, ys` | double* out | matched object **centre** in scene pixel coordinates (0-based, pixel centres) = the centre of the trained template image |
| `angles` | double* out | degrees, same convention as `angle_start` |
| `scales` | double* out | scale relative to the template image |
| `scores` | double* out | match score, `min_score`..100 |
| `out_count` | int32* out | results written (may be 0) |

Results are sorted by score descending. Undersized output arrays are a buffer
overrun, not a detectable error — always pass `max_matches` elements.

#### `shm_set_search_roi`

```c
int shm_set_search_roi(ShmHandle handle, int32_t x, int32_t y, int32_t w, int32_t h);
```

Restrict the search to a scene rectangle (the vendor-standard "domain"). The
coarse scan cost shrinks with the ROI area — the cheapest large speedup, and
the standard way to keep an occlusion-tolerant search cheap. Returned x/y stay
in full-scene coordinates. A ROI missing the image entirely → 0 matches,
`SHM_OK`. Disable with any negative x/y or w ≤ 0 (e.g. `(h, -1, 0, 0, 0)`).
**Not stored** in the model file and untouched by load/clear (a search domain
belongs to the station).

#### `shm_set_timeout_ms`

```c
int shm_set_timeout_ms(ShmHandle handle, double ms);
```

Wall-clock budget per `shm_find`: after `ms` ms, no further candidate is gated
or refined; the find returns what it already accepted (possibly zero). The
coarse scan is never interrupted but counts against the budget. Checks happen
between candidates, so real return can overshoot by one candidate's cost.
Because it is wall-clock, *which* results return can depend on machine load —
a cycle-time guard, not a deterministic filter. `ms` ∈ [0, 3.6e6]; 0 = off
(default). Not stored (station property).

---

### Pose accuracy

#### `shm_set_refine`

```c
int shm_set_refine(ShmHandle handle, int32_t mode);
```

Final-pose refinement (default 0):

| mode | behaviour |
|---|---|
| 0 | integer peak, trained angle only (bit-identical legacy) |
| 1 | + parabolic sub-pixel position (continuous x,y; angle stays quantized) |
| 2 | + point-to-line ICP SE(2): continuous (x,y) and angle correction up to ±3° around the matched variant. Scale never refined; score always the template-match score. Unsafe fits fall back to mode-1 result |

Last call wins; per-instance; **not stored** (re-apply after `shm_load`);
callable any time. Mode 2 adds measurable time per find (only on returned
matches). Recommended production setting: 2 (+ float points + corr below).

#### `shm_set_subpixel`

```c
int shm_set_subpixel(ShmHandle handle, int32_t enable);
```

Parabolic sub-pixel position only — alias of `shm_set_refine(mode=1)`.
Negligible cost. Not stored.

#### `shm_set_subpixel_estimator`

```c
int shm_set_subpixel_estimator(ShmHandle handle, int32_t mode);
```

Estimator for the level-0 response peak (refine modes 1 and 2; in mode 2 it
also improves the ICP seed). Never changes the score.
0 (default) = parabola through 3 samples (can carry a spread bias on blurred
parts); 1 = pedestal-subtracted 5×5 centroid (unbiased for symmetric
responses, free). Invalid mode → `SHM_ERR_INVALID_ARG`. Not stored.

#### `shm_set_icp_float_points`

```c
int shm_set_icp_float_points(ShmHandle handle, int32_t enable);
```

Make the refine-2 ICP fit against the **exact float** model points of rotated
variants instead of integer-rounded ones (removes a per-angle position bias up
to ~0.5 px/point of rounding noise). Requires refine 2; models saved before
this feature fall back to int points. Default 0. Not stored.

#### `shm_set_icp_scale`

```c
int shm_set_icp_scale(ShmHandle handle, int32_t enable);
```

Refine-2 ICP additionally fits an isotropic **scale** (similarity transform).
Reported scale = trained grid scale × fitted correction; lets a coarser scale
grid become viable. Guards: degenerate (straight-edge) feature sets take a
pose-only step; |s−1| > 0.25 rejects the fit (keeps grid scale + un-refined
pose). Score never affected. Requires refine 2. Default 0. Not stored.

#### `shm_set_icp_corr`

```c
int shm_set_icp_corr(ShmHandle handle, int32_t mode);
```

ICP correspondence target (refine 2): 0 (default) = integer window winner;
1 = score-weighted sub-pixel centroid of all gate-passing window candidates
(removes a per-angle systematic bias measured at 0.65 px median on exact-GT
data). Small bounded cost (refine runs only on returned matches). Not stored.

#### `shm_set_max_deformation`

```c
int shm_set_max_deformation(ShmHandle handle, float px);
```

ICP correspondence distance cap, refine 2 only. Default 3.0 px (tuned);
range 0.5–8.0. Larger tolerates deformed/cluttered parts but can *reduce*
accuracy on clean parts (distant parallel edges can win the correspondence
test). Raise only for actually-deformed parts. Not stored.

---

### Speed & candidates

#### `shm_set_config`

```c
int shm_set_config(ShmHandle handle, int32_t pyramid_depth);
```

Search pyramid: 2 (default; coarsest pass at ½ resolution), 3 (adds ¼ pass —
usually faster, ~2.7–7× on measured templates, if the template keeps enough
edges at that scale), or 0 = **auto** (at train time, pick the deepest level
whose coarsest template still yields ≥ max(8, num_features/16) points). Call
before `shm_add_template`/`shm_load`. The **resolved** depth (2 or 3) is stored
in the model file and restored by load. Scenes are auto-padded to multiples of
16 (depth 2) / 64 (depth 3).

#### `shm_set_max_candidates`

```c
int shm_set_max_candidates(ShmHandle handle, int32_t per_template);
```

Per-template cap on candidates kept at each funnel stage (coarse + intermediate).
0 (default) = unlimited. Bounds refinement cost when a low threshold or wide
angle range floods candidates. Risk: a true match outside its own template's
top-K is dropped — K ≥ 16 is safe in practice (the true match dominates its own
angle variant); typical 32–128. Not stored.

#### `shm_set_max_candidates_global`

```c
int shm_set_max_candidates_global(ShmHandle handle, int32_t k);
```

Global candidate budget across all variants (applied after the per-template
caps): keeps the K highest-scoring coarse candidates in total. Needed with
`shm_set_occlusion` at low thresholds, where the renormalized score can let
millions of coarse candidates through. Deterministic strict total order (score,
template group, raster) — concurrency-safe and reproducible. 0 = unlimited
(default). Measured recall-vs-K supports K=512 with 3.7× margin on the hardest
observed case. Not stored.

#### `shm_set_score_relax`

```c
int shm_set_score_relax(ShmHandle handle, float factor);
```

Relax the score gate at the **coarsest pyramid level only**: factor ∈ [0.3, 1.0],
default 1.0. Coarse-level scores run systematically low; factors < 1 rescue
genuine objects the coarse pass would drop. Every returned match still passes
the full `min_score` at level 0 — relaxation can only add candidates, never
lower quality. Not stored.

#### `shm_set_pipeline`

```c
int shm_set_pipeline(ShmHandle handle, int32_t mode);
```

Refine/verify order: 0 (default) = ICP then gates (all validated datasets use
this); 1 = gates judge the raw pre-ICP poses, survivors get refined (skips ICP
on rejects). Only meaningful with a verifier enabled. **Stored** in the model
file.

#### `shm_set_num_threads`

```c
int shm_set_num_threads(int32_t n);
```

Process-wide worker threads inside one `shm_find`. Default 4, clamped to
[1, cores]; n ≤ 0 restores 4. If your application already runs N parallel
workers (e.g. LabVIEW workers), set 1 to avoid oversubscription. Call at
startup before any finds.

---

### Image adaptation

#### `shm_set_auto_contrast`

```c
int shm_set_auto_contrast(ShmHandle handle, int32_t enable);
```

Estimate the gradient thresholds from each template's own gradient distribution
at train time instead of the fixed defaults (weak 30 / strong 60). Helps
low-contrast or reflective parts. Must be set **before training**. Default off.
Not stored.

#### `shm_set_feature_sensitivity`

```c
int shm_set_feature_sensitivity(ShmHandle handle, float strong_threshold, int32_t nms_kernel);
```

Override feature-extraction parameters for templates trained **after** the
call; pass 0 to leave either knob at its default. `strong_threshold` (default
60, range [1,255]): lower admits weaker edges from blurry/low-contrast parts.
Ignored when auto_contrast is on. `nms_kernel` (default 5, odd, [1,15]):
smaller packs features more densely on small parts. `SHM_ERR_INVALID_ARG` on
out-of-range values. Not stored.

#### `shm_set_occlusion`

```c
int shm_set_occlusion(ShmHandle handle, int32_t percent);
```

Occlusion tolerance for `shm_find`: 0 (default) = every feature must find an
edge; 1–75 = that percent of features may be missing and the score is
renormalized over the rest (`score = raw·100 / (4·(features − allowed))`) — a
pose whose visible features match perfectly scores 100 with 75% hidden. With
percent > 0 the search also accepts poses whose box leaves the frame (scene
padded with replicated border; clipped features lower raw score without
renormalizing; <25% inside frame scores 0). Costs: padded-scene coarse scan
slows roughly with padded area; false-positive pressure rises — raise
`min_score` accordingly. Not stored (re-apply after load).

#### `shm_set_polarity`

```c
int shm_set_polarity(ShmHandle handle, int32_t mode);
```

Edge polarity requirement: 0 (default) = polarity-invariant (the detector's
nature — dark-on-light matches light-on-dark at full score); 1 = drop
candidates whose scene gradient field is on average opposite the template's
(mean cosine < 0). Partially-inverted scenes are not reliably separable —
calibrate on real scenes. **Stored** in the model file.

---

### Verification gates

All gates are opt-in (default off = bit-identical), run on the candidates
`shm_find` would return, and **are stored in the model file**. They need the
training image (saved by `shm_save`; old model files without it →
`SHM_ERR_NOT_TRAINED` while a gate is on).

#### `shm_set_verify_ncc`

```c
int shm_set_verify_ncc(ShmHandle handle, int32_t enable, float min_ncc, int32_t rescore);
```

Masked normalized cross-correlation of scene↔template at the final pose
(bilinear, deterministic). Candidates with `ncc < min_ncc` are dropped.
`min_ncc` ∈ [−1,1], 0 sensible for well-lit parts. `rescore` ≠ 0: reported
score becomes `ncc·100` and results re-sort. Cost ~20–50 µs/candidate.

#### `shm_set_verify_shape`

```c
int shm_set_verify_shape(ShmHandle handle, int32_t enable,
                         float hole_margin, float dark_margin,
                         float hole_r, float ann_r0, float ann_r1);
```

Interior-structure check (ring-vs-blob confusion): the candidate must reproduce
the template's hole-vs-annulus contrast (p25 of hole disk − mean of annulus
band, tolerance `hole_margin`, typical 3–6) and dark fraction of the annulus
(tolerance `dark_margin`, typical 0.2–0.3). Radii in template px around the
anchor, `0 < hole_r < ann_r0 < ann_r1`. Cost ~10 µs/candidate.

#### `shm_set_verify_radial`

```c
int shm_set_verify_radial(ShmHandle handle, int32_t enable, float drop_margin,
                          float snap_ncc, float core_r, float out_r0, float out_r1,
                          float snap_radius, float orient_gate);
```

Radial-falloff check: the candidate must show the template's own brightness
drop from part (disk `r ≤ core_r`) to background band
(`out_r0 ≤ r ≤ out_r1`), within `drop_margin` (typical 8–12). Extras:
`snap_ncc` > 0 tries a translation snap (re-locate by correlation within
`snap_radius` px, [1,64], typical 16) before rejecting, moving the reported
position to the snapped centre; `orient_gate` ∈ [0,1] (typical 0.10–0.20) adds
a PatMax-style edge-orientation check at the final centre; <0 = off. Cost
~40 µs/candidate + ~0.5 ms per snap attempt.

#### `shm_set_verify_pairs`

```c
int shm_set_verify_pairs(ShmHandle handle, int32_t enable, float tol_px, float min_frac);
```

Edge-pair consistency — the discriminator against **mosaic** false matches
(the model overlapping several similar parts and harvesting genuine edges from
all of them, typically at wrong scale). Model edge pairs (walked along the
gradient at train time) must keep their spacing in the scene: consistent when
|d_scene − D| ≤ `tol_px` + 12%·D (`tol_px` ∈ [0.5,32], default 4); candidates
with consistent/total < `min_frac` ∈ (0,1] are dropped (0.75 good default;
measured separation 0.83–0.91 true vs 0.62–0.66 mosaic). Runs **before NMS**
lazily in best-first order (a mosaic's footprint would otherwise suppress the
true pose). Caveat: polarity-flipped true poses can score low — calibrate on
real scenes. Cost ~1–6 ms per gated candidate.

---

### Measurement & diagnostics

Pure queries — none of these change `shm_find` behaviour. All thread-safe.

#### `shm_last_error`

```c
const char* shm_last_error(void);
```

Human-readable message for the most recent error **on this thread**. No
handle argument (works even when the handle itself was the error).

#### `shm_score_visualization`

```c
int shm_score_visualization(ShmHandle handle,
                            const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                            const char* class_id,
                            double x, double y, double angle, double scale,
                            int32_t max_unmatched,
                            int32_t* out_matched, int32_t* out_partial /* nullable */,
                            int32_t* out_total,
                            double* out_unmatched_x, double* out_unmatched_y,
                            int32_t* out_unmatched_count);
```

Re-check every level-0 feature at **one pose from `shm_find`** and report where
the model contour is present/missing. `out_matched` = edge found with modelled
orientation; `out_partial` = found one 45°-bin off; `total − matched − partial`
= features with no edge (the occlusion/defect signal), their scene coordinates
in `out_unmatched_x/y` (up to `max_unmatched`; 0 = counts only). The counts
reproduce the score **exactly**: `score = (4·matched + 3·partial)·100 /
(4·total)`. `SHM_ERR_INVALID_ARG` if the pose matches no trained variant
(angle >10° or scale >25% off).

#### `shm_get_coverages`

```c
int shm_get_coverages(ShmHandle handle,
                      const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                      const char* class_id, int32_t count,
                      const double* xs, const double* ys, const double* angles, const double* scales,
                      double* out_coverage /* nullable */, int32_t* out_matched /* nullable */,
                      int32_t* out_partial /* nullable */, int32_t* out_total /* nullable */);
```

Per-pose coverage = `100·(matched + partial)/total` — "found 62% of the part"
as a thresholdable number, decoupled from the blended score (with occlusion
active, score and coverage diverge by design; coverage always divides by the
full feature count, including out-of-frame contours). The scene is quantized
**once** for the batch — much cheaper than per-pose `shm_score_visualization`.
Poses exactly as returned by `shm_find` (any subset/order); `count == 0` is a
no-op success; any pose not matching a trained variant → `SHM_ERR_INVALID_ARG`.

#### `shm_measure_null_score`

```c
int shm_measure_null_score(ShmHandle handle,
                           const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                           const char* class_id,
                           int32_t step_px, double angle_step_deg,
                           double* out_mean, double* out_p99, double* out_max,
                           int32_t* out_poses /* nullable */);
```

Threshold calibration from a **negative scene** (no instances): scores the
model at every pose of a lattice (`step_px` grid × trained angles, thinned to
`angle_step_deg`, ≤0 = all) with the exact scorer, and reports the chance
distribution's mean / p99 / max. A `min_score` above `out_max` can never be
crossed by chance; `out_p99` is the practical floor; a deployment-comparable
calibrated score is `(raw − mean)/(p99 − mean)`. Cost ≈ variants ×
ceil(W/step) × ceil(H/step) scorings (step 8, angle step 10° on 1 MP × 360
variants ≈ 1 s). `step_px` clamped ≥4; deterministic. One-off calibration call.

#### `shm_measure_clutter`

```c
int shm_measure_clutter(ShmHandle handle,
                        const uint8_t* gray, int32_t width, int32_t height, int32_t step,
                        const char* class_id, int32_t count,
                        const double* xs, const double* ys, const double* angles, const double* scales,
                        int32_t radius_px,
                        double* out_clutter /* nullable */, double* out_contrast /* nullable */,
                        int32_t* out_edge_px /* nullable */, int32_t* out_total /* nullable */);
```

Second decision axis per pose (the score is never touched):
`out_clutter = 100·C/F` where C = strong scene edge pixels in the dilated
footprint whose orientation no model feature within `radius_px` (0 = default
10) claims; ~0 = the part explains its surroundings, high = neighbours/
structure/dirt. **Relative** — calibrate on your own known-good poses
(distributions overlap on structured substrates: ranking aid, not a hard
gate). `out_contrast` = local gradient-magnitude p99 (0..1443): a `min_score`
that works at contrast 900 may be dead at 150. One quantize pass per batch
(~7–13 ms for 1–32 poses). `count == 0` no-op success.

#### Profiler (diagnostic builds only)

`shm_profile_reset` / `shm_profile_dump` exist only in builds defining
`SHM_PROFILE` (the `shm_prof` harness). The shipped `shm.dll` never compiles
them.

---

## 4. LabVIEW integration

Target: LabVIEW 2020+ 64-bit. Deploy `shm.dll` + `opencv_world4140.dll` in one
folder (or on PATH). Full per-function wiring notes:
[labview/README.md](labview/README.md).

### 4.1 Call Library Function Node settings (every function)

| CLFN setting | value |
|---|---|
| Library | `shm.dll` (relative to the VI or absolute) |
| Calling convention | **Standard Windows** (`__stdcall`) |
| Thread usage | **Run in any thread** (required when >1 worker VI calls the DLL) |
| Return type | 4-byte signed integer — except `shm_create` (Pointer) and `shm_last_error` (C string pointer) |

### 4.2 Type mapping

| C type | CLFN configuration |
|---|---|
| `ShmHandle` (`void*`) | class **Pointer**, wired from the `shm_create` output |
| `int32_t` | Numeric, **4-byte signed integer** |
| `float` | Numeric, **Single** |
| `double` | Numeric, **Double** |
| `const char*` | String, **C string pointer (ANSI)** |
| `const uint8_t*` (image) | **Array handle**, storage *Pass as pointer*, element U8 (or IMAQ pixel pointer) |
| `double*` (result arrays) | **Array handle**, *Pass as pointer*, element Double, pre-allocated to `max_matches` |
| `int32_t*` (out_count) | **Array handle**, *Pass as pointer*, 1-element I32 array; read element 0 after the call |
| nullable pointers | **NULL constant pointer** when not wanted |

Pre-allocate every output array to exactly `max_matches` elements before the
call (Array Size node). An undersized array is a buffer overrun the DLL cannot
detect.

### 4.3 Feeding pixels

* **NI-IMAQ (preferred, zero copy):** `IMAQ GetImagePixelPtr` (U8) → `gray`;
  `IMAQ GetImageSize` → width/height; `step` = 0 (mono8 is packed).
* **2D U8 array:** also zero copy; `step` = 0 when packed.
* **Colour / 16-bit:** convert first (`IMAQ Color to Gray`, `IMAQ Convert`).
  The DLL does not accept them.

### 4.4 Errors and threading pattern

* Check the I32 return of every call; on negative, call `shm_last_error` and
  surface the string (it is per-thread — each worker sees its own).
* One **startup VI**: `shm_create` → setters → `shm_load` (or train) → store
  the handle (e.g. in a DataValue/renamer). One **worker VI per station
  thread**: `shm_find` only. One **shutdown VI**: `shm_destroy` last, after all
  workers stop. No function may be called after `shm_destroy`.
* Re-apply the [non-stored settings](#6-settings-quick-table) after
  `shm_load` — a fresh load does not remember refine/occlusion/candidate caps.

---

## 5. Typical call sequences

**Train once (station setup):**

```
h = shm_create()
shm_set_num_threads(1)                      // if the host runs its own workers
shm_set_config(h, 2)                        // or 0 = auto depth
shm_set_refine(h, 2)
shm_set_icp_float_points(h, 1); shm_set_icp_corr(h, 1)
shm_add_template_roi(h, scene, W, H, 0, x, y, w, h, 12,
                     0, 360, 1, 0, 0, 0, 128, "part_a")
e, t; shm_get_train_report(h, "part_a", &e, &t)   // e == t or investigate
shm_save(h, "part_a.yaml")
```

**Every production start:**

```
h = shm_create()
shm_set_num_threads(1); shm_set_config(h, 2)
shm_load(h, "part_a.yaml")
shm_set_refine(h, 2); shm_set_icp_float_points(h, 1); shm_set_icp_corr(h, 1)
shm_set_max_candidates(h, 16)               // re-apply ALL non-stored settings
```

**Per frame (any number of threads):**

```
xs[16], ys[16], an[16], sc[16], sco[16]; int n
rc = shm_find(h, gray, W, H, 0, "part_a", 70.0, 16, 0.5,
              xs, ys, an, sc, sco, &n)
if (rc < 0) msg = shm_last_error()
```

**One-call alternative to the two sequences above** (when the station was tuned
with `tuner.py` or a setup file was hand-written):

```
h = shm_create()
shm_set_num_threads(1)
double gate
shm_setup(h, "setup_best.yml", &gate)     // settings + train + calibrated gate
... shm_find(h, ..., gate, ...) per frame
```

---

## 6. Settings quick table

| setter | default | stored in model file | when to call |
|---|---|---|---|
| `shm_set_num_threads(n)` | 4 (process-wide) | no | startup, before finds |
| `shm_set_config(depth)` | 2 | **yes** (resolved 2/3) | before train/load |
| `shm_set_refine(mode)` | 0 | no | any time; re-apply after load |
| `shm_set_subpixel(on)` | off | no | any time (= refine 1) |
| `shm_set_subpixel_estimator(mode)` | 0 parabola | no | any time |
| `shm_set_icp_float_points(on)` | off | no | any time (needs refine 2) |
| `shm_set_icp_scale(on)` | off | no | any time (needs refine 2) |
| `shm_set_icp_corr(mode)` | 0 | no | any time (needs refine 2) |
| `shm_set_max_deformation(px)` | 3.0 | no | any time (refine 2) |
| `shm_set_score_relax(f)` | 1.0 | no | any time |
| `shm_set_max_candidates(K)` | 0 = unlimited | no | any time |
| `shm_set_max_candidates_global(K)` | 0 = unlimited | no | any time |
| `shm_set_auto_contrast(on)` | off | no | **before training** |
| `shm_set_feature_sensitivity(t, k)` | 60 / 5 | no | before training |
| `shm_set_occlusion(pct)` | 0 | no | any time; re-apply after load |
| `shm_set_polarity(mode)` | 0 | **yes** | any time |
| `shm_set_verify_ncc(...)` | off | **yes** | any time |
| `shm_set_verify_shape(...)` | off | **yes** | any time |
| `shm_set_verify_radial(...)` | off | **yes** | any time |
| `shm_set_verify_pairs(...)` | off | **yes** | any time |
| `shm_set_pipeline(mode)` | 0 | **yes** | any time |
| `shm_set_search_roi(...)` | off | no (untouched by load/clear) | per station/frame |
| `shm_set_timeout_ms(ms)` | 0 = off | no (station property) | per station |

---

*This document mirrors `shm_api.h`; if the two ever disagree, the header wins —
report the mismatch.*
