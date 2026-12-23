# shm.dll — User Manual

HALCON-style shape-based matching as a Windows x64 DLL, called from LabVIEW (or any
x64 process that can load a `__stdcall` C DLL).

* **Audience:** the engineer wiring the DLL into a production vision VI, and the
  engineer maintaining the models. No C++ required.
* **API reference:** [API_REFERENCE.md](API_REFERENCE.md) (complete per-function
  reference: arguments, outputs, defaults, persistence, LabVIEW wiring) and
  `shm_api.h` (authoritative source). [labview/README.md](labview/README.md)
  has per-function CLFN wiring. This manual is the task-oriented guide.
* **Build / source:** see § 14. Repo: `Winwinwin84/shape_based_matching`,
  branch `feature/shm-dll-api`.

---

## Contents

1. [What it does — and what it does not](#1-what-it-does--and-what-it-does-not)
2. [What you need](#2-what-you-need)
3. [Quick start](#3-quick-start)
4. [Calling from LabVIEW](#4-calling-from-labview)
5. [Core concepts](#5-core-concepts)
6. [Training a model that works](#6-training-a-model-that-works)
7. [Finding reliably](#7-finding-reliably)
8. [Getting sub-pixel position and angle](#8-getting-sub-pixel-position-and-angle)
9. [Speed and memory](#9-speed-and-memory)
10. [Threading model](#10-threading-model)
11. [Model files](#11-model-files)
12. [Diagnosing problems](#12-diagnosing-problems)
13. [Recipes](#13-recipes)
14. [Building the DLL from source](#14-building-the-dll-from-source)
15. [API summary](#15-api-summary)
16. [Error codes](#16-error-codes)
17. [Measured performance reference](#17-measured-performance-reference)
18. [Limitations and gotchas](#18-limitations-and-gotchas)

---

## 1. What it does — and what it does not

`shm.dll` locates a **textureless, rigid, 2D part** in a grayscale image by matching
its **edge orientation pattern** — the same algorithm family as HALCON's
`find_shape_matching` / LineMod. You give it one crop of the part (the *template*),
it finds every occurrence of that part in a scene, reporting **position, rotation,
scale and a 0–100 match score**.

**Good at**

- Parts with clean, stable edges on a busier or varying background.
- Full 360° rotation invariance, and moderate scale variation, in real time.
- Lighting that varies in *brightness* (orientation matching is largely
  contrast-shift tolerant).
- Many parts in one image, and many different models searched in one pass.
- Running N LabVIEW workers on one trained model at the same time.

**Not for**

- Texture-based matching (wood grain, printed text as the identifier) — use
  intensity/pixel matching.
- Non-rigid / deformable parts, or parts seen in strong perspective (foreshortened).
  Small local deformation is tolerated by the ICP refinement (§ 8), not perspective.
- Colour discrimination (input is 8-bit grayscale; convert before calling).
- 3D pose. The output is a 2D pose `(x, y, angle)` plus a scale factor.
- Sub-pixel *dimensional metrology*. It reports pose accurately enough to guide a
  robot or gate a pass/fail, not to replace a gauge.

---

## 2. What you need

| Item | Requirement |
|---|---|
| `shm.dll` | **x64 only**, built `/MT` (static CRT — no VC++ redist of its own) |
| `opencv_world4140.dll` | must sit in the **same folder** as `shm.dll` (or on `PATH`) |
| VC++ runtime | `opencv_world4140.dll` needs the **VC++ 2015–2022 x64 redistributable** — present on any machine that has run LabVIEW 2020+ |
| LabVIEW | 2020 or newer (**64-bit**). LabVIEW ≤ 2019 is 32-bit and **cannot load this DLL** |
| Images | **8-bit grayscale**, row-major. Colour or 16-bit must be converted by the caller |

**Bitness is the #1 deployment failure.** A 32-bit LabVIEW calling an x64 DLL gives a
generic "cannot find the file / could not load the library" from the Call Library
Function Node, even when the file is right there. Check *Help ▸ About* in LabVIEW.

Deploy folder layout:

```
<your app folder>\
    shm.dll
    opencv_world4140.dll
    models.yml            <- your trained models (see § 11)
```

---

## 3. Quick start

The whole production pattern is five calls. Train once, save, then load-and-find.

**Training (offline, or once at first startup):**

```
h = shm_create()
shm_add_template(h, template_pixels, 270, 270, 0, NULL,
                 0, 360, 1,          # angle_start, extent, step (deg)
                 0, 0, 0,            # scale: 0,0,0 = single scale 1.0
                 128, "part_a")
shm_save(h, "models.yml")
shm_destroy(h)
```

**Production (every process start):**

```
h = shm_create()
shm_load(h, "models.yml")
shm_set_refine(h, 2)                 # sub-pixel position + sub-degree angle (optional)
... spawn workers ...
shm_find(h, scene_pixels, W, H, 0, "part_a", 90.0, 16, 0.5,
         x[], y[], angle[], scale[], score[], &n)
... per frame, from every worker ...
shm_destroy(h)                       # at shutdown
```

In LabVIEW that is: one **training VI** you run when you set the station up, and one
**inspection VI** with a Call Library Function Node per call, run in your worker
loops. Wiring details: § 4 and [labview/README.md](labview/README.md).

---

## 4. Calling from LabVIEW

### 4.1 Call Library Function Node settings

For every function:

- **Settings ▸ Library:** `shm.dll` (relative to the VI, or an absolute path).
- **Settings ▸ Calling convention:** **`Standard Windows`** (that is `__stdcall`).
- **Settings ▸ Thread usage:** **`Run in any thread`** (the API is reentrant). This
  is required if more than one worker VI calls the DLL.
- **Return type:** 4-byte signed integer (except `shm_create`, which returns a
  pointer, and `shm_last_error`, which returns a C string pointer).

### 4.2 Type mapping

| C type | CLFN configuration |
|---|---|
| `ShmHandle` (`void*`) | class **Pointer**, wired from the `shm_create` output |
| `int32_t` | class **Numeric**, type **4-byte signed integer** |
| `float` | class **Numeric**, type **Single** |
| `double` | class **Numeric**, type **Double** |
| `const char*` | class **String**, type **C string pointer (ANSI)** |
| `const uint8_t*` (image) | class **Array handle**, storage **Pass as pointer**, element type U8 |
| `double*` (result arrays) | class **Array handle**, storage **Pass as pointer**, element type Double, pre-allocated to `max_matches` |
| `int32_t*` (out_count) | class **Array handle**, storage **Pass as pointer**, a 1-element I32 array; read element 0 afterwards |
| `int32_t*` (nullable) | pass a **NULL constant pointer** when you do not want the value |

Pre-allocate every output array to exactly `max_matches` elements **before** the call
(`Array Size` node). Passing an undersized array is a buffer overrun, not an error the
DLL can detect.

### 4.3 Feeding pixels

**NI-IMAQ image (preferred, zero copy):**

- `IMAQ GetImagePixelPtr` (U8) → the `gray` pointer.
- `IMAQ GetImageSize` → `width` (cols) and `height` (rows).
- `step` = **0** — IMAQ mono8 images are tightly packed.

**Plain 2D U8 array:** also zero copy. `step` = 0 if the array is packed (the normal
case). If you sliced rows out of a larger buffer, pass the real byte stride instead.

**Colour or 16-bit:** convert in LabVIEW first (`IMAQ Color to Gray`, or
`IMAQ Convert` for 16→8). The DLL does not accept them.

### 4.4 Reading errors

Every call returns 0 on success or a negative code. On any negative return, call
`shm_last_error()` (no arguments) and show the C string — it names the function and
the reason. `shm_last_error` is **per thread**, so a worker only ever sees its own
last error.

---

## 5. Core concepts

**Handle (`ShmHandle`).** One matcher instance: a set of trained models plus the
per-instance settings. Create it once at startup, share it with all workers, destroy
it at shutdown. Handles are opaque integers/pointers — never construct one yourself.

**`class_id`.** The name of one model, e.g. `"part_a"`. One handle can hold many
classes. `shm_find` with `class_id = ""` (or NULL) searches **all** classes at once —
that is the fast way to look for several parts (see § 9).

**Template image and the reported origin.** You train from a crop. The `(x, y)` that
`shm_find` reports is **the centre of that crop**, in scene pixel coordinates
(0-based, pixel centres). If you want the reported point somewhere else on the part,
re-crop the template so the crop's centre is where you want the point — or add the
constant offset in LabVIEW. Fractional `x/y` appear only when sub-pixel refinement is
on (§ 8).

**Angle convention.** `angle_start / angle_extent / angle_step` follow OpenCV's
`getRotationMatrix2D`: **positive = counter-clockwise on screen**. Endpoints are
inclusive, and a negative `angle_extent` walks backwards. `shm_find` reports the
trained angle that matched, normalised to `[0, 360)`, plus the ICP correction when
refine mode 2 is on.

**Scale.** `scale_min/max/step` relative to the template crop. `scale_min <= 0` means
a single scale of 1.0. `scale_step <= 0` means 0.5.

**Score.** 0–100. It is the fraction of the model's edge features that found their
orientation in the scene — with **¾ credit** when the edge found is one orientation
bin (45°/2) off. So a score of 98 does not mean "2 features missing"; see
§ 12 for reading it.

**`min_score`.** The gate, 0–100. Typical production value 80–95.

**`step` (row stride).** Bytes between the start of consecutive rows. 0 = packed.
Never guess this: a wrong stride reads the image diagonally and produces garbage
matches rather than an error.

**`num_features`.** How many edge features the model keeps (0 = library default 63).
More features = more accurate and more robust, but slower and more sensitive to
occlusion. 64–256 is the useful range; 128 is a good default.

---

## 6. Training a model that works

Training quality is decided here, not by tuning later.

### 6.1 The template crop

- Crop **tightly around the part**, but include every edge that will always be
  there. Edges that only appear sometimes (a reflection, a neighbouring part
  intruding) become model features that fail in the field — that is the single most
  common cause of a mediocre score.
- Keep the part **upright and unoccluded** in the template, at the same working
  distance you will inspect at.
- Do not include the background you want to reject: the model will happily learn it.
- If the part sits on a conveyor with a moving background, crop so the crop edges
  are inside the part's own silhouette wherever possible.
- A crop under 4×4 px is rejected outright (`SHM_ERR_INVALID_ARG`); one with no usable
  edges fails with `SHM_ERR_TRAIN_FAILED`. In practice, below about 32 px on a side
  there are too few edges for a dependable model.

The DLL pads the crop internally so rotated variants never clip — but that padding
is *synthetic*, not real pixels. Edges that run right up to the crop border are
learned from a replicated gradient that does not exist in the scene, and they can
never match again in the field: a byte-exact copy of the crop then scores ~70
instead of ~100. If any important edge touches or nearly touches the crop border,
train with **`shm_add_template_roi` (§ 6.7)** instead — it gives every feature its
real scene context — or exclude the border strip with a mask (§ 6.3).

### 6.2 Parameters

| Parameter | Start here | Notes |
|---|---|---|
| `angle_extent` | the real pose range, not 360 | Every degree costs a template. Training 0–360 when the part only ever rotates ±30° wastes most of the search time. |
| `angle_step` | `2` if you refine, `1` for raw integer angle | Halving the step roughly doubles training time, model size and find time. With `shm_set_refine(h,2)` the reported angle is continuous, so a coarser step costs far less accuracy than it used to. |
| `scale_*` | `0,0,0` (single scale) unless the part really changes size | Each scale step adds a full set of rotated templates. |
| `num_features` | `128` | Raise to 192–256 for large, edge-rich parts; drop to 64 for small ones or when you are short on cycle time. |
| `mask` | NULL, or a mask when the crop contains a neighbour | Non-zero mask pixels = the object region. Use it to cut a neighbouring part out of the crop. |
| `shm_set_config(h, 0)` | `0` (auto) | Lets the library pick the search pyramid depth from the template (§ 6.4). |

### 6.3 Masks

Pass a mask when the crop unavoidably contains something that is not the part:
non-zero = part, zero = ignore. Without a mask the whole crop is the object.

### 6.4 Search pyramid depth

`shm_set_config(handle, depth)` must be called **after `shm_create` and before
training/loading**:

- `2` (default) — coarsest search image is ½ resolution.
- `3` — coarsest search image is ¼ resolution. Usually **faster** (the coarse pass
  prunes far more full-resolution refinements): measured ~2.7× faster for a 270 px
  template and ~7× for a 90 px one, at an identical match and score.
- `0` (**auto, recommended**) — the library inspects the template and picks the
  deepest level whose coarsest template still keeps at least
  `max(8, num_features/16)` model points. A template too small to survive the coarse
  pass stays at depth 2 instead of silently never matching. Measured on the test
  template: 64 px → 2, 90 px → 3, 270 px → 3.

The resolved value (2 or 3) is stored in the model file, so a loaded model always has
a concrete depth.

### 6.5 Low-contrast or reflective parts

`shm_set_auto_contrast(handle, 1)` **before training** derives the gradient
thresholds from the template's own gradient histogram instead of the fixed defaults
(weak 30 / strong 60). Use it when the part is dark, shiny or low-contrast and the
model comes out with too few (or too many, mostly-noise) features. It affects
**training only** — it does nothing to an already-trained model, and it is not stored
in the model file, so re-apply it in every session where you retrain.

### 6.6 Several samples of the same part

If you have 3+ crops of the same part with the part in the **same position and
orientation** in each, `shm_train_from_samples` trains one model from all of them and
keeps only the features that recur across the samples. Reflections, shadows and
noise bursts that appear in only some samples are dropped automatically — the part's
real contour survives.

- Samples must be **pre-aligned** (same size, same pose). This function does not
  register them.
- `min_support = 1.0` is the strict, recommended setting (feature must appear in
  every sample). Pruning only bites for `num_samples >= 3`.
- In LabVIEW, stack the crops back-to-back into one 1D byte array and pass its
  pointer.
- `num_samples = 1` is exactly `shm_add_template`.

### 6.7 Training directly from a source image (`shm_add_template_roi`)

When your template is a rectangle cut out of a captured image (the usual case),
prefer this over cropping the pixels out yourself:

```
shm_add_template_roi(handle, gray, W, H, 0, roi_x, roi_y, roi_w, roi_h,
                     context_pad, angle_start, angle_extent, angle_step,
                     scale_min, scale_max, scale_step, num_features, class_id)
```

You pass the **full source image** and the object rectangle; the library keeps
`context_pad` pixels of the real surroundings around the ROI as gradient context
and masks training to the ROI itself. Every feature — including ones at the ROI
border — is then extracted from the same pixels it will see in the field.

- `context_pad`: use **12** (the minimum that fully works is ~6; the support
  radius of the internal blur + gradient + vote is ~5 px).
- The reported pose is the ROI centre `(roi_x + roi_w/2, roi_y + roi_h/2)` —
  identical to `shm_add_template` on the tight crop, so it is a drop-in change
  that only improves scores, never positions.
- If the ROI sits closer to the image edge than `context_pad`, the missing side
  is zero-filled (those features degrade like a tight crop — position the ROI
  with margin when you can).
- **Score scale shifts**: models trained this way score ~90–100 on true instances
  instead of the ~70 ceiling a tight crop produces. Recalibrate any threshold you
  calibrated on tight-crop scores (self-match audit: a byte-exact source must
  score ~100 at its own pose — if it doesn't, fix the training, don't lower the
  gate).

---

## 7. Finding reliably

```
shm_find(handle, gray, W, H, 0, class_id, min_score, max_matches, max_overlap,
         x[], y[], angle[], scale[], score[], &out_count)
```

- **`class_id`**: name one model, or `""`/NULL to search **all** models in one pass.
  Prefer one call with all models over one call per model — the expensive per-image
  work is shared inside a single call (§ 9).
- **`min_score`**: set it from the *lowest acceptable* match you observed on good
  parts, not from the highest score you got. If good parts score 96–99 and junk
  scores 60–80, gate at ~90.
- **`max_matches`**: the capacity of your output arrays. Extra matches above it are
  dropped.
- **`max_overlap`**: duplicate suppression (rotated-rectangle overlap of the
  template). `0.5` is the recommended default; `0` disables it. Without suppression a
  single object can be reported several times at neighbouring angles.
- Results come back **sorted by score, best first**. `out_count` may be 0 — that is a
  normal "not found", not an error.
- The scene is padded automatically to a multiple of 16 (depth 2) or 64 (depth 3)
  pixels per side; you do not have to size your images.
- A scene smaller than the template cannot produce a match.

---

## 8. Getting sub-pixel position and angle

By default the reported pose is the integer template match at the trained angle step
— typically ~1 px and ~1° of error. Two opt-in refinements:

```
shm_set_refine(handle, mode)
```

| mode | What you get | Measured (synthetic ground truth) | Cost |
|---|---|---|---|
| `0` (default) | integer position, trained-template angle | position RMS 1.17 px, angle ≈ angle step | none (bit-identical to the original detector) |
| `1` | continuous `(x, y)` via a parabolic fit to the response surface | position RMS **0.46 px** | negligible |
| `2` | continuous `(x, y)` **and** continuous angle via ICP SE(2) | position RMS **0.08 px**, angle RMS **0.09°** | ≤ 1 ms per **returned** match |

Notes that matter in practice:

- **Scale is never refined** in any mode, and the **score is always the template-match
  score** — refinement does not change count, score or determinism.
- Mode 2 corrections are bounded (±3°, ±3 px) and are **silently rejected** — falling
  back to the mode-1 result — when the fit is not trustworthy (pure-noise scene,
  heavy occlusion). A rejected fit is not an error.
- `shm_set_subpixel(h, 1)` is an alias for `shm_set_refine(h, 1)`; last call wins.
- **Refine mode is not stored in the model file.** Set it in every process, after
  `shm_create` (before or after `shm_load` — `shm_load` re-applies it).
- `shm_set_max_deformation(h, px)` (mode 2 only, default 3.0) caps how far a model
  point may travel to find its correspondence. Raise it only for genuinely deformed
  parts: on clean parts a larger cap was measured to **reduce** accuracy, because
  distant parallel edges can win the correspondence test.
- `shm_set_icp_float_points(h, 1)` (mode 2 only, default 0) fits the ICP against the
  exact float model points of rotated variants instead of the integer-rounded ones
  (which carry up to 0.5 px per-point noise that varies with the variant angle).
  Measured on the self-rotation set with exact ground truth (288 poses, full circle):
  position error p95 **2.33 → 1.28 px**, angle error p95 **1.00 → 0.15°**; medians
  improve less (0.72 → 0.66 px) — the win is in the worst poses. The coarse search
  and the score are untouched; models saved before this feature simply keep the old
  behaviour. Off by default (bit-identical); per-instance, not stored in the model
  file, callable any time.
- `shm_set_subpixel_estimator(h, 1)` (refine modes 1 and 2, default 0) estimates the
  sub-pixel peak by a pedestal-subtracted **centroid** of the 5×5 response window
  instead of the 3-point parabola. The parabola is biased when the response is wider
  than the sampling lattice (blurred or rounded parts); the centroid is unbiased for
  any symmetric response and costs nothing extra. Measured on the exact-GT
  self-rotation set: refine-1 median **1.48 → 1.41 px**, p95 **2.78 → 2.66 px**;
  as the ICP seed (mode 2) p95 **1.28 → 1.18 px**. Never worse on any DS6 statistic;
  the bulk of the refine-1 error is lattice quantization, which no estimator on the
  coarse response grid can remove — for best absolute accuracy use mode 2.
  Off by default (bit-identical); per-instance, callable any time.
- `shm_set_icp_scale(h, 1)` (mode 2 only, default 0) makes the ICP additionally
  fit an isotropic **scale** correction (similarity transform). The coarse search
  can only report a trained scale-grid point, so the scale error floor is half
  the training grid step and SE(2) cannot absorb the mismatch. Measured on the
  exact-GT self-scale set (grid step 0.05): scale error median **0.0125 → 0.0016**
  (8× below the grid floor), position median **0.73 → 0.57 px**, p95 **2.66 → 2.19 px**.
  A **coarser scale grid becomes viable**: grid step 0.1 + scale ICP beats step 0.05
  without it on every statistic (median 0.63, p95 1.65 px) at ~half the scale-axis
  training cost. The scale is centred on the reported anchor, so the reported
  position keeps its exact meaning; the score is never affected. Honest cost on
  parts whose scale never varies: on the self-rotation set the extra DOF worsens
  the position tail slightly (p95 1.28 → 1.70 px, median unchanged) - **leave the
  flag off unless instance scale actually varies**. Ill-conditioned cases (scale
  unobservable, e.g. one straight edge) fall back to pose-only refinement; a fitted
  correction |s−1| > 0.25 rejects and keeps the grid scale. Off by default
  (bit-identical); per-instance, callable any time.
- `shm_set_icp_corr(h, 1)` (mode 2 only, default 0) replaces the ICP correspondence
  **target** — the scene pixel a model point is pulled toward — with the score-weighted
  **centroid** of the accepted window candidates instead of the single best integer pixel.
  The integer target adds up to 0.5 px of quantization noise per correspondence, which
  was tripping the acceptance guards on borderline poses and dropping them back to the
  coarse seed. Measured on the exact-GT self-rotation set (288 poses): ICP acceptance
  **263/288 → 287/288**, position p95 **~2.5 → 0.88 px**, max **3.46 → 3.01 px** — the
  rejection tail (the worst poses) collapses. On F435 the position median improves
  **1.27 → 0.88 px**. The correspondence *search* and the score are untouched; the
  per-angle systematic floor (~0.65 px) is **not** what this fixes (measured unchanged —
  see experiment 012). Off by default (bit-identical); per-instance, callable any time.

---

## 9. Speed and memory

Where the time goes: **one per-image pass** (gradient orientation + response maps,
plus the coarse search levels) that is paid **once per `shm_find` call**, and then a
per-template lookup that is comparatively cheap. On the test scene the split is
roughly 9.5 ms fixed + ~3 ms for 361 templates. That ordering decides what is worth
tuning:

1. **Batch models into one `shm_find` call** (`class_id = ""`). The per-image pass is
   shared, so a second model costs almost nothing: measured 12.3 ms/find for one class
   (361 templates) vs **12.8 ms** for two classes (486 templates). One call per part
   would pay the ~9.5 ms per-image pass again each time.
2. **`shm_set_num_threads(n)`** sets how many internal worker threads one `shm_find`
   may use (process-wide, default 4, call once at startup). If LabVIEW already runs N
   parallel workers, set this to **1** to avoid oversubscribing the CPU.
3. **Prefer depth 3 / auto** (§ 6.4) — on this codebase it is usually a large speed
   win, not a cost (measured ~2.7× faster for a 270 px template, ~7× for a 90 px one,
   at an identical match and score).
4. **Do not train angles you will never see** — but know the size of the prize. Going
   from 361 templates (0–360°/1°) to 31 (30° sweep) measured **12.3 → 9.7 ms** on the
   test scene: real, but the per-image pass dominates at that scene size, so angle
   reduction is a secondary lever, not the main one. It matters more for large
   templates and high `max_matches`.
5. **`shm_set_max_candidates_global(K)`** bounds the *total* number of coarse
   candidates that reach full-resolution refinement, across all angle/scale
   variants together (default 0 = unlimited). The per-template cap
   `shm_set_max_candidates` bounds each variant separately, which does not help
   when a low threshold or occlusion tolerance lets many positions through in
   aggregate. Measured on the occlusion benchmark (2534 templates, 50 %
   tolerance, threshold 30): **9548 ms → 1021 ms** per find at K = 512 with the
   same 8/8 recall and the same scores. Choose K with margin over the worst
   coarse rank you can produce — 512 covers a worst observed rank of 138;
   very low thresholds on cluttered scenes want a larger K. Off by default, so
   results are unchanged unless you ask for it.
6. **Memory**: per-thread scratch buffers are **reused between calls**, so the working
   set stays flat instead of churning the heap per frame. Measured on the test scene
   (600×473): 39 MB for the harness with one model set, **38 → 38 MB** across a
   4-worker × 100-find soak, **39 → 39 MB** across 200 sequential finds. With ICP
   refine mode 2 active on 6 concurrent workers it was 53 MB. Expect the working set to
   grow with scene size and with the number of *concurrent* finds — budget RAM per
   worker, but do not expect per-frame allocation stalls.

Measured on this machine (Ryzen 7940H), test scene 600×473, one 361-template
full-rotation model, 128 features, default settings: **~12.3 ms per find** when
called sequentially; with **6 concurrent workers** on one handle, **~5.1 ms per find**
amortized (≈ 21 ms per-worker latency, since four to six of them run at once), results
bit-identical to sequential. Full table: § 17.

---

## 10. Threading model

- **`shm_find` is fully concurrent.** Any number of LabVIEW workers may call it on
  **one shared handle** at the same time. This is the intended usage, and it is
  validated: 6 workers × 20 finds, 0 result mismatches against the single-threaded
  baseline.
- **Training, loading and clearing take an exclusive lock.** They serialize against
  in-flight finds internally, but the supported pattern is: **train or load once at
  startup, then only find.** Do not retrain from a worker loop.
- **`shm_destroy` is safe even while other threads are inside `shm_find`** — in-flight
  calls finish on a still-valid object. Do not call it *and then* call `shm_find`.
- Per-instance settings (`shm_set_*`) take the exclusive lock too: set them at
  startup, not per frame.
- `shm_last_error()` is thread-local: each worker sees its own last error.
- Results are **bit-deterministic**: the same image and settings always produce
  byte-identical output, single- or multi-threaded.

---

## 11. Model files

`shm_save(handle, path)` writes **all** classes of one handle into one YAML file;
`shm_load(handle, path)` **replaces everything** currently in the handle.

Stored in the file:

- the trained templates (features, positions, orientations) for every class;
- per-template pose metadata (trained angle, scale, anchor point);
- the resolved `pyramid_depth`;
- a format marker (`shm_model: 1`).

**Not stored** — these are per-process settings you must re-apply after `shm_create`
in every session:

| Setting | Function |
|---|---|
| refine mode (sub-pixel / ICP) | `shm_set_refine` |
| ICP deformation cap | `shm_set_max_deformation` |
| coarse score relaxation | `shm_set_score_relax` |
| per-template candidate cap | `shm_set_max_candidates` |
| auto contrast (training-time only) | `shm_set_auto_contrast` |
| internal thread count (process-wide) | `shm_set_num_threads` |

The file is plain YAML — you can open it to check which classes are in it, but do not
hand-edit it. It is portable across machines and OSes (no absolute paths, no
machine-dependent data).

Standard startup:

```
h = shm_create()
shm_set_num_threads(1)          # if LabVIEW drives its own parallelism
shm_load(h, "models.yml")
shm_set_refine(h, 2)            # whatever your station needs
... start workers ...
```

---

## 12. Diagnosing problems

### 12.1 First moves

1. **Read the return code and `shm_last_error()`** on every failure. It names the
   function and the reason.
2. **`shm_num_templates(h, class_id)`** — 0 means the class was never trained or
   loaded in this handle; negative means a bad handle/argument.
3. **`shm_score_visualization`** — the real diagnostic. Give it a pose back from
   `shm_find` and it tells you *which* model features found their edge and *where*
   the ones that did not are located:

   ```
   shm_score_visualization(h, gray, W, H, 0, "part_a", x, y, angle, scale,
                           512, &matched, &partial, &total,
                           ux[], uy[], &unmatched_count)
   ```

   - `matched` — features found with the modelled orientation.
   - `partial` — found, but one orientation bin off (present-but-rotated contour).
   - `total - matched - partial` — features with **no edge at all**: the missing
     contour. Their coordinates are in `ux/uy` — plot them over the image and you can
     see exactly what is covered, missing, or wrongly modelled.
   - The counts reproduce the score **exactly**:
     `score = (4·matched + 3·partial)·100 / (4·total)`. That is the scorer's own
     credit, so this is a consistency check you can always run.

4. **`shm_measure_null_score`** — threshold calibration from a negative scene.
   Pass a frame **without instances** (empty line, or your scene with the
   instances painted out) and it scores the model at every pose of the search
   lattice, returning the mean / p99 / max of that chance distribution:

   ```
   shm_measure_null_score(h, neg_gray, W, H, 0, "part_a",
                          8, 10.0, &mean, &p99, &max, &poses)  // step_px, angle_step_deg
   ```

   A `min_score` above `max` can never be crossed by chance edges, and `p99`
   is the practical floor. On clean backgrounds this leaves a wide gap to the
   true-instance scores (measured: F435 null max 51–56 vs TP ≥ 68 — the
   shipped threshold 60 sits inside that gap). On structured substrates the
   chance ceiling can sit **above** the weakest true instance (measured on
   HSSM: null max ≈ 51–55 vs TP min 30–46) — then no raw-score threshold can
   separate, and the verification gates must carry the load; the tool tells
   you that with numbers before you deploy. Cost ~0.1–4 s per scene (one-off
   calibration call). See `docs/review/experiments/010_null_score_calibration.md`.

5. **`shm_measure_clutter`** — the second decision axis: is the scene *around*
   the match explained by the part? Batch query over poses (typically the ones
   `shm_find` returned); the score is never touched:

   ```
   shm_measure_clutter(h, gray, W, H, 0, "part_a", count,
                       x[], y[], angle[], scale[],
                       0 /*radius: 0 = default 10*/, &clutter, &contrast, NULL, NULL)
   ```

   - `clutter` = 100 × (unexplained strong edge pixels near the part) / (model
     feature count): pixels whose orientation no model feature within the
     radius claims. ~0 on a clean part; high = neighbours/structure/dirt.
   - `contrast` = local gradient-magnitude p99 — a `min_score` that works at
     contrast 900 may be dead at 150; measure once per line and adapt.
   - It is a **relative** measure: calibrate on your own known-good poses.
     Measured on HSSM (where the raw score cannot separate, exp 010): gating
     at the true-instance clutter ceiling removed **55.5%** of confuser
     detections at zero true-instance cost, vs 26.7% for the score alone —
     a real second axis, not a complete filter (45% survive). Do not gate on
     absolute values across different parts. See
     `docs/review/experiments/011_clutter_contrast_second_axis.md`.

6. **`shm_get_train_report`** — did the model actually train everything you
   asked for? `shm_add_template` returns `SHM_OK` when *at least one*
   (angle, scale) variant trained; a variant whose feature extraction fails
   (e.g. a scale that shrinks the part below the feature floor) is skipped
   silently. This query reports requested vs trained:

   ```
   int32_t expected, trained;
   shm_get_train_report(h, "part_a", &expected, &trained);  // trained < expected = degraded coverage
   ```

   Call it right after training (and after `shm_load`, where both values report
   the loaded variant count — requested counts are not stored in model files).
   A scale grid like `0.05..1.0` silently trains only the 1.0 variant; the
   report makes that visible instead of leaving a model that "works except at
   small scale". See `docs/review/experiments/021_housekeeping_train_report.md`.

### 12.2 Symptom table

| Symptom | Likely cause | What to do |
|---|---|---|
| CLFN "cannot load the library" although the file exists | **bitness mismatch** (32-bit LabVIEW vs x64 DLL), or `opencv_world4140.dll` missing from the folder | Check LabVIEW bitness; put both DLLs in one folder |
| `SHM_ERR_TRAIN_FAILED` (-3) | crop too small, too little edge content, or mask excludes everything | Bigger/tighter-but-complete crop; check the mask polarity (non-zero = part); try `shm_set_auto_contrast(1)` |
| Trains fine, never finds anything | wrong `step`/stride, colour image passed as gray, template trained from a different working distance, or `min_score` too high | Verify stride = 0 for packed; lower `min_score` to 0 to see what it does find; check the crop scale matches the scene |
| Works at some angles/scales but silently not at others, although training returned `SHM_OK` | some (angle, scale) variants failed feature extraction and were skipped | `shm_get_train_report(h, class, &expected, &trained)` — `trained < expected` names the coverage gap; narrow the scale range or check the crop's edge content |
| Finds the object at a low `min_score` but not at the one you want | the coarse pass rejects it before full-resolution refinement | `shm_set_score_relax(h, 0.7)` |
| One object reported several times | duplicate suppression off | `max_overlap = 0.5` |
| Score stuck around 80–90 on good parts | model learned edges that are not always there (reflection, neighbour, background) | `shm_score_visualization` to see which features fail; re-crop tighter, or train with `shm_train_from_samples` from 3+ samples to prune them |
| Score drops when the part is partly covered | expected — that is occlusion | Use the missing-feature count/coordinates as the inspection signal instead of fighting it, or re-crop to the always-visible region |
| Angle quantised to the trained step | refine mode 0 | `shm_set_refine(h, 2)` |
| Position off by ~1 px | refine mode 0 or 1 | `shm_set_refine(h, 2)` |
| ICP result looks worse on deformed parts | correspondence cap too tight | `shm_set_max_deformation(h, 4..6)` — and only for those parts |
| Slow | too many trained angles, depth 2 on a big template, per-model `shm_find` calls, thread oversubscription, or a low `min_score` letting thousands of coarse candidates through | Train only the real angle range; `shm_set_config(h,0)`; batch all classes in one call; `shm_set_num_threads(1)` when LabVIEW runs N workers; `shm_set_max_candidates(h, 16..64)` for wide-angle / low-threshold searches |
| Results differ from the PC that trained them | different `shm.dll` build, or a setting not re-applied after load | Same build on both machines; re-apply the § 11 "not stored" settings |
| Garbage / diagonally sheared detections | wrong `step` | Pass 0 for packed images, or the true byte stride |

---

## 13. Recipes

### 13.1 Part rotates freely

```
shm_add_template(h, crop, w, h, 0, NULL, 0, 360, 2, 0,0,0, 128, "part_a")
shm_set_refine(h, 2)     # continuous angle, so the 2° step costs nothing
```

### 13.2 Part rotates only ±30°

```
shm_add_template(h, crop, w, h, 0, NULL, -30, 60, 2, 0,0,0, 128, "part_a")
```
Much faster than 360° and just as accurate. Reported angles come back in `[0,360)`,
so `-10°` is reported as `350°`.

### 13.3 Part size varies ±10 %

```
shm_add_template(h, crop, w, h, 0, NULL, 0, 360, 2, 0.9, 1.1, 0.1, 128, "part_a")
```
Each scale is a full extra set of rotated templates — use the narrowest range that
works.

### 13.4 Several parts in one image, one call

```
shm_add_template(h, ..., "part_a")
shm_add_template(h, ..., "part_b")
shm_save(h, "models.yml")
...
shm_find(h, gray, W, H, 0, "", min_score, 32, 0.5, ...)   # "" = all classes
```
Match each returned pose to its class by comparing `x/y/angle/scale` against your
expected layout, or call per class if you need per-class output arrays (slower).

### 13.5 Low-contrast / shiny part

```
shm_set_auto_contrast(h, 1)
shm_add_template(h, crop, w, h, 0, NULL, 0, 360, 2, 0,0,0, 128, "part_a")
```
If the model still looks noisy, the crop contains too much varying background —
re-crop or mask it.

### 13.6 Reflections/shadows that come and go

Take 3–5 crops of the part in the same pose under the varying conditions, stack them
into one byte buffer, and:

```
shm_train_from_samples(h, 5, stack, w, h, 0, NULL, 0, 360, 2, 0,0,0, 128, 1.0, "part_a")
```

### 13.7 Occlusion / missing-part inspection

Use a match as a locator, then grade the part with the feature breakdown:

```
shm_find(h, gray, W, H, 0, "part_a", 80, 1, 0.5, x, y, a, s, score, &n)
shm_score_visualization(h, gray, W, H, 0, "part_a", x[0], y[0], a[0], s[0],
                        512, &matched, &partial, &total, ux, uy, &un)
missing = total - matched - partial
```

Gate on `missing` (and on where those coordinates fall — e.g. "no missing feature
inside the sealing area"), which is far more specific than gating on the scalar score.
Measured example: painting background over part of the object dropped feature
presence 100 % → 89.8 % and all 13 missing features landed inside the painted region.

### 13.8 Debugging a weak score

1. `shm_score_visualization` on a known-good part at a known pose.
2. Plot `ux/uy` over the scene image (a simple scatter on the IMAQ display).
3. Wherever the missing features sit on **your part**, that edge is not always there —
   remove it from the crop or mask it out and retrain.
4. Re-check: `score` should now rise, and `matched/total` should approach 1.

### 13.9 Four LabVIEW workers, one model

```
startup VI:   h = shm_create(); shm_set_num_threads(1); shm_load(h,"models.yml");
              shm_set_refine(h,2)          # store h in a global/shared variable
worker 1..4:  shm_find(h, ...)             # same handle, "Run in any thread"
shutdown VI:  shm_destroy(h)
```

### 13.10 Suggested config from example images (setup tuner)

At machine setup you usually have a handful of example frames, not a tuned
config. `docs/review/tools/tuner.py` sweeps the meaningful knobs on *your*
images and writes a ready-to-load setup file. A graphical front end
(`docs/review/tools/tuner_gui.py`, plain tkinter — run `python tuner_gui.py
[workdir]`; a light/dark theme toggle sits in the top-right and is remembered
across runs, and a standalone `SHM_Tuner.exe` can be built with
`pyinstaller --onefile --windowed --name SHM_Tuner --add-binary "shm.dll;."
tuner_gui.py` — the DLL is bundled, or set `SHM_DLL` to point at another copy) drives the same engine in three steps: **Images** (add frames,
drag them between All / Positives / Negatives; GT crosshairs + scores appear
on the thumbnails once `gt.json` exists), **Template** (double-click an image
for the crop dialog: drag a rectangle, then move it from the inside, resize
it with the 8 handles, or rotate it with the round knob above the top edge —
or ← →, Shift snaps to 15°. A rotated crop is de-rotated into an upright
template; the source frame is stored de-rotated with `crop_angle` in
`roi.txt`. The page shows the ROI in green and the 12 px context band trained
into the model in orange, plus the crop rotation; a new crop clears
`gt.json`, whose poses belonged to the old template. The Template page also
carries the sweep **constraints**: `min angle` / `max angle` (degrees, CCW,
inclusive; only this range is trained and searched, min == max = single angle)
and `target qty` (matches expected above the gate on every positive image,
default 1; negatives always expect 0). They are saved in
`<workdir>\constraints.json`, reloaded with the workdir, and changing them
invalidates the last run; angle range is written to the setup yml as
`angle_start` / `angle_extent` (default 0 / 360), while `target qty` is a
validation setting) and **Tune & verify**
(Tune / F5 runs the sweep in a worker thread; SAFEST / FASTEST / BEST cards
and the grid table show gate, margin, recall and time; the best config is
verified automatically on every example image — score, dpos/dangle vs GT,
matches `n / target qty`, negative hits — with a full-frame overlay viewer).
A positive PASSes only when it has a match near GT **and exactly `target qty`
detections above the gate**; each negative must stay at 0. Grouping is
written back to `images\pos|neg` before each run, so GUI and CLI
share workdirs. **Save config as…** exports the selected pick under your own name anywhere on
disk; since `shm_setup` resolves the referenced images relative to the config
file, the `template.png` (and `source.png` for the context recipe) are copied
next to it, so the exported folder is self-contained. CLI flow:

```
1. make a workdir; copy example frames (part present) into images\pos\,
   frames without the part (recommended) into images\neg\
2. python tuner.py <workdir> --crop      # interactive template crop
3. python tuner.py <workdir>             # sweep + evaluate + suggest
4. production: shm_create -> shm_setup(handle, "setup_best.yml", &gate)
               -> shm_find(..., gate, ...)
```

The tool establishes each positive image's pose with a reference model
(`gt.json` — edit it if the top match was wrong, then re-run), then trains every
config in the grid on the same images and reports recall, the lowest score a
true instance reaches, the highest confuser score, their margin, a suggested
gate (midpoint), and median find time. Template constraints restrict and
validate the sweep: the angle range trains only that span (F435: 0..360 deg at
step 2 trains 180 templates; -20..20 deg trains 21, and the best config drops
from 18.4 to 8.9 ms at threshold 0 / 8.0 to 5.9 ms at the gate), and
`target qty` is the number of matches expected above the gate per positive
(the `target qty` best detections per positive are treated as true; one must
be near GT; negatives expect 0). With the defaults (0..360, qty 1) the sweep
output is unchanged. Among configs with 100% recall and
margin ≥ 3 it writes three setup files: **safest** (max margin), **fastest**
(min time), **best** (max margin within 25% of the fastest time). Without
`images\neg\` the false-positive risk is measured only against confusers
inside the positive frames and the report says so (those in-frame scores are
collected in the same find pass: 1.84 s without negatives vs 2.47 s with them
on the F435 copy). CLI flags `--min-angle`, `--max-angle`, `--qty` set the
constraints and persist them to `<workdir>\constraints.json` (also editable on
the GUI Template page). Timing has two columns: `ms thr 0` is the per-image `shm_find` median
with every candidate refined — the worst case, because during the sweep the
gate is not known yet — while the three picks are additionally timed at their
own gate (`ms @ gate`), which is the cycle time production actually sees
(F435: 27.2 ms at thr 0 → 9.6 ms at gate 71). The sweep is find-bound, not
train-bound (training all 8 configs costs 0.08 s). Measured example (F435,
note 023): context recipe margin 24.1 / gate 78.5 vs tight-crop margin 5.9 —
the sweep finds the tight-crop ceiling (§ 6.7) by itself. `shm_setup` also
works with hand-written config files — format in `shm_api.h`.

---

## 14. Building the DLL from source

Prerequisites: **Visual Studio 2022 Build Tools** (C++ workload), **CMake ≥ 3.20**,
**OpenCV 4.x prebuilt Windows** (this project uses 4.14.0).

```
git clone https://github.com/Winwinwin84/shape_based_matching
cd shape_based_matching
git checkout feature/shm-dll-api
cmake -S . -B ../build -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=<path-to-opencv-build>
cmake --build ../build --config Release
```

Output: `<build>\Release\shm.dll` (plus the console harnesses `shm_test.exe` and
`shm_stress.exe`). Copy `shm.dll` and `opencv_world4140.dll` together.

Build flags that matter: `/O2 /arch:AVX2 /MT /utf-8`. `/MT` is required — the DLL must
not depend on a CRT of its own across the LabVIEW boundary.

**Verify a build before deploying it:**

- `shm_test.exe` — acceptance. Must print `ALL TESTS PASSED (0 failures)` with
  `x=263.0 y=239.0 angle=341.0 scale=1.00 score=98.0` and `... 345 ... 80.7`.
- `shm_stress.exe` — full validation suite (determinism, threads, sub-pixel accuracy,
  edge cases, fuzz, memory, multi-sample, score visualization, auto-depth, auto
  contrast, setup). Ends with `==== STRESS PASSED: 396/396 checks passed, 0 failures ====`.
  Takes ~15–20 minutes.

If the acceptance numbers move, the build is not equivalent — do not deploy it.

---

## 15. API summary

| Function | Purpose |
|---|---|
| `shm_create()` | new instance (returns handle, NULL on failure) |
| `shm_destroy(h)` | free it (safe with in-flight finds) |
| `shm_add_template(h, img, …, class_id)` | train one model from one crop |
| `shm_add_template_roi(h, src, …, roi, context_pad, …, class_id)` | train from a ROI in a larger source image, giving every feature real scene context (recommended when the template is a crop — see § 6.7) |
| `shm_train_from_samples(h, N, stack, …, min_support, class_id)` | train one model from N aligned crops, pruning unstable features |
| `shm_save(h, path)` / `shm_load(h, path)` | persist / restore all models (YAML) |
| `shm_setup(h, path, &gate)` | one-call bring-up from a setup file: settings + train + calibrated threshold (see § 13.10) |
| `shm_clear(h)` | drop all models from the handle |
| `shm_num_templates(h, class_id)` | how many templates a class has (NULL = total) |
| `shm_find(h, img, …)` | locate models in a scene — the hot, concurrent call |
| `shm_score_visualization(h, img, pose, …)` | per-feature breakdown of one pose (occlusion / weak-contour diagnostic) |
| `shm_last_error()` | human-readable reason for this thread's last error |
| `shm_set_num_threads(n)` | process-wide internal threads per find (default 4) |
| `shm_set_config(h, depth)` | search pyramid depth: 2, 3, or 0 = auto |
| `shm_set_subpixel(h, on)` | alias of `shm_set_refine(h, on ? 1 : 0)` |
| `shm_set_refine(h, mode)` | 0 off / 1 sub-pixel position / 2 sub-pixel position + angle |
| `shm_set_max_deformation(h, px)` | ICP correspondence cap (mode 2), default 3.0 |
| `shm_set_score_relax(h, factor)` | relax the coarse-level gate only, 0.3–1.0, default 1.0 |
| `shm_set_auto_contrast(h, on)` | derive gradient thresholds from the template at training time |
| `shm_set_max_candidates(h, K)` | keep only the K best candidates per template in the funnel; 0 = unlimited (default). Speeds up wide-angle / low-threshold searches (measured: full-rotation F435 283→83 ms at K=16) |
| `shm_set_max_candidates_global(h, K)` | keep only the K best coarse candidates across **all** templates before full-resolution refinement; 0 = unlimited (default). Bounds the aggregate flood (occlusion / very low thresholds): measured 9548→1021 ms at K=512 on the occlusion benchmark, recall unchanged |
| `shm_set_icp_float_points(h, on)` | ICP (refine mode 2) fits exact float model points of rotated variants instead of int-rounded ones; off = default (bit-identical). Worst-pose accuracy: position p95 2.33→1.28 px, angle p95 1.00→0.15° on the exact-GT self-rotation set |
| `shm_set_subpixel_estimator(h, mode)` | 0 = parabola (default, bit-identical), 1 = pedestal-subtracted centroid of the 5×5 response window (unbiased for wide/symmetric responses). Refine-1 median 1.48→1.41 px, p95 2.78→2.66 px on the exact-GT self-rotation set |
| `shm_set_icp_scale(h, on)` | ICP (refine mode 2) additionally fits an isotropic scale correction centred on the reported anchor; off = default (bit-identical). Exact-GT self-scale set: scale err median 0.0125→0.0016, pos median 0.73→0.57 px; coarse grid + scale ICP beats fine grid without it. Leave off if instance scale never varies (slight tail cost on scale-1 parts) |
| `shm_set_icp_corr(h, mode)` | ICP (refine mode 2) correspondence target: 0 = best integer pixel (default, bit-identical), 1 = score-weighted centroid of the accepted window candidates (subpixel target). Removes per-correspondence quantization noise that tripped the acceptance guards: exact-GT acceptance 263→287/288, p95 ~2.5→0.88 px; F435 median 1.27→0.88 px |

Full parameter documentation: `shm_api.h`. LabVIEW wiring per function:
[labview/README.md](labview/README.md).

---

## 16. Error codes

| Code | Name | Meaning |
|---|---|---|
| `0` | `SHM_OK` | success |
| `-1` | `SHM_ERR_INVALID_HANDLE` | handle is NULL or already destroyed |
| `-2` | `SHM_ERR_INVALID_ARG` | null pointer, bad size, out-of-range parameter, unknown class |
| `-3` | `SHM_ERR_TRAIN_FAILED` | no usable features in the template (too small / too little edge content) |
| `-4` | `SHM_ERR_IO` | model file could not be read or written |
| `-5` | `SHM_ERR_NOT_TRAINED` | `shm_find` on a handle with no models |
| `-6` | `SHM_ERR_INTERNAL` | unexpected internal error — read `shm_last_error()` |

No C++ exception ever crosses the DLL boundary; every failure is one of the codes
above plus a message from `shm_last_error()`.

---

## 17. Measured performance reference

All values below are printed by the two committed harnesses on one machine
(**Ryzen 7940H**, AVX2 build, `/O2 /arch:AVX2 /MT`), using the repo's own test images
— scene **600×473**, one full-rotation model of **361 templates** (0–360°/1°),
128 features, default settings. Reproduce them with `shm_test.exe` and
`shm_stress.exe` (§ 14). Treat them as expectations for a scene of this size, not
guarantees: your numbers depend on scene size, angle range, feature count and match
count.

| Measurement | Value | Source |
|---|---|---|
| Find, sequential, 1 class × 361 templates | **12.3 ms** | `shm_test` `[single-class]` |
| Find, sequential, 2 classes × 486 templates | 12.8 ms | `shm_test` `[single-thread]` |
| Find, sequential, 1 class × 31 templates (30° sweep) | 9.7 ms | `shm_test` `[limited-angle]` |
| Find, 4 concurrent workers (amortized per find) | 5.6 ms, 0 mismatches | `shm_test` `[threads]` |
| Find, 6 concurrent workers (amortized per find) | **5.1 ms**, 0 mismatches / 120 | `shm_stress` `[threads]` |
| Per-worker latency, 4 workers × 100 finds (p50 / p95 / max) | 21.8 / 24.5 / 25.9 ms | `shm_stress` `[jitter soak]` |
| Working set, 4-worker soak / 200 sequential finds | 38 → 38 MB / 39 → 39 MB | `shm_stress` |
| Working set, 6 workers with refine mode 2 | 53 MB | `shm_stress` `[icp refine]` |
| Position error, refine 0 (integer) | RMS 1.169 px, max 2.094 px | `shm_stress` `[sub-pixel]` |
| Position error, refine 1 | RMS **0.455** px, max 1.193 px | `shm_stress` `[sub-pixel]` |
| Position error, refine 2 (demeaned) | RMS **0.081** px, max 0.146 px | `shm_stress` `[icp refine]` |
| Angle error, refine 1 → refine 2 | RMS 1.675° → **0.091°**, max 0.159° | `shm_stress` `[icp refine]` |
| Refine mode 2 cost on a real scene | +0.61 ms per returned match | `shm_stress` `[icp refine]` |
| Depth 3 vs depth 2 (auto-depth) | ~2.7× faster (270 px template), ~7× (90 px), identical score | Task D/F probes |
| Auto-depth resolved | 64 px → 2, 90 px → 3, 270 px → 3 | `shm_stress` `[auto depth]` |
| Score-visualization consistency | reported 98.0469 vs recomputed 98.0469 | `shm_stress` `[score visualization]` |
| Occlusion localisation | presence 100 % → 89.8 %, 13/13 missing features inside the painted patch | `shm_stress` |
| Multi-sample pruning | single-sample 98.0 → multi-sample 100.0 on a clean part | `shm_stress` `[multi-sample]` |
| `shm_set_score_relax` runtime cost | 34.89 ms → 36.08 ms (results unchanged) | `shm_stress` `[score relax]` |

"Position error" is measured against synthetic composites with known ground truth
(64 of them for the sub-pixel section, 8 for the ICP section), not against a human
measurement. "Demeaned" means a constant systematic offset was removed before computing
the RMS, so it describes the scatter of the refinement rather than its absolute bias.

---

## 18. Limitations and gotchas

- **x64 only.** A 32-bit host cannot load it. No 32-bit build is provided.
- **8-bit grayscale only.** Convert colour/16-bit before calling.
- **`step` is a silent killer.** A wrong stride produces wrong results, not an error.
- **Scale is never refined**, in any mode. If you need scale better than the trained
  scale step, train a finer scale grid (costly) or measure scale some other way.
- **The reported origin is the centre of your template crop.** Move the origin by
  re-cropping, not by hoping for a different anchor.
- **Settings are not in the model file** (§ 11). Most "it worked on the other PC"
  reports are a missing `shm_set_refine` / `shm_set_score_relax` after `shm_load`.
- **Train once, then only find.** Training from a worker while others are finding is
  supported (it locks) but is not the intended pattern and will stall the line.
- **Memory scales with concurrent workers and scene size**, but it is stable, not
  per-frame churn: measured 38–39 MB working set on the 600×473 test scene, flat across
  a 400-find soak, 53 MB with ICP refine on 6 workers. Budget RAM per worker anyway.
- **Very small templates** (< ~32 px on a side) have too few edges to be dependable;
  the API only hard-rejects below 4×4 px, so a tiny crop can train "successfully" and
  then match unreliably.
- **The score is not a quality percentage.** It is a feature-match fraction with
  partial credit for near orientations; use `shm_score_visualization` when the number
  itself is what you are reasoning about.
- **Results are deterministic for a given build.** They are *not* guaranteed identical
  across different builds or CPU SIMD levels; deploy the same `shm.dll` everywhere a
  model is used.
