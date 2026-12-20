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

---

# Vision modules — conventions (code2d, OCR/OCV)

The decode / grading / OCR / OCV functions are additive to `shm.dll`; existing
matching functions and their behaviour are unchanged. Function prefixes:

| Prefix | Module | Calls |
|---|---|---|
| `shm_runtime_*` | CORE shared | runtime probe, device selection, model packages |
| `shm_code_*` | Track A | `shm_code_decode`, `shm_code_grade`, `shm_code_verify` |
| `shm_ocr_*` | Track B | `shm_ocr_read`, `shm_ocr_verify`, `shm_ocr_ocv_train/verify/save/load` |

All follow the same CLFN conventions as above: `__stdcall`, reentrant, U8 gray
image pointer + `width/height/step` (step 0 = packed), caller-allocated output
arrays, negative return = error, `shm_last_error()` text.

## Extended error codes

| Code | Meaning |
|---|---|
| -7 `SHM_ERR_MODEL` | model/config missing, invalid, or version mismatch |
| -8 `SHM_ERR_UNSUPPORTED` | option/format not supported by this build |
| -9 `SHM_ERR_DEVICE` | requested device unavailable/init failed |
| -10 `SHM_ERR_BUFFER_TOO_SMALL` | caller output buffer too small |

A decode/read that finds nothing is **not** an error: returns `0` with
`out_count = 0`. Results come back in decoder order (the order the underlying
decoder found them) — there is no confidence value and no confidence sorting.

## String output buffers (`SHM_TEXT_STRIDE` = 512 bytes)

Variable-length text results use fixed-stride slots:

- Caller allocates `max_results * 512` bytes (in LabVIEW: pre-sized U8 array,
  pass data pointer).
- Slot `i` starts at `text_buf + i*512`; the library writes a NUL-terminated
  ASCII/UTF-8 string and zero-fills the rest of the slot.
- If any result does not fit in 512 bytes incl. NUL, the call returns
  `-10` (`SHM_ERR_BUFFER_TOO_SMALL`) and `out_count = 0`.

## Unified verify result (`ShmVerifyResult`, 1044 bytes)

Shared by `shm_code_verify` and `shm_ocr_verify`. Fixed layout, no padding:

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0 | I32 | `state` | 0 = PASS, 1 = FAIL (clear mismatch), 2 = REJECT (unreadable/low confidence) |
| 4 | SGL | `score` | 0..100 match score |
| 8 | I32 | `length` | characters compared (0 if unreadable) |
| 12 | I32 | `mismatch_count` | positional differences vs pattern |
| 16 | I32 | `first_mismatch` | 0-based position, -1 if none |
| 20 | U8[512] | `expected` | NUL-terminated pattern / expected payload |
| 532 | U8[512] | `actual` | NUL-terminated read / decoded text (may be empty on REJECT) |

In LabVIEW: either mirror this as a flattened cluster (five numeric fields +
two 512-byte U8 arrays, no padding) or allocate a 1044-byte buffer and read
fields by offset. `state` is the primary production result — keep FAIL
(wrong marking) and REJECT (could not read) distinct in station logic.

## Track A — 2D code decode (`shm_code_decode`, A3/A4)

```
shm_code_decode(
  handle                        Pointer
  gray                          Pointer  <- U8 2D array or IMAQ pixel ptr
  width  height                 I32
  step                          I32      <- 0 = packed
  flags                         I32      <- 0 = defaults (see flag table)
  roi_x  roi_y  roi_w  roi_h    I32      <- all 0 = whole image
  max_results                   I32      <- 1..255
  text_buf                      Pointer  <- U8 array, max_results * 512 bytes
  quad_xs                       Pointer  <- DBL array, max_results * 4
  quad_ys                       Pointer  <- DBL array, max_results * 4
  info                          Pointer  <- U8 array, max_results * 128 bytes
  out_count                     I32*     <- pointer to an I32
) -> I32 error (0 = OK)
```

`max_results` is **both** the capacity of every output array and the maximum
number of symbols the decoder returns: size all four buffers from the same
number. `out_count` receives the actual count (may be less, and 0 when the image
holds no readable code — that is `0` OK, not an error).

Wiring notes:

- Allocate the outputs as **pre-sized arrays** and pass their data pointers
  ("Array Data Pointer" after `Initialize Array`). Text slots are 512 bytes
  each (see *String output buffers* above); if any payload needs more, the call
  returns `-10` with `out_count = 0` and writes nothing at all.
- `info` slot `i` starts at `info + i*128`; read it with the `ShmCodeInfo`
  offsets below (`Str[N]` = NUL-terminated, remainder zero-filled).
- Quads: `quad_xs[i*4 + k]` / `quad_ys[i*4 + k]`, `k = 0..3`, in order
  **TL, TR, BR, BL**, in source-image pixel coordinates (0-based). With an ROI
  the quads are already translated back to source coordinates, so they can be
  drawn straight over the full image.
- ROI: when used, `roi_width`/`roi_height` must be > 0 and the rectangle must
  lie fully inside the image, otherwise `-2`. Cropping is real — the decoder
  only sees the ROI, so codes outside it are never returned.
- Thread-safe: N LabVIEW workers may call `shm_code_decode` on one shared handle
  at the same time (verified 8 threads × 50 calls, all results correct).
- Every payload is ECC/Reed–Solomon validated by the decoder before it is
  returned; a returned string is never a "best guess".
- Measured on the dev station (CPU, `shm_code_baseline --synthetic`,
  `code2d/classical_baseline.txt`): overall p50 **0.307 ms**, mean 0.363 ms over
  144 frames; clean symbols 0.242 ms p50; the largest QR (v7-H) stays under
  ~1.6 ms even rotated 45°.

### `shm_code_decode` flag bits (`flags`, I32)

| Bit | Value | Name | Effect (default = bit clear) |
|---|---|---|---|
| 0 | 1 | `SHM_CODE_FLAG_NO_ROTATE` | Skip the rotated-symbol search |
| 1 | 2 | `SHM_CODE_FLAG_NO_INVERT` | Do not look for white-on-black symbols |
| 2 | 4 | `SHM_CODE_FLAG_NO_DOWNSCALE` | Do not try downscaled copies of large images |
| 3 | 8 | `SHM_CODE_FLAG_FAST` | Disable "try harder" effort (faster, lower read rate) |
| 4 | 16 | `SHM_CODE_FLAG_PURE` | Image is exactly one clean symbol, nothing else |
| 5 | 32 | `SHM_CODE_FLAG_AI` | If the classical full-frame read finds nothing, run the code2d model's detector → rectify → decode stage (requires `shm_runtime_load_model`; without a package the call returns `-7`, it never silently falls back) |
| 6 | 64 | `SHM_CODE_FLAG_AI_ONLY` | AI stage only, skip the classical full-frame attempt (implies bit 5) |
| 7 | 128 | `SHM_CODE_FLAG_ADAPTIVE3` | For frames the internal 1/3-scale fast path does not cover (tight ROI around the code, very large frames): decode a 1/3 box-average layer first, fall back to the standard pipeline on a miss. Dot-matrix codes in tight ROIs read far more and much faster; ignored with FAST. First pass that finds any symbol wins — use per-code ROIs for mixed-difficulty multi-symbol frames |
| 8..14 | 0x7F00 | format mask | Symbologies to look for; `0` = QR + DataMatrix |

Format mask bits (shifted left by 8 when combined into `flags`): QR `1<<0`,
DataMatrix `1<<1`, Micro QR `1<<2`, rMQR `1<<3`, Aztec `1<<4`, PDF417 `1<<5`,
MaxiCode `1<<6`. Example — QR only: `flags = 1 << 8` = `256`. Any bit outside
these positions returns `-2`.

Defaults (`flags = 0`) are the highest-read-rate setting: try-harder, rotate,
invert and downscale all on, QR + DataMatrix. Set bits only to save time.

### `ShmCodeInfo` layout (128 bytes per result, no padding)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0 | I32 | `format` | 0 unknown, 1 QR, 2 DataMatrix, 3 Micro QR, 4 rMQR, 5 Aztec, 6 PDF417, 7 MaxiCode |
| 4 | I32 | `orientation` | degrees, −180..180 |
| 8 | U32 | `flags` | bit0 inverted, bit1 mirrored, bit2 has-ECI, bit3 reader-init, bit4 structured-append, bit5 found via the AI localisation stage |
| 12 | I32 | `sequence_index` | structured-append index, −1 if none |
| 16 | I32 | `sequence_size` | structured-append count, −1 if none |
| 20 | I32 | `reserved` | 0 |
| 24 | Str[8] | `ec_level` | QR `"L"`/`"M"`/`"Q"`/`"H"`; DataMatrix `""` |
| 32 | Str[8] | `version` | symbol version, e.g. QR `"7"`, DM `"3"` |
| 40 | Str[8] | `symbology_identifier` | e.g. `"]Q1"` (QR), `"]d1"` (DM) |
| 48 | Str[16] | `content_type` | `"Text"`, `"Binary"`, `"GS1"`, … |
| 64 | Str[64] | `sequence_id` | structured-append id, `""` if none |

### `shm_code_verify` — decode + content check in one call (A7)

```
shm_code_verify(
  handle                        Pointer
  gray                          Pointer
  width  height                 I32
  step                          I32
  flags                         I32      <- same bits as shm_code_decode
  roi_x  roi_y  roi_w  roi_h    I32
  max_results                   I32      <- 1..255
  expected                      C string <- pattern, < 512 bytes
  out                           Pointer  <- ShmVerifyResult, 1044 bytes
) -> I32 error (0 = OK)
```

Image, `flags`, ROI and `max_results` behave exactly as in `shm_code_decode`
(one shared parser, so the two entry points cannot drift apart). The decoder
runs with `max_results` symbols and the pattern is compared against every
payload found:

| Situation | `state` | `actual` |
|---|---|---|
| any payload matches the pattern | `0` PASS | the matching payload |
| symbols decoded, none match | `1` FAIL | the closest payload (fewest mismatches) |
| nothing decoded | `2` REJECT | `""` |

Pattern language (byte-oriented, case-sensitive): a literal byte must equal the
same byte, `?` matches exactly one byte, `*` matches any sequence (including
empty). Example: `SN-2026-????` requires exactly four more bytes, `LOT-*` only
checks the prefix. The pattern must be shorter than 512 bytes (`-2` otherwise).

Station wiring:

- `state` is the production verdict. Keep **FAIL** (part present, wrong marking
  → scrap/record) and **REJECT** (could not read → re-shoot / reposition) as
  separate branches; collapsing them into one "NG" hides feed and optics
  problems.
- `score` is `100·(length − mismatch_count)/length` (100 on PASS, 0 on REJECT);
  `first_mismatch` is the 0-based position of the first difference, `-1` when
  there is none — use it to highlight the offending character on the HMI.
- `out` is zeroed on entry and on every error return, so a stale PASS from the
  previous frame cannot survive an error.
- A decoded payload longer than 511 bytes returns `-10`
  (`SHM_ERR_BUFFER_TOO_SMALL`).
- Cost: verification adds no measurable time — measured p50 **0.331 ms** for
  `shm_code_verify` vs **0.351 ms** for `shm_code_decode` on the same 144
  frames (`shm_code_baseline --verify-bench`, `code2d/verify_benchmark.txt`),
  with verdicts tracking the decoder exactly (142 PASS / 0 FAIL / 2 REJECT, the
  2 REJECTs being the frames the classical decoder cannot read).

## `shm_code_grade` — symbol quality grading (A16–A22)

```
shm_code_grade(
  handle                        pointer (ShmHandle)
  gray                          pointer -> U8 image
  width / height / step         I32, I32, I32   (step 0 = packed)
  flags                         I32  <- same bits as shm_code_decode (incl. AI bits)
  roi_x / roi_y / roi_w / roi_h I32  (all 0 = whole image)
  standard                      I32  <- 0 = ISO 15415 (print), 1 = ISO 29158 (DPM)
  out_grade                     Pointer -> ShmCodeGrade, 300 bytes
) -> I32 error (0 = OK)
```

Decodes one frame (internally `max_results = 1`) and grades the first
ECC-valid symbol in the style of ISO/IEC 15415 (print) or ISO/IEC 29158
(direct part marking). **These are process-control quality estimates computed
from the camera image — NOT a certified ISO verification.** UDC and error
margin are estimates (the decoder does not expose corrected-codeword counts);
DIS (discolouration) needs colour and is never measured from grayscale input.

A frame with no readable symbol is **not** an error: `SHM_OK` with `DEC = 0`
(grade F) and every other parameter not measured (`-1` / `"--"`). Grades:
`4=A 3=B 2=C 1=D 0=F`, `-1`/`"--"` = not measured; `overall` = worst measured
parameter (a failed decode is always F).

Parameter arrays (`param_grade` / `param_value` / `param_letter`, index =
parameter):

| Idx | Param | `param_value` meaning | Direction |
|---|---|---|---|
| 0 | SC — symbol contrast | (light−dark)/255 | higher better |
| 1 | MOD — modulation | min adjacent light-dark pair / SC | higher better |
| 2 | FPD — fixed pattern damage | 1 − worst module deviation / SC | higher better |
| 3 | DEC — decode | 1 read / 0 failed | pass/fail |
| 4 | PG — print growth | worst edge deviation, module units | lower better |
| 5 | UDC — undecoded codewords | estimated corrected fraction (see note) | lower better |
| 6 | NUI — non-uniform illumination | quadrant offset spread / SC | lower better |
| 7 | DIS — discolouration | never measured from grayscale (`"--"`) | — |
| 8 | DMG — damage | fraction of optically anomalous modules | lower better |

UDC / error-margin note: zxing exposes the *detected* (binarised) module
matrix, not the ECC-corrected codeword count, so UDC is estimated from
optically anomalous modules (8 modules ≈ 1 codeword) and `error_margin` is
the remaining fraction of the Reed–Solomon correctable capacity `t = ec/2`
(QR/DM capacity tables generated from the vendored zxing sources). Damage
that binarises cleanly (solid ink) is invisible to this estimate; partial
degradation (speckle, blur, low contrast, smudges) is reflected.

### `ShmCodeGrade` layout (300 bytes, no padding)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0 | I32 | `standard` | selector echoed back (0/1) |
| 4 | I32 | `overall` | worst measured grade, −1 none |
| 8 | Str[4] | `overall_letter` | `"A"`..`"F"`, `"--"` |
| 12 | I32[9] | `param_grade` | per table above, −1 = not measured |
| 48 | SGL[9] | `param_value` | measured values, −1 = not measured |
| 84 | Str[4][9] | `param_letter` | per-parameter letters |
| 120 | I32 | `modules_x` | symbol grid size |
| 124 | I32 | `modules_y` | |
| 128 | I32 | `format` | same values as `ShmCodeInfo.format` |
| 132 | SGL | `error_margin` | RS capacity remaining (estimate), −1 unknown |
| 136 | Str[4] | `error_margin_letter` | derived diagnostic, not an ISO item |
| 140 | SGL | `reflectance_min` | module reflectance range 0..255 |
| 144 | SGL | `reflectance_max` | |
| 148 | I32 | `module_mismatches` | sampled-vs-detected grid disagreements |
| 152 | I32 | `rs_capacity` | correctable symbol errors `t`, −1 unknown |
| 156 | Str[8] | `version` | QR `"1".."40"`, DM `"1".."24"` |
| 164 | Str[8] | `ec_level` | QR `"L"/"M"/"Q"/"H"`, else `""` |
| 172 | Str[128] | `note` | measurement caveats (e.g. DIS not measured) |

Errors: `-1` invalid handle, `-2` bad pointer/dimensions/flags/standard,
`-7` AI flag without a loaded code2d model package (no silent fallback),
`-6` internal. `out_grade` is zeroed on entry and on every error return.
Grading fully measures QR / MicroQR / square DataMatrix; other symbologies
report DEC only. Validation: `shm_code_grade_test` 30/30 and the per-condition
grade matrix in `code2d/grade_validation.txt`.

## Device selection modes

`SHM_DEVICE_AUTO` = 0 (default: GPU if usable, else CPU), `SHM_DEVICE_CPU` = 1
(force CPU, bit-reproducible), `SHM_DEVICE_GPU` = 2 (explicit GPU index).
Explicit GPU selection never silently falls back: if unusable it returns
`SHM_ERR_DEVICE` and `shm_last_error()` explains why.

## shm_runtime_info — startup acceleration probe (no handle needed)

```
shm_runtime_info(out ShmRuntimeInfo) -> I32     (call once at startup)
```

Fill a 920-byte `ShmRuntimeInfo` buffer (LabVIEW: byte array or matching
flattened cluster) with the device/acceleration report. Safe on CPU-only
machines (returns `SHM_OK` with `gpu_count = 0`, `active_ep = "cpu"` and a
`fallback_reason`), thread-safe, callable before `shm_create`, needs only the
NVIDIA driver (no CUDA toolkit), never creates a CUDA context.

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0 | I32 | `has_nvidia_gpu` | 1 if nvcuda.dll usable and >= 1 CUDA device |
| 4 | I32 | `gpu_count` | 0..8 reported in `gpus[]` |
| 8 | I32 | `gpu_inference_available` | 1 if a GPU inference runtime is usable right now (bundled ORT has CUDA provider + complete pack + driver >= 576.02 + free VRAM >= threshold) |
| 12 | I32 | `active_device` | CPU(1) or GPU(2) — what AUTO would pick |
| 16 | I32 | `active_gpu_index` | -1 when active device is CPU |
| 20 | Str[32] | `driver_version` | NVIDIA driver version, e.g. "551.86" |
| 52 | Str[32] | `active_ep` | execution provider name: "cpu", "cuda", ... |
| 84 | Str[128] | `fallback_reason` | "" when GPU active, else why not |
| 212 (pad 216) | `ShmGpuInfo[8]` | `gpus` | each 88 B: name Str[64] @0, compute_major I32 @64, compute_minor I32 @68, total_vram_mb U64 @72, free_vram_mb U64 @80 |

`has_nvidia_gpu = 1` with `gpu_inference_available = 0` means the RTX card is
present but the GPU inference runtime is not usable (see `fallback_reason`) —
the library runs on CPU. Use this report in the LabVIEW startup log to
distinguish CPU-only stations from GPU-capable ones.

## ONNX Runtime (AI inference dependency)

AI-enhanced stages (2D decode, OCR/OCV) run on ONNX Runtime **1.32.0**.
`shm.dll` looks for `onnxruntime.dll` **explicitly in its own folder** — never
through the default DLL search order. This is deliberate: Windows 11 ships an
inbox `C:\Windows\System32\onnxruntime.dll` (v1.17.x) that would otherwise
shadow the pinned runtime. If the bundled files are missing, `shm.dll` still
loads and all existing matching functions keep working; AI-related calls
fail cleanly with a message from `shm_last_error()` (no crash). Models are
loaded once per process and shared across handles/workers; `onnxruntime.dll`
is loaded lazily on first AI use.

### CPU station deployment (default)

Deploy next to `shm.dll` (same folder as the OpenCV runtime):

```
onnxruntime.dll                    ORT 1.32.0 CPU build (~19.6 MB)
onnxruntime_providers_shared.dll
```

CPU-only stations don't ship the GPU provider or `cuda\`, so
`shm_runtime_info()` reports `gpu_inference_available = 0` with
`"bundled onnxruntime.dll is CPU-only ..."` even if an RTX card is present.

### GPU station deployment (optional CUDA pack)

GPU acceleration is strictly opt-in at deployment time. In addition to the
files above, a GPU station replaces `onnxruntime.dll` with the **ORT 1.32.0
GPU CUDA 12 build** (~20.1 MB; same `OrtGetApiBase` version string "1.32.0")
and adds:

```
onnxruntime.dll                    ORT 1.32.0 GPU CUDA12 build
onnxruntime_providers_shared.dll
onnxruntime_providers_cuda.dll     ORT CUDA execution provider (~420 MB)
cuda\
  cudart64_12.dll                          CUDA runtime 12.9.79
  cublasLt64_12.dll                        cuBLAS 12.9.2.10
  cublas64_12.dll                          cuBLAS 12.9.2.10
  cufft64_11.dll                           cuFFT 11.4.1.4
  nvrtc64_120_0.dll                        NVRTC 12.9.86
  nvrtc-builtins64_129.dll                 NVRTC 12.9.86
  cudnn64_9.dll                            cuDNN 9.10.2.21 (split DLLs)
  cudnn_graph64_9.dll
  cudnn_ops64_9.dll
  cudnn_cnn64_9.dll
  cudnn_adv64_9.dll
  cudnn_heuristic64_9.dll
  cudnn_engines_precompiled64_9.dll
  cudnn_engines_runtime_compiled64_9.dll
  licenses\                                NVIDIA/ORT license texts
```

Important: `onnxruntime_providers_cuda.dll` must sit **next to
`onnxruntime.dll`** (ORT loads it from the `onnxruntime.dll` directory
itself); `cuda\` holds only the CUDA/cuDNN runtime DLLs, which `shm.dll`
preloads lazily by absolute path on first GPU use so system `PATH` copies can
never shadow the pinned versions. Total pack is ~2.5 GB.

Runtime requirements (checked, never bypassed):

- NVIDIA display driver **>= 576.02** on Windows (CUDA 12.9 GA minimum; the
  `CUDA X.Y` driver-API fallback requires >= 12.9). Older or unreadable
  driver version → GPU inference unavailable (`fallback_reason` explains).
- Imported VC++ 2015–2022 runtime DLLs (`MSVCP140`, `VCRUNTIME140`,
  `VCRUNTIME140_1`) must be present on the station (the ORT CUDA provider
  imports the dynamic CRT even though `shm.dll` itself uses `/MT`).
- The GPU machine must be able to allocate CUDA memory; each CUDA session uses
  a bounded BFC arena (see below) so inference cannot exhaust VRAM.

`shm_runtime_info()` reports `gpu_inference_available = 1`, `active_ep =
"cuda"` only when the bundled ORT exposes `CUDAExecutionProvider`, every file
above is present, the driver meets the minimum, and free VRAM is above the
safety threshold (see GPU ownership + guardrails below). The probe only checks
these facts — it loads no CUDA/provider DLL and creates no CUDA context. Any
missing file is named in `fallback_reason` (e.g.
`GPU pack incomplete: missing cuda\cudart64_12.dll`). On such a station AUTO
silently runs CPU and explicit `SHM_DEVICE_GPU` returns `-9`.

Bounded CUDA session profile (applied to every CUDA session):

| ORT CUDA option | value | reason |
|---|---|---|
| `arena_extend_strategy` | `kSameAsRequested` | no over-allocation growth |
| `gpu_mem_limit` | 1 GiB default (`kDefaultGpuMemLimitBytes`) | bounded per-session arena |
| `cudnn_conv_algo_search` | `HEURISTIC` | no exhaustive search at load time |
| `enable_cuda_graph` | `0` | no CUDA graph capture complexity |
| `tunable_op_enable` | `0` | deterministic startup |
| `do_copy_in_default_stream` | `1` | safe default stream ordering |
| `CUDA_MODULE_LOADING` env | `LAZY` (if unset) | lazy CUDA module loading |

The CUDA session cache key includes `use_cuda`, device id, and `gpu_mem_limit`
so CPU and GPU sessions (or different limits) never alias. `SessionParams`
exposes `use_cuda`, `cuda_device_id`, `gpu_mem_limit_bytes` plus the defaults
above for internal callers.

### GPU ownership + guardrails (C9)

**Single GPU-owning process rule (station operating rule).** Run GPU AI
inference in **one process per GPU/station** — normally the single LabVIEW
application instance. All handles, LabVIEW workers and threads inside that
process share the one process-wide ONNX Runtime CUDA runtime and the shared
session cache (one CUDA context, one session per model/params). Avoid running
multiple independent processes that each do GPU inference on the same GPU
unless the VRAM budget accounts for per-process context overhead and model
arenas: each process creates its own CUDA context.

Measured multi-instance memory on the dev station (RTX 4060 Laptop, 8187 MB
total, 7452 MB free baseline, driver 595.79), each child process warmed up via
`shm_set_device(GPU, 0)`:

| GPU-owning processes | Free VRAM while holding | Total VRAM used | Per process |
|---|---|---|---|
| 0 | 7452 MB | 0 | — |
| 1 | 7365 MB | 87 MB | 87 MB |
| 2 | 7278 MB | 174 MB | 87 MB |
| 4 | 7105 MB | 347 MB | ~87 MB |

A tiny CUDA session (`add.onnx`, 1 GiB arena cap) totals ~95 MB in that
process — only ~8 MB over the context baseline, because `kSameAsRequested`
allocates on demand under the bounded arena cap rather than reserving the full
1 GiB. Budget roughly **~87 MB VRAM per GPU-using process** plus each loaded
model session's actual arena footprint.

Guardrails:

- **Free-VRAM threshold.** Default reserve **1024 MiB**
  (`kGpuMinFreeVramMb`). The GPU path is refused (before any CUDA context or
  session) when free VRAM is below the reserve, or when free VRAM is unknown
  (NVML query failed → `free_vram_mb = 0`). `fallback_reason` reports
  `free VRAM <n> MB below required <m> MB (...)` or `free VRAM unavailable ...`.
  `shm_runtime_info()` then reports `gpu_inference_available = 0`, AUTO
  silently runs CPU, and explicit `SHM_DEVICE_GPU` returns `-9`. Operator
  override: environment variable `SHM_GPU_MIN_FREE_MB` (decimal MiB; `0`
  disables the guard; unparsable/negative values fall back to the default).
  It is read on each probe/`shm_set_device` call.
- **Per-index check.** `shm_set_device(GPU, device_index)` also checks the
  selected GPU's free VRAM against the threshold before warm-up.
- **Bounded arena + no unbounded growth.** See bounded CUDA session profile
  above (1 GiB default cap, `kSameAsRequested`, heuristic algo search, no CUDA
  graph, lazy module loading). CPU and GPU sessions never alias in the cache.
- **Fail-safe degradation.** Missing DLL / provider / pack, driver too old,
  driver `cuInit` failure, no CUDA device, low free VRAM, warm-up failure or
  out-of-memory during a CUDA session all fail cleanly as error codes/messages
  (never a crash or exception across the DLL boundary). AUTO always falls back
  to CPU; explicit `SHM_DEVICE_GPU` returns `-9` and keeps the previous
  selection. Simulated `cuInit` failure (`cuInit failed (CUDA error 999)`),
  missing `nvcuda.dll` (`nvcuda.dll not found (no NVIDIA CUDA driver)`), no
  devices (`no CUDA devices found`) and CUDA OOM (1-byte arena cap) were tested
  end-to-end.

## shm_set_device — device for AI modules (decode / OCR / OCV)

```
shm_set_device(handle Pointer, mode I32, device_index I32) -> I32
```

Selects where the AI-enhanced vision modules run on this handle. Shape
matching (`shm_find`) always stays on CPU. Per-instance, callable any time,
not stored in model files; the selection survives `shm_load` / `shm_clear`.
Default after `shm_create` is AUTO.

| mode | value | behaviour |
|---|---|---|
| `SHM_DEVICE_AUTO` | 0 | GPU if usable, otherwise CPU. Never fails for missing/unusable GPU. |
| `SHM_DEVICE_CPU` | 1 | Force CPU (bit-reproducible on every machine). |
| `SHM_DEVICE_GPU` | 2 | Require GPU `device_index` (0-based, < `gpu_count`). Returns `-9` (`SHM_ERR_DEVICE`) with `shm_last_error()` reason if unusable; previous selection stays. |

Warm-up runs inside this call when a GPU is selected, never per frame: it
lazily preloads the pinned `cuda\` DLLs (if not already loaded), creates a
tiny embedded ONNX model session on the CUDA execution provider with the
bounded-arena profile and verifies one inference (`x + y` = 11..66), then
releases the warm-up session. Measured on an RTX 4060 Laptop (driver 595.79):
cold first CUDA session ~0.75 s total in a standalone smoke test (provider
append ~249 ms, session create ~378 ms, first run ~126 ms, steady-state tiny
run ~0.14 ms); inside `shm_set_device(GPU, 0)` ~17–20 ms once OS/driver caches
are warm (second warm-up ~9–12 ms). If warm-up fails, AUTO silently stays on
CPU and explicit GPU mode returns `-9` with the reason; previous selection
stays on error. `device_index` is ignored unless mode is `SHM_DEVICE_GPU`.
Check `shm_runtime_info()` first to log whether a GPU is available; on
stations with an RTX card but CPU-only ORT or an incomplete `cuda\` pack, AUTO
runs CPU and explicit GPU selection returns `-9`.

## Model packages — versioned model/config loader (AI modules)

Both AI tracks (2D decode/OCR) load their ONNX models and settings from a
**model package directory**. Standard deployment next to `shm.dll`:

```
shm.dll
onnxruntime.dll
onnxruntime_providers_shared.dll
models\
  code2d\                <- package for Track A (kind "code2d")
    manifest.json
    ...model files...
  ocr\                   <- package for Track B (kind "ocr")
    manifest.json
    ...model files...
```

A package is self-describing: `manifest.json` lists every file with its exact
byte size and SHA-256, plus a free-form `config` JSON object. Validation checks
the manifest schema, target kind, runtime compatibility, and every file's
presence/size/SHA-256 — corrupt or modified model files are rejected with
`SHM_ERR_MODEL` instead of producing wrong results.

### `manifest.json` schema 1

```json
{
  "schema": 1,
  "kind": "ocr",
  "name": "chip-ocr-v1",
  "version": "1.0.0",
  "min_runtime": 1,
  "files": [
    { "path": "det.onnx", "sha256": "<64 hex chars>", "size": 123456 },
    { "path": "rec.onnx", "sha256": "<64 hex chars>", "size": 789012 }
  ],
  "config": {
    "charset": "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ",
    "rec_height": 48,
    "min_confidence": 0.6
  }
}
```

| Field | Required | Rules |
|---|---|---|
| `schema` | yes | integer, must be `1` (this build). Larger → `-8` (`SHM_ERR_UNSUPPORTED`). |
| `kind` | yes | `"code2d"` or `"ocr"`; must match the API kind parameter. |
| `name` | yes | non-empty string, max 63 bytes, no control characters. |
| `version` | yes | non-empty string, max 31 bytes, no control characters. |
| `min_runtime` | no | integer ≥ 1 (default 1). Larger than this build → `-8`. |
| `files` | yes | non-empty array of `{path, sha256, size}`. `path` is relative with `/`, no `..`, no `./`, no drive/colon, no leading slash, no Windows reserved names (e.g. `CON`); duplicate paths rejected. `sha256` is 64 hex chars (case-insensitive); `size` is the exact byte size. |
| `config` | no | JSON object (any content), passed to the module; defaults to `{}`. |

Unknown top-level keys are ignored for forward compatibility. The manifest
itself is limited to 4 MiB. Validation hashes every listed file: expect roughly
150 ms per 20 MB on first load per handle (measured ~126 MB/s on the dev
machine); ORT session caching still shares loaded networks process-wide.

### `shm_runtime_validate_model` — check a package (no handle)

```
shm_runtime_validate_model(model_dir String, expected_kind I32, out_info ShmModelInfo) -> I32
```

Validates a package without creating a handle (useful at startup / service
diagnostics). `model_dir` NULL/`""` uses the default location for
`expected_kind` (not allowed with `expected_kind = 0`). `expected_kind`:
`SHM_MODEL_KIND_ANY` = 0, `SHM_MODEL_KIND_CODE2D` = 1, `SHM_MODEL_KIND_OCR` = 2.
`out_info` is zeroed first and filled on success. Thread-safe.

### `shm_runtime_load_model` — load a package onto a handle

```
shm_runtime_load_model(handle Pointer, kind I32, model_dir String) -> I32
```

Validates and registers a package for `kind` (`1` code2d or `2` ocr; `0` is
rejected) on this handle. `model_dir` NULL/`""` selects the default location
`<folder of shm.dll>\models\<code2d|ocr>`. On success the previous package of
the same kind is replaced; the other kind and the previous package on failure
are left untouched. Registration survives `shm_load()` / `shm_clear()` (shape
matching model files do not affect AI packages) and is thread-safe.

### `shm_runtime_get_model` — query the registered package

```
shm_runtime_get_model(handle Pointer, kind I32, out_info ShmModelInfo) -> I32
```

Fills `ShmModelInfo` for the package registered on this handle; returns `-7`
(`SHM_ERR_MODEL`) with `out_info` zeroed if no package of that kind is loaded.

Errors from all three: `-7` `SHM_ERR_MODEL` (missing/invalid manifest, kind
mismatch, missing file, size/checksum mismatch, bad path), `-8`
`SHM_ERR_UNSUPPORTED` (manifest schema or `min_runtime` newer than this build),
`-2` `SHM_ERR_INVALID_ARG`, `-1` `SHM_ERR_INVALID_HANDLE`. The detailed reason
(with file name, line/column for JSON syntax errors, expected/actual digest for
corruption) is in `shm_last_error()`.

### `ShmModelInfo` layout (692 bytes, offset-based for LabVIEW)

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0 | I32 | `kind` | 1 = code2d, 2 = ocr |
| 4 | I32 | `schema_version` | manifest schema (1) |
| 8 | I32 | `file_count` | number of verified files |
| 12 | I32 | `reserved` | 0 |
| 16 | Str[64] | `name` | manifest `name` |
| 80 | Str[32] | `version` | manifest `version` |
| 112 | Str[512] | `dir` | canonical absolute package directory (UTF-8, truncated if > 511 bytes) |
| 624 | Str[65] | `manifest_sha256` | SHA-256 of `manifest.json` (64 hex + NUL), identifies exact package revision |

`Str[N]` = NUL-terminated UTF-8, remaining bytes zero-filled.

## `shm_vision_stress` — end-to-end vision pipeline stress harness (C10)

`shm_vision_stress.exe` is the CORE C10 harness skeleton: it runs the shared
vision/AI foundation in one process and writes a machine-readable baseline
report (a copy of the printed report). It is a standalone console utility for
benchmarking/diagnostics, not an API the LabVIEW application needs to call.

```
shm_vision_stress [--frames N] [--warmup N] [--workers W]
                  [--device auto|cpu|gpu[:index]]
                  [--scene WxH] [--log PATH]
```

| Option | Default | Meaning |
|---|---|---|
| `--frames N` | 60 | measured calls per worker in the `match_find` stage (and minimum runtime-probe samples; at least 30 are always taken) |
| `--warmup N` | 5 | unmeasured `shm_find` calls before timing (must succeed and find the synthetic part) |
| `--workers W` | 1 | concurrent worker threads sharing one handle; total calls = `frames × workers` |
| `--device auto\|cpu\|gpu[:idx]` | `auto` | `shm_set_device` mode: `auto`/`cpu` never fail for missing GPU; `gpu` or `gpu:N` explicitly requires GPU (strict) |
| `--scene WxH` | `1024x768` | synthetic scene size, each side 256..8192 (the 128×128 template is pasted inside) |
| `--log PATH` | none | write the report lines to PATH in addition to stdout |
| `--help`, `-h` | — | print usage and exit 0 |

Exit code: `0` all active stages passed, `1` any stage failed (or log file
could not be written), `2` invalid arguments.

### Synthetic scene (deterministic, no external images)

The shape-matching stage generates its data in memory, so the harness can run
from any working directory on any station:

- **Template:** 128×128 8-bit synthetic part — gray base with anti-aliased
  circle/rectangle/line marks and short sharp line texture so the default
  64-feature selection stays inside the object. Trained with
  `shm_add_template(..., angle_start=0, extent=0, step=15, scale=1.0,
  features=64, "stress_part")`.
- **Scene:** the template border-replicated to `W×H`, with the template
  pasted verbatim (no resampling) at a 16-px-aligned location
  (`max(16, W/3) & ~15`, same for Y). The coarse-gate relaxation
  `shm_set_score_relax(0.5)` is enabled because the synthetic template has
  fewer coarse-level edges than a real textured part; final `shm_find` still
  uses the full `min_score = 30.0` (level-0 score of the synthetic match is
  ~75.4, peak ~1 px from the pasted center). Each call checks `rc == SHM_OK`,
  `out_count >= 1`, and a match within 8 px of the expected center.

### Stages and report format

Each output line is `key=value` tokens (single quotes around strings that may
contain spaces):

1. `stage=runtime_probe status=pass|fail samples=... errors=... p50_ms=...
   p90_ms=... p99_ms=... mean_ms=...` + `runtime_info has_nvidia_gpu=...
   gpu_count=... gpu_inference_available=... active_device=...
   active_gpu_index=... active_ep=... driver=... reason='...'` — latency of
   `shm_runtime_info()` and the first probe result (C4/C8/C9).
2. `stage=device_select status=pass|fail requested=... rc=... warm_ms=...
   error='...'` — result/latency of `shm_set_device()`; `auto`/`cpu` pass even
   when `shm_set_device` returns `SHM_OK` with CPU fallback, explicit
   `gpu[:idx]` fails the stage unless GPU warm-up succeeds (`rc == 0`).
3. `stage=match_find status=pass|fail workers=... calls=... errors=...
   warmup_errors=... wall_ms=... throughput_fps=... p50_ms=... p90_ms=...
   p99_ms=... mean_ms=... min_ms=... max_ms=... matches=... scene=WxH
   template=128x128 error='...'` — concurrent `shm_find` stress on one handle;
   shape matching always runs on CPU regardless of device selection.
4. `stage=code_decode status=skipped reason="Track A shm_code_decode not
   available in this build"` and `stage=ocr_read status=skipped reason="Track B
   shm_ocr_read not available in this build"` — registered placeholders; the
   report format stays the same when Track A/B add their stages.
5. `memory working_set_mb=...`, `gpu has_nvidia_gpu=...
   gpu_inference_available=... free_vram_mb=... active_ep=...`, and
   `result=PASS|FAIL stages_pass=... stages_fail=...`.

### Baseline log

`vision_stress_baseline.txt` (repository root) is the committed baseline from
the CPU-only station (RTX 4060 Laptop present, CPU-only bundled
`onnxruntime.dll`; `--frames 60 --warmup 5 --workers 1 --device auto`):

- `runtime_probe`: pass, 60 samples, p50 ~8.2 ms, p90 ~9.6 ms, p99 ~777 ms
  (single cold-call outlier included), mean ~39.7 ms, `gpu_inference_available=0`,
  `active_ep=cpu` with fallback reason
  `bundled onnxruntime.dll is CPU-only (no CUDA provider; deploy GPU ORT 1.32.0)`.
- `device_select`: pass, `requested=auto rc=0`, warm ~8.5 ms.
- `match_find`: pass, 60 calls, 0 errors, 37.98 FPS, p50 ~25.8 ms,
  p90 ~27.9 ms, p99 ~33.9 ms, mean ~26.3 ms, `matches=2`, working set
  ~66.5 MB. Repeated runs on the same station vary with machine load
  (observed 38–45 FPS, p50 ~21.7–25.8 ms); the committed log is the
  canonical snapshot.
- On a GPU station (ORT GPU DLLs + `cuda\` pack staged), `--device gpu:0`
  passes with `runtime_info active_ep=cuda`, `gpu_inference_available=1`,
  `shm_set_device` warm-up and CPU `match_find` stage pass; on a CPU-only
  station explicit `--device gpu:0` correctly fails `device_select` with
  `rc=-9` (`bundled onnxruntime.dll is CPU-only ...`) while `match_find`
  still passes, yielding `result=FAIL stages_fail=1` (strict contract).
- Concurrent workers were sanity-checked with `--frames 20 --workers 4`
  (`calls=80`, 0 errors, 105.80 FPS in an ad hoc run on the same station);
  see the committed baseline log for the canonical 1-worker numbers.

### C10 GPU backend bake-off decision

A temporary bake-off compared ncnn Vulkan against ONNX Runtime CUDA on the
same synthetic two-conv model (RTX 4060 Laptop, driver 595.79): ncnn Vulkan
was slightly faster in steady state (mean 0.79–0.83 ms vs ORT CUDA
0.86–1.05 ms) and used less VRAM per held process (39 MB vs 108 MB), but
showed fp16 checksum drift, vendor-dependent Vulkan adapter enumeration
(AMD iGPU at index 0, NVIDIA at index 1) and a prebuilt-library teardown
access violation on GPU exit. **Decision: keep ONNX Runtime CUDA as the only
supported GPU backend; ncnn Vulkan is deferred** (see
`labview/VULKAN_DECISION.md` for the full measured tables, method, rationale
and revisit criteria).

## `shm_ocr_read` — AI OCR on IC chip markings (Track B, B8)

Reads text lines (laser marks) from an 8-bit grayscale image using the OCR
model package registered on the handle. CLFN signature (stdcall):

```
shm_ocr_read(handle Pointer, gray Array (U8, 1-D flattened), width I32,
             height I32, step I32, out Cluster) -> I32
```

- `gray` is the image flattened row-major; `step` = bytes per row
  (0 = tightly packed = width). Pass an ROI sub-array plus the full-image
  `step` to read only a region; returned quad coordinates are relative to
  the passed buffer.
- `out` is `ShmOcrResult` (1416 bytes): `line_count` I32, `flags` I32
  (reserved 0), then 16 × `ShmOcrLine` (88 bytes each):
  `text` 48-byte string (NUL-terminated), `quad` 8 × single — corners
  TL,TR,BR,BL in image pixels, `conf` single (mean per-character
  confidence 0..1), `reserved` I32.
- Lines are sorted top→bottom, left→right. More than 16 detected lines are
  truncated to the first 16. `line_count = 0` with return 0 means "no text
  found" (not an error).

Prerequisite: `shm_runtime_load_model(handle, 2 /*OCR*/, dir)` must have
succeeded on this handle; otherwise the call returns `-7` (SHM_ERR_MODEL).
There is no silent non-AI fallback. `-8` (SHM_ERR_UNSUPPORTED) when the
shm.dll build has no ONNX Runtime. Thread-safe on a shared handle.

Model package: kind `"ocr"`, files `textdet.onnx` + `chiprec.onnx`, config
section `"ocr"` carries charset + stage parameters (see
`ocr/train/make_package.py` for a generated example).

## `shm_ocr_verify` — OCV against an expected pattern (Track B, B11–B14)

Verifies the text lines in an image against an expected-string pattern and
returns the unified `ShmVerifyResult` (same cluster as `shm_code_verify`).
CLFN signature (stdcall):

```
shm_ocr_verify(handle Pointer, gray Array (U8, 1-D flattened), width I32,
               height I32, step I32, pattern String, flags U32,
               pass_thresh Single, reject_thresh Single, out Cluster) -> I32
```

- Pattern language (one element per expected character): literals from the
  model charset, `?` = any single character, `[A-Z0-9#-]` = character class
  (ranges over the charset), `*` = zero or more characters. Specs are
  upper-cased; characters outside the model charset return `-2`
  (SHM_ERR_INVALID_ARG).
- `flags`: `0` = defaults (constrained CTC beam on, confusable policy off);
  `1` (`SHM_OCV_FLAG_TEXT_ONLY`) skips the constrained beam (text match
  only); `2` (`SHM_OCV_FLAG_CONFUSABLE`) treats `0/O`, `1/I`, `5/S`, `8/B`
  as equivalent.
- `pass_thresh` / `reject_thresh`: mean per-character confidence gates
  (0..1); `<= 0` selects the defaults 0.90 / 0.60. `reject` must be `<= pass`.
- `out` is `ShmVerifyResult` (1044 bytes): `state` I32 — `0` PASS (read and
  matches), `1` FAIL (read clearly, does not match), `2` REJECT (could not
  read with confidence); `score` single 0..100; `length` I32;
  `mismatch_count` I32 + `first_mismatch` I32 (0-based, `-1` when none);
  `expected` / `actual` 64-byte strings (pattern text / decoded text).
- Same prerequisites and error codes as `shm_ocr_read`; thread-safe.

## `shm_ocr_ocv_*` — embedding / template OCV (Track B, B13)

For fixed-font, fixed-layout products: enroll reference images per expected
text, then verify production marks against the enrolled glyph appearance
(learned 256-d line embedding + cosine similarity). Requires a model package
that includes the embed stage (`make_package.py --embed`); otherwise these
calls return `-7` (SHM_ERR_MODEL). CLFN signatures (stdcall):

```
shm_ocr_ocv_train (handle, gray, width, height, step, text String) -> I32
shm_ocr_ocv_verify(handle, gray, width, height, step, text String,
                   pass_thresh Single, reject_thresh Single, out Cluster) -> I32
shm_ocr_ocv_save  (handle, path String) -> I32
shm_ocr_ocv_load  (handle, path String) -> I32
```

- `train` enrolls one reference image for `text` (the detected line whose
  decoded text is closest to `text` is stored). Call once per part number
  per reference image; repeated calls overwrite the enrollment.
- `verify` compares against the enrollment: PASS when cosine similarity
  `>= pass_thresh`, REJECT when `< reject_thresh` or nothing is found, FAIL
  in between; `score` = similarity × 100. Verifying an unenrolled text
  returns `-7`. Thresholds `<= 0` select 0.90 / 0.60.
- Enrollments are process-wide (shared by all handles). `save` / `load`
  persist them to a binary file (`SHMOCV1` format); `load` merges into the
  current store. `save`/`load` failures return `-4` (SHM_ERR_IO).

