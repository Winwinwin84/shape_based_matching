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
    pyramid_depth 2 (default) or 3. Depth 3 adds a 1/16-resolution pass that
    only helps when the object is small relative to the scene; leave at 2 for
    large templates. Call before shm_add_template / shm_load. Stored in the
    model file and restored by shm_load.

shm_set_subpixel(handle, I32 enable) -> I32
    enable 0 (default) or 1. With 1, the reported x/y get a sub-pixel
    correction fitted to the response surface around the integer match
    (measured: position error RMS ~1.2 px -> ~0.4 px). Angle/scale stay at the
    trained template resolution; score, count and determinism are unchanged,
    and the time cost is negligible. Not stored in the model file — call it
    after shm_load too (any time is safe; per-instance).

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

---

# Vision modules — conventions (code2d, OCR/OCV)

The decode / grading / OCR / OCV functions are additive to `shm.dll`; existing
matching functions and their behaviour are unchanged. Function prefixes:

| Prefix | Module | Calls (as implemented) |
|---|---|---|
| `shm_runtime_*` | CORE shared | runtime probe, device selection |
| `shm_code_*` | Track A | `shm_code_decode`, `shm_code_grade`, `shm_code_verify` |
| `shm_ocr_*` | Track B | `shm_ocr_read`, `shm_ocr_verify` |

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
`out_count = 0`. Returned results are sorted by confidence descending.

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
| 8 | I32 | `gpu_inference_available` | 1 if a GPU inference runtime is usable right now |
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

AI-enhanced stages (2D decode, OCR/OCV) run on ONNX Runtime **1.32.0** (CPU
execution provider by default; GPU provider added later). Deploy these files
next to `shm.dll` (same folder as the OpenCV runtime):

```
onnxruntime.dll
onnxruntime_providers_shared.dll
```

`shm.dll` looks for `onnxruntime.dll` **explicitly in its own folder** — never
through the default DLL search order. This is deliberate: Windows 11 ships an
inbox `C:\Windows\System32\onnxruntime.dll` (v1.17.x) that would otherwise
shadow the pinned runtime. If the bundled files are missing, `shm.dll` still
loads and all existing matching functions keep working; AI-related calls
fail cleanly with a message from `shm_last_error()` (no crash). Models are
loaded once per process and shared across handles/workers; `onnxruntime.dll`
is loaded lazily on first AI use.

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

Warm-up (GPU runtime init) runs inside this call when a GPU is selected, not
per frame, so expect a one-time startup delay on GPU stations. `device_index`
is ignored unless mode is `SHM_DEVICE_GPU`. Check `shm_runtime_info()` first
to log whether a GPU is available; on stations with an RTX card but no GPU
inference runtime yet, AUTO runs CPU and explicit GPU selection returns `-9`.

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

