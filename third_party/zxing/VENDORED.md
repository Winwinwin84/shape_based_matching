# zxing-cpp — vendored barcode reader core (Track A, phase A1; upgraded for the DM real-sample push)

- **Upstream:** https://github.com/zxing-cpp/zxing-cpp
- **Pinned tag:** `v3.2.2`
- **Pinned commit:** `16f1d281f280700abb73ea14b16f6af197a98a09`
- **Vendored on:** 2026-12-18 (replaces `v2.3.0` / `d6068bce`, vendored 2026-12-16)
- **License:** Apache License 2.0 (see `LICENSE` in this directory; every
  vendored source file keeps its upstream copyright/SPDX header)
- **Local patches:** none — source files are unmodified upstream `v3.2.2`.

## Why v3.2.2 (upgrade from v2.3.0)

Measured on the 54 real customer DataMatrix samples (dot-matrix laser on
die): v2.3.0 + our classical+rescue chain decoded 37/54; v3.2.2 with the
same preprocessing policy decodes **53/54** (the single miss is the sample
phone readers also fail). The 3.x DM reader's rewritten detector/sampling
handles dot-matrix module grids that 2.3.0's binariser/grid-fit rejected.
See `ocr/real_results.md` §8 for the bake-off data.

Build consequence: 3.2.2 interface headers use C++20 unconditionally
(`ZXAlgorithms.h`: `std::ranges` + `requires`), so the project moved from
`CMAKE_CXX_STANDARD 17` to `20` (root `CMakeLists.txt`). C++20 fallout in
our code was limited to `path::u8string()` returning `std::u8string`
(`ai/path_u8.h` helper) — all suites pass under C++20.

## API adaptations in `code2d/code_decode.cpp` (3.x semantics)

- `tryHarder` no longer sweeps binarizers → `decode_gray` emulates it:
  LocalAverage → GlobalHistogram → LocalAverage+denoise (FAST stays 1 pass).
- `Barcode::symbol()` is now a luminance image (dark module == 0, flipped
  vs 2.3.0's set-bit matrix) → module extraction inverts accordingly
  (grading engine depends on this).
- DM `version()` returns "HxW" → mapped back to the numeric version string
  via `DataMatrix::VersionForDimensions` to keep the public API contract.
- `BarcodeFormats` is an ordered collection, not a flag set → built from a
  vector; `bytes()` returns `std::vector<uint8_t>`.
- `ZXING_EXPERIMENTAL_API` is no longer needed for `symbol()` (the root
  CMake still sets it; harmless).

## What is vendored

Only the self-contained `core/` library from the `v3.2.2` release archive is
vendored, flattened into this directory:

```
third_party/zxing/
  CMakeLists.txt        (upstream core/CMakeLists.txt)
  LICENSE               (upstream top-level LICENSE)
  VENDORED.md           (this note)
  Version.h.in
  version.rc.in
  zxing.pc.in
  ZXingConfig.cmake.in
  src/                  (upstream core/src, including qrcode/, datamatrix/,
                         oned/, aztec/, maxicode/, pdf417/, librscpp/,
                         libzueci/, libzint/ sources present but not compiled)
```

Not vendored: upstream `example/`, `test/`, `docs/`, `wrappers/`, top-level
CMake/install glue, and bundled writers/zint (writers and C API are disabled in
our build; only decoder/reader support is enabled).

## Build integration

- Added as `third_party/zxing` via `add_subdirectory(... EXCLUDE_FROM_ALL)` in
  the repository root `CMakeLists.txt` and linked privately into `shm`.
- Project compiler flags apply: MSVC `/MT` static CRT, `/O2`, `/arch:AVX2`,
  `/utf-8` (plus the project's warning suppressions). CMake C++ standard is
  C++20 (`CMAKE_CXX_STANDARD 20` in the root; upstream advertises
  `cxx_std_17` but its headers require 20 — see above).
- zxing's `ZXING_READERS` is ON and `ZXING_WRITERS` is OFF by default in the
  vendored `CMakeLists.txt`; examples/tests/wrappers are not part of the
  vendor tree, and `ZXING_WRITERS_NEW` (libzint) is not built. No network
  fetch occurs.

## Updating

Replace the vendored files with the corresponding `core/` tree from a new
pinned tag, update the tag/commit above, keep `LICENSE` in sync, and rerun the
decode baseline tests (`shm_vision_stress`, Track A suites: `shm_code_probe`,
`shm_code_api_test`, `shm_code_pipeline_test`, `shm_code_grade_test`) plus the
real-sample eval (`ocr/bench/real_eval.py dm`) before committing. Everything
decoded by zxing is ECC/Reed–Solomon validated by the reader itself.
