# zxing-cpp — vendored barcode reader core (Track A, phase A1)

- **Upstream:** https://github.com/zxing-cpp/zxing-cpp
- **Pinned tag:** `v2.3.0`
- **Pinned commit:** `d6068bcebeb8fd9f0d35a99b00d202be86a14dbe`
- **Vendored on:** 2026-12-16
- **License:** Apache License 2.0 (see `LICENSE` in this directory; every
  vendored source file keeps its upstream copyright/SPDX header)
- **Local patches:** none — source files are unmodified upstream `v2.3.0`.
- **Build configuration:** the parent project sets `ZXING_EXPERIMENTAL_API=ON`
  before `add_subdirectory` so `Barcode::symbol()` (the detected module matrix)
  is exposed for the code2d grading engine (A16–A18); it is a PUBLIC flag in
  the vendored CMake, so library and consumers share one ABI. No source edits.

## Why v2.3.0 (not v3.x)

v3.2.2 uses C++20 constructs (`std::numbers`, `std::ranges`, designated
initializers in `BarcodeData.h`) while its CMake still advertises
`cxx_std_17`; it fails to compile against this project's C++17 build. v2.3.0
declares `cxx_std_17` and actually guards its only C++20 code (writer templates)
behind `#if __cplusplus > 201703L`, so it builds cleanly as C++17.

## What is vendored

Only the self-contained `core/` library from the `v2.3.0` release archive is
vendored, flattened into this directory:

```
third_party/zxing/
  CMakeLists.txt        (upstream core/CMakeLists.txt)
  LICENSE               (upstream top-level LICENSE)
  VENDORED.md           (this note)
  Version.h.in
  zxing.pc.in
  ZXingConfig.cmake.in
  src/                  (upstream core/src, including qrcode/, datamatrix/,
                         oned/, aztec/, maxicode/, pdf417/, libzueci/,
                         libzint/ sources present but not compiled)
```

Not vendored: upstream `example/`, `test/`, `docs/`, `wrappers/`, top-level
CMake/install glue, and bundled writers/zint (writers and C API are disabled in
our build; only decoder/reader support is enabled).

## Build integration

- Added as `third_party/zxing` via `add_subdirectory(... EXCLUDE_FROM_ALL)` in
  the repository root `CMakeLists.txt` and linked privately into `shm`.
- Project compiler flags apply: MSVC `/MT` static CRT, `/O2`, `/arch:AVX2`,
  `/utf-8` (plus the project's warning suppressions). CMake C++ standard is
  C++17 (`target_compile_features(ZXing PUBLIC cxx_std_17)`).
- zxing's `ZXING_READERS` is ON and `ZXING_WRITERS` is OFF by default in the
  vendored `CMakeLists.txt`; `ZXING_EXPERIMENTAL_API` is OFF, examples/tests/
  wrappers are not part of the vendor tree, and `ZXING_WRITERS_NEW` (libzint)
  is not built. No network fetch occurs.

## Updating

Replace the vendored files with the corresponding `core/` tree from a new
pinned tag, update the tag/commit above, keep `LICENSE` in sync, and rerun the
decode baseline tests (`shm_vision_stress`, Track A suites) before committing.
Everything decoded by zxing is ECC/Reed–Solomon validated by the reader itself.
