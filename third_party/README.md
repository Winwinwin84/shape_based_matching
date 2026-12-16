# `third_party/` — vendored third-party sources

Rules:
- **Vendored as source, not git submodules** — pinned version, reproducible `/MT /O2 /AVX2 /utf-8` build.
- Each vendored project keeps its own LICENSE file; notes in `<name>/VENDORED.md`
  (upstream URL, commit/tag, date, local patch list if any).
- Only permissive licenses allowed (MIT/BSD/Apache-2.0); **no AGPL** (e.g. Ultralytics YOLO).
- Nothing here is modified in-place without recording the patch in `VENDORED.md`.

Vendored contents:
- `zxing/` — zxing-cpp `v2.3.0` (Track A, phase A1, Apache-2.0): QR / DataMatrix
  ECC-validated decode core, built as static readers-only library (`VENDORED.md`,
  `LICENSE`)
