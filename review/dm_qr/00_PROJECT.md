# 2D code decode / verify / grade — what the project is (Track A, "DM/QR")

## Task

Decode **dot-matrix printed DataMatrix codes** on the same electronic
components as the OCR track (plus QR and other zxing formats as secondary),
inside `shm.dll`, CPU-only, ~2 ms per ROI (customer VDM target). Real sample
set: **54 images** (`D:\OpenCode\Projects\BitmapAI\Image\Datamatrix`, not in
git) — sparse dot-matrix ECC200 grids, many of them degraded.

Format support comes from the vendored **zxing-cpp 3.2.2** wrapper
(`third_party/zxing/`): DataMatrix and QR both decode. Real-sample validation
so far is the 54-image DataMatrix set; QR is covered by synthetic API tests
(quad mapping, multi-code, ROI), not by a real QR sample set yet.

## API surface (flat C; code lives on the DM branches, see below)

| entry | meaning |
|---|---|
| `shm_code_decode` | decode all codes in an ROI → payload + symbol quad; flags include `FAST`, `NO_DOWNSCALE`, `PURE` |
| `shm_code_verify` | payload matches expected string? (same three-state style as OCV) |
| `shm_code_grade` | ISO/IEC 15415 / 29158-style quality metrics + grade — **process-control grading, explicitly not a certified verifier's grade** |

Hard rule: **every decoded payload is ECC/Reed–Solomon validated** — the AI
stages can never emit un-validated text. No AGPL code/weights anywhere.

## Architecture

```
ROI ──► pre3 fast path (classical)                    ──► ECC-validated payload
        zxing-cpp 3.2.2, pyramid pre-built at 1/3 scale
     └─► rescue chain on miss (upscale / CLAHE / morph closes)
     └─► (A-II, optional) AI pipeline: learned detector → rectification
             → optional restoration → ECC decode
```

- The **pre3 path** is the production default: zxing-cpp builds a 1/3-size
  pyramid layer for camera frames anyway; we pre-build that exact layer
  ourselves and scan it once with `tryDownscale=false` — same payloads at
  ~1/10 the scan work. Full write-up: `ocr/DM_LATENCY_PLAN.md` +
  `ocr/real_results.md` §9.
- The **AI pipeline** (detector → rectify → restore → decode) exists as the
  enhancement route for codes classical scanning misses; detector bake-off and
  restoration decision are documented in `code2d/DETECTOR_BAKEOFF.md` /
  `code2d/RESTORATION_DECISION.md`.

## Where the code lives (important for reviewers)

Track A is **not** on the OCR branch. Worktrees:

| branch | worktree | role |
|---|---|---|
| `feature/code2d` | `D:\OpenCode\Projects\Bitmap_Vision\code2d` | Track A base: decode/verify/grade/pipeline + suites |
| `feature/dm-real-robustness` | `D:\OpenCode\Projects\Bitmap_Vision\release_r1` | current head `7a4b659`: real-data robustness + pre3 latency path (based on `release/r1-merge`) |

The `shm.dll` built in the OCR worktree does **not** export `shm_code_decode`;
DM numbers must be re-measured from a `release_r1` build.

## Evaluation

- `ocr/bench/real_eval.py dm <dll> <pkg> <dm_image_dir>` — decode rate, payload
  parity, latency over the 54 real images (run from a release_r1 build).
- Suites: decode probe 60/60, API 135/135, pipeline 26/26, grade 30/30
  (all green on `feature/dm-real-robustness`).
- Per-image results + timings: `Image\Datamatrix\decode_results.csv`.
