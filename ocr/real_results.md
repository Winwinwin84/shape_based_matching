# Real-sample test results (Track B post-release validation)

Customer images: `D:\OpenCode\Projects\BitmapAI\Image\OCR` (33 imgs, 4 products)
and `D:\OpenCode\Projects\BitmapAI\Image\Datamatrix` (54 imgs).
Harness: `ocr/bench/real_eval.py` (ctypes against the release `shm.dll`).
All numbers below are measured, not estimated. VDM targets: OCR/OCV ~2.5 ms, DM ~2 ms.

## 0. Filename semantics — IMPORTANT

The `..._Fail_<reason>_...` in every image filename means the unit was
**rejected by another inspection test** (Top Contamination, Top Edge Chip,
Top Mold Void, Pin 1 Illegible, Marking Alignment, Mold Chip, 2DID, Unit Edge).
It does **NOT** mean the OCR text or the DataMatrix code is unreadable:

- the DataMatrix codes were verified readable with a phone QR/DM reader —
  the single exception is `113715.87_Fail_Im1.2DID_Cap2_B.png`, which even a
  phone app could not read;
- the OCR markings are fully readable by human vision.

Consequence: every miss in the tables below is an **engine failure on a
readable marking**, not a physically unreadable sample. The benchmark bar is
therefore real: a correct engine should decode essentially all of these.

## 1. OCR leg — synthetic-trained package (`pkg_final`) on real images (baseline)

| Product folder | Expected text | n | exact | concat | contains |
|---|---|---:|---:|---:|---:|
| AHOK | AH / OK | 6 | 0 | 0 | 0 |
| ASI019890 | ASI / 019 / 890 | 15 | 0 | 0 | 0 |
| AZI149150 | AZI / 149 / 150 (4 chips mis-marked 229) | 7 | 0 | 0 | 0 |
| V | V | 5 | 0 | 0 | 0 |
| **overall** | | **33** | **0** | **0** | **0** |

Full domain shift confirmed: engine hallucinates synthetic-charset text
(e.g. `#T7176`, `LOT N2-96`) on real dot-matrix markings.
(OCR latency not recorded in this run — re-measure after fine-tune on idle CPU.)

## 2. DataMatrix leg — `shm_code_decode` on 54 real images

| Pass | flags | decoded | inverted used | median | p95 |
|---|---|---:|---:|---:|---:|
| default | try-harder+rotate+invert+downscale | 29/54 | 6 | 3.3 ms | 6.6 ms |
| fast | FAST + DM-only | 27/54 | 6 | 2.7 ms | 5.9 ms |
| AI (code2d synth-trained) | FLAG_AI | 29/54 | 6 | 3.7 ms | 26.1 ms |
| rescue v1 | + 2x upscale → CLAHE+2x on miss | 34/54 | 6 | 4.6 ms* | 65.9 ms* |
| **rescue v2** | + close9/close5 @1x, close3+up2, close9+CLAHE+up2 | **37/54** | 8 | 4.3 ms* | 128.0 ms* |
| fast (with v2 built) | FAST + DM-only | 27/54 | 6 | 3.1 ms | 6.0 ms |

\* measured while the GPU training job was running (CPU not idle) — success-case
latency is structurally unchanged (rescue only runs on a first-pass miss);
re-measure on idle CPU. Payload disagreements default-vs-fast: 0 in every run.
The AI stage rescued 0 misses (also synthetic-trained). Of the 17 remaining
misses, 16 are codes phone readers decode (see §0) — they need localisation +
rectification (real-domain code2d detector), not global preprocessing; only
`113715.87_Fail_Im1.2DID_Cap2_B.png` is genuinely unreadable (phone fails too).
Rescue passes implemented in `code2d/code_decode.cpp` on branch
`feature/dm-real-robustness` (commits 22d83fe, feb643c).

## 3. DM preprocessing probe (25 decode misses, Python-side variants)

| Variant | images rescued |
|---|---|
| upscale 2x (cubic) | 2 |
| upscale 2x + median blur | 2 (same images) |
| CLAHE + upscale 2x | 3 |
| upscale 3x / sharpen | 0 |
| **unique rescued** | **5/25** → potential 34/54 |

Remaining misses have intact human-readable dot-matrix codes (phone-reader
verified, except `113715.87`) → decoder localization robustness issue, not
unreadable markings. **Implemented as C++ rescue pass → 34/54 achieved (§2).**

## 4. Real-sample labeling (for fine-tune)

| Item | value |
|---|---|
| det images labeled | 33/33 (`real_lbl/det_real`) |
| rec strips | 83 (`real_lbl/rec_real`) |
| method | manual text-block rects + row-profile valley split (`ocr/tools/label_real.py`) |
| note | AHOK originals are already upright (AH/OK); logo = small ° only |

## 5. Detector fine-tune (real data mixed with synthetic)

Warm start from `textdet.onnx`, 15 epochs @ lr 2e-4, mix = 1500 synth + 33 real ×15.

| Model | val recall@IoU0.5 | precision | mean IoU | hard recall |
|---|---:|---:|---:|---:|
| textdet.onnx (baseline) | 0.8114 | 0.9511 | 0.6815 | 0.497 |
| textdet_ft.onnx | 0.8147 | 0.9494 | 0.6838 | 0.513 |

No synthetic regression; real-domain effect measured via `real_eval.py` after packaging.

## 6. Recognizer fine-tune

IN PROGRESS — warm start from `chiprec.onnx` ckpt, 8 epochs @ lr 1.5e-4,
mix = 25456 synth + 83 real strips ×60. Numbers here when the run completes.

## 7. Context: synthetic acceptance (pre-release, for reference)

| Metric | value |
|---|---|
| exact-read (synthetic holdout) | 0.570 |
| CER | 0.157 |
| acceptance checks passed | 47/47 |
| engine latency (synthetic bench) | 20.4 ms median |
