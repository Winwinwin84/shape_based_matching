# B2 — Pinned OCR stack (PP-OCRv5 mobile, ONNX)

Runtime: ONNX Runtime (CPU EP) — same runtime CORE already ships (`ai/ort_runtime`).
Source: RapidOCR (RapidAI/RapidOCR) unified ONNX model zoo, tag **v3.10.0**,
converted from PaddleOCR PP-OCRv5 mobile. License: **Apache-2.0** (PaddleOCR
code + weights; RapidOCR conversion tooling Apache-2.0). No AGPL anywhere.

Models live outside the git tree at `D:/OpenCode/models/ppocrv5/` (pinned by
SHA256 below; re-download from the URLs if missing).

| File | Role | Size | SHA256 |
|---|---|---|---|
| `ch_PP-OCRv5_det_mobile.onnx` | text-line detector (DBNet-style probmap) | 4,819,576 B | `4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae` |
| `en_PP-OCRv5_rec_mobile.onnx` | recognizer, Latin/EN charset (438 CTC classes) | 7,872,351 B | `c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8` |
| `ch_PP-OCRv5_rec_mobile.onnx` | recognizer, CN+EN (18,385 classes) — kept for reference | 16,631,306 B | `5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5` |
| `ppocrv5_en_dict.txt` | en rec dictionary (436 lines) | 1,416 B | `e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6` |
| `ppocrv5_dict.txt` | ch rec dictionary (18,383 lines) | 74,012 B | `d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b` |

Download URLs (ModelScope mirror of RapidOCR v3.10.0):
`https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/{det,rec}/<name>.onnx`
Dictionaries: `https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/<name>.txt`
All three ONNX SHA256s verified against RapidOCR's published `default_models.yaml` pins.

## Model I/O contract (measured, matches what B7 C++ must implement)

- det: input `x` float32 `[N,3,H,W]`, BGR, `(v/255 − mean)/std` with
  mean `[0.485,0.456,0.406]` std `[0.229,0.224,0.225]` (applied on BGR —
  PaddleOCR convention); output `fetch_name_0` probmap `[N,1,H',W']`;
  dims multiple of 32.
- rec: input `x` float32 `[N,3,48,W]`, `(v/255 − 0.5)/0.5`; output
  `fetch_name_0` `[N,T,C]` CTC logits; class 0 = blank, 1..436 = dict lines,
  437 = space. The dict is also embedded in ONNX `metadata_props["character"]`.
- Python reference pipeline: `ocr/bench/ocr_pipeline.py` (B3 harness uses it;
  B7 C++ must reproduce its numbers).

## Selection rationale

`en` rec chosen over `ch` for chip marks: charset is pure ASCII uppercase +
`-./#` (fully covered by the 436-line en dict), 2.1× smaller and faster than
the 18k-class ch head. The ch model is kept only as a reference baseline.
