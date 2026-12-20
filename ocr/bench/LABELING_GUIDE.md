# Labeling guide (labelme) — real OCR line boxes

Purpose: per-line ground truth on the real customer images, used for
(a) detector line-recall evaluation, (b) recognizer training strips in the
true pipeline crop domain (`band_crops.py`), (c) per-line OCV ground truth.

## Setup
- Tool: [labelme](https://github.com/ptakoon/labelme) (`pip install labelme`),
  open the folder `D:\OpenCode\Projects\BitmapAI\Image\OCR` and label the
  images **directly inside each product subfolder** (ignore the `Line`
  subfolder copies — the pipeline evaluates the top-level files). Save each
  image's JSON **next to the image** with the same base name (labelme default
  "Auto Save" does this).

## What to draw
- **One rectangle per physical text line** of the chip marking.
  A 3-line marking = 3 boxes, tightly around the ink of each line.
- Do **not** draw: one box around the whole marking block, per-character
  boxes, or boxes around tray/background clutter.
- If a line is unreadable, label it `?` (importer flags it; the line is
  excluded from rec training but still counts for det recall).

## What to type as the label
- The exact printed text of that line, UPPERCASE.
- Distinguish confusables carefully — these are our top misreads:
  `0` vs `O`, `1` vs `I`, `5` vs `S`, `8` vs `B`, `2` vs `Z`.
  When in doubt look at neighboring lines: product codes here are mostly
  digits in numeric lines (`019`, `149`) and letters in alpha lines (`ASI`).
- Allowed characters: `0-9 A-Z . -` anything else gets flagged.

## Done check
Run the importer; it reports coverage and warnings:

    python ocr/bench/labelme_import.py

Target: `labeled=33 missing_json=0`, no overlap/out-of-charset warnings, and
review every `confusables` warning line by line against the image.
