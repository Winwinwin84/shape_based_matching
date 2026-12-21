# TEST_RULES.md — conventions for pattern-matching test datasets

Binding for every shm.dll test dataset under `D:\OpenCode\Projects\BitmapAI\Image\`
(F435, Bitmap_HSSM, Pattern02/03, DS5/DS6/7, future sets) and for every runner
script in `docs/review/tools/`. Written 2026-12-21 after the folder layouts were
found to have drifted (result vs results, CSV inside vs beside the overlay
folder, loose template files). If a runner disagrees with this file, either the
runner or this file gets fixed the same day — never leave them split.

## 1. Folder layout (mandatory)

```
<Dataset>\
    Template\               one or more template images (never loose files)
    result\                 visual output ONLY: coloured overlay .jpg per image
    <scene images>          at the dataset root (F435, HSSM, Pattern02/03)
                            or in images\ (generated sets DS5/DS6/DS7) —
                            never split across both
    results.csv             numeric result, one row per scene image — at the
                            dataset ROOT, never inside result\
    truth.csv | manifest.csv  ground truth at the root (truth.csv for captured
                            scenes, manifest.csv for generated sets)
    README.md               what the set tests, source, GT convention, runner
                            script path, current headline numbers
```

Rationale for the two non-obvious choices:
- `result\` holds **only** viewable overlays — a human opening it must see just
  the pictures to eyeball. The CSV lives at the root so a dataset's numeric
  record is found without opening anything.
- `Template\` is always a folder (even for one template): runners treat template
  discovery uniformly, and Pattern03-style multi-template sets need it anyway.

## 2. Overlay rules (`result\*.jpg`)

- One overlay per scene image, same base name, extension `.jpg`, **quality 90**.
- **3-channel BGR** (`cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)`). Never write PNG
  with an alpha channel: viewers composite alpha-0 overlays as solid black
  (owner-discovered, DS5 v1 incident). `cv2.imread(..., cv2.IMREAD_GRAYSCALE)`
  as a clone call is a bug (code 0 = BGR2BGRA, yields 4-channel BGRA).
- Colour semantics are fixed: **red = detected** pose, **green = expected
  (ground-truth)** pose.
- Rotated template box: 4-px coloured line + 1-px black core (pure thin colour
  reads as black in some viewers; the core keeps it visible everywhere).
- Angle arrow must point along the **true** orientation — never reversed (a
  flipped GT arrow reads as a 180° truth error). Expected box drawn slightly
  larger with a longer arrow so both stay visible when they coincide.
- Label each box with its angle (`det 74.0deg` / `expected`).

## 3. results.csv rules

- One row per scene image; a detection counts as a hit within the dataset's
  position/angle tolerance (state the tolerances in the README).
- Must carry the ground-truth columns AND the detection columns AND the verdict
  columns (`hit`, `fp`, `pos_err_px`, `ang_err_deg`, `time_ms`).
- **Every number names its recipe** (round-2 rule): the CSV must include
  `train_recipe` (e.g. `context+mask(roi12)`, `tight`, `guard6`) and
  `min_score`. A score without a recipe is not a valid result.
- Misses must be reproducible: the runner prints them to stdout and they are
  traceable to a CSV row.

## 4. Training recipe rules (from note 014, binding for calibration)

- Before calibrating any gate on a dataset, run the **self-match audit**: a
  byte-exact source must score ~100 at its own pose. If it doesn't, fix the
  training (context+mask via `shm_add_template_roi`, or guard mask), never the
  gate.
- If the template is a crop of a scene inside the dataset, record the **exact
  crop rectangle** in the README (e.g. `Template_F435.png == 112_46_P.png
  [215:443, 256:543]`) — this enables both the audit and context re-training.
- Default-path acceptance runs (F435 MD5 gate, HSSM byte-identity) keep using
  the tight recipe; recipe experiments live in clearly-named runner versions
  (e.g. `ds5_run_v3.py`) and say so in their docstring.

## 5. Runner script rules

- One runner per dataset version, in `docs/review/tools/`, writing exactly to
  the paths above (no ad-hoc output folders).
- The runner re-asserts its ground truth where cheap (manifest angle convention
  check, template byte-exactness check) before trusting a run.
- Re-running a runner must fully regenerate `result\` + `results.csv` (stale
  overlays from a previous recipe are a reporting bug).

## 6. Compliance status (2026-12-21)

| dataset | Template\ | result\ | results.csv at root | notes |
|---|---|---|---|---|
| F435 | ✓ | ✓ | ✓ (bench_results.csv) | truth.csv at root ✓ |
| Bitmap_HSSM | ✓ | ✓ | — (eval logs external) | |
| Pattern02 | ✓ | ✓ | — | |
| Pattern03 | ✓ | ✓ | — (vdm.csv at root) | |
| DS5 | ✓ | ✓ (renamed from `results`) | ✓ (moved out of overlay folder) | README updated |
| DS6 | ✓ (template moved into folder) | ✓ (created) | ✓ | |
| DS7 | ✓ (template moved into folder) | ✓ (created) | — (no runner yet) | |
