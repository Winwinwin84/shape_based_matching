# 023 Setup-time tuner + `shm_setup` — config suggestion from labeled example images

Owner request: at machine setup, capture ~20 example images, group them
(positives with the part; optionally negatives without), crop the template, and
get a suggested config — best / fastest / safest — plus a saved template+config
file the DLL can load in one call. (Not a decision tree: a labeled parameter
sweep with threshold calibration from the score separation — the same procedure
notes 015/017 did by hand.)

## Implementation

1. **New export `shm_setup(handle, config_path, &out_min_score)`** — one-call
   station bring-up from a YAML setup file: pre-train settings (pyramid depth,
   auto_contrast, feature sensitivity) → train (tight `template:` or context
   `source:` + `roi:` + `context_pad:`) → post-train settings (refine family,
   candidate caps, occlusion, polarity) → returns the calibrated `min_score`.
   Every step runs through the existing exported functions, so their validation
   and error strings apply unchanged. Relative image paths resolve against the
   config file's folder. Format documented in `shm_api.h`.
2. **`docs/review/tools/tuner.py`** — the setup tool. Workdir layout:
   `images\pos\` (+ optional `images\neg\`), `--crop` opens an interactive ROI
   selector on the first positive and saves `template.png` + `source.png` +
   `roi.txt` (so the context recipe can be evaluated). A reference model
   establishes each positive's pose (pseudo-GT → editable `gt.json`). Grid
   (quick): recipe {context, tight} × angle_step {1,2} × pyramid_depth {2,3},
   refine 2 + float ICP + corr fixed. Per config, on the SAME images:
   recall (within 15 px / 10° of GT), `min_pos` (lowest true-instance score),
   `max_confuser` (best score in negatives; without negatives, best in-frame
   score outside the GT window — FP risk then flagged unmeasured),
   margin = min_pos − max_confuser, suggested gate = midpoint (note-017 rule),
   median find ms (thr 0, worst case). Suggestions among configs with
   recall = 100% and margin ≥ 3: **safest** = max margin, **fastest** = min
   time, **best** = max margin within 1.25× the fastest time. Writes
   `setup_safest/fastest/best.yml` + `report.csv`.

## Two engineering findings

- The OpenCV bundled YAML parser **requires the `%YAML:1.0` directive** —
  `FileStorage` open throws on plain hand-written YAML (Python cv2 is lenient,
  which is why the probe misled at first). `shm_setup` therefore reads the file
  into memory and prepends the directive when missing; `shm_save`-written files
  pass through untouched.
- `shm_set_subpixel(h, 0)` **resets refine to 0** (it is an alias). Replaying
  both setters from a config would silently destroy `refine: 2`. `shm_setup`
  resolves the alias pair: explicit `refine` wins; `subpixel: 1` alone means
  refine 1. Regression-tested in stress `[setup]`.

## Numbers — F435 workdir (5 positives, no negatives → in-frame confusers)

Same session; cross-session drift caveat applies. Reference GT matched 5/5.

| config | recall | min_pos | confuser | margin | gate | ms |
|---|---|---|---|---|---|---|
| context step1 d2 | 100% | 90.4 | 66.3 | 24.1 | 78.5 | 93.0 |
| context step1 d3 | 100% | 90.4 | 66.3 | 24.1 | 78.5 | 48.7 |
| context step2 d2 | 100% | 90.4 | 66.3 | 24.1 | 78.5 | 57.4 |
| context step2 d3 | 100% | 90.4 | 66.3 | 24.1 | 78.5 | 29.5 |
| tight step1 d2 | 100% | 68.4 | 62.5 | 5.9 | 65.5 | 86.3 |
| tight step1 d3 | 100% | 68.4 | 62.5 | 5.9 | 65.5 | 41.9 |
| tight step2 d2 | 100% | 68.4 | 62.5 | 5.9 | 65.5 | 48.1 |
| tight step2 d3 | 100% | 68.4 | 62.5 | 5.9 | 65.5 | 30.8 |

safest = context step1 d2 (gate 78.5); fastest = best = context step2 d3
(same margin at 29.5 ms — step 2 + depth 3 is free on this part).

Independent confirmation of two prior notes: the tight-crop `min_pos` of 68.4
is the F1 border-ceiling artifact (note 014, ~70 ceiling) rediscovered by a
tool that never saw the note; the suggested gate 78.5 sits inside the manually
calibrated clean band 70–85 (note 017, gate 75).

Production-path probe: `shm_create → shm_setup(setup_best.yml) → shm_find` at
the returned gate 78.5 → exactly 1 match per image on all 5 scenes, top-pose
distance to truth 0.02–1.45 px, scores 90.4–100.

## Gates after the change

- `shm_test`: ALL PASSED. `shm_stress`: **396/396** (new `[setup]` block, 19
  checks: arg/error paths, tight + context training, bit-identical to the
  manual setter sequence, refine-alias regression, error propagation).
- F435 MD5 `3697BD259FD93424E5908782F1C9F0F8` unchanged; HSSM byte-identical to
  `fast_final.txt`; DS5 v3 150/150, 0 FP, identical score/pose-error stats.

## Verdict

Shipped. The sweep reproduces hand-calibrated numbers within noise and exposes
the tight-crop ceiling automatically. Next candidates: add auto_contrast and
feature_sensitivity to the grid (low-contrast parts), `--grid full` on the
reflective sets, and a LabVIEW front panel wrapping the same flow (owner-side).

**Addendum (same day):** owner asked for a UI — added `tuner_gui.py`, a tkinter
front end for the same engine (tuner.py refactored to expose `run_tuning()`;
CLI output unchanged, re-verified on the F435 workdir). Workflow: add images,
drag thumbnails between All/Positives/Negatives (right-click menu as fallback),
double-click to preview + rubber-band crop, Tune runs the sweep in a worker
thread with the report streamed to a log pane and the config table showing the
three picks highlighted; grouping syncs to `images\pos|neg` so the workdir
stays CLI-compatible. End-to-end smoke (construct, move, crop, threaded tune,
tree + setup files) passed.

**Addendum 2 (same day): GUI rebuilt from scratch.** The first front end was
discarded and `tuner_gui.py` rewritten around a 3-step sidebar workflow
(Images -> Template -> Tune & verify) on a dark ttk theme:

- **Images** — three thumbnail columns (All / Positives / Negatives). Each
  thumbnail carries a GT crosshair + `GT <score>` badge once `gt.json` exists.
  Drag-and-drop between columns (the ghost appears only after a 6 px move, so
  a plain click does not), right-click menu as fallback, hover frame and
  `Del` removes the hovered image. Groups sync to `images\pos|neg` before
  each run.
- **Template** — the source frame with everything outside the context band
  dimmed, the ROI in green and the 12 px context band actually trained into
  the model in orange, plus template preview and ROI/pad/recipe info.
  Double-click an image (or use Crop template...) for a rubber-band crop
  dialog that dims the surroundings live and reads out the crop size in
  source pixels; saved through the same `tuner.save_crop()` (template +
  source + roi).
- **Tune & verify** — sweep in a worker thread with progress bar and report
  streamed to a collapsible console; SAFEST / FASTEST / BEST cards show gate,
  margin, time and config; the grid table adds margin bars and pick tags.
  Clicking a card (the best pick is verified automatically when the sweep
  finishes) re-trains that config and scores every example image at its
  gate: score, dpos/dangle vs GT, extra detections, and negatives with scores
  above the gate, plus an overlay viewer (GT box green with orientation
  arrow, matches above gate orange, negative hits red) with prev/next.

Engine touch: `tuner.find()` gained an optional `min_score` argument (default
0.0, existing callers unchanged) so verification can gate; `tuner.py` CLI
output re-verified identical on the F435 workdir. State guards: workdir
switch, crop and tune are refused while a worker runs and stale verification
results are dropped by token. Headless smoke (construct -> load workdir with
GT badges -> move round-trip -> real modal crop dialog -> threaded tune ->
auto-verify 5/5 pos + 1 neg -> verify another pick -> overlay viewer ->
empty-workdir reset -> reload -> Del) passed; every page and dialog was
reviewed visually on the F435 demo workdir (with a Pattern03 frame as a
negative: max 51.9, 0 above gate 71.0).
