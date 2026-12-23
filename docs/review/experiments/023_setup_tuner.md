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

**Addendum 3 (same day): rotated-rectangle crop.** Owner asked to be able to
rotate the crop rectangle. New engine helper
`tuner.save_rotated_crop(wd, img, cx, cy, w, h, angle_deg, source)`:
de-rotates the frame around the rectangle centre by the rectangle's angle
(degrees, counter-clockwise on screen; pixel-index centre at -0.5) so the
drawn rectangle becomes axis-aligned. `template.png` is the crop of the
de-rotated frame (upright template), `source.png` the de-rotated frame (so the
context ROI + 12 px band recipe is unchanged) and `roi.txt` gains
`crop_angle`. At angle ~ 0 it delegates to `save_crop()` byte-identically.

`CropDialog` is now a centre/size/angle rectangle: drag a rectangle, drag
inside to move, 8 handles to resize (opposite edge/corner anchored), round
knob + stick (or Left/Right, Shift snaps 15 deg) to rotate, hover cursors and
handle highlight; drag outside for a new rectangle (a tiny click keeps the
current one). Shading is four vector stipple half-planes — window-aligned
stipples do not double-darken where they overlap, and no image is re-encoded
while dragging. A new crop clears `gt.json` and stale results (GT poses belong
to the previous template). ThumbGrid hit-testing now converts scrolled event
coordinates (`canvasx/canvasy`). The template page shows `crop rotation` when
`roi.txt` has a non-zero `crop_angle`.

Verification (same machine; temporary scripts, not committed):

| check | result |
|---|---|
| unit, synthetic 120x80 crop at +25 / -40 / +90 / +130 deg | recovered template corr vs upright crop 0.9993 / 0.9975 / 1.0000 / 0.9949; angle 0 byte-identical to save_crop |
| end-to-end, 5 F435 positives rotated +28 deg (1485x1485, no negatives), rotated crop from frame 1 | template vs upright template corr 0.9879; quick sweep 8 configs 3.8 s, all 100% recall; safest context s1 d2 gate 72.5 margin 38.1, best context s2 d3 gate 71.5 margin 36.2 |
| verification of all three picks on the rotated set | 5/5 each; best: max dpos 1.23 px, max dangle 1.0 deg, 0 extras; Pattern03 negative max 53.4, 0 above gate 71.5; GT angles 27.0-28.0 deg (expected 28) |
| production path | shm_setup(setup_best.yml) gate 71.5 -> shm_find: 1 detection, score 100.0 |
| GUI smoke (real modal crop) | axis crop reproduces ROI [256,215,287,228] / 287x228; gt.json cleared + badges removed; knob/stick rotate, Shift snap, arrow keys, move, east/ne resize with opposite edge/corner fixed, tiny click keeps rect, new band replaces; rotated result saves crop_angle 35 -> template page shows `crop rotation: +35`; tune regenerates GT, auto-verify 5/5, 0 extras, negative 51.9 / 0 above gate 71.0 |

Timing basis (owner asked why the sweep looked slower than the main table;
same machine, same session, `shm.dll` untouched — mtime unchanged, no C++ in
the commit): the sweep is **find-bound, not train-bound**. create+train for all
8 configs is 0.08 s, 8 configs x 5 finds is 1.94 s, image decode 0.08 s. With
**no negatives** the sweep runs a second find pass per config to measure
in-frame confusers, roughly doubling the wall time: 3.69-4.13 s on the 5-positive
F435 demo workdir vs 2.18-2.20 s on the same images plus one negative. The `ms`
column is the per-image `shm_find` median (thr 0), not the sweep wall time, and
those medians did not move (context s2 d3: 24.9-26.3 ms now vs 29.5 ms in the
main table / 29.2 ms earlier the same day). The 3.8 s above is on enlarged
1485x1485 frames with no negatives, so it is not comparable to the 3.2 s
axis-aligned figure; cross-session drift (~1.7x) applies as always. Cold vs
warm (gt.json regenerated by the reference model after a re-crop) makes no
measurable difference: warm 3.57-4.10 s vs cold 3.46-3.90 s.

**Addendum 4 (same day): the sweep's `ms` column is a worst case, so the picks
are now also timed at their own gate.** Owner noticed the tuner reported ~25 ms
on F435 while the older benchmark notes say ~10 ms. Both were right: the sweep
times at **thr 0** (the gate is not known yet, so every candidate gets
refined), while the historical numbers were measured at production thresholds
(thr 50/60) or the narrow acceptance angle range. Same-session attribution on
F435 (same DLL, context recipe, refine 2 + float + corr, K=16, 5 scenes):

| config | thr 0 | thr 50 | at gate |
|---|---|---|---|
| context step2 d3 (tuner best) | 28.3 ms | 16.4 ms | **9.5 ms** at gate 71 |
| context step1 d2 (tuner safest) | 78.9 ms | 29.3 ms | 16.7 ms at thr 60 |
| acceptance model +-5 deg / step 1 | 10.2 ms | 4.9 ms | — |

So the production cycle time is the at-gate number, and the report now shows
both: `run_tuning` re-times each distinct pick config at its own gate
(one extra train + one find pass per distinct pick, ~0.2 s) into
`time_ms_gate`, `report.csv` carries the column, the CLI pick line reads
`27.2 ms at thr 0, 9.6 ms at gate`, and the GUI table has `ms thr 0` +
`ms @ gate` columns with the cards reading `10.2 ms @ gate (29.3 worst)`.
Measured on the smoke workdir: safest 43.9 -> 8.1 ms, best 29.3 -> 10.2 ms,
fastest (tight) 26.2 -> 14.5 ms.

GUI/crop screenshots reviewed on the smoke and rotated workdirs (axis and
+18 deg rectangles, rotated template page with the de-rotated source frame).

**Addendum 5 (same day): crop-dialog drag was laggy — two fixes, ~30x faster
repaint.** Owner reported resizing the crop rectangle felt very laggy. Two
independent causes, both measured:

1. **Unclipped stipple half-planes.** Tk fills a stippled polygon across the
   item's *bounding box*, and the shade half-planes extended ~3x the canvas, so
   every repaint stippled ~9x the canvas area: **477-500 ms per drag frame**
   (measured; the same frame with no shade at all is 16.4 ms). Fix: each
   half-plane is now Sutherland-Hodgman clipped to the canvas rect before
   `create_polygon` -> **15.7-16.2 ms per frame**, visually identical (the
   clipped-away part was off-screen anyway; screenshot reviewed).
2. **Every mouse-motion event redrew.** A fast mouse delivers hundreds of
   motion events/s, each doing a full redraw. `_motion` now only stores the
   newest position and applies one drag step per ~8 ms frame (coalescing);
   `_release` flushes the newest position first so the final size is exact.
   Measured: 240 synthetic resize events handled at ~12k events/s, final width
   delta exact.

Regression after the fix (temporary script): modal axis crop still reproduces
ROI [256,215,287,228]; rotated crop through the event path (knob rotate +20 deg
with 10 coalesced motions, east-handle resize +25, move +12/-6) lands exactly;
tiny click keeps the rect, new band replaces; tune + auto-verify unchanged
(best gate 68.5, 24.5 ms thr 0 / 10.4 ms at gate). One bug the regression
caught: `_release` queued raw event coords while `_motion` queues PAD-subtracted
source coords — fixed before commit.

**Addendum 6 (same day): "Save config as…" button.** Owner asked to export a
pick under a custom name/location. `tuner.write_setup` gained an optional `out`
path (default behavior byte-identical, CLI re-verified). The GUI results page
has a button on the config-table header row; it saves the **selected** card's
config (the one highlighted by the last verify, default best) via a save
dialog. Because `shm_setup` resolves `template:`/`source:` relative to the
config file's folder, saving outside the workdir copies the referenced pngs
next to the yml (overwrite asks only when the existing file differs), so the
exported folder is self-contained. Verified (temporary script): exported yml
byte-equal to `setup_best.yml`; **`shm_setup` loaded the exported folder from a
different path -> gate 67.5, find 1 det score 97.9**; refused overwrite keeps
the foreign file, accepted overwrite restores ours; saving inside the workdir
copies nothing; the selected card (fastest) is honoured; screenshot reviewed
(first placement clipped at the window edge -> moved to the table header row).
Next candidates: rotated crop in the CLI `--crop` path (OpenCV ROI selector is
axis-aligned), optional angle slider in the dialog, and remembering the last
crop rectangle per workdir.

**Addendum 7 (same day): light/dark theme toggle + standalone exe.** Owner
asked for a small theme toggle and an exe build. Palettes became dicts
(`DARK`/`LIGHT`, applied via `apply_theme()` into the module globals; the few
hardcoded hexes became `FIELD`/`ACCENT_FG`/`ACCENT_HOVER` keys). The topbar
checkbutton switches themes by rebuilding the whole UI (colors are baked into
every widget at creation); workdir, images + GT badges, template, config
table, pick cards, verification table/summary and console log are all
restored after the rebuild; the choice persists in
`%LOCALAPPDATA%\shm_tuner\theme.txt`. Guarded against toggling mid-run.
Verified (temporary script): toggle keeps 5 pos + 1 neg, badges, 98 config
cells, 50 verify cells, summary text and log equal across the switch; a full
tune + auto-verify runs in the light theme (3.1 s); crop dialog renders
correctly light; persistence across restarts checked; screenshots reviewed
(results, images, crop dialog, light).

Exe: `pyinstaller --onefile --windowed --name SHM_Tuner --add-binary
"shm.dll;." tuner_gui.py` -> `dist\SHM_Tuner.exe` (95 MB, not committed;
build/ and the .spec are disposable). `tuner.py` now resolves shm.dll as:
bundled (`sys._MEIPASS`) -> next to the exe -> `SHM_DLL` env -> next to the
script -> repo build folder (dev default unchanged, CLI re-verified).
Verified: exe launched with the F435 workdir, window renders (PrintWindow
capture), workdir + template load, theme toggle and Save button present.

**Addendum 8 (same day): template constraints — angle range + target match
qty.** Owner asked to set constraints on the Template tab (min/max angle,
target match qty) and have them validate the positive and negative images.
Added:

- `constraints.json` in the workdir (`min_angle`, `max_angle`, `target_qty`;
  defaults 0..360 deg, 1), edited in a **CONSTRAINTS · sweep + validation** box
  on the Template page, persisted on edit/Tune, reloaded with the workdir and
  kept across the theme toggle. `tuner.parse_constraints` rejects non-numbers,
  max < min, span > 360 deg and qty outside 1..16; CLI `--min-angle`,
  `--max-angle`, `--qty` override and persist the same file, no flags reuse it.
- `train()`, `run_tuning(..., constraints=)` and `write_setup()` now use
  `angle_start = min_angle`, `angle_extent = max_angle - min_angle` (0 = single
  angle) for the pseudo-GT reference, every grid config and pick re-timing; the
  setup yml carries the same two keys (default 0 / 360, identical lines), so
  `shm_setup` reproduces the restricted model.
- `target_qty`: a positive must have exactly `target_qty` detections at/above
  the gate with one near GT; negatives still require 0. The sweep treats the
  `target_qty` best detections per positive as true (near-GT instance plus the
  highest-scoring detections outside the GT window) so they enter `min_pos`;
  the rest are confusers. With qty = 1 this is exactly the previous rule.
  Verification table/overlays now show `matches n / qty`; PASS = near-GT +
  exact count.
- No-negatives sweep: in-frame confuser scores are collected during the first
  positive find pass instead of a second pass (the duplicate find loop is
  gone).

Verification (same machine/session, F435 copy = 5 pos + 2 neg, DLL untouched;
temporary scripts + screenshots, not committed):

| check | result |
|---|---|
| default (0..360, qty 1) | 8/8 report rows identical in recall / n_found / min_pos / max_confuser / margin / gate to the previous report.csv; setup yml angle lines unchanged (`0` / `360`); best context step2 d3 18.4 ms thr 0, 8.0 ms at gate; full-circle step2 = 180 templates |
| angle -20..20 deg, qty 1 | 21 templates; recall 100% on all 8 rows; best context step2 d3 gate 66.5, margin 55.9, 8.9 ms thr 0 / 5.9 ms at gate; `shm_setup` loaded the exported yml (gate 66.5) and found 5/5 positives in 6-14 ms |
| angle 30..60 deg (part at ~0 deg) | recall 0%, no qualifying config — the constraint is enforced as a validation failure |
| invalid constraints | max < min, qty 0, span > 360 rejected; GUI edit to 50..10 left constraints.json unchanged and set a warn status |
| qty 2 on single-part frames | sweep re-calibrates gate 42.0 (2nd score ~46.4 assumed true); verification at qty 2 / gate 66.5: 1/2 matches, count-mismatch FAIL on 5/5; gate 30: 3-6 above, FAIL; shifted GT: FAIL only on that image |
| qty 2 on doubled frames (two copies of each F435 frame side by side, template cropped from the left copy) | sweep best context gate 68.0, margin 51.3; verification 5/5 PASS with 2/2 matches, negatives 0 above; the GT taken from the right instance still matched (0.00 px) |
| no-negatives sweep | 1.84 s without negatives vs 2.47 s with them on the F435 copy (duplicate find pass removed; previously the no-negative case ran ~2x) |
| GUI smoke | set_workdir loads -20..20 / 1; edit saves + invalidates picks; Tune auto-verifies 5/5 PASS + 2 negatives clean; constraints survive the light/dark toggle; screenshots reviewed (template page dark + light, results table with `matches` column) |
