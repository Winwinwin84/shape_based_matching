# 006 ICP float model points (P3.1) — shipped opt-in, tail error collapses

Hypothesis (reviewer D4/P3.1, [code]): `addTemplate_rotate` rounds every
rotated feature position to an integer pixel (`int(p_rot.x + 0.5f)`), so the
ICP (refine mode 2) fits a model with up to ~0.5 px per-point rounding noise
whose pattern depends on the variant angle -> pose-dependent position bias.
Storing the pre-rounding float points and fitting those should flatten the
pose-dependent error on exact ground truth (DS6).

Because refine-2 output moves, this CANNOT be default (F435 runs refine 2) —
shipped as an opt-in lever:

- `Template::feats_f`: exact float level-0 points, built only for rotated
  variants (zero-angle extraction is already integer -> int points ARE exact);
  shifted with the crop like the int features; serialized in the model file
  (`features_f` node; absent in old files -> fallback).
- `IcpParams::use_float_points` selects them in `icpSe2Refine` when present;
  otherwise the int path runs unchanged.
- `shm_set_icp_float_points(handle, enable)` — per-instance, default 0 =
  bit-identical, not stored in the model file.
- Coarse search, scoring, candidate flow: untouched (feats_f is never read
  there), so no performance effect by construction.

## Default path: bit-identical (CONFIRMED)

With the code built and the flag off: shm_test ALL PASSED; shm_stress 287/287
(21 new `[icpfloat]` checks: arg contract, both flag states refine within
2 px of GT on fractional-angle composites, flag-on repeats bit-identical,
zero-angle model unaffected (fallback), float points survive save/load);
F435 acceptance MD5 `3697BD259FD93424E5908782F1C9F0F8` unchanged; HSSM 90/90
+ 0 FP byte-identical (p50 stripped).

## Accuracy A/B on DS6 (288 self-rotations, exact GT, refine 2, same trained
model, flag off then on — `docs/review/tools/p31_ds6.py`)

| metric | int points (legacy) | float points | delta |
|---|---|---|---|
| pos err median | 0.716 px | 0.655 px | -8.5% |
| pos err p95 | 2.334 px | **1.284 px** | **-45%** |
| pos err max | 3.460 px | 3.460 px | 0 |
| ang err median | 0.0371° | 0.0380° | ~0 |
| ang err p95 | 1.0000° | **0.1472°** | **-85%** |

Per-45° systematic bias (mean signed error vector): legacy |b| ranges
0.42-1.01 px with a clear angular pattern; float points 0.52-0.85 px —
reduced but not zero: the residual bias comes from the parabolic seed on the
response lattice, not the model points (consistent with P0.1: refine-1
carries most of the median error). Per-angle |bias| over the 72 distinct
angles: median 0.750 -> 0.664 px; float is better on 54/72 angles.

## Verdict

**Confirmed, shipped opt-in.** The headline is the tail, not the median: the
poses where int rounding was worst improve most (p95 -45% pos, -85% ang),
which is exactly the reviewer's predicted sawtooth flattening. Kernels that
care about worst-case pose should enable it; nothing changes unless asked.

Side note: the max pos error (3.46 px) is identical in both runs, so it is
NOT model-point rounding - some other stage (seed, correspondence) dominates
that pose; root-causing it is P3.3 territory, not claimed here.

Next: P3.3 (non-spread fine pass instead of parabola on spread response)
targets the remaining seed bias and the 3.46 px outlier; P3.2 similarity-ICP
for scale after that.
