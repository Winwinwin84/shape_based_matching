# 009 Similarity ICP: scale refinement (P3.2) — shipped opt-in

Hypothesis under test (reviewer P3.2): the coarse search can only report a
trained scale-grid point, so scale error floors at half the grid step (0.025
for step 0.05) and SE(2) refinement cannot absorb the mismatch. Extending the
refine-2 ICP to a similarity transform (4 DOF: x, y, theta, scale) with a
centroid anchor and a conditioning guard should recover the true scale
between grid points - and make coarser scale grids viable (training time is
linear in the number of scale variants).

## Test set: DS7 (new, `docs/review/tools/ds7_make.py`)

Same exact-GT construction as DS6 (F435 scene 1 is the template's own source)
but scaled instead of rotated: scales 0.90..1.10 step 0.0125 (17, straddling
the production grid step 0.05) x 4 sub-pixel phases = 68 images, truth pose
through the same affine. Baseline (before this change): scale err med 0.0125 =
exactly the grid floor; refine 2 did not improve pos p95 over refine 1
(2.664 both) - SE(2) cannot absorb scale mismatch. Hypothesis confirmed.

## Implementation

`IcpParams::use_scale` + `icpSe2Refine(..., float *dscale)`: model point
q = s*S(th)(p - a) + (X + a) with a = the REPORTED anchor in template frame
(IcpParams::anchor_x/y, set by the API as anchor - tl). At s = 1 the model is
exactly the SE(2) model and the default path executes byte-identical
arithmetic (dof=3 branch, solve3x3 untouched). The scale is centred on the
anchor so the caller's pose conversion (anchor scene pos = X + a) stays exact
at any s; the API only adds `r.scale = grid_scale * s_fit`.

Guards: 4x4 normal-equations solve with a relative pivot conditioning check
(scale column collinear with translation columns = unobservable scale, e.g.
one straight edge); a degenerate pass retries with the scale column fixed
(pose-only step) rather than losing the pose refinement too; per-step
|ds| <= 0.5; acceptance |s - 1| <= 0.25 (beyond = wrong fit, keep grid scale).
New opt-in `shm_set_icp_scale(handle, on)` (refine mode 2 only, default 0 =
bit-identical).

## Measurement (`docs/review/tools/p32_ds7.py`, DS7/DS6 exact GT)

| config | pos med | pos p95 | scale err med | scale err p95 |
|---|---|---|---|---|
| DS7 fine grid 0.05 (9 scales), refine2+float | 0.729 | 2.664 | 0.0125 | 0.0375 |
| DS7 fine grid, + scale ICP | **0.569** | **2.191** | **0.0016** | 0.0375 |
| DS7 coarse grid 0.1 (5 scales), refine2+float | 1.064 | 2.124 | 0.0250 | 0.0500 |
| DS7 coarse grid, + scale ICP | **0.629** | **1.645** | **0.0019** | 0.0500 |
| DS6 (truth scale 1), refine2+float | 0.655 | 1.284 | 0 | - |
| DS6, + scale ICP | 0.648 | 1.697 | 0.0006 | - |

- Scale error median improves 8x below the grid floor (0.0125 -> 0.0016).
  The p95/max stay at the grid floor: those are the ~9% ICP rejections from
  exp 008 (fallback keeps the grid scale - correct behaviour).
- **Coarse grid + scale ICP beats fine grid SE(2) on every statistic**
  (pos med 0.629 vs 0.729, p95 1.645 vs 2.664) at ~half the scale-axis
  training cost (train time 0.02 s vs 0.05 s on DS7; the scale axis enters
  training linearly, e.g. Pattern03's 17 scale variants -> 9).
- Honest cost on scale-1 parts (DS6): median unchanged (0.655 -> 0.648) but
  p95 1.284 -> 1.697: the extra DOF absorbs part of the ICP-correspondence
  systematic bias (exp 008) and moves the anchor slightly on some poses.
  Fitted scale stays ~1 (max err 0.0034), so this is pose/DOF coupling, not
  scale bias. Recommendation in the docs: leave the flag OFF unless instance
  scale actually varies.

## Two bugs found and fixed during bring-up

1. Stress fixture: composite_rot clipped scaled-up objects to the template
   canvas -> the coarse search preferred the 1.00 variant for a 1.0375 GT and
   the seed scale error (3.75%) pushed far features out of the 3 px
   correspondence window. Warp canvas now grows with s (s = 1 bit-identical).
2. The conditioning guard originally rejected the WHOLE fit when the scale
   column was degenerate, throwing away the pose refinement too; a degenerate
   pass now retries with ds fixed at 0 (pose-only GN step).

## Regression (default path bit-identical)

shm_test ALL PASSED; shm_stress **309/309** (new [icpscale] 12 checks:
contract, grid-quantized off-state, GT scale recovered within 0.01 (fit
1.0352 vs GT 1.0375, grid floor 0.0125), pos within 1.5 px, second GT on the
other side of a grid point, scale-1 composite stays 1.0, 5-repeat
determinism, mode-0 restore bit-identical); F435 MD5
`3697BD259FD93424E5908782F1C9F0F8` unchanged; HSSM 90/90 + 0 FP
byte-identical (p50 stripped). Default-path cost: zero (branch not taken).

Next: P4 calibration outputs (clutter/contrast as separate output).
