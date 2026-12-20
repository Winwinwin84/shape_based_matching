# 008 Residual refine-2 bias decomposed (P3.4) — DIAGNOSTIC, no code change

Note 007 left a claim: "the rotated-variant crop bbox comes from int-rounded
features -> ALL refine modes inherit ~0.5 px per-angle anchor bias (P3.4
candidate)". This note decomposes that residual and RETIRES the bbox theory
before any code was written against it.

## Derivation: the crop bbox cancels

Reported pose P = match.x - R*(tl - anchor). The engine's alignment places
the rounded feature set {p_i + eps_i} on the scene, giving
match.x = P_true - R*mean(eps) + R*(tl - anchor); the SAME tl appears in both
terms and cancels. The per-angle seed bias is -R*mean(eps) - the MEAN
rounding error of the rotated feature set - not the bbox. The float-points
ICP (exp 006) already fits the un-rounded p_i, so it removes this bias from
the ICP result by construction. No anchor bookkeeping is needed; P3.4 as
scoped was a phantom.

## Measurement (DS6, refine 2 + float points, `docs/review/tools/p34_diag.py`)

Split by ICP acceptance (refine-2 pose moved vs the refine-1 seed):

| subset | n | pos med | per-angle \|bias\| med |
|---|---|---|---|
| ICP accepted | 263/288 (91.3%) | 0.645 px | 0.649 px |
| ICP rejected (fallback to seed) | 25 (8.7%) | 1.757 px | 1.757 px |

- The rejected subset IS the p95/max tail (incl. the 3.46 px outlier from
  note 006): fallback to the biased seed.
- The accepted subset keeps a 0.65 px per-angle systematic bias. Rotating the
  per-angle bias vectors back into the template frame does NOT cluster them
  (mean ~(0,0), spread 0.65 in both frames): it is neither a feature-rounding
  leak (would cluster in template frame) nor a scene-frame shift (would
  cluster in scene frame). It is the ICP correspondence itself: per-angle
  pixel-selection pattern (5x5 window, first-pixel-wins, gradient-direction
  gate) acting on the resampled DS6 renderings. Root-causing further needs
  ICP-internal instrumentation (which pixel wins, per-point residuals) -
  deferred, the effect is 0.65 px systematic on an exact-GT synthetic set.

## Knob grid (`docs/review/tools/p34b_grid.py`) - the tail is not knob-fixable

refine 2 + float points, acceptance vs seed estimator x max_deformation:

| estimator | max_deformation | accepted | med | p95 | max |
|---|---|---|---|---|---|
| parabola | 3.0 (default) | 263/288 | 0.655 | 1.284 | 3.460 |
| parabola | 5.0 / 8.0 | **0/288** | 1.476 | 2.776 | 3.672 |
| centroid | 3.0 | 262/288 | 0.655 | 1.184 | 3.324 |
| centroid | 5.0 / 8.0 | 0/288 | 1.412 | 2.663 | 3.324 |

Raising max_deformation above 3 makes the ICP reject EVERY pose on this part
(dense parallel edges win the widened correspondence test - the manual's
warning, now measured dramatically: it is not a degradation but a total
fallback). The centroid seed does not change acceptance (262 vs 263). So the
rejection tail cannot be shrunk with existing knobs; it needs either smarter
rejection (multi-start?) or better correspondences - both beyond a micro-fix.

## Verdict

P3.4 (float-aware anchor) is RETIRED: the bbox cancels in the pose math and
the feature-rounding bias it was meant to fix is already removed by the
float-points ICP. The true residual budget of refine-2 + float points on
exact GT is: 0.65 px per-angle ICP-correspondence systematic (91% of cases,
root cause instrumented elsewhere) + 8.7% rejection fallback at ~1.8 px.
Both need ICP-internal work (correspondence scoring / rejection policy),
tracked as P3.5 candidates, not built here. No engine change this note.
