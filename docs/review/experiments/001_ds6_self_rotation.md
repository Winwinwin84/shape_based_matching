# 001 DS6 self-rotation set (reviewer P0.1)

> **Addendum (2026-12-21): DS5 withdrawn.** The DS5 baseline cited below is
> void: the dataset's images were generated from the wrong source folder (not
> as intended, owner's decision), and DS5 with its results has been deleted.
> The DS6 numbers in this note stand on their own — DS6 is built directly from
> the template's own source scene with exact GT — and the surviving conclusion
> is the absolute one: engine final error on exact GT is **0.72 px / 0.037°**,
> i.e. refine 2 absorbs the grid/seed error. The comparative claim against DS5
> ("instance variation dominates DS5") is no longer supported by data and
> should not be cited.

Hypothesis (from D4/P0.1): DS5's med 1.44 px / 0.71° mixes engine error,
grid/seed error and instance variation. If a self-rotation set (template's own
source scene, exact GT) shows final error << DS5, then DS5 is dominated by
instance variation, not the engine.

Change: none to the engine. New dataset `DS6` (local, like DS5): 288 images =
72 angles (0..355 step 5°) × 4 sub-pixel translation phases (0, 0.5 px),
scene `112_46_P.png` (the template's byte-exact source), truth = exact affine
of the truth pose through the same warp matrix. Scripts:
`docs/review/tools/ds6_make.py`, `ds6_run.py`.

Baseline: DS5 (instance variation present): med pos 1.44 px, med ang 0.71°.

After (same DLL commit `e3731ea`, same machine, 288 images per pass,
trained 0–360°/1°, config 2, thr 60):

| refine | pos med | pos p95 | pos max | ang med | ang max | misses |
|---|---|---|---|---|---|---|
| 0 (integer lattice) | 2.37 px | 4.61 | 5.79 | 0.000° | 2.0° | 0 |
| 1 (sub-pixel parabola) | 1.48 px | 2.78 | 3.67 | 0.000° | 2.0° | 0 |
| 2 (sub-pixel + ICP) | **0.72 px** | 2.33 | 3.46 | **0.037°** | 2.0° | 0 |

Side observations:
- **Pixel-locking check (reviewer 3.3): no pixel-lock bias.** refine-0
  frac(det_x) is a single spike at .5 (the integer+0.5 anchor convention, as
  expected); refine-1 frac histogram is flat (21–42 per decile) → the parabola
  on the spread response does NOT pixel-lock. Priority of P3.3 drops.
- **No fractional-phase bias**: all four sub-pixel phases land at 0.69–0.74 px
  median (refine 2).
- **No angular dead zone**: worst 15°-bucket median 1.12 px / 0.14°.
- A few candidates (ang err exactly 2.0° at refine 2) land on a neighbour
  variant and ICP does not pull them back — the bounded ICP angle correction
  cannot cross the variant gap. Rare (max, not median), but note for P3.
- Same-instance rotated scores are only 69–73: the score ceiling is
  structural (4/3/0 credit + rotation interpolation), not an instance effect —
  relevant context for B3/Q4 calibration.

Verdict: **confirmed**. DS6 final 0.72 px / 0.037° vs DS5 1.44 px / 0.71° —
instance variation dominates DS5's error (2× position, ~19× angle). The
engine's own full-circle accuracy is ~0.7 px / <0.05° median.

Next: P0.2 (per-phase candidate counters + duplicates-per-pose histogram to
test D1), P0.3 (recall-vs-K logger, gate-call counter). DS6 is the accuracy
testbed for P3.1 (float model points): the refine-0 seed error (2.37 px) and
the 2.0° outlier class are what P3.1 should improve.
