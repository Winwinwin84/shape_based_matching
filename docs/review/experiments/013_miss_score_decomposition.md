# 013 Why the 7 DS5 misses score 63.3–65.0 (owner question)

Question: DS5 v2 misses 7/150, all scene `19_142_P`, best scores 63.3–65.0
(gate 65). The scenes are *synthetic rotations* of the source images, so in
theory rotation alone should not cost score. Why the drop? Probe:
`docs/review/tools/p13_score_drop.py` (+ inline 0.5°-grid retrain), engine
config = ds5_run's (refine 2 + float points + subpixel corr), all scores probed
at thr 40 so nothing is gated out.

## Findings (all same-session, same DLL)

**1. Rotation itself costs ~0 points — the owner's intuition is correct.**
Same-instance control: `112_46_P` (the template's byte-exact source) scores
**70.6 unrotated** and **70.1–71.8 (med 71.0) across its 30 random rotations**.
Rendering interpolation is not the cause either: at the 7 miss angles,
NEAREST vs LINEAR vs CUBIC differ by ≤1.5 pts with no consistent ordering.

**2. The dominant term is cross-instance variation.** The template is a crop of
`112_46`; every other scene pays an instance penalty that is *rotation-
independent*: unrotated scores are 112_46 70.6, 28_120 73.1, 81_163 71.2,
209_150 69.7, **19_142 68.4**. Edge strength (mean Sobel over the part region)
explains the ranking: 112_46 68.7, 28_120 68.9, 81_163 55.9, 209_150 43.5,
**19_142 42.7** — the two weakest-contrast scenes (19_142, 209_150) have the
two lowest score medians (67.0, 68.3).

**3. The 1° train-grid residual adds ~2–4 pts on the weak instance only.**
Applied angles carry a fractional part (0.05–0.48°) vs the trained 1° grid.
Re-rendering the 7 miss images at the *exact integer* angle (zero residual,
same pipeline otherwise) recovers **+2.6…+4.0 pts on 6/7** for 19_142, but
±1.0 for 112_46 — weak edges make the per-feature match tolerance the binding
constraint. Direct test: retraining at **0.5° step** (720 variants) lifts the 7
misses to 66.5 / 65.0 / 67.8 / 65.0 / 65.7 / 64.6 / 65.7 — **4/7 cross the
gate**; find time roughly doubles (variant count doubles).

**4. There is a mild angular band on 19_142**: scores at ~34–95° run 63.3–66.9
(5 of the 7 misses) vs 68.6–71.6 at ~119–131°. Instance mismatch manifests
differently by rotation; it is a smooth band, not a dead zone.

## Verdict
The misses are not a rotation-search failure and not an interpolation artifact:
they are the tail of a continuous score distribution — instance penalty (~2–4
pts, weakest scene) + grid residual (~2–4 pts on weak edges) landing a few
points under a gate (65) that sits inside that scene's distribution
(63.3–71.6). Operating-point options, in order of cost:
- keep gate 65 / 1° grid: 143/150 (current, 0 FP);
- gate 63: recovers all 7 with correct poses, but erodes margin against the
  known scene-4 polarity confuser — needs a FP re-check on the real scenes;
- 0.5° grid: recovers 4/7 at ~2× find time and 2× model size.

No engine change; nothing shipped. Numbers are same-session only (cross-session
drift ~1.7× applies).
