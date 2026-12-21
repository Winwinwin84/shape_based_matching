# 022 Skew tolerance — quantified with synthetic exact-GT shear (DS8)

Hypothesis (owner question): the engine matches rotation + uniform scale only,
so skew must degrade detection; the question is *how much shear is tolerable
before the production gate (75, context recipe, note 017) rejects the part,
and how the pose error behaves on the way*. No real skewed samples exist, so
skew is synthesized with exact truth (DS6 method): the template's byte-exact
source scene warped by a known affine `L = R(rot) * Shear(s)` about the part
centre. Truth: position = the warp's fixed point; angle = polar-decomposition
rotation of L (best rigid approximation — for pure shear s exactly s/2);
scale = 1. Dataset DS8 (23 images): pure shear {0,2,4,6,8,10,15,20,30}° both
signs + rotation interaction {30×8, 45×15, 60×10, 120×20}.

Config: production — context recipe (roi pad 12), 0..360 step 1, refine 2 +
float ICP + corr, K16; two passes (thr 0 = score curve, thr 75 = gate).
Sanity: zero-skew warp scores 100.0 at the exact pose.

## Score / pose vs shear (pure shear, both signs; ± = sign spread)

| shear | score @GT | gate 75 | pos err px | ang err deg |
|---|---|---|---|---|
| 0° | 100.0 | hit | 1.1 | 0.00 |
| ±2° | 99.6–99.8 | hit | 0.6–1.3 | ≤0.36 |
| ±4° | 97.4–98.7 | hit | 1.6–2.5 | ≤0.95 |
| ±6° | 89.4–91.7 | hit | 1.3–5.0 | ≤1.77 |
| ±8° | 82.6–84.4 | hit | 1.3–2.8 | ≤0.98 |
| ±10° | 77.8–79.6 | hit | **10.2–12.0** | ≤4.19 |
| ±15° | 71.9 | **miss** | (found at thr 0 but ≤GT-15px only at +15) | — |
| ±20° | 65.7–66.7 | miss | part found at thr 0, best match drifts off GT | — |
| ±30° | 58.9–60.2 | miss | — | — |

Rotation interaction (rot × shear): 30°×8 → 85.0/86.3 hit; 60°×10 → 82.8 hit
(pos 9.5 px); 45°×15 → 71–72 miss; 120°×20 → 67.4 miss. **Rotation adds no
extra penalty** — a combo scores like its shear alone (30+8 ≈ pure 8).

## Behaviour

- Score decays smoothly and near-symmetrically with shear: ~0.6 pt/deg up to
  4°, accelerating to ~2 pt/deg by 10°: 100 → 90 at ~6° → 80 at ~9.5° → 72 at
  15° → 60 at 30°.
- **Gate crossing: ~11–12° of shear** (79.6 at 10° vs 71.9 at 15°). Below the
  gate from 15° on.
- Position error is the first real casualty: ≤3 px through 8°, then 10–12 px
  at 10° (tolerance is 15 px) — the matcher locks onto the best rigid
  approximation but the centre is biased by the shear.
- Angle tracks the polar-rotation GT well (≤4.2° worst hit) — the engine
  correctly reports the rotational component of the affine.
- Scale output stays exactly 1.000 — no false scale compensation.
- **0 FP at every level** — skew never causes confuser floods; the part simply
  scores lower. At 15–20° the part is still *found* at thr 0 (71.9/66) but
  that band overlaps the confuser ceiling (66.3, note 015) — not usable.
- Consistent with the known real-world case: Pattern03 scene 2 (affine drift)
  misses at the operating point — its drift is in the ≥15° equivalent class.

## Verdict

Quantified answer to "how well or how bad": **up to ~8° of skew the engine
barely notices (score ≥82, pos ≤3 px); 10° is the practical edge (gate margin
3–5 pts, pos err ~10 px); ≥15° the part falls below the gate and is rejected.**
Degradation is a function of shear magnitude only — direction and part rotation
do not matter, and there is no confuser side effect. If real skewed parts
appear in production, the options are mechanical (fix the camera angle) or a
true affine model (P5, deferred — this note gives the cost/benefit: it only
pays above ~10° skew).

Dataset: `BitmapAI\Image\DS8` (README documents the GT convention).
Scripts: `ds8_make.py`, `ds8_run.py`. Overlays in `DS8\result\`.

Addendum (owner catch, same day): the first overlay pass drew the green
expected arrow along the ROI x-edge; OpenCV 5 boxPoints orders the red
RotatedRect so its arrow edge (d1-d0) is the HEIGHT direction - the engine's
angle-0 reference is the crop's -y. Green now draws along the transformed
-y edge (c3->c0), matching the red box's physical direction. Numbers
unaffected (truth_angle was engine-verified: zero-skew 0.0 vs 0.0, hits
<=4.2 deg); overlays regenerated.
