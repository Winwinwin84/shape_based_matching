# 010 Null-score calibration tool (P4.3) — shipped; separation is dataset-dependent

Hypothesis under test (reviewer P4.3): a per-deployment chance-score
distribution (score the model on a negative scene, store mean + p99) gives a
calibrated threshold that separates chance from truth ("run the model on
negative scenes / shifted background, store mean+p99 chance score and report
a calibrated score next to the raw one").

## Implementation

New pure-query export `shm_measure_null_score(handle, img, class, step_px,
angle_step_deg, &mean, &p99, &max, &poses)`: scores the class model at every
pose of the search lattice (position grid x trained angle variants, greedily
thinned by angle_step_deg) against the same quantized orientation map the
scorer uses (quantize once), with the exact scorer identity
score = (4m+3p)*100/(4t) via the existing count_features_at_pose. Exact
(sorted) p99, deterministic enumeration. No find-path change, no state.
Cost ~0.1 s per 1 MP scene at step 4 (HSSM 1-variant model), ~4 s at step 8
+ angle thinning 10 deg with 361 variants. shm_stress [nullscore] 10 checks
(contract, blank scene = exactly 0, ordering, determinism, angle thinning).

## Measurement 1: HSSM (structured substrate) - hypothesis REFUTED there

Method (`docs/review/tools/p43_null.py`): raw scores (verify OFF) at low thr;
TP = matched to GT within 15 px, confusers = unmatched detections; null =
tool on the scene with all 9 instances inpainted out (radius 60 > half
template diagonal - a too-small mask leaves part remnants and inflated the
first run's null max from ~53 to ~73: masking radius matters, noted).

| scene | TP min | TP med | confuser max | null mean | null p99 | null max |
|---|---|---|---|---|---|---|
| 8_187 | 41.7 | 48.8 | 54.6 | 10.8 | 35.8 | 54.6 |
| 8_188 | 40.4 | 52.9 | 57.1 | 10.9 | 35.8 | 52.5 |
| 8_189 | 32.1 | 42.9 | 55.4 | 10.5 | 35.4 | 53.8 |
| 8_190 | 32.1 | 43.3 | 56.7 | 10.5 | 35.4 | 53.3 |
| 8_191 | 30.4 | 43.8 | 54.2 | 9.8 | 33.8 | 52.9 |
| 8_192 | 30.8 | 44.6 | 49.6 | 9.4 | 32.5 | 52.5 |
| 8_193 | 35.0 | 41.2 | 57.1 | 8.6 | 30.8 | 55.4 |
| 9_132 | 45.8 | 54.6 | 53.3 | 9.7 | 34.6 | 53.3 |
| 9_133 | 36.7 | 51.2 | 51.2 | 9.7 | 33.3 | 52.1 |
| 9_134 | 36.7 | 47.5 | 51.2 | 9.7 | 34.6 | 51.3 |

null max (51-55) EXCEEDS TP min (30-46) on every scene: no raw-score
threshold removes chance without losing true instances. The chance ceiling
is essentially the confuser level (substrate structure, not noise). This is
the D5 thin-margin problem quantified - and it is exactly why the production
HSSM gate runs NCC+shape+radial verification on top of thr 25. The tool did
its job: it proves threshold-only calibration cannot work for this part and
quantifies the ceiling the verify gates must clear.

## Measurement 2: F435 (clean background) - hypothesis CONFIRMED there

`docs/review/tools/p43_null_f435.py`, same method, one instance per scene
masked (radius = half template diagonal + 20):

| scene | TP score | null mean | null p99 | null max | margin |
|---|---|---|---|---|---|
| 112_46 | 70.6 | 14.3 | 30.7 | 50.8 | 19.9 |
| 19_142 | 68.4 | 15.8 | 35.0 | 56.3 | 12.1 |
| 209_150 | 69.7 | 16.4 | 36.7 | 56.4 | 13.3 |
| 28_120 | 73.1 | 15.2 | 32.8 | 52.8 | 20.3 |
| 81_163 | 71.2 | 15.0 | 33.0 | 52.7 | 18.6 |

null max < TP min on all 5 scenes (margin 12-20 points): a calibrated
threshold at null max keeps every true instance and cannot be crossed by
chance. Independent validation of the production thr 60 choice (it sits in
every scene's [null max, TP min] gap).

## Verdict

Shipped as tooling (the reviewer's "give the tooling"): on clean-background
parts it produces a defensible per-deployment threshold with a measured
margin; on structured substrates it proves (with numbers) that the raw score
alone cannot separate and the verification gates carry the load. The
"calibrated score output" half of P4.3 (folding (raw-mean)/(p99-mean) into
shm_find's outputs) is NOT built: the HSSM numbers show a linear recalibration
of the same axis cannot fix the overlap - a second axis (P4.4 clutter) is the
lever, as the reviewer predicted.

Regression: shm_test ALL PASSED; shm_stress **320/320** ([nullscore] +10);
F435 MD5 unchanged; HSSM 90/90 + 0 FP byte-identical. Default path untouched
(pure query).
