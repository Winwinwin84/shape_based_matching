# 011 Clutter + contrast as separate outputs (P4.4) — shipped; second axis confirmed

Hypothesis under test (reviewer P4.4 / Q8): unexplained-edge clutter and local
contrast, reported as a SEPARATE per-pose output (never folded into the score),
give a second decision axis that separates confusers from true instances where
the raw score cannot (exp 010 measured that on HSSM the raw score's chance
ceiling sits above the weakest true instance).

## Implementation

New pure-query batch export `shm_measure_clutter(handle, img, class, poses[],
radius_px, &clutter, &contrast, &edge_px, &total)`:

- `clutter = 100·C/F`: F = level-0 model feature count; C = strong scene edge
  pixels (nonzero quantized-orientation byte, same map the scorer uses) inside
  the model footprint dilated by `radius_px` whose orientation bin is not
  within ±1 bin of any model feature within `radius_px` (the scorer's own
  tolerance). Quantizes once per batch, like `shm_get_coverages`.
- `contrast` = p99 of 3x3 Sobel gradient magnitude inside the same footprint.

**Radius: the plan proposed 3 px; measurement moved the default to 10.**
Probe (`docs/review/tools/p44_probe.py`): a perfectly clean synthetic part at
its exact pose reads **251% at r=3** — the gradient ridge around a contour is
wider than the model's feature spacing, so ridge pixels count as "unexplained"
(radius artifact, not scene clutter). The same part reads 1.4% at r=10 (sharp
placement) / 6.7% (subpixel-interpolated). r=10 keeps the population
separation ratio while making the clean-part baseline ~0. r=3 remains
available for the strictest reading.

## Measurement 1: radius sweep (`p44_clutter.py`)

HSSM clutter medians (9 TP poses vs all confuser detections per scene):

| radius | TP med range | confuser med range | ratio |
|---|---|---|---|
| 3  | 1382–2072 | 2547–3652 | ~1.8–2.5x |
| 16 | 588–803   | 1044–1448 | ~1.7–1.9x |

F435 (textured substrate): TP clutter 13069–15760% at r=3 vs masked-background
poses 12548–14240% — OVERLAP; at r=16: TP 4113–6192 vs background 9143–10244 —
clean 2x gap. Another argument for r=10: at r=3 the F435 signal drowns in the
ridge-width floor. Absolute values stay huge on textured scenes because the
part genuinely does not explain the PCB texture — clutter is a RELATIVE
measure, calibrate on your own known-good poses.

Contrast: F435 co(TP) 259–291 (stable); HSSM co(TP) 158–207 vs co(confuser)
120–176 — TP higher in 8/10 scenes: weak but consistent; useful for
per-line threshold adaptation, not validated as a separator.

## Measurement 2: the decisive test (`p44_auc.py`) — CONFIRMED

Per scene, all detections (thr 10, verify OFF) paired (score, clutter@default);
TP = matched to GT within 15 px. AUC = P(confuser ranks above TP) for score,
P(TP clutter above confuser) flipped to the same direction:

| scene | AUC score | AUC clutter | confusers removed: score-only | score AND clutter |
|---|---|---|---|---|
| 8_187 | 0.841 | 0.915 | 47.6% | 71.4% |
| 8_188 | 0.850 | 0.884 | 34.8% | 82.6% |
| 8_189 | 0.621 | 0.869 | 4.5%  | 45.5% |
| 8_190 | 0.700 | 0.923 | 8.7%  | 60.9% |
| 8_191 | 0.675 | 0.889 | 7.1%  | 46.4% |
| 8_192 | 0.765 | 0.833 | 7.7%  | 23.1% |
| 8_193 | 0.735 | 0.868 | 42.9% | 66.7% |
| 9_132 | 0.962 | 0.782 | 69.2% | 80.8% |
| 9_133 | 0.824 | 0.875 | 29.2% | 45.8% |
| 9_134 | 0.727 | 0.889 | 18.2% | 36.4% |
| **TOTAL (90 TP, 236 confusers)** | | | **26.7%** | **55.5%** |

Rule: accept iff `score >= min TP score AND clutter <= max TP clutter` — the
only all-TP-preserving choice given the calibration set; compared against the
score-only rule at the same TP retention. Clutter **doubles** the confuser
removal rate at zero TP cost (26.7% -> 55.5%), and its population AUC (0.78–0.92
flipped) is in the same class as the score's (0.62–0.96) on an axis the score
does not cover. The 90%-retention variant added nothing on this data (the
clutter cap, not the score floor, was binding).

Honest limits: 45% of confusers still survive (those sitting on the same
substrate structure as true instances — the reviewer's grid warning, confirmed:
on grid-like substrates confusers look locally like TPs); the rule's thresholds
are per-deployment calibration values, not constants; the production verify
gates still achieve 0 FP on HSSM and remain the strong option when compute
allows — clutter is the cheap second axis when they do not.

## Cost (`p44_cost.py`, 975x660 scene, machine under other load - upper bounds)

1 pose 6.9 ms, 9 poses 8.0 ms, 32 poses 12.6 ms (median of 5): one quantize
pass dominates (~6 ms), the per-pose scan is ~0.2 ms.

## Verdict

Shipped as tooling exactly as Q8 specified: a separate output, never folded
into the score. The second-axis hypothesis is CONFIRMED with numbers on the
dataset where the score failed. `shm_stress [clutter]` 8 checks (contract,
clean-contour baseline 1.9%, background ~0, distractor raises clutter,
determinism). Note for the stress fixture: the main stress template is a
textured crop - honest clutter there is huge by definition, so the block uses
its own clean contour fixture for absolute bounds.

Regression: shm_test ALL PASSED; shm_stress 330 checks (329 green + the known
soak-jitter flake under external bench load, re-run clean); F435 MD5
unchanged; HSSM 90/90 + 0 FP byte-identical. Default path untouched (pure
query).
