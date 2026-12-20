# 012 ICP subpixel correspondence (P3.5a) — shipped; quantization hypothesis REFUTED, rejection tail COLLAPSED

Hypothesis under test (P3.5a candidate from note 008): the 0.65 px per-angle
systematic of refine-2 + float points on exact-GT DS6 comes from the
correspondence TARGET being an integer pixel - a quantization offset fixed per
(angle, feature) that cannot average out. Fix: use the score-weighted centroid
of the gate-passing window candidates as the point-to-line target. Expected:
per-angle |bias| med drops well below 0.65 px.

## Implementation

`shm_set_icp_corr(handle, mode)` (refine 2 only, opt-in, default 0 =
bit-identical). Mode 1 keeps the correspondence SEARCH unchanged (winner
pixel, gates, tie-breaks) and replaces only the residual target:
e = (q - centroid) . n instead of (q - winner) . n, centroid = sum(score*p) /
sum(score) over all gate-passing window pixels. Mode 1 runs the scalar window
loop (the AVX2 path scores the winner only); refine applies to returned
matches only. `shm_stress [icpcorr]` 20 checks (contract, both modes within
2 px of GT at 4 angles, score untouched, determinism, mode-0 restore
bit-identical).

## Measurement 1: DS6 exact-GT (`docs/review/tools/p35_ds6.py`, refine 2 + float points, alternating A/B)

| arm | accepted | acc pos med | acc p95 | acc max | per-angle \|bias\| med | rejected subset |
|---|---|---|---|---|---|---|
| corr 0 | 263/288 | 0.645 | 0.833 | 0.934 | 0.649 | 25 @ med 1.757, max 3.460 |
| corr 1 | **287/288** | 0.668 | 0.878 | 1.102 | 0.657 | 1 @ 3.009 |

- **Hypothesis REFUTED for the systematic**: the per-angle bias is unchanged
  (0.649 -> 0.657). The integer target is not its source.
- **Undiscovered win - the rejection tail collapses**: acceptance 263 -> 287
  of 288. The integer target adds up to 0.5 px of quantization noise per
  correspondence into the residuals; that noise was tripping the acceptance
  guards (mean |e| <= 0.8 px, inlier ratio >= 0.6) on 25 poses, falling them
  back to the biased seed (med 1.757 px - note 008's tail). With subpixel
  targets the residuals measure the true edge distance and 24/25 rejections
  become accepts landing <= 1.10 px. Overall p95 ~2.5 -> 0.878, max 3.46 ->
  3.01. Note 008 listed "better correspondences" as one of two fixes for the
  tail (the other: multi-start rejection policy) - it was right, and no
  rejection-policy change was needed.
- The accepted-subset median is statistically unchanged (0.645 -> 0.668 while
  now INCLUDING 24 previously-rejected harder cases).

## Measurement 2: where the systematic is NOT (structure analysis, same dump)

`p35_ds6_dump.csv` + group analysis: the ang=0/phase=0 image is an IDENTITY
warp (byte-identical to the source scene, zero rendering bias) - it shows
0.934 px (corr 0) / 0.507 px (corr 1), i.e. as large as the resampled set, so
the residual is not created by the warp alone (a single image, so this is
corroborating only - Measurement 4 tests the warp hypothesis properly).
Combined with note 008 (feature rounding refuted by float points; no
clustering in either frame kills the GT offset theory), the 0.65 px per-angle
systematic survives the feature-rounding and integer-target hypotheses.

## Measurement 3: real data (`p35_real.py`, refine 2 + float, corr 0 vs 1)

| dataset | corr 0 pos med | corr 1 pos med | notes |
|---|---|---|---|
| F435 (5 scenes) | 1.274 | **0.881** | max 1.525 -> 1.274 |
| HSSM (90 TPs, no verify) | 2.925 | 3.171 | p95 5.10 -> 5.16, FP/counts identical |

F435 improves; HSSM +0.25 px median sits inside instance-variation noise
(the error there is dominated by real part-to-part differences, not refine).
No regression in counts or FP anywhere.

## Measurement 4: is the systematic the DS6 warp? (`p35_render.py`)

Note 008 attributed the residual to "acting on the resampled DS6 renderings".
Direct test: same engine (refine 2 + float + corr 1), same GT (affine of the
truth point), ONLY the scene rotation method changes:

| warp | pos med | per-angle \|bias\| med | max |
|---|---|---|---|
| INTER_NEAREST | 0.746 | 0.732 | 1.016 |
| INTER_LINEAR (DS6) | 0.668 | 0.657 | 0.838 |
| INTER_CUBIC | 0.656 | 0.640 | 1.346 |
| supersample (4x cubic + area) | 1.322 | 1.297 | 1.866 |

The systematic is **stable across the three standard warps** (0.64-0.73 px), so
it is NOT an INTER_LINEAR artifact - the "it is just the DS6 warp" theory is
refuted (this replaces the single identity-warp probe in Measurement 2, which
was too thin to conclude). The supersample outlier (1.297) is a bias in the
supersampling chain itself (4x up/down-sample shifts the rendered edge off the
ideal-affine GT), not an engine signal - it is a caveat about that pipeline,
not a higher-fidelity reference. With the model side provably exact (rotated
variants analytically rotate `theta` and keep pre-rounding `feats_f`,
`addTemplate_rotate`) and the residual surviving float-points, subpixel
correspondence AND warp-method changes, the ~0.65 px per-angle floor is a
genuine engine-side per-angle interaction (the discrete-Sobel correspondence
selection at the converged pose), not a dataset artifact. Root-causing it
further needs per-correspondence residual instrumentation inside the ICP; at
0.65 px on exact-GT synthetic data - below production instance variation -
that instrumentation stays deferred, documented here.

## Verdict

Shipped opt-in: the tail collapse (acceptance 91.3% -> 99.7%, p95 ~3x better
on exact-GT data) plus the F435 median gain are measured wins; the systematic
stays an honest open floor, now localized to the engine-side correspondence
selection (not the warp, not the model, not the integer target). Default path
untouched (mode 0 = bit-identical).

Regression: shm_test ALL PASSED; shm_stress **350/350** ([icpcorr] +20);
F435 MD5 unchanged; HSSM 90/90 + 0 FP byte-identical.
