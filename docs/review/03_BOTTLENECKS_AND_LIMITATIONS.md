# 3. Bottlenecks & limitations (measured) + where we want advice

Everything here is measured on the benchmark box (Ryzen 7 7940H, 4 worker
threads, OpenCV 4, `/O2 /arch:AVX2`). Numbers are per `shm_find` unless
stated. The questions we would most like outside insight on are **Q1–Q8** at
the end; each is tied to the bottleneck above it.

## B1 — Occlusion-tolerant search is 5–50× the default cost (the big one)

Operating point (hardest real case, Pattern03: 849×651 template, full circle
0–360°/2° × scale 0.7–1.5/0.05 ≈ 3060 variants, occlusion 50%, min_score 30):
**5.2–6.7 s/find**. Phase profile (`shm_prof occl 50 30`):

```
phase1 coarse       0.29 s   [sim 0.48 scan 0.51 CPU]   coarse-hits 5.44 M/find
cap K               0.10 s   (512/group)                l0-cands     1.57 M/find
phase3 l0 build     0.35 s
phase4 l0 refine    4.18 s   <-- 62% of the time
final sort/unique   0.30 s
nms + result build  1.24 s   (~300 K candidates legitimately score >= 30)
```

Threshold and area sweeps confirm the mechanism:

```
pct=50, vary thr:   30 -> 5335 ms   50 -> 2995   70 -> 1190   90 -> 284   99 -> 167
thr=30, vary pct:    0 -> 1115 ms   25 -> 3371   50 -> 5448
```

**The cost is semantic, not geometric.** Occlusion renormalizes the score
denominator (den = 0.5·N at 50%), so the effective raw threshold drops to 15%
of max: millions of positions *legitimately* pass the coarse gate and must be
refined. We implemented the provably-safe geometric bound that was designed
for this (score ≤ 100·vis_max/den, visibility counted against the valid rect
grown by the refine displacement): measured **1.57 M evals, 0 skips** — deep
candidates the bound would reject already die at the coarse gate (the coarse
score is visibility-capped too, so the bound is redundant by construction),
and in-frame candidates always have vis = N. Removed. Shrinking the occlusion
pad also provably prunes legitimate poses at low thresholds.

So the cost is governed by knobs, not by pruning: threshold discipline (thr 70
→ 1.2 s, thr 90 → 284 ms with no loss on Pattern03, where true poses score
100), `shm_set_max_candidates` (512→96 ≈ 5× less refine), `shm_set_search_roi`.

> **Q1.** Is there a known way to make coarse-phase cost scale with *visible*
> features instead of all features — e.g. visibility-aware backprojection
> (per-position feature count folded into the linear-memory accumulation), or
> voting only on a visible-feature subset chosen per position? Our analysis
> says any *post-hoc* geometric skip is redundant with the coarse gate; we
> suspect the fix has to be inside the accumulation itself.

> **Q2.** The occlusion denominator makes low thresholds explode candidate
> counts (~300 K survivors at thr 30). Would a two-tier contract (cheap
> "presence" pass at coarse level + expensive refine only for top-K by coarse
> score, with K sized to keep recall) be sound here, or does any coarse-score
> top-K risk cutting true poses that the flood currently rescues? (We have
> per-group caps today; the question is a global, score-ordered budget.)

## B2 — Pair gate + occlusion + low threshold is pathological

The edge-pair verify gate (`shm_set_verify_pairs`) runs lazily inside NMS and
warps the template per gated candidate. With an occlusion flood at thr 30 that
means ~10⁵–10⁶ warps: scene 1 with gate on did **not finish in >13 min**
(search alone 5.2 s). Documented as "never combine"; the Pattern03 operating
point runs gate=0.

> **Q3.** Better architecture for expensive verify gates under candidate floods:
> batch the gate after NMS on the returned set only (changes semantics: gate
> can no longer influence suppression), or keep lazy gating but pre-filter with
> a cheap proxy (e.g. pair-consistency at coarse level)? What do production
> matchers do here?

## B3 — Cross-instance score spread is thin (calibration burden)

The F435 scenes are *different instances* of a similar cell. After full-circle
rotation search, true poses score **66–73** while confuser cells in the grid
score **≤ 62** — a usable but thin margin, and the right threshold is
dataset-specific (the F435 acceptance gate uses 70; the rotation test needed
65 to measure search capability without confounding it with instance
variation). The score is purely orientation-bin agreement
(`(4·exact + 3·adjacent)/(4·total)`), with no gradient-magnitude or contrast
weighting, so a weaker-contrast instance of the *same* part scores lower than
a crisp different part.

> **Q4.** Is magnitude-weighted or contrast-normalized orientation credit
> worth adding (HALCON/Cognex presumably do something like this), or is the
> standard practice simply per-deployment threshold calibration? Any cheap
> normalization that would widen the 66–73 vs ≤62 margin without breaking the
> bit-identical default?

## B4 — No continuous scale refinement

Scale comes only from the discrete train-time grid (e.g. 0.05 steps), so scale
error is bounded by the grid, and a wide scale range multiplies variant count
(Pattern03: 17 scales × 180 angles = 3060 variants → the seconds-scale
runtimes above). ICP (`shm_set_refine 2`) refines position + angle to sub-pixel
/ sub-0.1° but **not scale**. This is roadmap item L13.

> **Q5.** Would extending the existing ICP to a similarity transform (SE(2)+s)
> be the right move, or is per-axis scale (L10) better served by a different
> mechanism? Any known instability of scale from edge geometry alone (scale
> from edge spacing vs the current angle from edge orientation)?

## B5 — Angle grid vs runtime

Full-circle search costs variant count: 16 variants ≈ 5–6 ms, 3060 variants
≈ seconds (with scale). At a 1° train step the measured angle error on the
exact-GT DS6 set is med **0.04°** *after* ICP (note 001); without ICP the
error is bounded by the grid step.

> **Q6.** Is there a standard trick to get continuous-angle capability without
> training the full circle — e.g. interpolating the similarity maps between
> trained angles (the coarse scan is a correlation over variants, so the maps
> exist), or a coarse 5° grid + refine-only interpolation? We would like
> training memory and variant count to stop scaling linearly with 360/step.

## B6 — Known capability limits (measured, documented, not bugs)

- **Polarity/contrast inversion**: `shm_set_polarity` (same) rejects
  inverted-contrast copies, but on Pattern03 scene 4 the true pose and the
  confuser cannot be separated by any current gate — inherent to orientation
  credit without interior semantics.
- **Affine/perspective drift** (Pattern03 scene 2): the true pose is off the
  rigid model beyond tolerance; only a homography stage (L11, "L" effort,
  high risk) would close it. Not started. Quantified in note 022 (DS8,
  synthetic exact-GT shear): score ~100→90 at 6° shear, gate-75 crossing at
  ~11–12°, part below gate from ~15°; no confuser side effect, no extra
  penalty from part rotation. A homography stage only pays if real parts
  skew beyond ~10°.
- **Deformable parts** (L12): out of scope until L11.
- **Grid confusers**: ring-shaped neighbours are rejected only by the
  radial/shape gates; without gates they pass at ≤ 62 on F435-class data.

## B7 — Determinism tax

Bit-identical concurrent `shm_find` (hard constraint #2) forces per-call
scratch and fixed-order reductions; we cannot use atomic-accumulation or
first-wins parallelism that some fast implementations rely on. Current cost
is acceptable (4 threads scale ~linearly on our workloads), but it constrains
future parallelization of the coarse scan.

> **Q7.** Any known technique for keeping bitwise-reproducible results under
> higher thread counts than cores-per-find (e.g. deterministic work
> partitioning for scatter-accumulate stages) that beats per-call scratch?

## B8 — Integration friction (not algorithmic)

- Windows x64 MSVC is the shipped target. The GCC/Clang (OpenMP) path in CMake
  does **not** currently build: MSVC-specific intrinsics and casts need
  [../claude/patches/gcc_linux_portability.patch](../claude/patches/gcc_linux_portability.patch)
  (reviewer-supplied, filed but **not applied** — no Linux production target,
  so it is unvalidated here). Production validation is Windows-only either way.
- Test *images* are production data and are not in this repo — reviewers can
  rerun `shm_test`/`shm_stress` (self-contained, they synthesize their own
  fixtures) but not the F435/HSSM/Pattern03/DS6 gates.
- The occlusion pad grows the search frame; with `shm_set_search_roi` the ROI
  semantics (pad extends beyond ROI) are documented but occasionally surprise
  integrators.

> **Q8.** Clutter (roadmap L5) is the next planned lever: score = model credit
> − background-band credit (HALCON `use_clutter` style), now unblocked because
> the per-feature credit plumbing exists (`count_features_at_pose`). Design
> question: is a fixed background band around the model contour (template
> padding already provides one) the right definition, or should the background
> be sampled from the scene at the candidate pose (more adaptive, but couples
> scoring to local clutter)? Opinions welcome before we build it.

## B9 — Weak-instance score tail vs the confuser band (DS5 v2, note 013)

> **Update (note 014, reviewer round 2): root cause found.** The ~70 ceiling
> that made this margin thin is a **training artifact**, not an algorithm
> limit: a byte-exact self-match scores 70.3 tight but **100.0** with a guard
> mask or real-context+mask training (audit on F435, both pyramid depths).
> Re-measured with context+mask training, all 150 DS5 rotations score ≥ 88.7
> (former 7 misses: 88.7–95.4) — the tail disappears. The gate analysis below
> was measured against the handicapped ceiling and must be re-baselined with
> the fixed recipe (confuser band re-measured first) before any gate change.
> The analysis stands as the record of what was measured and why it looked
> structural.

DS5 v2 (150 synthetic rotations of the five F435 scenes, gate 65): 143/150,
0 FP; all 7 misses are the weakest-contrast instance (`19_142`), scoring
63.3–65.0. Decomposition (note 013, probe `tools/p13_score_drop.py`) shows
**rotation itself costs ~0**: the template's own source scene scores 70.6
unrotated and med 71.0 across 30 random rotations, and NEAREST/LINEAR/CUBIC
rendering differ by ≤1.5 pts. The gap is two stacked penalties:

- **cross-instance penalty ~2–4 pts**, present already at 0° and tracking edge
  strength (mean |Sobel| over the part: 42.7 for the miss scene vs 68.7 for
  the template source);
- **1° grid residual ~2–4 pts, weak edges only**: re-rendering the misses at
  exact integer angles recovers +2.6…+4.0 on 6/7 (±1.0 on strong instances);
  retraining at 0.5° lifts 4/7 over the gate at ~2× find time.

The structural problem: confusers score ≤ 62 on this data, so the margin
between weak true poses (63.3–65.0) and confusers is **1–3 pts** — score alone
cannot widen it (consistent with note 010: score separation is
dataset-dependent). Operating points today: gate 65 → 143/150; gate 63 → 150/150
but erodes the confuser margin (needs FP re-check on real scenes).

> **Q9.** Where to attack the weak-instance tail: (a) **contrast-normalized
> per-feature credit** — weight direction-match credit by template gradient
> magnitude so weak edges stop losing points wholesale; (b) **angle-interpolated
> similarity maps** to kill the grid residual without doubling variants
> (same mechanism Q6 asks about, now with a measured payoff: 2–4 pts on weak
> instances); (c) **clutter/contrast as a second gate axis**
> (`shm_measure_clutter`, note 011) so the score gate can drop to 63 and
> recover the tail without FP risk. All three are cheap to measure on DS5 v2
> (builder/runner in `tools/`).

## Summary table

| # | bottleneck | current state | severity |
|---|---|---|---|
| B1 | occlusion search 5–50× cost, geometric pruning exhausted | knob-governed (thr/cap/ROI), documented | high |
| B2 | pair gate × occlusion flood > 13 min | forbidden combination, documented | medium |
| B3 | thin cross-instance score margin | root cause: ~70 self-match ceiling was a training artifact (note 014); re-baselined with context recipe (note 015): margin 8→25–31 pts; `shm_add_template_roi` export shipped (note 016) | medium |
| B4 | no scale refinement, scale grid multiplies variants | grid only | medium |
| B5 | variant count ∝ 360/angle_step | 12.4 ms at 360 variants (fine), seconds with scale | low-med |
| B6 | polarity scene-4, affine scene-2, deformable | documented limits | low (rare) |
| B7 | determinism constrains parallel design | acceptable today | low |
| B8 | Windows-only validation, GCC path needs reviewer patch, data not in repo | documented | low |
| B9 | weak-instance score tail 1–3 pts above confuser band | resolved by context training (notes 014/015): tail gone (min 88.7, margin 25–31 pts); `shm_add_template_roi` export shipped | medium |
