# Pattern-matching improvement plan (reviewer: Claude)

Scope: `line2Dup.cpp/h`, `shm_api.cpp`, `icp_refine.cpp`, `nms.cpp` on branch `feature/shm-dll-api`.
Basis: the four docs in `docs/review/` plus a read of the hot paths in `line2Dup.cpp`
(`similarity`, `localSimilarity16`, `coarseSearchTemplate`, `refineLevel0`,
`addTemplate_rotate`), `icp_refine.h/.cpp` and `shm_api.h`.

**Epistemic status.** Nothing here was run or profiled by me (no dataset access).
Items are tagged **[code]** (seen in source), **[docs]** (taken from your measurements) or
**[inference]** (my reasoning; must be measured before acting). Treat every
[inference] as a hypothesis with an experiment attached.

---
## 1. What the system is (one paragraph)
8-bin (22.5 deg, polarity-agnostic) quantized gradient orientation, spread over TxT blocks, LUT credit 4/3/0,
accumulated per template variant through linear memories (SIMD, u16 sums). Coarse scan at the lowest
pyramid level -> optional intermediate refine -> level-0 refine by evaluating a 16x16 lattice of
positions (`localSimilarity16`, stride T) around each candidate -> sort/unique -> rotated NMS -> optional
parabolic sub-pixel -> optional ICP SE(2) -> optional verify gates. Variants (angle x scale) are pre-generated
templates. **[code]**

## 2. Diagnosis: what actually limits you

### D1. The cost under occlusion is a candidate *flood*, mostly duplicates **[docs + inference]**
Pattern03 thr 30: 5.44 M coarse hits -> 1.57 M level-0 candidates -> ~300 K final survivors
for a scene that contains ~1 part. Those are not 300 K different hypotheses; they are the same few poses
seen from neighbouring lattice cells (plateau of the response map) and neighbouring angle/scale variants.
Your geometric-bound experiment proved the *score* cannot discriminate them, correctly. The missing step is
**non-maximum suppression in (x, y, angle, scale) space before refine and before gates**, which the
pipeline currently only does at the very end (rotated NMS on ~300 K items, 1.24 s).
Evidence the diagnosis is right: cost is flat in "geometry" but ~linear in survivors (thr sweep 30->90: 5335 -> 284 ms).

### D2. Phase 4 inner loop is store-bound, not compute-bound **[code + inference]**
`localSimilarity16` does, per feature, 16 x (load acc, widen u8->u16, add, store acc). The accumulator
lives in memory (256 x u16 = 512 B) and is read-modified-written nfeat x 16 times. That is
store-forwarding-limited. AVX2 has 16 YMM registers: the 16x16 u16 accumulator is exactly 16 YMM, too tight,
but **two passes of 8 rows (8 YMM accumulators + temps)** remove all acc traffic.
Integer sums are exact => **bit-identical**. Expect 1.5-3x on phase4 [inference]; measure.

### D3. `Match` carries a `std::string class_id` and is pushed/moved millions of times **[code]**
(`Match(int,int,float,const std::string&,int)`, `operator==` compares class_id; coarse scan reserves
"string-carrying Match objects"). 1.57 M candidates x (>= 32 B string + SSO copy) is pure memory traffic
and allocation risk. Use an internal POD `Cand {int16/32 x,y; float score; int tmpl; int class_idx;}` in hot
vectors; build `Match` only for the final survivors. Bit-identical.

### D4. Angle/position seed quality limits ICP **[code + inference]**
- `addTemplate_rotate` builds rotated templates by rotating **integer-rounded** feature positions
  (`int(p_rot.x + 0.5f)`) and then ICP uses those int `x,y` + `theta` (`icp_refine.cpp`: `px[i]=tp0.features[i].x`).
  So ICP fits against a model with up to ~0.7 px per-point rounding noise. Random noise averages out; any
  systematic bias (e.g. truncation toward zero on negative coordinates, crop shifts) shows up as a
  *pose-dependent* angle/position error.
- Level-0 matching is on a T-lattice (T=4): peak resolution is 4 px, parabola on a *spread* (OR-smoothed)
  response suffers pixel-locking bias. This matches the measured raw sub-pixel RMS 0.4 px (best case synthetic).
- **DS5 error (med 0.71 deg, max 2.30 deg, med 1.44 px) mixes three things**: algorithmic error, grid/seed error,
  and *instance variation* (template cropped from scene 1, tested on other cells + rotated images).
  You cannot tell which dominates. The same 1-2 deg symptom is reported upstream (meiqua issue #187).
  => Build a clean test first (P0).

### D5. Score margin (66-73 true vs <= 62 confuser) is a *calibration* problem, not an engine problem **[docs + inference]**
Orientation-only credit has no notion of contrast or of "what else is in the footprint". Two separate fixes:
(a) make the scene side contrast-adaptive (thresholds relative to scene gradient statistics; you have `shm_set_auto_contrast`),
(b) add a *second axis* (clutter / unexplained-edge fraction) instead of changing score semantics.

### D6. Variant count is not your problem at 360 variants; it is at 3060 **[docs]**
12.4 ms at 360 variants. phase1 coarse at 3060 variants is only 0.29 s. The seconds come from D1/D2/D3.
Reducing variant count (coarse angle/scale step + refine) helps, but is lower priority than D1.

---
## 3. Answers to your questions Q1-Q8 (note: your doc numbers Q4 for scale in §2.2 but Q5 is the scale question; fix the cross-reference)

**Q1 Visibility-aware coarse accumulation.** Your analysis is right that post-hoc geometric skipping is
redundant. But folding visibility into the accumulation is *not* where the win is: coarse phase is only 0.29 s
of 5.2 s. The cost is what survives the coarse gate. Attack survivors (D1), not accumulation. If you still
want visible-only voting: per-position visible-feature count is a 2D prefix/box quantity only for axis-aligned
valid rects; with a rect valid region you can precompute per-template "feature count with x<=a" and
"y<=b" tables and get visible count in O(1) per position (rotation baked into variant). Worth it only if phase1 becomes dominant after P1.

**Q2 Global score-ordered budget.** Sound *if* validated empirically, because coarse score ranks true
poses highly but not perfectly (coarse level is blurrier). Do it **after** local-max suppression (P1.1), not instead of it:
after suppression the list is short and a global K (e.g. 50 x `max_matches` per scale group) rarely cuts a true pose.
Prove it with a **recall-vs-K curve**: for every scene in Pattern03/DS5/HSSM log the coarse rank of the
ground-truth pose; set K at the knee with margin (>= 2x of the worst observed rank). Ship as opt-in
`shm_set_max_candidates_global`. Never reuse per-group caps to mean this.

**Q3 Gates under floods.** Do both of your options in this order: (1) cluster/dedupe candidates by pose
(centre within r px, angle within a deg, scale within s) *before* NMS and gate only the best of each
cluster (rep; if it fails, optionally try the next best member, bounded); (2) give the gate a
budget (max gate evaluations per find, surfaced as a status flag like the timeout); (3) cache gate results
by quantized pose key. This turns 10^5-10^6 warps into hundreds and keeps "gate influences suppression"
semantics. Production matchers do similar "verify top hypotheses only" with a hypothesis budget [inference from general practice, not vendor docs].

**Q4 Magnitude-weighted credit.** Don't weight per feature by scene magnitude: it breaks the u8 LUT
linear-memory design. Cheaper wins in order: (i) contrast-adaptive hysteresis thresholds per scene (percentile-based);
(ii) **feature stability weighting at train time** via `shm_train_from_samples`: drop low-vote features, or
duplicate high-vote ones (a weight-2 feature = listed twice; no kernel change; measure the cost); (iii) a per-model
**null-score calibration** (run the model on negative scenes / shifted background, store mean+p99 chance score) and report
a calibrated score next to the raw one. All opt-in. Per-deployment threshold calibration stays standard practice; give the tooling.

**Q5 Scale refinement.** Extend ICP to a similarity transform (SE(2)+s, 4 DOF, Gauss-Newton) rather than a per-axis
mechanism. Known pitfalls: (a) anchor the scale about the model **centroid** (else translation and scale are
strongly coupled and Hessian is ill-conditioned); (b) scale is observable from edges whose normals have a radial
component; compute the scale-row Hessian eigenvalue / condition number and *refuse* to update scale when below a threshold
(near-1D or tiny models); (c) bound the scale correction to +/- half the grid step (+ margin) like `max_angle_corr`;
(d) with this you can double the scale grid step (0.05 -> 0.1) and halve variants. Cheaper interim: parabola on the
scores of neighbouring scale variants at the same pose (and likewise for angle) as a seed.

**Q6 Continuous angle without full-circle dense training.** (i) **Hierarchical variant tree**: at the coarsest level
use a coarse angle step; a rule of thumb for the max usable step at a pyramid level is
`step_deg <~ (180/pi) * spread_radius_px_at_full_res / R_max_px` where R_max is the model's max feature radius.
For a 287x228 template R_max ~ 180 px: coarse level (spread ~ +/-8 px full-res) allows ~2.5 deg => step ~5 deg;
level 0 (spread +/-2 px) allows ~0.64 deg - so at level 0 you evaluate only the 2-4 neighbour variants of a survivor,
not all 360. (ii) ICP angle for continuous values (bounded correction already 3 deg). (iii) score-parabola between
adjacent variants as seed. Memory is not the constraint (templates are feature lists); time is.

**Q7 Determinism with more threads than cores-per-find.** Almost all of your accumulation is **integer** (u16
sums, int compares), which is associative: any schedule gives identical sums. Non-determinism enters only via
(a) candidate *ordering* (push_back from multiple threads), (b) float ties, (c) different code paths using FMA/FP contraction.
So: partition work into disjoint outputs (per-template-group / per-tile), let threads run in any order, then apply a
**canonical total order** (score desc, template_id, y, x, class_idx) before NMS. Per-call scratch is a memory-safety
need, not a determinism need. Keep ICP per candidate on a single thread; compile with `/fp:precise` and no `/fp:fast`.

**Q8 Clutter definition.** Use the scene-sampled definition **at the candidate pose, on the post-dedupe returned set only**
(like the other gates), and return it as a *separate* output ("clutter %") rather than subtracting it from the score:
count strong scene-edge pixels inside a dilated model footprint whose orientation bin is not within +/-1 of any nearby
model feature, normalized by model feature count. Fixed-band is cheaper and deterministic, but cannot see real
neighbours; sampled is adaptive and, as a second axis, directly helps the thin-margin problem (D5). Warning [inference]:
on grid parts true instances also have neighbours; **evaluate on F435 grid confusers before trusting it** - it may separate
less than expected.

---
## 4. Roadmap (do in this order)

Each item: hypothesis -> change -> expected effect -> risk -> acceptance. "BI" = bit-identical on default.

### P0 — Measurement hygiene (1-2 days, no engine change)
0.1 **DS6 self-rotation set**: rotate scene 1 (template source) by known angles/subpixel shifts; GT exact.
   Report seed error (pre-ICP) and final error separately, by angle (0-360 in 5 deg buckets) and by fractional-pixel phase.
   Decision rule: if final error on DS6 << DS5, DS5 is dominated by instance variation, not algorithm.
0.2 **Counters in `shm_prof`**: candidates after each phase, per-group, duplicates-per-pose histogram (cluster at 4 px/2 deg).
0.3 **Recall-vs-K logger** (Q2) and **gate-call counter** (Q3).
0.4 Fix doc: Q numbering (scale = Q5), and note instance-variation caveat of DS5.

### P1 — Kill the flood (largest expected win; B1, B2)
1.1 **Coarse local-maximum filter** (opt-in `shm_set_coarse_nms(handle, radius_cells)`): in `coarseSearchTemplate`, keep a hit only if it is
    >= its neighbours in a (2r+1)^2 window (deterministic tie rule: strictly greater than earlier row-major neighbours, >= later ones).
    Then a **cross-variant pass**: among variants of the same scale group, keep (x,y) hits that are local maxima across angle.
    Hypothesis: l0-cands 1.57 M -> < 100 K, phase4 and NMS drop >= 10x on Pattern03 thr 30, true poses unchanged (8/8).
    Risk: plateaus/ties; refine window (+/-8 cells at level 0) covers the peak neighbourhood so true poses survive.
1.2 **Pose clustering before NMS/gates** (see Q3) + spatial-hash NMS (cell = object radius) so NMS is ~O(n) not O(n^2)-ish.
1.3 **Global budget** (Q2) after 1.1, with recall-vs-K evidence.
1.4 Re-test pairs-gate + occlusion: target scene 1 finishes in seconds, not > 13 min. Only then lift the "never combine" rule.

### P2 — Bit-identical speedups (ship on default path if MD5 holds)
2.1 `localSimilarity16`: register-blocked accumulation (2 x 8 rows), pre-resolve per-feature base pointers once per candidate
    into a small array (avoid recomputing `% T`, `/ T`, `linear_memories[label]` per feature x pass). Expect 1.5-3x on phase4.
2.2 Hot-vector POD candidate (D3); build `Match` at the end. Expect lower phase1/cap/sort/NMS overhead and memory.
2.3 Early termination in refine (valid only when threshold is high enough): after m features, if max_q(acc)+4(n-m) < raw_thr the
    candidate cannot pass; check every 32 features. BI. Helps normal thresholds; **useless in the occlusion-flood regime** (raw_thr ~15% of max) - don't expect it to fix B1.
2.4 `refineIntermediate`/`refineLevel0` share code paths - verify whether they re-quantize or re-clamp (`x=std::max(x,border)`): candidates near the image border are clamped, which can bias position; add a test with the part touching each border.

### P3 — Accuracy
3.1 Store **float** model coordinates for ICP (rotate the zero-angle float points exactly; keep int copies only for the SIMD lattice). Test on DS6: pose-dependent error should flatten.
3.2 **Similarity ICP** (Q5) with centroid anchor + conditioning guard. Then widen scale step.
3.3 Replace parabola on spread response by a **non-spread fine pass** over +/-T/2 around the peak (5x5 positions, stride 1, exact bins) - or just always run ICP when sub-pixel is requested. Measure pixel-locking histogram first.
3.4 **Hierarchical angle/scale variant tree** (Q6). Only after P1; verify variant-count reduction vs recall on DS5/Pattern03.

### P4 — Calibration (B3)
4.1 Contrast-adaptive thresholds (percentile) behind `shm_set_auto_contrast` mode 2.
4.2 Stability weighting from multi-sample training (Q4).
4.3 Null-score calibration tool + calibrated score output (opt-in).
4.4 Clutter as separate output (Q8) after measuring on F435 confusers.

### P5 — Defer
Homography/affine (L11) and deformable (L12): high effort, rare cases (documented). Do not start until P1-P3 are closed.

---
## Roadmap execution status (2026-12-21)

Every default-path change kept F435 MD5 `3697BD259FD93424E5908782F1C9F0F8` and
HSSM 90/90 + 0 FP byte-identical; each ships an experiment note in
`docs/review/experiments/`. Full detail in `SHM_STATUS.md` §22.

- **P0** done (instrumentation, DS6 exact-GT set, recall/gate loggers). DS5 was
  withdrawn 2026-12-21 (images generated from the wrong source folder) and
  rebuilt the same day as v2 from the owner's five F435 scenes (150 images,
  real-instance rotations); all capability evidence cites DS5 v2 + DS6.
- **P1** done: 1.1 coarse NMS **demoted** (no win), 1.3 global candidate budget
  shipped (`shm_set_max_candidates_global`). Flood frontier closed (P1.3+P2.2:
  Pattern03 9548→~400 ms).
- **P2** done: 2.1 register-blocking **NEGATIVE** (reverted, note 004), 2.2 Match
  POD shipped. Speed frontier closed.
- **P3** done: 3.1 float ICP points (`shm_set_icp_float_points`), 3.2 similarity
  ICP (`shm_set_icp_scale`), 3.3 centroid estimator (`shm_set_subpixel_estimator`,
  opt-in), 3.4 **RETIRED as phantom** (crop bbox cancels in pose math, note 008).
- **P3.5** (candidates from note 008): 3.5a subpixel correspondence **shipped**
  (`shm_set_icp_corr`, note 012 — refutes the systematic-bias hypothesis but
  collapses the rejection tail 263→287/288); 3.5b rejection policy **closed**
  by 3.5a. The 0.65 px per-angle systematic survives three root-cause
  hypotheses and is localized to the engine-side correspondence selection
  (warp-interpolation sweep refutes the dataset-warp theory); below production
  instance variation, further instrumentation deferred.
- **P4** done: 4.3 null-score calibration (`shm_measure_null_score`, note 010 —
  separation is dataset-dependent), 4.4 clutter/contrast second axis
  (`shm_measure_clutter`, note 011 — confirmed on HSSM where the score fails).
  4.1 per-scene percentile thresholds **deferred** (thresholds live in shared
  modality state; per-call override conflicts with concurrent `shm_find`);
  4.2 stability weighting **deferred** (needs multi-sample data).
- **P5** remains deferred per this plan (affine/deformable: high effort, rare).

`shm_stress` grew 252 → **350** checks; all four gates green at every commit.

---
## 5. Integration hazards to check (LabVIEW/IMAQ) [inference - verify]
- IMAQ images can have **row pitch > width** (border/alignment). Docs say "pass 0 for step on IMAQ mono8". Confirm with the
  IMAQ pixel-pointer + line-width (pitch) output and pass the real `step`; add a stress test with step > width.
- Image buffers passed by LabVIEW can be freed/reused between calls: `shm_find` wraps the caller's buffer zero-copy - ensure no pointer is retained after return.
- If LabVIEW already runs N workers, `shm_set_num_threads(1)` (documented) - add this to the deployment checklist and measure oversubscription.

## 6. Experiment note template (`docs/review/experiments/NNN_name.md`)
```
# NNN <name>
Hypothesis: ...  (expected number)
Change: files/functions, opt-in flag
Baseline: commit, dataset, machine, runs; median/p95; MD5; stress count
After:    same table
Verdict: confirmed/refuted/partial; side effects (recall, FP, memory)
Next: ...
```
