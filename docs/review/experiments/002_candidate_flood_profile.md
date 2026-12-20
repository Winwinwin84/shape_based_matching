# 002 Candidate-flood profile (reviewer P0.2 + P0.3) — D1 REFUTED

Hypothesis under test (D1): the occlusion flood (5.44 M coarse hits -> 1.57 M
l0 candidates -> ~300 K survivors at thr 30) is mostly **duplicates of a few
poses** (response-map plateaus + neighbouring variants), so local-max
suppression before refine (P1.1) would cut candidates >= 10x.

Change: diagnostic only, zero engine behaviour change. A `SHM_PROFILE`-gated
candidate dump (`SHM_PROF_DUMP=<file>` env): 28-byte records
{phase, x0, y0, template_id, float score, tl_x, tl_y} written from the existing
sequential counting loops in `match()` (phase 1 = coarse hits, phase 2 = l0
candidates after the per-group cap). Caller-frame centre =
x0 - tl_x + anchor - occl_pad. Frame **validated** on a pct=0 dump: the
global-max angle-0/scale-1 cluster lands on the VDM ground truth within ~2 px
with pad=0, and GT coarse rank = 0. Analysis scripts:
`docs/review/tools/p0_flood.py`, `p0_pad.py`.

Operating point: Pattern03, template 849x651 (blurred sigma 4), angles 0..360
step 2, scales 0.7..1.5 step 0.05, occl 50%, thr 30, mm 1, config 2.

## Findings

1. **D1 refuted.** Duplicates-per-pose at 16 px / 4 deg / same-scale binning:
   - coarse: 5,437,303 candidates -> 3,051,183 distinct poses (**1.78x**),
     56% singletons, max cluster 4 (the 16 px bin cap over the 8 px lattice).
   - l0: 1,574,203 -> 1,003,769 (**1.57x**), 63% singletons.
   The flood is **spatially scattered noise**, not plateau duplicates. A
   coarse local-max filter (P1.1) can therefore recover at most ~1.6-1.8x,
   not the hoped 10x+. Deprioritized.

2. **GT rank under the flood (P0.3 recall-vs-K seed).** occl_pad calibrated
   empirically per scene (800 / 808 px, consistent; the formula reading in
   shm_api gives <= 640 - open question, does not affect any conclusion here
   since ranks are pad-invariant):
   - scene 1 (part fully visible): GT coarse score 168.6 = **global max**,
     rank **0** of 5.44 M.
   - scene 6 (72.8% occluded, the hardest): GT best coarse score 88.6 vs
     global max 95.5, rank **53** of 1.68 M. recall@64 already HIT.
   => a **global score-ordered budget** (P1.3, `shm_set_max_candidates_global`)
   with K >= 2x worst observed rank (K = 128..256) would keep the true pose
   on both scenes while cutting the l0 flood ~6000x. This is the lever, not
   P1.1. Before shipping: full recall-vs-K curve over Pattern03 1-8, HSSM and
   DS5 samples (the dump tooling now exists - run per scene).

3. **Occlusion inflates the true pose's coarse score too** (scene 1: 85.5 at
   pct=0 -> 168.6 at pct=50 via the reduced denominator). The flood raises
   all boats; the true pose still ranks top-53 even at 72.8% occlusion.

4. **Training-grid waste found on the way.** `make_angles(0, 360, 2)` yields
   181 angles - angle 360 is an EXACT duplicate of angle 0 (confirmed: tids
   1086 and 1266 produce identical candidates at identical positions with
   identical scores). And 3 of 17 requested scales silently fail feature
   extraction (max tid 2533 = 14x181), so a "3060-variant" model trains 2534.
   Both are cheap follow-ups (drop the endpoint; report trained-vs-requested).

5. **Gate-call counter (P0.3 second half): already exists** - `shm_profile_dump`
   prints `verify N` (cnt_icp/cnt_verify). No new code needed.

Verdict: **D1 refuted** (flood ratio 1.6-1.8x, not 10x+); the global-budget
idea (Q2/P1.3) is validated in seed form (worst rank 53) and promoted.
Side effects: none (diagnostics compile out of shm.dll; shm_test ALL PASSED,
shm_stress 252/252, F435 MD5 and HSSM gates re-run below).

Next: full recall-vs-K curve (all Pattern03 scenes + HSSM + DS5 sample) ->
implement `shm_set_max_candidates_global` (opt-in) with K at the knee; P1.1
deprioritized; P2.1 (register blocking) unaffected and still the best
bit-identical win (phase4 is 62% of the time regardless of dedupe).
