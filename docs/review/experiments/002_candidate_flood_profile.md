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
     global max 95.5, rank **53** of 1.68 M at its per-scene calibrated
     pad (808); 138 at the fixed pad 800 used in the full curve below - the
     window sensitivity to the +-8 px pad is why the worst-case rank is used
     for K sizing. recall@64 HIT at pad 808, recall@256 HIT at pad 800.
   => a **global score-ordered budget** (P1.3, `shm_set_max_candidates_global`)
   with K >= 2x worst observed rank would keep the true pose while cutting
   the l0 flood by three orders of magnitude. This is the lever, not P1.1.
   Before shipping: full recall-vs-K curve over Pattern03 1-8, HSSM and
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
idea (Q2/P1.3) is validated (worst rank 138 of 1.57 M across all 8 scenes)
and promoted.
Side effects: none (diagnostics compile out of shm.dll; shm_test ALL PASSED,
shm_stress 252/252, F435 MD5 and HSSM gates re-run below).

## Full recall-vs-K curve (added: all 8 Pattern03 scenes, pad=800)

| scene | l0 candidates | GT best coarse | global max | GT rank |
|---|---|---|---|---|
| 1 | 1,574,203 | 168.6 | 168.6 | 0 |
| 2 | 1,575,424 | 167.1 | 167.1 | 0 |
| 3 | 1,575,424 | 172.7 | 172.7 | 0 |
| 4 | 1,575,424 | 168.9 | 172.0 | 1 |
| 5 | 1,207,155 | 164.3 | 164.3 | 0 |
| 6 (72.8% occl) | 1,079,534 | 85.7 | 95.5 | **138** |
| 7 | 1,575,424 | 185.7 | 185.7 | 0 |
| 8 | 1,575,424 | 176.4 | 176.4 | 0 |

recall@K: 16..128 -> 7/8 (only scene 6 missing); **256 -> 8/8**. Reviewer's
K >= 2x worst observed rank rule: 2x138 = 276 -> **K = 512** with margin.
A global score budget of 512 cuts the l0 flood ~3000x while keeping every
true pose on this dataset (phase4 = 62% of runtime shrinks proportionally).
Caveats before shipping: curve is one dataset at one operating point
(thr 30/pct 50); re-run at other pct/thr and on HSSM/DS5 during P1.3
implementation; the per-group cap semantics stay untouched.

Next: extend the curve to HSSM/DS5 during P1.3 implementation, then
implement `shm_set_max_candidates_global` (opt-in) at K = 512; P1.1
deprioritized; P2.1 (register blocking) unaffected and still the best
bit-identical win (phase4 is 62% of the time regardless of dedupe).
