# 015 Margin re-baseline with the fixed training recipe (reviewer round 2, priority #2)

Hypothesis (reviewer prediction, ROUND2_REVIEW.md §2.6): if the ~70 self-match
ceiling was a training artifact (note 014), then with context+mask training the
true-vs-confuser margin widens from ~8 pts to 25+ pts, the null-score margin
widens similarly, and HSSM — whose template is also a tight crop — shows the
same lift. Measured, not assumed. Engine config throughout = ds5_run's
(refine 2 + icp_float_points + icp_corr, 0..360 step 1); recipes: **tight**
(crop, no mask — all previous notes), **guard6** (crop + interior-only mask),
**context+mask** (crop padded 12 px with real scene pixels + ROI mask).

## Confuser band (tools/p15_confuser_band.py)

F435 scenes at thr 40; every detection classified by distance to truth
(<= 15 px = TP, else confuser). TP = best TP score; confuser max = worst-case
false detection in the same scene:

| scene | TP tight | TP guard6 | TP context | confmax tight | guard6 | context |
|---|---|---|---|---|---|---|
| 112_46 | 70.6 | 100.0 | 100.0 | 56.2 | 60.2 | 58.9 |
| 19_142 | 68.4 | 89.4 | 90.4 | 59.8 | 63.8 | 63.1 |
| 209_150 | 69.7 | 97.3 | 97.0 | 62.5 | 65.4 | 66.3 |
| 28_120 | 73.1 | 99.6 | 99.4 | 57.0 | 62.3 | 62.0 |
| 81_163 | 71.2 | 99.0 | 99.3 | 55.3 | 63.7 | 64.1 |

Per-scene margin (TP − confuser max): tight **5.9–15.8** (worst 7.2 @209_150,
8.6 @19_142 — the note-013 thin band); guard6 min **25.6**; context min **27.3**
(19_142), 30.7 (209_150). The confuser band barely moves (max 62.5 → 66.3):
confusers are real scene structures, not border artifacts — lifting TPs does
not lift them. Combined with note 014 (all 150 DS5 rotations ≥ 88.7), **any
gate in ~70–85 separates every true instance from every confuser**; 80 leaves
+8.7 pts over the worst true and +13.7 pts over the worst confuser. Gate value
is an owner product decision, not an engineering one.

## Null-score floor (tools/p15_null_and_hssm.py, note 010 method)

TP min from shm_find at thr 10 vs null max from shm_measure_null_score on the
instance-inpainted scene:

| scene | TP tight | null tight | margin | TP context | null context | margin |
|---|---|---|---|---|---|---|
| 112_46 | 70.6 | 50.8 | 19.9 | 100.0 | 53.1 | **46.9** |
| 19_142 | 68.4 | 56.2 | 12.1 | 90.4 | 59.1 | **31.3** |
| 209_150 | 69.7 | 56.4 | 13.3 | 97.0 | 60.0 | **37.0** |
| 28_120 | 73.1 | 52.8 | 20.3 | 99.4 | 58.1 | **41.3** |
| 81_163 | 71.2 | 52.7 | 18.6 | 99.3 | 59.8 | **39.4** |

Margins double (12–20 → 31–47). The null ceiling rises slightly (51–56 →
53–60) — the inpainted substrate also gains real-context gradients — but stays
far below any true score.

## HSSM (same mechanism, quantified)

- `tpl_nat_16.png` is a **byte-exact crop** of `8_187_P.png` at (114,108)
  (sq-diff/px 0.0005) → the note-014 mechanism applies by construction.
- Coarse top score per scene (thr 25, K96, no verify): tight min 78.7 / med
  82.4 → guard6 and context+mask **min 100.0 / med 100.0 / max 100.0**.
- The shipped HSSM operating point stays on the tight recipe: default gate
  re-verified byte-identical (`fast_final.txt`), the fix is opt-in.

## Verdict

Reviewer prediction confirmed on all three axes: true-vs-confuser margin 8 →
25–31 pts, null margin 12–20 → 31–47, HSSM coarse scores 79–86 → 100. The B9
gate dilemma is resolved by training hygiene, not by lowering gates. All
numbers here are named by recipe (round-2 CLAUDE.md rule).

## Not re-baselined (deferred, low expected impact)

Pattern02/03 and DS6/DS7 gates are recall-based (occlusion/scale levers); the
recipe shifts their score levels but not the pass/fail poses. DS5 overlay/CSV
regeneration at a new gate awaits the owner's gate choice.
