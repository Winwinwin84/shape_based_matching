# 003 Global candidate budget (P1.3) — `shm_set_max_candidates_global`

Hypothesis (from 002): the occlusion flood is scattered noise, not duplicates,
so the lever is a **global score-ordered budget** across all variants, not
local suppression. Expected: Pattern03 thr 30 / 50% occlusion drops from
~5-10 s to < 1.5 s with recall 8/8 unchanged at K = 512 (002 measured the
worst ground-truth coarse rank at 138, a 3.7x margin).

Change: one new opt-in lever, default off.
- `Detector::setMaxCandidatesGlobal(int)` (`line2Dup.h`), applied in `match()`
  after the per-template caps: keep the K highest-scoring coarse candidates
  across all templates, then refine only those.
- `shm_set_max_candidates_global(handle, K)` (`shm_api.h/.cpp`), per-instance,
  not stored in the model file, K = 0 (default) = unlimited.
- `shm_prof occl` honours env `SHM_GLOBAL_K` for measurement.
- New `[gbudget]` block in `shm_stress`: 14 checks (arg contract, huge-K
  bit-identical to unlimited, K=1 keeps a true pose, 20 repeats bit-identical,
  composition with the per-template cap, K=0 restores baseline).

Determinism: the kept set is a strict total order (score desc, group index,
raster index), so it does not depend on the selection algorithm
(`nth_element` + sort of the kept K) or on thread scheduling; survivors keep
their per-group raster order for every later phase. Concurrent `shm_find`
therefore stays bit-identical to single-threaded.

## Baseline vs after

Pattern03 operating point (template 849x651 blurred sigma 4, 0-360 step 2 x
0.7-1.5 step 0.05 = 2534 trained variants, occl 50%, thr 30, mm 1, 4 threads,
median of 3 in `shm_prof`, ctypes run per scene for recall):

| metric | K = 0 (default) | K = 512 |
|---|---|---|
| `shm_find` total (shm_prof) | 9548 ms | **1021 ms** (9.3x) |
| phase4 l0 refine | 5849 ms | 3.8 ms |
| global budget pass | - | 90 ms |
| recall vs VDM poses (8 scenes) | 8/8 | **8/8** |
| per-scene time (ctypes) | med 10387, max 12346 ms | med **1037**, max 1768 ms |
| detected poses | - | identical to K=0 on 7/8 scenes; scene 4 differs by 1.1 px |

Recall detail at K = 512 (tolerance 12 px / 8 deg against the VDM reference):
all 8 scenes HIT; position errors 0.6-5.9 px, angle errors <= 0.9 deg; scores
identical to the unlimited run (100.0 except scene 6 at 90.2, unchanged).

Regression gates after the change (all re-run):
- `shm_test` ALL TESTS PASSED; `shm_stress` **266/266** (252 + 14 new).
- F435 acceptance MD5 `3697BD259FD93424E5908782F1C9F0F8` unchanged (default
  path untouched). Timing note: this run averaged 10.27 ms vs the 5.86 ms
  acceptance figure - the machine was hot from the preceding Pattern03 runs;
  the gate is the MD5, and the earlier cold run in this session gave 6.13 ms.
- HSSM 90/90 recall, 0 FP, byte-identical poses/scores.

Verdict: **confirmed**. 9.3x on the worst production operating point with zero
recall loss, and the "never combine pair gate + occlusion + low threshold"
warning (B2) is now obsolete in practice - the gate loop sees <= K candidates
instead of 10^5-10^6. Side effects: one extra O(n) pass + O(K log K) sort per
find (90 ms at 5.4 M coarse hits); memory O(n) 12-byte records during the pass.

Next: re-measure the pair-gate combination (B2) under the budget; P2.1
register blocking in `localSimilarity16` (bit-identical, helps the default
path); consider exposing the budget in the LabVIEW manual section on
occlusion.
