# 005 `Match` without `std::string` (P2.2) — shipped, 1.21x at the production point

Hypothesis (reviewer D3, [code]): every hot candidate is a `Match` carrying a
`std::string class_id` (64 B object, SSO copy ctor/dtor per construction and
per vector copy: coarse push, per-template cap, multi-patch sub-copies, final
insert, sort/unique). 5.4 M coarse hits x several copies is pure memory
traffic. Expected: bit-identical; gain concentrated where candidate *count*
dominates (the coarse scan), which after P1.3 is the bulk of a K=512 find.

Change (representation only, no new API):
- `Match::class_id` is now `const std::string *` pointing at the class-name
  KEY inside `Detector::class_templates` (a `std::map`: keys are stable for
  the model's lifetime and unique per class). `Match` becomes a trivially
  copyable 40 B POD; construction stores a pointer, copies are memcpy.
- `operator==` compares the pointers: pointer equality IS string equality
  here (same class -> same key address), so `unique()` dedup is unchanged.
- `coarseSearchTemplate` takes the pointer; `Group` stores it; `shm_find`
  dereferences at its two read sites (with a null-guard folded into the
  existing defensive class lookup).
- The pointee outlives consumption: shm_find holds the handle's shared lock
  while reading the returned matches; shm_add_template/shm_clear/shm_load
  take the unique lock, so no find can observe a moved-from map.

## Bit-identity: CONFIRMED

shm_test ALL PASSED; shm_stress 266/266; F435 acceptance MD5
`3697BD259FD93424E5908782F1C9F0F8` unchanged; HSSM 90/90 + 0 FP, poses/scores
byte-identical to the accepted run (p50 stripped); Pattern03 recall 8/8 at
both K=0 and K=512 with unchanged poses.

## Timing (same-session two-DLL alternating A/B, `docs/review/tools/p21_time.py`,
21-run medians per mode, order reversed between pairs)

| operating point | base (d88908c) | P2.2 | gain |
|---|---|---|---|
| F435 default path (25 finds x 4 runs) | med 5.45 / 5.33 ms | med 5.89* / 5.37 ms | none (noise) |
| Pattern03 occl K=0 (21 finds) | med 5567 ms, p95 5711 | med 5264 ms, p95 5401 | **1.06x** |
| Pattern03 occl K=512 (21 finds x 2 pairs) | med 489.7 / 475.8 ms | med 395.7 / 398.2 ms | **1.21x** |

*first-run outlier; F435 barely reaches the hot path (cap 16 x 11 templates).

The gain lands exactly where the model predicts: at K=512 the coarse scan
(5.4 M Match constructions + the budget pass copying them) is ~45% of the
find, and every Match movement got cheaper; at K=0 the same absolute saving
(~300 ms) is diluted by the unchanged phase4 refine cost. Combined with P1.3,
the Pattern03 flood operating point now runs 9548 ms (original) -> ~400 ms.

## Verdict

**Confirmed and shipped.** Unlike P2.1 (where the predicted bottleneck did not
exist), D3's traffic was real: removing 24 B + ctor/dtor per candidate copy
moved the K=512 point by 19%, consistently across run orders. No new lever,
no stress block needed (representation change; the 266 checks + four gates
cover it).

Next: P3.1 float model points for ICP (accuracy, opt-in - refine-2 output
moves), or P2.3-style follow-up: the budget pass still copies Match records
into its 12 B Glob vector - could index instead. Diminishing; prefer accuracy
work.
