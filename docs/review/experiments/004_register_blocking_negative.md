# 004 Register-blocked `localSimilarity16` (P2.1) — NEGATIVE, reverted

Hypothesis (reviewer P2.1, from code reading): the AVX2 accumulation loop in
`localSimilarity16` (`line2Dup.cpp`) keeps 16 u16 row-accumulators in a 512-byte
stack buffer because 16 YMM accumulators + the loaded vector do not fit in
registers, so every feature read-modify-writes 512 B of stack and the loop is
store-forwarding limited. Processing the 16x16 map in two halves of 8 rows
keeps 8 accumulators in registers; expected: phase4 (l0 refine) drops >= 1.5x
on the Pattern03 flood operating point, bit-identical.

Change tested: the AVX2 branch rewritten as two 8-row passes over the feature
list with 8 register accumulators each (scalar fallback untouched). Each
accumulator lane adds the same values in the same order, so bit-identity was
expected and verified.

## Bit-identity: CONFIRMED

With the change built: `shm_test` ALL PASSED; `shm_stress` 266/266; F435
acceptance MD5 `3697BD259FD93424E5908782F1C9F0F8` unchanged; HSSM 90/90 + 0 FP
with poses/scores byte-identical to the pre-change run (after stripping the
`p50=` timing field). The change was safe - it just did not help.

## Timing: NO MEASURABLE GAIN

Two-DLL A/B (both variants built from the same tree, loaded by one ctypes
harness, runs **alternated in the same session** to control thermal drift;
`docs/review/tools/p21_time.py`):

Flood operating point (Pattern03 scene 1, 2534 variants, occl 50%, thr 30,
K global budget OFF, 21 finds per variant):

| run order | variant | median | p95 |
|---|---|---|---|
| 1st | P2.1 | 5487 ms | 5603 ms |
| 2nd | base | 5894 ms | 6124 ms |
| shm_prof reps=3 | base | phase4 3489 us/cand-find | total 5886 ms |
| shm_prof reps=3 | P2.1 | phase4 3533 us | total 5896 ms |

The ctypes pair favoured P2.1 by 7%; the shm_prof pair (opposite order) showed
0%. Both harnesses showed the *first* run faster - a clock/thermal artifact,
not a code effect. Net: **phase4 unchanged within noise**.

Default path (F435 acceptance config, 5 alternating base/P2.1 pairs x 25
finds, medians): base 5.84 / 5.63 / 5.34 / 5.25 / 5.39 ms vs P2.1
5.77 / 5.30 / 5.70 / 5.10 / 5.10 ms. <= 2%, inside run-to-run noise (and the
default path barely reaches this function: cap 16 x 11 templates).

Trap noted on the way: an apparent 1.8x phase4 gain (5849 -> 3241 us) measured
across sessions earlier the same day evaporated under same-session A/B - the
machine state differed. P0's measurement-hygiene lesson applied back to us;
all numbers above are same-session alternating.

## Why the hypothesis fails on this CPU

Per refined candidate the loop must read nfeat x 16 rows x 16 B from the tiled
response memories (strided by the tile width) - hundreds of KB per candidate,
L2/L3-resident. That load traffic is the floor and is identical in both
versions. The accumulator RMW it was meant to fix lives in a 512 B L1-resident
stack buffer with 16 independent row chains, so store-forwarding latency is
hidden by ILP on Zen 4 (Ryzen 7940H, /arch:AVX2 confirmed on). Removing the
RMW cannot beat the loads; the doubled feature-list walk (bounds checks x2)
costs about what the RMW did.

## Verdict

**Negative result; change reverted** (same disposition as the B1 geometric
skip). Nothing shipped; tree is back at d88908c behaviour with all gates
re-passed. The reviewer's [code] claim was accurate about the code shape but
the predicted bottleneck did not reproduce on this microarchitecture. If a
future target machine is Intel-with-narrow-store-forwarding, the patch is in
this note's history and bit-identity is already proven.

Next micro-lever with real traffic behind it: P2.2 (drop `Match`'s
`std::string` from the hot candidate vectors - allocation + copy traffic,
which the profile does show), or move to accuracy work (P3.1 float model
points for ICP).
