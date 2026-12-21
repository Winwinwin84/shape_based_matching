# CLAUDE.md — working agreement for agents on shm.dll (pattern matching)

Read this first, then `docs/claude/PATTERN_MATCHING_IMPROVEMENT_PLAN.md`
(the analysis + prioritized roadmap) and `docs/review/03_BOTTLENECKS_AND_LIMITATIONS.md`.

## Mission
Make `shm.dll` (LINE-2D / shape-based matching, flat C ABI, LabVIEW consumer)
faster, more accurate and better calibrated **without ever moving default
behaviour**. Every improvement is measured before it is claimed.

## Non-negotiable rules (from the project's own constraints)
1. **Default path is bit-identical forever.** F435 detection MD5
   `3697BD259FD93424E5908782F1C9F0F8` and HSSM 90/90 + 0 FP with byte-identical
   poses/scores must hold after every commit. New behaviour = new opt-in
   setter, persisted in the model file only if it is a model property.
2. **Pure speed-ups must be proven bit-identical** (same MD5) and can then ship
   on the default path. Behavioural changes (pruning, new scoring, NMS) are opt-in.
3. **Thread safety + determinism:** concurrent `shm_find` on one handle must
   equal single-thread results bit-for-bit (`shm_stress [determinism] [threads]`).
4. **ABI:** x64 `__stdcall`, `/MT`, no exception crosses the boundary,
   every export is a try/catch shell returning `SHM_ERR_*`. Never change an
   existing export's signature; add new exports; document in `shm_api.h`.
5. **No claim without numbers.** Each change ships a before/after table
   (same machine, same dataset, >= 20 runs, report median and p95) in
   `docs/review/experiments/NNN_<name>.md`.
6. Each new feature adds a `[block]` to `shm_stress` (target stays 100% pass;
   current 252/252 only grows) and updates `USER_MANUAL.md` + `labview/README.md`.
7. Test datasets follow [docs/review/TEST_RULES.md](docs/review/TEST_RULES.md):
   `Template\` + `result\` (overlays only) + root-level `results.csv` naming its
   training recipe; runners in `docs/review/tools/` write exactly those paths.

## Loop for every change
1. State a **falsifiable hypothesis** with an expected number
   ("phase4 drops >= 2x on Pattern03 thr 30, recall unchanged").
2. Run baseline: `shm_test`, `shm_stress`, `shm_prof`, dataset gates. Save output.
3. Make the smallest change. One lever per commit.
4. Re-run everything. If MD5/recall/FP moved on the default path: revert or
   move the change behind an opt-in flag.
5. Write the experiment note (hypothesis, numbers, verdict, what you'd try next).
   **Negative results are recorded too** (see the removed geometric skip in B1).

## Build/test commands
```
cmake -S . -B build
cmake --build build --config Release --target shm shm_test shm_stress shm_prof
build/Release/shm_test      # must print ALL TESTS PASSED
build/Release/shm_stress    # must print 252/252 (or more)
build/Release/shm_prof occl 50 30
```
Test images (F435, HSSM, Pattern02/03, DS5, DS6, DS7) are local production data, not in git.
If they are missing, say so and use synthetic fixtures; never fabricate numbers.

## Do-not list
- Do not tune thresholds against a single dataset and call it a fix.
- Do not reintroduce post-hoc geometric pruning under occlusion (proven 0 skips).
- Do not combine `shm_set_verify_pairs` + occlusion + low threshold until the
  flood-reduction work (Plan §P1) lands.
- Do not add atomics/first-wins parallelism; use disjoint outputs + canonical sort (Plan §Q7).
- Do not change scoring semantics on the default path (score = (4m+3a)*100/(4t)).
- Do not touch LabVIEW-facing signatures without updating `labview/README.md`.

## Where the real levers are (summary; details in the Plan)
1. Candidate *flood* (not geometry) drives B1/B2: dedupe before refine and before gates.
2. Bit-identical micro-optimisations of `localSimilarity16` (register blocking) and `Match` (no std::string in hot vectors).
3. Accuracy: float model points for ICP, similarity-ICP (scale), self-rotation test to separate algorithm error from instance variation.
4. Calibration: clutter/contrast as a *separate* output, not folded into score.

## Round-2 additions (reviewer round 2, after note 014)
- Before calibrating thresholds or claiming a "structural" score ceiling, run the self-match audit:
  a byte-exact source must score ~100 at its own pose. A lower ceiling is a bug until proven otherwise.
- Train templates with real context + mask (or a guard band >= quantization support radius);
  never train from a tight crop that has no scene pixels beyond its border (see docs/claude/ROUND2_REVIEW.md F1, confirmed in note 014).
- Every gate/threshold/margin number must name the training recipe it was measured with (tight / guard / context).
- Prefer algorithmic-count hypotheses (candidates per phase) over micro-architecture hypotheses; the latter need a same-session A/B before any code is kept.
- Silent degradation is a bug: any variant/scale/feature that fails to train must be reported to the caller.
