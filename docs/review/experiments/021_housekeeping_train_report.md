# 021 Housekeeping bundle — 360° dedup, train-completeness report, C4190, PROF_DUMP arity, dead assert

Five targeted cleanups from the round-2 backlog (no big refactor — bit-identical
rule). One shared question per change; all gates re-run after the bundle.

## 1. Duplicate 360° angle variant (make_angles)

Hypothesis: training 0..360 step s trains a variant at 360° that is a
byte-identical duplicate of 0° (rotation by a full turn), so dropping it
changes no result while saving one full variant of train + search time.

Evidence: no detection in any gate ever reported angle >= 359° (DS5 v3
results.csv: 0 rows with det_angle >= 359), and after the fix every gate is
bit-identical (below). `make_angles` now drops the endpoint when the trained
span is a multiple of 360° (1e-3 deg tolerance, both signs of extent).
Verified (`p20_train_report.py`): 0..360/1 → 360 variants (was 361), 0..360/2
→ 180, 10..-350/45 → 8, non-wrap 0..90/30 → 4 untouched. F435 production grid
(361 angles × 5 scales) trains 1800/1800 — no silent failures there.

## 2. Silent scale-training failures → shm_get_train_report

CLAUDE.md round-2 rule: "any variant/scale/feature that fails to train must be
reported to the caller." `shm_add_template`/`shm_train_from_samples` return
SHM_OK if ≥1 variant trained; per-variant extraction failures were invisible.
New export `shm_get_train_report(handle, class_id, &expected, &trained)`:
expected = angles×scales requested at train time, trained = actually built;
`trained < expected` exposes degraded coverage. Models restored by `shm_load`
report the loaded count for both (provenance not stored in the file).

Repro (p20 + stress [trainreport]): synthetic square, scales 0.05..1.0 step
0.95 → SHM_OK, expected 2 trained 1 (the 0.05 variant shrinks the part below
the feature floor and is skipped). Corner-mask variant of the repro failed
training entirely (rc=-3) — mask semantics reject it; the scale-grid case is
the canonical silent path.

## 3. C4190 warning

`quantize_scene` is `static` (internal linkage, no C caller possible) but sits
inside the file-wide `extern "C"` block, so MSVC warns it returns cv::Mat "with
C linkage". Suppressed with a scoped `#pragma warning(disable : 4190)` around
the function, with the rationale in a comment. No code change.

## 4. PROF_DUMP arity mismatch (shm_prof.h)

The SHM_PROFILE-off branch defined `PROF_DUMP(phase,x,y,tid,score)` (5 args)
while the on-branch takes 7 (added tl_x/tl_y for the P0.2 dump). Any 7-arg
call site therefore failed to compile in a default build — the profiler toggle
was broken. Off-branch is now variadic: `#define PROF_DUMP(...)`. No code
change in the default build (macro expands to nothing either way).

## 5. test.cpp dead asserts

`assert(img.isContinuous())` immediately after `.clone()` (two sites) — clone()
always yields a continuous Mat, so the check could never fire. Replaced with a
comment stating the invariant (the detector requires continuity). test.cpp is
upstream sample code, not built by CMake.

## Gate results after the bundle (same session)

| gate | before | after |
|---|---|---|
| F435 detection MD5 | 3697BD259FD93424E5908782F1C9F0F8 | identical |
| HSSM | 90/90 TP, byte-identical to fast_final.txt | identical (byte-compare True) |
| shm_test | ALL PASSED | ALL PASSED |
| shm_stress | 364/364 | **377/377** (new [trainreport] block: 13 checks) |
| DS5 v3 (context, gate 75) | 150/150, 0 FP, pos med 0.72 p95 2.03, ang med 0.09 p95 1.02 | identical numbers |

## Verdict

All five land with zero default-path behavior change (proven bit-identical on
F435/HSSM/DS5). The 360° dedup is the only change that touches the default
training path; it removes a pure duplicate and every gate is bit-identical.
`shm_get_train_report` is additive (new export, opt-in query). Next: nothing
blocked by this note; remaining backlog is the deferred P5 limits only.

Probes: `p20_train_report.py`. Stress block: `[trainreport]`.
