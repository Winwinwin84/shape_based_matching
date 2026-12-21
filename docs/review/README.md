# Review pack — shm.dll shape-matching project

This folder is written for reviewers (and their coding agents) to get full
context in one sitting: what the project is, what has been built and measured,
and where the real bottlenecks and open questions are.

Read in order:

| file | contents |
|---|---|
| [01_PROJECT_OVERVIEW.md](01_PROJECT_OVERVIEW.md) | what shm.dll is, hard constraints, architecture, API surface, how to build & test, datasets, competitive position |
| [02_WHAT_WE_BUILT.md](02_WHAT_WE_BUILT.md) | the work done so far, every feature with its measured numbers, the acceptance gates |
| [03_BOTTLENECKS_AND_LIMITATIONS.md](03_BOTTLENECKS_AND_LIMITATIONS.md) | honest measured limitations + the specific questions we want advice on |
| `experiments/` | one note per change/investigation (001–022): hypothesis, before/after numbers, verdict — including negative results |
| [TEST_RULES.md](TEST_RULES.md) | binding layout/overlay/CSV conventions for every test dataset (folder layout, jpg rules, recipe-named results) |
| [../claude/ROUND2_REVIEW.md](../claude/ROUND2_REVIEW.md) | reviewer round-2: finding F1 — the ~70 self-match ceiling is a training artifact; **confirmed on F435 by note 014** |
| `tools/` | dataset builders + runners (DS5 real-instance rotation set, DS6/DS7 exact-GT sets) and the per-experiment harness scripts |

Suggested way to review with a coding agent:

1. Give your agent `shm_api.h` (the full contract, every function documented)
   plus these four files. `line2Dup.cpp` is the algorithm core (~2.5k lines),
   `shm_api.cpp` the pipeline layer, `icp_refine.cpp` the pose refinement.
2. Build targets of interest: `shm` (the DLL), `shm_test` (acceptance),
   `shm_stress` (252-check robustness suite), `shm_prof` (phase profiler).
3. The questions that most need outside insight are numbered **Q1–Q9** in
   `03_BOTTLENECKS_AND_LIMITATIONS.md`.

Note: the test *images* (F435, Bitmap_HSSM, Pattern02/03, DS5, DS6, DS7) are production
data and are not in this repo; the docs state each dataset's size, metrics and
the numbers we get, which is enough to reason about the results.
