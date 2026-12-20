# 007 Sub-pixel centroid estimator (P3.3) — shipped opt-in; spread premise PARTIALLY REFUTED

Hypothesis under test (reviewer P3.3): the refine-1 parabola fits 3 response
samples at stride T; on a spread response (blurred/rounded parts) the vertex
is biased -> replace with a fine rescan (5x5 exact evaluations) or always run
ICP. Expected: refine-1 median (1.48 px on DS6) drops materially.

Pre-checks changed the plan:
- The reviewer's own gate ("measure pixel-locking first") was already done in
  P0.1: no pixel-locking, no phase bias.
- A per-angle systematic-bias decomposition of DS6 (new analysis this note):
  refine-0 per-angle |bias| 2.11 px, refine-1 1.38 px, refine-2 0.75 px
  (0.66 with float points). The refine-1 bias is dominated by **lattice
  quantization** (the 4 DS6 phases span 1 px of a 4 px lattice, so per-angle
  means cannot average it out) - not by parabola spread bias.
- The reviewer's fine rescan costs 25 extra localSimilarity16 evaluations per
  candidate (~2 us each): +78 s at the flood operating point's 1.57 M
  candidates, or a new response-map subsystem if restricted to returned
  matches. The alternative "just always run ICP" already exists: refine mode 2
  (0.66 px vs 1.41 px median - 2.2x better).

What was implemented instead: the **pedestal-subtracted centroid** of the
already-computed 16x16 response map (5x5 window around the peak, pedestal =
window mean, integer sums -> exact and deterministic, zero extra similarity
evaluations). Mathematically unbiased for any symmetric response regardless of
spread, i.e. it removes exactly the part of the hypothesis that is real.
New opt-in `shm_set_subpixel_estimator(handle, 0|1)` (0 = parabola = default
= bit-identical); applies to refine 1 and to the refine-2 ICP seed; falls back
to the parabola at map edges. Detector member + re-applied after shm_load /
shm_clear like the other search-time knobs.

## Measurement (DS6, 288 self-rotations, exact GT, `docs/review/tools/p33_ds6.py`)

| config | pos med | pos p95 | pos max | per-angle |bias| med |
|---|---|---|---|---|
| refine 1, parabola | 1.476 | 2.776 | 3.672 | 1.379 |
| refine 1, centroid | **1.412** | **2.663** | **3.324** | 1.358 |
| refine 2 + float pts, parabola seed | 0.655 | 1.284 | 3.460 | 0.664 |
| refine 2 + float pts, centroid seed | 0.655 | **1.184** | **3.324** | 0.662 |

Consistent small improvement, never worse on any statistic. The per-angle bias
barely moves (1.38 -> 1.36): confirming the residual is quantization + the
rotated-variant bbox rounding, NOT estimator spread bias. So: **shipped, but
the reviewer's spread-bias premise is only a minor contributor** - the honest
headline is "free -4..8% tail, and the big refine-1 number is the lattice,
use refine 2 for accuracy".

## Regression (default path bit-identical)

shm_test ALL PASSED; shm_stress **297/297** (new [subpixest] 10 checks:
contract, GT hit, count unchanged, 5-repeat determinism, mode-0 restore
bit-identical); F435 MD5 `3697BD259FD93424E5908782F1C9F0F8` unchanged;
HSSM 90/90 + 0 FP byte-identical (p50 stripped). Zero cost by construction
(estimator branch only runs when opted in; default path identical code).

Remaining accuracy frontier (documented, not built here): the rotated-variant
crop bbox is computed from int-rounded features, so ALL refine modes inherit
~0.5 px of per-angle anchor bias; fixing it means float-aware tl/anchor book-
keeping (P3.4 candidate). Scale refinement (P3.2 similarity-ICP) untouched.
