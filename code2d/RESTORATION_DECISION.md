# A13 — Restoration / pre-filter evaluation and decision

Question (roadmap A13): does a restoration / super-resolution stage raise the
read rate enough to justify its latency, and should a compact SR ONNX model be
bundled?

Evidence: `shm_code_pipeline_test --sweep` on the deterministic A10 condition
set (16 frames × 10 conditions), every pre-filter applied (a) to the full
frame before the classical decode and (b) to the oracle-rectified crop, with
median latency. Raw numbers: `code2d/restoration_sweep.txt`. Station CPU,
idle machine.

## Measured totals (reads out of 160, full-frame application)

| pre-filter | reads | Δ vs none | median t/frame |
|---|---|---|---|
| none | 119 | — | ~0.33 ms |
| unsharp | 113 | −6 | ~0.65 ms |
| otsu | 116 | −3 | ~0.35 ms |
| adaptive | 114 | −5 | ~0.65 ms |
| denoise (fastNlMeans) | 118 | −1 | **~113 ms** |
| scale2 (2× up) | 119 | 0 | ~1.2 ms |
| morph_close | 121 | **+2** | ~0.40 ms |

Per-condition detail that drives the decision:

* **No pre-filter helps everywhere.** Otsu buys +8 on speckle and +4 on
  speckle_glare but loses 5 on glare; morph_close is +2 net but −1 on glare
  and speckle_glare; adaptive destroys rectified crops (0–4/16 on five
  conditions); unsharp kills low_res_x3 (6→0).
* **Denoise-class filtering is disqualified on latency alone**: 107–135 ms
  full-frame (≈300 ms on rectified crops) for −1 read.
* **Rectification itself is lossy for dot-matrix and low-res symbols** (rect
  column: dot_matrix 0/16, low_res_x3 0/16 at 320 px output) because the
  perspective resample smooths already marginal edges. The A12 pipeline only
  rectifies frames the classical full-frame decode already failed on, so this
  cannot lower the overall read rate — but it caps what the AI stage can add.
* The trained QuadNet detector (A11) already achieves the **oracle localisation
  lift (+5)**; the 36 remaining unread frames fail at *decode* level
  (speckle 2/16, low_res_x3 6/16 classical), which no cheap classical
  pre-filter fixed and which is the only remaining target for SR.

## Decision

1. **No SR/denoise ONNX model is bundled.** The measured ceiling for
   restoration on this set is small (best classical filter +2/160 = +1.25%,
   condition-specific and partly negative), while an SR ONNX stage would add
   model size (≥ the 0.7 MB detector) and ≥5–20 ms/frame on CPU for at most
   that gain — the roadmap's "include only if read-rate lift justifies
   latency" test is not met. `denoise` shows what naive restoration costs
   (100×+ latency) with negative yield.
2. **Default pre-filter stays `none`** (model package `config.prefilter`),
   matching the measured best-or-tied behaviour.
3. **The hook remains.** `apply_prefilter()` and the package-configurable
   `prefilter` name (`none|unsharp|otsu|adaptive|denoise|scale2|morph_close`)
   stay in the pipeline so a future SR or domain-specific filter can be
   dropped in without an API change; a station with a measured problem (e.g.
   heavy laser speckle) can select `otsu` per site after its own A/B.
4. **Re-evaluate on real samples** when user images arrive (A6 backlog): the
   synthetic speckle model may understate real speckle; the sweep harness can
   be re-pointed at a user manifest without code changes.
