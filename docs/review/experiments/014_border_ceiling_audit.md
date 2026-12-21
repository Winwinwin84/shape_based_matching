# 014 Self-match border-ceiling audit — CONFIRMED (reviewer round 2, F1)

Hypothesis (reviewer round 2, `docs/claude/ROUND2_REVIEW.md` F1): a byte-exact
template must self-match at ~100; our ~70 ceiling (notes 001/013) is a training
artifact — features within ~5 px of the crop border are extracted from a
gradient computed with `BORDER_REPLICATE` on the crop alone (blur 7×7 → Sobel
→ 3×3 vote), i.e. from pixels that do not exist in the scene, so they can
never match. Fix = train with a guard-band mask or real scene context + mask
(`mask` already exists in `shm_add_template`; no engine change).

## Audit (F435, MSVC DLL, `docs/claude/tools/border_ceiling_audit.py`)
Template `Template_F435.png` (287×228) located in `112_46_P.png` at (256,215),
mean sq-diff 0.0010 → byte-exact crop confirmed. Angle-0 training, find in the
source scene, depth 2 and depth 3 (identical results):

| training input (same pixels) | self-score |
|---|---|
| tight crop, no mask (current practice) | **70.3** |
| guard 2 / 4 / 6 / 8 / 12 px (interior-only mask) | **100.0** (all) |
| real context 12 px + mask = original rect | **100.0** |

Offsets stay within ±2 px (lattice-level) — position convention unchanged.
**CONFIRMED on F435.** Even a 2 px guard fully recovers the ceiling; depth 3
needs no larger guard on this part. Feature counts (variant 0): tight 132,
guard6 130, context+mask 135 — the mask does not starve the 128-feature budget.

## Consequence probe: DS5 v2 re-measured with context+mask training
(`docs/review/tools/p14_context_retrain.py`; context+mask = template rect
padded 12 px with real 112_46 context, mask = original rect; guard 6 as
second recipe; engine config = ds5_run's; all 150 images probed at thr 40):

| set | tight (notes 013/002) | context+mask | guard 6 |
|---|---|---|---|
| unrotated 112_46 / 28_120 / 81_163 / 209_150 / **19_142** | 70.6 / 73.1 / 71.2 / 69.7 / **68.4** | 100.0 / 99.4 / 99.3 / 97.0 / **90.4** | 100.0 / 99.6 / 99.0 / 97.3 / **89.4** |
| DS5 rotations, weakest scene min | 63.3 | **88.7** | 88.8 |
| DS5 rotations, all 150 | 7 below 65 | **0 below 80** (min 88.7) | 0 below 80 (min 88.8) |
| former 7 misses | 63.3–65.0 | **88.7–95.4** | 91.9–96.7 |

Per-scene medians (context+mask): 19_142 93.2, 209_150 97.5, 81_163 98.8,
28_120 99.1, 112_46 99.8. The reviewer's predicted effect ("true instances
~90–100, margin 25+ pts") is confirmed on real data.

## Verdict
The ~70 ceiling was a **training artifact, not an algorithm limit**. Every
margin measured against it — B3 (thin cross-instance margin), B9 (weak-instance
tail), the 63-vs-65 gate debate, the note-010 null margins — was measured with
a handicapped ceiling. With context+mask (or guard ≥2 px) training:
- the B9 weak tail disappears (min 88.7 vs confuser band ≤ 62 measured with
  the tight model — **confuser scores must be re-measured with the new recipe
  before picking a gate**; do not assume the band is unchanged);
- the note-013 grid-residual penalty (2–4 pts) is dwarfed and the 0.5° retrain
  option is moot;
- the default path is untouched (DLL unchanged; recipe is caller-side), so the
  F435 MD5 gate `3697BD25…` still holds for the legacy tight-crop path.

## Next (reviewer priority #2, not yet done)
1. Re-baseline gates with the guarded/context recipe: F435 acceptance (new MD5
   for the guarded model), HSSM (its template is also a crop — TPs scored
   30–55, same mechanism likely), Pattern02/03, null-score (010) and clutter
   (011) margins, DS6/DS7.
2. Re-measure the confuser band (scene-4 polarity, HSSM FPs) with the new
   recipe before choosing the new gate (candidate ~80).
3. Optional API convenience (opt-in export): `shm_add_template_roi` (real
   context + mask in one call) + LabVIEW wrapper recipe + USER_MANUAL.
4. Q9 follow-ups (note 013) are re-scoped: Step 1 decomposition only if a tail
   remains after re-baseline; reviewer's refine-then-rescore (2b-1) still open.

Scripts: `docs/claude/tools/border_ceiling_audit.py` (reviewer's),
`docs/review/tools/p14_context_retrain.py` (consequence probe).
Reviewer files filed under `docs/claude/` (ROUND2_REVIEW.md, tools/, patches/).
