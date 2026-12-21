# 020 Pattern02/03 + DS6/DS7 re-scored with the fixed recipe — no recall change, accuracy up

Hypothesis (from note 015): the recall-based gates (Pattern02/03 occl operating
point, DS6/DS7 accuracy sets) are unaffected by the training-recipe fix, while
score levels and sub-pixel accuracy improve. Measured same-session A/B, engine
config unchanged per dataset.

## DS6 — 288 self-rotations, EXACT GT (p18_ds67_context.py)

refine 2 + float ICP + corr, thr 60 (ds6_run config):

| recipe | miss | pos px med/p95/max | ang deg med/p95/max | score |
|---|---|---|---|---|
| tight | 0 | 0.668 / 0.880 / 3.009 | 0.158 / 0.293 / 0.382 | 69.1–72.9 |
| context | 0 | 0.804 / 0.877 / **1.290** | **0.011 / 0.043 / 0.061** | 99.3–100.0 |

Angle error improves **14×** (median), position tail error 2.3× better
(max 3.0→1.3 px). Position median is slightly worse (0.668→0.804) — recorded
honestly; the tight model's median was measured against the same lattice it was
trained on (DS6 rotates the template's own source), a mild self-favouring the
context model removes. No misses either way.

## DS7 — scale set (0.9..1.1 step 0.05 grid), EXACT GT

single angle, scale ICP on, thr 50 (p32 production config):

| recipe | miss | pos px med/p95/max | scale err med/p95/max | score |
|---|---|---|---|---|
| tight | 0 | 0.569 / 2.191 / 3.140 | 0.002 / 0.037 / 0.037 | 69.5–74.8 |
| context | 0 | 0.640 / **0.753** / **0.850** | 0.001 / **0.002** / 0.003 | 99.0–100.0 |

Scale p95 error improves **18×**; position tail 3.7× better.

## Pattern03 — 8 scenes at the occl operating point (p19_pattern0203_context.py)

blur4 template, 0..360 step 2 × 0.7..1.5 step 0.05 (3077 variants), K512,
auto_contrast 1, occlusion 50, refine 2, thr 30; GT = vdm.csv, hit 15 px/10°:

| recipe | recall | GT scores | confuser max |
|---|---|---|---|
| tight-blur (current) | **8/8** | 100.0 ×7, 90.2 (scene 6, 73% occl) | 91.4 |
| guard6-blur | **8/8** | 100.0 ×8 | 98.4 |
| context-raw (Template.png via roi export on 1.png, ROI (257,134,849,651) byte-exact, pad 12) | **8/8** | 100.0 ×8 | 97.8 |

Recall unchanged — the operating point was never score-limited (the huge 651×849
template puts a small fraction of features near the border, and the blur
softens it further). The one visible gain: scene 6 (73% occluded) GT score
90.2 → 100.0. Confuser band unchanged (scenes 7/8 confusers 82–98 remain the
known hard cases, unaffected by recipe).

## Pattern02 — 1 scene

Template.png is a byte-exact crop of Pattern022.png at (323,5). All three
recipes: top score 100.0 at the identical pose (≤0.01 px apart). No change.

## Verdict

Reviewer expectation confirmed: recall-based gates are recipe-neutral (Pattern03
8/8 everywhere, Pattern02 unchanged, DS6/DS7 zero misses), while the recipe fix
buys score-level truth (~100 on true instances) and large accuracy gains on
exact-GT sets. No gate values change on these datasets. Note: Pattern03's
Template.png has a malformed PNG user-chunk (HALCON writer) — read via PIL;
clean copy kept at %TEMP%\opencode\p03_template_clean.png.

Probes: `p18_ds67_context.py`, `p19_pattern0203_context.py`.
