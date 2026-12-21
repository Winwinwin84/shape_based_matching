# Round-2 review (reviewer: Claude) — after notes 001–013, B9/Q9

Inputs read: `docs/review/*` (01–03, README), experiments 001–013, `docs/claude/*` status section,
`line2Dup.cpp` hot paths, `icp_refine.h`, DS5 v2 results as quoted. **Not** available to me: your production images,
the Windows build, `shm_test` / `shm_stress` (they include `windows.h`).

Epistemic tags: **[run]** = I ran it in my sandbox; **[docs]** = taken from your notes; **[inference]** = reasoning, not yet measured.

---
## 0. TL;DR
1. Your agent's loop (hypothesis → same-session A/B → revert if flat) worked. It refuted two of my round-1 calls (below). Keep it.
2. **New, probably the most valuable finding: a byte-exact self-match should score ~100, yours scores ~70. [run + inference]**
   On upstream test images, byte-exact **tight crops** self-match at **20.7–96.0 (median 78)**; the *same pixels* trained with a
   guard band or with real context + mask score **exactly 100.0 in 12/12 cases**. Likely cause: template features near the crop border are
   extracted from a gradient computed with `BORDER_REPLICATE` (blur 7×7 → Sobel → 3×3 majority vote), i.e. from pixels that do not exist in the scene.
3. If the audit confirms it on F435, then B3 (thin margin), B9 (weak-instance tail), the gate choices (65/70), and the null/clutter margins
   were all measured against a **handicapped ceiling (~70 instead of ~95–100)**. Fix that *before* touching scoring (Q9a) or lowering the gate to 63.
4. The fix needs **no engine change** (`mask` already exists) and keeps the default path bit-identical.
5. Q9 answer: audit first → decompose the weak-instance loss → then (b′) *rescore at the refined angle on the fly* beats retraining at 0.5°; (a) per-feature magnitude weighting is the wrong tool.

---
## 1. Scorecard of my round-1 predictions vs your measurements
| my call | verdict | what your data says |
|---|---|---|
| D1: flood = duplicates, local-max NMS gives ≥10× | **WRONG** | note 002: dup ratio 1.6–1.8×; flood is scattered noise |
| Q2: global score-ordered budget, sized from recall-vs-K | **RIGHT** | note 003: 9548 → 1021 ms (9.3×), 8/8 recall at K=512 |
| P2.1 register-blocked `localSimilarity16` ≥1.5× | **WRONG** | note 004: 0% — I over-trusted a store-forwarding story; L2/L3 load traffic is the floor on Zen 4 |
| D3 `std::string` in `Match` | shipped (note 005) | |
| P3.1 float ICP points | shipped | |
| P3.3 pixel-locking suspected | **premise refuted** | note 001: parabola frac histogram is flat |
| ICP integer target causes 0.65 px bias | **refuted**, but "better correspondences" fixed the **rejection tail** (263→287/288) | note 012 |
| Q5 similarity ICP; coarse grid + ICP beats fine grid | **CONFIRMED** | note 009 (scale err 0.0125→0.0016) |
| Q8 clutter as separate axis | **CONFIRMED** on HSSM | note 011 (confuser removal 26.7%→55.5% at zero TP loss) |
| Q4 null-score calibration | **partial** | works on clean background (F435), cannot work on HSSM substrate |
| DS5 "instance variation dominates" | **retracted by you** (wrong source images) | correct to retract; DS6 0.72 px / 0.037° stands |

Lesson I'd keep in the plan: code-reading hypotheses about CPU micro-behaviour (P2.1) are the least reliable class; algorithmic-count hypotheses (budget) are the most reliable.

---
## 2. Finding F1 — the self-match ceiling

### 2.1 The anomaly in your own numbers [docs]
- note 013: the template's **byte-exact source** scores **70.6** unrotated, **71.0** median over 30 rotations. note 001: "same-instance rotated scores only 69–73 … structural".
- For LINE-2D at level 0 with exact registration, every template feature finds its own bin inside its spread block ⇒ credit 4 each ⇒ **score 100**. (Translation misregistration inside the lattice cell costs nothing, because the T-spread is one-sided and the block condition `0 ≤ s−p ≤ T−1` does not depend on the feature.)
- So 30% of the score is lost *even with zero misregistration and zero rotation*. "Structural" is too quick an explanation. Something makes ~30% of the 128 template features unmatchable by their own scene.

### 2.2 Evidence from my sandbox [run]
Built your branch with GCC (needed small portability patches — see §6), `-mavx2 -mfma`, took 12 130×130 crops (3 upstream test scenes, 4 highest-edge-density crops each), trained angle-0-only, `num_features=128`, searched the *same scene*:

| training input (identical pixels) | score min / median / max (12 crops) |
|---|---|
| tight crop, no mask (current practice) | **20.7 / 78.5 / 96.0** |
| tight crop + interior-only mask, guard 4, 6 or 8 px | **100 / 100 / 100** (12/12) |
| crop padded with 12 px of **real scene context** + mask = original rect | **100 / 100 / 100** (12/12) |

Position convention is unchanged (offsets ±1–3 px without ICP, same as tight). Reproduce: `docs/claude/tools/border_ceiling_demo_linux.py`.

### 2.3 Mechanism [code + inference]
Template extraction runs `GaussianBlur(7×7, BORDER_REPLICATE)` → Sobel → bin → 3×3 majority vote on the **crop alone**. Within roughly 5 px of the crop border (3 blur + 1 Sobel + 1 vote) the orientations differ from what the scene produces at the same pixels. `line2Dup.cpp` already knows this radius for scene patches (`margin = 6 // quantization support radius (blur+sobel+vote)+1`). A tight crop puts the part outline *at* the border, so a large share of the 128 features (chosen by gradient strength) sit in that ring. They are wrong in **every** scene, which is why:
- rotation costs ~0 (note 013 #1), interpolation method doesn't matter, every instance has the same ~70 ceiling;
- the margin to confusers (≤62) is 8–10 points even for perfect instances.

### 2.4 Caveats (be sceptical of me)
- My images are upstream test images, not F435; my build is GCC, not your MSVC DLL. I reproduced the **mechanism**, not your number.
- Maybe your production template path differs (e.g. blur applied elsewhere, multi-sample voting). The audit below decides this in an hour.
- Guarding removes features: fewer features → coarser score granularity; check `num_features` is still reached.

### 2.5 Decisive experiment (≈1 h, no engine change)
`python docs/claude/tools/border_ceiling_audit.py --dll shm.dll --scene 112_46_P.png --template Template_F435.png`
(locates the crop in the scene, trains tight / guard 2,4,6,8,12 / real-context+mask, prints score + offset.)
- **Confirmed** (tight ≈70, guard/context ≥90): go to §2.6.
- **Not confirmed** (all ≈70): record as experiment 014 negative; then the 30% loss is elsewhere → next probe is per-feature credit at the exact GT pose with `shm_score_visualization` (histogram of 4/3/0; plot unmatched features vs distance-to-border and vs template gradient magnitude).
Also run it with `--depth 3`: coarse levels widen the contaminated ring (≈ 2× per level), so the needed guard grows; check coarse recall, not only the final score.

### 2.6 If confirmed — what to do
1. **Training hygiene, zero engine change:** LabVIEW wrapper builds the mask (guard ≈ 6 px at depth 2, ≈ 12 at depth 3 — verify) or, better, passes **real context + mask**.
2. **API convenience (opt-in, new export):** `shm_add_template_roi(handle, full_image, step, roi, pad, …)` — pads with real pixels, masks to ROI. Makes the right thing the easy thing for LabVIEW users who currently pass a drawn-ROI crop. Default `shm_add_template` unchanged ⇒ F435 MD5 `3697BD25…` unchanged.
3. **Re-baseline everything that used the old ceiling** (new notes, new gates — keep the old MD5 gate for the legacy path): F435 acceptance (new MD5 for the guarded model), DS5 v2 (143/150 → ?), null-score (010: margins 12–20 → ?), clutter AUCs (011), HSSM, Pattern02/03, DS6/DS7, ICP accuracy (features near the border no longer bias ICP — may also shift the 0.65 px floor, §4).
4. **Expected effect [inference]:** true-instance scores ~90–100 instead of ~70; confuser band (≤62, dominated by chance structure) mostly unchanged ⇒ margin 25+ pts instead of 1–10. The weak-instance tail (B9) probably disappears at gate ≈ 80 without any gate-63 compromise. Measure; don't assume.
5. Interaction to test: HSSM TPs score 30–55 at thr 25 — same mechanism may apply (its template is also a crop).

---
## 3. Q9 — where to attack the weak-instance tail (after F1)
Do them in this order; each has a cheap decisive test.

**Step 0 — F1 audit/fix** (above). Re-measure B9 afterwards. Everything below is conditional on a tail that remains.

**Step 1 — decompose the loss on the weak instance (`19_142`) [≈½ day].** For the 7 misses (and 7 strong-instance controls) take `shm_score_visualization` at the found pose and classify each unmatched template feature as
(i) scene quantized byte == 0 at the feature (scene gradient below the weak threshold / failed 3×3 majority vote), or
(ii) scene byte ≠ 0 but wrong bin (±2 or more).
- (i) dominant ⇒ **scene-side threshold problem** → Step 2a.
- (ii) dominant ⇒ **geometry/grid residual** → Step 2b.
Note 013 already says weak edges lose 2–4 pts from the 0.5° residual while strong ones don't: this is consistent with weak edges having a 1-px-wide supported ridge (no redundancy inside the spread block), but it is still only consistent, not shown.

**Step 2a — scene-side adaptive weak threshold (instead of Q9a magnitude-weighting).**
Don't weight credit by magnitude: it breaks the u8 LUT / linear-memory design and the weights have to be per-feature (so no shared table). Instead lower or adapt the *scene* hysteresis threshold. Your note 4.1 deferred this because "thresholds live in shared modality state". In the code the threshold is already a **by-value argument** (`quantizedOrientations(..., float threshold, ...)` → `fusedGradientForMatch(src, angle, threshold*threshold, gs)`), so a per-call value (explicit or computed from the scene's own gradient percentile inside the call) needs plumbing through `match()` args, not shared state — concurrent-safe and deterministic. Validate with the null tool (010): the chance floor will rise as the threshold drops; keep the setting only if margin vs null max improves.

**Step 2b — fix the grid residual without doubling variants.** Ranked:
1. **Refine-then-rescore (recommended).** For each *returned* match (≤ `max_matches`), build the exact-angle template on the fly (`feats_f` + analytic `theta`, same code path as `addTemplate_rotate`) at the ICP angle, evaluate the level-0 score around the refined position (one `localSimilarity16`-style call), report that as the score (opt-in field/flag). Cost ≈ microseconds × matches; no training growth; removes the 2–4 pt residual by construction. Needs an internal relaxed coarse gate (`shm_set_score_relax` exists) so candidates just under the gate can be rescored upward before the final min_score test. Determinism: per-match, single thread, fixed order.
2. **Hierarchical variant tree** (Q6): coarse variants at 1–2°, extra 0.25° variants only for level-0 refinement of survivors. More code than (1) for the same payoff.
3. **0.5° retrain**: works (4/7) but 2× time and model size; fine as a stop-gap.

**Step 2c — clutter/contrast axis for a lower gate.** Keep as is (note 011). Do **not** drop the gate to 63 before F1: you'd be trading margin against a ceiling you haven't fixed.

---
## 4. Other follow-ups
- **ICP 0.65 px systematic (note 012).** Cheapest next probe is *not* more instrumentation inside ICP: (1) take the **identity warp** case (angle 0, phase 0; scene byte-identical to the source; you measured 0.93 / 0.51 px there) and print the **error vector**, not its norm. A constant vector (e.g. ≈(−0.5,−0.5)) ⇒ pose-reporting / pixel-centre convention (`offset = T/2+(T%2-1)`, anchor), not ICP. (2) Evaluate the ICP objective **at the GT pose** vs at the converged pose: if GT has *lower* cost, the optimizer/gates are biasing; if the converged pose has lower cost, the *model/objective* prefers the biased pose (e.g. features chosen on integer ridge pixels of a blurred gradient). (3) Re-measure after F1: border features contribute wrong-orientation correspondences and may be part of the floor.
- **Global budget K=512 generality (note 003 caveats).** Extend recall-vs-K to other thr/pct, HSSM and DS5; add synthetic occlusion at 80–90% (worst rank was 138 at 72.8%; rank grows with occlusion). Expose "K-th kept coarse score" in diagnostics so a deployment can see how close it runs to cutting a true pose. Consider `K = max(512, c·variants/…)` instead of a constant once you see the curve.
- **Training waste/silent failures (note 002 #4, still open).** `make_angles(0,360,2)` includes 360 = 0 (DS6's "361 variants"); 3/17 scales silently fail extraction. Silent missing scales are a *search gap*, not just waste: make `shm_add_template` report requested vs trained count (return code or `shm_get_train_report`), and drop the duplicate endpoint when `start+extent ≡ start (mod 360)`.
- **B1 re-statement.** With the budget in place, B1/B2 are closed for this operating point; update 03 so a new reader doesn't think occlusion search is still 5–50× (header says it, summary table doesn't).
- **IMAQ pitch.** `shm_api.h` still says "IMAQ mono8 images are packed". IMAQ images carry a border/pitch; confirm with the pixel-pointer + line-width outputs and pass the real `step`. Add one stress case with step > width.

---
## 5. Updated priority list
| # | item | effort | why |
|---|---|---|---|
| 1 | F1 audit (`border_ceiling_audit.py`) on F435 | 1 h | decides whether B3/B9 are mostly a training artefact |
| 2 | if confirmed: guard/context training + `shm_add_template_roi`, re-baseline gates | 1–2 d | +20–30 pts dynamic range |
| 3 | Q9 Step 1 decomposition on 19_142 | ½ d | picks 2a vs 2b |
| 4 | refine-then-rescore (2b-1) or scene threshold (2a) | 1–2 d | whichever Step 1 selects |
| 5 | identity-warp ICP probe | ½ d | localises the 0.65 px floor |
| 6 | K-budget generalisation + diagnostics | 1 d | production safety of P1.3 |
| 7 | housekeeping: duplicate 360° variant, silent scale failures, B1 summary, GCC claim | ½ d | correctness/doc debt |
Deferred (unchanged): magnitude-weighted credit, homography/deformable, gate 63.

## 6. Portability note (B8) [run]
The CMake claims GCC/Clang support, but on GCC 13 the tree does not build: `long long(expr)` functional casts (`line2Dup.cpp:2108,2109,2209`), MSVC-only `_BitScanForward` (`line2Dup.cpp`, `icp_refine.cpp`), `PROF_DUMP` macro passed 7 args to a 5-arg macro in non-profile builds (MSVC silently accepts), `-march=native` selects AVX-512 and trips MIPP (`mipp_impl_AVX512.hxx:336`), and `shm_test/shm_stress` include `windows.h`. Patch I used for the sandbox build: `docs/claude/patches/gcc_linux_portability.patch` (library only). Either adopt it or reword B8 as "Windows/MSVC only".

## 7. Append to `CLAUDE.md` (working agreement)
```
## Round-2 additions
- Before calibrating thresholds or claiming a "structural" score ceiling, run the self-match audit:
  a byte-exact source must score ~100 at its own pose. A lower ceiling is a bug until proven otherwise.
- Train templates with real context + mask (or a guard band >= quantization support radius);
  never train from a tight crop that has no scene pixels beyond its border (see docs/claude/ROUND2_REVIEW.md F1).
- Every gate/threshold/margin number must name the training recipe it was measured with (tight / guard / context).
- Prefer algorithmic-count hypotheses (candidates per phase) over micro-architecture hypotheses; the latter need a same-session A/B before any code is kept.
- Silent degradation is a bug: any variant/scale/feature that fails to train must be reported to the caller.
```
