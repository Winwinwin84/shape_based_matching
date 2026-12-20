# Roadmap to a defensible near-100% OCV/OCR — research findings and task plan

Status: proposal, awaiting go/no-go on data + scope decisions (§7).
**Update 2026-12-21:** baseline improved since writing — OCR **5/14/18**
(tail trim, §13); near-miss false-PASS harness exists and the posterior-margin
scorer shipped behind `rec_verify_margin` (§14/§16 — this is most of W4's
"decision layer" work: PASS is now posterior-defensible, residual is
model-bound). W1/W2 remain the critical path and are blocked on §7 decisions:
without new real data the scorer cannot honestly go below ~74/6889 near-miss
false-PASS, and further rec fine-tunes on the existing set regress (§10).
Owner: Track B (OCR/OCV). Baseline at time of writing: OCV **67/83 lines, 20/33
images** correct at CONFUSABLE + pass 0.72 + reject 0.60, **0/247** false-PASS;
OCR read **5/12/14** exact/concat/contains on 33 images.

---

## 0. The honest answer about "100%"

Every vendor we can find documentation from says some version of 99.9%–100%,
and every one of them means something specific by it. From the primary sources:

| What the number actually is | Source |
|---|---|
| "the best OCR systems have a correct read rate on the order of **99.9%**… **no companies provide numbers** with regard to read accuracies… it can be assumed that the read rates claimed are based on **optimal conditions**" | AIA OCR/OCV industry panel |
| OCRMax markets "**99.99% read rates**, or anywhere in between" — explicitly a **trade against speed**: you may spend more read time per part | Cognex OCRMax |
| For a 99.9% target you need **≥10× the error budget in validation characters** (≥1000 characters), and 1000 *per character type* in the conservative case | Cognex In-Sight OCRMax docs |
| "99% character accuracy… for a 20-character code… **nearly 20% of codes are unreadable**" — **string accuracy is the metric that matters** | Cognex OCR-vs-OCV blog |
| The standard answer to residual uncertainty is a **no-read output plus operator review**, not a forced answer: "the system will display the unidentified character in a highlighted fashion so an operator can decide" | AIA panel |
| False reads are additionally killed by a **check digit** in the string | AIA panel |
| Better systems run a **cascade**: high-confidence path first; on uncertainty, "enable another set of algorithms… if still a concern, enable even more recognition algorithms" | AIA panel |

Two more facts that set the ceiling honestly:

* **Zero misses do not prove a low miss rate.** By the Clopper–Pearson bound,
  demonstrating with 95% confidence that a class is missed <1% of the time
  needs **≈299 samples of that class with none missed** (and ≈2999 for <0.1%).
  We currently have 33 images and **zero** samples of a bad marking. No
  algorithm choice can produce a 100% claim from that.
* **Some marks are not human-readable.** If a human cannot read it, 100% is
  physically impossible; the correct output is REJECT.

**Therefore the target we should commit to is not "100% read". It is:**

> **Zero false PASS** (a wrong or absent code never passes) **at maximum
> coverage**, with a small, statistically bounded REJECT→review bucket —
> reported per product, with confidence bounds, on a dataset large enough to
> support the claim.

That is what "100%" means in a compliance sense, it is what the vendors' own
documentation describes, and unlike a raw read-rate claim it is *provable*.

---

## 1. What the players actually do

### Machine-vision software vendors

| Player | Mechanism (from docs/papers) | What we can copy |
|---|---|---|
| **MVTec Halcon** | Classical path: **segment individual characters** (blob analysis or `find_text`, with a dedicated **`dot_print=true`** text-model parameter), then a **per-character MLP/CNN classifier trained with a rejection class**. Hard rule: *the preprocessing and thresholding used for training and for reading must be identical*. Lexicon + regex post-constraints (`create_lexicon`). Per-character confidence, second-best class kept when rejection fires. Newer **Deep OCR** = same story but a trainable line recognizer fine-tuned on the customer's own data. | Character-level engine + rejection class; identical train/infer preprocessing; lexicon constraints |
| **Cognex** | **Font-trainable** OCRMax/OCVMax. Per-character **Verified / Confused / Failed**. Per-position **wildcard sets**. ROI **fixtured** to a matched pattern (PatMax) so the text position is repeatable. "Accuracy reading mode" for correct scores. Explicit read-rate/speed trade. | Per-character verdicts; per-position allowed sets; fixture-based ROI; multi-pass budget |
| **Matrox (MIL / Design Assistant)** | Deep-learning OCR plus **photometric stereo** (multiple illumination directions combined) to raise contrast on **embossed/raised** text; explicitly hybrid classical+DL because DL alone lacks positional precision. | Imaging-side contrast recovery; hybrid architecture |
| **Keyence** | Trainable dictionaries + AI-assisted reading for "etched or dot-peen marks, low-contrast text on curved or reflective surfaces"; combined code+OCR in one tool with a unified pass/fail | Dictionary-driven OCV; cross-check OCR against a 2D code when both exist |
| **Zebra (Aurora DL-OCR)** | **Pretrained, no font training**, "approximately **97% accuracy right from the start**" on hard scenes; supports dot-formed/engraved/DPM fonts; user sets a **minimum confidence score**, and can drill from string confidence down to per-character confidence | Pretrained generic ≈97% ⇒ the last points are app-specific; confidence floor as a first-class knob |
| **IDS DENKnet** | Trained on **real + augmented + synthetic** combined; model "continuously updated with special cases and specific customer requirements"; learns **patterns in character strings** (item-number structure) | Continuous-learning loop; string-format prior |
| **3H-Labs (Retina)** | Claims classical OCR reaches ~95% "after many days of fine-tuning and tricks" while their DL OCR reaches 99.99% in minutes — i.e. the classical ceiling on hard marks is real | Confirms where our effort belongs |

### Non-machine-vision players and research

| Source | Lever | Relevance to us |
|---|---|---|
| **PP-OCRv5** (Baidu, 5M params) | Modular det → line-orientation → rec pipeline; beats billion-param VLMs on OCR benchmarks; CPU-friendly; explicitly avoids VLM hallucination | Right architecture class for us; small; already ONNX-able |
| **TrOCR** (Microsoft) | Pretrain on **17.9M synthetic lines** + 53K real, fine-tune on few real | Synthetic-first, real-few strategy |
| Comparative study of 7 OSS frameworks on **industrial custom fine-tuned** data | TrOCR 2.8% / PaddleOCR 3.1% / DocTR 3.6% CER — all within 0.8 points | **Architecture is not our bottleneck; fine-tuning data is** |
| **TextSSR / UnionST / AnyText / GlyphControl / SynthDoG** | Diffusion- and rendering-based text synthesis; TextSSR-F = 3.55M screened instances; UnionST models reach real-data parity and, with self-evolution, match it using **9% of real labels** | Unlimited labeled dot-matrix data once we can render our font |
| **Hybrid synthetic for low-data OCR** (historical-OCR work) | Collect a **small set of isolated real characters**, compose synthetic lines from them, pretrain on synthetic, fine-tune on a few real lines | Directly applicable: we can cut real `A Z I 0 1 9 …` glyphs out of our 33 images |
| **Dot-matrix specific**: dot reconstruction before CNN (bottle date codes, 97.5% char acc from **176 real char images** augmented to 22k); PC4DOC point-cloud registration (93.8% on degraded steel-slab marks); "de-dotting" in DPM SDKs | **Merge dots into strokes before recognition** | Cheap, high-expected-value preprocessing we do not do |
| **Selective classification / conformal risk control** | Split-conformal accept/review/reject with **finite-sample** guarantees; operating strictness becomes a post-hoc knob, no retraining | The rigorous version of our REJECT state |
| **Pseudo-labeling / active learning** | Confidence-gated self-training; curriculum labeling + restart to avoid concept drift; +15–20pp from unlabeled data | How we scale labels from production images without manual work |

### The pattern across all of them

1. **They train on the application's own marks.** Not one generic model — a
   font/part-specific model. This is the single biggest lever.
2. **They segment characters** rather than only reading whole lines, and they
   give each character a **rejection** option.
3. **They spend more compute on uncertain parts** (cascade / multi-pass), rather
   than one fixed pass.
4. **They never force an answer**: no-read / review is a first-class output.
5. **They use the string's structure** (dictionaries, wildcards, check digits).
6. **They validate on thousands of parts**, and they trade read rate against
   cycle time.
7. **Imaging is part of the solution** (fixtures, photometric stereo, pulsed
   lighting), not an assumption.

---

## 2. Where our 16 errors actually are

From the 0.72 evidence pack (`_OCV/`), 16 of 83 expected strings fail:

| class | count | root cause |
|---|---|---|
| `rec_char_confusion` | ~11 | 0/8/9, I/1, O/0 swaps — recognizer |
| `rec_misread` / short / extra | ~5 | wrong length read (phantom tails `ASIT`, `8900`) — CTC decode |
| `legibility` | 1 | genuinely faint mark (correctly REJECT) |
| detection failures | 0 | split v3 fixed line separation |

Detection is no longer the bottleneck. **~94% of remaining error is the
recognizer on dot-matrix glyphs**, which is exactly the problem the industry
solves with app-specific training data, character-level models, dot
reconstruction, and multi-pass rescoring.

Scale of the gap, stated honestly: line error is currently 16/83 = **19%**.
String-level (3 lines/part) that is 13/33 = 39% of parts wrong. To reach 99%
string accuracy we need line error ≈0.3% — a **~60× error reduction**. To reach
99.9% string accuracy, ~200×. No single change does that; the plan below is
built as compounding reductions with a gate after each.

---

## 3. Target definition (agree before building)

| Term | Definition |
|---|---|
| **Coverage** | fraction of parts given an automatic verdict (PASS or FAIL) |
| **False accept (FA)** | wrong/absent code returned PASS — the only unforgivable error |
| **False reject (FR)** | correct code returned FAIL |
| **Review rate** | fraction returned REJECT (human decides) |
| **Claim unit** | per product, per marking type, with a Clopper–Pearson upper bound |

Commitment to propose to the customer: **FA upper bound ≤ 0.5% at 95%
confidence, coverage ≥ 95%, review rate ≤ 5%**, per product, measured on the
qualified dataset. (Numbers to be agreed — see §7.)

---

## 4. Workstreams

### W1 — Measurement and statistics foundation (do first, blocks everything)
*Why: we cannot claim 100% of anything, and we currently cannot measure print-defect
detection at all, because every sample we own has a correct marking.*

| # | Task | Deliverable | Effort |
|---|---|---|---|
| 1.1 | Freeze a **qualified validation set** per product with per-line quality grade (A crisp / B degraded / C unreadable) and defect tags (smudge, missing dots, fade, offset, double-print) | `ocv_qual_set/` + `LABELING_GUIDE.md` update | 0.5 d + user labeling |
| 1.2 | **Acquire negative marking samples**: deliberately degraded marks (under-powered laser, worn needle, smudged ink, faded). Target ≥100 per product | dataset | user/line access |
| 1.3 | New harness `ocv_stress.py`: reports coverage / FA / FR / review per product, plus **Clopper–Pearson upper bounds**, and a **coverage-at-zero-FA** curve | script + report | 1 d |
| 1.4 | **Human ceiling study**: two people read the same 100 strips blind; disagreement rate = the irreducible floor | report | 0.5 d |
| 1.5 | Encode the acceptance spec in one place (`ocv_acceptance.md`) so every later number is judged against it | doc | 0.25 d |

**Gate G1**: FA/FR/review/coverage reportable with confidence bounds on a set
containing real bad marks. *Nothing after this point is "improved" without
passing this measurement.*

### W2 — Data program (the real bottleneck)
*Industry rule of thumb: 10× your error budget in validation characters; ~299
samples per class to bound a 1% miss rate.*

| # | Task | Deliverable | Effort |
|---|---|---|---|
| 2.1 | Scale labeled images **33 → ≥500** (≥100/product, ≥250 for the two highest-volume products); keep labelme workflow, add quality grade | dataset | user, ongoing |
| 2.2 | **Character gallery**: cut every isolated real glyph out of existing images (per product, per marking type) → `char_gallery/` | gallery + manifest | 1 d |
| 2.3 | **Dot-matrix renderer**: parametric generator for the customer's dot fonts (dot pitch, diameter, jitter, depth/contrast, missing-dot rate, smear, rotation, background texture) using the W2.2 gallery as the look reference | `ocr/train/synth_dot.py` | 2–3 d |
| 2.4 | Generate 100k–500k synthetic lines incl. **defect simulation** (missing dots, smear, fade) so the model can learn *bad* marks, not just good ones | synthetic set | 1 d |
| 2.5 | **Pseudo-labeling loop**: run the current engine over unlabeled production images, accept only high-confidence + multi-variant-agreeing predictions, human spot-checks a sample, retrain (curriculum + restart to avoid drift) | `selftrain.py` + audit CSV | 2 d |
| 2.6 | **Active learning**: rank the unlabeled pool by uncertainty/disagreement, ask the user to label the top-N each round | ranked queue | 1 d |

**Gate G2**: ≥500 real labeled images with quality grades + ≥100k realistic
synthetic lines including defects.

### W3 — Recognition upgrades (biggest expected error reduction)

| # | Task | Rationale / source | Effort |
|---|---|---|---|
| 3.1 | ~~**Dot reconstruction preprocessing**~~ **TESTED & REJECTED (2026-12-20)**: morphological close/dilate variants all scored ≤ raw on the 82-strip proxy (39–42 vs 43); only unsharp mask helped (+6) and it went to zero once 3.4 shipped | dot-matrix literature + DPM SDKs report this as the key step — not for this recognizer | done |
| 3.2 | ~~**Multi-variant preprocessing ensemble + best-evidence selection**~~ **TESTED & REJECTED (2026-12-20)**: confidence-gated raw→unsharp cascade reached 56/82, but 3.4 alone gives 57/82 with zero extra inference; revisit only with a stronger second variant | the vendor "cascade / enable more algorithms" pattern | done |
| 3.3 | **Character-segmentation engine (Halcon-style second engine)**: segment characters by ink-gap profile, per-character CNN with an explicit **rejection class**, string assembled by concatenation; ensemble with the CRNN by evidence | Halcon's core approach; strong for well-spaced industrial marks; gives per-character confidence for free | 4–5 d |
| 3.4 | **Phantom-tail fix in the CTC decode** **SHIPPED (2026-12-20, `099a819`)**: `rec_tail_trim` manifest key drops trailing emitted chars with emission prob < 0.5 (keeps ≥1 char); proxy 43→57/82 with 0 breakages, end-to-end OCR 5/12/14→5/14/18, OCV holds (§13) | our #2 error class | done |
| 3.5 | **App-specific fine-tune** on W2 data (re-run the §10 protocol now that data volume is adequate); keep the end-to-end 33→N-image run as sole arbiter | every vendor trains per-app; comparative study shows fine-tune data dominates architecture | 2 d per round |
| 3.6 | **Evaluate a PP-OCRv5-class rec model** (small, ONNX-exportable, CPU) as an alternative backbone; adopt only if it wins on the frozen set | PP-OCRv5 beats VLMs at 5M params, CPU-friendly | 2 d |
| 3.7 | **String-structure prior**: encode the customer's code grammar (field lengths, allowed chars, check digit if any) as a constrained decode/dictionary | Cognex wildcards, IDS pattern knowledge, AIA check-digit advice | 1 d (needs §7 input) |

**Gate G3**: line error ≤ 3% on the qualified set with FA still zero.

### W4 — Decision layer: make REJECT statistically sound
| # | Task | Deliverable | Effort |
|---|---|---|---|
| 4.1 | **Calibrate** the evidence score (per product, per marking type) so a score means a probability of being correct | calibrator + calibration plot | 1–2 d |
| 4.2 | **Conformal risk control**: split-conformal thresholds for PASS/REJECT/FAIL with a finite-sample bound on FA; strictness becomes a deployment knob, no retraining | `conformal.py` + thresholds in package manifest | 2 d |
| 4.3 | Per-character verdicts (verified / confused / failed) surfaced in the API so operators see *which* character is uncertain | API extension (additive) | 1 d |
| 4.4 | Review workflow: REJECT returns the crop + candidates + confidences for one-click operator decision | documented flow | 1 d |

**Gate G4**: FA upper bound met at ≥95% coverage, thresholds justified by
conformal bounds rather than eyeballed.

### W5 — Imaging and deployment (often the cheapest points)
| # | Task | Notes | Effort |
|---|---|---|---|
| 5.1 | Document the **imaging contract**: fixed working distance, lighting angle/type, exposure, polarisation for reflective leads; note where photometric stereo (Matrox-style multi-light) would help embossed marks | most vendor "100%" numbers assume this | 0.5 d |
| 5.2 | **ROI fixture**: lock the marking ROI to a matched fiducial (the lead frame / DM code) instead of free detection — Cognex's standard OCV practice | big robustness win, low risk | 1–2 d |
| 5.3 | Multi-shot option: N frames averaged for borderline parts (the read-rate↔cycle-time trade the vendors expose) | spec + prototype | 1 d |

### W6 — Competitive bake-off (turn the competitor claim into data)
| # | Task | Deliverable |
|---|---|---|
| 6.1 | Build the **bake-off protocol**: identical image set, identical expected strings, each system reports coverage / FA / FR / review / cycle time. No cherry-picked subsets | `BAKEOFF.md` |
| 6.2 | Obtain trial access or a demo run from at least Halcon (eval license) and ideally one of Cognex/Keyence/Zebra on **our** images | results table |
| 6.3 | Run our engine under identical rules; publish side by side | comparison table in `real_results.md` |
| 6.4 | Ask each vendor for their **denominator**: how many parts, which products, what quality mix, what review bucket. Document the answer | notes |

This is also the single most persuasive artifact for the customer: a like-for-like
table on their own parts, with the review bucket stated explicitly.

### W7 — Continuous improvement loop (how they stay at 99.9% in the field)
| # | Task |
|---|---|
| 7.1 | Log every REJECT/FAIL + crop + candidates from the field (with consent) into a review queue |
| 7.2 | Weekly: operator confirms truth → auto-append to training set → scheduled retrain → automatic gate run (must hold FA=0 and coverage ≥ baseline) → package bump |
| 7.3 | Regression gate in CI: FA must stay 0 on the negative set; coverage must not drop |

---

## 5. Sequencing

```
W1 (measurement)  ──┬──> G1 ──> W2 (data) ──> G2 ──> W3 (recognition) ──> G3 ──> W4 (decision) ──> G4 ──> W7 (loop)
                    │                     └──> W3.1/W3.2/W3.4 can start immediately (no new data)
                    └──> W6 (bake-off) can run in parallel from day 1
W5 (imaging) runs in parallel once the deployment site is known
```

Cheap wins available **now, with zero new data** (start while the data program
runs): ~~**3.1 dot reconstruction**, **3.2 multi-variant ensemble**, **3.4 phantom
tail fix**~~ — all three measured 2026-12-20: **3.4 shipped** (real OCR
5/12/14→5/14/18), **3.1/3.2 rejected** (§13). Remaining: **3.7 string grammar**
(if the code format is known), **5.2 ROI
fixture**. These are each 1–3 days and each attacks a class of error we can
already see in the evidence pack.

Realistic cumulative expectation, stated as a range rather than a promise:

| After | Line error | String (3-line) accuracy | Notes |
|---|---|---|---|
| today | ~19% | ~61% | generic model, 33 images |
| W3.1/3.2/3.4 | 10–14% | 70–80% | no new data needed |
| + W2 + W3.5 (app-specific training) | 2–5% | 90–96% | needs the data program |
| + W3.3 (character engine ensemble) | 1–2% | 95–98% | |
| + W4 (conformal gate) | — | **≥99% of *auto* verdicts correct**, 90–97% coverage, rest to review | this is the "100%" |

The last row is the honest version of the competitor claim: the automatic
verdicts are essentially never wrong, and a small slice goes to review.

---

## 6. What is explicitly *not* on the plan

- Swapping in a VLM/large OCR model: wrong latency class (~20 ms target), and
  they hallucinate characters — the exact failure mode an OCV gate cannot have.
- Chasing architecture before data: the comparative evidence says fine-tuned
  industrial models cluster within ~0.8 points CER.
- Claiming 100% read rate on a set with no bad marks: statistically meaningless
  and indefensible under audit.

---

## 7. Decisions needed (blocking)

1. **Data**: can you supply ≥500 labeled images, and critically, **≥100
   deliberately bad markings per product**? Without bad marks we can build a
   perfect OCR but not an OCV.
2. **Code grammar**: is `ASI/019/890` a fixed structure? Any check digit,
   date-code rule, or MES-side expected value we can verify against? A format
   rule is the cheapest false-read killer available.
3. **Imaging**: is the camera/lighting fixed per station, or are these
   variable captures? If fixed, W5.2 (ROI fixture) is a large, cheap win.
4. **Acceptance numbers**: agree the FA bound, coverage floor, and review
   budget in §3 as the contract.
5. **Bake-off**: can we get a Halcon eval license and a Cognex/Keyence/Zebra
   demo on your images? If yes, W6 turns their claim into a table.

---

## 8. Appendix — bake-off protocol sketch (W6.1)

1. One image set per product: ≥250 parts, quality mix matching production,
   human-adjudicated truth, held out from all training.
2. Each system commissioned the way *it* prefers (its own training/teach mode),
   then frozen.
3. Each system reports, per product: coverage, FA, FR, review rate, median and
   p95 cycle time, and the Clopper–Pearson FA upper bound.
4. No subset selection, no "readable-only" denominator unless stated.
5. Tie-break on equal FA: highest coverage; then lowest cycle time.
