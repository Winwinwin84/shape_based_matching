# Forward strategy — higher accuracy, lower latency

> **SUPERSEDED for the DM track (2026-12-20).** This plan predates the
> zxing-cpp 3.2.2 upgrade. §0's "zxing-cpp cannot grid-sample dot-matrix
> DataMatrix" and the WS-C / P3 **learned module-grid sampler** are **dead**:
> 3.2.2 + `tryDenoise` reads 53/54 with no learned component
> (`real_results.md` §8–§9). The 37→53 jump came from the engine upgrade, not
> from the learned/rescue machinery built to work around the old version. Do
> not plan a learned DM sampler from this doc. OCR/OCV strategy below is
> superseded by `ocv_100pct_plan.md`.

Status: PLAN (no numbers here are claimed until measured on idle CPU).
Last updated: 2026-12-17 ~19:35. Owner: this agent. Nothing pushed.

## 0. Measured baseline (starting point, idle CPU)

| Leg | Accuracy | Latency (median / p95) | VDM target |
|---|---|---|---|
| OCR exact (33 real imgs) | 2/33 (contains 5/33) | 13.3 ms / 18.0 ms | ~2.5 ms |
| OCV verify (synthetic) | 95.0% embed | — | ~2.5 ms |
| DM decode (54 real imgs) | 37/54 | FAST 2.8 ms / 5.7 ms · default 4.4 ms / 135 ms | ~2 ms |

Honest read: DM is close on speed and mid on accuracy; OCR is far on both.
The two hard blockers are (a) recognizer misreads sparse dot-matrix glyphs,
(b) zxing-cpp cannot grid-sample dot-matrix DataMatrix.

## 1. Targets (goals, not guarantees)

| Metric | now | Phase-2 goal | Phase-3 goal |
|---|---|---|---|
| OCR exact (real) | 2/33 | ≥8/33 | ≥15/33 |
| OCV verify pass/fail (real) | untested | ≥90% correct verdicts | ≥95% |
| OCR latency | 13.3 ms | ≤6 ms | ≤3 ms |
| DM decode (real) | 37/54 | 37/54 (hold) | ≥48/54 |
| DM FAST latency | 2.8 ms | ≤2.5 ms | ≤2.0 ms |

Targets are aspirational; each phase ships only on measured evidence.

## 2. Key reframings that unlock the score

1. **Read → Verify for the inspection use-case.** In production the expected
   product code is KNOWN (it's the part being inspected). OCV (verify the crop
   matches the expected string) is far more robust than open OCR read, and we
   already have a 95%-synthetic embed verifier. Reframing most checks as OCV
   raises the achievable pass/fail accuracy without needing perfect free-read.
2. **Data is the OCR ceiling, not epochs.** Round-2 proved more epochs on the
   same 83 strips REGRESSED real (0.288→0.482 CER). The lever is *matched*
   data: synthetic dot-matrix that mimics the customer laser, + tighter use of
   the 83 real strips. We only have 33 real OCR images — that is a hard limit,
   so synthetic realism is the main lever.
3. **DM: learned front-end + deterministic ECC.** Replace zxing's noisy grid
   sampling with a tiny learned module-grid sampler; keep Reed-Solomon ECC so a
   wrong read is impossible (fails ECC → "no read"). Phones prove the 16 are
   recoverable; the data is intact, only the sampling fails.

## 3. Workstreams

### WS-A — OCR latency (fast, low risk, do first)
- ONNX Runtime: graph opt level 3, `enable_mem_arena`, set intra-op = physical
  cores, inter-op = 1; static input shapes where possible to enable more fusion.
- Detector input 320 → 256/192 (measure accuracy/recall tradeoff per size).
- ROI gating: run det only on the chip ROI, not full frame.
- Recognizer: cap `rec_w_max`, bucket strips, batch the rec call (one ORT run
  per image instead of per line).
- Drop redundant gray→BGR copies; single normalize pass.
- Re-benchmark every change on idle CPU; keep only wins.
- Expected: 13.3 ms → 4–6 ms without touching accuracy materially.

### WS-B — OCR accuracy (data-driven)
- Build a **dot-matrix synthetic generator** matched to the customer laser:
  dot-pitch, dot size, speckle, defocus, glare, substrate polarity (dark AZI/V
  vs light ASI). Render the existing charset + the real product strings.
- Retrain rec (round 3): warm from `chiprec_ft` (round-1 weights), lr ≤2e-4,
  modest epochs, mix = synth + matched-synth-dotmatrix + 83 real ×60. Gate on
  BOTH synthetic hold CER (no regression) AND real-strip CER (must beat 0.288).
- Det→rec crop consistency: fine-tune rec on det-cropped strips (self-consistent
  with inference) so training crops match what the pipeline feeds at runtime.
- Suppress the logo "°" mark as a false text line (det negative or size gate).
- Add OCV verify path as the primary verdict for known-code inspection.

### WS-C — DM accuracy (learned sampler)
- Step 0 (cheap probe): on 3 localized crops, determine whether zxing fails at
  corner geometry or per-module sampling → tells us how much a sampler recovers.
- Generate labeled dot-matrix DM synthetic (sizes 10×10–32×32, matched dot
  style) with known module grids.
- Train a tiny CNN: crop → module-grid bits (per-cell dark/light + corner
  refine). Feed bits to a DataMatrix Reed-Solomon decoder (reuse zxing internal
  or standalone RS). ECC guarantees no false payload.
- Run only on the miss/rescue path to protect the 2 ms budget.
- Hold-out gate: must add real decodes with 0 payload disagreements vs phone.

### WS-D — DM latency
- FAST path 2.8 ms → trim: prefilter order, early-exit, smaller ROI budget.
- Rescue-chain p95 (135 ms): order cheap→expensive, cap chain length, skip
  closings that never fire on this domain; consider a learned "worth retrying?"
  gate so hopeless images exit fast.

### WS-E — Validation & packaging discipline
- Every phase: rebuild package, re-run `real_eval.py` (ocr + dm) on idle CPU,
  update `real_results.md` + `ocr_status.md`, commit per phase, do NOT push.
- Models stay out of git; SHA256 pinned in reports.

## 4. Phased plan & exit gates

| Phase | Contents | Exit gate (measured) |
|---|---|---|
| **P1 quick wins** | WS-A + WS-D trim | OCR ≤6 ms, DM FAST ≤2.5 ms, accuracy not worse |
| **P2 OCR data** | WS-B (matched synth + round-3 rec + OCV path) | OCR exact ≥8/33 OR OCV ≥90%, synth no regression |
| **P3 DM sampler** | WS-C learned grid-sampler + ECC | DM ≥48/54, 0 payload disagreements, ≤2 ms FAST |
| **P4 hardening** | latency polish, threshold tuning, docs | all targets or documented ceiling |

Ship order is by risk: latency config first (safe), then data, then the learned
DM sampler (highest effort/risk).

## 5. Honest gates (do not present numbers without these)

- Benchmark only on idle CPU; state median AND p95.
- Never claim a decode we did not measure; report disagreements explicitly.
- Synthetic gains that do not transfer to real are NOT wins (round-2 lesson).
- Distinguish "engine miss" from "sample unreadable" (only `113715.87` is truly
  unreadable; the other misses are our failures).
- A learned DM sampler is DataMatrix-specific and domain-sensitive — not
  universal; it needs customer-matched data and cannot beat ECC capacity.

## 6. Explicit non-goals

- No end-to-end "image→string" neural decoder (hallucination risk; ECC gate is
  mandatory for production correctness).
- No GPU in the runtime (CPU-only contract; GPU stays training-only).
- No INT8 (measured slower than fp32 on this box).
- No pushing or fast-forwarding shared branches without user decision.

## 7. Top risks

1. **OCR data ceiling** — only 33 real images; if matched synthetic doesn't
   transfer, exact-read stays low → lean on OCV verify for the verdict.
2. **Learned sampler transfer** — synthetic dot-matrix may not match the
   customer laser; mitigate with the 37 self-labeled real codes for calibration.
3. **Latency vs accuracy** — smaller det input cuts latency but drops recall;
   tune per-size with measured recall, don't guess.
4. **DM sampler latency** — must fit ~2 ms; if not, restrict to miss-path only
   and report the miss-path p95 honestly.
