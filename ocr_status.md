# OCR/OCV project status — COMPLETE (pending real samples)

Last updated: 2026-12-17 ~14:40 — Track B (B1–B15) + RELEASE (R1–R3) done on
synthetic data. Nothing pushed (local commits + tag only).

## Final state

| Item | Value |
|---|---|
| Branch | `feature/ocr-ocv` @ `48a09cc` (worktree `ocr_ocv`) |
| Release | `release/r1-merge` @ `dbcec3c`, tag **`ocr-v1.0.0-synth`** (worktree `release_r1`) |
| Release pack | `..\release_out\shm-cpu\` (VERSION + SHA256SUMS verified, smoke-tested) |
| Acceptance | `ocr/acceptance_b10.txt` — read 0.570 / CER 0.157, latency 20.4 ms med, 47/47 checks |
| OCV A/B | `ocr/ocv_ab_b15.txt` — embed 95.0% vs text 86.9%, ZERO false-PASS |
| Quant | `ocr/quant_curve_b6.txt` — INT8 parity holds but slower → ship fp32 |
| Models | textdet `6c7c7f7e…`, chiprec `5e8b42ef…`, ocv_embed `73339a63…` (out of git, pinned in reports) |
| Regression | shm_test ALL PASSED · stress 140/140 · vision_stress 3/3 · code 176/176 · ocr 47/47 · pattern 15/15 |

## Honest limitations (do not present numbers without these)

1. **Synthetic-only.** All metrics on `synth_chip.py` data; real IC-chip
   samples never provided. Production sign-off REQUIRES re-running
   `shm_ocr_test` + `ocv_ab_b15.py` on real images (`ocr/tools/label_chip.py`
   is ready for labeling).
2. **Exact-read gap vs PP-OCR.** Our rec reads 0.570 exact vs PP-OCRv5
   zero-shot 0.733 (their model is much larger); we win CER (0.157 vs 0.361),
   det quality, and 6.5x latency. Aspirational easy-read 0.90 NOT met (0.777).
3. **Hard images report-only** — degradation beyond reliable readability
   (det recall 0.53 ours, 0.36 PP-OCR).
4. GPU pack script ready but untested (no CUDA ORT tree on this box).
5. `feature/shm-dll-api` NOT fast-forwarded (main worktree has dirty
   `line2Dup.cpp` — user decision).

## Remaining follow-ups (need user input)

- Provide real chip images → re-run acceptance + fine-tune rec/det on them.
- Decide fast-forward of `feature/shm-dll-api` and whether to push.
- GPU pack run when CUDA ORT available (`tools/make_release.ps1 -Gpu`).

Historical session detail (data recipes, gotchas, chain commands): git history
of this file + `ocr/DATASET.md` + `ocr/USAGE.md`.
