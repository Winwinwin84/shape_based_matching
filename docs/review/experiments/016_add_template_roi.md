# 016 `shm_add_template_roi` — one-call context training export

Hypothesis (reviewer round 2, §2.6.2): the correct training recipe (note 014:
real context + mask) must be the *easy* recipe, or most callers will keep
training tight crops and inherit the ~70 ceiling. An opt-in export that takes
(source image, ROI, pad) and builds the padded canvas + mask internally should
reproduce the context+mask numbers with zero caller-side glue — and must not
touch the default path.

## Implementation

`shm_api.cpp`: new export `shm_add_template_roi(handle, gray, W, H, step,
roi_x, roi_y, roi_w, roi_h, context_pad, angles/scales/num_features/class_id)`.
It builds a `(roi + 2*pad)` canvas filled with the real source pixels (zero
where the pad runs off-image), a mask that is non-zero only inside the ROI, and
delegates to the existing `shm_add_template`. Because the padding is symmetric,
the canvas centre == ROI centre, so the reported pose is identical to a
tight-crop model — drop-in, position convention unchanged. `shm_add_template`
itself is untouched; default path bit-identical (gates below).

## Validation

- `shm_stress [roitemplate]` (new block): null handle / ROI off-image / ROI too
  small / negative pad error contracts; ROI at the image edge trains with
  zero-filled context; context model finds the byte-exact instance at the ROI
  centre (±2 px); context pose == tight pose within one coarse lattice cell (a
  canvas-vs-ROI-centre bug would shift by the full 12 px pad); context score
  ≥ 85 on a byte-exact instance; **context > tight on the same scene** (note-014
  claim pinned on synthetic data: 100.0 vs 96.7 on the composite fixture);
  repeat finds bit-identical.
- Full gates with the new DLL: `shm_test` ALL PASSED; `shm_stress` **364/364**;
  F435 acceptance MD5 `3697BD259FD93424E5908782F1C9F0F8` unchanged; HSSM 90/90
  TP and output byte-identical to `fast_final.txt` (p50 stripped).
- Real-data equivalence: the note-014/015 context+mask numbers were produced by
  the same canvas+mask construction (probe-side), which this export now wraps.

## Verdict

SHIPPED. The reviewer's "make the right thing the easy thing" requirement is
met: one call, no mask plumbing for the caller, LabVIEW recipe documented.
Docs updated: `shm_api.h` (full contract), `USER_MANUAL.md` §6.1 (corrected the
wrong "you do not need to add margin yourself" advice) + new §6.7 + API summary,
`labview/README.md` (new section with CLFN wiring).

## Honest caveats

- The stress fixture shows context 100.0 vs tight 96.7 — the tight penalty is
  fixture-dependent (F435: −30 pts; case1 composite: −3.3). The export never
  *loses* (context ≥ tight in every fixture tested), but its benefit scales
  with how many strong edges cross the ROI border.
- `context_pad` larger than the reviewer's tested range is accepted but
  unvalidated; docs recommend 12.
