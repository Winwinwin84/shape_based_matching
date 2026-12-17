# OCR/OCV project status — session handoff

Last updated: 2026-12-17 ~11:55 (B5c training RUNNING since 10:57, ETA ~14:15–14:30; epoch 5 CTC 0.2079 = healthy steep descent)

Read-to-run status for continuing Track B (B1–B15) + RELEASE (R1–R3) on
`feature/ocr-ocv`. Companion docs: `ocr/USAGE.md` (how to use),
`ocr/DATASET.md` (data recipes), `ocr/MODELS.md` (provenance),
`..\CODE_OCR_ROADMAP.md` (phase table, untracked).

## 1. Where things are

| Thing | Path / value |
|---|---|
| Branch worktree | `D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv` @ `feature/ocr-ocv` HEAD `2ecd1c4` |
| Release worktree | `D:\OpenCode\Projects\Bitmap_Vision\release_r1` @ `release/r1-merge` HEAD `524f7aa` |
| Branch build | `..\build_ocr_ocv` (`cmake --build ..\build_ocr_ocv --config Release --target shm shm_ocr_test`) |
| Release build | `..\build_r1` (configured with `-DOpenCV_DIR=D:/OpenCode/deps/opencv/build -DONNXRUNTIME_DIR=D:/OpenCode/deps/onnxruntime`) |
| Runtime PATH prefix | `D:\OpenCode\deps\opencv\build\x64\vc16\bin;D:\OpenCode\deps\onnxruntime\lib` |
| Datasets + packages | `C:\Users\Winston\AppData\Local\Temp\opencode\b1data` (`eval_b3`, `rec_crop_train2/val2/hold2`, `pkg_final`, `pkg_baseline`, smoke sets) |
| Run exes from | repo root (shm_test needs it); PATH prefix above |

Nothing is pushed (local commits only, by design). Main worktree
(`shape_based_matching`) has a dirty `line2Dup.cpp` — do not touch; that is
why `feature/shm-dll-api` was NOT fast-forwarded yet.

## 2. Phase status

| Phase | Status |
|---|---|
| B1–B4, B7–B9 code, B11–B15 code | ✅ committed (see git log; reports in `ocr/*.txt`) |
| B3 baseline | ✅ synthetic detR 0.763 read 0.733 CER 0.361 (PP-OCR v5 zero-shot) |
| B4 detector | ✅ recall 0.811 / prec 0.951 / mIoU 0.682; `ocr/train_det/textdet.onnx` sha `6c7c7f7e…` |
| B5 baseline rec | ✅ PP-OCR strip CER 0.0211 (`bb0cf93`) |
| B5b rec (GT-quad crops) | ✅ trained but weak: hold CER 0.0872 exact 0.699; engine read 0.293 CER 0.345. Model on disk now: `chiprec.onnx` sha `f967ed2f…` |
| **B5c rec (det-box crops)** | 🔄 **RUNNING** since 10:57 (shell `sh_281ef5fe0001JmR4nOPcPu52lC`, PID python); epoch 5 CTC 0.2079 = healthy; ETA ~14:15–14:30. Output file: `C:\Users\Winston\.local\share\opencode\shell\7b539540b82ea1a71139f586663acdd9b04aef6a\sh_281ef5fe0001JmR4nOPcPu52lC.out` |
| B6 quantization | ⬜ harness ready `ocr/bench/quantize_b6.py`, needs final model |
| B10 acceptance run | ⬜ needs final model; idle CPU only |
| B15 OCV A/B | ⬜ harness ready `ocr/bench/ocv_ab_b15.py`, needs final model |
| R1 merge | 🔄 `release/r1-merge` @ `698ffd6` (code2d + ocr-ocv synced thru `064b984`), rebuilt green: shm_test ALL PASSED, code api 120/120, grade 30/30, pipeline 26/26, ocr --pattern 15/15. Still pending: shm_stress + shm_vision_stress on idle CPU, full shm_ocr_test with final model |
| R2 packaging | 🔄 `tools/make_release.ps1` + `THIRD-PARTY-NOTICES.md` committed; **dry-run verified** (complete CPU pack: dlls+models+docs+VERSION+SHA256SUMS). Final run pending B5c model |
| R3 sign-off | ⬜ numbers + roadmap snapshot at the end |

## 3. NEXT ACTION — B5c is RUNNING; wait for completion (~14:15–14:30)

Training is live (do NOT relaunch). Check the output file / report on disk
when the completion notification lands — and **verify against disk** (report
mtime + `chiprec.onnx` SHA) because the harness has delivered fake
"completed" notifications before.

If it died mid-run, relaunch WITH resume (checkpoint `<out>.ckpt.pt` saved
every epoch):
```
cd D:\OpenCode\Projects\Bitmap_Vision\ocr_ocv
$b="C:\Users\Winston\AppData\Local\Temp\opencode\b1data"
python -u ocr\train_rec\train_rec.py --train $b\rec_crop_train2 --val $b\rec_crop_val2 --hold $b\rec_crop_hold2 --epochs 25 --resume --out ocr\train_rec\chiprec.onnx --embed-out ocr\train_rec\chiprec_embed.onnx --report ocr\train_rec\rec_train_report.txt
```

- Data: `rec_crop_train2` = 25456 strips (tight GT + **actual det-box crop**
  + 1 jitter per line, from 4500 full images), val2 1827, hold2 3661.
- Health check: epoch 0 CTC ~2.8 then steep fall (epoch 5 ~0.3). **A plateau
  near 1.87 = data bug** (happened twice: filename collision, width cap).
- `rec_full_train2` is INCOMPLETE (synth_chip was killed; no annotations.jsonl)
  — do NOT crop from it; regenerate first if you want the extra 4500 images.

## 4. Chain after B5c completes

1. Sanity: CTC fell properly; hold CER target ≲ 0.04 (was 0.087).
2. Rebuild package (**`--unclip 0` is mandatory** — TextNet probmap boxes are
   already tight; unclip margin destroyed rec):
   ```
   python ocr\train\make_package.py --det ocr\train_det\textdet.onnx --rec ocr\train_rec\chiprec.onnx --embed ocr\train_rec\chiprec_embed.onnx --out $b\pkg_final --name ocr-chip-marks --version 1.0.0-synth --unclip 0
   ```
3. Full acceptance: `..\build_ocr_ocv\Release\shm_ocr_test.exe $b\pkg_final $b\eval_b3 240`
   Gates now per-difficulty (`77d13f9`): easy read>0.90 CER<0.05, medium
   read>0.75 CER<0.12, hard report-only (det recall 0.53 caps it; PP-OCR det
   is worse at 0.36). Also: OCV PASS/FAIL/REJECT cases, embed round-trip,
   determinism, concurrency, rotation/glare robustness.
4. Commit B5c report + results.
5. B6: `python ocr\bench\quantize_b6.py --det ocr\train_det\textdet.onnx --rec ocr\train_rec\chiprec.onnx --det-data $b\det_val --rec-data $b\rec_crop_val2 --out ocr\quant_curve_b6.txt` (idle CPU).
6. B15: `python ocr\bench\ocv_ab_b15.py ..\build_ocr_ocv\Release\shm.dll $b\pkg_final $b\eval_b3 120` → text vs embed confusion tables; commit.
7. B10: idle-CPU acceptance run + rerun `ocr\bench\zeroshot_b3.py` for clean latency → `ocr/acceptance_b10.txt`; commit.
8. R1: in `release_r1`: `git merge feature/ocr-ocv` (new commits since merge: `492818c 44930c8 2b1c4ab 77d13f9 2ecd1c4` — expect clean or trivial conflicts), rebuild `build_r1`, rerun ALL suites incl. full shm_ocr_test with final pkg. Fast-forward `feature/shm-dll-api` only if main worktree's dirty `line2Dup.cpp` is untouched by the merge (it likely is — leave it to the user otherwise).
9. R2: `powershell tools\make_release.ps1 -BuildDir ..\build_ocr_ocv\Release -ModelPkgs @("$b\pkg_final") -OutDir C:\release` → verify SHA256SUMS + VERSION; commit report.
10. R3: final numbers into `..\CODE_OCR_ROADMAP.md` status rows + tag decision; do NOT push.

## 5. Current measured numbers (honest, synthetic-only)

| Metric | Value | Reference |
|---|---|---|
| Engine read / CER (B5b model) | 0.293 / 0.345 | PP-OCR zero-shot 0.733 / 0.361 |
| — easy / med / hard read | 0.500 / 0.204 / 0.087 | rec exact on det boxes |
| rec on GT quads (hold) | CER 0.087 exact 0.699 | PP-OCR rec on GT crops CER 0.021 |
| det recall/prec/mIoU | 0.811 / 0.951 / 0.682 | det box mean IoU on eval 0.676 |
| det match easy/med/hard | 1.000 / 0.887 / 0.527 | caps aggregate read at ~0.80 |

Real IC-chip samples still pending from user — all numbers are synthetic
(`synth_chip.py` seeds documented in `ocr/DATASET.md`).

## 6. Gotchas (learned the hard way)

- **Harness notifications lie**: several "shell completed" messages this
  session replayed stale/fabricated output. ALWAYS verify long-job results on
  disk (report file mtime + model sha) before acting.
- Engine det contours scale by **probmap** dims (TextNet probmap = input/4;
  PP-OCR exports full-res) — `1df015a`.
- Final package needs `--unclip 0`; baseline pkg recipe:
  `--det-input x --det-output sigmoid --rec-input x --rec-output softmax --max-side 960 --rec-probs --charset @en_charset.txt`.
- ONNX contracts: det `input[1,3,H,W]` ((u8/255−0.5)/0.5, BGR, 320) →
  `probmap[1,1,H/4,W/4]`; rec `input[N,3,48,W]` (mult 8, cap 320) →
  `logits[N,T,41]`; embed → `embed[N,256]`. Charset 41 chars, blank=0.
- Two unrelated user python processes (OpenVino yolo_env) exist — never kill;
  only kill own PIDs.
- `C:\Users\Winston\AppData\Local\Temp\opencode\inspect.py` shadows stdlib
  `inspect` for scripts run from that dir — run debug scripts from `dbg1\`.
- Debug artifacts (`dbg1/`, `shm_test_result.png`, smoke_* files) never commit.
- Benchmarks only on idle CPU (background training corrupts latency numbers).
- pkg_final on disk currently contains the WEAK B5b model — rebuild in step 4.2.

## 7. Commit ledger (this session, oldest first)

`1df015a` probmap-scale fix + crop_strips · `6da5395` crop naming/width fixes ·
`36d6fac` R2 prep (make_release.ps1, notices) · `be2165d` B4 results ·
`bb0cf93` B5 baseline · `740770a` B9 · `b43dbef` B11–B15 · `214303a` B14/B15
docs+bench · `88a2fb3` USAGE.md · `492818c` gitignore · `44930c8` crop --det
mode · `2b1c4ab` B5b report · `77d13f9` per-difficulty gates · `2ecd1c4`
train checkpoint/resume · `064b984` ocr_status.md. Release `release/r1-merge`:
`fbbe95a` code2d merge, `524f7aa` ocr-ocv merge, `698ffd6` Track B sync.
