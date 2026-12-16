# B1 — IC-chip marking dataset (synthetic renderer + labeling tool)

Tools: `ocr/tools/synth_chip.py` (renderer), `ocr/tools/label_chip.py` (real-sample quad labeler).
Everything is deterministic: same `--seed` + args ⇒ byte-identical dataset.
Datasets are generated into a scratch dir (not committed); regenerate with the commands below.

## Product lines & charset inventory

Real IC top-side laser marks are uppercase alphanumeric with sparse punctuation.
Three synthetic product lines model the observed patterns:

| Product | Line patterns (regex-ish) | Examples |
|---|---|---|
| MCU | brand+family+serial / YYWW date code / lot code | `SHML01256`, `2816`, `M2W14` |
| DISCRETE | JEDEC-style part / 4-digit batch | `2N3845`, `MC210`, `7057` |
| SENSOR | `#`-prefixed part / `LOT X#-##` / `X.#` | `#H4191`, `LOT N2-92`, `R1G17` |

**Charset (union):** `A–Z 0–9 - . / #` plus space (40 chars). Lowercase deliberately excluded
(rare on IC marks; keeps the CTC label space small for the fine-tuned recognizer).

## Font inventory (offline synthesis only, nothing redistributed)

Installed Windows TrueType faces, chosen to cover the DIN-like / monospace /
grotesque styles seen on real laser-marked packages: Bahnschrift (DIN-like),
Arial, Arial Bold, Consolas, Consolas Bold, Courier New Bold, Lucida Console,
Verdana, Tahoma Bold, Segoe UI, Georgia. Fonts are used only to synthesize
training images; no font assets enter the product or the model package.

## Degradation model

Per image: epoxy base colour (5 BGR presets) + fine grain + mottling, optional
pin-1 dimple; text etched with per-pixel laser-power ripple; then geometry
(rotation ±0.8–1.6°, perspective tilt 1–2.6%, parabolic curvature ±3–7 px);
then photometrics (uneven lighting, specular glare, defocus blur, sensor
noise, sparse speckle). Three difficulty tiers:

| tier | text px | etch Δlevels | blur σ | noise σ | glare p | tilt % | curv px |
|---|---|---|---|---|---|---|---|
| easy | 44–64 | 45–75 | 0–0.6 | 1.5–3.5 | 0.10 | 1.0 | ±3 |
| medium | 32–50 | 30–55 | 0.4–1.1 | 2.5–6.0 | 0.30 | 1.8 | ±5 |
| hard | 22–36 | 20–40 | 0.8–1.6 | 4–9.0 | 0.50 | 2.6 | ±7 |

## Datasets (regeneration commands)

```
python ocr/tools/synth_chip.py --mode full   --out <d>/eval_b3   --count 240   --seed 3001
python ocr/tools/synth_chip.py --mode full   --out <d>/det_train --count 1500  --seed 4001
python ocr/tools/synth_chip.py --mode full   --out <d>/det_val   --count 300   --seed 4002
python ocr/tools/synth_chip.py --mode strips --out <d>/rec_train --count 15000 --seed 5001
python ocr/tools/synth_chip.py --mode strips --out <d>/rec_val   --count 1500  --seed 5002
python ocr/tools/synth_chip.py --mode strips --out <d>/rec_hold  --count 2000  --seed 6001
```

`eval_b3` is the fixed zero-shot/fine-tune evaluation set; `det_*` feed B4;
`rec_*` feed B5 (held-out set uses a disjoint seed ⇒ unseen text/font draws).
Annotations: `annotations.jsonl` (per line: text + 4-corner quad in px),
`labels.jsonl` for strips; `manifest.json` records seed/params per set.

### B5b: deployment-matched rec crops (rec_crop_*)

Strip renders alone left a domain gap vs deployment crops (rec on det/GT
quad crops of full images read far worse than on clean strips). Additional
sets generated with `--mode full` and cropped with
`ocr/tools/crop_strips.py` (GT quad -> 48px strip; train adds one jittered
variant per line, scale 0.85-1.25 shift +-4px, to cover detector box error):

```
python ocr/tools/synth_chip.py --mode full --out <d>/rec_full_train --count 4500 --seed 7001
python ocr/tools/synth_chip.py --mode full --out <d>/rec_full_val   --count 500  --seed 7002
python ocr/tools/synth_chip.py --mode full --out <d>/rec_full_hold  --count 1000 --seed 8001
python ocr/tools/crop_strips.py --data <d>/rec_full_train --out <d>/rec_crop_train --jitter 1
python ocr/tools/crop_strips.py --data <d>/rec_full_val   --out <d>/rec_crop_val   --jitter 0
python ocr/tools/crop_strips.py --data <d>/rec_full_hold  --out <d>/rec_crop_hold  --jitter 0
```

18090 / 1008 / 2011 cropped strips (hold seed family disjoint from train).

## Real-sample status

No user IC-chip images are available in the repo yet ⇒ all Track B metrics are
measured on synthetic data; re-evaluation on real samples is pending.
`label_chip.py` is ready for that pass (4-click quad + typed text per line,
sidecar JSON compatible with the synth annotation schema).

## Known synthetic-vs-real gaps (honesty list)

- Epoxy texture is procedural noise, not photographed fiberglass weave.
- No package silkscreen logos / 2D codes / wire or pad clutter in-frame.
- Curvature is a global parabolic warp, not true barrel of a domed package.
- Font set is Windows-only; real laser marks sometimes use vendor-specific fonts.
