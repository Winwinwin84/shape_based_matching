"""DS5 builder v2 (angle-test set, rebuilt 2026-12-21).

The first DS5 was withdrawn: its images were generated from the wrong source
folder. This rebuild uses the five F435 scenes named by the owner:
19_142, 28_120, 81_163, 112_46, 209_150.

Construction: per scene, 30 random rotation angles (seed 20261221, uniform
0..360, 2 decimals) -> 5 x 30 = 150 images. The WHOLE scene is rotated with
getRotationMatrix2D(center, +deg, 1) + INTER_LINEAR + BORDER_REPLICATE (same
rendering as DS6). The part truth pose goes through the SAME affine, so the
only truth uncertainty left is the F435 annotation itself (112_46 exact; the
other four are VDM-reference, ~1 px approx). The part never clips: part centre
stays within ~225 px of the frame centre, template half-diagonal ~183 px,
frame half-extents 482x540 - asserted per rendered image.

Outputs: DS5\\images\\*.png, DS5\\manifest.csv (image, base, applied_angle,
truth_x, truth_y, truth_angle with truth_angle = base_angle + applied_angle;
ds5_run.py verifies the sign empirically), DS5\\Template\\Template_F435.png
(the test template), DS5\\README.md.
"""
import csv, os, shutil
import numpy as np, cv2

SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS5'
SCENES = ['19_142_P.png', '28_120_P.png', '81_163_P.png', '112_46_P.png', '209_150_P.png']
PER_SCENE = 30
SEED = 20261221
MARGIN = 195  # template half-diagonal (183) + slack; part centre must stay this far from every edge

os.makedirs(os.path.join(DST, 'images'), exist_ok=True)
os.makedirs(os.path.join(DST, 'Template'), exist_ok=True)
shutil.copy2(os.path.join(SRC, 'Template', 'Template_F435.png'),
             os.path.join(DST, 'Template', 'Template_F435.png'))

truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))}
rng = np.random.default_rng(SEED)

rows = []
for scene in SCENES:
    t = truth[scene]
    tx, ty, ta = float(t['x']), float(t['y']), float(t['angle'])
    img = cv2.imread(os.path.join(SRC, scene), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    cx, cy = w / 2.0, h / 2.0
    base = scene[:-4]
    angles = np.round(rng.uniform(0.0, 360.0, PER_SCENE), 2)
    for i, ang in enumerate(angles, start=1):
        M = cv2.getRotationMatrix2D((cx, cy), float(ang), 1.0)
        rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        p = cv2.transform(np.array([[[tx, ty]]], dtype=np.float64), M)[0][0]
        px, py = float(p[0]), float(p[1])
        assert min(px, py, w - 1 - px, h - 1 - py) >= MARGIN, \
            f'{scene} @{ang}: part centre ({px:.1f},{py:.1f}) too close to frame edge'
        name = f'{base}_r{i:02d}_{ang:.2f}.png'
        cv2.imwrite(os.path.join(DST, 'images', name), rot)
        rows.append(dict(image=name, base=scene, applied_angle=f'{ang:.2f}',
                         truth_x=round(px, 3), truth_y=round(py, 3),
                         truth_angle=round((ta + ang) % 360.0, 3)))

with open(os.path.join(DST, 'manifest.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wtr.writeheader(); wtr.writerows(rows)

with open(os.path.join(DST, 'README.md'), 'w') as f:
    f.write(f"""# DS5 v2 - full-circle angle test set (rebuilt 2026-12-21)

Sources (owner's choice): the five F435 scenes {', '.join(SCENES)}.
Per scene: {PER_SCENE} random rotation angles (seed {SEED}, uniform 0..360),
whole scene rotated with getRotationMatrix2D + INTER_LINEAR + BORDER_REPLICATE.
Total: {len(rows)} images in `images\\`, one row per image in `manifest.csv`.

Ground truth: the F435 truth pose pushed through the SAME affine, so the only
truth uncertainty is the F435 annotation itself - 112_46 is exact (template's
byte-exact source); the other four scenes carry VDM-reference poses (~1 px
approx). truth_angle = base_angle + applied_angle (sign verified by ds5_run).

Test template: `Template\\Template_F435.png`. Train 0..359 deg step 1 (360
variants), min_score 65. Measured (v2 run): 143/150 hits, 0 FP; the 7 misses
are all scene 19_142 (weakest instance) scoring 63.3-65.0, i.e. just below
the threshold - the poses are found at thr 63.

Runner: `docs/review/tools/ds5_run.py` -> `results.csv` + red-box overlays
with angle marker (.jpg, quality 90), both in `results\\`.

The first DS5 (2026-12 review cycle) was withdrawn: its images came from the
wrong source folder; this v2 replaces it.
""")

print(f'wrote {len(rows)} images to {DST}\\images; manifest + Template + README at DS5 root')
