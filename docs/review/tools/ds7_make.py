"""DS7 builder (reviewer P3.2 groundwork): self-SCALE set with EXACT ground truth.

Same source as DS6 (F435 scene 1 is the template's own source, byte-exact),
but scaled instead of rotated: scale the whole scene around its centre by a
known s and add the known sub-pixel translation phases; the truth pose goes
through the SAME affine, so any detection error is pure engine error.

Scales: 0.90..1.10 step 0.0125 (17) - straddling the production scale grid
of step 0.05 (truths land on and between grid points), so the trained model
can only snap to the nearest grid scale: the set quantifies what a finer
grid or a scale-refining ICP could recover. Phases: 4 sub-pixel translations
as in DS6. 68 images.
"""
import csv, os, shutil
import numpy as np, cv2

SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS7'
SCENE = '112_46_P.png'
PHASES = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]
SCALES = [round(0.90 + 0.0125 * i, 4) for i in range(17)]

os.makedirs(os.path.join(DST, 'images'), exist_ok=True)
os.makedirs(os.path.join(DST, 'Template'), exist_ok=True)
os.makedirs(os.path.join(DST, 'result'), exist_ok=True)
shutil.copy2(os.path.join(SRC, 'Template', 'Template_F435.png'),
             os.path.join(DST, 'Template', 'Template_F435.png'))

truth = next(r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))
             if r['scene'] == SCENE)
tx, ty, ta = float(truth['x']), float(truth['y']), float(truth['angle'])

img = cv2.imread(os.path.join(SRC, SCENE), cv2.IMREAD_GRAYSCALE)
h, w = img.shape
cx, cy = w / 2.0, h / 2.0

rows = []
for s in SCALES:
    for pi, (dx, dy) in enumerate(PHASES):
        M = cv2.getRotationMatrix2D((cx, cy), 0.0, s)
        M[0, 2] += dx
        M[1, 2] += dy
        out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        p = cv2.transform(np.array([[[tx, ty]]], dtype=np.float64), M)[0][0]
        name = f'self_s{s:.3f}_p{pi}.png'
        cv2.imwrite(os.path.join(DST, 'images', name), out)
        rows.append(dict(image=name, scale=s, phase=pi, dx=dx, dy=dy,
                         truth_x=round(float(p[0]), 3), truth_y=round(float(p[1]), 3),
                         truth_angle=ta, truth_scale=s))

with open(os.path.join(DST, 'manifest.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wtr.writeheader(); wtr.writerows(rows)
print(f'wrote {len(rows)} images to {DST}\\images (truth: exact affine of '
      f'({tx},{ty},{ta}, scale 1) through the same matrix)')
