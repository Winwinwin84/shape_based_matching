"""Dataset 5 builder: DS1_a = F435 (dataset 1) scenes + 30 random-angle rotations
each, template copied, manifest CSV. Rotation is about the scene centre with the
SAME canvas size (verified: the part's farthest corner is ~395 px from the centre,
inside the 965x1080 frame at every angle, so the part is never clipped).

Ground truth for a rotation of theta: truth point transformed by the SAME affine
matrix; truth angle becomes a0 +/- theta (sign calibrated in ds5_run.py).
"""
import csv, os, shutil
import numpy as np, cv2

SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS5'
NROT, SEED = 30, 42

os.makedirs(os.path.join(DST, 'DS1_a'), exist_ok=True)
os.makedirs(os.path.join(DST, 'Template'), exist_ok=True)
os.makedirs(os.path.join(DST, 'result'), exist_ok=True)
shutil.copy2(os.path.join(SRC, 'Template', 'Template_F435.png'),
             os.path.join(DST, 'Template', 'Template_F435.png'))

truth = {r['scene']: r for r in csv.DictReader(open(os.path.join(SRC, 'truth.csv')))}
rng = np.random.default_rng(SEED)
rows = []
for scene in sorted(truth):
    img = cv2.imread(os.path.join(SRC, scene), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    cx, cy = w / 2.0, h / 2.0
    stem = scene[:-4]
    t = truth[scene]
    tx, ty, ta = float(t['x']), float(t['y']), float(t['angle'])

    # the original copy (applied angle 0)
    shutil.copy2(os.path.join(SRC, scene), os.path.join(DST, 'DS1_a', scene))
    rows.append(dict(image=scene, base=scene, applied_angle=0.0,
                     truth_x=tx, truth_y=ty, truth_angle=ta))

    angles = np.round(rng.uniform(0, 360, NROT), 2)
    for k, ang in enumerate(angles, 1):
        M = cv2.getRotationMatrix2D((cx, cy), float(ang), 1.0)
        rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        # truth point through the SAME matrix
        p = cv2.transform(np.array([[[tx, ty]]], dtype=np.float64), M)[0][0]
        name = f'{stem}_r{k:02d}_{ang:.2f}.png'
        cv2.imwrite(os.path.join(DST, 'DS1_a', name), rot)
        rows.append(dict(image=name, base=scene, applied_angle=float(ang),
                         truth_x=round(float(p[0]), 3), truth_y=round(float(p[1]), 3),
                         truth_angle=ta))

with open(os.path.join(DST, 'manifest.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=['image', 'base', 'applied_angle',
                                        'truth_x', 'truth_y', 'truth_angle'])
    wtr.writeheader()
    wtr.writerows(rows)
print(f'wrote {len(rows)} images (5 originals + {5*NROT} rotations) to {DST}\\DS1_a')
