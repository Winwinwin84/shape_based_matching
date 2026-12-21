"""DS6 builder (reviewer P0.1): self-rotation set with EXACT ground truth.

Scene 1 of F435 (112_46_P.png) is the template's own source (byte-exact crop),
so the truth pose is exact by construction. Rotate it by known angles and add
known sub-pixel translations; the truth pose goes through the SAME affine, so
any detection error is pure engine error (no instance variation).

Angles: 0..355 step 5 (72). Phases (extra translation): (0,0) (0.5,0) (0,0.5)
(0.5,0.5) -> samples the fractional-pixel phase of the lattice. 288 images.
Same canvas, part never clipped (farthest corner ~395 px
from centre inside the 965x1080 frame at every angle).
"""
import csv, os, shutil
import numpy as np, cv2

SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS6'
SCENE = '112_46_P.png'
PHASES = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]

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
for ang in range(0, 360, 5):
    for pi, (dx, dy) in enumerate(PHASES):
        M = cv2.getRotationMatrix2D((cx, cy), float(ang), 1.0)
        M[0, 2] += dx
        M[1, 2] += dy
        rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        p = cv2.transform(np.array([[[tx, ty]]], dtype=np.float64), M)[0][0]
        name = f'self_a{ang:03d}_p{pi}.png'
        cv2.imwrite(os.path.join(DST, 'images', name), rot)
        rows.append(dict(image=name, angle=float(ang), phase=pi,
                         dx=dx, dy=dy,
                         truth_x=round(float(p[0]), 3), truth_y=round(float(p[1]), 3),
                         truth_angle=(ta + ang) % 360.0))

with open(os.path.join(DST, 'manifest.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wtr.writeheader(); wtr.writerows(rows)
print(f'wrote {len(rows)} images to {DST}\\images (truth: exact affine of '
      f'({tx},{ty},{ta}) through the same matrix)')
