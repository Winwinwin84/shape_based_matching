"""DS8 builder: skew (shear) set with EXACT ground truth.

The engine matches rotation + uniform scale only - skew/affine is a documented
limit (P5, Pattern03 scene 2). The owner has no real skewed samples, so skew
is synthesized: the template's own source scene (112_46_P.png, byte-exact
source - DS6 method) is warped with a KNOWN affine whose linear part is
L = R(rot) * Shear(shear): horizontal shear k = tan(shear) about the part
centre, optionally composed with a rotation. Truth is exact by construction:

  truth_x/y   = the warp's fixed point (the part centre) - unambiguous.
  truth_angle = truth.csv angle + the POLAR-DECOMPOSITION rotation of L, i.e.
                the best rigid approximation of the affine (what a
                rotation-only matcher should ideally return; for pure shear s
                this is exactly s/2 toward the shear direction).
  truth_scale = sqrt(det L) = 1 (shear and rotation are area-preserving).

Levels: pure shear {0,2,4,6,8,10,15,20,30} deg both signs (17) + rotation
interaction {30,45,60,120} x {+/-8..20} (6) = 23 images. The ROI crop corners
are carried through the same matrix so overlays can draw the true (sheared)
box. Layout per docs/review/TEST_RULES.md.
"""
import csv, os, shutil, math
import numpy as np, cv2

SRC = r'D:\OpenCode\Projects\BitmapAI\Image\F435'
DST = r'D:\OpenCode\Projects\BitmapAI\Image\DS8'
SCENE = '112_46_P.png'
ROI = (256, 215, 287, 228)  # byte-exact crop rect (note 014 audit)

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

def lin(rot_deg, shear_deg):
    """Linear part: cv2-convention rotation composed with horizontal shear."""
    k = math.tan(math.radians(shear_deg))
    S = np.array([[1.0, k], [0.0, 1.0]])
    t = math.radians(rot_deg)
    R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    return R @ S

def polar_angle(L):
    """Rotation angle (cv2 convention, degrees) of the polar factor of L."""
    U, _, Vt = np.linalg.svd(L)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return math.degrees(math.atan2(R[0, 1], R[0, 0]))

cases = []
for s in (0, 2, 4, 6, 8, 10, 15, 20, 30):
    for sign in ((1, -1) if s else (1,)):
        sh = sign * s
        tag = 's00' if s == 0 else f's{abs(sh):02d}{"p" if sh > 0 else "m"}'
        cases.append((0, sh, tag))
for rot, sh in ((30, 8), (30, -8), (45, 15), (45, -15), (60, 10), (120, 20)):
    cases.append((rot, sh, f'r{rot:03d}_s{abs(sh):02d}{"p" if sh > 0 else "m"}'))

x0, y0, x1, y1 = ROI[0], ROI[1], ROI[0] + ROI[2], ROI[1] + ROI[3]
roi_corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)

rows = []
for rot, sh, tag in cases:
    L = lin(rot, sh)
    alpha = polar_angle(L)
    M = np.array([[L[0, 0], L[0, 1], tx - (L[0, 0] * tx + L[0, 1] * ty)],
                  [L[1, 0], L[1, 1], ty - (L[1, 0] * tx + L[1, 1] * ty)]])
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    cc = cv2.transform(roi_corners[None], M)[0]
    name = f'skew_{tag}.png'
    cv2.imwrite(os.path.join(DST, 'images', name), warped)
    r = dict(image=name, rot_deg=rot, shear_deg=sh,
             truth_x=round(tx, 3), truth_y=round(ty, 3),
             truth_angle=round((ta + alpha) % 360.0, 3),
             truth_scale=round(math.sqrt(abs(np.linalg.det(L))), 4),
             polar_rot_deg=round(alpha, 3))
    for i in range(4):
        r[f'c{i}x'] = round(float(cc[i][0]), 2)
        r[f'c{i}y'] = round(float(cc[i][1]), 2)
    rows.append(r)

with open(os.path.join(DST, 'manifest.csv'), 'w', newline='') as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wtr.writeheader(); wtr.writerows(rows)
print(f'wrote {len(rows)} images to {DST}\\images '
      f'(fixed point ({tx},{ty}), truth_angle = {ta} + polar rot of L)')
