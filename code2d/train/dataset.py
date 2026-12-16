"""A11: dataset over the shm_code_data A10 export (annotations.tsv + images/).

Each sample is (input tensor 3x320x320, probmap target 1x80x80).  The input
preprocessing mirrors the C++ OnnxQuadDetector exactly: resize to 320x320
(aspect ignored), BGR channel order (gray duplicated), (u8/255 - mean)/std.

Augmentation is applied to the image and the ground-truth quad together so the
annotation stays exact: rotation, mild perspective, scale, brightness /
contrast, Gaussian noise, laser-speckle-like grain, glare blob, blur.
"""

import csv
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

INPUT_W = 320
INPUT_H = 320
STRIDE = 4  # probmap is INPUT/4


def load_rows(manifest_path):
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0] == "image":
                continue
            if len(parts) < 14:
                raise ValueError(f"bad manifest line: {line[:60]}")
            rows.append(
                {
                    "image": parts[0],
                    "payload": parts[1],
                    "class": parts[2],
                    "condition": parts[3],
                    "variant": parts[4],
                    "quad": np.array([float(v) for v in parts[5:13]], dtype=np.float32),
                }
            )
    return rows


def variant_names_in_order(rows):
    """Unique variant names in manifest order (rows are grouped by variant)."""
    seen = []
    for r in rows:
        if r["variant"] not in seen:
            seen.append(r["variant"])
    return seen


def split_rows(rows):
    """Hold out whole variants (even train / odd eval); negatives alternate."""
    names = variant_names_in_order([r for r in rows if r["class"] != "none"])
    train_names = {n for i, n in enumerate(names) if i % 2 == 0}
    eval_names = {n for i, n in enumerate(names) if i % 2 == 1}
    train, ev, neg_i = [], [], 0
    for r in rows:
        if r["class"] == "none":
            (train if neg_i % 2 == 0 else ev).append(r)
            neg_i += 1
        elif r["variant"] in train_names:
            train.append(r)
        elif r["variant"] in eval_names:
            ev.append(r)
    return train, ev


def transform_quad(quad, M, perspective):
    """quad: 8 floats (x0,y0,...). M: cv2 transform matrix."""
    pts = quad.reshape(1, -1, 2).astype(np.float32)
    Mf = M.astype(np.float32)
    out = (cv2.perspectiveTransform(pts, Mf) if perspective else cv2.transform(pts, Mf))
    return out.reshape(-1).astype(np.float32)


def _speckle(img, rng, strength=0.3):
    f = img.astype(np.float32)
    gh = max(2, img.shape[0] // 6)
    gw = max(2, img.shape[1] // 6)
    grain = rng.normal(1.0, strength, (gh, gw)).astype(np.float32)
    grain = cv2.resize(grain, (img.shape[1], img.shape[0]))
    f *= grain
    return np.clip(f, 0, 255).astype(np.uint8)


def _glare(img, rng, strength=0.7):
    f = img.astype(np.float32)
    h, w = img.shape
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    sig = 0.16 * w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blob = np.exp(-(((xx - cx) ** 2 + ((yy - cy) * 3.0) ** 2) / (2 * sig * sig)))
    f += blob * (255.0 * strength)
    return np.clip(f, 0, 255).astype(np.uint8)


def augment(img, quad, rng):
    """img uint8 gray, quad 8 floats or None -> same shapes."""
    h, w = img.shape

    if quad is not None:
        # geometric: rotate +/-50 deg with white fill, keeping the quad exact
        if rng.random() < 0.8:
            ang = rng.uniform(-50.0, 50.0)
            scale = rng.uniform(0.7, 1.3)
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, scale)
            cos, sin = abs(M[0, 0]), abs(M[0, 1])
            nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
            M[0, 2] += nw / 2.0 - w / 2.0
            M[1, 2] += nh / 2.0 - h / 2.0
            img = cv2.warpAffine(img, M, (nw, nh), borderValue=255)
            quad = transform_quad(quad, M, perspective=False)
            w, h = nw, nh
        # mild perspective jitter
        if rng.random() < 0.5:
            j = 0.06
            src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            dst = src + rng.uniform(-j, j, (4, 2)).astype(np.float32) * np.array([w, h], np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            img = cv2.warpPerspective(img, M, (w, h), borderValue=255)
            quad = transform_quad(quad, M, perspective=True)

    # photometric
    if rng.random() < 0.7:
        img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-40, 40),
                      0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        k = rng.choice([0, 3, 5])
        if k:
            img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.6:
        sigma = rng.uniform(2, 14)
        img = np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        img = _speckle(img, rng, rng.uniform(0.15, 0.4))
    if rng.random() < 0.25:
        img = _glare(img, rng, rng.uniform(0.4, 0.9))
    return img, quad


def to_model_input(img, mean=0.5, stdv=0.5):
    """uint8 gray -> float32 CHW 3x320x320 exactly like the C++ preprocessor."""
    bgr = cv2.resize(img, (INPUT_W, INPUT_H))
    bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    x = (bgr.astype(np.float32) / 255.0 - mean) / stdv
    return x.transpose(2, 0, 1)


def quad_mask(quad):
    """quad 8 floats in 320x320 space -> binary target STRIDE-scaled."""
    m = np.zeros((INPUT_H, INPUT_W), np.uint8)
    if quad is not None:
        pts = quad.reshape(4, 2).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    small = cv2.resize(m, (INPUT_W // STRIDE, INPUT_H // STRIDE), interpolation=cv2.INTER_AREA)
    return (small > 0.25).astype(np.float32)[None, :, :]


class Code2DDataset(Dataset):
    def __init__(self, root, rows, train=True, augment_fn=None):
        self.root = root
        self.rows = rows
        self.train = train
        self.augment = augment_fn if augment_fn is not None else (augment if train else None)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rng = np.random.default_rng(self._seed(i))
        r = self.rows[i]
        img = cv2.imread(os.path.join(self.root, r["image"]), cv2.IMREAD_GRAYSCALE)
        quad = r["quad"] if r["class"] != "none" else None
        if self.augment is not None:
            img, quad = self.augment(img, quad, rng)
        # scale quad from image coords to the 320x320 model space
        if quad is not None:
            sx = INPUT_W / img.shape[1]
            sy = INPUT_H / img.shape[0]
            quad = quad * np.array([sx, sy] * 4, dtype=np.float32)
        x = torch.from_numpy(to_model_input(img))
        y = torch.from_numpy(quad_mask(quad))
        return x, y

    def _seed(self, i):
        base = 1234 if self.train else 9999
        return base + i * 7919 + getattr(self, "epoch", 0)


def raw_frames(root, rows):
    """Yield (row, img, quad_in_img_coords) without augmentation, for eval."""
    for r in rows:
        img = cv2.imread(os.path.join(root, r["image"]), cv2.IMREAD_GRAYSCALE)
        quad = r["quad"] if r["class"] != "none" else None
        yield r, img, quad
