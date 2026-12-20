"""B4: dataset over synth_chip.py --mode full output (annotations.jsonl + images/).

Sample = (float32 3xS xS input, 1xS/4xS/4 line-probmap target), S = INPUT.
Input preprocessing mirrors the future C++ preprocessor: BGR, (u8/255-0.5)/0.5.
Augmentation (train only) transforms image + quads jointly: small rotation,
scale jitter, brightness/contrast, extra noise/blur.
"""

import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

INPUT = 320
STRIDE = 4


def set_input(n):
    """Override the training/eval input side (must be a multiple of 16)."""
    global INPUT
    INPUT = n


def load_rows(ann_path):
    rows = []
    with open(ann_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            rec["quads"] = [np.array(ln["quad"], np.float32).reshape(4, 2) for ln in rec["lines"]]
            rows.append(rec)
    return rows


def augment(img, quads, rng):
    h, w = img.shape[:2]
    M = np.eye(3, dtype=np.float64)
    if rng.random() < 0.7:                      # small rotation (text stays upright)
        a = rng.uniform(-4.0, 4.0)
        M = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), a, rng.uniform(0.9, 1.1)), [0, 0, 1]]) @ M
    if rng.random() < 0.4:                      # mild perspective
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        dst = src + rng.uniform(-0.03, 0.03, (4, 2)).astype(np.float32) * np.array([w, h], np.float32)
        M = cv2.getPerspectiveTransform(src, dst) @ M
    img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if quads:
        q = cv2.perspectiveTransform(np.array(quads, np.float32).reshape(-1, 1, 2), M).reshape(-1, 4, 2)
        quads = list(q)
    if rng.random() < 0.7:
        img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.3) + rng.uniform(-30, 30), 0, 255)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0, 1.2))
    if rng.random() < 0.5:
        img = np.clip(img + rng.normal(0, rng.uniform(2, 8), img.shape), 0, 255)
    return img.astype(np.uint8), quads


def to_model_input(img):
    r = cv2.resize(img, (INPUT, INPUT))
    x = (r.astype(np.float32) / 255.0 - 0.5) / 0.5
    return x.transpose(2, 0, 1)


def quad_mask(quads, scale):
    """Fill quads (scaled to INPUT space) -> downsample STRIDE -> float target."""
    m = np.zeros((INPUT, INPUT), np.uint8)
    for q in quads:
        pts = (np.asarray(q, np.float32) * scale).reshape(4, 2).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    small = cv2.resize(m, (INPUT // STRIDE, INPUT // STRIDE), interpolation=cv2.INTER_AREA)
    return (small > 0.25).astype(np.float32)[None]


class TextDetDataset(Dataset):
    def __init__(self, root, rows, train=True):
        self.root = root
        self.rows = rows
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rng = np.random.default_rng((999 if self.train else 555) + i * 7919 + getattr(self, "epoch", 0))
        r = self.rows[i]
        img = cv2.imread(os.path.join(self.root, r["file"]), cv2.IMREAD_COLOR)
        quads = [q.copy() for q in r["quads"]]
        if self.train:
            img, quads = augment(img, quads, rng)
        if quads is None:
            quads = []
        sx = INPUT / img.shape[1]
        sy = INPUT / img.shape[0]
        scaled = [q * np.array([sx, sy], np.float32) for q in quads]
        return torch.from_numpy(to_model_input(img)), torch.from_numpy(quad_mask(scaled, 1.0))
