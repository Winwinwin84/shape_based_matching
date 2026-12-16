"""B5: strip dataset for CTC recognition training.

labels.jsonl rows: {"file": "strips/x.png", "text": "...", "h": 48, "w": int}
Padded to a width bucket (multiple of 8, cap 320). Pad value 0 in normalized
space (PP-OCR convention). Augment: width stretch, brightness/contrast,
blur, noise.
"""

import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from model import CHARSET

H = 48
W_CAP = 320
CHAR2IDX = {ch: i + 1 for i, ch in enumerate(CHARSET)}


def load_rows(labels_path):
    rows = [json.loads(l) for l in open(labels_path, encoding="utf-8")]
    return [r for r in rows if all(c in CHAR2IDX for c in r["text"])]


def encode(text):
    return [CHAR2IDX[c] for c in text]


def bucket_w(w):
    return int(min(W_CAP, max(16, np.ceil(w / 8) * 8)))


def load_strip(path, stretch=1.0):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if stretch != 1.0:
        nw = max(8, int(round(img.shape[1] * stretch)))
        img = cv2.resize(img, (nw, H), interpolation=cv2.INTER_AREA)
    return img


def augment(img, rng):
    if rng.random() < 0.6:
        img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.3) + rng.uniform(-30, 30), 0, 255)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0, 1.0))
    if rng.random() < 0.5:
        img = np.clip(img + rng.normal(0, rng.uniform(2, 8), img.shape), 0, 255)
    return img.astype(np.uint8)


def to_blob(img, bucket):
    """uint8 [h,w,3] -> float32 [3,H,bucket] normalized, right-padded with 0."""
    if img.shape[0] != H:
        img = cv2.resize(img, (max(8, int(img.shape[1] * H / img.shape[0])), H))
    if img.shape[1] > bucket:
        img = img[:, :bucket]
    x = np.zeros((H, bucket, 3), np.float32)
    x[: img.shape[0], : img.shape[1]] = img
    x = (x / 255.0 - 0.5) / 0.5
    return x.transpose(2, 0, 1)


class StripDataset(Dataset):
    def __init__(self, root, rows, train=True):
        self.root = root
        self.rows = rows
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rng = np.random.default_rng((17 if self.train else 71) + i * 104729 + getattr(self, "epoch", 0))
        r = self.rows[i]
        stretch = rng.uniform(0.85, 1.15) if self.train else 1.0
        img = load_strip(os.path.join(self.root, r["file"]), stretch)
        if self.train:
            img = augment(img, rng)
        bucket = bucket_w(img.shape[1])
        x = torch.from_numpy(to_blob(img, bucket))
        y = torch.tensor(encode(r["text"]), dtype=torch.long)
        return x, y, torch.tensor(bucket // 8, dtype=torch.long), torch.tensor(len(y), dtype=torch.long)


def collate(batch):
    xs, ys, wl, tl = zip(*batch)
    wmax = max(x.shape[2] for x in xs)
    pad = [torch.nn.functional.pad(x, (0, wmax - x.shape[2])) for x in xs]
    return (torch.stack(pad), torch.cat(ys), torch.stack(wl), torch.stack(tl))
