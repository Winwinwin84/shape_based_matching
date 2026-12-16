"""B5: CRNN+CTC recognizer for IC chip markings (self-trained).

Deviation note (documented honestly): the roadmap says "recognizer on synthetic
+ real labelled glyph strips"; PaddleOCR's fine-tune stack is impractical on
this CPU-only Windows box, so the recognizer is self-trained in torch (CRNN,
CTC loss) on the B1 synthetic strips. No AGPL code or weights involved.

Tensor contract (B7 C++ runtime must match):
    input  float32 [N,3,48,W]  BGR, (u8/255 - 0.5)/0.5, W multiple of 8
    output float32 [N,T,NC]    CTC logits, NC = 1 blank + len(charset)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# charset union from ocr/DATASET.md (space included: SENSOR lot lines use it)
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-./# "
NC = 1 + len(CHARSET)          # CTC blank at index 0


def cbr(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False),
        nn.BatchNorm2d(co),
        nn.ReLU(inplace=True),
    )


class RecNet(nn.Module):
    """48xW strip -> /8 width sequence -> BiLSTM -> CTC logits."""

    def __init__(self, nc=NC):
        super().__init__()
        self.conv = nn.Sequential(
            cbr(3, 32), nn.MaxPool2d(2),      # 24 x W/2
            cbr(32, 64), nn.MaxPool2d(2),     # 12 x W/4
            cbr(64, 128), nn.MaxPool2d(2),    # 6  x W/8
            cbr(128, 192),
        )
        self.seq = nn.Sequential(
            nn.Linear(192 * 6, 256),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(256, 256, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.head = nn.Linear(512, nc)

    def forward(self, x):
        f = self.conv(x)                       # [N,192,6,W/8]
        n, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(n, w, c * h)
        f = self.seq(f)
        f, _ = self.lstm(f)
        return self.head(f)                    # [N, W/8, NC]


def charset_maps():
    """index -> char for decoding (index 0 = blank)."""
    return {i + 1: ch for i, ch in enumerate(CHARSET)}


class EmbedNet(nn.Module):
    """B13: line-level glyph embedding from the trained rec conv trunk.

    Same input contract as RecNet; output [N,256] L2-normalized vector.
    Used for template enrollment + cosine-similarity OCV (embedding mode).
    """

    def __init__(self, rec: RecNet):
        super().__init__()
        self.rec = rec

    def forward(self, x):
        f = self.rec.conv(x)                       # [N,192,6,W/8]
        n, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(n, w, c * h)
        f = self.rec.seq(f)                        # [N,W/8,256]
        v = f.max(dim=1).values                    # [N,256]
        return torch.nn.functional.normalize(v, dim=1)


def greedy_decode(logits):
    """logits [T,NC] -> (text, mean peak prob)."""
    idx = logits.argmax(-1)
    out, prev, probs = [], -1.0, []
    import numpy as np
    mx = logits.max(-1)
    exp = np.exp(logits - mx[:, None])
    sm = exp / exp.sum(1, keepdims=True)
    for i, k in enumerate(idx):
        k = int(k)
        if k != prev and k != 0:
            out.append(CHARSET[k - 1])
            probs.append(float(sm[i, k]))
        prev = k
    return "".join(out), (sum(probs) / len(probs) if probs else 0.0)
