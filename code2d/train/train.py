"""A11: train the quad detector on the A10 synthetic dataset and export ONNX.

Split: variants are held out whole (even-index variants train, odd-index
variants evaluate), so the evaluation frames contain symbols the model never
saw during training.  Negatives are split alternately.

    python train.py --data <shm_code_data --gen output dir> \
        --epochs 60 --out detector.onnx --report train_report.txt
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from dataset import Code2DDataset, load_rows, split_rows
from eval_detect import eval_onnx_arrays
from model import QuadNet, bce_dice_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="shm_code_data --gen output directory")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="detector.onnx")
    ap.add_argument("--report", default="train_report.txt")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)

    manifest = os.path.join(args.data, "annotations.tsv")
    rows = load_rows(manifest)
    train_rows, eval_rows = split_rows(rows)
    print(f"dataset: {len(rows)} rows -> train {len(train_rows)} / eval {len(eval_rows)}")

    train_ds = Code2DDataset(args.data, train_rows, train=True)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                         num_workers=0)

    model = QuadNet()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log = []
    t0 = time.time()
    for epoch in range(args.epochs):
        train_ds.epoch = epoch
        model.train()
        tot = 0.0
        for x, y in loader:
            opt.zero_grad()
            loss = bce_dice_loss(model(x), y)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * x.shape[0]
        sched.step()
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d} loss {tot / len(train_ds):.4f} "
                  f"({time.time() - t0:.0f}s)")

    model.eval()

    # ONNX export with the exact C++ tensor contract.
    dummy = torch.zeros(1, 3, 320, 320, dtype=torch.float32)
    torch.onnx.export(model, dummy, args.out, input_names=["input"], output_names=["probmap"],
                      opset_version=18, do_constant_folding=True)
    # The torch 2.16 exporter may split weights into <out>.data; re-save as one
    # self-contained file so the model package manifest lists a single ONNX.
    import onnx
    m = onnx.load(args.out)
    onnx.save(m, args.out)
    ext = args.out + ".data"
    if os.path.exists(ext):
        os.remove(ext)
    size = os.path.getsize(args.out)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"exported {args.out} ({size} bytes) sha256={sha}")

    # Evaluate the exported ONNX (what the C++ runtime will run).
    import onnxruntime as ort
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    report = eval_onnx_arrays(sess, args.data, eval_rows)
    lines = [
        "A11 quad-detector training report",
        f"generated_by=code2d/train/train.py epochs={args.epochs} batch={args.batch} lr={args.lr}",
        f"model={os.path.basename(args.out)} bytes={size} sha256={sha}",
        f"train_frames={len(train_rows)} eval_frames={len(eval_rows)} "
        "(held-out variants, never seen in training)",
        f"train_seconds={time.time() - t0:.0f}",
    ] + report
    text = "\n".join(lines) + "\n"
    print(text)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
