"""B4: train the text-line detector, evaluate box recall/precision, export ONNX.

    python train_det.py --train <det_train dir> --val <det_val dir> \
        --epochs 40 --out textdet.onnx --report det_train_report.txt
"""

import argparse
import hashlib
import json
import os
import time

import cv2
import numpy as np
import torch

from dataset import TextDetDataset, load_rows, set_input
import dataset
from model import TextNet, bce_dice_loss

PROB_THRESH = 0.5


def boxes_from_probmap(prob, scale_x, scale_y, min_side=2):
    """prob float32 [h,w] (model space) -> list of quads in ORIGINAL image px.
    scale_x/scale_y convert PROBMAP px -> original px (probmap is 4x smaller
    than the model input); min_side is in probmap px."""
    mask = (prob > PROB_THRESH).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        if len(cnt) < 4:
            continue
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(cnt)
        if bw < min_side or bh < min_side:
            continue
        box = cv2.boxPoints(((cx, cy), (bw, bh), ang))
        box[:, 0] *= scale_x
        box[:, 1] *= scale_y
        out.append(box.astype(np.float32))
    return out


def poly_iou(q1, q2, shape=(640, 640)):
    m1 = np.zeros(shape, np.uint8)
    m2 = np.zeros(shape, np.uint8)
    cv2.fillPoly(m1, [np.asarray(q1, np.int32).reshape(-1, 2)], 1)
    cv2.fillPoly(m2, [np.asarray(q2, np.int32).reshape(-1, 2)], 1)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return inter / max(1, union)


@torch.no_grad()
def evaluate(sess, root, rows):
    """Greedy IoU>=0.5 matching; returns recall, precision, mean IoU, per-difficulty."""
    gt_n = det_n = matched_n = 0
    ious = []
    per_diff = {}
    for r in rows:
        img = cv2.imread(os.path.join(root, r["file"]), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        x = ((cv2.resize(img, (dataset.INPUT, dataset.INPUT)).astype(np.float32) / 255.0 - 0.5) / 0.5)
        x = np.transpose(x, (2, 0, 1))[None]
        prob = sess.run(None, {"input": x})[0][0, 0]
        ph, pw = prob.shape
        preds = boxes_from_probmap(prob, w / pw, h / ph)
        pairs = sorted(((poly_iou(g, p, (h, w)), gi, pi)
                        for gi, g in enumerate(r["quads"]) for pi, p in enumerate(preds)), reverse=True)
        ug, up, m = set(), set(), []
        for iou, gi, pi in pairs:
            if iou < 0.5 or gi in ug or pi in up:
                continue
            ug.add(gi)
            up.add(pi)
            m.append(iou)
        gt_n += len(r["quads"])
        det_n += len(preds)
        matched_n += len(m)
        ious += m
        d = per_diff.setdefault(r["difficulty"], [0, 0, 0])
        d[0] += len(r["quads"])
        d[1] += len(m)
        d[2] += len(preds)
    rec = matched_n / max(1, gt_n)
    prec = matched_n / max(1, det_n)
    miou = float(np.mean(ious)) if ious else 0.0
    detail = {k: (v[1] / max(1, v[0]), v[1] / max(1, v[2])) for k, v in per_diff.items()}
    return rec, prec, miou, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="textdet.onnx")
    ap.add_argument("--report", default="det_train_report.txt")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--init", default="", help="warm-start weights file (fine-tune)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="training device (auto = cuda if available)")
    ap.add_argument("--input-size", type=int, default=320,
                    help="training/eval input side (multiple of 16); C++ manifest max_side must match")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training; evaluate + re-export the report for --out")
    args = ap.parse_args()
    if args.input_size % 16:
        ap.error("--input-size must be a multiple of 16")
    set_input(args.input_size)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))  # small model: more threads thrash

    train_rows = load_rows(os.path.join(args.train, "annotations.jsonl"))
    val_rows = load_rows(os.path.join(args.val, "annotations.jsonl"))
    print(f"train {len(train_rows)} / val {len(val_rows)} images")

    if args.eval_only:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(args.out, so, providers=["CPUExecutionProvider"])
        rec, prec, miou, detail = evaluate(sess, args.val, val_rows)
        size = os.path.getsize(args.out)
        sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
        lines = [
            "B4 text-line detector training report",
            f"generated_by=ocr/train_det/train_det.py epochs={args.epochs} batch={args.batch} lr={args.lr} seed={args.seed} input={args.input_size}",
            f"model={os.path.basename(args.out)} bytes={size} sha256={sha}",
            f"train_images={len(train_rows)} val_images={len(val_rows)} (disjoint seeds => unseen text/fonts)",
            "train_seconds=see prior run (eval-only rerun)",
            f"box recall@IoU0.5 = {rec:.4f}  precision = {prec:.4f}  mean IoU = {miou:.4f}",
            "per-difficulty (recall, precision): " + ", ".join(f"{k}: {v[0]:.3f}/{v[1]:.3f}" for k, v in sorted(detail.items())),
        ]
        text = "\n".join(lines) + "\n"
        print(text)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(text)
        return

    ds = TextDetDataset(args.train, train_rows, train=True)
    ds.epoch = 0
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0)

    model = TextNet()
    if args.init:
        # warm-start from the exported ONNX: constant folding fused BN into the
        # convs (initializer <name>_bias).  Load fused weights into the conv and
        # turn each BN into a pure bias layer (gamma=1, beta=fused bias, unit var).
        import onnx
        from onnx import numpy_helper
        init = {i.name: numpy_helper.to_array(i) for i in
                onnx.load(args.init).graph.initializer}
        new = {}
        for k, v in model.state_dict().items():
            if k.endswith(".0.weight"):
                new[k] = torch.from_numpy(init[k])
            elif k.endswith(".1.weight"):
                new[k] = torch.ones_like(v)
            elif k.endswith(".1.bias"):
                new[k] = torch.from_numpy(init[k.replace(".1.bias", ".0.weight_bias")])
            elif k.endswith(".1.running_mean"):
                new[k] = torch.zeros_like(v)
            elif k.endswith(".1.running_var"):
                new[k] = torch.ones_like(v)
            else:
                new[k] = torch.from_numpy(init[k].copy()) if k in init else v
        model.load_state_dict(new)
        print(f"warm-started from {args.init}")
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else args.device)
    model.to(device)
    print(f"device: {device}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    t0 = time.time()
    for ep in range(args.epochs):
        ds.epoch = ep
        model.train()
        tot = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = bce_dice_loss(model(x), y)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * x.shape[0]
        sched.step()
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:3d} loss {tot / len(ds):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    model.cpu()  # export + ORT eval stay on CPU (product runtime contract)

    # export with the C++ tensor contract (dynamic H/W, multiples of 16 enforced by caller)
    dummy = torch.zeros(1, 3, args.input_size, args.input_size, dtype=torch.float32)
    torch.onnx.export(model, dummy, args.out, input_names=["input"], output_names=["probmap"],
                      opset_version=18, do_constant_folding=True, dynamo=False,
                      dynamic_axes={"input": {2: "h", 3: "w"}, "probmap": {2: "h4", 3: "w4"}})
    import onnx
    onnx.save(onnx.load(args.out), args.out)          # fold external data
    ext = args.out + ".data"
    if os.path.exists(ext):
        os.remove(ext)
    size = os.path.getsize(args.out)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(args.out, so, providers=["CPUExecutionProvider"])
    rec, prec, miou, detail = evaluate(sess, args.val, val_rows)
    lines = [
        "B4 text-line detector training report",
        f"generated_by=ocr/train_det/train_det.py epochs={args.epochs} batch={args.batch} lr={args.lr} seed={args.seed} input={args.input_size}",
        f"model={os.path.basename(args.out)} bytes={size} sha256={sha}",
        f"train_images={len(train_rows)} val_images={len(val_rows)} (disjoint seeds => unseen text/fonts)",
        f"train_seconds={time.time() - t0:.0f}",
        f"box recall@IoU0.5 = {rec:.4f}  precision = {prec:.4f}  mean IoU = {miou:.4f}",
        "per-difficulty (recall, precision): " + ", ".join(f"{k}: {v[0]:.3f}/{v[1]:.3f}" for k, v in sorted(detail.items())),
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
