"""B5: train the CRNN+CTC recognizer, report CER on val + held-out strips,
export ONNX for the B7 runtime.

    python train_rec.py --train <rec_train> --val <rec_val> --hold <rec_hold> \
        --epochs 25 --out tisrec.onnx --report rec_train_report.txt
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from dataset import StripDataset, collate, load_rows, bucket_w, to_blob, load_strip
from model import RecNet, NC, greedy_decode, EmbedNet


def evaluate_strips(sess, root, rows, max_n=None):
    edits = chars = exact = n = 0
    for r in rows[:max_n]:
        img = load_strip(os.path.join(root, r["file"]))
        blob = to_blob(img, bucket_w(img.shape[1]))[None]
        logits = sess.run(None, {"input": blob})[0][0]
        text, _ = greedy_decode(logits)
        gt = r["text"]
        edits += lev(gt, text)
        chars += len(gt)
        exact += int(text == gt)
        n += 1
    return edits / max(1, chars), exact / max(1, n), n


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--hold", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="chiprec.onnx")
    ap.add_argument("--embed-out", default="chiprec_embed.onnx",
                    help="B13 line-embedding model exported from the rec trunk")
    ap.add_argument("--report", default="rec_train_report.txt")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--checkpoint", default="",
                    help="epoch checkpoint path (default: <out>.ckpt.pt); saved after every epoch")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the checkpoint (model+optimizer+schedule state)")
    ap.add_argument("--warm", default="",
                    help="warm-start model weights from a checkpoint (fresh optimizer/schedule)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="training device (auto = cuda if available)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))  # small model: more threads thrash

    tr_rows = load_rows(os.path.join(args.train, "labels.jsonl"))
    va_rows = load_rows(os.path.join(args.val, "labels.jsonl"))
    ho_rows = load_rows(os.path.join(args.hold, "labels.jsonl"))
    print(f"strips train {len(tr_rows)} / val {len(va_rows)} / hold {len(ho_rows)}")

    ds = StripDataset(args.train, tr_rows, train=True)
    ds.epoch = 0
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                         num_workers=0, collate_fn=collate)

    model = RecNet()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ctc = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else args.device)
    if args.warm:
        st = torch.load(args.warm, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        print(f"warm-started weights from {args.warm}")
    model.to(device)
    print(f"device: {device}")

    # epoch checkpointing: a power loss costs at most one epoch, not the run
    ckpt_path = args.checkpoint or (args.out + ".ckpt.pt")
    start_ep = 0
    if args.resume:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep = int(st["epoch"]) + 1
        print(f"resumed from {ckpt_path} at epoch {start_ep}")

    t0 = time.time()
    for ep in range(start_ep, args.epochs):
        ds.epoch = ep
        model.train()
        tot = 0.0
        for x, y, wl, tl in loader:
            x, y, wl, tl = x.to(device), y.to(device), wl.to(device), tl.to(device)
            logits = model(x)                                  # [N,T,NC]
            logp = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            loss = ctc(logp, y, wl, tl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * x.shape[0]
        sched.step()
        torch.save({"epoch": ep, "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(), "sched": sched.state_dict()}, ckpt_path)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:3d} ctc {tot / len(ds):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    model.cpu()  # export + ORT eval stay on CPU (product runtime contract)

    dummy = torch.zeros(1, 3, 48, 128, dtype=torch.float32)
    # dynamo=False: the torch>=2.14 dynamo exporter fails on this LSTM with
    # dynamic width axis ("stack expects each tensor to be equal size"); the
    # legacy TorchScript exporter handles it and produced the original model.
    torch.onnx.export(model, dummy, args.out, input_names=["input"], output_names=["logits"],
                      opset_version=18, do_constant_folding=True, dynamo=False,
                      dynamic_axes={"input": {0: "n", 3: "w"}, "logits": {0: "n", 1: "t"}})
    import onnx
    onnx.save(onnx.load(args.out), args.out)
    ext = args.out + ".data"
    if os.path.exists(ext):
        os.remove(ext)
    size = os.path.getsize(args.out)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()

    # B13: line-embedding model from the same trained trunk
    emb = EmbedNet(model).eval()
    torch.onnx.export(emb, dummy, args.embed_out, input_names=["input"], output_names=["embed"],
                      opset_version=18, do_constant_folding=True, dynamo=False,
                      dynamic_axes={"input": {0: "n", 3: "w"}})
    onnx.save(onnx.load(args.embed_out), args.embed_out)
    eext = args.embed_out + ".data"
    if os.path.exists(eext):
        os.remove(eext)
    esha = hashlib.sha256(open(args.embed_out, "rb").read()).hexdigest()

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(args.out, so, providers=["CPUExecutionProvider"])
    v_cer, v_read, vn = evaluate_strips(sess, args.val, va_rows)
    h_cer, h_read, hn = evaluate_strips(sess, args.hold, ho_rows)

    lines = [
        "B5 chip-marking recognizer training report",
        f"generated_by=ocr/train_rec/train_rec.py epochs={args.epochs} batch={args.batch} lr={args.lr} seed={args.seed}",
        f"model={os.path.basename(args.out)} bytes={size} sha256={sha}",
        f"embed_model={os.path.basename(args.embed_out)} sha256={esha}",
        f"strips: train={len(tr_rows)} val={vn} hold={hn} (hold uses a disjoint generator seed)",
        f"train_seconds={time.time() - t0:.0f}",
        f"val  CER={v_cer:.4f} exact-read={v_read:.3f}",
        f"hold CER={h_cer:.4f} exact-read={h_read:.3f}",
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
