"""
训练 床 3D 框 + 朝向 模型 (BedBox3DNet)。

用法:
    python train.py [--epochs 60] [--bs 32] [--lr 1e-4] [--warmup 3]
    python train.py --resume

TensorBoard:
    tensorboard --logdir runs
"""

import os
# 限制每个 data worker 的 BLAS/OpenMP 线程数, 避免 numpy/cv2 各开 32 线程导致
# 进程数×核数 的过订阅 (load 飙到上百、GPU 反而挨饿)。须在 import numpy/torch 之前设置。
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from net import BedBox3DNet
from utils import (BedBox3DDataset, bedbox_loss, evaluate, collate_frames,
                   build_sources, assemble_batch)

OUTPUT_DEFAULT = "/home/oliver/Documents/orientation_models/bed-orientation"
YOLO_DEFAULT   = "/home/oliver/Documents/semantic_perception/yolo26m-seg-custom.pt"


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output)
    save_path = out_dir / "best_model.pth"

    sources = build_sources()
    train_ds = BedBox3DDataset("train", augment=True, sources=sources)
    val_ds   = BedBox3DDataset("val",   augment=False, sources=sources)
    dl_kw = dict(num_workers=args.workers, collate_fn=collate_frames)
    if args.workers > 0:                       # 复用 worker 进程 + 预取
        dl_kw.update(persistent_workers=True, prefetch_factor=4)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, drop_last=True, **dl_kw)
    val_dl   = DataLoader(val_ds, batch_size=args.bs, shuffle=False, **dl_kw)
    print(f"Train frames: {len(train_ds)}  Val frames: {len(val_ds)}  (bs={args.bs} 帧/批)")

    # 训练以 GT mask 为主; 仅当 yolo_prob>0 才加载 YOLO 用于偶尔混入真实噪声 mask
    yolo = None
    if args.yolo_prob > 0:
        from ultralytics import YOLO
        yolo = YOLO(args.yolo)
        print(f"YOLO mask 混入概率: {args.yolo_prob}  模型: {args.yolo}")
    else:
        print("训练只用 GT mask(+扰动增强)")

    model = BedBox3DNet(backbone=args.backbone).to(device)
    head_params = (list(model.geom_mlp.parameters()) + list(model.fuse_norm.parameters())
                   + list(model.center_head.parameters()) + list(model.size_head.parameters())
                   + list(model.heading_head.parameters()))
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr * 0.1},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=1e-4)
    effective_epochs = max(1, args.epochs - args.warmup)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=effective_epochs, eta_min=1e-6)

    start_epoch, best, no_improve = 1, float("inf"), 0
    if args.resume and save_path.exists():
        ckpt = torch.load(save_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best = ckpt.get("best", float("inf"))
        for _ in range(max(0, start_epoch - 1 - args.warmup)):
            scheduler.step()
        print(f"Resume epoch {start_epoch}  best={best:.4f}")
    else:
        print(f"Device: {device}  Backbone: {args.backbone}")

    run_name = f"{args.backbone}_{datetime.now().strftime('%m%d_%H%M')}"
    writer = SummaryWriter(log_dir=str(out_dir / "runs" / run_name))

    for epoch in range(start_epoch, args.epochs + 1):
        if epoch <= args.warmup:
            for p in model.backbone.parameters():
                p.requires_grad_(False)
        elif epoch == args.warmup + 1:
            for p in model.backbone.parameters():
                p.requires_grad_(True)
            print(f"Epoch {epoch}: 解冻 backbone")

        model.train()
        run_loss, n_batches = 0.0, 0
        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs}", ncols=120, leave=False)
        for frames in pbar:
            # GT mask 为主(带扰动增强), 以 yolo_prob 概率换成实时 YOLO mask(匹配 GT)
            batch, group = assemble_batch(frames, yolo, conf=args.conf,
                                          yolo_prob=args.yolo_prob)
            if batch is None:
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            batch["group"] = group.to(device)
            loss, parts = bedbox_loss(model(batch["img"], batch["geom"]), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            run_loss += loss.item(); n_batches += 1
            pbar.set_postfix(loss=f"{run_loss/n_batches:.3f}",
                             c=f"{parts['center']:.2f}", s=f"{parts['size']:.2f}",
                             h=f"{parts['heading']:.2f}", ovl=f"{parts['overlap']:.2f}",
                             con=f"{parts['contain']:.3f}")
        if epoch > args.warmup:
            scheduler.step()
        train_loss = run_loss / max(1, n_batches)

        m = evaluate(model, val_dl, device)        # 验证用干净 GT mask
        # 综合评分: center(米) + size(米) + heading(度->放缩) + 重叠(米)
        score = m["center_err"] + m["size_err"] + m["head_mae"] / 90.0 + m["overlap"]

        writer.add_scalar("Loss/train",        train_loss,      epoch)
        writer.add_scalar("Val/center_err_m",  m["center_err"], epoch)
        writer.add_scalar("Val/size_err_m",    m["size_err"],   epoch)
        writer.add_scalar("Val/head_mae_deg",  m["head_mae"],   epoch)
        writer.add_scalar("Val/head_acc10",    m["head_acc10"], epoch)
        writer.add_scalar("Val/overlap_m",     m["overlap"],    epoch)
        writer.add_scalar("Val/coverage_pct",  m["coverage"],   epoch)
        writer.add_scalar("Val/yolo_recall",   m["recall"],     epoch)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

        if score < best:
            best, no_improve, mark = score, 0, " ★"
            torch.save({"backbone": args.backbone, "state_dict": model.state_dict(),
                        "epoch": epoch, "best": best}, save_path)
        else:
            no_improve += 1
            mark = f" (no improve {no_improve}/{args.patience})"

        print(f"Epoch {epoch:3d}/{args.epochs}  loss={train_loss:.3f}  "
              f"center={m['center_err']:.3f}m  size={m['size_err']:.3f}m  "
              f"head={m['head_mae']:.1f}° acc@10={m['head_acc10']:.0f}%  "
              f"ovl={m['overlap']*100:.1f}cm  cover={m['coverage']:.0f}%{mark}")

        if no_improve >= args.patience:
            print(f"\nEarly stop: {args.patience} epoch 无改善")
            break

    writer.close()
    print(f"\n最优综合分: {best:.4f}  已保存至 {save_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output",   default=OUTPUT_DEFAULT)
    p.add_argument("--backbone", default="resnet18", choices=["resnet18", "resnet50"])
    p.add_argument("--epochs",   type=int, default=60)
    p.add_argument("--bs",       type=int, default=16, help="每批帧数(同帧床用于重叠损失)")
    p.add_argument("--lr",       type=float, default=1e-4)
    p.add_argument("--warmup",   type=int, default=3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--workers",  type=int, default=8)
    p.add_argument("--yolo",     default=YOLO_DEFAULT)
    p.add_argument("--conf",     type=float, default=0.25, help="YOLO 床置信度阈值")
    p.add_argument("--yolo-prob", type=float, default=0.3,
                   help="训练时以该概率用实时 YOLO mask 替代 GT mask(0=纯 GT)")
    p.add_argument("--resume",   action="store_true")
    train(p.parse_args())
