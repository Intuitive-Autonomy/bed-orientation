"""
测试 / 推理脚本 (BedBox3DNet)。

用法:
    # 在 val set 上评估 (center/size/heading/overlap 指标)
    python test.py --ckpt best_model.pth

    # 对指定帧推理并可视化 (集合 RGB-D+mask -> 集合 3D 框), 交互式 3D 彩色点云
    python test.py --ckpt best_model.pth --vis --frames 000983 001325
    # 不指定 --frames 则从 val set 随机抽 N 帧
    python test.py --ckpt best_model.pth --vis --n 8
"""

import argparse
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

import geometry as G
import viz3d
from net import BedBox3DNet
from utils import (BedBox3DDataset, collate_frames, evaluate, infer_frame,
                   load_frame, INTRINSIC, LABEL_JSON)

CKPT_DEFAULT = "/home/oliver/Documents/orientation_models/bed-orientation/best_model.pth"


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = BedBox3DNet(backbone=ckpt.get("backbone", "resnet18"), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def visualize(model, frames, K, labels, device, stride=2):
    """逐帧弹出 Open3D 窗口: 彩色点云 + 预测框(红) + GT框(绿) + 朝向(黄)。"""
    print(f"{'frame':>7} {'id':>3} {'pred center(xyz)':>22} {'L,W,H':>18} "
          f"{'head°':>7} {'GT head°':>9}")
    for fr in frames:
        rgb, depth_m, inst = load_frame(fr)
        pts, cols = viz3d.backproject_colored(rgb, depth_m, K, stride=stride)
        boxes = infer_frame(model, rgb, depth_m, inst, K, device=device)
        gt = {o["instance_id"]: o for o in labels.get(fr, [])}
        geoms = []
        for b in boxes:
            iid = b["instance_id"]
            if iid in gt:                                         # 绿=GT
                geoms.append(viz3d.box_lineset(np.array(gt[iid]["corners_cam"]), (0, 1, 0)))
            geoms.append(viz3d.box_lineset(b["corners"], (1, 0, 0)))     # 红=预测
            geoms.append(viz3d.heading_lineset(b["center"], b["heading_deg"], b["size"][0]))
            gh = gt[iid]["cam_topdown_deg"] if iid in gt else float("nan")
            print(f"{fr:>7} {iid:>3} {str(np.round(b['center'],2).tolist()):>22} "
                  f"{str(np.round(b['size'],2).tolist()):>18} {b['heading_deg']:>7.1f} {gh:>9.1f}")
        viz3d.show(pts, cols, geoms, title=f"frame {fr}  (red=pred  green=GT  yellow=heading)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",   default=CKPT_DEFAULT)
    p.add_argument("--vis",    action="store_true")
    p.add_argument("--frames", nargs="*", default=None)
    p.add_argument("--n",      type=int, default=8)
    p.add_argument("--bs",     type=int, default=16)
    p.add_argument("--stride", type=int, default=2, help="点云下采样步长")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    print(f"模型已加载: {args.ckpt}")
    *_, K = G.load_intrinsics(INTRINSIC)
    labels = json.load(open(LABEL_JSON))

    if args.vis:
        if args.frames:
            frames = args.frames
        else:
            val_frames = BedBox3DDataset("val").frames
            frames = random.sample(val_frames, min(args.n, len(val_frames)))
        visualize(model, frames, K, labels, device, stride=args.stride)
        return

    val_dl = DataLoader(BedBox3DDataset("val"), batch_size=args.bs,
                        num_workers=4, collate_fn=collate_frames)
    m = evaluate(model, val_dl, device)
    print(f"Val  center_err={m['center_err']:.3f}m  size_err={m['size_err']:.3f}m  "
          f"head_mae={m['head_mae']:.1f}°  acc@10°={m['head_acc10']:.1f}%  "
          f"overlap={m['overlap']*100:.1f}cm")


if __name__ == "__main__":
    main()
