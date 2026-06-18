"""
测试 / 推理脚本 (BedBox3DNet, 三相机)。

用法:
    # 在 val set 上评估 (center/size/heading/overlap)
    python test.py --ckpt best_model.pth

    # 跨所有数据源随机 rollout 可视化 (集合 RGB-D+mask -> 集合 3D 框)
    python test.py --ckpt best_model.pth --vis --n 8              # 随机 8 帧(GT mask)
    python test.py --ckpt best_model.pth --vis --n 0              # 无限随机滚动
    python test.py --ckpt best_model.pth --vis --cam may27_right  # 限定某数据源
    python test.py --ckpt best_model.pth --vis --frames may27_left_000983 ...

    # 先用 YOLO 分割床 mask, 再预测 3D 框 (端到端, 含重叠去重)
    python test.py --ckpt best_model.pth --vis --seg --n 8
"""

import argparse
import glob
import os
import random

import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

import geometry as G
import viz3d
from net import BedBox3DNet
from utils import (BedBox3DDataset, build_sources, collate_frames, evaluate,
                   infer_frame)

CKPT_DEFAULT = "/home/oliver/Documents/orientation_models/bed-orientation/best_model.pth"
YOLO_DEFAULT = "/home/oliver/Documents/semantic_perception/yolo26m-seg-custom.pt"
BED_CLASS = 2          # yolo26m-seg-custom: 0 person 1 chair 2 bed 3 toilet 4 wheelchair
MASK_PALETTE = np.array([(60, 180, 75), (245, 130, 48), (66, 135, 245), (240, 50, 230),
                         (255, 225, 25), (70, 240, 240), (210, 245, 60)], np.uint8)  # BGR


def render_mask_overlay(rgb, inst, confs):
    """YOLO 去重后的床 mask 叠加在 RGB 上(每床一色 + 置信度), 返回 BGR 图。"""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = bgr.copy()
    for iid in confs:
        overlay[inst == iid] = MASK_PALETTE[(iid - 1) % len(MASK_PALETTE)].tolist()
    out = cv2.addWeighted(overlay, 0.45, bgr, 0.55, 0)
    for iid in confs:
        ys, xs = np.nonzero(inst == iid)
        if len(xs):
            cv2.putText(out, f"bed{iid} {confs[iid]:.2f}", (int(xs.mean()) - 40, int(ys.mean())),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_boxes_2d(img_bgr, boxes, K, gravity, color=(0, 0, 255)):
    """把预测的 3D 框 + 朝向投影到 2D 图上(就地绘制)。color=BGR。"""
    for b in boxes:
        uv = G.project_points(b["corners"], K)
        for a, c in G.BOX_EDGES:
            if np.isnan(uv[a]).any() or np.isnan(uv[c]).any():
                continue
            cv2.line(img_bgr, tuple(np.round(uv[a]).astype(int)),
                     tuple(np.round(uv[c]).astype(int)), color, 2, cv2.LINE_AA)
        long, _, _ = G.heading_to_axes(b["heading_deg"], gravity)
        tip = G.project_points(np.array([b["center"], b["center"] + long * b["size"][0] * 0.5]), K)
        if not np.isnan(tip).any():
            cv2.arrowedLine(img_bgr, tuple(tip[0].astype(int)), tuple(tip[1].astype(int)),
                            (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
    return img_bgr




# ──────────────────────────────────────────────
# YOLO 分割 + 重叠去重
# ──────────────────────────────────────────────

def segment_beds(yolo, img_path, conf=0.25, min_area=1500):
    """
    RGB -> 床实例 mask 图 (像素=instance_id, 0=bg) + {id: conf}。
    2D 去重: 按置信度从高到低占像素, 重叠像素归更高分的床, 剩余面积过小者丢弃。
    """
    r = yolo.predict(img_path, conf=conf, verbose=False)[0]
    H, W = r.orig_shape
    inst = np.zeros((H, W), np.uint8)
    confs = {}
    if r.masks is None:
        return inst, confs
    cls = r.boxes.cls.int().cpu().numpy()
    cf = r.boxes.conf.cpu().numpy()
    md = r.masks.data.cpu().numpy()
    beds = sorted([i for i in range(len(cls)) if cls[i] == BED_CLASS],
                  key=lambda i: -cf[i])                       # 高分优先
    occupied = np.zeros((H, W), bool)
    nid = 1
    for i in beds:
        m = cv2.resize(md[i], (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
        m &= ~occupied                                        # 重叠像素让给更高分的床
        if m.sum() < min_area:
            continue
        inst[m] = nid
        occupied |= m
        confs[nid] = float(cf[i])
        nid += 1
    return inst, confs


def _bev_iou(b1, b2, up, res=0.05):
    """两床底面在地面投影的栅格化 IoU (俯视), 用于 3D 去重。"""
    up = np.asarray(up, np.float64)
    gaze = np.array([0.0, 0.0, 1.0])
    e1 = gaze - (gaze @ up) * up; e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1); e2 /= np.linalg.norm(e2)
    p1 = b1["corners"][:4] @ np.stack([e1, e2], 1)            # (4,2) 地面坐标
    p2 = b2["corners"][:4] @ np.stack([e1, e2], 1)
    allp = np.vstack([p1, p2]); mn = allp.min(0)
    sz = ((allp.max(0) - mn) / res + 2).astype(int)
    def raster(p):
        img = np.zeros(sz[::-1], np.uint8)
        cv2.fillConvexPoly(img, ((p - mn) / res).astype(np.int32), 1)
        return img.astype(bool)
    a, c = raster(p1), raster(p2)
    inter = (a & c).sum()
    return inter / max((a | c).sum(), 1)


def nms_3d(boxes, confs, up, iou_thr=0.3):
    """3D(BEV) NMS: 抑制相互重叠 IoU>阈值 的重复床, 保留高分。"""
    order = sorted(range(len(boxes)), key=lambda i: -confs[i])
    keep = []
    for i in order:
        if all(_bev_iou(boxes[i], boxes[k], up) < iou_thr for k in keep):
            keep.append(i)
    return [boxes[i] for i in keep]


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = BedBox3DNet(backbone=ckpt.get("backbone", "resnet18"), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def rollout_items(sources, cam="all", n=0):
    """随机 rollout: 跨所有(cam='all')或指定数据源随机抽帧。
    n>0 抽 n 帧; n<=0 无限滚动(每轮重新洗牌, 直到用户退出)。"""
    pool = [(name, fr) for name, src in sources.items()
            if cam in ("all", name) for fr in src.labels]
    if not pool:
        return
    if n > 0:
        yield from random.sample(pool, min(n, len(pool)))
    else:
        while True:
            random.shuffle(pool)
            yield from pool


@torch.no_grad()
def visualize(model, items, sources, device, stride=2, yolo=None, conf=0.25):
    """逐帧弹 Open3D 窗口: 彩色点云 + 预测框(红) + GT框(绿) + 朝向(黄)。
    yolo 给定时用 YOLO 分割出床 mask(含重叠去重)而非 GT mask。"""
    print(f"{'cam':>7} {'frame':>7} {'id':>3} {'pred center(xyz)':>22} "
          f"{'L,W,H':>18} {'head°':>7} {'conf':>5}")
    for name, fr in items:
        src = sources[name]
        rgb, depth_m, inst = src.load_frame(fr)
        pts, cols = viz3d.backproject_colored(rgb, depth_m, src.K, stride=stride)
        gt = {o["instance_id"]: o for o in src.labels.get(fr, [])}

        mask_win, pump = None, None
        if yolo is not None:
            inst, confs = segment_beds(yolo, src.paths[fr]["rgb"], conf=conf)
            boxes = infer_frame(model, rgb, depth_m, inst, src.K, src.gravity,
                                device=device, instance_ids=list(confs))
            boxes = nms_3d(boxes, [confs[b["instance_id"]] for b in boxes],
                           src.gravity)                       # 3D 重叠去重
            mask_win = f"{name} {fr}  YOLO bed mask + 3D box"
            cv2.namedWindow(mask_win, cv2.WINDOW_NORMAL)
            cv2.moveWindow(mask_win, 20, 20); cv2.resizeWindow(mask_win, 960, 540)
            overlay2d = draw_boxes_2d(render_mask_overlay(rgb, inst, confs), boxes, src.K, src.gravity)
            cv2.imshow(mask_win, overlay2d)
            pump = lambda: cv2.waitKey(15)     # 由 3D 循环每帧泵一次, 让 mask 窗保持绘制
        else:
            boxes = infer_frame(model, rgb, depth_m, inst, src.K, src.gravity, device=device)
            confs = None

        geoms = [viz3d.box_lineset(np.array(o["corners_cam"]), (0, 1, 0))
                 for o in gt.values()]                        # GT 全部画绿(参考)
        if boxes:                                             # 半透明拟合地面
            floor_d = G.estimate_floor_offset(depth_m, src.K, src.gravity)
            anchor = np.mean([b["center"] for b in boxes], axis=0)
            geoms.append(viz3d.ground_plane(src.gravity, floor_d, anchor))
        for b in boxes:
            iid = b["instance_id"]
            geoms.append(viz3d.box_lineset(b["corners"], (1, 0, 0)))
            geoms.append(viz3d.heading_lineset(b["center"], b["heading_deg"],
                                               b["size"][0], up=src.gravity))
            cstr = f"{confs[iid]:.2f}" if confs else "  -"
            print(f"{name:>7} {fr:>7} {iid:>3} {str(np.round(b['center'],2).tolist()):>22} "
                  f"{str(np.round(b['size'],2).tolist()):>18} {b['heading_deg']:>7.1f} {cstr:>5}")
        viz3d.show(pts, cols, geoms, title=f"{name} {fr}  (red=pred green=GT yellow=heading)",
                   pump=pump)
        if mask_win is not None:
            cv2.destroyWindow(mask_win)
            cv2.waitKey(1)


@torch.no_grad()
def visualize_extdir(model, yolo, ext_dir, K, device, n=8, conf=0.25,
                     stride=2, depth_scale=1000.0, frames=None, min_area=800):
    """
    无标注外部录制(只有 rgb/ + depth/): 每帧估计重力 -> YOLO 分割 -> 预测 3D 框。
    每帧弹 2D mask 窗 + 3D 彩色点云窗(仅预测框, 无 GT)。
    """
    rgbs = sorted(glob.glob(f"{ext_dir}/rgb/*.png"))
    # 序列级稳健重力: 采样多帧拟合地面法向, 取近竖直者的平均(逐帧拟合太脆弱)
    gs = []
    for sf in random.sample(rgbs, min(40, len(rgbs))):
        dp = cv2.imread(f"{ext_dir}/depth/{os.path.basename(sf)}", cv2.IMREAD_UNCHANGED).astype(np.float32) / depth_scale
        g = G.estimate_gravity(dp, K)
        if g @ G.N_GRAVITY > np.cos(np.radians(12)):       # 只采近竖直的拟合
            gs.append(g)
    gravity = G.N_GRAVITY if not gs else np.mean(gs, 0) / np.linalg.norm(np.mean(gs, 0))
    print(f"序列重力(相机系) = {gravity.round(4)}  (来自 {len(gs)} 帧近竖直地面拟合)")

    # --frames 显式指定则照单全收; 否则随机打乱, 只展示"有床分割结果"的帧, 共 n 张
    explicit = bool(frames)
    candidates = ([f"{ext_dir}/rgb/{f}" for f in frames] if explicit
                  else random.sample(rgbs, len(rgbs)))
    print(f"{'frame':>8} {'#bed':>5} {'id':>3} {'center(xyz)':>20} "
          f"{'L,W,H':>16} {'head°':>7} {'conf':>5}")
    shown = 0
    for rf in candidates:
        if not explicit and shown >= n:
            break
        name = os.path.basename(rf)
        inst, confs = segment_beds(yolo, rf, conf=conf, min_area=min_area)
        if not confs and not explicit:        # 无床分割结果 -> 跳过(不计入 n)
            continue
        rgb = cv2.cvtColor(cv2.imread(rf), cv2.COLOR_BGR2RGB)
        depth_m = cv2.imread(f"{ext_dir}/depth/{name}", cv2.IMREAD_UNCHANGED).astype(np.float32) / depth_scale
        boxes = infer_frame(model, rgb, depth_m, inst, K, gravity,
                            device=device, instance_ids=list(confs))
        boxes = nms_3d(boxes, [confs[b["instance_id"]] for b in boxes], gravity)
        shown += 1

        mask_win = f"{name}  YOLO bed mask + 3D box"
        cv2.namedWindow(mask_win, cv2.WINDOW_NORMAL)
        cv2.moveWindow(mask_win, 20, 20); cv2.resizeWindow(mask_win, 960, 540)
        overlay2d = draw_boxes_2d(render_mask_overlay(rgb, inst, confs), boxes, K, gravity)
        cv2.imshow(mask_win, overlay2d)
        pts, cols = viz3d.backproject_colored(rgb, depth_m, K, stride=stride)
        geoms = []
        if boxes:                                            # 半透明拟合地面
            floor_d = G.estimate_floor_offset(depth_m, K, gravity)
            anchor = np.mean([b["center"] for b in boxes], axis=0)
            geoms.append(viz3d.ground_plane(gravity, floor_d, anchor))
        for b in boxes:
            geoms.append(viz3d.box_lineset(b["corners"], (1, 0, 0)))
            geoms.append(viz3d.heading_lineset(b["center"], b["heading_deg"], b["size"][0], up=gravity))
            print(f"{name:>8} {len(boxes):>5} {b['instance_id']:>3} "
                  f"{str(np.round(b['center'],2).tolist()):>20} {str(np.round(b['size'],2).tolist()):>16} "
                  f"{b['heading_deg']:>7.1f} {confs[b['instance_id']]:>5.2f}")
        if not boxes:
            print(f"{name:>8} {0:>5}  (no bed)")
        viz3d.show(pts, cols, geoms, title=f"{name}  (red=pred yellow=heading)",
                   pump=lambda: cv2.waitKey(15))
        cv2.destroyWindow(mask_win); cv2.waitKey(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",   default=CKPT_DEFAULT)
    p.add_argument("--vis",    action="store_true")
    p.add_argument("--cam",    default="all",
                   help="all 或某源名: may27_center/may27_left/may27_right/apr11_left")
    p.add_argument("--frames", nargs="*", default=None, help="形如 cam:frame, 例 left:000983")
    p.add_argument("--n",      type=int, default=8, help="rollout 帧数; <=0 表示无限随机滚动")
    p.add_argument("--bs",     type=int, default=16)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--seg",    action="store_true", help="用 YOLO 分割床 mask 再预测(端到端)")
    p.add_argument("--yolo",   default=YOLO_DEFAULT)
    p.add_argument("--conf",   type=float, default=0.25, help="YOLO 床置信度阈值")
    p.add_argument("--extdir", default=None,
                   help="无标注外部录制目录(含 rgb/ depth/), 端到端测试+可视化")
    p.add_argument("--K", default=None, help="外部相机内参 fx,fy,cx,cy (缺省=训练 left 半分辨率)")
    p.add_argument("--depth-scale", type=float, default=1000.0, help="depth 原值->米 的除数")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    print(f"模型已加载: {args.ckpt}")

    # 外部无标注目录: 估计重力 + YOLO 分割 + 预测 3D 框
    if args.extdir:
        from ultralytics import YOLO
        yolo = YOLO(args.yolo)
        if args.K:
            fx, fy, cx, cy = [float(x) for x in args.K.split(",")]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        else:                              # 训练 left(1280x720) 半分辨率 -> 640x360
            K = np.array([[689.41/2, 0, 635.32/2], [0, 689.82/2, 363.11/2], [0, 0, 1]])
        frames = [f if f.endswith(".png") else f + ".png" for f in args.frames] if args.frames else None
        print(f"外部目录: {args.extdir}\n假设内参 K: fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
        visualize_extdir(model, yolo, args.extdir, K, device, n=args.n, conf=args.conf,
                         stride=args.stride, depth_scale=args.depth_scale, frames=frames)
        return

    sources = build_sources()

    if args.vis:
        if args.frames:                       # 形如样本 id: may27_left_000983
            items = [(next(n for n, s in sources.items() if fid in s.labels), fid)
                     for fid in args.frames]
        else:
            items = rollout_items(sources, args.cam, args.n)   # 跨所有数据源随机 rollout
            if args.n <= 0:
                print("随机 rollout(所有数据源, 无限滚动; 关闭窗口看下一帧, Ctrl-C 退出)")
        yolo = None
        if args.seg:
            from ultralytics import YOLO
            yolo = YOLO(args.yolo)
            print(f"YOLO 分割模型: {args.yolo}")
        visualize(model, items, sources, device, stride=args.stride, yolo=yolo, conf=args.conf)
        return

    from ultralytics import YOLO
    yolo = YOLO(args.yolo)
    val_dl = DataLoader(BedBox3DDataset("val", sources=sources), batch_size=args.bs,
                        num_workers=4, collate_fn=collate_frames)
    m = evaluate(model, val_dl, device, yolo, conf=args.conf, yolo_prob=1.0)  # 部署式 YOLO 评估
    print(f"Val  recall={m['recall']:.1f}%  center_err={m['center_err']:.3f}m  "
          f"size_err={m['size_err']:.3f}m  head_mae={m['head_mae']:.1f}°  "
          f"acc@10°={m['head_acc10']:.1f}%  overlap={m['overlap']*100:.1f}cm")


if __name__ == "__main__":
    main()
