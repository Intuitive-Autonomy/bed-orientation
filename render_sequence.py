"""
全序列推理 + 可视化(保存图片, 非交互)。

对一个录制目录(rgb/ + depth/)逐帧:
  - YOLO 分割全部类别(person/chair/bed/toilet/wheelchair)的 mask, 按类着色叠加
  - 对床: 预测相机系 3D bbox + 朝向, 把 3D 框投影画到 RGB 上
  - 圆盘(罗盘)样式朝向可视化: 每张床一个指北盘, 指针指向俯视朝向

用法:
    python render_sequence.py --extdir <dir> --ckpt best_model.pth \
        --K 344.575,344.74,322.263,181.0825 [--out <dir>] [--conf 0.3] \
        [--stride 1] [--limit N] [--video]

默认 K = Apr11 camera_right (recright) 内参。输出到 <extdir>/bbox_vis/。
"""

import argparse
import glob
import math
import os

import numpy as np
import cv2
import torch

import geometry as G
from net import BedBox3DNet
from utils import infer_frame

YOLO_DEFAULT = "/home/oliver/Documents/semantic_perception/yolo26m-seg-custom.pt"
BED_CLASS = 2
# 类别 -> (名称, BGR 颜色)。床 mask 用品红, 与红色 3D 框区分。
CLASSES = {0: ("person", (0, 165, 255)), 1: ("chair", (0, 200, 0)),
           2: ("bed", (200, 120, 255)), 3: ("toilet", (255, 200, 0)),
           4: ("wheelchair", (255, 120, 60))}


def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location=device)
    m = BedBox3DNet(backbone=ck.get("backbone", "resnet18"), pretrained=False).to(device)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m


def load_depth(path, scale, max_depth):
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / scale
    d[(d <= 0) | (d > max_depth)] = 0.0       # 去掉 0 与饱和远点(65501 之类)
    return d


def estimate_seq_gravity(rgbs, ext_dir, K, scale, max_depth, n=60):
    """采样多帧拟合地面法向, 取近竖直者平均 -> 稳健的序列重力。"""
    import random
    gs = []
    for sf in random.sample(rgbs, min(n, len(rgbs))):
        d = load_depth(f"{ext_dir}/depth/{os.path.basename(sf)}", scale, max_depth)
        g = G.estimate_gravity(d, K)
        if g @ G.N_GRAVITY > math.cos(math.radians(12)):
            gs.append(g)
    if not gs:
        return G.N_GRAVITY
    g = np.mean(gs, 0)
    return g / np.linalg.norm(g)


def draw_all_masks(bgr, res):
    """把 YOLO 各类别实例 mask 半透明叠加到图上 + 类别标签。返回 (叠加图, 床实例 inst图, 床conf)。"""
    H, W = res.orig_shape
    out = bgr.copy()
    inst = np.zeros((H, W), np.uint8)            # 床实例图(像素=床 id)
    bed_conf = {}
    if res.masks is None:
        return out, inst, bed_conf
    cls = res.boxes.cls.int().cpu().numpy()
    cf = res.boxes.conf.cpu().numpy()
    md = res.masks.data.cpu().numpy()
    order = sorted(range(len(cls)), key=lambda i: -cf[i])
    overlay = out.copy()
    bed_occ = np.zeros((H, W), bool)
    nbed = 0
    labels = []
    for i in order:
        c = int(cls[i])
        if c not in CLASSES:
            continue
        m = cv2.resize(md[i], (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
        if m.sum() < 200:
            continue
        overlay[m] = CLASSES[c][1]
        ys, xs = np.nonzero(m)
        labels.append((f"{CLASSES[c][0]} {cf[i]:.2f}", int(xs.mean()), int(ys.mean()), CLASSES[c][1]))
        if c == BED_CLASS:                       # 床: 去重后存入实例图
            mb = m & ~bed_occ
            if mb.sum() >= 1500:
                nbed += 1; inst[mb] = nbed; bed_occ |= mb; bed_conf[nbed] = float(cf[i])
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for txt, x, y, col in labels:
        cv2.putText(out, txt, (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out, inst, bed_conf


def draw_box_3d(bgr, box, K, gravity):
    """把一张床的 3D 框 + 朝向箭头投影到图上。"""
    uv = G.project_points(box["corners"], K)
    for a, c in G.BOX_EDGES:
        if np.isnan(uv[a]).any() or np.isnan(uv[c]).any():
            continue
        cv2.line(bgr, tuple(np.round(uv[a]).astype(int)),
                 tuple(np.round(uv[c]).astype(int)), (0, 0, 255), 2, cv2.LINE_AA)
    long, _, _ = G.heading_to_axes(box["heading_deg"], gravity)
    tip = G.project_points(np.array([box["center"], box["center"] + long * box["size"][0] * 0.5]), K)
    if not np.isnan(tip).any():
        cv2.arrowedLine(bgr, tuple(tip[0].astype(int)), tuple(tip[1].astype(int)),
                        (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)


def draw_compass(bgr, cx, cy, R, heading_deg):
    """圆盘(罗盘)朝向: 北=相机视线(远离相机), 顺时针为正(+x 右); 指针=床朝向。"""
    cx, cy = int(cx), int(cy)
    panel = bgr.copy()
    cv2.circle(panel, (cx, cy), R, (40, 40, 40), -1)
    bgr[:] = cv2.addWeighted(panel, 0.5, bgr, 0.5, 0)
    cv2.circle(bgr, (cx, cy), R, (255, 255, 255), 1, cv2.LINE_AA)
    # 北(相机视线方向)刻度 + "cam" 在底部(朝向相机 = ±180)
    cv2.line(bgr, (cx, cy - R), (cx, cy - R + 6), (200, 200, 200), 1)
    cv2.putText(bgr, "far", (cx - 9, cy - R - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(bgr, "cam", (cx - 9, cy + R + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1, cv2.LINE_AA)
    t = math.radians(heading_deg)                # 北=上(-y), 东=右(+x), 顺时针+
    dx, dy = math.sin(t), -math.cos(t)
    tip = (int(cx + dx * (R - 4)), int(cy + dy * (R - 4)))
    cv2.arrowedLine(bgr, (cx, cy), tip, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
    cv2.putText(bgr, f"{heading_deg:.0f}", (cx - 12, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)


def render(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    from ultralytics import YOLO
    yolo = YOLO(args.yolo)
    fx, fy, cx, cy = [float(x) for x in args.K.split(",")]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    rgbs = sorted(glob.glob(f"{args.extdir}/rgb/*.png"))[::args.stride]
    if args.limit:
        rgbs = rgbs[:args.limit]
    out_dir = args.out or f"{args.extdir}/bbox_vis"
    os.makedirs(out_dir, exist_ok=True)

    gravity = estimate_seq_gravity(sorted(glob.glob(f"{args.extdir}/rgb/*.png")),
                                   args.extdir, K, args.depth_scale, args.max_depth)
    print(f"序列重力 = {gravity.round(4)}  | 帧数 {len(rgbs)}  | 输出 {out_dir}")

    from tqdm import tqdm
    nbed_total = 0
    for rf in tqdm(rgbs, ncols=90, desc="rendering"):
        name = os.path.basename(rf)
        bgr = cv2.imread(rf)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth = load_depth(f"{args.extdir}/depth/{name}", args.depth_scale, args.max_depth)

        res = yolo.predict(bgr, conf=args.conf, verbose=False)[0]
        canvas, inst, bed_conf = draw_all_masks(bgr, res)

        boxes = []
        if bed_conf:
            boxes = infer_frame(model, rgb, depth, inst, K, gravity,
                                device=device, instance_ids=list(bed_conf))
        nbed_total += len(boxes)
        for k, b in enumerate(boxes):
            draw_box_3d(canvas, b, K, gravity)
            uvc = G.project_points(np.array([b["center"]]), K)[0]
            H, W = canvas.shape[:2]
            cxp = int(np.clip(uvc[0] if not np.isnan(uvc[0]) else 45, 45, W - 45))
            cyp = 45 + 95 * (k % max(1, (H - 90) // 95))    # 多床纵向排开避免重叠
            draw_compass(canvas, cxp, cyp, 36, b["heading_deg"])

        cv2.imwrite(f"{out_dir}/{name[:-4]}.jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"完成: {len(rgbs)} 帧, 共 {nbed_total} 床框 -> {out_dir}")
    if args.video:
        mp4 = f"{out_dir}.mp4"
        os.system(f"ffmpeg -y -framerate 30 -pattern_type glob -i '{out_dir}/*.jpg' "
                  f"-c:v libx264 -pix_fmt yuv420p '{mp4}' >/dev/null 2>&1")
        print(f"视频 -> {mp4}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extdir", required=True)
    p.add_argument("--ckpt", default="/home/oliver/Documents/orientation_models/bed-orientation/best_model.pth")
    p.add_argument("--yolo", default=YOLO_DEFAULT)
    p.add_argument("--K", default="344.575,344.74,322.263,181.0825", help="fx,fy,cx,cy")
    p.add_argument("--out", default=None)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--depth-scale", type=float, default=1000.0)
    p.add_argument("--max-depth", type=float, default=10.0, help="超过此深度(米)的点视为无效")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--video", action="store_true", help="额外用 ffmpeg 合成 mp4")
    render(p.parse_args())
