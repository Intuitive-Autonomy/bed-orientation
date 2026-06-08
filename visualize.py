"""
数据正确性可视化 (训练前自检, 三相机) —— 交互式 3D 彩色点云。

逐帧弹 Open3D 窗口, 在相机系彩色点云上叠加:
  - 绿色框 = 原始标注框 (corners_cam)
  - 品红框 = 由 (box_params + 硬约束) 重建框 (up=该相机 gravity, 床底贴地面)
  - 黄色线 = 朝向(长轴)
并打印 锚点-中心距离 / 重建 set 误差 / 硬约束位移, 验证管线正确性。
关闭当前窗口弹下一帧。

用法:
    python visualize.py [--n 6] [--cam all|center|left|right] [--frames left:000100 ...]
"""

import argparse
import random

import numpy as np

import geometry as G
import viz3d
from utils import build_sources, build_geom_prior


def setdist(a, b):
    D = np.linalg.norm(a[:, None] - b[None], axis=2)
    return max(D.min(1).max(), D.min(0).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--cam", default="all", choices=["all", "center", "left", "right"])
    ap.add_argument("--frames", nargs="*", default=None, help="形如 cam:frame")
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()

    sources = build_sources()
    if args.frames:
        items = [tuple(f.split(":")) for f in args.frames]
    else:
        pool = [(n, fr) for n, s in sources.items()
                if args.cam in ("all", n) for fr in s.labels]
        items = random.sample(pool, min(args.n, len(pool)))

    print(f"{'cam':>7} {'frame':>7} {'id':>3} {'anchor-dist(m)':>15} "
          f"{'recon-set(m)':>13} {'constr-err(m)':>14}")
    for name, fr in items:
        src = sources[name]
        g = src.gravity
        rgb, depth_m, inst = src.load_frame(fr)
        floor_d = G.estimate_floor_offset(depth_m, src.K, g)
        pts, cols = viz3d.backproject_colored(rgb, depth_m, src.K, stride=args.stride)
        geoms = []
        for o in src.labels[fr]:
            corn = np.array(o["corners_cam"])
            center, size, heading = G.box_params(corn, o["cam_dir"], g)
            recon = G.compose_corners(center, size, heading, g)
            recon_err = setdist(recon, corn)

            _, anchor = build_geom_prior(depth_m, inst == o["instance_id"], src.K)
            dist = float(np.linalg.norm(anchor - center))

            cc = G.constrain_center(center, size[2], floor_d, g)
            corners_c = G.compose_corners(cc, size, heading, g)
            constr_err = float(np.linalg.norm(cc - center))

            geoms.append(viz3d.box_lineset(corn, (0, 1, 0)))            # 绿=GT
            geoms.append(viz3d.box_lineset(corners_c, (1, 0, 1)))       # 品红=约束
            geoms.append(viz3d.heading_lineset(cc, heading, size[0], up=g))
            print(f"{name:>7} {fr:>7} {o['instance_id']:>3} {dist:>15.3f} "
                  f"{recon_err:>13.3f} {constr_err:>14.3f}")
        viz3d.show(pts, cols, geoms, title=f"{name} {fr}  (green=GT  magenta=constrained)")


if __name__ == "__main__":
    main()
