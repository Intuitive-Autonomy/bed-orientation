"""
数据正确性可视化 (训练前自检) —— 交互式 3D 彩色点云。

对随机若干帧弹出 Open3D 窗口, 在相机系彩色点云上叠加:
  - 绿色框 = 原始标注框 (corners_cam)
  - 品红框 = 硬约束重建框 (up=N_GRAVITY, 床底贴地面)
  - 黄色线 = 朝向(长轴)
并打印 锚点-标注中心距离 / 参数化重投影误差 / 硬约束位移, 验证管线正确性。
关闭当前窗口弹出下一帧。

用法:
    python visualize.py [--n 6] [--frames 000100 000800 ...]
"""

import argparse
import json

import numpy as np

import geometry as G
import viz3d
from utils import load_frame, build_geom_prior, INTRINSIC, LABEL_JSON


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--frames", nargs="*", default=None)
    ap.add_argument("--stride", type=int, default=2, help="点云下采样步长")
    args = ap.parse_args()

    *_, K = G.load_intrinsics(INTRINSIC)
    labels = json.load(open(LABEL_JSON))

    if args.frames:
        frames = args.frames
    else:
        keys = sorted(labels.keys())
        frames = [keys[i] for i in np.linspace(0, len(keys) - 1, args.n).astype(int)]

    print(f"{'frame':>7} {'id':>3} {'anchor-dist(m)':>15} "
          f"{'reproj(px)':>11} {'constr-err(m)':>14} {'topdown°':>9}")
    for fr in frames:
        rgb, depth_m, inst = load_frame(fr)
        floor_d = G.estimate_floor_offset(depth_m, K)
        pts, cols = viz3d.backproject_colored(rgb, depth_m, K, stride=args.stride)
        geoms = []
        for o in labels[fr]:
            corners = G.compose_corners(o["center_cam"], o["size"], o["cam_topdown_deg"])
            uv_lbl = G.project_points(np.array(o["corners_cam"]), K)
            uv_rec = G.project_points(corners, K)
            v = ~np.isnan(uv_lbl).any(1) & ~np.isnan(uv_rec).any(1)
            reproj = (np.linalg.norm(uv_lbl[v][:, None] - uv_rec[v][None], axis=2).min(1).mean()
                      if v.sum() else float("nan"))

            _, anchor = build_geom_prior(depth_m, inst == o["instance_id"], K)
            dist = float(np.linalg.norm(anchor - np.array(o["center_cam"])))

            cc = G.constrain_center(o["center_cam"], o["size"][2], floor_d)
            corners_c = G.compose_corners(cc, o["size"], o["cam_topdown_deg"], G.N_GRAVITY)
            constr_err = float(np.linalg.norm(cc - np.array(o["center_cam"])))

            geoms.append(viz3d.box_lineset(np.array(o["corners_cam"]), (0, 1, 0)))   # 绿=GT
            geoms.append(viz3d.box_lineset(corners_c, (1, 0, 1)))                    # 品红=约束
            geoms.append(viz3d.heading_lineset(cc, o["cam_topdown_deg"], o["size"][0]))
            print(f"{fr:>7} {o['instance_id']:>3} {dist:>15.3f} {reproj:>11.2f} "
                  f"{constr_err:>14.3f} {o['cam_topdown_deg']:>9.1f}")

        viz3d.show(pts, cols, geoms, title=f"frame {fr}  (green=GT  magenta=constrained)")


if __name__ == "__main__":
    main()
