"""
Open3D 交互式可视化: 相机系彩色点云 + 3D 框 + 朝向箭头。

颜色约定:
    点云     —— RGB 真彩
    绿色框   —— GT 标注框
    红色框   —— 预测框
    品红框   —— GT 的硬约束重建框 (平行地面+贴地)
    黄色线   —— 朝向(长轴)
窗口为阻塞式: 关闭当前帧窗口后自动弹出下一帧。鼠标拖拽旋转/缩放。
"""

import numpy as np
import open3d as o3d

import geometry as G


def backproject_colored(rgb, depth_m, K, stride=2, max_depth=8.0):
    """RGB-D -> (点云 Nx3 相机系, 颜色 Nx3 [0,1])。"""
    d = depth_m[::stride, ::stride]
    cols_img = rgb[::stride, ::stride]
    sel = (d > 0) & (d < max_depth)
    vs, us = np.nonzero(sel)
    z = d[vs, us]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts = np.stack([(us * stride - cx) / fx * z,
                    (vs * stride - cy) / fy * z, z], axis=1)
    cols = cols_img[vs, us].astype(np.float32) / 255.0
    return pts, cols


def box_lineset(corners, color):
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.asarray(corners, float)),
        lines=o3d.utility.Vector2iVector(np.array(G.BOX_EDGES)))
    ls.colors = o3d.utility.Vector3dVector(np.tile(color, (len(G.BOX_EDGES), 1)))
    return ls


def heading_lineset(center, heading_deg, L, up=G.N_GRAVITY, color=(1, 1, 0)):
    long, _, _ = G.heading_to_axes(heading_deg, up)
    p0 = np.asarray(center, float)
    pts = np.array([p0, p0 + long * L * 0.6])
    ls = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts),
        lines=o3d.utility.Vector2iVector(np.array([[0, 1]])))
    ls.colors = o3d.utility.Vector3dVector(np.array([color], float))
    return ls


def ground_plane(gravity, floor_d, center, half=3.0, step=0.12, color=(0.3, 0.7, 1.0)):
    """拟合地面的半透明可视化: 在平面 n·p=floor_d 上铺一层点网格(透过缝隙可见场景)。
    center 给一个场景点(如床中心/点云质心), 平面以其在地面的投影为中心。返回 PointCloud。"""
    n = np.asarray(gravity, float); n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1); e2 /= np.linalg.norm(e2)
    c = np.asarray(center, float)
    c = c - (n @ c - floor_d) * n                       # 投到地面
    g = np.arange(-half, half + 1e-6, step)
    gg1, gg2 = np.meshgrid(g, g)
    pts = c + gg1.ravel()[:, None] * e1 + gg2.ravel()[:, None] * e2
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(np.tile(color, (len(pts), 1)))
    return pcd


# 相机光学系(y 下/z 前) -> 显示系(y 上): 绕 X 轴翻 180°, 使地面在下、场景正立
_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def show(pts, cols, geoms, title="scene", pump=None):
    """弹出交互窗口: 彩色点云 + 给定几何体(框/箭头) + 相机坐标系。
    pump 给定时(可调用)用非阻塞循环, 每帧调用一次 pump(), 便于与其它 GUI
    窗口(如 cv2 mask 窗)共存并保持绘制; 否则用标准阻塞 draw_geometries。"""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    geoms_all = [pcd, frame] + list(geoms)
    for g in geoms_all:                         # 统一翻转, 框仍严格套住点云
        g.transform(_FLIP)
    if pump is None:
        o3d.visualization.draw_geometries(geoms_all, window_name=title,
                                          width=1280, height=720)
        return
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=720)
    for g in geoms_all:
        vis.add_geometry(g)
    while vis.poll_events():                     # 关闭窗口 -> 返回 False -> 退出
        vis.update_renderer()
        pump()
    vis.destroy_window()
