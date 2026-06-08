"""
相机几何 + 床 3D 框参数化工具。

约定（相机光学坐标系，optical convention）:
    x 向右, y 向下, z 向前(相机视线 gaze)。
    世界"上方向"(重力反向)在相机系下约为 up = [0, -1, 0]（本数据集相机近似水平）。

3D 框参数化（gravity-decoupled，对直立箱体最自然）:
    center (3)   框中心
    size   (3)   (L, W, H)；L 沿朝向长轴，W 沿水平短轴，H 沿 up
    heading      俯视朝向角（度），= cam_topdown_deg
                 0  -> 长轴指向相机视线方向(+z 在地面的投影)
                 +  -> 向相机右侧(+x)偏转，±180 -> 朝向相机
    up     (3)   相机系下的重力反向单位向量（≈[0,-1,0]）

由 (center, size, heading, up) 可无损还原 8 角点（已数值验证 round-trip 误差 0）。
"""

import json
import math
import numpy as np

# 数据集中相机近似水平时的默认重力反向（相机 -y）
GRAVITY_UP = np.array([0.0, -1.0, 0.0], dtype=np.float64)

# 由全标注统计得到的固定重力反向（相机系），用于"平行地面"硬约束。
# 床盒的 up 轴恒定 = 该向量（实测离散度 <2.3°）。
N_GRAVITY = np.array([0.0004, -0.9998, -0.0173], dtype=np.float64)
N_GRAVITY = N_GRAVITY / np.linalg.norm(N_GRAVITY)

# corners 顺序: 0-3 底面(沿 -up，靠地面)，4-7 顶面(沿 +up)
# 每个面 4 角的 (沿长轴符号, 沿短轴符号)，顺序已对齐标注 corners_cam
_FACE_SIGNS = [(+1, -1), (-1, -1), (-1, +1), (+1, +1)]


def load_intrinsics(path):
    """读取 intrinsic.json (列主序 3x3)，返回 (fx, fy, cx, cy, W, H) 和 K(3x3)。"""
    with open(path) as f:
        d = json.load(f)
    m = d["intrinsic_matrix"]  # column-major
    fx, fy, cx, cy = m[0], m[4], m[6], m[7]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return fx, fy, cx, cy, d["width"], d["height"], K


def heading_to_axes(heading_deg, up=GRAVITY_UP):
    """heading(度) + up -> (long, short, up) 三个正交单位轴（相机系）。"""
    up = up / (np.linalg.norm(up) + 1e-9)
    gaze = np.array([0.0, 0.0, 1.0])
    gp = gaze - (gaze @ up) * up          # gaze 在地面的投影
    gp /= np.linalg.norm(gp) + 1e-9
    right = np.cross(gp, up)              # 地面内"右"方向(+x 侧)
    right /= np.linalg.norm(right) + 1e-9
    t = np.radians(heading_deg)
    long = np.cos(t) * gp + np.sin(t) * right
    long /= np.linalg.norm(long) + 1e-9
    short = np.cross(up, long)
    short /= np.linalg.norm(short) + 1e-9
    return long, short, up


def axes_to_heading(long, up=GRAVITY_UP):
    """长轴向量 + up -> heading(度)，heading_to_axes 的逆。"""
    up = up / (np.linalg.norm(up) + 1e-9)
    gaze = np.array([0.0, 0.0, 1.0])
    gp = gaze - (gaze @ up) * up
    gp /= np.linalg.norm(gp) + 1e-9
    right = np.cross(gp, up)
    right /= np.linalg.norm(right) + 1e-9
    lp = long - (long @ up) * up          # 长轴在地面的投影
    lp /= np.linalg.norm(lp) + 1e-9
    return float(np.degrees(np.arctan2(lp @ right, lp @ gp)))


def compose_corners(center, size, heading_deg, up=GRAVITY_UP):
    """(center, size, heading, up) -> (8,3) 角点，与标注 corners_cam 顺序一致。"""
    center = np.asarray(center, dtype=np.float64)
    L, W, H = size
    long, short, up = heading_to_axes(heading_deg, up)
    corners = []
    for usign in (-1, +1):                # 先底(-up)后顶(+up)
        for la, sa in _FACE_SIGNS:
            corners.append(center + la * long * L / 2
                                  + sa * short * W / 2
                                  + usign * up * H / 2)
    return np.array(corners)


def decompose_corners(corners):
    """(8,3) 角点 -> (center, size(L,W,H), heading, up)。用于从标注反推参数化。"""
    corners = np.asarray(corners, dtype=np.float64)
    center = corners.mean(0)
    up = corners[4:].mean(0) - corners[:4].mean(0)
    H = np.linalg.norm(up); up /= (H + 1e-9)
    long = corners[0] - corners[1]        # FACE_SIGNS 0(+1,-1)->1(-1,-1): 差为 +long*L
    L = np.linalg.norm(long); long /= (L + 1e-9)
    short = corners[3] - corners[0]       # 0(+1,-1)->3(+1,+1): 差为 +short*W
    W = np.linalg.norm(short)
    heading = axes_to_heading(long, up)
    return center, np.array([L, W, H]), heading, up


def box_params(corners, cam_dir, up=N_GRAVITY):
    """
    从标注 corners_cam + cam_dir 稳健地导出 (center, size(L,W,H), heading)，
    与 compose_corners 自洽，不依赖标注的 size 排列 / 角点缠绕 / topdown 符号。
        L 沿 cam_dir(投到地面)，W 沿短轴，H 沿 up。
    """
    corners = np.asarray(corners, np.float64)
    up = up / (np.linalg.norm(up) + 1e-9)
    center = corners.mean(0)
    long = np.asarray(cam_dir, np.float64)
    long = long - (long @ up) * up
    long /= np.linalg.norm(long) + 1e-9
    short = np.cross(up, long); short /= np.linalg.norm(short) + 1e-9
    P = corners - center
    size = np.array([np.ptp(P @ long), np.ptp(P @ short), np.ptp(P @ up)])
    return center, size, axes_to_heading(long, up)


def backproject(depth_m, K, mask=None):
    """深度图(米) + K -> 相机系点云 (N,3)。可选 mask 仅取被选像素且深度>0。"""
    H, W = depth_m.shape
    if mask is None:
        sel = depth_m > 0
    else:
        sel = (depth_m > 0) & (mask > 0)
    vs, us = np.nonzero(sel)
    z = depth_m[vs, us]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (us - cx) / fx * z
    y = (vs - cy) / fy * z
    return np.stack([x, y, z], axis=1)


def estimate_floor_offset(depth_m, K, n=N_GRAVITY, stride=4, band=0.10):
    """
    固定地面法向 n，仅从深度估计地面沿 n 的偏移 d（地面平面: n·p = d）。
    取沿 n 最"下方"(最负)的一层点的中位数，鲁棒且自包含(推理时可算)。
    """
    d = depth_m[::stride, ::stride]
    vs, us = np.nonzero(d > 0)
    if len(vs) < 50:
        return -0.34                       # 回退到数据集典型值
    z = d[vs, us]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.stack([(us * stride - cx) / fx * z,
                  (vs * stride - cy) / fy * z, z], axis=1)
    s = P @ n                              # 沿 up 的坐标，地面最负
    lo = np.percentile(s, 5)
    return float(np.median(s[s < lo + band]))


def estimate_gravity(depth_m, K, stride=4, n_iter=4, init=N_GRAVITY):
    """
    无标注相机: 从深度拟合地面平面法向作为重力反向(相机系, 指向上)。
    以 init 为初值取最低一层点, 迭代 PCA 求法向; 偏离 init 超 30° 则回退 init。
    """
    init = np.asarray(init, np.float64); init = init / np.linalg.norm(init)
    d = depth_m[::stride, ::stride]
    vs, us = np.nonzero(d > 0)
    if len(vs) < 100:
        return init
    z = d[vs, us]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.stack([(us * stride - cx) / fx * z, (vs * stride - cy) / fy * z, z], axis=1)
    inl = P[(P @ init) <= np.percentile(P @ init, 15)]      # 最"下方"一层作种子
    n = init
    for _ in range(n_iter):
        c = inl.mean(0)
        _, _, Vt = np.linalg.svd(inl - c, full_matrices=False)
        nn = Vt[-1]
        if nn @ init < 0:
            nn = -nn
        if nn @ init < math.cos(math.radians(30)):           # 拟合跑偏 -> 回退
            return init
        new = P[np.abs(P @ nn - nn @ c) < 0.05]
        if len(new) < 50:
            break
        inl, n = new, nn
    return n / np.linalg.norm(n)


def constrain_center(center_raw, size_H, floor_d, n=N_GRAVITY):
    """
    将原始中心投到地面平面内(2 DoF 自由) + 沿 n 设为 floor_d + H/2，
    即床底贴地面的硬约束。numpy 版(单点或 (N,3))。
    """
    center_raw = np.atleast_2d(np.asarray(center_raw, np.float64))
    inplane = center_raw - (center_raw @ n)[:, None] * n
    along = (np.atleast_1d(floor_d) + np.atleast_1d(size_H) / 2.0)[:, None] * n
    out = inplane + along
    return out[0] if out.shape[0] == 1 else out


def project_points(pts, K):
    """相机系点 (N,3) -> 像素坐标 (N,2)。z<=0 的点返回 NaN。"""
    pts = np.asarray(pts, dtype=np.float64)
    z = pts[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = pts[:, 0] / z * fx + cx
    v = pts[:, 1] / z * fy + cy
    uv = np.stack([u, v], axis=1)
    uv[z <= 1e-6] = np.nan
    return uv


# 8 角点连成 12 条边，用于画框
BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),       # 底面
    (4, 5), (5, 6), (6, 7), (7, 4),       # 顶面
    (0, 4), (1, 5), (2, 6), (3, 7),       # 立柱
]
