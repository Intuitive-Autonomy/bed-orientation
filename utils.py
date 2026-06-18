"""
数据集 / 损失 / 指标 / 推理 —— 三相机 (center/left/right) 床 3D 框 + 朝向。

每个相机(source)有各自的:
    数据目录   rehab_<cam>_May27/{rgb,depth}/<frame>.png   (depth uint16 毫米)
    标注       label-orientation/dataset/<cam>/bed_bbox_orientation_cam.json
    实例 mask  label-orientation/dataset/<cam>/bed_inst_mask/<frame>.png (像素=instance_id)
    内参 K     rehab_<cam>_May27/intrinsic.json            (各相机不同!)
    重力 up    由该相机标注统计得到 (各相机略不同, 近似 [0,-1,0])

硬约束(逐实例用所属相机的重力 up):
    · 平行地面: 盒 up 轴固定 = 该相机 gravity
    · 在地面上: center 沿 up 分量 = floor_offset + H/2 (床底贴地面)
样本以"帧"为单位成组, 以便在同帧多床间计算 BEV 重叠惩罚。
targets 由 corners_cam + cam_dir 稳健导出, 不依赖标注 size/topdown 约定。
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import geometry as G

cv2.setNumThreads(0)        # 每个 data worker 单线程, 防止线程过订阅 (见 train.py 顶部)

# ── 打包数据集 (manifest + annotations + 自带 leakage-safe split) ──
DATASET_ROOT = "/home/oliver/Documents/label-orientation/training_dataset"

CROP = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], np.float32)
NUM_BINS = 72
BIN_DEG = 360.0 / NUM_BINS
BED_CLASS = 2          # yolo26m-seg-custom: 0 person 1 chair 2 bed 3 toilet 4 wheelchair


# ──────────────────────────────────────────────
# 相机源 (从 manifest 构建; 每源各自 K / 重力 / 标注)
# ──────────────────────────────────────────────

class Source:
    """单相机源: 内参 K + 重力 up + 每帧路径/标注 (来自打包数据集 manifest)。"""
    def __init__(self, name, K):
        self.name = name
        fx, fy, cx, cy = K
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self.paths = {}                       # sample_id -> {rgb, depth, mask}
        self.labels = {}                      # sample_id -> [bed, ...]
        self.split = {}                       # sample_id -> 'train'/'val'

    def _estimate_gravity(self):
        ups = []
        for insts in self.labels.values():
            for o in insts:
                c = np.array(o["corners_cam"])
                u = c[4:].mean(0) - c[:4].mean(0)
                ups.append(u / np.linalg.norm(u))
        g = np.mean(ups, 0)
        self.gravity = (g / np.linalg.norm(g)).astype(np.float64)

    def load_frame(self, fr):
        p = self.paths[fr]
        rgb = cv2.cvtColor(cv2.imread(p["rgb"]), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(p["depth"], cv2.IMREAD_UNCHANGED)
        inst = cv2.imread(p["mask"], cv2.IMREAD_UNCHANGED)
        return rgb, depth.astype(np.float32) / 1000.0, inst

    def load_rgbd(self, fr):
        """只读 RGB+depth(训练用 YOLO 分割, 不需 GT mask)。"""
        p = self.paths[fr]
        rgb = cv2.cvtColor(cv2.imread(p["rgb"]), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(p["depth"], cv2.IMREAD_UNCHANGED)
        return rgb, depth.astype(np.float32) / 1000.0


def build_sources(root=DATASET_ROOT):
    """读取 manifest.jsonl + annotations.json -> {source_name: Source}。"""
    root = Path(root)
    ann = json.load(open(root / "annotations.json"))
    sources = {}
    with open(root / "manifest.jsonl") as f:
        for line in f:
            s = json.loads(line)
            name = s["source"]
            if name not in sources:
                sources[name] = Source(name, s["K"])
            src = sources[name]
            sid = s["id"]
            src.paths[sid] = {"rgb": s["rgb"], "depth": s["depth"],
                              "mask": str(root / s["mask"])}
            src.labels[sid] = ann[sid]
            src.split[sid] = s["split"]
    for src in sources.values():
        src._estimate_gravity()
    return sources


# ──────────────────────────────────────────────
# 光度数据增强 (整张 RGB, YOLO 在增强后的图上分割)
# ──────────────────────────────────────────────

def photometric_aug(rgb):
    """随机亮度/对比度/饱和度/色相 + 高斯噪声。只改 RGB, 不动 depth/几何。"""
    img = rgb.astype(np.float32)
    img *= np.random.uniform(0.7, 1.3)                         # 亮度
    m = img.mean()
    img = np.clip((img - m) * np.random.uniform(0.7, 1.3) + m, 0, 255)  # 对比度
    hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * np.random.uniform(0.7, 1.3), 0, 255)  # 饱和度
    hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-10, 10)) % 180            # 色相
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    if np.random.rand() < 0.5:                                 # 高斯噪声
        img += np.random.randn(*img.shape) * np.random.uniform(2, 8)
    return np.clip(img, 0, 255).astype(np.uint8)


def perturb_mask(mask_bool, p=0.8):
    """模拟 YOLO 分割噪声: 随机 腐蚀/膨胀 + 挖洞 + 边缘抖动。让网络对 mask 边界不过度依赖。"""
    if random.random() > p:
        return mask_bool
    m = mask_bool.astype(np.uint8)
    k = random.choice([3, 5, 7])
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    r = random.random()
    if r < 0.4:
        m = cv2.erode(m, ker, iterations=random.randint(1, 2))     # 欠分割
    elif r < 0.8:
        m = cv2.dilate(m, ker, iterations=1)                       # 过分割(糊出去)
    if random.random() < 0.3:                                      # 随机挖洞
        ys, xs = np.nonzero(m)
        if len(xs) > 50:
            for _ in range(random.randint(1, 3)):
                c = random.randrange(len(xs))
                rad = random.randint(5, max(6, int(0.15 * (xs.max() - xs.min() + 1))))
                cv2.circle(m, (xs[c], ys[c]), rad, 0, -1)
    return m > 0


# ──────────────────────────────────────────────
# per-instance 输入构造
# ──────────────────────────────────────────────

def _crop_resize(arr, box, size=CROP, interp=cv2.INTER_LINEAR):
    x0, y0, x1, y1 = box
    return cv2.resize(arr[y0:y1, x0:x1], (size, size), interpolation=interp)


def build_geom_prior(depth_m, mask_bool, K):
    """mask+depth 反投影 -> 几何先验(8,): anchor(3)+PCA跨度(3)+覆盖/点数(2), 及 anchor(3)。"""
    pts = G.backproject(depth_m, K, mask_bool)
    if len(pts) >= 30:
        anchor = pts.mean(0)
        c = pts - anchor
        _, evecs = np.linalg.eigh(np.cov(c.T))
        proj = c @ evecs
        ext = np.sort(np.abs(np.percentile(proj, 95, 0) - np.percentile(proj, 5, 0)))[::-1]
        cover, logn = 1.0, math.log10(len(pts) + 1)
    else:
        ys, xs = np.nonzero(mask_bool)
        valid = depth_m[ys, xs]; valid = valid[valid > 0]
        z = float(np.median(valid)) if len(valid) else 3.0
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        anchor = np.array([(xs.mean() - cx) / fx * z, (ys.mean() - cy) / fy * z, z])
        ext = np.array([2.0, 1.0, 0.6]); cover, logn = 0.0, 0.0
    geom = np.concatenate([anchor, ext, [cover, logn]]).astype(np.float32)
    return geom, anchor.astype(np.float32)


def build_input(rgb, depth_m, mask_bool, K, pad=0.25, jitter=False, geom_anchor=None):
    """单实例 mask -> (img_tensor(5,224,224), geom(8,), anchor(3,)) 或 None。
    geom_anchor 给定时直接复用预计算的 (geom, anchor), 跳过反投影/PCA。"""
    ys, xs = np.nonzero(mask_bool)
    if len(xs) == 0:
        return None
    H, W = depth_m.shape
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = x1 - x0, y1 - y0
    px, py = int(bw * pad), int(bh * pad)
    if jitter:
        px += random.randint(-bw // 10 - 1, bw // 10 + 1)
        py += random.randint(-bh // 10 - 1, bh // 10 + 1)
    box = (max(0, x0 - px), max(0, y0 - py), min(W, x1 + px + 1), min(H, y1 + py + 1))

    rgb_c = _crop_resize(rgb, box).astype(np.float32) / 255.0
    rgb_c = (rgb_c - IMAGENET_MEAN) / IMAGENET_STD
    depth_c = _crop_resize(depth_m, box, interp=cv2.INTER_NEAREST)
    mask_c = _crop_resize(mask_bool.astype(np.uint8), box, interp=cv2.INTER_NEAREST)

    valid = depth_c[(mask_c > 0) & (depth_c > 0)]
    med = float(np.median(valid)) if len(valid) else 3.0
    dch = np.where(depth_c > 0, (depth_c - med) / 1.5, 0.0).astype(np.float32)

    img = np.concatenate([rgb_c.transpose(2, 0, 1),
                          dch[None], mask_c.astype(np.float32)[None]], 0)
    if geom_anchor is None:
        geom, anchor = build_geom_prior(depth_m, mask_bool, K)
    else:
        geom, anchor = geom_anchor
    return (torch.from_numpy(img),
            torch.from_numpy(np.asarray(geom, np.float32)),
            torch.from_numpy(np.asarray(anchor, np.float32)))


# ──────────────────────────────────────────────
# 硬约束 + 朝向轴 (torch, 逐实例 up)
# ──────────────────────────────────────────────

def constrain_center(center_raw, size_H, floor_d, up):
    """硬约束: 中心地面内 2 DoF 自由, 沿 up 分量 = floor_d + H/2。up:(M,3)。"""
    along = (center_raw * up).sum(1, keepdim=True)
    inplane = center_raw - along * up
    return inplane + (floor_d + size_H / 2.0)[:, None] * up


def heading_to_axes_t(heading_deg, up):
    """heading(度, M) + up(M,3) -> (long, short) 单位轴 (M,3)。"""
    gaze = torch.tensor([0.0, 0.0, 1.0], device=up.device).expand_as(up)
    gp = gaze - (gaze * up).sum(1, keepdim=True) * up
    gp = F.normalize(gp, dim=1)
    right = F.normalize(torch.cross(gp, up, dim=1), dim=1)
    t = torch.deg2rad(heading_deg)
    long = F.normalize(torch.cos(t)[:, None] * gp + torch.sin(t)[:, None] * right, dim=1)
    short = F.normalize(torch.cross(up, long, dim=1), dim=1)
    return long, short


# ──────────────────────────────────────────────
# Dataset (返回整帧原始数据; mask 由主循环用 YOLO 实时分割)
# ──────────────────────────────────────────────

class BedBox3DDataset(Dataset):
    """每个样本 = 某相机的一帧: 增强后的 RGB + depth + 该帧每张床的 GT(center/size/heading)。
    不在此处选 mask; YOLO 分割与匹配放在主循环(见 assemble_batch)。"""

    def __init__(self, split="train", augment=False, sources=None):
        self.sources = sources if sources is not None else build_sources()
        self.augment = augment
        self.items = []                       # (src_name, frame_id), 用数据集自带的防泄漏 split
        for name, src in self.sources.items():
            for fr in sorted(src.labels.keys()):
                if src.split[fr] == split:
                    self.items.append((name, fr))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        name, fr = self.items[idx]
        src = self.sources[name]
        g = src.gravity
        rgb, depth_m, inst = src.load_frame(fr)   # 含 GT 实例 mask
        if self.augment:
            rgb = photometric_aug(rgb)        # 随机光度增强(GT-mask 与 YOLO 路径共用)
        floor_d = G.estimate_floor_offset(depth_m, src.K, g)
        ids, cen, siz, head = [], [], [], []
        for o in src.labels[fr]:
            center, size, heading = G.box_params(o["corners_cam"], o["cam_dir"], g)
            ids.append(int(o["instance_id"])); cen.append(center)
            siz.append(size); head.append(heading)
        return {
            "rgb": rgb, "depth": depth_m, "inst": inst, "K": src.K, "gravity": g,
            "floor": float(floor_d), "ids": ids,
            "centers": np.array(cen), "sizes": np.array(siz), "headings": np.array(head),
        }


def collate_frames(batch):
    """整帧样本不在 worker 端拼接(YOLO 在主循环跑), 原样传一个 frame 列表。"""
    return batch


# ──────────────────────────────────────────────
# YOLO 分割 -> 匹配 GT -> 组 batch (主循环, GPU)
# ──────────────────────────────────────────────

def _bed_masks_centroids(res, depth_m, K, min_area=1500):
    """单帧 YOLO 结果 -> [(mask_bool, 3D 质心)], 按置信度 2D 去重 + 需要有效深度。"""
    masks, cents = [], []
    if res.masks is None:
        return masks, cents
    H, W = res.orig_shape
    cls = res.boxes.cls.int().cpu().numpy()
    cf = res.boxes.conf.cpu().numpy()
    md = res.masks.data.cpu().numpy()
    beds = sorted([i for i in range(len(cls)) if cls[i] == BED_CLASS], key=lambda i: -cf[i])
    occ = np.zeros((H, W), bool)
    for i in beds:
        m = cv2.resize(md[i], (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
        m &= ~occ                                     # 重叠像素归更高分的床
        if m.sum() < min_area:
            continue
        pts = G.backproject(depth_m, K, m)
        if len(pts) < 30:
            continue
        occ |= m
        masks.append(m); cents.append(pts.mean(0))
    return masks, cents


NPTS = 256          # 每实例用于"框包含 mask 点"损失的采样点数


def _sample_mask_points(depth_m, mask_bool, K, fallback):
    """mask 反投影点云中固定采样 NPTS 个(不足则有放回)。无点则用 fallback(锚点)填充。"""
    pts = G.backproject(depth_m, K, mask_bool)
    if len(pts) == 0:
        return np.tile(fallback, (NPTS, 1)).astype(np.float32)
    idx = np.random.randint(0, len(pts), NPTS)
    return pts[idx].astype(np.float32)


def _match_yolo_to_gt(masks, cents, f, match_thresh=2.0):
    """YOLO mask <-> GT 床 按 3D 质心唯一贪心匹配, 产出 (mask, gt_idx) 列表。"""
    pairs = sorted((np.linalg.norm(cents[mi] - f["centers"][gj]), gj, mi)
                   for gj in range(len(f["centers"])) for mi in range(len(masks)))
    out, gt_done, used = [], set(), set()
    for d, gj, mi in pairs:
        if d > match_thresh:
            break
        if gj in gt_done or mi in used:
            continue
        out.append((masks[mi], gj)); gt_done.add(gj); used.add(mi)
    return out


def assemble_batch(frames, yolo=None, conf=0.25, min_area=1500, match_thresh=2.0,
                   yolo_prob=0.0, perturb=True):
    """
    组 batch。逐帧以 yolo_prob 概率用"实时 YOLO mask(匹配 GT)", 否则用"GT mask"。
    GT mask 路径可选 mask 扰动增强(perturb)以贴近部署噪声。yolo=None 则全程 GT。
    返回 (batch_dict, group) 或 (None, None)。
    """
    use_yolo = [(yolo is not None and random.random() < yolo_prob) for _ in frames]
    if any(use_yolo):                                   # 仅对选中的帧批量跑 YOLO
        ridx = [i for i, u in enumerate(use_yolo) if u]
        res_list = yolo.predict([cv2.cvtColor(frames[i]["rgb"], cv2.COLOR_BGR2RGB)
                                 for i in ridx], conf=conf, verbose=False)
        results = {i: r for i, r in zip(ridx, res_list)}

    imgs, geoms, anchors, C, S, Hd, F, U, grp, P = [], [], [], [], [], [], [], [], [], []
    for gi, f in enumerate(frames):
        if len(f["centers"]) == 0:
            continue
        if use_yolo[gi]:                                # 实时 YOLO mask -> 匹配 GT 框
            masks, cents = _bed_masks_centroids(results[gi], f["depth"], f["K"], min_area)
            sel = _match_yolo_to_gt(masks, cents, f, match_thresh)
            items = [(m, gj, False) for m, gj in sel]
        else:                                           # GT mask (像素=instance_id)
            items = [((f["inst"] == iid), gj, perturb) for gj, iid in enumerate(f["ids"])]
        for mask, gj, do_perturb in items:
            mb = perturb_mask(mask) if do_perturb else mask
            built = build_input(f["rgb"], f["depth"], mb, f["K"])
            if built is None:
                continue
            img, geom, anchor = built
            imgs.append(img); geoms.append(geom); anchors.append(anchor)
            C.append(f["centers"][gj]); S.append(f["sizes"][gj]); Hd.append(f["headings"][gj])
            F.append(f["floor"]); U.append(f["gravity"]); grp.append(gi)
            P.append(_sample_mask_points(f["depth"], mb, f["K"], anchor.numpy()))
    if not imgs:
        return None, None
    batch = {
        "img": torch.stack(imgs), "geom": torch.stack(geoms), "anchor": torch.stack(anchors),
        "center": torch.tensor(np.array(C), dtype=torch.float32),
        "size":   torch.tensor(np.array(S), dtype=torch.float32),
        "heading": torch.tensor(np.array(Hd), dtype=torch.float32),
        "floor":  torch.tensor(F, dtype=torch.float32),
        "up":     torch.tensor(np.array(U), dtype=torch.float32),
        "points": torch.tensor(np.array(P), dtype=torch.float32),     # (M,NPTS,3) mask 点云
    }
    return batch, torch.tensor(grp, dtype=torch.long)


# ──────────────────────────────────────────────
# 损失
# ──────────────────────────────────────────────

def _soft_heading_label(heading_deg, sigma=7.0, device="cpu"):
    bins = (torch.arange(NUM_BINS, device=device) * BIN_DEG + 180) % 360 - 180
    diff = (bins - heading_deg.unsqueeze(1) + 180) % 360 - 180
    soft = torch.exp(-diff ** 2 / (2 * sigma ** 2))
    return soft / soft.sum(1, keepdim=True)


def heading_prob_to_deg(prob):
    rad = torch.deg2rad((torch.arange(NUM_BINS, device=prob.device) * BIN_DEG + 180) % 360 - 180)
    s = (prob * torch.sin(rad)).sum(-1)
    c = (prob * torch.cos(rad)).sum(-1)
    return torch.rad2deg(torch.atan2(s, c))


def _pair_indices(group):
    """同帧实例的所有 (i<j) 下标对。"""
    ii, jj = [], []
    for g in torch.unique(group):
        idx = torch.nonzero(group == g, as_tuple=False).flatten()
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                ii.append(idx[a]); jj.append(idx[b])
    if not ii:
        return None
    return torch.tensor(ii), torch.tensor(jj)


def bev_overlap_loss(center, size, heading, up, group):
    """同帧床的 BEV(俯视)有向矩形重叠惩罚 (分离轴穿透深度)。返回标量(米)。"""
    pairs = _pair_indices(group)
    if pairs is None:
        return center.new_zeros(())
    i, j = pairs[0].to(center.device), pairs[1].to(center.device)
    long, short = heading_to_axes_t(heading, up)
    L, W = size[:, 0], size[:, 1]

    axes = torch.stack([long[i], short[i], long[j], short[j]], dim=1)   # (P,4,3)
    delta = center[j] - center[i]                                       # (P,3)
    proj = (axes * delta[:, None, :]).sum(-1).abs()                     # (P,4)

    def support(lng, sht, Lk, Wk):
        return ((axes * lng[:, None, :]).sum(-1).abs() * (Lk[:, None] / 2)
                + (axes * sht[:, None, :]).sum(-1).abs() * (Wk[:, None] / 2))

    sup = (support(long[i], short[i], L[i], W[i])
           + support(long[j], short[j], L[j], W[j]))                    # (P,4)
    penetration = (sup - proj).min(dim=1).values                       # (P,)
    return F.relu(penetration).mean()


def containment_loss(center, size, heading, up, points, inlier_frac=0.9, margin=0.0):
    """
    惩罚 mask 点落在预测框之外, 让框包含"大部分"对应 mask 点。
    把点转到框局部坐标, 沿三轴取超出半边长的距离; 仅对最靠内的 inlier_frac
    比例点求和(忽略最差的离群点 -> "大部分"而非"全部"), 返回标量(米²)。
    """
    long, short = heading_to_axes_t(heading, up)        # (M,3)
    rel = points - center[:, None, :]                   # (M,N,3)
    lx = (rel * long[:, None, :]).sum(-1)               # 沿长轴
    ly = (rel * short[:, None, :]).sum(-1)              # 沿短轴
    lz = (rel * up[:, None, :]).sum(-1)                 # 沿 up
    half = size / 2.0
    ox = F.relu(lx.abs() - half[:, 0:1] - margin)
    oy = F.relu(ly.abs() - half[:, 1:2] - margin)
    oz = F.relu(lz.abs() - half[:, 2:3] - margin)
    outside = ox ** 2 + oy ** 2 + oz ** 2               # (M,N) 每点超出量
    k = max(1, int(inlier_frac * outside.shape[1]))
    inlier = torch.sort(outside, dim=1).values[:, :k]   # 丢掉最差(1-frac), 抗离群
    return inlier.mean()


@torch.no_grad()
def box_coverage(center, size, heading, up, points):
    """每实例: mask 点落在预测框内的比例 (M,)。监控用。"""
    long, short = heading_to_axes_t(heading, up)
    rel = points - center[:, None, :]
    lx = (rel * long[:, None, :]).sum(-1).abs()
    ly = (rel * short[:, None, :]).sum(-1).abs()
    lz = (rel * up[:, None, :]).sum(-1).abs()
    half = size / 2.0
    inside = (lx <= half[:, 0:1]) & (ly <= half[:, 1:2]) & (lz <= half[:, 2:3])
    return inside.float().mean(dim=1)


def bedbox_loss(pred, batch, w=None):
    """多任务损失(含硬约束中心 + 重叠惩罚 + 框包含 mask 点)。返回 (total, dict)。"""
    w = w or {"center": 5.0, "size": 5.0, "heading": 3.0, "overlap": 2.0, "contain": 1.0}
    dev = pred["center_res"].device
    up, size = batch["up"].to(dev), pred["size"]
    center = constrain_center(batch["anchor"].to(dev) + pred["center_res"],
                              size[:, 2], batch["floor"].to(dev), up)
    l_center = F.smooth_l1_loss(center, batch["center"].to(dev))
    l_size = F.smooth_l1_loss(size, batch["size"].to(dev))
    soft = _soft_heading_label(batch["heading"].to(dev), device=dev)
    l_head = F.kl_div(torch.log(pred["heading_prob"] + 1e-8), soft, reduction="batchmean")
    hp = heading_prob_to_deg(pred["heading_prob"])
    l_ovl = bev_overlap_loss(center, size, hp, up, batch["group"])
    l_con = containment_loss(center, size, hp, up, batch["points"].to(dev))
    total = (w["center"] * l_center + w["size"] * l_size + w["heading"] * l_head
             + w["overlap"] * l_ovl + w["contain"] * l_con)
    return total, {"center": l_center.item(), "size": l_size.item(),
                   "contain": l_con.item(),
                   "heading": l_head.item(), "overlap": l_ovl.item()}


# ──────────────────────────────────────────────
# 指标 / 解码
# ──────────────────────────────────────────────

def decode(pred, anchor, floor, up):
    """网络输出 + 硬约束 -> center(B,3), size(B,3), heading(B,) (numpy)。"""
    dev = pred["center_res"].device
    size = pred["size"]
    center = constrain_center(anchor.to(dev) + pred["center_res"],
                              size[:, 2], floor.to(dev), up.to(dev))
    heading = heading_prob_to_deg(pred["heading_prob"])
    return (center.detach().cpu().numpy(), size.detach().cpu().numpy(),
            heading.detach().cpu().numpy())


@torch.no_grad()
def evaluate(model, loader, device, yolo=None, conf=0.25, yolo_prob=0.0):
    """验证: 默认用干净 GT mask(yolo_prob=0); 传 yolo + yolo_prob>0 可做部署式(YOLO)评估。"""
    model.eval()
    ce, se, he, cov, ovl, npair, nmatched, ngt = [], [], [], [], 0.0, 0, 0, 0
    for frames in loader:
        ngt += sum(len(f["centers"]) for f in frames)
        batch, group = assemble_batch(frames, yolo, conf=conf,
                                      yolo_prob=yolo_prob, perturb=False)
        if batch is None:
            continue
        up = batch["up"].to(device)
        pred = model(batch["img"].to(device), batch["geom"].to(device))
        size = pred["size"]
        center = constrain_center(batch["anchor"].to(device) + pred["center_res"],
                                  size[:, 2], batch["floor"].to(device), up)
        nmatched += len(group)
        ce.append((center - batch["center"].to(device)).norm(dim=1).cpu())
        se.append((size - batch["size"].to(device)).abs().mean(1).cpu())
        hp = heading_prob_to_deg(pred["heading_prob"])
        he.append(((hp - batch["heading"].to(device) + 180) % 360 - 180).abs().cpu())
        cov.append(box_coverage(center, size, hp, up, batch["points"].to(device)).cpu())
        pairs = _pair_indices(group)
        if pairs is not None:
            ovl += bev_overlap_loss(center, size, hp, up, group).item() * len(pairs[0])
            npair += len(pairs[0])
    if not ce:
        return {"recall": 0.0, "center_err": 0.0, "size_err": 0.0,
                "head_mae": 0.0, "head_acc10": 0.0, "overlap": 0.0, "coverage": 0.0}
    ce, se, he, cov = torch.cat(ce), torch.cat(se), torch.cat(he), torch.cat(cov)
    return {
        "coverage": cov.mean().item() * 100,          # mask 点落在预测框内的比例
        "recall": nmatched / max(1, ngt) * 100,       # YOLO 匹配上的 GT 床比例
        "center_err": ce.mean().item(),
        "size_err":   se.mean().item(),
        "head_mae":   he.mean().item(),
        "head_acc10": (he < 10).float().mean().item() * 100,
        "overlap":    (ovl / npair) if npair else 0.0,
    }


# ──────────────────────────────────────────────
# 集合 -> 集合 推理接口
# ──────────────────────────────────────────────

@torch.no_grad()
def infer_frame(model, rgb, depth_m, inst, K, gravity, device="cpu", instance_ids=None):
    """
    单帧 RGB-D + 实例 mask 集合 -> 每张床 3D 框 list(平行/贴地硬约束, 用该相机 gravity)。
    返回 [{instance_id, center, size(L,W,H), heading_deg, corners(8,3)}].
    """
    model.eval()
    gravity = np.asarray(gravity, np.float64)
    if instance_ids is None:
        instance_ids = [i for i in np.unique(inst) if i != 0]
    floor_d = G.estimate_floor_offset(depth_m, K, gravity)
    imgs, geoms, anchors, ids = [], [], [], []
    for iid in instance_ids:
        built = build_input(rgb, depth_m, inst == iid, K)
        if built is None:
            continue
        img, geom, anchor = built
        imgs.append(img); geoms.append(geom); anchors.append(anchor); ids.append(int(iid))
    if not imgs:
        return []
    pred = model(torch.stack(imgs).to(device), torch.stack(geoms).to(device))
    floor = torch.full((len(ids),), float(floor_d))
    up = torch.tensor(np.tile(gravity, (len(ids), 1)), dtype=torch.float32)
    center, size, heading = decode(pred, torch.stack(anchors), floor, up)
    out = []
    for k, iid in enumerate(ids):
        corners = G.compose_corners(center[k], size[k], float(heading[k]), gravity)
        out.append({"instance_id": iid, "center": center[k], "size": size[k],
                    "heading_deg": float(heading[k]), "corners": corners})
    return out
