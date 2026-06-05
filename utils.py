"""
数据集 / 损失 / 指标 / 推理。

数据来源:
    RGB    : rehab_full_May27/rgb/<frame>.png      (1280x720 uint8)
    DEPTH  : rehab_full_May27/depth/<frame>.png    (uint16, 毫米)
    MASK   : label-orientation/bed_inst_mask/<frame>.png  (uint8, 像素值=instance_id)
    LABEL  : label-orientation/bed_bbox_orientation_cam.json
    K      : rehab_full_May27/intrinsic.json

硬约束(见 geometry):
    · 平行地面: up 轴固定 = N_GRAVITY
    · 在地面上: center 沿 up 分量 = floor_offset + H/2 (床底贴地面)
样本以"帧"为单位成组, 以便在同帧多床间计算 BEV 重叠惩罚。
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

# ── 默认路径 ─────────────────────────────────────
DATA_ROOT  = "/home/oliver/Documents/data/rehab_full_May27"
LABEL_ROOT = "/home/oliver/Documents/label-orientation"
RGB_DIR    = f"{DATA_ROOT}/rgb"
DEPTH_DIR  = f"{DATA_ROOT}/depth"
MASK_DIR   = f"{LABEL_ROOT}/bed_inst_mask"
LABEL_JSON = f"{LABEL_ROOT}/bed_bbox_orientation_cam.json"
INTRINSIC  = f"{DATA_ROOT}/intrinsic.json"

CROP = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], np.float32)
NUM_BINS = 72
BIN_DEG = 360.0 / NUM_BINS

# 固定重力(相机系) torch 常量, 以及地面内基(gp=视线投影, right) 供 heading->轴换算
_N = torch.tensor(G.N_GRAVITY, dtype=torch.float32)


def _ground_basis(n):
    gaze = torch.tensor([0.0, 0.0, 1.0])
    gp = gaze - (gaze @ n) * n; gp = gp / gp.norm()
    right = torch.cross(gp, n, dim=0); right = right / right.norm()
    return gp, right


_GP, _RIGHT = _ground_basis(_N)


# ──────────────────────────────────────────────
# 单帧 I/O
# ──────────────────────────────────────────────

def load_frame(frame_id):
    """返回 rgb(H,W,3 uint8), depth_m(H,W float32 米), inst(H,W uint8 实例id)。"""
    rgb = cv2.cvtColor(cv2.imread(f"{RGB_DIR}/{frame_id}.png"), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(f"{DEPTH_DIR}/{frame_id}.png", cv2.IMREAD_UNCHANGED)
    depth_m = depth.astype(np.float32) / 1000.0
    inst = cv2.imread(f"{MASK_DIR}/{frame_id}.png", cv2.IMREAD_UNCHANGED)
    return rgb, depth_m, inst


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
        evals, evecs = np.linalg.eigh(np.cov(c.T))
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


def build_input(rgb, depth_m, mask_bool, K, pad=0.25, jitter=False):
    """单实例 mask -> (img_tensor(5,224,224), geom(8,), anchor(3,)) 或 None。"""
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
    geom, anchor = build_geom_prior(depth_m, mask_bool, K)
    return torch.from_numpy(img), torch.from_numpy(geom), torch.from_numpy(anchor)


# ──────────────────────────────────────────────
# 硬约束 + 朝向轴 (torch)
# ──────────────────────────────────────────────

def constrain_center(center_raw, size_H, floor_d):
    """硬约束: 中心地面内 2 DoF 自由, 沿 up 分量 = floor_d + H/2 (床底贴地面)。"""
    n = _N.to(center_raw.device)
    inplane = center_raw - (center_raw @ n)[:, None] * n
    return inplane + (floor_d + size_H / 2.0)[:, None] * n


def heading_to_axes_t(heading_deg):
    """heading(度, M) -> (long, short) 单位轴 (M,3), up 固定 = N_GRAVITY。"""
    dev = heading_deg.device
    gp, right, n = _GP.to(dev), _RIGHT.to(dev), _N.to(dev)
    t = torch.deg2rad(heading_deg)
    long = torch.cos(t)[:, None] * gp + torch.sin(t)[:, None] * right
    long = F.normalize(long, dim=1)
    short = torch.cross(n.expand_as(long), long, dim=1)
    return long, F.normalize(short, dim=1)


# ──────────────────────────────────────────────
# Dataset (帧级成组)
# ──────────────────────────────────────────────

class BedBox3DDataset(Dataset):
    """每个样本 = 一帧及其全部床实例 (用于同帧重叠损失)。"""

    def __init__(self, split="train", val_ratio=0.1, augment=False,
                 label_json=LABEL_JSON, intrinsic=INTRINSIC):
        *_, self.K = G.load_intrinsics(intrinsic)
        with open(label_json) as f:
            self.labels = json.load(f)
        frames = sorted(self.labels.keys())
        step = max(2, int(round(1 / val_ratio)))
        val_frames = set(frames[::step])
        self.frames = [f for f in frames if (f in val_frames) == (split == "val")]
        self.augment = augment

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        fr = self.frames[idx]
        rgb, depth_m, inst = load_frame(fr)
        floor_d = G.estimate_floor_offset(depth_m, self.K)
        imgs, geoms, anchors, cen, siz, head = [], [], [], [], [], []
        for o in self.labels[fr]:
            built = build_input(rgb, depth_m, inst == o["instance_id"], self.K,
                                jitter=self.augment)
            if built is None:
                continue
            img, geom, anchor = built
            imgs.append(img); geoms.append(geom); anchors.append(anchor)
            cen.append(o["center_cam"]); siz.append(o["size"]); head.append(o["cam_topdown_deg"])
        if not imgs:                                  # 整帧无有效实例, 取下一帧
            return self.__getitem__((idx + 1) % len(self))
        k = len(imgs)
        return {
            "img":    torch.stack(imgs),
            "geom":   torch.stack(geoms),
            "anchor": torch.stack(anchors),
            "center": torch.tensor(cen, dtype=torch.float32),
            "size":   torch.tensor(siz, dtype=torch.float32),
            "heading": torch.tensor(head, dtype=torch.float32),
            "floor":  torch.full((k,), float(floor_d)),
        }


def collate_frames(batch):
    """把多帧实例拼成一个 batch, 并给出 group(每实例所属帧序号)。"""
    out = {k: torch.cat([b[k] for b in batch], 0)
           for k in ("img", "geom", "anchor", "center", "size", "heading", "floor")}
    group = torch.cat([torch.full((len(b["heading"]),), i, dtype=torch.long)
                       for i, b in enumerate(batch)])
    return out, group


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


def bev_overlap_loss(center, size, heading, group):
    """
    同帧床的 BEV(俯视)有向矩形重叠惩罚。对每对床用分离轴(SAT)算穿透深度,
    relu(穿透) 即惩罚; 不重叠(任一轴可分离)时为 0。返回标量(米)。
    """
    pairs = _pair_indices(group)
    if pairs is None:
        return center.new_zeros(())
    i, j = pairs
    i, j = i.to(center.device), j.to(center.device)
    long, short = heading_to_axes_t(heading)
    L, W = size[:, 0], size[:, 1]

    axes = torch.stack([long[i], short[i], long[j], short[j]], dim=1)   # (P,4,3)
    delta = center[j] - center[i]                                       # (P,3)
    proj = (axes * delta[:, None, :]).sum(-1).abs()                     # (P,4)

    def support(lng, sht, Lk, Wk):                                      # 盒在各轴上的半投影
        return ((axes * lng[:, None, :]).sum(-1).abs() * (Lk[:, None] / 2)
                + (axes * sht[:, None, :]).sum(-1).abs() * (Wk[:, None] / 2))

    sup = (support(long[i], short[i], L[i], W[i])
           + support(long[j], short[j], L[j], W[j]))                    # (P,4)
    penetration = (sup - proj).min(dim=1).values                       # (P,) >0 即重叠
    return F.relu(penetration).mean()


def bedbox_loss(pred, batch, w=None):
    """多任务损失(含硬约束中心 + 重叠惩罚)。返回 (total, dict)。"""
    w = w or {"center": 5.0, "size": 5.0, "heading": 1.0, "overlap": 2.0}
    dev = pred["center_res"].device
    size = pred["size"]
    center = constrain_center(batch["anchor"].to(dev) + pred["center_res"],
                              size[:, 2], batch["floor"].to(dev))
    l_center = F.smooth_l1_loss(center, batch["center"].to(dev))
    l_size = F.smooth_l1_loss(size, batch["size"].to(dev))
    soft = _soft_heading_label(batch["heading"].to(dev), device=dev)
    l_head = F.kl_div(torch.log(pred["heading_prob"] + 1e-8), soft, reduction="batchmean")
    hp = heading_prob_to_deg(pred["heading_prob"])
    l_ovl = bev_overlap_loss(center, size, hp, batch["group"])
    total = (w["center"] * l_center + w["size"] * l_size
             + w["heading"] * l_head + w["overlap"] * l_ovl)
    return total, {"center": l_center.item(), "size": l_size.item(),
                   "heading": l_head.item(), "overlap": l_ovl.item()}


# ──────────────────────────────────────────────
# 指标 / 解码
# ──────────────────────────────────────────────

def decode(pred, anchor, floor):
    """网络输出 + 硬约束 -> center(B,3), size(B,3), heading(B,) (numpy)。"""
    dev = pred["center_res"].device
    size = pred["size"]
    center = constrain_center(anchor.to(dev) + pred["center_res"], size[:, 2], floor.to(dev))
    heading = heading_prob_to_deg(pred["heading_prob"])
    return (center.detach().cpu().numpy(), size.detach().cpu().numpy(),
            heading.detach().cpu().numpy())


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ce, se, he, ovl, npair = [], [], [], 0.0, 0
    for batch, group in loader:
        batch["group"] = group
        pred = model(batch["img"].to(device), batch["geom"].to(device))
        size = pred["size"]
        center = constrain_center(batch["anchor"].to(device) + pred["center_res"],
                                  size[:, 2], batch["floor"].to(device))
        ce.append((center - batch["center"].to(device)).norm(dim=1).cpu())
        se.append((size - batch["size"].to(device)).abs().mean(1).cpu())
        hp = heading_prob_to_deg(pred["heading_prob"])
        he.append(((hp - batch["heading"].to(device) + 180) % 360 - 180).abs().cpu())
        pairs = _pair_indices(group)
        if pairs is not None:
            i, j = pairs
            long, short = heading_to_axes_t(hp)
            L, W = size[:, 0], size[:, 1]
            axes = torch.stack([long[i], short[i], long[j], short[j]], 1)
            delta = center[j] - center[i]
            proj = (axes * delta[:, None, :]).sum(-1).abs()
            sup = ((axes * long[i][:, None]).sum(-1).abs() * L[i][:, None] / 2
                   + (axes * short[i][:, None]).sum(-1).abs() * W[i][:, None] / 2
                   + (axes * long[j][:, None]).sum(-1).abs() * L[j][:, None] / 2
                   + (axes * short[j][:, None]).sum(-1).abs() * W[j][:, None] / 2)
            pen = F.relu((sup - proj).min(1).values)
            ovl += pen.sum().item(); npair += len(i)
    ce, se, he = torch.cat(ce), torch.cat(se), torch.cat(he)
    return {
        "center_err": ce.mean().item(),
        "size_err":   se.mean().item(),
        "head_mae":   he.mean().item(),
        "head_acc10": (he < 10).float().mean().item() * 100,
        "overlap":    (ovl / npair) if npair else 0.0,    # 米/对
    }


# ──────────────────────────────────────────────
# 集合 -> 集合 推理接口
# ──────────────────────────────────────────────

@torch.no_grad()
def infer_frame(model, rgb, depth_m, inst, K, device="cpu", instance_ids=None):
    """
    单帧 RGB-D + 实例 mask 集合 -> 每张床的 3D 框 list(已施加平行/贴地硬约束)。
    返回 [{instance_id, center, size(L,W,H), heading_deg, corners(8,3)}].
    """
    model.eval()
    if instance_ids is None:
        instance_ids = [i for i in np.unique(inst) if i != 0]
    floor_d = G.estimate_floor_offset(depth_m, K)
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
    center, size, heading = decode(pred, torch.stack(anchors), floor)
    out = []
    for k, iid in enumerate(ids):
        corners = G.compose_corners(center[k], size[k], float(heading[k]), G.N_GRAVITY)
        out.append({"instance_id": iid, "center": center[k], "size": size[k],
                    "heading_deg": float(heading[k]), "corners": corners})
    return out
