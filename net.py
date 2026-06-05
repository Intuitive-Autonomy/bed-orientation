"""
床 3D 框 + 朝向网络。

任务: 单帧 RGB-D + 一组床 mask  ->  每张床的 (相机系 3D bbox + 朝向)。

实现为 per-instance 回归: 对每个 mask 裁出 ROI，组成 5 通道输入
[RGB(3) + 相对深度(1) + mask(1)]，再配合由 mask+depth 反投影得到的
几何先验向量(质心/尺度锚点)，多头预测:

    center_res (3)  几何质心锚点的残差 —— 配合硬约束得到相机系框中心(米)
    size       (3)  = softplus(.)      —— (L, W, H)(米)
    heading    (72) 俯视朝向 72-bin 分类 —— cam_topdown_deg，5°/bin

硬约束(在 utils 中施加, 不作为可学习自由度):
    · 平行地面: up 轴固定 = geometry.N_GRAVITY (盒只绕竖直轴 yaw)
    · 在地面上: center 沿 up 分量 = floor_offset + H/2 (床底贴地面),
      网络的 center_res 仅决定地面内 2D 位置。

"集合->集合" 由 utils.infer_frame 在 batch 维上对多个实例并行完成。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_BINS = 72              # 5°/bin, 覆盖 -180~180
BIN_DEG = 360.0 / NUM_BINS
N_GEOM = 8                 # 几何先验向量维度 (见 utils.build_geom_prior)


def _inflate_first_conv(conv, in_ch):
    """把预训练 3 通道 conv1 扩成 in_ch 通道: 前 3 通道复制权重, 其余用 RGB 均值。"""
    w = conv.weight.data                         # (out,3,k,k)
    new = nn.Conv2d(in_ch, conv.out_channels, conv.kernel_size,
                    conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = w
        if in_ch > 3:
            new.weight[:, 3:] = w.mean(dim=1, keepdim=True).repeat(1, in_ch - 3, 1, 1)
    return new


class BedBox3DNet(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True, in_ch=5):
        super().__init__()
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        feat_dim = base.fc.in_features
        base.conv1 = _inflate_first_conv(base.conv1, in_ch)
        base.fc = nn.Identity()
        self.backbone = base

        # 几何先验编码 (质心/PCA 尺度/覆盖度)
        self.geom_mlp = nn.Sequential(
            nn.Linear(N_GEOM, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
        )
        fuse_dim = feat_dim + 64
        self.fuse_norm = nn.LayerNorm(fuse_dim)

        self.center_head  = nn.Linear(fuse_dim, 3)    # 相对几何锚点的残差(米)
        self.size_head    = nn.Linear(fuse_dim, 3)    # softplus -> (L,W,H)
        self.heading_head = nn.Linear(fuse_dim, NUM_BINS)

    def forward(self, img, geom):
        """
        img : (B, 5, H, W)   裁剪后的 RGBD+mask
        geom: (B, N_GEOM)    几何先验 (含归一化质心锚点等)
        返回 dict: center_res, size, heading_logits, heading_prob
        """
        f_img = self.backbone(img)
        f_geo = self.geom_mlp(geom)
        f = self.fuse_norm(torch.cat([f_img, f_geo], dim=1))

        size = F.softplus(self.size_head(f)) + 0.05            # >0
        logits = self.heading_head(f)
        return {
            "center_res":     self.center_head(f),             # (B,3)
            "size":           size,                            # (B,3)
            "heading_logits": logits,                          # (B,72)
            "heading_prob":   F.softmax(logits, dim=1),        # (B,72)
        }
