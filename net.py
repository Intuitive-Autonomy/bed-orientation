import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_BINS = 72  # 5° per bin, covers 0~355°


class YawRegressor(nn.Module):
    def __init__(self, backbone="resnet50", pretrained=True):
        super().__init__()
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
        elif backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.backbone = base
        self.fc_norm = nn.LayerNorm(feat_dim)
        self.hoe_head = nn.Linear(feat_dim, NUM_BINS)

    def forward(self, x):
        feat = self.backbone(x)
        return F.softmax(self.hoe_head(self.fc_norm(feat)), dim=1)  # (B, 72)
