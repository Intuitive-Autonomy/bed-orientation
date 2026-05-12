import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

class BedDataset(Dataset):
    def __init__(self, root, split, transform=None, augment=False):
        """
        root: 数据集根目录，含 train/val 子目录和 train_labels.json/val_labels.json
        augment: 是否启用水平翻转（训练时开启，翻转时同步修正 yaw）
        """
        self.img_dir = Path(root) / split
        self.transform = transform
        self.augment = augment
        with open(Path(root) / f"{split}_labels.json") as f:
            labels = json.load(f)
        self.items = list(labels.items())  # [(img_id, yaw_deg), ...]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_id, yaw_deg = self.items[idx]
        img = Image.open(self.img_dir / f"{img_id}.png").convert("RGB")

        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            yaw_deg = (180.0 - yaw_deg) % 360.0

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(yaw_deg, dtype=torch.float32)


# ──────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────

class RandomSideErasing:
    """以 p 的概率从左或右边缘擦除宽度为 min_frac~max_frac 的竖条。"""
    def __init__(self, p=0.3, min_frac=0.05, max_frac=0.5):
        self.p = p
        self.min_frac = min_frac
        self.max_frac = max_frac

    def __call__(self, img):  # img: tensor (C, H, W)
        if random.random() > self.p:
            return img
        w = img.shape[-1]
        erase_w = int(random.uniform(self.min_frac, self.max_frac) * w)
        if random.random() < 0.5:
            img = img.clone()
            img[:, :, :erase_w] = 0       # 左侧
        else:
            img = img.clone()
            img[:, :, -erase_w:] = 0      # 右侧
        return img


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomCrop(224, padding=16, fill=128),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.05, 0.5), ratio=(0.3, 3.3), value=0),
        RandomSideErasing(p=0.3, min_frac=0.05, max_frac=0.5),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


# ──────────────────────────────────────────────
# Loss & Metrics
# ──────────────────────────────────────────────

def _make_soft_label(gt_yaw_deg, sigma=7.0, device="cpu"):
    """Gaussian soft label over 72 bins centred at gt_yaw_deg."""
    bins = torch.arange(72, device=device) * 5.0          # (72,) degrees
    diff = (bins - gt_yaw_deg.unsqueeze(1) + 180) % 360 - 180  # circular distance
    soft = torch.exp(-diff ** 2 / (2 * sigma ** 2))
    return soft / soft.sum(dim=1, keepdim=True)


def hoe_loss(pred_prob, gt_yaw_deg, sigma=7.0):
    """KL divergence between predicted softmax and Gaussian soft label."""
    soft = _make_soft_label(gt_yaw_deg, sigma=sigma, device=pred_prob.device)
    return F.kl_div(torch.log(pred_prob + 1e-8), soft, reduction="batchmean")


def prob_to_yaw(prob):
    """72-bin softmax → yaw angle (degrees) via circular weighted mean."""
    bins_rad = torch.arange(72, device=prob.device) * (5.0 * math.pi / 180.0)
    sin_sum = (prob * torch.sin(bins_rad)).sum(dim=-1)
    cos_sum = (prob * torch.cos(bins_rad)).sum(dim=-1)
    return torch.atan2(sin_sum, cos_sum) * (180.0 / math.pi) % 360.0


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns dict: mae, acc@5°, acc@10°, acc@15°, acc@30°"""
    model.eval()
    errors = []
    for imgs, gts in loader:
        imgs, gts = imgs.to(device), gts.to(device)
        pred_yaw = prob_to_yaw(model(imgs))
        diff = ((pred_yaw - gts + 180) % 360 - 180).abs()
        errors.append(diff.cpu())
    errors = torch.cat(errors)
    return {
        "mae":   errors.mean().item(),
        "acc5":  (errors < 5).float().mean().item()  * 100,
        "acc10": (errors < 10).float().mean().item() * 100,
        "acc15": (errors < 15).float().mean().item() * 100,
        "acc30": (errors < 30).float().mean().item() * 100,
    }


def pred_to_yaw(pred_prob):
    """(B, 72) softmax → yaw angle (degrees), single sample or batch."""
    if pred_prob.dim() == 1:
        pred_prob = pred_prob.unsqueeze(0)
    result = prob_to_yaw(pred_prob)
    return result[0].item() if result.shape[0] == 1 else result
