# -*- coding: utf-8 -*-
"""
model.py
--------
皮肤病变七分类模型定义。训练、评估、单张推理与 Flask 后端统一从此处构建模型，
保证结构与权重一致。

支持三种结构：
  - smallcnn            : 自定义轻量 CNN 基线（从零训练）
  - mobilenet_v3_small  : torchvision MobileNetV3-Small（ImageNet 预训练迁移）
  - resnet18            : torchvision ResNet18（ImageNet 预训练迁移，最终模型）
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

# 类别顺序固定，与 prepare_data.py 及模型输出下标一一对应
CLASS_CODES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES_CN = [
    "光化性角化病 / 鲍恩病",
    "基底细胞癌",
    "良性角化样病变",
    "皮肤纤维瘤",
    "黑色素瘤",
    "黑素细胞痣",
    "血管性病变",
]
CLASS_NAMES_EN = [
    "Actinic keratoses",
    "Basal cell carcinoma",
    "Benign keratosis-like lesions",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic nevi",
    "Vascular lesions",
]

# 训练 / 评估 / 推理共用的归一化参数（ImageNet 统计量，与预训练权重一致）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SmallCNN(nn.Module):
    """自定义轻量卷积网络基线：4 个卷积块 + 全局平均池化 + 全连接分类头。"""

    def __init__(self, num_classes: int = 7, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.classifier(x)


def build_model(arch: str, num_classes: int = 7, pretrained: bool = False, dropout: float = 0.3) -> nn.Module:
    """根据结构名称构建模型；pretrained=True 时加载 ImageNet 预训练权重。"""
    arch = arch.lower()
    if arch == "smallcnn":
        return SmallCNN(num_classes=num_classes, dropout=dropout)
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        return net
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        return net
    raise ValueError(f"Unsupported arch: {arch}")


def set_backbone_trainable(net: nn.Module, arch: str, trainable: bool) -> None:
    """冻结 / 解冻特征提取主干，仅保留分类头可训练（用于迁移学习 warm-up）。"""
    arch = arch.lower()
    for p in net.parameters():
        p.requires_grad = trainable
    if not trainable:
        if arch == "resnet18":
            for p in net.fc.parameters():
                p.requires_grad = True
        elif arch == "mobilenet_v3_small":
            for p in net.classifier.parameters():
                p.requires_grad = True
        elif arch == "smallcnn":
            for p in net.classifier.parameters():
                p.requires_grad = True


def count_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def total_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def model_display_name(arch: str) -> str:
    return {
        "smallcnn": "SkinCNN-Baseline",
        "resnet18": "SkinLesionResNet18",
        "mobilenet_v3_small": "SkinLesionMobileNetV3Small",
    }.get(arch.lower(), arch)


def save_checkpoint(path, net, meta: dict) -> None:
    """保存带结构元信息的 checkpoint，推理时无需额外配置文件即可重建模型。"""
    payload = dict(meta)
    payload["state_dict"] = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save(payload, path)


def load_checkpoint(path, map_location="cpu"):
    """加载 checkpoint，返回 (model, meta, state)。兼容纯 state_dict。"""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        state = ckpt["state_dict"]
    else:  # 兼容直接保存的 state_dict
        meta = {"arch": "resnet18", "num_classes": len(CLASS_CODES), "dropout": 0.3}
        state = ckpt
    net = build_model(meta.get("arch", "resnet18"), meta.get("num_classes", len(CLASS_CODES)),
                      pretrained=False, dropout=meta.get("dropout", 0.3))
    net.load_state_dict(state)
    net.eval()
    return net, meta, state
