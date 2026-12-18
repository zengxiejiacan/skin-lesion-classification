# -*- coding: utf-8 -*-
"""
dataset.py
----------
基于 Dataset / DataLoader 的真实数据读取与 torchvision.transforms 预处理。
训练、验证、测试共用 dataset/dataset_manifest.csv 中的划分，不依赖文件夹随机切分，
避免数据泄漏。
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from model import CLASS_CODES, IMAGENET_MEAN, IMAGENET_STD

CLASS2IDX = {c: i for i, c in enumerate(CLASS_CODES)}


class SkinLesionDataset(Dataset):
    """读取 manifest 中指定 split 的皮肤镜图像。"""

    def __init__(self, data_dir, split: str, transform=None, manifest_name: str = "dataset_manifest.csv"):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        manifest = self.data_dir / manifest_name
        if not manifest.exists():
            raise FileNotFoundError(
                f"未找到划分清单 {manifest}，请先运行 python src/prepare_data.py 生成数据集。"
            )
        self.samples = []
        with open(manifest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.samples.append((self.data_dir / row["filename"], CLASS2IDX[row["class_code"]], row["image_id"]))
        if not self.samples:
            raise RuntimeError(f"split={split} 中没有样本，请检查 {manifest}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, image_id = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label, image_id

    def class_counts(self):
        counts = [0] * len(CLASS_CODES)
        for _, y, _ in self.samples:
            counts[y] += 1
        return counts


def build_transforms(input_size: int, train: bool = True):
    """训练集：随机裁剪、翻转、旋转、颜色抖动；验证/测试：确定性缩放裁剪。
    网页推理使用 build_eval_transform，与验证/测试完全一致。"""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(input_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(round(input_size * 1.14))),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_eval_transform(input_size: int):
    return build_transforms(input_size, train=False)


def build_dataloader(data_dir, split, input_size, batch_size=32, num_workers=0,
                     train_aug=True, balanced_sampler=False, seed=42):
    transform = build_transforms(input_size, train=(split == "train" and train_aug))
    ds = SkinLesionDataset(data_dir, split, transform)
    sampler = None
    shuffle = split == "train"
    if split == "train" and balanced_sampler:
        counts = ds.class_counts()
        weights_per_class = [1.0 / max(c, 1) for c in counts]
        sample_weights = [weights_per_class[y] for _, y, _ in ds.samples]
        g = torch.Generator()
        g.manual_seed(seed)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(ds), replacement=True, generator=g)
        shuffle = False
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                        num_workers=num_workers, pin_memory=False, drop_last=False)
    return ds, loader


def stratified_subset_indices(ds: "SkinLesionDataset", n: int, seed: int = 42):
    """从训练集中按类别比例分层抽取 n 个样本下标（确定性，仅用于 CPU 算力受限时的对照实验）。
    验证集与测试集始终使用全部样本。"""
    import random
    if n <= 0 or n >= len(ds):
        return list(range(len(ds)))
    rng = random.Random(seed)
    by_class = {}
    for idx, (_, y, _) in enumerate(ds.samples):
        by_class.setdefault(y, []).append(idx)
    chosen = []
    total = len(ds)
    for y, idxs in sorted(by_class.items()):
        idxs = idxs[:]
        rng.shuffle(idxs)
        k = max(1, round(n * len(idxs) / total))
        chosen.extend(idxs[:k])
    rng.shuffle(chosen)
    return chosen[:n] if len(chosen) > n else chosen


def class_weights_from_manifest(data_dir, split="train"):
    """按类别频率平方根倒数计算交叉熵权重（平滑版类别平衡），缓解 nv 类样本过多造成的
    类别不平衡，同时避免极稀有类权重过大导致训练不稳定。"""
    ds = SkinLesionDataset(data_dir, split)
    counts = ds.class_counts()
    total = sum(counts)
    k = len(counts)
    w = [(total / max(c, 1)) ** 0.5 for c in counts]
    mean = sum(w) / k
    return [round(x / mean, 4) for x in w], counts
