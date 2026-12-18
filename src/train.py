# -*- coding: utf-8 -*-
"""
train.py
--------
皮肤病变七分类训练脚本：Dataset/DataLoader + torchvision.transforms + 迁移学习 +
TensorBoard 日志 + 最佳模型保存。

示例：
    python src/train.py --arch resnet18 --run-name resnet18_ft_lr3e-4_112 --epochs 8 \
        --input-size 112 --lr 3e-4 --batch-size 32 --class-weights --save-final
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import build_dataloader, class_weights_from_manifest, stratified_subset_indices  # noqa: E402
from model import (CLASS_CODES, CLASS_NAMES_CN, CLASS_NAMES_EN, IMAGENET_MEAN,  # noqa: E402
                   IMAGENET_STD, build_model, count_parameters, model_display_name,
                   save_checkpoint, set_backbone_trainable, total_parameters)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="皮肤病变图像分类训练")
    p.add_argument("--arch", default="resnet18", choices=["smallcnn", "resnet18", "mobilenet_v3_small"])
    p.add_argument("--run-name", default="exp")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--input-size", type=int, default=112)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd", "adam"])
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "none", "step"])
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--freeze-epochs", type=int, default=0, help="前 N 个 epoch 冻结主干只训练分类头")
    p.add_argument("--no-augment", action="store_true", help="关闭训练集数据增强（消融实验用）")
    p.add_argument("--class-weights", action="store_true", help="使用类别频率倒数加权交叉熵")
    p.add_argument("--balanced-sampler", action="store_true", help="使用 WeightedRandomSampler 平衡采样")
    p.add_argument("--no-pretrained", action="store_true", help="不加载 ImageNet 预训练权重")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4, help="PyTorch CPU 线程数")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--data-dir", default="dataset")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--save-final", action="store_true", help="把本次最佳权重同步保存为 models/best_model.pth")
    p.add_argument("--train-subset", type=int, default=0,
                   help="按类别分层抽取 N 张训练图像（0 表示使用全部训练集）；用于 CPU 算力受限时的对照实验")
    return p.parse_args()


@torch.no_grad()
def evaluate_epoch(net, loader, criterion, device):
    net.eval()
    losses, ys, ps = [], [], []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = net(x)
        loss = criterion(logits, y)
        losses.append(loss.item() * y.size(0))
        ys.extend(y.cpu().tolist())
        ps.extend(logits.argmax(1).cpu().tolist())
    n = len(ys)
    y_true = np.array(ys)
    y_pred = np.array(ps)
    return {
        "loss": sum(losses) / max(n, 1),
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "n": n,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    run_dir = Path(args.runs_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (Path(args.models_dir)).mkdir(parents=True, exist_ok=True)

    log_file = open(run_dir / "train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    train_ds, train_loader = build_dataloader(data_dir, "train", args.input_size, args.batch_size,
                                              args.num_workers, train_aug=not args.no_augment,
                                              balanced_sampler=args.balanced_sampler, seed=args.seed)
    val_ds, val_loader = build_dataloader(data_dir, "val", args.input_size, args.batch_size,
                                          args.num_workers, train_aug=False, seed=args.seed)
    if args.train_subset and args.train_subset < len(train_ds):
        idx = stratified_subset_indices(train_ds, args.train_subset, seed=args.seed)
        train_ds.samples = [train_ds.samples[i] for i in idx]
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            sampler=train_loader.sampler if args.balanced_sampler else None)
    log(f"run={args.run_name} device={device} train={len(train_ds)} val={len(val_ds)} arch={args.arch}")

    net = build_model(args.arch, num_classes=len(CLASS_CODES), pretrained=not args.no_pretrained,
                      dropout=args.dropout).to(device)
    if args.freeze_epochs > 0:
        set_backbone_trainable(net, args.arch, False)
        log(f"freeze backbone for first {args.freeze_epochs} epochs")

    weights = None
    if args.class_weights:
        w, counts = class_weights_from_manifest(data_dir, "train")
        weights = torch.tensor(w, dtype=torch.float32, device=device)
        log(f"class weights: {[round(x, 3) for x in w]} from counts {counts}")
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    def make_optimizer():
        params = [p for p in net.parameters() if p.requires_grad]
        if args.optimizer == "adamw":
            return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        if args.optimizer == "adam":
            return torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
        return torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)

    optimizer = make_optimizer()

    def make_scheduler(opt, epochs_left):
        if args.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_left), eta_min=args.lr * 0.01)
        if args.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs_left // 3), gamma=0.3)
        return None

    scheduler = make_scheduler(optimizer, args.epochs)

    config = {
        "run_name": args.run_name, "arch": args.arch, "model_name": model_display_name(args.arch),
        "pretrained": not args.no_pretrained, "epochs": args.epochs, "lr": args.lr,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size, "input_size": args.input_size,
        "optimizer": args.optimizer, "scheduler": args.scheduler, "label_smoothing": args.label_smoothing,
        "dropout": args.dropout, "freeze_epochs": args.freeze_epochs, "augment": not args.no_augment,
        "class_weights": args.class_weights, "balanced_sampler": args.balanced_sampler,
        "seed": args.seed, "device": str(device), "torch": torch.__version__,
        "train_samples": len(train_ds), "val_samples": len(val_ds),
        "params_total": total_parameters(net), "params_trainable": count_parameters(net),
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join(sys.argv),
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    writer = SummaryWriter(log_dir=str(run_dir))
    history = []
    best_f1, best_epoch, best_val_loss = -1.0, -1, float("inf")
    unfrozen = args.freeze_epochs <= 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if not unfrozen and epoch > args.freeze_epochs:
            set_backbone_trainable(net, args.arch, True)
            optimizer = make_optimizer()
            scheduler = make_scheduler(optimizer, args.epochs - epoch + 1)
            unfrozen = True
            log(f"epoch {epoch}: unfreeze backbone, rebuild optimizer/scheduler (remaining {args.epochs - epoch + 1} epochs)")

        net.train()
        running_loss, correct, total = 0.0, 0, 0
        ys, ps = [], []
        for step, (x, y, _) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            ys.extend(y.cpu().tolist())
            ps.extend(pred.cpu().tolist())
            if step % 50 == 0 or step == len(train_loader):
                log(f"  epoch {epoch} step {step}/{len(train_loader)} loss={running_loss / total:.4f} acc={correct / total:.4f}")
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        train_f1 = float(f1_score(np.array(ys), np.array(ps), average="macro", zero_division=0))

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        val = evaluate_epoch(net, val_loader, criterion, device)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val["loss"], epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val["acc"], epoch)
        writer.add_scalar("MacroF1/train", train_f1, epoch)
        writer.add_scalar("MacroF1/val", val["macro_f1"], epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)
        writer.flush()

        rec = {
            "epoch": epoch, "lr": current_lr, "train_loss": train_loss, "train_acc": train_acc,
            "train_macro_f1": train_f1, "val_loss": val["loss"], "val_acc": val["acc"],
            "val_macro_f1": val["macro_f1"], "val_macro_recall": val["macro_recall"],
            "seconds": round(time.time() - t0, 1),
        }
        history.append(rec)
        with open(run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        log(f"epoch {epoch}/{args.epochs} lr={current_lr:.6f} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"train_f1={train_f1:.4f} | val_loss={val['loss']:.4f} val_acc={val['acc']:.4f} val_f1={val['macro_f1']:.4f} "
            f"| {rec['seconds']}s")

        improved = (val["macro_f1"] > best_f1) or (abs(val["macro_f1"] - best_f1) < 1e-6 and val["loss"] < best_val_loss)
        if improved:
            best_f1, best_epoch, best_val_loss = val["macro_f1"], epoch, val["loss"]
            meta = {
                "arch": args.arch, "model_name": model_display_name(args.arch), "num_classes": len(CLASS_CODES),
                "input_size": args.input_size, "dropout": args.dropout,
                "class_codes": CLASS_CODES, "class_names_cn": CLASS_NAMES_CN, "class_names_en": CLASS_NAMES_EN,
                "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                "version": "v1.0", "run_name": args.run_name, "epoch": epoch,
                "val_metrics": {"loss": val["loss"], "accuracy": val["acc"], "macro_f1": val["macro_f1"],
                                "macro_recall": val["macro_recall"]},
                "train_config": {k: config[k] for k in ["epochs", "lr", "batch_size", "optimizer", "scheduler",
                                                         "label_smoothing", "weight_decay", "pretrained"]},
                "params_total": total_parameters(net),
                "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_checkpoint(run_dir / "best.pth", net, meta)
            if args.save_final:
                save_checkpoint(Path(args.models_dir) / "best_model.pth", net, meta)
                with open(Path(args.models_dir) / "model_config.json", "w", encoding="utf-8") as f:
                    json.dump({k: v for k, v in meta.items()}, f, ensure_ascii=False, indent=2)
            log(f"  -> new best (val macro-F1={best_f1:.4f}) saved to {run_dir / 'best.pth'}")

    save_checkpoint(run_dir / "last.pth", net, meta)
    # 超参数与最终指标写入 result.json / config.json；不调用 writer.add_hparams，
    # 避免在 runs/<实验名>/ 下生成额外的子目录，保持每个实验只有一个标量日志。
    writer.close()
    result = {"run_name": args.run_name, "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
              "best_val_loss": best_val_loss, "history": history, "config": config,
              "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"FINISHED run={args.run_name} best_epoch={best_epoch} best_val_macro_f1={best_f1:.4f}")
    log_file.close()


if __name__ == "__main__":
    main()
