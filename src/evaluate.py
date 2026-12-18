# -*- coding: utf-8 -*-
"""
evaluate.py
-----------
在独立测试集上评估最佳模型：整体指标、各类别指标、Top-3 准确率、混淆矩阵、
正确/错误案例可视化以及 CPU 单张推理耗时。

用法：
    python src/evaluate.py --checkpoint models/best_model.pth --out-dir runs/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, top_k_accuracy_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SkinLesionDataset, build_eval_transform  # noqa: E402
from model import CLASS_CODES, CLASS_NAMES_CN, CLASS_NAMES_EN, load_checkpoint  # noqa: E402
from plot_utils import CLASS_COLORS, plt, set_chinese_font  # noqa: E402


def plot_confusion(cm, out_path):
    set_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)
    labels = [f"{c} {cn.split(' /')[0]}" for c, cn in zip(CLASS_CODES, CLASS_NAMES_CN)]
    for ax, data, title, fmt in [
        (axes[0], cm, "混淆矩阵（样本数）", "d"),
        (axes[1], cm / np.maximum(cm.sum(1, keepdims=True), 1), "混淆矩阵（行归一化召回率）", ".2f"),
    ]:
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=data.max())
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(CLASS_CODES, fontsize=8.5)
        ax.set_yticklabels(labels, fontsize=7.8)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(title, fontsize=10)
        thresh = data.max() * 0.55
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                txt = f"{int(v)}" if fmt == "d" else f"{v:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                        color="white" if v > thresh else "#222222")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("最佳模型在测试集上的混淆矩阵", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def plot_per_class(per_class, out_path):
    set_chinese_font()
    labels = [c for c, _ in per_class]
    p = [v["precision"] for _, v in per_class]
    r = [v["recall"] for _, v in per_class]
    f = [v["f1"] for _, v in per_class]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.4, 4.2), dpi=200)
    w = 0.26
    ax.bar(x - w, p, w, label="Precision", color="#4e79a7")
    ax.bar(x, r, w, label="Recall", color="#f28e2b")
    ax.bar(x + w, f, w, label="F1-score", color="#59a14f")
    for i in range(len(labels)):
        ax.text(x[i] + w, f[i] + 0.015, f"{f[i]:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{cn.split(' /')[0]}" for c, cn in zip(CLASS_CODES, CLASS_NAMES_CN)], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("指标值")
    ax.set_title("测试集各类别 Precision / Recall / F1")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cases(cases, out_path, data_dir, input_size, n_correct=5, n_wrong=3):
    """cases: list of dict(image_id, path, y_true, y_pred, conf, top3). 画正确/错误案例。"""
    set_chinese_font()
    chosen = cases["correct"][:n_correct] + cases["wrong"][:n_wrong]
    n = len(chosen)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows), dpi=180)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, c in zip(axes, chosen):
        img = Image.open(c["path"]).convert("RGB")
        ax.imshow(img)
        ok = c["y_true"] == c["y_pred"]
        color = "#1b7f3b" if ok else "#c0392b"
        t3 = "  ".join(f"{t['class']}:{t['score']:.2f}" for t in c["top3"])
        ax.set_title(
            f"{'√ 正确' if ok else '× 错误'}  {c['image_id']}\n"
            f"真实: {c['y_true']} ({c['y_true_cn'].split(' /')[0]})\n"
            f"预测: {c['y_pred']} ({c['y_pred_cn'].split(' /')[0]})  {c['conf']*100:.1f}%\n"
            f"Top3: {t3}",
            fontsize=7.2, color=color, loc="left",
        )
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(color)
            s.set_linewidth(1.6)
    fig.suptitle("测试集预测案例（左起 5 个正确案例，随后 3 个错误案例）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/best_model.pth")
    ap.add_argument("--data-dir", default="dataset")
    ap.add_argument("--out-dir", default="runs/eval")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--split", default="test")
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    net, meta, _ = load_checkpoint(args.checkpoint, map_location=device)
    net.to(device).eval()
    input_size = int(meta.get("input_size", 224))
    class_codes = meta.get("class_codes", CLASS_CODES)
    class_cn = meta.get("class_names_cn", CLASS_NAMES_CN)

    ds = SkinLesionDataset(args.data_dir, args.split, build_eval_transform(input_size))
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    ys, ps, probs, ids = [], [], [], []
    t_start = time.time()
    with torch.no_grad():
        for x, y, image_ids in loader:
            logits = net(x.to(device))
            pr = torch.softmax(logits, dim=1).cpu()
            probs.append(pr)
            ps.extend(pr.argmax(1).tolist())
            ys.extend(y.tolist())
            ids.extend(image_ids)
    probs = torch.cat(probs).numpy()
    ys = np.array(ys)
    ps = np.array(ps)
    eval_seconds = time.time() - t_start

    acc = float(accuracy_score(ys, ps))
    macro_p = float(precision_score(ys, ps, average="macro", zero_division=0))
    macro_r = float(recall_score(ys, ps, average="macro", zero_division=0))
    macro_f1 = float(f1_score(ys, ps, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(ys, ps, average="weighted", zero_division=0))
    top3 = float(top_k_accuracy_score(ys, probs, k=3, labels=list(range(len(class_codes)))))
    cm = confusion_matrix(ys, ps, labels=list(range(len(class_codes))))
    report = classification_report(ys, ps, target_names=class_codes, digits=4, zero_division=0, output_dict=True)
    per_class = [(c, {"precision": report[c]["precision"], "recall": report[c]["recall"],
                      "f1": report[c]["f1-score"], "support": int(report[c]["support"])}) for c in class_codes]

    # 单张 CPU 推理耗时（batch=1，预热 3 次，计时 30 次）
    latencies = []
    x1 = torch.randn(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        for _ in range(3):
            net(x1)
        for _ in range(30):
            t0 = time.perf_counter()
            net(x1)
            latencies.append((time.perf_counter() - t0) * 1000)
    lat = {"mean_ms": float(np.mean(latencies)), "median_ms": float(np.median(latencies)),
           "p95_ms": float(np.percentile(latencies, 95))}

    # 逐样本预测结果
    rows = []
    for i, image_id in enumerate(ids):
        top = np.argsort(-probs[i])[:3]
        rows.append({
            "image_id": image_id, "true": class_codes[ys[i]], "pred": class_codes[ps[i]],
            "confidence": round(float(probs[i][ps[i]]), 4), "correct": int(ys[i] == ps[i]),
            "top3": [{"class": class_codes[j], "score": round(float(probs[i][j]), 4)} for j in top],
        })
    with open(out_dir / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "true", "pred", "confidence", "correct", "prob_" + "_".join(class_codes)])
        for i, r in enumerate(rows):
            wr.writerow([r["image_id"], r["true"], r["pred"], r["confidence"], r["correct"]] + [round(float(v), 4) for v in probs[i]])

    # 正确/错误案例
    def make_case(idx):
        p = ds.samples[idx][0]
        r = rows[idx]
        return {"image_id": r["image_id"], "path": str(p), "y_true": r["true"], "y_pred": r["pred"],
                "y_true_cn": class_cn[class_codes.index(r["true"])], "y_pred_cn": class_cn[class_codes.index(r["pred"])],
                "conf": r["confidence"], "top3": r["top3"]}
    correct_idx = [i for i, r in enumerate(rows) if r["correct"] == 1]
    wrong_idx = [i for i, r in enumerate(rows) if r["correct"] == 0]
    cases = {"correct": [make_case(i) for i in correct_idx[:5]],
             "wrong": sorted([make_case(i) for i in wrong_idx], key=lambda c: -c["conf"])[:5]}

    metrics = {
        "checkpoint": args.checkpoint, "split": args.split, "n_samples": int(len(ys)),
        "accuracy": acc, "macro_precision": macro_p, "macro_recall": macro_r,
        "macro_f1": macro_f1, "weighted_f1": weighted_f1, "top3_accuracy": top3,
        "per_class": {c: v for c, v in per_class},
        "confusion_matrix": cm.tolist(), "class_order": class_codes,
        "latency_batch1": lat, "eval_seconds": round(eval_seconds, 2),
        "model_name": meta.get("model_name", ""), "arch": meta.get("arch", ""),
        "input_size": input_size, "params_total": meta.get("params_total", 0),
        "best_epoch": meta.get("epoch", ""), "run_name": meta.get("run_name", ""),
        "cases": cases,
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(ys, ps, target_names=class_codes, digits=4, zero_division=0))

    plot_confusion(cm, out_dir / "confusion_matrix.png")
    plot_per_class(per_class, out_dir / "per_class_metrics.png")
    plot_cases(cases, out_dir / "prediction_cases.png", args.data_dir, input_size)

    print(json.dumps({k: metrics[k] for k in ["n_samples", "accuracy", "macro_precision", "macro_recall",
                                               "macro_f1", "weighted_f1", "top3_accuracy", "latency_batch1"]},
                     ensure_ascii=False, indent=2))
    print("per-class:", json.dumps(metrics["per_class"], ensure_ascii=False, indent=2))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
