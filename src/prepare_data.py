# -*- coding: utf-8 -*-
"""
prepare_data.py
---------------
将下载的 HAM10000 原始图像（ModelScope 镜像，Ultralytics 分类目录格式）整理为
本项目使用的 train / val / test 三份独立数据集，并生成：
  - dataset/train|val|test/<class_code>/<image_id>.jpg
  - dataset/dataset_manifest.csv        （划分清单，含哈希、病灶编号、元数据）
  - dataset/samples/                    （每类 2 张测试集样例，共 14 张）
  - dataset/split_summary.json          （统计与清洗记录）
  - report/figures/class_distribution.png / sample_grid.png

划分原则：同一 lesion_id（同一病灶）的所有图像必须进入同一集合，避免数据泄漏；
再叠加 dHash 近重复检测，把视觉上几乎相同的图像并入同一组；按类别分层 70/15/15。

用法：
    python src/prepare_data.py --raw-dir data_raw --out-dir dataset --seed 42
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

# 类别顺序即模型输出下标顺序，全项目统一使用
CLASSES = [
    ("akiec", "Actinic keratoses", "光化性角化病 / 鲍恩病"),
    ("bcc", "Basal cell carcinoma", "基底细胞癌"),
    ("bkl", "Benign keratosis-like lesions", "良性角化样病变"),
    ("df", "Dermatofibroma", "皮肤纤维瘤"),
    ("mel", "Melanoma", "黑色素瘤"),
    ("nv", "Melanocytic nevi", "黑素细胞痣"),
    ("vasc", "Vascular lesions", "血管性病变"),
]
CODE2CN = {c: cn for c, _, cn in CLASSES}
CODE2EN = {c: en for c, en, _ in CLASSES}

FOLDER2CODE = {
    "actinic keratoses": "akiec",
    "basal cell carcinoma": "bcc",
    "benign keratosis-like lesions": "bkl",
    "dermatofibroma": "df",
    "melanoma": "mel",
    "melanocytic nevi": "nv",
    "vascular lesions": "vasc",
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(img: Image.Image, size: int = 8) -> int:
    """差异感知哈希（64 bit），用于近似重复图像检测。"""
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def parse_image_id(filename: str) -> str:
    # 原始文件名为 ds__ISIC_0024329__1aa350e9cc.jpg
    stem = Path(filename).stem
    parts = stem.split("__")
    if len(parts) >= 2 and parts[1].startswith("ISIC_"):
        return parts[1]
    return stem


def load_metadata(path: Path):
    meta = {}
    if not path.exists():
        return meta
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta[row["image_id"]] = row
    return meta


def stratified_group_split(records, seed=42, ratios=(0.70, 0.15, 0.15)):
    """按类别分层、按 group（lesion_id）整组划分，返回 {group_key: split}。"""
    rng = random.Random(seed)
    by_class = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_class[r["class_code"]][r["group_id"]].append(r)
    assign = {}
    for code, groups in by_class.items():
        keys = list(groups.keys())
        rng.shuffle(keys)
        # 大组优先分配，减少尾部误差
        keys.sort(key=lambda k: -len(groups[k]))
        total = sum(len(v) for v in groups.values())
        targets = [total * ratios[0], total * ratios[1], total * ratios[2]]
        counts = [0, 0, 0]
        for k in keys:
            n = len(groups[k])
            # 选择当前“缺口”最大的集合
            deficits = [targets[i] - counts[i] for i in range(3)]
            i = int(np.argmax(deficits))
            assign[(code, k)] = ["train", "val", "test"][i]
            counts[i] += n
    return assign


def plot_figures(out_dir: Path, summary: dict, samples: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]:
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=fp).get_name()]
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) 类别分布（按划分堆叠）
    codes = [c for c, _, _ in CLASSES]
    labels = [f"{c}\n({cn.split(' /')[0]})" for c, _, cn in CLASSES]
    tr = [summary["counts"][c]["train"] for c in codes]
    va = [summary["counts"][c]["val"] for c in codes]
    te = [summary["counts"][c]["test"] for c in codes]
    x = np.arange(len(codes))
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
    b1 = ax.bar(x, tr, width=0.62, label="训练集 (70%)", color="#2f6fb3")
    b2 = ax.bar(x, va, width=0.62, bottom=tr, label="验证集 (15%)", color="#f2a93b")
    b3 = ax.bar(x, te, width=0.62, bottom=np.array(tr) + np.array(va), label="测试集 (15%)", color="#3fa07a")
    for i, c in enumerate(codes):
        total = tr[i] + va[i] + te[i]
        ax.text(x[i], total + max(tr) * 0.015, f"{total}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("图像数量")
    ax.set_title("HAM10000 七类皮肤病变样本数量与训练/验证/测试划分")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(fig_dir / "class_distribution.png")
    plt.close(fig)

    # 2) 样例网格（每类 2 张，共 14 张）
    fig, axes = plt.subplots(2, 7, figsize=(15.5, 5.2), dpi=200)
    for idx, s in enumerate(samples):
        ax = axes[idx % 2][idx // 2]
        img = Image.open(s["path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{s['class_code']} {s['class_cn'].split(' /')[0]}\n{s['image_id']}", fontsize=7.2)
        ax.axis("off")
    fig.suptitle("测试集样例图像（每类 2 张，均未参与训练）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "sample_grid.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data_raw")
    ap.add_argument("--out-dir", default="dataset")
    ap.add_argument("--report-fig-dir", default="report/figures")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    src_img_dir = raw / "ham10000_ms"
    meta_path = raw / "archive" / "HAM10000_metadata.csv"
    meta = load_metadata(meta_path)
    print(f"[info] metadata rows: {len(meta)}")

    # 1) 扫描并校验
    records, seen_md5, cleaning = [], {}, defaultdict(int)
    for split_dir in ["train", "val"]:
        base = src_img_dir / split_dir
        if not base.exists():
            continue
        for cls_dir in sorted(base.iterdir()):
            if not cls_dir.is_dir():
                continue
            code = FOLDER2CODE.get(cls_dir.name.strip().lower())
            if code is None:
                print("[warn] unknown class folder:", cls_dir)
                continue
            for fp in sorted(cls_dir.glob("*.jpg")):
                cleaning["raw_files"] += 1
                try:
                    with Image.open(fp) as im:
                        im.verify()
                    with Image.open(fp) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        dh = dhash(im)
                except Exception:
                    cleaning["corrupted"] += 1
                    continue
                if min(w, h) < 100:
                    cleaning["too_small"] += 1
                    continue
                digest = md5_file(fp)
                if digest in seen_md5:
                    cleaning["exact_duplicate"] += 1
                    continue
                seen_md5[digest] = fp
                image_id = parse_image_id(fp.name)
                m = meta.get(image_id)
                if m is not None and m.get("dx") and m["dx"] != code:
                    cleaning["label_conflict_with_metadata"] += 1
                    continue
                if m is None:
                    cleaning["missing_metadata"] += 1
                lesion_id = m["lesion_id"] if m and m.get("lesion_id") else f"unknown_{image_id}"
                records.append({
                    "image_id": image_id,
                    "src_path": str(fp),
                    "class_code": code,
                    "class_name_en": CODE2EN[code],
                    "class_name_cn": CODE2CN[code],
                    "lesion_id": lesion_id,
                    "group_id": lesion_id,
                    "dx_type": (m or {}).get("dx_type", ""),
                    "age": (m or {}).get("age", ""),
                    "sex": (m or {}).get("sex", ""),
                    "localization": (m or {}).get("localization", ""),
                    "width": w, "height": h,
                    "file_size_bytes": fp.stat().st_size,
                    "md5": digest,
                    "dhash": format(dh, "016x"),
                    "_dhash_int": dh,
                })
    print(f"[info] valid images: {len(records)}, cleaning: {dict(cleaning)}")

    # 2) 近重复图像并入同一组（同类别内 dHash 汉明距离 <= 3）
    by_class = defaultdict(list)
    for r in records:
        by_class[r["class_code"]].append(r)
    near_dup_pairs = 0
    for code, rs in by_class.items():
        parent = {r["image_id"]: r["image_id"] for r in rs}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                if hamming(rs[i]["_dhash_int"], rs[j]["_dhash_int"]) <= 3:
                    a, b = find(rs[i]["image_id"]), find(rs[j]["image_id"])
                    if a != b:
                        parent[b] = a
                        near_dup_pairs += 1
        for r in rs:
            root = find(r["image_id"])
            if root != r["image_id"]:
                # 统一用组内字典序最小 lesion_id 作为组标识
                r["group_id"] = min(r["lesion_id"], root)
    cleaning["near_duplicate_pairs_merged"] = near_dup_pairs

    # 3) 分层整组划分
    assign = stratified_group_split(records, seed=args.seed)
    for r in records:
        r["split"] = assign[(r["class_code"], r["group_id"])]

    # 4) 写出目录与清单
    for sp in ["train", "val", "test"]:
        for code, _, _ in CLASSES:
            (out / sp / code).mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for r in sorted(records, key=lambda x: (["train", "val", "test"].index(x["split"]), x["class_code"], x["image_id"])):
        dst = out / r["split"] / r["class_code"] / f"{r['image_id']}.jpg"
        shutil.copyfile(r["src_path"], dst)
        manifest_rows.append({
            "image_id": r["image_id"], "filename": f"{r['split']}/{r['class_code']}/{r['image_id']}.jpg",
            "class_code": r["class_code"], "class_name_en": r["class_name_en"], "class_name_cn": r["class_name_cn"],
            "split": r["split"], "lesion_id": r["lesion_id"], "group_id": r["group_id"],
            "dx_type": r["dx_type"], "age": r["age"], "sex": r["sex"], "localization": r["localization"],
            "width": r["width"], "height": r["height"], "file_size_bytes": r["file_size_bytes"],
            "md5": r["md5"], "dhash": r["dhash"],
            "source_dataset": "HAM10000 (Tschandl et al., 2018; doi:10.7910/DVN/DBW86T)",
            "source_mirror": "ModelScope isLinXu/ul-skin-cancer-ham10000",
        })
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "dataset_manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        wr.writeheader()
        wr.writerows(manifest_rows)

    # 5) 统计
    counts = {c: {"train": 0, "val": 0, "test": 0} for c, _, _ in CLASSES}
    for r in manifest_rows:
        counts[r["class_code"]][r["split"]] += 1
    summary = {
        "dataset": "HAM10000",
        "classes": [{"code": c, "name_en": en, "name_cn": cn} for c, en, cn in CLASSES],
        "counts": counts,
        "totals": {
            "train": sum(v["train"] for v in counts.values()),
            "val": sum(v["val"] for v in counts.values()),
            "test": sum(v["test"] for v in counts.values()),
            "all": len(manifest_rows),
        },
        "lesions": len({r["group_id"] for r in manifest_rows}),
        "cleaning": dict(cleaning),
        "split_seed": args.seed,
        "split_ratio": "70% / 15% / 15%",
        "split_rule": "按 lesion_id 整组分层划分，同病灶图像不跨集合；同类别内 dHash 汉明距离<=3 的图像并入同组",
    }
    with open(out / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary["counts"], ensure_ascii=False))
    print("[info] totals:", summary["totals"], "lesions:", summary["lesions"])

    # 6) 样例图（每类 2 张测试集图像）
    sample_dir = out / "samples"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True)
    samples = []
    for code, _, cn in CLASSES:
        cand = [r for r in manifest_rows if r["split"] == "test" and r["class_code"] == code]
        cand.sort(key=lambda r: r["image_id"])
        for r in cand[:2]:
            dst = sample_dir / f"{code}__{r['image_id']}.jpg"
            shutil.copyfile(out / r["filename"], dst)
            samples.append({"path": dst, "class_code": code, "class_cn": cn, "image_id": r["image_id"],
                            "class_name_en": r["class_name_en"], "filename": dst.name})
    with open(out / "samples" / "samples_manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["filename", "class_code", "class_name_en", "class_name_cn", "image_id", "split"])
        wr.writeheader()
        for s in samples:
            wr.writerow({"filename": s["filename"], "class_code": s["class_code"], "class_name_en": s["class_name_en"],
                         "class_name_cn": s["class_cn"], "image_id": s["image_id"], "split": "test"})

    # 7) 图表
    fig_out = Path(args.report_fig_dir).parent if Path(args.report_fig_dir).name == "figures" else Path(args.report_fig_dir)
    plot_figures(fig_out, summary, samples)
    print("[done] manifest:", out / "dataset_manifest.csv", "samples:", len(samples))


if __name__ == "__main__":
    main()
