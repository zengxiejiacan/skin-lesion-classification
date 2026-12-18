# -*- coding: utf-8 -*-
"""
download_data.py
----------------
下载 HAM10000 原始图像与元数据（仅用于课程学习与复现）：
  - 图像：ModelScope 镜像数据集 isLinXu/ul-skin-cancer-ham10000（7 类目录形式）
    下载后目录：data_raw/ham10000_ms/<train|val>/<class folder>/*.jpg
  - 元数据：HAM10000_metadata.csv（用于 lesion_id 分组与 dx_type 等字段）
    下载后路径：data_raw/archive/HAM10000_metadata.csv

用法：
    python src/download_data.py --raw-dir data_raw
然后执行：
    python src/prepare_data.py --raw-dir data_raw --out-dir dataset --seed 42
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

import requests

MS_DATASET = "isLinXu/ul-skin-cancer-ham10000"
MS_API = "https://www.modelscope.cn/api/v1/datasets/{ds}/repo/tree"
MS_FILE = "https://www.modelscope.cn/api/v1/datasets/{ds}/repo"
CLASSES = ["actinic keratoses", "basal cell carcinoma", "benign keratosis-like lesions",
           "dermatofibroma", "melanoma", "melanocytic nevi", "vascular lesions"]
META_URLS = [
    "https://hf-mirror.com/datasets/aditya022/HAM10000_Dataset/resolve/main/archive/HAM10000_metadata.csv",
    "https://huggingface.co/datasets/aditya022/HAM10000_Dataset/resolve/main/archive/HAM10000_metadata.csv",
]


def list_dir(ds: str, root: str, retries: int = 4):
    out, page = [], 1
    while True:
        url = f"{MS_API.format(ds=ds)}?Revision=master&Root={requests.utils.quote(root)}&PageSize=500&PageNumber={page}"
        data = None
        for _ in range(retries):
            try:
                data = requests.get(url, timeout=40).json()["Data"]
                break
            except Exception:
                time.sleep(2)
        if data is None:
            raise RuntimeError(f"无法列出目录：{root}")
        files = data["Files"]
        out += files
        if len(files) < 500:
            break
        page += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data_raw")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    out = raw / "ham10000_ms"
    out.mkdir(parents=True, exist_ok=True)

    # 1) 元数据（可选，下载失败不影响图像下载，但会缺少 lesion_id 分组信息）
    meta = raw / "archive" / "HAM10000_metadata.csv"
    meta.parent.mkdir(parents=True, exist_ok=True)
    if not meta.exists():
        for u in META_URLS:
            try:
                r = requests.get(u, timeout=60)
                if r.status_code == 200 and len(r.content) > 1000:
                    meta.write_bytes(r.content)
                    print(f"[ok] metadata {len(r.content)} bytes from {u}")
                    break
            except Exception as e:
                print(f"[warn] metadata {u}: {e}")

    # 2) 列出全部图像
    items = []
    for split in ["train", "val"]:
        for c in CLASSES:
            fs = list_dir(MS_DATASET, f"images/{split}/{c}")
            blobs = [f for f in fs if f["Type"] == "blob"]
            print(f"[list] {split}/{c}: {len(blobs)}", flush=True)
            items += [(split, c, f["Path"], f["Size"]) for f in blobs]
    total_mb = sum(i[3] for i in items) / 1e6
    print(f"[info] total {len(items)} images, {total_mb:.1f} MB", flush=True)
    (raw / "download_index.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    # 3) 并发下载（已存在且大小一致的文件自动跳过，可断点续传）
    def dl(it):
        split, c, path, size = it
        dst = out / split / c / Path(path).name
        if dst.exists() and dst.stat().st_size == size:
            return 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{MS_FILE.format(ds=MS_DATASET)}?Revision=master&FilePath={requests.utils.quote(path)}"
        for att in range(5):
            try:
                r = requests.get(url, timeout=60)
                if r.status_code == 200 and len(r.content) == size:
                    dst.write_bytes(r.content)
                    return 1
                time.sleep(1 + att)
            except Exception:
                time.sleep(1 + att)
        print("[FAIL]", path, flush=True)
        return 0

    t0, ok = time.time(), 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(dl, items):
            ok += r
            if ok and ok % 1000 == 0:
                print(f"[progress] {ok}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    print(f"[done] {ok}/{len(items)} images in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
