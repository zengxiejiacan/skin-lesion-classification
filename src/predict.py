# -*- coding: utf-8 -*-
"""
predict.py
----------
单张图片推理脚本：加载 models/best_model.pth，输出预测类别、置信度、Top-K 与耗时。

用法：
    python src/predict.py --image dataset/samples/mel__ISIC_XXXX.jpg
    python src/predict.py --image test.jpg --topk 3 --json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import build_eval_transform  # noqa: E402
from model import CLASS_CODES, CLASS_NAMES_CN, CLASS_NAMES_EN, load_checkpoint  # noqa: E402


def predict_image(net, meta, image_path, device="cpu", topk=3):
    input_size = int(meta.get("input_size", 224))
    transform = build_eval_transform(input_size)
    with Image.open(image_path) as im:
        img = im.convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(net(x), dim=1)[0].cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000
    codes = meta.get("class_codes", CLASS_CODES)
    names_cn = meta.get("class_names_cn", CLASS_NAMES_CN)
    names_en = meta.get("class_names_en", CLASS_NAMES_EN)
    order = probs.argsort()[::-1][:topk]
    top = [{"class": codes[i], "name_cn": names_cn[i], "name_en": names_en[i],
            "score": float(probs[i])} for i in order]
    return {"prediction": top[0]["class"], "name_cn": top[0]["name_cn"], "name_en": top[0]["name_en"],
            "confidence": top[0]["score"], "topk": top, "latency_ms": round(latency_ms, 2),
            "model_name": meta.get("model_name", ""), "model_version": meta.get("version", "v1.0")}


def main():
    ap = argparse.ArgumentParser(description="皮肤病变单张图片推理")
    ap.add_argument("--image", required=True, help="待预测图片路径")
    ap.add_argument("--checkpoint", default="models/best_model.pth")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not Path(args.checkpoint).exists():
        print(f"[错误] 未找到模型文件：{args.checkpoint}", file=sys.stderr)
        sys.exit(1)
    net, meta, _ = load_checkpoint(args.checkpoint, map_location=device)
    net.to(device).eval()
    res = predict_image(net, meta, args.image, device, args.topk)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"模型: {res['model_name']} ({res['model_version']})  输入: {args.image}")
        print(f"预测类别: {res['prediction']}  {res['name_cn']} / {res['name_en']}")
        print(f"置信度: {res['confidence'] * 100:.2f}%   推理耗时: {res['latency_ms']:.1f} ms")
        print("Top-K:")
        for i, t in enumerate(res["topk"], 1):
            print(f"  {i}. {t['class']:<6} {t['name_cn']:<14} {t['score'] * 100:6.2f}%")


if __name__ == "__main__":
    main()
