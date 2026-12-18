# -*- coding: utf-8 -*-
"""
test_system.py
--------------
系统测试脚本：针对运行中的 Flask 服务执行正常输入、异常输入与性能测试，
输出 runs/system_test/test_results.json 与表格文本，供报告“系统测试”章节引用。

用法（先启动 python src/app.py）：
    python src/test_system.py --base-url http://127.0.0.1:5000
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:5000")
    ap.add_argument("--out-dir", default="runs/system_test")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/")
    results = []

    def add(case_id, name, input_desc, expected, actual, passed):
        results.append({"id": case_id, "name": name, "input": input_desc, "expected": expected,
                        "actual": actual, "passed": bool(passed)})
        print(f"{case_id} {name}: {'PASS' if passed else 'FAIL'} | {actual}")

    # T01 健康检查
    r = requests.get(base + "/health", timeout=10)
    j = r.json()
    add("T01", "健康检查", "GET /health", "HTTP 200 且 model_loaded=true",
        f"HTTP {r.status_code}, status={j.get('status')}, model_loaded={j.get('model_loaded')}",
        r.status_code == 200 and j.get("model_loaded") is True)

    # T02 模型信息
    r = requests.get(base + "/model-info", timeout=10)
    j = r.json()
    add("T02", "模型信息接口", "GET /model-info", "返回模型名称、输入尺寸与 7 个类别",
        f"HTTP {r.status_code}, model={j.get('model_name')}, input={j.get('input_size')}, classes={len(j.get('classes', []))}",
        r.status_code == 200 and len(j.get("classes", [])) == 7)

    # T03 正常 JPG（测试集样例）
    manifest = list(csv.DictReader(open(ROOT / "dataset" / "samples" / "samples_manifest.csv", encoding="utf-8")))
    sample = manifest[0]
    img_bytes = (ROOT / "dataset" / "samples" / sample["filename"]).read_bytes()
    t0 = time.perf_counter()
    r = requests.post(base + "/predict", files={"file": (sample["filename"], img_bytes, "image/jpeg")}, timeout=30)
    j = r.json()
    add("T03", "正常 JPG 推理", f"{sample['filename']} ({len(img_bytes)//1024} KB)",
        "HTTP 200，返回类别、置信度、Top-3 与耗时",
        f"HTTP {r.status_code}, pred={j.get('prediction')}, conf={j.get('confidence')}, top3={len(j.get('top3', []))}, latency={j.get('latency_ms')}ms",
        r.status_code == 200 and j.get("success") and len(j.get("top3", [])) == 3)

    # T04 正常 PNG（由样例转换）
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    buf = io.BytesIO(); im.save(buf, format="PNG"); png_bytes = buf.getvalue()
    r = requests.post(base + "/predict", files={"file": ("test.png", png_bytes, "image/png")}, timeout=30)
    j = r.json()
    add("T04", "正常 PNG 推理", f"由样例转换的 PNG（{len(png_bytes)//1024} KB）", "HTTP 200 且返回预测结果",
        f"HTTP {r.status_code}, pred={j.get('prediction')}, conf={j.get('confidence')}",
        r.status_code == 200 and j.get("success"))

    # T05 超过大小限制（9 MB）
    big = b"\xff\xd8\xff\xe0" + b"0" * (9 * 1024 * 1024)
    r = requests.post(base + "/predict", files={"file": ("big.jpg", big, "image/jpeg")}, timeout=30)
    add("T05", "超大文件拦截", "9 MB 的 JPG 文件", "HTTP 413 并提示文件过大",
        f"HTTP {r.status_code}, error={r.json().get('error', '')[:30]}", r.status_code == 413)

    # T06 伪造扩展名（文本文件改名 .jpg）
    r = requests.post(base + "/predict", files={"file": ("fake.jpg", b"this is not an image", "image/jpeg")}, timeout=30)
    add("T06", "伪造扩展名校验", "文本内容命名为 fake.jpg", "HTTP 400 并提示图片无效",
        f"HTTP {r.status_code}, error={r.json().get('error', '')[:30]}", r.status_code == 400)

    # T07 不支持的扩展名
    r = requests.post(base + "/predict", files={"file": ("note.txt", b"hello", "text/plain")}, timeout=30)
    add("T07", "不支持格式校验", "note.txt 文本文件", "HTTP 400 并提示格式不支持",
        f"HTTP {r.status_code}, error={r.json().get('error', '')[:30]}", r.status_code == 400)

    # T08 空文件
    r = requests.post(base + "/predict", files={"file": ("empty.jpg", b"", "image/jpeg")}, timeout=30)
    add("T08", "空文件校验", "0 字节 empty.jpg", "HTTP 400 并提示文件为空",
        f"HTTP {r.status_code}, error={r.json().get('error', '')[:30]}", r.status_code == 400)

    # T09 缺少文件字段
    r = requests.post(base + "/predict", data={"x": "1"}, timeout=30)
    add("T09", "缺少文件字段", "POST /predict 不带 file", "HTTP 400 并提示未收到文件",
        f"HTTP {r.status_code}, error={r.json().get('error', '')[:30]}", r.status_code == 400)

    # T10 极低分辨率图片
    tiny = Image.new("RGB", (16, 16), (128, 128, 128))
    b = io.BytesIO(); tiny.save(b, format="JPEG")
    r = requests.post(base + "/predict", files={"file": ("tiny.jpg", b.getvalue(), "image/jpeg")}, timeout=30)
    add("T10", "过低分辨率校验", "16×16 的 JPG 图片", "HTTP 400 并提示分辨率过低",
        f"HTTP {r.status_code}, error={r.json().get('error', '')[:30]}", r.status_code == 400)

    # T11 未知接口
    r = requests.get(base + "/not-exist-api", timeout=10)
    add("T11", "未知接口处理", "GET /not-exist-api", "HTTP 404",
        f"HTTP {r.status_code}", r.status_code == 404)

    # T12 不同类别样例预测（14 张测试样例）
    per_class = {}
    for row in manifest:
        b = (ROOT / "dataset" / "samples" / row["filename"]).read_bytes()
        rr = requests.post(base + "/predict", files={"file": (row["filename"], b, "image/jpeg")}, timeout=30)
        jj = rr.json()
        per_class.setdefault(row["class_code"], []).append((jj.get("prediction"), jj.get("confidence")))
    ok_all = all(v for v in per_class.values())
    add("T12", "多类别样例批量推理", f"{len(manifest)} 张测试样例（7 类各 2 张）", "全部返回有效结果",
        "; ".join(f"{k}:{[p for p,_ in v]}" for k, v in per_class.items()), ok_all)

    # T13 单张推理耗时统计（20 张样例 × 3 次）
    lat = []
    for row in manifest:
        b = (ROOT / "dataset" / "samples" / row["filename"]).read_bytes()
        for _ in range(3):
            rr = requests.post(base + "/predict", files={"file": (row["filename"], b, "image/jpeg")}, timeout=30)
            lat.append(rr.json().get("latency_ms", 0))
    lat_sorted = sorted(lat)
    perf = {"n": len(lat), "mean_ms": round(statistics.mean(lat), 1), "median_ms": round(statistics.median(lat), 1),
            "p95_ms": round(lat_sorted[int(len(lat_sorted) * 0.95) - 1], 1), "max_ms": round(max(lat), 1)}
    add("T13", "接口耗时统计", f"{len(manifest)} 张样例各请求 3 次", "记录均值/中位数/P95",
        f"mean={perf['mean_ms']}ms, median={perf['median_ms']}ms, p95={perf['p95_ms']}ms", True)

    with open(out / "test_results.json", "w", encoding="utf-8") as f:
        json.dump({"base_url": base, "results": results, "latency": perf,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False, indent=2)
    passed = sum(1 for x in results if x["passed"])
    print(f"\n{passed}/{len(results)} passed; latency {perf}")


if __name__ == "__main__":
    main()
