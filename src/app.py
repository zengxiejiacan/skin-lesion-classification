# -*- coding: utf-8 -*-
"""
app.py
------
Flask 后端：加载 models/best_model.pth 常驻内存，提供健康检查、模型信息、
样例列表与实时图片推理接口，并托管 frontend/ 前端页面。

启动（项目根目录）：
    python src/app.py
    浏览器访问 http://127.0.0.1:5000
"""
from __future__ import annotations

import csv
import io
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
from dataset import build_eval_transform  # noqa: E402
from model import CLASS_CODES, CLASS_NAMES_CN, CLASS_NAMES_EN, load_checkpoint, total_parameters  # noqa: E402

FRONTEND_DIR = ROOT / "frontend"
SAMPLES_DIR = ROOT / "dataset" / "samples"
MODEL_PATH = (Path(sys.argv[sys.argv.index("--model") + 1]) if "--model" in sys.argv
              else ROOT / "models" / "best_model.pth").resolve()
try:
    MODEL_DISPLAY = str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/")
except ValueError:  # 模型文件位于项目目录之外时直接显示绝对路径
    MODEL_DISPLAY = str(MODEL_PATH).replace("\\", "/")
MAX_FILE_MB = 8
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_ADVICE = {
    "akiec": "光化性角化病属于癌前病变，常见于长期日晒部位。建议尽快到皮肤科就诊，由医生评估是否需要冷冻、外用药物或活检。",
    "bcc": "基底细胞癌是最常见的皮肤恶性肿瘤，生长缓慢但具有局部侵袭性。建议皮肤科就诊并规范治疗，避免自行处理。",
    "bkl": "良性角化样病变通常为良性，包括脂溢性角化、日光性黑子等。如皮损短期内增大、破溃或颜色明显变化，建议复查。",
    "df": "皮肤纤维瘤多为良性结节，常与轻微外伤有关，一般无需特殊处理。如形态或大小改变，建议皮肤科确认。",
    "mel": "黑色素瘤恶性程度高、可发生转移。若模型提示此类，建议尽快前往皮肤科或肿瘤专科就诊，结合皮肤镜与病理检查确诊。",
    "nv": "黑素细胞痣是最常见的良性色素痣。日常注意观察 ABCDE 变化（不对称、边界、颜色、直径、演变），异常时及时就医。",
    "vasc": "血管性病变多为良性，如樱桃状血管瘤、血管角化瘤等。影响外观或反复出血时可到皮肤科咨询治疗。",
}

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024
app.config["JSON_AS_ASCII"] = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("skin-app")

# ---------------- 启动时加载模型（加载失败直接退出） ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if not MODEL_PATH.exists():
    log.error("模型文件不存在：%s，请先训练或放置 best_model.pth", MODEL_PATH)
    sys.exit(1)
try:
    MODEL, META, _ = load_checkpoint(MODEL_PATH, map_location=DEVICE)
    MODEL.to(DEVICE).eval()
except Exception as e:  # 结构不匹配 / 文件损坏时拒绝启动
    log.error("模型加载失败：%s", e)
    sys.exit(1)

INPUT_SIZE = int(META.get("input_size", 224))
CLASS_CODES_M = META.get("class_codes", CLASS_CODES)
CLASS_CN_M = META.get("class_names_cn", CLASS_NAMES_CN)
CLASS_EN_M = META.get("class_names_en", CLASS_NAMES_EN)
TRANSFORM = build_eval_transform(INPUT_SIZE)
MODEL_NAME = META.get("model_name", "SkinLesionResNet18")
MODEL_VERSION = META.get("version", "v1.0")
START_TIME = time.time()
log.info("模型加载成功: %s (%s), input=%d, classes=%d, params=%s, device=%s",
         MODEL_NAME, MODEL_VERSION, INPUT_SIZE, len(CLASS_CODES_M), f"{total_parameters(MODEL):,}", DEVICE)


def _error(message, code):
    return jsonify({"success": False, "error": message}), code


@app.after_request
def add_headers(resp):
    resp.headers["Cache-Control"] = "no-store" if request.path.startswith(("/predict", "/health", "/model-info")) else resp.headers.get("Cache-Control", "no-cache")
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/samples/<path:filename>")
def samples(filename):
    return send_from_directory(SAMPLES_DIR, filename)


@app.route("/api/samples")
def api_samples():
    manifest = SAMPLES_DIR / "samples_manifest.csv"
    items = []
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["url"] = f"/samples/{row['filename']}"
                items.append(row)
    return jsonify({"success": True, "samples": items})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": True, "model_name": MODEL_NAME,
                    "model_version": MODEL_VERSION, "device": str(DEVICE),
                    "uptime_seconds": round(time.time() - START_TIME, 1),
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})


@app.route("/model-info")
def model_info():
    return jsonify({
        "success": True, "model_name": MODEL_NAME, "arch": META.get("arch", ""),
        "version": MODEL_VERSION, "input_size": INPUT_SIZE, "num_classes": len(CLASS_CODES_M),
        "params_total": int(META.get("params_total", total_parameters(MODEL))),
        "device": str(DEVICE), "dtype": "float32",
        "checkpoint": MODEL_DISPLAY,
        "run_name": META.get("run_name", ""), "best_epoch": META.get("epoch", ""),
        "trained_at": META.get("saved_at", ""), "val_metrics": META.get("val_metrics", {}),
        "mean": META.get("mean", [0.485, 0.456, 0.406]), "std": META.get("std", [0.229, 0.224, 0.225]),
        "max_file_mb": MAX_FILE_MB, "allowed_ext": sorted(ALLOWED_EXT),
        "classes": [{"code": c, "name_cn": cn, "name_en": en} for c, cn, en in zip(CLASS_CODES_M, CLASS_CN_M, CLASS_EN_M)],
        "disclaimer": "本系统仅用于课程学习与辅助参考，不能替代专业医生的诊断。",
    })


@app.route("/predict", methods=["POST"])
def predict():
    t_start = time.perf_counter()
    if "file" not in request.files:
        return _error("未收到图片文件，请选择一张图片后重试。", 400)
    f = request.files["file"]
    if not f or not f.filename:
        return _error("文件名为空，请重新选择图片。", 400)
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return _error(f"不支持的文件格式 {ext or '(无扩展名)'}，仅支持 JPG / JPEG / PNG / BMP / WEBP。", 400)
    data = f.read()
    if len(data) == 0:
        return _error("文件内容为空，请重新选择图片。", 400)
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            img = im.convert("RGB")
            w, h = img.size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return _error("图片文件已损坏或不是有效的图像，请更换图片。", 400)
    if min(w, h) < 32:
        return _error("图片分辨率过低（最短边需不小于 32 像素）。", 400)

    x = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    t_infer = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(MODEL(x), dim=1)[0].cpu().tolist()
    latency_ms = (time.perf_counter() - t_infer) * 1000
    total_ms = (time.perf_counter() - t_start) * 1000
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:3]
    top3 = [{"class": CLASS_CODES_M[i], "name_cn": CLASS_CN_M[i], "name_en": CLASS_EN_M[i],
             "score": round(probs[i], 4)} for i in order]
    best = order[0]
    confidence = probs[best]
    log.info("POST /predict -> %s %.3f %.1fms size=%dx%d", CLASS_CODES_M[best], confidence, latency_ms, w, h)
    return jsonify({
        "success": True,
        "prediction": CLASS_CODES_M[best],
        "name_cn": CLASS_CN_M[best],
        "name_en": CLASS_EN_M[best],
        "confidence": round(confidence, 4),
        "top3": top3,
        "latency_ms": round(latency_ms, 1),
        "total_ms": round(total_ms, 1),
        "low_confidence": bool(confidence < 0.50),
        "advice": CLASS_ADVICE.get(CLASS_CODES_M[best], "建议结合临床情况由专业医生判断。"),
        "disclaimer": "结果由本地 PyTorch 模型实时推理得到，仅供课程学习与辅助参考，不能替代医生诊断。",
        "model_name": MODEL_NAME, "model_version": MODEL_VERSION,
        "input_size": INPUT_SIZE, "image_size": [w, h],
    })


@app.errorhandler(RequestEntityTooLarge)
def handle_413(e):
    return _error(f"图片过大，单个文件不能超过 {MAX_FILE_MB} MB，请压缩后重试。", 413)


@app.errorhandler(404)
def handle_404(e):
    # 前端为单页静态页面，只有根路径回退到 index.html；其余未知路径统一返回 JSON 404
    if request.path == "/":
        return send_from_directory(FRONTEND_DIR, "index.html"), 200
    return _error("接口不存在。", 404)


@app.errorhandler(405)
def handle_405(e):
    return _error("请求方法不被允许。", 405)


@app.errorhandler(500)
def handle_500(e):
    log.exception("internal error")
    return _error("服务器内部错误，请稍后重试。", 500)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--model", default=None)
    args, _ = ap.parse_known_args()
    log.info("前端页面: http://%s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
