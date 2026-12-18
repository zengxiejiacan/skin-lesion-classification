# 皮肤病变图像分类系统（Skin Lesion Classification）

基于 PyTorch 的皮肤镜图像七分类项目：在真实公开数据集 HAM10000 上完成数据清洗与防泄漏划分，训练并对比 4 组模型（自定义 CNN 基线、MobileNetV3-Small、ResNet18、消融实验），使用 TensorBoard 记录训练过程，最终通过 Flask + 原生 HTML/CSS/JavaScript 提供实时图片推理页面。

- 学号：202311055444
- 姓名：曾谢佳灿
- 专业班级：25大数据(本)
- 指导教师：胡建华
- 课程：深度学习案例

## 1. 项目链接

| 平台 | 地址 |
| --- | --- |
| GitHub（源码仓库） | 见 `source_repository.txt` 与本文件末尾「项目链接」小节 |

> 仓库包含完整提交历史，`main` 分支为最终提交版本。

## 2. 项目结构

```
skin-lesion-classification/
├─ README.md                     # 本文件
├─ requirements.txt              # 依赖清单
├─ source_repository.txt         # 开源平台源码链接
├─ src/
│  ├─ prepare_data.py            # 数据清洗、去重、按病灶分组分层划分、生成样例与统计图
│  ├─ dataset.py                 # Dataset/DataLoader 与训练/评估预处理
│  ├─ model.py                   # SmallCNN / MobileNetV3-Small / ResNet18 定义与 checkpoint 读写
│  ├─ train.py                   # 训练脚本（TensorBoard、最佳模型保存、可复现）
│  ├─ evaluate.py                # 测试集评估：指标、混淆矩阵、正确/错误案例
│  ├─ predict.py                 # 单张图片推理脚本
│  ├─ app.py                     # Flask 后端与前端静态资源托管
│  ├─ plot_utils.py              # 中文字体与配色工具
│  └─ test_system.py             # 系统功能/异常/性能自测脚本
├─ frontend/
│  ├─ index.html                 # 前端页面
│  ├─ style.css                  # 页面样式
│  └─ script.js                  # 上传校验、调用 /predict、渲染结果
├─ dataset/
│  ├─ dataset_manifest.csv       # 10006 张图像的划分清单（类别、split、lesion_id、md5、dhash）
│  ├─ split_summary.json         # 划分统计
│  └─ samples/                   # 14 张样例图（每类 2 张，取自测试集）与 samples_manifest.csv
├─ runs/                         # TensorBoard 日志（4 组独立实验）
├─ models/
│  ├─ best_model.pth             # 最佳模型权重（含结构元信息）
│  └─ model_config.json          # 类别顺序、输入尺寸、归一化参数等
├─ 项目报告/
│  ├─ 项目设计报告.docx          # Word 版项目设计报告
│  ├─ 图表/                      # 报告插图（流程图、类别分布、网络结构、训练曲线、混淆矩阵等）
│  └─ 截图/                      # 运行截图（TensorBoard、前端推理页面）
├─ video/
│  ├─ 25大数据(本)_皮肤病变图像分类_演示.mp4   # 演示视频（5 分 46 秒，1080p，含配音字幕）
│  └─ 演示视频链接.txt            # 视频说明与可选网盘链接
└─ checksums.txt                 # 关键文件 SHA-256
```

> 说明：为方便中文批阅，报告相关目录统一使用中文命名——`项目报告/` 对应项目要求示例结构中的 `report/`，`项目设计报告.docx` 即 `report/项目设计报告.docx`；其余目录（`src/`、`frontend/`、`dataset/`、`runs/`、`models/`、`video/`）与要求完全一致。

## 3. 环境安装

开发与验证环境（Windows 11，CPU 训练，无 GPU）：

| 组件 | 版本 |
| --- | --- |
| Python | 3.11.0 |
| PyTorch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| Flask | 3.1.3 |
| TensorBoard | 2.22.0 |
| NumPy / Pandas | 2.4.6 / 3.1.1 |
| Pillow | 13.0.0 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |

```bash
# 建议使用独立虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> 若需 GPU 训练，请按本机 CUDA 版本安装对应的 PyTorch（https://pytorch.org/get-started/locally/），代码会自动检测并使用 CUDA。

## 4. 数据集获取与整理

本项目使用公开数据集 **HAM10000**（Human Against Machine with 10000 training images，Tschandl et al., 2018，DOI: 10.7910/DVN/DBW86T），共 10015 条记录，其中 10006 张图像可获取。原始数据未随仓库提交（体积约 3 GB），`dataset/dataset_manifest.csv` 已给出全部 10006 张图像的划分清单。

```bash
# 1) 下载原始数据（图像来自 ModelScope 镜像 isLinXu/ul-skin-cancer-ham10000，元数据来自 HuggingFace 镜像）
python src/download_data.py --raw-dir data_raw
# 2) 清洗、去重、划分并生成 manifest / 样例 / 统计图
python src/prepare_data.py --raw-dir data_raw --out-dir dataset --seed 42
```

原始数据目录结构：`data_raw/ham10000_ms/{train,val}/<类别全称>/*.jpg`、`data_raw/archive/HAM10000_metadata.csv`。
若自行从 Kaggle/ISIC 下载 HAM10000，请整理为上述目录结构后直接执行第 2 步。

`prepare_data.py` 会完成：格式检查与损坏文件剔除 → MD5 完全去重 → dHash 近重复合并（汉明距离 ≤ 3 归入同组）→ 以 `lesion_id` 为单位分组、按类别分层划分 70% / 15% / 15% → 写出 `dataset_manifest.csv`、`split_summary.json`、14 张样例图与类别分布图。**同一病灶的多张图像不会跨训练/验证/测试集**，避免数据泄漏。

| 类别 | 中文名 | 训练 | 验证 | 测试 | 合计 |
| --- | --- | ---: | ---: | ---: | ---: |
| akiec | 光化性角化病 / 鲍恩病 | 229 | 49 | 49 | 327 |
| bcc | 基底细胞癌 | 360 | 77 | 77 | 514 |
| bkl | 良性角化样病变 | 769 | 165 | 165 | 1099 |
| df | 皮肤纤维瘤 | 78 | 17 | 16 | 111 |
| mel | 黑色素瘤 | 779 | 167 | 167 | 1113 |
| nv | 黑素细胞痣 | 4691 | 1005 | 1005 | 6701 |
| vasc | 血管性病变 | 99 | 21 | 21 | 141 |
| 合计 | | 7005 | 1501 | 1500 | 10006 |

## 5. 模型训练

所有实验共用同一数据划分、同一测试集，随机种子固定为 42。受 CPU 算力限制，训练时使用**按类别分层抽取的 3500 张训练子集**（`--train-subset 3500`），验证集与测试集始终使用全部样本。

```bash
# E1 自定义轻量 CNN 基线（从零训练，96×96，8 Epoch）
python src/train.py --arch smallcnn --run-name smallcnn_baseline_96 --epochs 8 \
  --input-size 96 --batch-size 32 --lr 1e-3 --optimizer adamw --weight-decay 1e-4 \
  --class-weights --train-subset 3500 --threads 2

# E2 MobileNetV3-Small 迁移学习（ImageNet 预训练，第 1 个 Epoch 冻结主干，112×112，6 Epoch）
python src/train.py --arch mobilenet_v3_small --run-name mobilenetv3s_freeze1_112 --epochs 6 \
  --input-size 112 --batch-size 32 --lr 3e-4 --optimizer adamw --weight-decay 1e-4 \
  --class-weights --freeze-epochs 1 --train-subset 3500 --threads 2

# E3 ResNet18 迁移学习（ImageNet 预训练，第 1 个 Epoch 冻结主干，112×112，6 Epoch，最佳模型同步保存）
python src/train.py --arch resnet18 --run-name resnet18_freeze1_112 --epochs 6 \
  --input-size 112 --batch-size 32 --lr 3e-4 --optimizer adamw --weight-decay 1e-4 \
  --class-weights --freeze-epochs 1 --train-subset 3500 --threads 4 --save-final

# E4 消融实验：MobileNetV3-Small，关闭数据增强与类别加权（其余同 E2）
python src/train.py --arch mobilenet_v3_small --run-name mobilenetv3s_noaug_noweight_112 --epochs 6 \
  --input-size 112 --batch-size 32 --lr 3e-4 --optimizer adamw --weight-decay 1e-4 \
  --freeze-epochs 1 --no-augment --train-subset 3500 --threads 4
```

每次训练会在 `runs/<run-name>/` 下生成 `events.out.tfevents.*`、`train.log`、`config.json`、`history.json`、`best.pth`、`last.pth`、`result.json`。最佳权重按验证集 Macro-F1 选择。

> 为控制仓库与压缩包体积，归档中只保留各实验的 TensorBoard 日志、`config.json`、`history.json`、`result.json`、`train.log` 以及评估输出，未包含 `runs/*/best.pth` 与 `runs/*/last.pth`（重新训练会自动生成）；最终模型权重见 `models/best_model.pth`。重新训练会覆盖 `runs/` 中同名实验日志，如只需复现建议先备份原始 `runs/`。

## 6. 模型评估

```bash
python src/evaluate.py --checkpoint models/best_model.pth --out-dir runs/eval
```

输出 `runs/eval/`：`test_metrics.json`（整体/各类指标、混淆矩阵、耗时）、`classification_report.txt`、`test_predictions.csv`、`confusion_matrix.png`、`per_class_metrics.png`、`prediction_cases.png`。

## 7. 单张图片推理

```bash
python src/predict.py --image dataset/samples/mel__ISIC_0024313.jpg
python src/predict.py --image my_photo.jpg --topk 3 --json
```

## 8. TensorBoard

```bash
tensorboard --logdir runs --port 6006
# 浏览器访问 http://localhost:6006
```

`runs/` 下 4 组实验日志：

| 日志目录 | 对应实验 | 主要变量 |
| --- | --- | --- |
| `smallcnn_baseline_96` | E1 自定义 CNN 基线 | 从零训练、96×96、lr=1e-3 |
| `mobilenetv3s_freeze1_112` | E2 MobileNetV3-Small | 迁移学习、冻结 1 Epoch、112×112 |
| `resnet18_freeze1_112` | E3 ResNet18（最终模型） | 迁移学习、冻结 1 Epoch、112×112 |
| `mobilenetv3s_noaug_noweight_112` | E4 消融实验 | 无数据增强、无类别加权 |

## 9. 前端与后端启动

```bash
# 在项目根目录执行（默认加载 models/best_model.pth，监听 127.0.0.1:5000）
python src/app.py
# 可选参数：python src/app.py --host 0.0.0.0 --port 5000 --model models/best_model.pth
```

浏览器打开 http://127.0.0.1:5000 。接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 前端页面 |
| POST | `/predict` | 上传字段 `file`，返回类别、置信度、Top-3、耗时 |
| GET | `/health` | 服务与模型状态 |
| GET | `/model-info` | 模型名称、版本、输入尺寸、类别、参数量 |
| GET | `/api/samples` | 样例图片列表 |
| GET | `/samples/<file>` | 样例图片 |

系统自测（需先启动 app.py）：

```bash
python src/test_system.py --base-url http://127.0.0.1:5000
```

## 10. 模型文件说明

| 文件 | 说明 |
| --- | --- |
| `models/best_model.pth` | 最佳模型 checkpoint：`state_dict` + 结构元信息（`arch`、`input_size`、`class_codes`、`mean/std`、`epoch`、`val_metrics`、`params_total` 等） |
| `models/model_config.json` | 与 checkpoint 一致的元信息副本，便于查看 |
| `src/model.py` | `load_checkpoint()` 统一加载入口，训练/评估/推理/后端共用同一份结构定义 |

加载方式：

```python
from src.model import load_checkpoint
net, meta, state = load_checkpoint("models/best_model.pth", map_location="cpu")
# net 已处于 eval 模式；输入尺寸 meta["input_size"]，类别顺序 meta["class_codes"]
```

## 11. 实验结果

4 组实验均在同一测试集（1500 张，按 `lesion_id` 与训练/验证集完全隔离）上评估，结果取自 `runs/eval_*/test_metrics.json`：

| 实验 | 模型与设置 | Accuracy | Macro-F1 | Weighted F1 | Top-3 Accuracy | 最佳 Epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E1 | SmallCNN 基线（从零训练，96×96，8 Epoch） | 76.20% | 0.4281 | 0.7436 | 94.00% | 8 |
| E2 | MobileNetV3-Small（ImageNet 预训练，冻结 1 Epoch，112×112） | 79.33% | 0.5517 | 0.7792 | 95.67% | 6 |
| E3 | **ResNet18（ImageNet 预训练，冻结 1 Epoch，112×112）→ 最终模型** | **81.20%** | **0.6042** | **0.8025** | **95.73%** | 6 |
| E4 | 消融：MobileNetV3-Small 关闭数据增强与类别加权 | 77.53% | 0.4850 | 0.7489 | 94.40% | 6 |

最终模型（E3，`models/best_model.pth`，参数量 11,180,103，第 6 个 Epoch 验证集 Macro-F1 0.6455 为最佳）在测试集上的分类别指标：

| 类别 | 中文名 | Precision | Recall | F1 | 测试样本数 |
| --- | --- | ---: | ---: | ---: | ---: |
| akiec | 光化性角化病 / 鲍恩病 | 33.0% | 61.2% | 42.9% | 49 |
| bcc | 基底细胞癌 | 68.3% | 53.2% | 59.9% | 77 |
| bkl | 良性角化样病变 | 69.3% | 37.0% | 48.2% | 165 |
| df | 皮肤纤维瘤 | 34.8% | 50.0% | 41.0% | 16 |
| mel | 黑色素瘤 | 67.4% | 52.1% | 58.8% | 167 |
| nv | 黑素细胞痣 | 89.6% | 96.9% | 93.1% | 1005 |
| vasc | 血管性病变 | 77.3% | 81.0% | 79.1% | 21 |

- 推理耗时：`evaluate.py` 测得 batch=1 单图前向均值 37.1 ms / 中位数 32.4 ms / P95 47.5 ms（四核 CPU）；`test_system.py` 测得 `/predict` 接口端到端（含网络与预处理）均值 52.2 ms / P95 70.0 ms。
- 系统自测：`src/test_system.py` 13 项功能、异常与性能测试全部通过（`runs/system_test/test_results.json`）。
- 混淆矩阵、每类指标图、正确/错误案例图见 `runs/eval_resnet/` 与 `项目报告/图表/`；完整分析见 `项目报告/项目设计报告.docx` 第 7、8 章。

## 12. 已知问题

1. **CPU 训练耗时较长**：ResNet18 在 112×112 下 4 线程约 5 分钟/Epoch（3500 张子集），完整 7005 张训练集约需 10 分钟/Epoch；有 GPU 时可直接去掉 `--train-subset` 并在命令中调整 `--threads`。
2. **类别极不平衡**：nv 类占 67%，仅用准确率会高估模型；本项目以 Macro-F1 作为选模指标，并在损失函数中使用类别频率平方根倒数加权。`df`、`vasc`、`akiec` 样本少，F1 相对较低。
3. **图像分辨率限制**：112×112 输入低于 HAM10000 原始 600×450，细粒度纹理信息有损失；提高输入尺寸可提升精度但显著增加 CPU 训练时间。
4. **演示视频**：`video/` 目录下如为网盘链接，需保证评阅期间长期有效；建议同时保留 MP4 文件。
5. **首次运行 TensorBoard** 若提示端口占用，可改用 `--port 6007`。

## 项目链接

- GitHub：<https://github.com/zengxiejiacan/skin-lesion-classification>（公开仓库，`main` 分支为最终提交版本，另见 `source_repository.txt`）
