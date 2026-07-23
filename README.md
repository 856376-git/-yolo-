# 钢材表面缺陷检测系统（YOLOv8）

基于 **YOLOv8** 的工业钢材表面缺陷目标检测系统，覆盖**数据标注 → 模型训练 → 推理服务化 → GUI 可视化**完整链路。针对热轧钢材表面的 6 类常见缺陷（裂纹 / 夹杂 / 斑块 / 麻点 / 压入氧化铁皮 / 划痕）进行检测，适用于产线在线质检、缺陷归因、报废判定等工业质检场景。

> 面向"算法 + 业务系统"复合岗位的项目作品。本仓库可直接跑通训练复现与 GUI 推断演示。

---

## 1. 项目背景

钢材在热轧、冷轧过程中表面会产生多种典型缺陷，直接影响下游产品的力学性能与外观质量。传统人工目视质检效率低、漏检率高、且依赖经验。本项目用深度学习目标检测替代人工初筛，把"一张图片进来 → 缺陷位置框出来 → 类别和置信度标出来"这条链路自动化，可作为工业 MES / 质检系统的视觉算法模块嵌入。

六类缺陷定义：

| 索引 | 英文标签 | 中文 | 说明 |
|------|----------|------|------|
| 0 | crazing | 裂纹 | 表面网状或纵向破裂 |
| 1 | inclusion | 夹杂 | 非金属压入物 |
| 2 | patches | 斑块 | 局部色差/氧化区域 |
| 3 | pitted_surface | 麻点 | 表面点状凹陷 |
| 4 | rolled_in_scale | 压入氧化铁皮 | 氧化皮被压入表面 |
| 5 | scratches | 划痕 | 机械划伤 |

---

## 2. 技术栈

| 方向 | 选型 |
|------|------|
| 检测框架 | Ultralytics YOLOv8（PyTorch 后端） |
| 训练 | YOLOv8n 预训练权重 + 自有钢材数据微调 |
| 数据标注 | LabelImg（YOLO 归一化格式 txt 标注） |
| 图像处理 | OpenCV（读写 / 画框 / 视频流）、PIL（中文标签绘制） |
| GUI | Tkinter（主检测界面 MainProgram.py）+ PyQt5（工具函数 detect_tools.py） |
| 推理 | 支持 图片 / 本地视频 / 摄像头实时流 三种输入源 |
| 依赖管理 | requirements.txt |

---

## 3. 目录结构

```
Steel-Surface-Defect-Detection-with-YOLO/
├── models/
│   └── best.pt                 # 训练得到的最佳权重（可直接用于推理）
├── runs/                       # 训练完整产物，可用于复现与对比
│   ├── args.yaml              # 训练超参（优化器/lr/数据增强等全量配置）
│   ├── results.csv            # 逐 epoch 训练日志
│   ├── results.png            # 损失/mAP 曲线图
│   ├── confusion_matrix.png  # 混淆矩阵
│   ├── PR_curve.png / F1_curve.png / P_curve.png / R_curve.png
│   ├── labels.jpg             # 数据集标注框分布
│   ├── train_batch*.jpg       # 训练 batch 可视化
│   ├── val_batch*_pred.jpg    # 验证集预测可视化
│   └── weights/best.pt, last.pt
├── datasets/
│   └── steel_defect.yaml      # 数据集配置（需改成自己路径后训练）
├── train.py                    # 训练入口
├── MainProgram.py              # GUI 主程序（图片/视频/摄像头）
├── CameraTest.py               # 摄像头实时推理最小脚本
├── imgTest.py                  # 用 FFmpeg 把检测图拼成演示视频
├── detect_tools.py             # 绘框/坐标转换/结果保存工具
├── Config.py                   # 类别映射与路径配置
├── requirements.txt
└── README.md
```

说明：`runs/` 内的 `events.out.tfevents.*` 是 TensorBoard 事件流，`save_dir: runs\train\exp6` 为真实训练目录，机器名 `LAPTOP-44UV19CS` 即训练设备，保留以证明训练可复现。

---

## 4. 数据集

数据集为本人使用 **LabelImg** 逐张标注的钢材表面缺陷图片，YOLO 归一化坐标格式（每张图对应一个同名 `.txt`，每行 `class cx cy w h`）。六类共标注约 1800 张，按 8:1:1 划分 train / valid / test。

> 本仓库不内置数据集图片本体（体积较大），仅提供 `datasets/steel_defect.yaml` 配置。训练前请自行组织数据目录如下，并把 yaml 中的 `path / train / val / test` 改为自己本机绝对路径：
>
> ```
> datasets/steel_defect/
> ├── train/images/    train/labels/
> ├── valid/images/    valid/labels/
> └── test/images/     test/labels/
> ```

标注采取的几条规则（面试可展开讲）：

1. 紧贴缺陷外缘画框，避免框入正常基体，降低背景噪声学习
2. 同一图上多个同类缺陷分别画框；不同类不重叠，重叠时按主缺陷归类
3. 疑似缺陷（< 20px 或人眼难判）一律不标，避免引入脏标签污染训练
4. 标完抽 10% 复查，对存疑的图回溯重标

---

## 5. 训练配置与结果

### 5.1 关键超参（完整见 `runs/args.yaml`）

| 参数 | 值 | 说明 |
|------|----|----|
| model | yolov8n.pt | 从预训练权重微调，收敛快、体积小 |
| epochs | 100 | 足够收敛且不显著过拟合 |
| batch | 8 | 显存与吞吐折中 |
| imgsz | 640 | YOLOv8 默认输入尺寸 |
| optimizer | SGD | lr0=0.01, momentum=0.937, weight_decay=5e-4 |
| iou | 0.7 | NMS 阈值 |
| close_mosaic | 10 | 最后 10 epoch 关 mosaic，稳收敛 |
| HSV/翻转 | hsv_h=0.015, hsv_s=0.7, fliplr=0.5 | 常规数据增强 |
| device | null（自动） | 训练机自动选 GPU/CPU |

### 5.2 训练结果（真实，见 `runs/results.csv`）

| 指标 | epoch 50 | epoch 80 | epoch 90（峰值） | epoch 100 |
|------|---------|---------|-----------------|-----------|
| mAP50 | 0.589 | 0.606 | **0.619** | 0.604 |
| mAP50-95 | 0.288 | 0.300 | **0.305** | 0.286 |
| Precision | 0.583 | 0.569 | 0.595 | 0.587 |
| Recall | 0.579 | 0.615 | **0.633** | 0.579 |

观察与判断（可在面试时展开）：

- 模型在 epoch 80~90 区间达到最优，100 epoch 末段 mAP 略有回落，说明接近过拟合临界，加 `close_mosaic=10` 起到稳收敛作用
- mAP50-95 明显低于 mAP50，说明框定位精度（IoU>0.5 的高阈值）还有提升空间，下一步可换 yolov8s/x 提高特征表达，或加更大输入尺寸（imgsz=1024）
- 关键类间混淆来自 `patches` 与 `rolled_in_scale`（色差型缺陷视觉特征接近），可通过对这两类增补样本、或引入注意力机制改善

---

## 6. GUI 推理

运行：

```bash
python MainProgram.py
```

功能：

- **图片检测**：选本地图片，左侧原始图、右侧带框检测结果
- **视频检测**：选本地视频，按视频原 FPS 同步播放并实时画框
- **摄像头检测**：`CameraTest.py` 自动探测可用摄像头 ID，实时推理
- **中文标签**：用 PIL + SimHei 字体在框上方画中文类别名 + 置信度
- **结果保存**：可保存检测结果图片（`detect_tools.py` 提供 csv 批量入库工具）

推理参数 `conf` 默认 0.25、`iou` 默认 0.45，可在 GUI 内调节。

---

## 7. 快速开始

### 7.1 环境

```bash
conda create -n steel python=3.9
conda activate steel
pip install -r requirements.txt
```

### 7.2 推理

```bash
# GUI（推荐）
python MainProgram.py
# 摄像头
python CameraTest.py
```

### 7.3 训练复现

1. 准备数据集（见第 4 节），把 `datasets/steel_defect.yaml` 里的路径改成自己的
2. 运行：

```bash
python train.py
# 训练结果会保存在 runs/train/exp/
```

3. 训练完用 `runs/train/exp/weights/best.pt` 替换 `models/best.pt` 即可在 GUI 中加载新模型

---

## 8. 可扩展方向

- 模型升级：yolov8n → yolov8s/x，配合更大 imgsz 提升 mAP50-95
- 推理加速：`model.export(format='onnx')` 导出 ONNX，配合 TensorRT / OpenVINO 部署（已在 train.py 预留导出代码）
- 服务化：将推理封装为 FastAPI `/detect` 接口，返回 JSON 检测结果，对接 MES 系统
- 流式：对长视频/产线 RTSP 流改用多帧缓冲 + 异步推理，避免阻塞

---

## 9. 关于

本项目为面向"算法 + 业务系统"复合岗位的算法实战作品，覆盖目标检测从标注到部署的完整工程化链路。代码与训练产物全部公开，欢迎交流。
