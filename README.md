# 基于深度学习的医学影像目标检测系统

## 项目概述

本项目面向胸部 X 光医学影像多目标检测场景，构建了一套基于改进 YOLO 系列模型的医学影像智能辅助诊断系统 MedCheXDet。系统覆盖从数据准备、模型训练、结果评估到 Web 展示与报告生成的完整流程，可用于 14 类常见胸部病变的检测与分析。

## 你可以快速完成的事情

- 训练双 GPU 训练任务并复用现有配置
- 启动前端 `Streamlit` 页面查看推理与分析结果
- 启动后端推理/辅助服务，支撑前端页面交互
- 查看训练记录、实验输出和可复用的配置文件

## 核心特性

- **改进 YOLO 检测算法**：集成 SimAM 注意力、可变形卷积、精炼检测头等改进
- **医学专用数据增强**：ROI 裁剪、CLAHE 增强、亮度/对比度调整等
- **方向加权损失函数**：结合胸部 X 光影像解剖学先验，提升重点区域学习能力
- **VLM 深度推理**：结合视觉语言模型生成专业医学分析报告
- **Web 可视化界面**：基于 Streamlit 的交互式页面，适合演示和推理

## 目录结构

```
E:\biyesheji\
├── datasets/                           # 原始数据集
│   └── yolo_detection_dataset_v1/      # YOLO格式数据集
├── ultralytics/                        # Ultralytics YOLO框架
├── runs/                               # 训练结果
│   └── detect/                         # 检测模型训练结果
├── configs/                            # 配置文件
│   └── train_lines/                    # 训练配置
├── app_streamlit.py                    # Streamlit可视化应用
├── train_yolo_detection_v1.py         # YOLO训练脚本
├── vlm_reasoning.py                   # VLM推理模块
├── medical_yolo_modules.py             # 医学专用模块
├── test_medical_modules.py              # 模块测试脚本
├── test_vlm_analysis.py               # VLM分析测试
├── pneumonia_expert_system.py           # 肺炎专家系统
├── image_recognition_server.py         # 图像识别服务
├── 基于深度学习的医学影像目标检测算法研究与实现_毕业论文.md  # 毕业论文
└── README.md                          # 项目说明文档
```

## 环境配置

### 硬件要求

- **GPU**: NVIDIA RTX 3080及以上 (20GB显存)
- **CPU**: Intel i9或同等性能处理器
- **内存**: 32GB RAM
- **存储**: 50GB以上可用空间

### 软件依赖

```bash
# 核心框架
pip install torch torchvision ultralytics

# 数据处理
pip install numpy opencv-python pandas Pillow

# 可视化界面
pip install streamlit

# 医学影像增强
pip install albumentations

# VLM模型
pip install transformers accelerate safetensors
```

## 快速开始

### 1. 启动前端页面

```powershell
$env:STREAMLIT_CONFIG_DIR='E:\biyesheji\.streamlit'
$env:PYTHONPATH='E:\biyesheji\ultralytics'
& "E:\biyesheji\venv\Scripts\python.exe" -m streamlit run "E:\biyesheji\app_streamlit.py" --server.port 8518 --server.headless true
```

### 2. 启动后端推理服务

```powershell
& "E:\biyesheji\venv\Scripts\python.exe" "E:\biyesheji\image_recognition_server.py"
```

### 3. 双 GPU 训练启动命令

#### GPU0 训练

```powershell
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='0'
$env:PYTHONPATH='E:\biyesheji\ultralytics'
& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_yolo_detection_v1.py" --config-yaml "E:\biyesheji\configs\train_lines\gpu0_20260421_best_640_optimized.yaml"
```

#### GPU1 训练

```powershell
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='1'
$env:PYTHONPATH='E:\biyesheji\ultralytics'
& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_yolo_detection_v1.py" --config-yaml "E:\biyesheji\configs\train_lines\gpu1_20260419_091000.yaml"
```

### 4. VLM 分析测试

```powershell
& "E:\biyesheji\venv\Scripts\python.exe" "E:\biyesheji\test_vlm_analysis.py"
```

## 算法改进

### 3.1 SimAM注意力机制

SimAM是一种无额外参数的注意力模块，能够在不增加模型复杂度的情况下提升特征表达：

```python
from medical_yolo_modules import SimAM

simam = SimAM()
output = simam(x)  # x: (B, C, H, W)
```

### 3.2 可变形卷积

可变形卷积能够自适应调整采样位置，更好拟合病变的不规则形状：

```python
from medical_yolo_modules import DeformableConv2d

dcn = DeformableConv2d(in_channels=64, out_channels=64)
output = dcn(x)
```

### 3.3 MedicalC3k2DCN模块

集成SimAM的可变形卷积模块，是骨干网络的核心组件：

```python
from medical_yolo_modules import MedicalC3k2DCN

medical_module = MedicalC3k2DCN(c1=64, c2=64)
output = medical_module(x)
```

### 3.4 方向加权CIoU损失

基于胸部X线影像解剖学先验，对上中肺野目标赋予更高权重：

```python
from medical_yolo_modules import DirectionalCIoULoss

ciou_loss = DirectionalCIoULoss(weight_direction=1.12)
loss = ciou_loss(pred, target)
```

### 3.5 Focal Loss

处理医学影像中难易样本不平衡问题：

```python
from medical_yolo_modules import FocalLoss

focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
loss = focal_loss(pred, target)
```

## 配置文件说明

### 训练配置示例 (yolo11s\_medical\_enhanced\_20260421.yaml)

```yaml
# 基础配置
model: yolov11s.pt
batch: 16
epochs: 120
imgsz: 896

# 医学专用配置
BIYESHEJI_MEDICAL_ENHANCE: true
BIYESHEJI_ROI_CROP: true
BIYESHEJI_CLAHE_P: 0.1

# 学习率配置
lr0: 0.001
lrf: 0.1

# 损失函数配置
focal_gamma: 2.0
iou_type: ciou
```

## 数据集格式

### YOLO格式要求

```
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 标注格式

每行一个目标：`class_id x_center y_center width height`

支持的14类病变：

1. 主动脉增宽 (Aortic Enlargement)
2. 肺不张 (Atelectasis)
3. 钙化 (Calcification)
4. 心脏增大 (Cardiomegaly)
5. 实变 (Consolidation)
6. 间质性肺病 (Interstitial Lung Disease)
7. 浸润 (Infiltration)
8. 肺不透明度 (Lung Opacity)
9. 结节/肿块 (Nodule/Mass)
10. 其他病变 (Other Lesion)
11. 胸腔积液 (Pleural Effusion)
12. 胸膜增厚 (Pleural Thickening)
13. 肺炎 (Pneumonia)
14. 气胸 (Pneumothorax)

## 实验结果

### 性能对比

| 模型 | mAP50-95(%) | mAP50(%) | 召回率(%) | 精确率(%) |
| ---- | ---- | ---- | ---- | ---- |
| 基线 YOLOv11 | 13.8 | 32.5 | 45.2 | 51.3 |
| 完整模型 | **17.6** | **41.2** | **54.3** | **59.8** |

### 消融实验

| 改进模块 | mAP50-95 提升(%) |
| ---- | ---- |
| SimAM 注意力 | +1.4 |
| 可变形卷积 | +0.9 |
| 精炼检测头 | +1.7 |
| 方向加权 CIoU | +1.1 |
| 医学数据增强 | +0.7 |

## 冲高建议

如果目标是继续把指标冲上去，建议优先按下面顺序做：

1. **先稳再冲**：保留最强训练配置，减少过强增强，避免后期 precision 被拉低。
2. **做分阶段训练**：
   - 阶段 1：高召回，偏粗定位
   - 阶段 2：增强定位与分类分离
   - 阶段 3：收敛与精修，降低 mosaic / mixup
3. **提高分辨率**：在显存允许下尝试更高 `imgsz` / `eval_imgsz`，对小目标和细粒度病灶通常更有利。
4. **加强尾类与难例**：对弱样本类别做重采样、类别平衡或单类辅助训练。
5. **调学习率策略**：后期更小学习率、更长 warmup、适当延长训练轮次。
6. **推理侧做 TTA / 多尺度**：对验证和最终评估阶段很有效，通常能抬一点上限。
7. **针对假阳性做约束**：对高置信误检类别做阈值回调和类别专用后处理。

## 系统功能

### 1. 影像上传与预处理

- 支持DICOM和常见图像格式 (JPEG, PNG)
- 自动尺寸归一化和灰度处理
- 可选对比度增强预处理

### 2. 病变检测

- 同时检测14类胸部病变
- 显示边界框、类别标签和置信度
- 支持置信度阈值调整

### 3. VLM深度分析

- 基于视觉语言模型生成专业报告
- 结合患者信息和检测结果
- 结构化Markdown格式输出

### 4. 报告生成

- 自动生成标准化检测报告
- 支持PDF导出
- 包含检测结果和VLM分析

## 常见问题

### Q1: 显存不足怎么办？

**解决方案**：

- 减少batch大小
- 使用更小的图像尺寸
- 启用混合精度训练 (amp: true)

### Q2: 训练速度慢？

**解决方案**：

- 确保使用GPU训练
- 增加workers数量
- 启用persistent\_workers
- 使用prefetch\_factor优化数据加载

### Q3: VLM模型加载失败？

**解决方案**：

- 检查模型路径是否正确
- 确保有足够的显存
- 尝试使用更小的VLM模型

## 技术架构

```
┌─────────────────────────────────────────┐
│           前端交互层 (Streamlit)          │
├─────────────────────────────────────────┤
│           中间服务层                      │
│  ┌──────────┐ ┌──────────┐ ┌────────┐ │
│  │ 预处理   │ │ YOLO检测 │ │ VLM推理│ │
│  └──────────┘ └──────────┘ └────────┘ │
├─────────────────────────────────────────┤
│           后端数据层                     │
│  ┌──────────┐ ┌──────────┐ ┌────────┐ │
│  │ 影像存储 │ │ 患者数据  │ │ 模型版本│ │
│  └──────────┘ └──────────┘ └────────┘ │
└─────────────────────────────────────────┘
```

## 论文引用

如果您在研究中使用了本项目的代码或思想，请引用：

```
基于深度学习的医学影像目标检测算法研究与实现
2026
```

## 更新日志

- **2026-04-21**: 完善医学专用模块，集成VLM推理功能
- **2026-04-20**: 优化Streamlit可视化界面
- **2026-04-15**: 完成基础YOLO训练框架
- **2026-01-16**: 项目初始化

***

*本项目仅供学术研究使用*
