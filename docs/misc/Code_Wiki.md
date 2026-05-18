# 项目代码知识库 (Code Wiki)

> 本文档由 AI 自动生成，最后更新时间: 2026-05-07
> 项目: 医学影像肺炎检测系统

---

## 目录

1. [项目概述](#1-项目概述)
2. [项目结构](#2-项目结构)
3. [核心模块详解](#3-核心模块详解)
4. [训练脚本](#4-训练脚本)
5. [数据处理](#5-数据处理)
6. [医学专用增强](#6-医学专用增强)
7. [自定义模块](#7-自定义模块)
8. [综合早停机制](#8-综合早停机制)
9. [依赖关系](#9-依赖关系)
10. [运行方式](#10-运行方式)

---

## 1. 项目概述

本项目是一个基于深度学习的医学影像检测系统，主要用于：
- **肺炎相关病变检测** (X光片)
- **多标签分类** (肺炎、胸片)
- **级联推理** (先分类后检测)
- **RAG增强推理** (结合知识库)

支持多种检测模型：YOLO系列、RT-DETR、RF-DETR

---

## 2. 项目结构

```
e:\biyesheji/
├── configs/                          # 训练配置文件
│   └── train_lines/                   # 具体训练配置(YAML)
├── datasets/                          # 数据集目录
│   └── yolo_detection_dataset_v1/     # YOLO格式数据集
├── knowledge/                         # RAG知识库
├── models/                            # 本地模型权重
├── runs/                              # 训练输出目录
│   ├── classify/                     # 分类实验
│   ├── data_prep/                    # 数据准备实验
│   └── detect/                        # 检测实验
├── ultralytics/                       # 嵌入式Ultralytics修改版
├── .trae/rules/                       # Agent运行规则和记忆
├── train_yolo_detection_v1.py         # YOLO检测训练 (核心)
├── train_rf_detr_detection_v1.py      # RF-DETR检测训练
├── train_rtdetr_detection_v1.py       # RT-DETR检测训练
├── train_image_classification_v1.py    # 图像分类训练
├── train_hybrid_classification_v1.py   # 混合分类训练
├── train_qwen_lora.py                 # Qwen微调训练
├── prepare_medical_dataset_line_v1.py  # 医学数据集准备
├── rag_inference_qwen.py               # RAG+Qwen推理
└── requirements-detr.txt              # DETR依赖
```

---

## 3. 核心模块详解

### 3.1 数据增强模块 (Albumentations定制)

#### LungROIAutoCrop
```python
class LungROIAutoCrop(A.DualTransform)
```
- **功能**: 自动裁剪肺部ROI区域
- **参数**:
  - `margin`: 边距比例 (默认0.08)
  - `min_area_ratio`: 最小裁剪面积比例 (默认0.35)
  - `p`: 应用概率

#### LungPatchCrop
```python
class LungPatchCrop(A.DualTransform)
```
- **功能**: 基于标注框的局部patch裁剪，优先小目标
- **参数**:
  - `min_scale/max_scale`: 裁剪尺度范围
  - `jitter`: 裁剪位置抖动
  - `focus_small`: 是否优先小目标

### 3.2 自定义医学模块

#### MedicalSimAM
```python
class MedicalSimAM(nn.Module)
```
- **功能**: 简化版Squeeze-and-Excitation注意力机制
- **位置**: `train_yolo_detection_v1.py` L2043-2055

#### MedicalCBAM
```python
class MedicalCBAM(nn.Module)
```
- **功能**: CBAM注意力模块(通道+空间注意力)

#### MedicalDeformConv
```python
class MedicalDeformConv(nn.Module)
```
- **功能**: 可变形卷积，支持DCNv2

#### MedicalDCNBottleneck
```python
class MedicalDCNBottleneck(nn.Module)
```
- **功能**: 基于可变形卷积的Bottleneck模块

#### MedicalC3k2DCN
```python
class MedicalC3k2DCN(original_c3k2_cls)
```
- **功能**: C3k2模块的DCN版本

#### MedicalMambaBlock
```python
class MedicalMambaBlock(nn.Module)
```
- **功能**: 轻量级Mamba状态空间模块

#### MedicalLiteTransformer
```python
class MedicalLiteTransformer(nn.Module)
```
- **功能**: 轻量级Transformer模块(多头注意力+MLP)

#### MedicalDetect
```python
class MedicalDetect(original_detect_cls)
```
- **功能**: 自定义检测头，支持Focal Loss、CIoU加权等

### 3.3 多GPU支持

#### YOLOBatchDataParallel
```python
class YOLOBatchDataParallel(nn.DataParallel)
```
- **功能**: 专为YOLO设计的Windows兼容DataParallel
- **位置**: `train_yolo_detection_v1.py` L2501-2604
- **特性**:
  - 支持多GPU批处理
  - 自动batch切片
  - 结果自动gather

### 3.4 综合早停机制

#### SmartEarlyStopping
```python
class SmartEarlyStopping
```
- **位置**: `train_yolo_detection_v1.py` L3076-3400
- **功能**: 多指标综合早停
- **监控指标**:
  - mAP50-95 (主指标)
  - 训练损失 vs 验证损失gap
  - Precision/Recall
  - 解冻后增益
  - 平台期检测

---

## 4. 训练脚本

### 4.1 train_yolo_detection_v1.py (核心)

**用途**: YOLO目标检测训练

**关键入口函数**:
```python
def run_training_experiment(config: dict[str, Any]) -> Any
```

**主要流程**:
1. 加载配置 (YAML + 环境变量)
2. 应用Ultralytics补丁 (早停、Albumentations、多GPU等)
3. 初始化YOLO模型
4. 执行训练
5. 最终评估 (可选)
6. 生成实验摘要

**支持的环境变量** (BIYESHEJI_* 前缀):
- `BIYESHEJI_ROI_CROP_*`: ROI裁剪控制
- `BIYESHEJI_PATCH_CROP_*`: Patch裁剪控制
- `BIYESHEJI_CLAHE_P`: CLAHE增强概率
- `BIYESHEJI_BRIGHTNESS_CONTRAST_P`: 亮度和对比度调整概率
- `BIYESHEJI_GAMMA_P`: Gamma校正概率
- `BIYESHEJI_GAUSS_NOISE_P`: 高斯噪声概率
- `BIYESHEJI_SMART_EARLY_STOP_*`: 综合早停参数
- `BIYESHEJI_PROGRESSIVE_UNFREEZE_*`: 渐进解冻参数
- `BIYESHEJI_MULTITASK_CLS_*`: 多任务分类参数
- `BIYESHEJI_ENABLE_DCNV2`: 是否启用可变形卷积

### 4.2 train_rf_detr_detection_v1.py

**用途**: RF-DETR检测训练

**关键函数**:
```python
def run_training_experiment(config: dict[str, Any]) -> Any
```

**支持的模型**:
- RFDETRBase
- RFDETRNano
- RFDETRSmall
- RFDETRMedium
- RFDETRLarge

### 4.3 train_rtdetr_detection_v1.py

**用途**: RT-DETR实时检测训练

**关键函数**:
```python
def run_training_experiment(config: dict[str, Any]) -> Any
```

### 4.4 train_image_classification_v1.py

**用途**: 标准图像分类训练

**关键函数**:
```python
def run_experiment(config: dict[str, Any]) -> dict[str, Any]
```

**支持的架构**:
- ResNet50
- EfficientNet_B0

### 4.5 train_hybrid_classification_v1.py

**用途**: 混合分类训练 (ResNet50 + ECA + ViT_B16)

**关键类**:
```python
class HybridChestXRayDataset(Dataset)
class HybridClassificationModel(nn.Module)
```

### 4.6 prepare_medical_dataset_line_v1.py

**用途**: 医学数据集准备

**关键函数**:
```python
def prepare_dataset(config: dict[str, Any]) -> dict[str, Any]
```

**功能**:
- 数据集类型推断
- 数据集分片 (train/val/test)
- 标签归一化
- 数据集清单生成

### 4.7 rag_inference_qwen.py

**用途**: RAG增强的Qwen推理

**关键类**:
```python
class NVReasonCXR3BRAGSystem
```

---

## 5. 数据处理

### 5.1 YAML配置结构

```yaml
# 示例YOLO训练配置
model: yolo11s.pt              # 模型路径或名称
data: dataset/data.yaml        # 数据集配置
epochs: 100                    # 训练轮数
imgsz: 1024                    # 输入图像尺寸
batch: 16                      # 批大小
device: 0                      # GPU设备
project: runs/detect           # 输出目录
name: experiment_name          # 实验名称
```

### 5.2 数据集目录结构

```
datasets/
└── yolo_detection_dataset_v1/
    ├── data.yaml              # 数据集配置
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

### 5.3 支持的图像格式
- .jpg, .jpeg, .png, .bmp, .webp, .tif, .tiff

---

## 6. 医学专用增强

### 6.1 Albumentations增强管道

```python
# 训练时的增强管道
[
    LungROIAutoCrop(),           # 肺部ROI自动裁剪
    LungPatchCrop(),             # 局部patch裁剪
    A.CLAHE(),                   # 对比度限制自适应直方图均衡化
    A.RandomBrightnessContrast(), # 随机亮度和对比度
    A.RandomGamma(),             # 随机Gamma校正
    A.GaussNoise(),              # 高斯噪声
    A.Blur(),                    # 模糊
    A.MedianBlur(),              # 中值模糊
    A.ToGray(),                  # 转灰度
    A.ImageCompression(),        # 图像压缩
]
```

### 6.2 自定义损失函数

#### Focal Loss
```python
# 通过环境变量控制
BIYESHEJI_FOCAL_GAMMA=1.0  # Focal Loss的gamma参数
BIYESHEJI_FOCAL_ALPHA=0.25  # Focal Loss的alpha参数
```

#### CIoU Loss加权
```python
# 通过环境变量控制
BIYESHEJI_CIOU_TOP_WEIGHT=1.12    # 上方框权重
BIYESHEJI_CIOU_BOTTOM_WEIGHT=1.0  # 下方框权重
```

---

## 7. 自定义模块

### 7.1 Ultralytics补丁系统

所有补丁通过 `importlib` 运行时修改Ultralytics模块:

| 补丁函数 | 功能 |
|---------|------|
| `_patch_ultralytics_cfg_custom_keys()` | 允许自定义配置键透传 |
| `_patch_ultralytics_resume_runtime_overrides()` | 支持训练恢复时的参数覆盖 |
| `_patch_ultralytics_args_yaml_resume_flag()` | 处理YAML恢复标志 |
| `_patch_ultralytics_albumentations()` | 自定义Albumentations管道 |
| `_patch_ultralytics_dataloader()` | 自定义DataLoader |
| `_patch_ultralytics_ram_cache_check()` | RAM缓存检查调整 |
| `_patch_ultralytics_detection_loss()` | 自定义检测损失 |
| `_patch_ultralytics_multitask_detection()` | 多任务检测支持 |
| `_patch_ultralytics_custom_modules()` | 注册自定义模块 |
| `_patch_ultralytics_windows_multi_gpu_data_parallel()` | Windows多GPU支持 |
| `_patch_ultralytics_smart_early_stopping()` | 综合早停机制 |
| `_patch_ultralytics_progressive_unfreeze()` | 渐进解冻 |
| `_patch_ultralytics_training_plot_labels()` | 训练图标签修复 |

### 7.2 自定义模块注册

```python
# 通过环境变量控制
BIYESHEJI_ENABLE_CUSTOM_ARCH=true   # 启用自定义架构
BIYESHEJI_ENABLE_DCNV2=true          # 启用可变形卷积
BIYESHEJI_MULTITASK_CLS=true         # 启用多任务分类
```

---

## 8. 综合早停机制

### 8.1 SmartEarlyStopping 多维度判断

```python
class SmartEarlyStopping:
    # 基础参数
    patience: int                    # 总耐心值
    min_epochs: int                  # 最小训练轮数
    
    # 指标参数
    metric_delta: float              # 指标提升阈值
    precision_delta: float           # 精确度提升阈值
    recall_delta: float              # 召回率提升阈值
    
    # 趋势参数
    gap_ratio: float                 # 训练/验证损失比阈值
    plateau_window: int              # 平台期窗口大小
    plateau_spread: float            # 平台期容忍度
    
    # 阶段参数
    post_unfreeze_grace: int         # 解冻后宽限期
    min_gain_after_unfreeze: float    # 解冻后最小增益
```

### 8.2 早停触发条件

1. **超时停止**: 超过 `patience` 个epoch无改善
2. **过拟合停止**: 训练损失下降但验证损失上升
3. **平台期停止**: 指标在窄窗口内持续横盘
4. **回撤停止**: 指标持续下降超过阈值
5. **解冻后无效**: 解冻后epoch无实质增益

---

## 9. 依赖关系

### 9.1 核心依赖

```
# PyTorch生态
torch>=2.0.0
torchvision>=0.15.0

# 目标检测
ultralytics>=8.0.0  (嵌入式修改版)

# 数据增强
albumentations>=1.3.0

# 分类模型
scikit-learn>=1.3.0

# 知识库/推理
langchain-community>=0.0.20
faiss-cpu / faiss-gpu
transformers>=4.30.0
peft>=0.4.0

# 工具库
numpy>=1.24.0
Pillow>=9.0.0
opencv-python>=4.8.0
pyyaml>=6.0
```

### 9.2 DETR专用依赖

```
# requirements-detr.txt
rfdetr[train,loggers]
```

---

## 10. 运行方式

### 10.1 YOLO训练

```powershell
# 设置环境变量
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='0'
$env:PYTHONPATH='E:\biyesheji\ultralytics'

# 运行训练
& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_yolo_detection_v1.py" `
    --config-yaml "E:\biyesheji\configs\train_lines\your_config.yaml"
```

### 10.2 RF-DETR训练

```powershell
$env:PYTHONPATH='E:\biyesheji'
& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_rf_detr_detection_v1.py" `
    --config-yaml "configs/train_lines/your_detr_config.yaml"
```

### 10.3 RT-DETR训练

```powershell
$env:PYTHONPATH='E:\biyesheji\ultralytics'
& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_rtdetr_detection_v1.py" `
    --config-yaml "configs/train_lines/your_rtdetr_config.yaml"
```

### 10.4 图像分类训练

```powershell
& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_image_classification_v1.py" `
    --config-yaml "configs/train_lines/your_cls_config.yaml"
```

### 10.5 RAG推理

```powershell
& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\rag_inference_qwen.py" `
    --image-path "path/to/xray.jpg" `
    --finding-class "肺实变" `
    --finding-location "右肺下叶"
```

---

## 附录: 配置白名单

以下配置键通过YAML透传到Ultralytics:

### 基础训练
```python
{
    "data", "epochs", "imgsz", "batch", "device", "project", "name",
    "exist_ok", "close_mosaic", "augmentations", "save_period",
    "workers", "cache", "patience", "time", "freeze", "val", "plots",
    "deterministic", "amp", "rect", "fraction", "multi_scale"
}
```

### 数据加载
```python
{
    "prefetch_factor", "pin_memory", "persistent_workers",
    "ram_cache_max_workers"
}
```

### 优化器
```python
{
    "optimizer", "momentum", "warmup_momentum", "cos_lr",
    "lr0", "lrf", "weight_decay"
}
```

### 增强
```python
{
    "mosaic", "mixup", "copy_paste", "fliplr", "translate",
    "scale", "degrees", "erasing", "auto_augment",
    "clahe_prob", "brightness_contrast_prob", "gamma_prob",
    "gauss_noise_prob", "image_compression_prob", "to_gray_prob"
}
```

### 损失
```python
{
    "focal_gamma", "focal_alpha", "cls_loss_mode",
    "cls_pos_weight", "cls_neg_weight", "cls_quality_*",
    "ciou_top_weight", "ciou_*_weight", "dice_loss_gain"
}
```

### 自定义架构
```python
{
    "enable_dcnv2", "model_cfg", "pretrained_weights",
    "multitask_cls_*"
}
```

### 早停与解冻
```python
{
    "smart_early_stop_*", "progressive_unfreeze_*"
}
```

---

*本文档由 AI 自动生成，如有问题请查阅相关源代码或联系项目维护者。*
