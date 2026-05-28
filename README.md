# 基于深度学习的胸部X光智能检测与诊断系统

## 项目简介

本项目构建了一个面向胸部X光影像的智能辅助诊断系统，涵盖 **多类病灶检测**、**大语言模型报告生成** 和 **RAG知识增强** 三大模块，实现对14类胸部病灶的自动检测与医学报告输出。

## 系统架构

```
输入: 胸部X光影像
  │
  ├─► 图像分类模块 (正常/异常二分类, 准确率99.4%)
  │
  ├─► 病灶检测模块 (14类病灶定位与识别)
  │     ├─ YOLO11-L + ARN-IoU + sqrt_norm_bce
  │     └─ RF-DETR-Large + M²-DETR (Mamba+Transformer融合)
  │
  ├─► RAG知识检索 (BGE向量库 + 医学文献库)
  │
  └─► LLM报告生成 (NV-Reason-CXR-3B LoRA微调)
        │
        ▼
输出: 病灶检测框 + 结构化诊断报告
```

## 检测类别（14类）

| 编号 | 类别 | 编号 | 类别 |
|------|------|------|------|
| 0 | Aortic enlargement | 7 | Nodule/Mass |
| 1 | Atelectasis | 8 | Other lesion |
| 2 | Calcification | 9 | Pleural effusion |
| 3 | Cardiomegaly | 10 | Pleural thickening |
| 4 | Consolidation | 11 | Pneumothorax |
| 5 | ILD | 12 | Pulmonary fibrosis |
| 6 | Infiltration | 13 | Lung Opacity |

## 项目结构

```
biyesheji/
├── train_yolo_detection_v1.py        # YOLO检测训练 (freeze/渐进解冻/综合早停/ARN-IoU)
├── train_rf_detr_detection_v1.py     # RF-DETR检测训练 (Mamba+Transformer融合架构)
├── train_rtdetr_detection_v1.py      # RT-DETR检测训练
├── train_image_classification_v1.py  # 图像分类训练
├── train_hybrid_classification_v1.py # 混合分类训练
├── train_qwen_lora.py                # LLM LoRA微调 (Qwen/NV-Reason-CXR-3B)
├── rag_inference_qwen.py             # RAG推理脚本
├── requirements.txt                  # Python依赖
├── 记忆.md                           # 训练历史与项目状态记录
├── configs/train_lines/              # 训练配置文件 (200+份YAML)
├── models/                           # 预训练权重 (.pt/.pth)
├── knowledge/                        # RAG知识库、文献库、LoRA数据
├── runs/                             # 训练输出与实验记录
├── docs/                             # 文档资料
│   ├── 论文/                         #   毕业论文各版本 (13个)
│   ├── 开题/                         #   开题报告
│   ├── ppt/                          #   答辩PPT (4个)
│   ├── pdf/                          #   PDF文档
│   ├── architecture/                 #   系统架构图 (9个)
│   ├── prompts/                      #   诊断提示词 (6个)
│   └── misc/                         #   其他文档
└── scripts/                          # 辅助脚本 (按功能分类)
    ├── data_prep/                    #   数据集构建与预处理 (27个)
    ├── eval/                         #   模型评估与分析 (16个)
    ├── inference/                    #   推理与预测 (6个)
    ├── report/                       #   医学报告生成 (9个)
    ├── test/                         #   测试脚本 (11个)
    ├── utils/                        #   公共模块与工具 (15个)
    └── archive/                      #   临时/一次性脚本 (5个)
```

## 环境配置

### 依赖

- Python 3.10+
- PyTorch 2.0+ (CUDA 11.8+)
- Ultralytics
- Transformers / PEFT / Datasets
- FAISS / LangChain
- 详见各训练脚本的import部分

### 安装

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# 设置Ultralytics本地路径
$env:PYTHONPATH = "E:\biyesheji\ultralytics"
```

## 使用方法

### 1. YOLO检测训练

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONPATH = 'E:\biyesheji\ultralytics'
$env:ULTRALYTICS_NPY_CACHE_DIR = 'E:\biyesheji\datasets\yolo_detection_dataset_v1\npy'

& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_yolo_detection_v1.py" `
    --config-yaml "E:\biyesheji\configs\train_lines\gpu0_YYYYMMDD_*.yaml"
```

### 2. RF-DETR检测训练

```powershell
$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTHONPATH = 'E:\biyesheji'

& "E:\biyesheji\venv\Scripts\python.exe" -u "E:\biyesheji\train_rf_detr_detection_v1.py" `
    --config-yaml "E:\biyesheji\configs\train_lines\gpu1_rfdetr_*.yaml"
```

### 3. LLM LoRA微调

```powershell
python train_qwen_lora.py --model-path E:\Qwen3.5-2B --output-dir knowledge/qwen35_2b_lora_output
```

### 4. RAG推理

```powershell
python rag_inference_qwen.py --query "该胸片有哪些异常表现？" --image-path test.png
```

## 关键创新点

### 1. ARN-IoU (Aspect-Ratio-Normalized IoU)

针对气胸等线状病灶（宽高比>4:1），在box loss中增加宽高比自适应权重，使模型更关注薄目标边界精确定位。

### 2. sqrt_norm_bce 损失归一化

针对单类检测中anchor级正负样本极端失衡（约1:10000），采用 `norm=sqrt(weight_sum × target_norm)` 归一化，相比标准BCE稳定约10倍，有效防止负样本淹没正样本信号。

### 3. M²-DETR 架构

Mamba+Transformer双路融合检测架构，包含：
- **MambaFeaturePyramidNetwork (MFPN)**：Mamba驱动的特征金字塔，替代传统FPN
- **ContentAwareMambaQueryGenerator**：基于Mamba的内容感知查询生成器
- **MambaGuidedCrossAttention**：Mamba引导的交叉注意力增强
- **AdaptiveMambaRefinementHead**：自适应Mamba检测头精修

### 4. 全弱类强化系统

- **RareClassMambaFeatureBank**：基于Mamba的弱类特征原型库
- **AllClassAdaptiveBalancer**：频率反比+指标驱动双重动态权重
- **Copy-Paste弱类增强**：定向增强6个真正弱类样本

### 5. 渐进解冻 + 综合早停

- 前期冻结backbone稳定head训练，达到指定epoch后自动解冻释放全网络微调
- 综合早停结合mAP50-95、训练损失、验证损失、precision/recall多指标判断，避免单指标误停

## 数据集

| 数据集 | 规模 | 用途 |
|--------|------|------|
| yolo_combined_dataset_v1 | 27,543张 (24243/1674/1626) | 14类全量训练 |
| yolo_pneumothorax_single_class_v1 | 4,000张 (1100正/2900负) | 气胸单类检测 |
| yolo_atelectasis_single_class_v1 | ~5,000张 | 肺不张单类检测 |
| yolo_copy_paste_weak_aug_v1 | 21,563张 | Copy-Paste弱类增强 |
| yolo_weak_focused_v1 | 8,000张 | 弱类聚焦子集 |

外部数据源：RSNA (6,012张) + VinDr (4,394张) + ChestX-ray14 (512张)

## 实验结果

### 单类气胸检测（RF-DETR + M²-DETR）

| 指标 | 值 |
|------|------|
| mAP50 | 0.677 |
| mAP50-95 | 0.445 |
| Precision | 0.909 |
| Recall | 0.698 |
| F1 | 0.789 |

### 14类全量检测（YOLO11s最佳线）

| 指标 | 值 |
|------|------|
| val mAP50-95 | 0.199 |
| test mAP50-95 | 0.199 |

### 图像分类（正常/异常二分类）

| 指标 | 值 |
|------|------|
| Accuracy | 99.4% |
| Macro F1 | 99.3% |

## 硬件环境

- GPU: 2× NVIDIA GPU (GPU0 16GB + GPU1 20GB)
- OS: Windows 10/11
- 电源建议: ≥1000W (双卡满载约700-800W)

## 作者

junlin

## 许可证

本项目仅供学术研究使用。
