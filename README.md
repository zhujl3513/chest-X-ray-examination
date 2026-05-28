# 基于YOLO与大语言模型的胸部X线AI辅助诊断系统

## 项目简介

本项目是一个面向胸部X线影像的医学AI辅助诊断系统。系统以 **YOLO11-L目标检测模型** 为核心，对胸片中的14类常见胸部异常进行定位与识别；随后结合患者基本信息、检测结果和 **大语言模型（LLM）**，生成中文医学影像AI辅助分析报告。

当前项目主线：

```text
Streamlit前端 → YOLO检测 → RAG知识检索 → LLM报告生成 → SQLite历史记录
```

RF-DETR、RT-DETR、VLM、MedGemma 等脚本保留作为历史实验参考。

## 系统主流程

```text
用户上传胸部X线图片 + 患者信息
        │
        ▼
YOLO11-L检测14类胸部病变
  ├─ DICOM/16-bit → 8-bit RGB转换
  ├─ 身体/肺野mask过滤体外背景
  └─ 输出: 类别、置信度、bbox坐标、标注图
        │
        ▼
RAG医学知识库检索 (FAISS)
        │
        ▼
LLM生成中文结构化医学报告 (9段式)
        │
        ▼
SQLite保存记录 → 报告展示/PDF/标注图下载
```

## 快速启动

### 前端 (Streamlit)

```powershell
cd E:\biyesheji
.\venv\Scripts\python.exe -m streamlit run .\scripts\utils\app_streamlit.py --server.port 8518
```

指定YOLO权重：
```powershell
$env:YOLO_MODEL_PATH="E:\biyesheji\runs\detect\your_run\weights\best.pt"
.\venv\Scripts\python.exe -m streamlit run .\scripts\utils\app_streamlit.py --server.port 8518
```

### LLM / Embedding

通过 LM Studio 的 OpenAI兼容API调用：
```text
http://localhost:1234/v1
```
当前模型配置: LLM `qwen3.6-35b-a3b-apex` / Embedding `text-embedding-qwen3-embedding-8b`

### YOLO训练

```powershell
$env:PYTHONPATH="E:\biyesheji\ultralytics"
$env:ULTRALYTICS_NPY_CACHE_DIR="E:\biyesheji\datasets\yolo_detection_dataset_v1\npy"
$env:CUDA_VISIBLE_DEVICES="0"
.\venv\Scripts\python.exe -u .\train_yolo_detection_v1.py --config-yaml .\configs\train_lines\gpu0_YYYYMMDD_xxx.yaml
```

## 支持检测类别 (14类)

| ID | 英文 | 中文 |
|----|------|------|
| 0 | Aortic enlargement | 主动脉增宽 |
| 1 | Atelectasis | 肺不张 |
| 2 | Calcification | 钙化 |
| 3 | Cardiomegaly | 心脏增大 |
| 4 | Consolidation | 肺实变 |
| 5 | ILD | 间质性肺病 |
| 6 | Infiltration | 浸润 |
| 7 | Lung Opacity | 肺阴影 |
| 8 | Nodule/Mass | 结节/肿块 |
| 9 | Other lesion | 其他病变 |
| 10 | Pleural effusion | 胸腔积液 |
| 11 | Pleural thickening | 胸膜增厚 |
| 12 | Pneumothorax | 气胸 |
| 13 | Pulmonary fibrosis | 肺纤维化 |

## 项目结构

```text
biyesheji/
├── train_yolo_detection_v1.py              # YOLO检测训练主脚本
├── train_rf_detr_detection_v1.py           # RF-DETR训练脚本(历史实验)
├── train_hybrid_classification_v1.py       # 二分类门控训练
├── train_qwen_lora.py                      # Qwen LoRA微调
├── rag_inference_qwen.py                   # 独立RAG推理脚本
├── cascade_triage_inference_v1.py          # 级联推理入口
├── configs/
│   ├── models/                             # YOLO模型结构YAML
│   └── train_lines/                        # 渐进训练管线配置(300+)
├── scripts/
│   ├── utils/
│   │   ├── app_streamlit.py                # Streamlit前端主入口
│   │   ├── medical_knowledge_base.py       # 14类疾病结构化知识库
│   │   ├── medical_yolo_modules.py         # SimAM/DeformConv/CIoU
│   │   ├── medical_mamba_modules.py        # AllClassAdaptiveBalancer
│   │   ├── database_init.py / db_operations.py
│   │   └── utils.py / experiment.py
│   ├── api/                                # FastAPI检测服务
│   ├── inference/                          # 级联/集成推理
│   ├── report/                             # 报告生成引擎
│   ├── data_prep/                          # 数据集构建与预处理
│   ├── eval/                               # 模型评估与分析
│   ├── graphrag/                           # 图RAG(Neo4j+Qdrant)
│   ├── knowledge/                          # 知识库构建脚本
│   └── test/                               # 测试脚本
└── .trae/rules/                            # 会话记录与操作日志
```

> 注意: `datasets/`, `models/`, `runs/`, `docs/`, `venv/`, `论文pdf/`, `resume_backups/` 等大型/隐私目录已通过 `.gitignore` 排除，不会推送到远程仓库。

## 核心模块

### 1. YOLO检测
- MedicalDetect非对称解耦检测头（分类DWConv3×3 + 回归Conv1×1）
- 综合智能早停（12指标联合判断）
- 渐进解冻调度（epoch门控逐层释放）
- 弱类内层梯度调制（Focal gamma + EQL + Seesaw）
- 医学增强（ROI Crop/CLAHE/Gamma/方向加权CIoU）

### 2. LLM报告生成
- 9段式中文结构化报告（影像表现/诊断结论/鉴别诊断/临床关联/诊疗建议/局限/参考）
- LM Studio API调用，支持多模型切换
- 上下文窗口32K + think 16K + gen 16K

### 3. RAG知识库
- FAISS IndexFlatIP向量索引 + Qwen3-Embedding-8B
- 三层知识库: 14类结构化疾病DB + 肺炎论文(200+) + 通用医学文献(200+)
- PDF解析 → chunk切分 → Embedding → FAISS检索 → LLM注入

### 4. SQLite数据层
- `users`: 用户账号
- `analysis_records`: 影像分析记录
- `chat_histories`: AI咨询对话历史

## 环境配置

```powershell
cd E:\biyesheji
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r .\requirements.txt
$env:PYTHONPATH="E:\biyesheji\ultralytics"
```

## 运行前检查

1. YOLO权重存在
2. LM Studio已启动并加载模型 (http://localhost:1234/v1)
3. SQLite目录存在 (首次自动创建)
4. 知识库已构建 (可选，缺失时仍可基于内置知识生成报告)

## Git安全策略

`.gitignore` 采用白名单模式，默认屏蔽全部，仅放行代码/配置/轻量元数据：
- **排除**: 数据集/模型权重/文档/图片/视频/训练权重/runs大文件/隐私文档
- **仅放行**: `.py`脚本、`.yaml`配置、训练结果 `.csv`/`.yaml`、会话记录 `.txt`
- 文件名含 "毕业""设计""论文" 的 `*毕业*`/`*设计*`/`*论文*` 一律屏蔽

## 免责声明

本系统仅用于学术研究与演示，不构成真实医疗诊断。所有输出仅供辅助参考。