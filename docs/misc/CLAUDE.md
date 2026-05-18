# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python-first medical imaging research/application repo for chest X-ray assisted diagnosis. The system centers on a Streamlit app that combines YOLO lesion detection, VLM-based clinical report generation, RAG-assisted medical reasoning, a pneumonia expert system, and SQLite-backed user/history storage.

Most workflows are script-driven rather than package-driven. Many scripts assume Windows paths, local model checkpoints, and CUDA-capable hardware.

## Common Commands

Use the repo virtual environment when available. From Git Bash, Windows venv executables can be invoked with forward slashes:

```bash
# Install dependencies
venv/Scripts/python.exe -m pip install -r requirements.txt

# Start the Streamlit web application
STREAMLIT_CONFIG_DIR=E:/biyesheji/.streamlit venv/Scripts/python.exe -m streamlit run app_streamlit.py --server.port 8518 --server.headless true

# Initialize the SQLite database
venv/Scripts/python.exe database_init.py

# Primary YOLO detection training with an explicit config
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=E:/biyesheji/ultralytics venv/Scripts/python.exe -u train_yolo_detection_v1.py --config-yaml configs/train_lines/gpu0_YYYYMMDD_*.yaml

# Cascade/two-stage detection training
PYTHONPATH=E:/biyesheji/ultralytics venv/Scripts/python.exe -u train_cascade_detection.py

# RF-DETR / RT-DETR alternatives
venv/Scripts/python.exe -u train_rf_detr_detection_v1.py
venv/Scripts/python.exe -u train_rtdetr_detection_v1.py

# Dataset preparation and ROI preprocessing
venv/Scripts/python.exe prepare_medical_dataset_line_v1.py
venv/Scripts/python.exe preprocess_yolo_roi_crop_v1.py

# Qwen/NV-Reason LoRA and RAG workflows
venv/Scripts/python.exe train_qwen_lora.py
venv/Scripts/python.exe rag_inference_qwen.py --help
venv/Scripts/python.exe rag_inference_qwen.py --rebuild-db --rebuild-only

# Smoke checks used in this repo
venv/Scripts/python.exe test_medical_modules.py
venv/Scripts/python.exe test_lora_inference.py
```

PowerShell launchers in `scripts/` are commonly used for GPU-specific training runs. `test_vlm_analysis.py` and VLM/report pipelines are manual GPU/model-path checks because they require local weights such as `models/NV-Reason-CXR-3B` or other machine-specific model directories.

There is no repo-level `pytest`, lint, type-check, or build configuration in the project root. The embedded `ultralytics/` fork has its own test/config files, but those belong to the vendored framework.

## Architecture

### Streamlit application and persistence

`app_streamlit.py` is the main UI entry point. It handles authentication, image upload, YOLO inference, VLM reasoning display, report/history pages, and chat-style interaction. `database_init.py` creates the SQLite schema and `db_operations.py` stores users, analysis records, and chat history in `sqlite/pneumonia_db.sqlite`.

### Detection and training pipeline

`train_yolo_detection_v1.py` is the primary detector training CLI. It prepends the repo's embedded `ultralytics/` directory to `sys.path`, so local Ultralytics modifications take precedence over the pip package. Training configs live mainly in `configs/train_lines/`, model YAMLs in `configs/models/`, and outputs in `runs/detect/`.

The detection stack targets 14 chest X-ray lesion classes. Custom medical training logic includes ROI/lung cropping, medical augmentation controls, custom losses, attention blocks, and decoupled/multitask heads. `medical_yolo_modules.py` and the embedded `ultralytics/` tree contain the framework-level customizations.

Alternative detection experiments include `train_cascade_detection.py`, `train_rf_detr_detection_v1.py`, and `train_rtdetr_detection_v1.py`. `image_recognition_server.py` is a local Python wrapper/class for YOLO image recognition, not a standalone Flask server.

### VLM, report generation, and RAG

`vlm_reasoning.py` loads and caches the NV-Reason-CXR/Qwen-VL style model, selects GPUs based on free memory, and delegates report generation through `generate_chest_xray_zh_report.py`. Related report pipelines include `two_stage_medical_report_pipeline.py`, `yolo_medgemma_zh_report_pipeline.py`, and `run_medgemma_report.py`.

`rag_inference_qwen.py` builds or loads a FAISS vector store over medical knowledge sources, combines YOLO findings/symptoms with retrieved context, and runs the reasoning model plus optional LoRA weights. Chinese clinical prompt material is in `肺炎诊断提示词.md`; RAG assets and LoRA outputs live under `knowledge/`.

### Expert system and evaluation utilities

`pneumonia_expert_system.py` provides rule-based pneumonia diagnosis/treatment support that complements model outputs. `explainer.py`, `fairness_check.py`, and `eval_metrics.py` support interpretability, bias/fairness checks, and evaluation metrics.

### Data and experiment outputs

`prepare_medical_dataset_line_v1.py` prepares YOLO-format datasets, including deduplication and train/val/test splitting. `preprocess_yolo_roi_crop_v1.py` performs lung ROI cropping. `generate_pseudo_labels.py` supports semi-supervised labeling. Large datasets, checkpoints, and run outputs are stored under `datasets/`, `models/`, `runs/`, and `log/`.

## Repository Guidance

- Mandatory safety rule: never delete project files or take actions that risk deleting files/content. Avoid `rm`, `git clean`, `git reset --hard`, `git restore`, checkout-to-discard, force push, branch deletion, or staging deletion entries unless the user explicitly overrides this rule for a named path.
- Prefer the embedded `ultralytics/` fork via `PYTHONPATH=E:/biyesheji/ultralytics` or by relying on scripts that insert it into `sys.path`.
- Avoid hard-coded new machine paths when editing code; prefer `pathlib.Path`, CLI arguments, config YAML, or environment variables.
- Do not commit environment/cache folders such as `venv/`, `__pycache__/`, `.ruff_cache/`, or `.mypy_cache/`.
- `.gitignore` is whitelist-based and starts with `*`; new files intended for git may need explicit `!path` rules.
- Follow existing commit subject style when asked to commit, e.g. `train-record: ...` or `local-sync: ...`.
