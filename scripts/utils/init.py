#!/usr/bin/env python
"""
毕业项目初始化脚本 - 设置 .trae 目录结构和标准文件
初始化项目的训练记忆、计划、日志和规则系统
"""

from __future__ import annotations
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Windows控制台编码修复
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent
TRAE_ROOT = PROJECT_ROOT / ".trae"
RULES_DIR = TRAE_ROOT / "rules"
LOGS_DIR = TRAE_ROOT / "logs"
PLANS_DIR = TRAE_ROOT / "plans"
MEMORY_DIR = TRAE_ROOT / "memory"
CONFIG_FILE = TRAE_ROOT / "project_config.json"
MEMORY_FILE = PROJECT_ROOT / "记忆.md"


DIRECTORIES = [
    TRAE_ROOT,
    RULES_DIR,
    LOGS_DIR,
    PLANS_DIR,
    MEMORY_DIR,
    RULES_DIR / "archive",
]

GITKEEP_NAME = ".gitkeep"

WELCOME_MESSAGE = """# 🎓 毕业项目 - AI辅助训练系统

> 初始化时间：{timestamp}
> 项目类型：胸部X光肺炎检测与诊断辅助系统
> 技术栈：YOLO/RF-DETR/RT-DETR + NV-Reason-CXR-3B + RAG

## 📁 目录说明

- `rules/` - 项目规则和工作流规范
- `logs/` - 训练日志和运行记录
- `plans/` - 训练计划和实验设计
- `memory/` - 训练记忆和实验总结
- `archive/` - 历史记录的归档

## 🚀 快速开始

1. 查看 `记忆.md` 了解最新训练状态
2. 使用 `train_yolo_detection_v1.py` 开始训练
3. 所有训练记录会自动写入本系统

## 📊 当前模型线

- YOLO11s: 检测主训练线
- YOLO26s: 检测备选线
- RF-DETR: 检测实验线
- NV-Reason-CXR-3B: 多模态推理
"""

DEFAULT_CONFIG = {
    "project_name": "biyesheji",
    "description": "胸部X光肺炎检测与诊断辅助系统",
    "initialized_at": "",
    "last_updated": "",
    "active_models": [],
    "data_sources": [],
    "training_lines": {
        "yolo_detection": "train_yolo_detection_v1.py",
        "rf_detr_detection": "train_rf_detr_detection_v1.py",
        "rtdetr_detection": "train_rtdetr_detection_v1.py",
        "image_classification": "train_image_classification_v1.py",
        "hybrid_classification": "train_hybrid_classification_v1.py",
        "qwen_lora": "train_qwen_lora.py",
        "rag_inference": "rag_inference_qwen.py",
        "cascade_inference": "cascade_triage_inference_v1.py",
    },
    "workspace_rules": {
        "backup_before_train": True,
        "log_every_run": True,
        "git_commit_important_files": True,
        "no_delete_files": True,
        "read_memory_before_train": True,
    },
}


def print_msg(text: str) -> None:
    """安全的打印函数，处理Windows编码"""
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        # 如果打印失败，尝试编码为ascii
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)


def create_directory(dir_path: Path) -> bool:
    """创建目录，如果已存在则跳过"""
    if dir_path.exists():
        print_msg(f"  [skip] 已存在: {dir_path.relative_to(PROJECT_ROOT)}")
        return False
    dir_path.mkdir(parents=True, exist_ok=True)
    print_msg(f"  [ok] 已创建: {dir_path.relative_to(PROJECT_ROOT)}")
    return True


def create_gitkeep(dir_path: Path) -> None:
    """在目录中创建 .gitkeep 文件"""
    gitkeep_path = dir_path / GITKEEP_NAME
    if not gitkeep_path.exists():
        gitkeep_path.touch()


def create_file_if_not_exists(file_path: Path, content: str) -> bool:
    """如果文件不存在则创建"""
    if file_path.exists():
        print_msg(f"  [skip] 已存在: {file_path.relative_to(PROJECT_ROOT)}")
        return False
    file_path.write_text(content, encoding="utf-8")
    print_msg(f"  [ok] 已创建: {file_path.relative_to(PROJECT_ROOT)}")
    return True


def init_directories() -> int:
    """初始化目录结构"""
    print_msg("")
    print_msg("初始化目录结构...")
    created_count = 0
    for dir_path in DIRECTORIES:
        if create_directory(dir_path):
            created_count += 1
        create_gitkeep(dir_path)
    return created_count


def init_welcome_file() -> bool:
    """创建欢迎文件"""
    welcome_path = TRAE_ROOT / "README.md"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = WELCOME_MESSAGE.format(timestamp=timestamp)
    return create_file_if_not_exists(welcome_path, content)


def init_config() -> bool:
    """创建项目配置文件"""
    if CONFIG_FILE.exists():
        print_msg(f"  [skip] 已存在: {CONFIG_FILE.relative_to(PROJECT_ROOT)}")
        return False
    
    config = DEFAULT_CONFIG.copy()
    config["initialized_at"] = datetime.now().isoformat()
    config["last_updated"] = datetime.now().isoformat()
    
    with CONFIG_FILE.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print_msg(f"  [ok] 已创建: {CONFIG_FILE.relative_to(PROJECT_ROOT)}")
    return True


def init_memory_file() -> bool:
    """创建记忆文件（如果不存在）"""
    if MEMORY_FILE.exists():
        print_msg(f"  [skip] 已存在: 记忆.md")
        return False
    
    content = """# 🧠 训练记忆

> 本文件记录所有训练实验的关键信息和结果

## 最近实验

_暂无实验记录_

---

## 实验历史

_实验将自动追加到此文件中_
"""
    return create_file_if_not_exists(MEMORY_FILE, content)


def init_plan_file() -> bool:
    """创建计划文件"""
    plan_path = PLANS_DIR / "current_plan.md"
    content = """# 📋 当前训练计划

## 目标

_在此描述本次训练的目标_

## 实验设计

_在此描述实验配置和参数_

## 执行步骤

1. [ ] 步骤1
2. [ ] 步骤2
3. [ ] 步骤3

## 结果记录

_训练完成后在此记录结果_
"""
    return create_file_if_not_exists(plan_path, content)


def print_summary(dir_count: int, file_count: int) -> None:
    """打印初始化总结"""
    print_msg("")
    print_msg("=" * 60)
    print_msg("初始化完成！")
    print_msg("=" * 60)
    print_msg(f"  目录: {dir_count} 个")
    print_msg(f"  文件: {file_count} 个")
    print_msg("")
    print_msg("目录结构:")
    print_msg("  .trae/")
    print_msg("  |-- rules/          # 项目规则")
    print_msg("  |-- logs/           # 训练日志")
    print_msg("  |-- plans/          # 训练计划")
    print_msg("  |-- memory/         # 训练记忆")
    print_msg("  |-- archive/        # 历史归档")
    print_msg("  |-- README.md       # 欢迎文件")
    print_msg("  -- project_config.json  # 项目配置")
    print_msg("")
    print_msg("下一步:")
    print_msg("  1. 查看 README.md 了解项目结构")
    print_msg("  2. 查看 记忆.md 了解最新训练状态")
    print_msg("  3. 开始你的训练实验！")
    print_msg("=" * 60)


def main() -> None:
    """主函数"""
    print_msg("")
    print_msg("毕业项目初始化脚本")
    print_msg("=" * 60)
    
    dir_count = init_directories()
    file_count = 0
    
    if init_welcome_file():
        file_count += 1
    if init_config():
        file_count += 1
    if init_memory_file():
        file_count += 1
    if init_plan_file():
        file_count += 1
    
    print_summary(dir_count, file_count)


if __name__ == "__main__":
    main()
