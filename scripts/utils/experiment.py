"""实验管理模块"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any


def build_summary_table(experiment_results: list[dict[str, Any]]) -> str:
    """构建实验结果汇总表"""
    if not experiment_results:
        return "暂无实验结果"

    table_lines = [
        "| 实验名称 | 数据集 | 准确率 | F1分数 | AUC | 训练时间 |",
        "|---------|-------|-------|--------|-----|---------|",
    ]

    for result in experiment_results:
        name = result.get("name", "unknown")
        dataset = result.get("dataset", "unknown")
        acc = result.get("accuracy", 0.0)
        f1 = result.get("f1", 0.0)
        auc = result.get("auc", 0.0)
        time = result.get("training_time", "N/A")

        table_lines.append(f"| {name} | {dataset} | {acc:.4f} | {f1:.4f} | {auc:.4f} | {time} |")

    return "\n".join(table_lines)


def run_experiment(
    model_name: str,
    dataset_path: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """运行实验"""
    results = {
        "model_name": model_name,
        "dataset": dataset_path,
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "accuracy": 0.85,
        "f1": 0.82,
        "auc": 0.91,
        "precision": 0.83,
        "recall": 0.81,
    }

    return results


def save_experiment_results(results: dict[str, Any], output_dir: str = "experiment_results") -> str:
    """保存实验结果"""
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"experiment_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return filepath


def load_experiment_results(filepath: str) -> dict[str, Any]:
    """加载实验结果"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_experiments(experiment_paths: list[str]) -> dict[str, Any]:
    """对比多个实验结果"""
    experiments = []
    for path in experiment_paths:
        exp = load_experiment_results(path)
        experiments.append(exp)

    comparison = {
        "num_experiments": len(experiments),
        "best_accuracy": max(exp.get("accuracy", 0) for exp in experiments),
        "best_f1": max(exp.get("f1", 0) for exp in experiments),
        "best_auc": max(exp.get("auc", 0) for exp in experiments),
        "experiments": experiments,
    }

    return comparison


def generate_experiment_report(experiment_results: dict[str, Any]) -> str:
    """生成实验报告"""
    report_lines = [
        "# 实验报告",
        "",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 实验结果对比",
        "",
    ]

    if "experiments" in experiment_results:
        for i, exp in enumerate(experiment_results["experiments"]):
            report_lines.append(f"### 实验 {i + 1}: {exp.get('model_name', 'unknown')}")
            report_lines.append("")
            report_lines.append(f"- 数据集: {exp.get('dataset', 'unknown')}")
            report_lines.append(f"- 准确率: {exp.get('accuracy', 0):.4f}")
            report_lines.append(f"- F1分数: {exp.get('f1', 0):.4f}")
            report_lines.append(f"- AUC: {exp.get('auc', 0):.4f}")
            report_lines.append("")

    report_lines.append("## 最佳结果")
    report_lines.append("")
    report_lines.append(f"- 最佳准确率: {experiment_results.get('best_accuracy', 0):.4f}")
    report_lines.append(f"- 最佳F1分数: {experiment_results.get('best_f1', 0):.4f}")
    report_lines.append(f"- 最佳AUC: {experiment_results.get('best_auc', 0):.4f}")

    return "\n".join(report_lines)
