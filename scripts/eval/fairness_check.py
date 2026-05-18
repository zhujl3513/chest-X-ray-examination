"""公平性检测模块"""
from __future__ import annotations

from typing import Any

import numpy as np


def check_fairness(y_true: list[int], y_pred: list[int], sensitive_attribute: list[str]) -> float:
    """检查模型公平性"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    attr_groups: dict[str, tuple[list[int], list[int]]] = {}
    for true, pred, attr in zip(y_true, y_pred, sensitive_attribute):
        if attr not in attr_groups:
            attr_groups[attr] = ([], [])
        attr_groups[attr][0].append(true)
        attr_groups[attr][1].append(pred)

    positive_rates = []
    for attr, (true, pred) in attr_groups.items():
        positive_rate = np.mean(pred)
        positive_rates.append(positive_rate)

    demographic_parity_diff = max(positive_rates) - min(positive_rates)

    return float(demographic_parity_diff)


def calculate_fairness_metrics(y_true: list[int], y_pred: list[int], sensitive_attribute: list[str]) -> dict[str, float]:
    """计算公平性指标"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    attr_groups: dict[str, tuple[list[int], list[int]]] = {}
    for true, pred, attr in zip(y_true, y_pred, sensitive_attribute):
        if attr not in attr_groups:
            attr_groups[attr] = ([], [])
        attr_groups[attr][0].append(true)
        attr_groups[attr][1].append(pred)

    metrics = {}

    positive_rates = []
    for attr, (true, pred) in attr_groups.items():
        positive_rates.append(np.mean(pred))
    metrics["demographic_parity_difference"] = max(positive_rates) - min(positive_rates)

    tprs = []
    for attr, (true, pred) in attr_groups.items():
        mask = true == 1
        if np.sum(mask) > 0:
            tpr = np.mean(pred[mask] == 1)
            tprs.append(tpr)
    if tprs:
        metrics["equalized_odds_difference"] = max(tprs) - min(tprs)

    fprs = []
    for attr, (true, pred) in attr_groups.items():
        mask = true == 0
        if np.sum(mask) > 0:
            fpr = np.mean(pred[mask] == 1)
            fprs.append(fpr)
    if fprs:
        metrics["false_positive_rate_difference"] = max(fprs) - min(fprs)

    return metrics


def apply_bias_mitigation(
    y_true: list[int],
    y_score: list[float],
    sensitive_attribute: list[str],
    method: str = "threshold_optimizer",
    constraints: str = "demographic_parity",
) -> tuple[list[int], Any]:
    """应用偏差缓解方法"""
    if method == "threshold_optimizer":
        return apply_threshold_optimizer(y_true, y_score, sensitive_attribute, constraints)
    elif method == "reject_option":
        return apply_reject_option_classification(y_score)
    elif method == "exponentiated_gradient":
        return apply_exponentiated_gradient_method(y_true, y_score)
    else:
        y_pred = [1 if s > 0.5 else 0 for s in y_score]
        return y_pred, None


def apply_threshold_optimizer(
    y_true: list[int],
    y_score: list[float],
    sensitive_attribute: list[str],
    constraint: str = "demographic_parity",
) -> tuple[list[int], Any]:
    """阈值优化器方法"""
    attr_groups: dict[str, list[float]] = {}
    for score, attr in zip(y_score, sensitive_attribute):
        if attr not in attr_groups:
            attr_groups[attr] = []
        attr_groups[attr].append(score)

    thresholds = {}
    for attr, scores in attr_groups.items():
        median_score = np.median(scores)
        thresholds[attr] = median_score

    y_pred = []
    for score, attr in zip(y_score, sensitive_attribute):
        threshold = thresholds.get(attr, 0.5)
        y_pred.append(1 if score >= threshold else 0)

    class ThresholdOptimizerMitigator:
        def __init__(self, thresholds_dict: dict):
            self.thresholds = thresholds_dict
            self.method = "threshold_optimizer"

    return y_pred, ThresholdOptimizerMitigator(thresholds)


def apply_reject_option_classification(y_score: list[float]) -> tuple[list[int], Any]:
    """拒绝选项分类方法"""
    uncertainty_threshold = 0.1
    y_pred = []
    for score in y_score:
        if abs(score - 0.5) < uncertainty_threshold:
            y_pred.append(0)
        else:
            y_pred.append(1 if score > 0.5 else 0)

    class RejectOptionMitigator:
        def __init__(self, threshold: float):
            self.threshold = threshold
            self.method = "reject_option"

    return y_pred, RejectOptionMitigator(uncertainty_threshold)


def apply_exponentiated_gradient_method(
    y_true: list[int],
    y_score: list[float],
) -> tuple[list[int], Any]:
    """指数梯度方法"""
    y_pred = [1 if s > 0.5 else 0 for s in y_score]

    class ExponentiatedGradientMitigator:
        def __init__(self):
            self.method = "exponentiated_gradient"

    return y_pred, ExponentiatedGradientMitigator()


def get_group_statistics(y_true: list[int], y_pred: list[int], sensitive_attribute: list[str]) -> dict[str, dict[str, float]]:
    """获取各组统计信息"""
    attr_groups: dict[str, tuple[list[int], list[int]]] = {}
    for true, pred, attr in zip(y_true, y_pred, sensitive_attribute):
        if attr not in attr_groups:
            attr_groups[attr] = ([], [])
        attr_groups[attr][0].append(true)
        attr_groups[attr][1].append(pred)

    stats = {}
    for attr, (true, pred) in attr_groups.items():
        true, pred = np.array(true), np.array(pred)

        tp = np.sum((true == 1) & (pred == 1))
        tn = np.sum((true == 0) & (pred == 0))
        fp = np.sum((true == 0) & (pred == 1))
        fn = np.sum((true == 1) & (pred == 0))

        stats[attr] = {
            "group_size": len(true),
            "positive_rate": float(np.mean(pred)),
            "true_positive_rate": float(tp / (tp + fn + 1e-10)),
            "true_negative_rate": float(tn / (tn + fp + 1e-10)),
            "false_positive_rate": float(fp / (fp + tn + 1e-10)),
            "false_negative_rate": float(fn / (fn + tp + 1e-10)),
            "accuracy": float((tp + tn) / (tp + tn + fp + fn + 1e-10)),
        }

    return stats


def generate_fairness_report(
    y_true: list[int],
    y_pred: list[int],
    sensitive_attribute: list[str],
) -> str:
    """生成公平性报告"""
    metrics = calculate_fairness_metrics(y_true, y_pred, sensitive_attribute)
    group_stats = get_group_statistics(y_true, y_pred, sensitive_attribute)

    report = ["# 公平性分析报告", ""]
    report.append("## 公平性指标")
    for metric, value in metrics.items():
        report.append(f"- **{metric}**: {value:.4f}")

    report.append("")
    report.append("## 分组统计")
    for group, stats in group_stats.items():
        report.append(f"### {group}组")
        for stat, value in stats.items():
            report.append(f"- {stat}: {value:.4f}")
        report.append("")

    return "\n".join(report)
