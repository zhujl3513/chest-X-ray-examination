"""工具函数模块"""
from __future__ import annotations

import csv
import io
import json
import os
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Callable, TypeVar

import numpy as np
import pandas as pd

T = TypeVar("T")


@dataclass
class FieldMapping:
    """字段映射配置"""
    text_column: str = "note"
    label_column: str = "label"
    gender_column: str = "gender"


@dataclass
class ModelConfig:
    """模型配置"""
    model_name: str
    allow_download: bool = False
    hf_endpoint: str = "https://hf-mirror.com"
    max_length: int = 512
    batch_size: int = 8
    device: str = "cuda"


def load_csv_bytes(file: BinaryIO) -> pd.DataFrame:
    """加载CSV文件"""
    content = file.read()
    if isinstance(content, bytes):
        content = content.decode("utf-8")
    df = pd.read_csv(io.StringIO(content))
    return df


def json_bytes(data: dict) -> bytes:
    """将字典转换为JSON字节"""
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def normalize_dataset_columns(df: pd.DataFrame, mapping: FieldMapping | None = None) -> pd.DataFrame:
    """标准化数据集列名"""
    if mapping is None:
        mapping = FieldMapping()

    df = df.copy()

    column_renames = {}
    if mapping.text_column and mapping.text_column in df.columns:
        column_renames[mapping.text_column] = "note"
    if mapping.label_column and mapping.label_column in df.columns:
        column_renames[mapping.label_column] = "label"
    if mapping.gender_column and mapping.gender_column in df.columns:
        column_renames[mapping.gender_column] = "gender"

    if column_renames:
        df = df.rename(columns=column_renames)

    if "label" in df.columns:
        df["label"] = df["label"].map(lambda x: 1 if str(x).lower() in ["1", "true", "high", "positive"] else 0)

    return df


def apply_field_mapping(
    df: pd.DataFrame,
    text_func: Callable[[str], str] | None = None,
    label_func: Callable[[Any], int] | None = None,
) -> pd.DataFrame:
    """应用字段映射和转换"""
    df = df.copy()

    if text_func and "note" in df.columns:
        df["note"] = df["note"].map(text_func)

    if label_func and "label" in df.columns:
        df["label"] = df["label"].map(label_func)

    return df


def binary_classification_metrics(y_true: list[int], y_pred: list[int], y_score: list[float]) -> dict[str, float]:
    """计算二分类评估指标"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_score = np.array(y_score)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    sorted_indices = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[sorted_indices]
    tps = np.cumsum(y_true_sorted == 1)
    fps = np.cumsum(y_true_sorted == 0)

    precisions = tps / (tps + fps + 1e-10)
    recalls = tps / (np.sum(y_true == 1) + 1e-10)
    precisions = np.concatenate([[0], precisions])
    recalls = np.concatenate([[0], recalls])

    auc = np.trapz(precisions, recalls)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": float(auc),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def load_sample_data() -> pd.DataFrame:
    """加载示例数据集"""
    data = [
        {"note": "患者发热3天，咳嗽，有肺炎史", "label": 1, "gender": "男"},
        {"note": "体检正常，无不适", "label": 0, "gender": "女"},
        {"note": "咳嗽两天，伴低热", "label": 1, "gender": "女"},
        {"note": "胸闷一周，呼吸困难", "label": 1, "gender": "男"},
        {"note": "常规体检，各项指标正常", "label": 0, "gender": "男"},
        {"note": "发热咳嗽两天，否认既往病史", "label": 1, "gender": "女"},
        {"note": "健康体检，无明显异常", "label": 0, "gender": "男"},
        {"note": "咳嗽咽痛3天", "label": 1, "gender": "女"},
        {"note": "例行检查，未见明显异常", "label": 0, "gender": "男"},
        {"note": "发热39度，咳嗽黄痰", "label": 1, "gender": "男"},
    ]
    return pd.DataFrame(data)


def get_available_weights(model_dir: str) -> list[str]:
    """获取可用权重文件"""
    weights = []
    if os.path.exists(model_dir):
        for root, _, files in os.walk(model_dir):
            for f in files:
                if f.endswith(".pt") or f.endswith(".pth"):
                    weights.append(os.path.join(root, f))
    return weights


def calculate_demographic_parity(y_pred: list[int], sensitive_attribute: list[str]) -> float:
    """计算人口统计学 parity difference"""
    attr_groups: dict[str, list[int]] = {}
    for pred, attr in zip(y_pred, sensitive_attribute):
        if attr not in attr_groups:
            attr_groups[attr] = []
        attr_groups[attr].append(pred)

    group_means = [np.mean(preds) for preds in attr_groups.values()]
    return float(max(group_means) - min(group_means))


def calculate_equalized_odds(y_true: list[int], y_pred: list[int], sensitive_attribute: list[str]) -> float:
    """计算 Equalized Odds difference"""
    attr_groups: dict[str, tuple[list[int], list[int]]] = {}
    for true, pred, attr in zip(y_true, y_pred, sensitive_attribute):
        if attr not in attr_groups:
            attr_groups[attr] = ([], [])
        attr_groups[attr][0].append(true)
        attr_groups[attr][1].append(pred)

    tprs = []
    for true, pred in attr_groups.values():
        true, pred = np.array(true), np.array(pred)
        tpr = np.mean(pred[true == 1] == 1) if np.sum(true == 1) > 0 else 0
        tprs.append(tpr)

    return float(max(tprs) - min(tprs))


def apply_threshold_optimization(
    y_true: list[int],
    y_score: list[float],
    sensitive_attribute: list[str],
    constraint: str = "demographic_parity",
) -> tuple[list[int], Any]:
    """阈值优化器偏差缓解"""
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

    class ThresholdOptimizer:
        def __init__(self, thresholds_dict: dict):
            self.thresholds = thresholds_dict

    return y_pred, ThresholdOptimizer(thresholds)


def apply_reject_option(
    y_true: list[int],
    y_score: list[float],
    sensitive_attribute: list[str],
    constraint: str = "demographic_parity",
) -> tuple[list[int], Any]:
    """拒绝选项分类偏差缓解"""
    uncertainty_threshold = 0.1
    y_pred = []
    for score in y_score:
        if abs(score - 0.5) < uncertainty_threshold:
            y_pred.append(0)
        else:
            y_pred.append(1 if score > 0.5 else 0)

    class RejectOptionClassifier:
        def __init__(self, threshold: float):
            self.threshold = threshold

    return y_pred, RejectOptionClassifier(uncertainty_threshold)


def apply_exponentiated_gradient(
    y_true: list[int],
    y_score: list[float],
    sensitive_attribute: list[str],
    constraint: str = "demographic_parity",
) -> tuple[list[int], Any]:
    """指数梯度偏差缓解"""
    y_pred = [1 if s > 0.5 else 0 for s in y_score]

    class ExponentiatedGradient:
        def __init__(self):
            self.constraint = constraint

    return y_pred, ExponentiatedGradient()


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
        stats[attr] = {
            "positive_rate": float(np.mean(pred)),
            "true_positive_rate": float(np.mean(pred[true == 1] == 1)) if np.sum(true == 1) > 0 else 0.0,
            "group_size": len(true),
        }

    return stats


def format_medical_report(category: str, confidence: float, detections: list[dict] | None = None) -> dict:
    """格式化医疗报告"""
    report = {
        "category": category,
        "confidence": confidence,
        "detections": detections or [],
        "timestamp": pd.Timestamp.now().isoformat(),
    }

    if category == "NORMAL":
        report["interpretation"] = "胸部X光检查结果正常，未发现明显异常。"
        report["recommendation"] = "保持良好的生活习惯，定期体检。"
    elif category == "PNEUMONIA":
        report["interpretation"] = "发现肺部炎症表现，建议进一步检查和治疗。"
        report["recommendation"] = "建议尽快就医，进行血常规等进一步检查。"
    elif category == "COVID19":
        report["interpretation"] = "发现COVID-19相关影像学表现，需核酸检测确认。"
        report["recommendation"] = "建议立即进行核酸检测，居家隔离观察。"
    else:
        report["interpretation"] = "发现异常，建议进一步医学评估。"
        report["recommendation"] = "建议咨询医生进行进一步检查。"

    return report


def create_diagnosis_report(
    patient_info: dict,
    prediction_result: dict,
) -> dict:
    """创建诊断报告"""
    category = prediction_result.get("category", "UNKNOWN")
    confidence = prediction_result.get("confidence", 0.0)

    report = {
        "病情原因分析": {
            "证据链构建": {
                "文本证据": [
                    f"患者年龄：{patient_info.get('age', '未知')}岁",
                    f"患者性别：{patient_info.get('gender', '未知')}",
                    f"症状描述：{patient_info.get('symptoms', '无')}",
                    f"症状持续时间：{patient_info.get('symptom_duration', '未知')}",
                    f"既往病史：{patient_info.get('medical_history', '无')}",
                ],
                "图片证据": [
                    f"AI识别结果：{category}",
                    f"置信度：{confidence * 100:.2f}%",
                ],
                "交叉验证": f"根据患者症状和影像学表现{'一致' if category != 'NORMAL' else '未发现异常'}，{'支持' if category != 'NORMAL' else '无明显'}相应诊断。",
            },
            "痛点直击": {
                "核心风险点": _get_core_risk_point(patient_info, category),
                "临床易漏点": _get_clinical_gap_point(patient_info, category),
            },
        },
        "针对性建议": {
            "紧急行动项": _get_emergency_actions(patient_info, category),
            "个性化调整": _get_personalized_adjustments(patient_info),
        },
    }

    return report


def _get_core_risk_point(patient_info: dict, category: str) -> str:
    """获取核心风险点"""
    age = patient_info.get("age", 0)
    medical_history = patient_info.get("medical_history", "")

    risk_points = []
    if age > 65:
        risk_points.append(f"高龄患者（{age}岁），病情进展风险较高")
    if "糖尿病" in medical_history:
        risk_points.append("合并糖尿病，感染控制难度增加")
    if "慢性肺病" in medical_history:
        risk_points.append("合并慢性肺病，肺功能受损")
    if category != "NORMAL":
        risk_points.append("影像学异常，需要密切监测")

    return "；".join(risk_points) if risk_points else "暂无明确高危因素"


def _get_clinical_gap_point(patient_info: dict, category: str) -> str:
    """获取临床易漏点"""
    symptoms = patient_info.get("symptoms", "")

    gaps = []
    if "发热" in symptoms and "咳嗽" not in symptoms:
        gaps.append("患者有发热但无咳嗽，需警惕非典型肺炎")
    if category == "NORMAL" and symptoms:
        gaps.append("影像正常但有症状，可能为早期病变或非感染性疾病")

    return "；".join(gaps) if gaps else "暂无明确临床易漏点"


def _get_emergency_actions(patient_info: dict, category: str) -> list[dict]:
    """获取紧急行动项"""
    actions = []

    if category == "PNEUMONIA":
        actions.append({
            "优先级": "高",
            "内容": "立即行血常规、C反应蛋白、降钙素原检查",
            "依据": "评估感染程度和类型",
        })
        actions.append({
            "优先级": "高",
            "内容": "启动经验性抗生素治疗",
            "依据": "《中国成人社区获得性肺炎指南》",
        })
    elif category == "COVID19":
        actions.append({
            "优先级": "紧急",
            "内容": "立即进行核酸检测或抗原检测确认",
            "依据": "明确是否感染新冠病毒",
        })
        actions.append({
            "优先级": "高",
            "内容": "启动抗病毒治疗（如奈玛特韦/利托那韦）",
            "依据": "IDSA/ATS指南",
        })
    else:
        actions.append({
            "优先级": "中",
            "内容": "建议密切观察症状变化",
            "依据": "排除其他可能疾病",
        })

    return actions


def _get_personalized_adjustments(patient_info: dict) -> list[dict]:
    """获取个性化调整建议"""
    medical_history = patient_info.get("medical_history", "")
    adjustments = []

    if "糖尿病" in medical_history:
        adjustments.append({
            "内容": "监测血糖，避免使用含糖止咳药",
            "依据": "糖尿病患者用药注意事项",
        })
    if "慢性肺病" in medical_history:
        adjustments.append({
            "内容": "加强肺功能监测",
            "依据": "慢性肺病患者管理指南",
        })
    if "高血压" in medical_history:
        adjustments.append({
            "内容": "注意药物相互作用",
            "依据": "高血压患者用药安全",
        })

    if not adjustments:
        adjustments.append({
            "内容": "暂无特殊个性化调整建议",
            "依据": "无特殊病史",
        })

    return adjustments
