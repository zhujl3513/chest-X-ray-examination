"""模型预测模块"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils import ModelConfig


def load_model_and_tokenizer(config: ModelConfig) -> tuple[Any | None, Any | None, str]:
    """加载模型和分词器"""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path = config.model_name

    if not os.path.exists(model_path):
        return None, None, device

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        model.to(device)
        model.eval()
        return model, tokenizer, device
    except Exception:
        return None, None, device


def predict(text: str, model: Any, tokenizer: Any, device: str) -> tuple[int, np.ndarray]:
    """预测文本类别"""
    if model is None or tokenizer is None:
        return _rule_based_predict(text)

    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)

        probs = probs.cpu().numpy()[0]
        pred = int(np.argmax(probs))
        return pred, probs

    except Exception:
        return _rule_based_predict(text)


def _rule_based_predict(text: str) -> tuple[int, np.ndarray]:
    """基于规则的预测（备用）"""
    high_risk_keywords = [
        "发热", "咳嗽", "肺炎", "感染", "病毒", "细菌",
        "呼吸困难", "胸闷", "气短", "咳痰", "黄痰",
        "新冠", "COVID", "阳性", "确诊", "隔离",
    ]

    low_risk_keywords = [
        "正常", "健康", "体检", "无异常", "无不适",
        "良好", "通过", "未见异常", "一切正常",
    ]

    text_lower = text.lower()

    high_score = sum(1 for kw in high_risk_keywords if kw in text)
    low_score = sum(1 for kw in low_risk_keywords if kw in text)

    if high_score > low_score:
        return 1, np.array([0.3, 0.7])
    elif low_score > high_score:
        return 0, np.array([0.7, 0.3])
    else:
        return 0, np.array([0.5, 0.5])


def batch_predict(texts: list[str], model: Any, tokenizer: Any, device: str) -> list[tuple[int, np.ndarray]]:
    """批量预测"""
    results = []
    for text in texts:
        pred, prob = predict(text, model, tokenizer, device)
        results.append((pred, prob))
    return results


def get_model_info(model: Any) -> dict[str, Any]:
    """获取模型信息"""
    if model is None:
        return {
            "available": False,
            "model_type": "rule_based",
            "parameters": 0,
        }

    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        return {
            "available": True,
            "model_type": model.__class__.__name__,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        }
    except Exception:
        return {
            "available": False,
            "model_type": "unknown",
            "parameters": 0,
        }
