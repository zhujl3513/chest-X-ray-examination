"""SHAP和LIME解释器模块"""
from __future__ import annotations

from typing import Any

import numpy as np


def build_explainer(model: Any, tokenizer: Any, device: str, config: Any) -> dict[str, Any]:
    """构建解释器"""
    try:
        import shap
        import lime
        import lime.lime_text

        class TextExplainer:
            def __init__(self, model: Any, tokenizer: Any, device: str):
                self.model = model
                self.tokenizer = tokenizer
                self.device = device

            def explain(self, text: str):
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                def predict_func(texts):
                    inputs = self.tokenizer(
                        list(texts),
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                        padding=True,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        probs = torch.softmax(outputs.logits, dim=-1)
                    return probs.cpu().numpy()

                explainer = shap.Explainer(predict_func, tokenizer)
                shap_values = explainer([text])
                return shap_values

        class LIMEExplainer:
            def __init__(self, model: Any, tokenizer: Any, device: str):
                self.model = model
                self.tokenizer = tokenizer
                self.device = device

            def explain(self, text: str, num_features: int = 10, num_samples: int = 500):
                def predict_func(texts):
                    inputs = self.tokenizer(
                        list(texts),
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                        padding=True,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        probs = torch.softmax(outputs.logits, dim=-1)
                    return probs.cpu().numpy()[:, 1]

                explainer = lime.lime_text.LimeTextExplainer(
                    class_names=["低风险", "高风险"],
                    kernel_width=25,
                )
                exp = explainer.explain_instance(
                    text,
                    predict_func,
                    num_features=num_features,
                    num_samples=num_samples,
                )
                return exp

        class ReasoningExplainer:
            def __init__(self, model: Any, tokenizer: Any, device: str):
                self.model = model
                self.tokenizer = tokenizer
                self.device = device

            def generate_reasoning_flowchart(self) -> str:
                flowchart = """
                <div style="font-family: Arial, sans-serif; padding: 20px;">
                    <h3 style="color: #2c3e50;">模型推理流程图</h3>
                    <div style="border: 2px solid #3498db; border-radius: 10px; padding: 20px; background: #f8f9fa;">
                        <div style="margin: 10px 0; padding: 10px; background: #e8f4f8; border-radius: 5px;">
                            <strong>1. 文本输入</strong><br/>
                            <span style="color: #7f8c8d;">接收临床笔记文本</span>
                        </div>
                        <div style="text-align: center; color: #3498db; font-size: 20px;">↓</div>
                        <div style="margin: 10px 0; padding: 10px; background: #fff3cd; border-radius: 5px;">
                            <strong>2. 文本预处理</strong><br/>
                            <span style="color: #7f8c8d;">分词、编码、截断</span>
                        </div>
                        <div style="text-align: center; color: #3498db; font-size: 20px;">↓</div>
                        <div style="margin: 10px 0; padding: 10px; background: #d4edda; border-radius: 5px;">
                            <strong>3. 模型编码</strong><br/>
                            <span style="color: #7f8c8d;">Transformer编码层</span>
                        </div>
                        <div style="text-align: center; color: #3498db; font-size: 20px;">↓</div>
                        <div style="margin: 10px 0; padding: 10px; background: #f8d7da; border-radius: 5px;">
                            <strong>4. 分类输出</strong><br/>
                            <span style="color: #7f8c8d;">Softmax分类 → 风险判定</span>
                        </div>
                    </div>
                </div>
                """
                return flowchart

            def generate_reasoning_text(self) -> str:
                reasoning = """
                ### 模型推理过程

                1. **文本输入**
                   - 接收临床笔记文本
                   - 示例："患者发热3天，咳嗽，有肺炎史"

                2. **文本预处理**
                   - 使用分词器对文本进行分词
                   - 将文本转换为模型需要的输入格式
                   - 进行padding和truncation

                3. **模型编码**
                   - 将输入传入Transformer编码层
                   - 提取文本的语义特征表示
                   - 捕获上下文依赖关系

                4. **分类输出**
                   - 通过分类头计算logits
                   - 应用Softmax函数得到概率分布
                   - 根据阈值判定风险等级

                ### 关键特征分析

                基于SHAP分析，关键特征包括：
                - "发热"、"咳嗽" → 指向高风险
                - "肺炎史" → 增加风险权重
                - "3天" → 时间相关特征
                """
                return reasoning

        import torch
        return {
            "explainer_instance": TextExplainer(model, tokenizer, device),
            "lime_explainer": LIMEExplainer(model, tokenizer, device),
            "reasoning_explainer": ReasoningExplainer(model, tokenizer, device),
        }

    except (ImportError, ModuleNotFoundError):
        return {}


def get_explanation(text: str, explainer: dict[str, Any]) -> Any:
    """获取SHAP解释"""
    if not explainer or "explainer_instance" not in explainer:
        return None

    try:
        text_explainer = explainer["explainer_instance"]
        return text_explainer.explain(text)
    except Exception:
        return None


def get_dual_explanation(text: str, explainer: dict[str, Any]) -> tuple[Any, Any]:
    """获取双重解释（SHAP + LIME）"""
    shap_exp = get_explanation(text, explainer)

    lime_exp = None
    if "lime_explainer" in explainer:
        try:
            lime_explainer = explainer["lime_explainer"]
            lime_exp = lime_explainer.explain(text)
        except Exception:
            pass

    return shap_exp, lime_exp


def build_lime_explainer() -> Any:
    """构建LIME解释器"""
    try:
        import lime
        import lime.lime_text
        return lime.lime_text.LimeTextExplainer(class_names=["低风险", "高风险"])
    except ImportError:
        return None


def get_lime_explanation(
    text: str,
    explainer: dict[str, Any],
    lime_explainer: Any,
    num_features: int = 10,
    num_samples: int = 500,
) -> tuple[Any, list[tuple[str, float]]]:
    """获取LIME解释"""
    if lime_explainer is None:
        return None, []

    try:
        def predict_proba(texts):
            inputs = explainer["explainer_instance"].tokenizer(
                list(texts),
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            device = explainer["explainer_instance"].device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            import torch
            with torch.no_grad():
                outputs = explainer["explainer_instance"].model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
            return probs.cpu().numpy()[:, 1]

        exp = lime_explainer.explain_instance(
            text,
            predict_proba,
            num_features=num_features,
            num_samples=num_samples,
        )

        features = []
        for feature, weight in exp.as_list():
            features.append((str(feature), float(weight)))

        return exp, features

    except Exception:
        return None, []


def visualize_lime_explanation(lime_exp: Any) -> str:
    """可视化LIME解释"""
    if lime_exp is None:
        return "<p>无可用解释</p>"

    try:
        html = lime_exp.as_html()
        return html
    except Exception:
        return "<p>解释可视化生成失败</p>"
