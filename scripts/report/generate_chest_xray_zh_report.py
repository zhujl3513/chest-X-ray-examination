#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Detector-first Chinese chest X-ray report generation.

The normal path uses structured detector JSON as the patient-specific imaging
fact source, optionally augments the wording and recommendations with pneumonia
RAG, and then lets a Chinese text model write the report. A VLM is loaded only
when detector evidence is missing, weak, or explicitly forced. If generation
fails quality gates, the final user-facing text is blocked instead of being
replaced by a non-model template.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
import time
import gc
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.8")

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
except Exception:  # pragma: no cover - optional runtime dependency
    HuggingFaceEmbeddings = None
    FAISS = None


DEFAULT_IMAGE_PATH = Path(r"C:\Users\46523\Desktop\6.png")
DEFAULT_MEDGEMMA_DIR = Path(os.environ.get("BIYESHEJI_MEDGEMMA_DIR", r"E:\medgemma-1.5-4b-it"))
DEFAULT_QWEN_CANDIDATES = tuple(
    Path(p.strip())
    for p in os.environ.get(
        "BIYESHEJI_QWEN_CANDIDATES",
        r"E:\Qwen2.5-0.5B-Instruct;E:\Qwen3.5-4B;E:\Qwen3.5-2B;E:\Qwopus3.5-9B-v3.5",
    ).split(";")
    if p.strip()
)
DEFAULT_QWEN_DIR = next((path for path in DEFAULT_QWEN_CANDIDATES if path.exists()), DEFAULT_QWEN_CANDIDATES[-1])
DEFAULT_QWEN_VL_DIR = Path(os.environ.get("BIYESHEJI_QWEN_VL_DIR", r"E:\千问3-VL-4B-Instruct"))
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT / "ultralytics") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("BIYESHEJI_REPORT_OUTPUT_ROOT", str(_PROJECT_ROOT / "runs" / "vlm_reports")))
REPORT_STYLE_PROMPT_PATH = _PROJECT_ROOT / "docs" / "prompts" / "肺炎诊断提示词1.md"
REPORT_STYLE_PROMPT_EN_PATH = _PROJECT_ROOT / "docs" / "prompts" / "pneumonia_diagnosis_prompt_en.md"
DEFAULT_RAG_DB_PATH = _PROJECT_ROOT / "scripts" / "report" / "knowledge" / "medical_rag_faiss_db_pneumonia_lit_zhscope_fast_20260502"
DEFAULT_EMBEDDING_MODEL_DIR = Path(os.environ.get("BIYESHEJI_EMBEDDING_MODEL_DIR", r"E:\bge-base-zh-v1.5"))
DEFAULT_YOLO_LOW_CONF_THRESHOLD = 0.35
DEFAULT_VLM_SKIP_MIN_CONFIDENCE = 0.55
DEFAULT_AUTO_MAX_NEW_TOKENS_CAP = 0
DEFAULT_STAGE1_AUTO_MAX_NEW_TOKENS_CAP = 0
DEFAULT_CONTEXT_FALLBACK_MAX_NEW_TOKENS = 8192
DEFAULT_RAG_TOP_K = 5
DEFAULT_RAG_MAX_CONTEXT_CHARS = 3200
OUT_OF_SCOPE_REFUSAL_ZH = (
    "# 胸部X线医学综合报告\n\n"
    "## 范围限制\n"
    "- 抱歉，本系统仅用于肺炎相关的胸部影像检测、肺炎诊断辅助、风险提示、随访建议和中文医学报告生成。\n"
    "- 当前问题不属于肺炎相关范围，因此不作回答。"
)
OUT_OF_SCOPE_REFUSAL_EN = (
    "# Chest X-ray Medical Report\n\n"
    "## Scope Limit\n"
    "- Sorry, this system only supports pneumonia-related chest imaging detection, pneumonia decision support, risk notes, follow-up suggestions, and medical report generation.\n"
    "- The current request is outside that scope, so no answer is provided."
)
PNEUMONIA_SCOPE_KEYWORDS = (
    "肺炎",
    "肺部感染",
    "胸片",
    "胸部x线",
    "胸部x光",
    "胸部ct",
    "影像报告",
    "医学报告",
    "xray",
    "x-ray",
    "cxr",
    "chest",
    "pneumonia",
    "consolidation",
    "infiltrate",
    "opacity",
    "磨玻璃",
    "实变",
    "浸润",
    "高密度影",
    "感染",
    "咳嗽",
    "发热",
    "咳痰",
    "气促",
    "呼吸困难",
    "血氧",
    "crp",
    "pct",
    "白细胞",
)
STAGE2_BAD_OUTPUT_STRINGS = (
    "<think>",
    "</think>",
    "Thinking",
    "Reasoning",
    "Analysis",
    "Constraint",
    "Quality Gate",
    "Self-Correction",
    "Based on",
    "JSON",
    "```",
    "我需要",
    "让我",
    "首先",
    "步骤",
    "思考过程",
)
MEDGEMMA_DETECTION_CAPABILITY_NOTE = (
    "本地MedGemma 1.5模型卡包含胸片解剖/发现的bounding-box localization评测，"
    "但当前系统不把MedGemma当作带校准置信度的YOLO式检测器；"
    "仅在YOLO缺失或低置信度时作为全图视觉复核和文字定位助手。"
)
MEDGEMMA_DETECTION_CAPABILITY_NOTE_EN = (
    "The local MedGemma 1.5 model card includes bounding-box localization evaluations "
    "for chest X-ray anatomy/findings, but this pipeline does not treat MedGemma as a "
    "YOLO-style calibrated detector. When YOLO is missing or low-confidence, MedGemma "
    "is used only for real full-image visual review and text localization."
)

CLASS_CN_MAP = {
    "Aortic Enlargement": "主动脉增宽",
    "Atelectasis": "肺不张",
    "Calcification": "钙化灶",
    "Cardiomegaly": "心影增大",
    "Consolidation": "肺实变",
    "ILD": "间质性肺病样改变",
    "Infiltration": "浸润影",
    "Interstitial Lung Disease": "间质性肺病样改变",
    "Lung Opacity": "肺部高密度影",
    "Nodule/Mass": "结节或肿块",
    "Other Lesion": "其他病灶",
    "Pleural Effusion": "胸腔积液",
    "Pleural Thickening": "胸膜增厚",
    "Pneumonia": "肺炎",
    "Pneumothorax": "气胸",
    "Pulmonary Fibrosis": "肺纤维化",
}
CLASS_EN_MAP = {
    "Aortic Enlargement": "aortic enlargement",
    "Atelectasis": "atelectatic opacity",
    "Calcification": "calcification",
    "Cardiomegaly": "cardiac enlargement",
    "Consolidation": "focal air-space consolidation",
    "ILD": "interstitial lung disease pattern",
    "Infiltration": "focal infiltrative opacity",
    "Lung Opacity": "focal pulmonary opacity",
    "Nodule/Mass": "nodule or mass-like opacity",
    "Other lesion": "non-specific abnormal opacity",
    "Pleural Effusion": "pleural effusion",
    "Pleural Thickening": "pleural thickening",
    "Pneumothorax": "pneumothorax",
    "Pulmonary Fibrosis": "pulmonary fibrotic change",
    "Pneumonia": "pneumonia-related opacity",
}

PNEUMONIA_RELATED_CLASSES = {"Atelectasis", "Consolidation", "Infiltration", "Lung Opacity", "Pleural Effusion", "Pneumonia"}
_RAG_EMBEDDINGS_CACHE: dict[tuple[str, str], Any] = {}
_RAG_VECTORSTORE_CACHE: dict[tuple[str, str], Any] = {}


def normalize_report_language(report_language: str | None) -> str:
    return "en" if str(report_language or "").strip().lower() == "en" else "zh"


def medgemma_detection_capability_note(report_language: str = "zh") -> str:
    return MEDGEMMA_DETECTION_CAPABILITY_NOTE_EN if normalize_report_language(report_language) == "en" else MEDGEMMA_DETECTION_CAPABILITY_NOTE


def _positive_bool_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "y", "positive", "pneumonia_positive", "阳性", "是", "有"}:
        return True
    if raw in {"0", "false", "no", "n", "negative", "阴性", "否", "无"}:
        return False
    return None


def pneumonia_positive_context(patient_info: dict[str, Any] | None, report_language: str = "zh") -> dict[str, Any]:
    """User-provided pneumonia-positive labels are context, not localization facts."""
    report_language = normalize_report_language(report_language)
    if not isinstance(patient_info, dict) or not patient_info:
        return {"positive": False, "label": "", "source": "", "text": ""}

    explicit_value: bool | None = None
    for key in (
        "known_pneumonia_positive",
        "pneumonia_positive",
        "ground_truth_pneumonia_positive",
        "pneumonia_label_positive",
    ):
        if key in patient_info:
            explicit_value = _positive_bool_value(patient_info.get(key))
            if explicit_value is not None:
                break

    label_values = [
        str(patient_info.get(key, "") or "").strip()
        for key in (
            "known_diagnosis",
            "diagnosis",
            "clinical_diagnosis",
            "case_label",
            "ground_truth_label",
            "dataset_label",
            "user_context",
            "case_context",
        )
    ]
    label_text = "；".join(value for value in label_values if value)
    lower_label = label_text.lower()
    negated = any(token in label_text for token in ("排除肺炎", "非肺炎", "无肺炎", "未见肺炎")) or any(
        token in lower_label for token in ("not pneumonia", "non-pneumonia", "pneumonia negative")
    )
    inferred_positive = ("肺炎" in label_text or "pneumonia" in lower_label) and not negated
    positive = bool(explicit_value) if explicit_value is not None else bool(inferred_positive)
    if not positive:
        return {"positive": False, "label": label_text, "source": "", "text": ""}

    source = str(patient_info.get("known_diagnosis_source") or patient_info.get("label_source") or "user_provided_context").strip()
    label = label_text or ("肺炎阳性" if report_language == "zh" else "pneumonia positive")
    if report_language == "en":
        text = (
            f"Upstream case label: {label}. This is a real user-provided case context and may be used as a disease prior, "
            "but it is not a lesion-localization fact. Do not invent location, extent, severity, complications, bbox, confidence, "
            "dates, treatment, or patient details from this label."
        )
    else:
        text = (
            f"上游病例标签：{label}。这是用户提供的真实病例背景，可作为肺炎阳性先验；"
            "但它不是影像定位事实，不能据此编造病灶部位、范围、严重程度、并发症、bbox、置信度、日期、治疗方案或患者资料。"
        )
    return {"positive": True, "label": label, "source": source, "text": text}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a detailed chest X-ray report from an image.")
    parser.add_argument("--image-path", default=str(DEFAULT_IMAGE_PATH))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--stage2-device-index", type=int, default=-1, help="Optional separate CUDA device for the Stage2 text model; -1 uses --device-index.")
    parser.add_argument("--medgemma-dir", default=str(DEFAULT_MEDGEMMA_DIR))
    parser.add_argument("--medgemma-lora-path", default="", help="Optional MedGemma LoRA adapter path for Stage1.")
    parser.add_argument("--qwen-dir", default=str(DEFAULT_QWEN_DIR))
    parser.add_argument("--stage1-qwen-dir", default=str(DEFAULT_QWEN_VL_DIR))
    parser.add_argument("--stage2-qwen-dir", default="")
    parser.add_argument("--stage1-model", choices=["medgemma", "qwen"], default="medgemma")
    parser.add_argument("--stage2-model", choices=["qwen", "none"], default="qwen")
    parser.add_argument("--vlm-trigger-policy", choices=["auto", "always", "never"], default="auto", help="auto skips VLM when detector JSON is trusted; always forces VLM; never uses detector/RAG/text path only.")
    parser.add_argument("--vlm-skip-min-confidence", type=float, default=DEFAULT_VLM_SKIP_MIN_CONFIDENCE, help="In auto mode, trusted detector top confidence at or above this value skips VLM.")
    parser.add_argument("--report-language", choices=["zh", "en"], default="zh")
    parser.add_argument("--load-mode", choices=["4bit", "8bit", "bf16", "fp16"], default="4bit")
    parser.add_argument("--stage1-max-new-tokens", type=int, default=0, help="Use 0 or a negative value for auto context-budget generation.")
    parser.add_argument("--stage2-max-new-tokens", type=int, default=0, help="Use 0 or a negative value for auto context-budget generation.")
    parser.add_argument("--auto-max-new-tokens-cap", type=int, default=DEFAULT_AUTO_MAX_NEW_TOKENS_CAP)
    parser.add_argument("--stage1-auto-max-new-tokens-cap", type=int, default=DEFAULT_STAGE1_AUTO_MAX_NEW_TOKENS_CAP)
    parser.add_argument("--enable-rag", action=argparse.BooleanOptionalAction, default=True, help="Retrieve pneumonia-only knowledge snippets for Stage2 report writing.")
    parser.add_argument("--rag-db-path", default=str(DEFAULT_RAG_DB_PATH))
    parser.add_argument("--embedding-model", default=str(DEFAULT_EMBEDDING_MODEL_DIR))
    parser.add_argument("--rag-top-k", type=int, default=DEFAULT_RAG_TOP_K)
    parser.add_argument("--rag-max-context-chars", type=int, default=DEFAULT_RAG_MAX_CONTEXT_CHARS)
    parser.add_argument("--user-query", default="", help="Optional user request text for pneumonia-only scope gating and RAG retrieval.")
    parser.add_argument("--yolo-low-conf-threshold", type=float, default=DEFAULT_YOLO_LOW_CONF_THRESHOLD)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--detections-json", default="", help="Optional YOLO detection JSON string or JSON file path.")
    parser.add_argument("--patient-json", default="", help="Optional patient info JSON string or JSON file path.")
    parser.add_argument("--known-pneumonia-positive", action="store_true", help="Treat this case as user-provided pneumonia-positive context, not as localization evidence.")
    parser.add_argument("--export-reference-template", action="store_true", help="Export deterministic reference text in metadata only.")
    parser.add_argument("--save-raw-model-output", action="store_true", help="Persist raw model generations in JSON metadata.")
    return parser.parse_args()


def ensure_utf8_stdio() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def select_dtype(load_mode: str) -> torch.dtype:
    if load_mode == "bf16":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if load_mode == "fp16":
        return torch.float16 if torch.cuda.is_available() else torch.float32
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def build_quant_config(load_mode: str, compute_dtype: torch.dtype) -> BitsAndBytesConfig | None:
    if not torch.cuda.is_available():
        return None
    if load_mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    if load_mode == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    return None


def cuda_snapshot(device_index: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    device = torch.device(f"cuda:{device_index}")
    props = torch.cuda.get_device_properties(device)
    return {
        "device_index": device_index,
        "device_name": torch.cuda.get_device_name(device),
        "allocated_gib": round(torch.cuda.memory_allocated(device) / 1024**3, 3),
        "reserved_gib": round(torch.cuda.memory_reserved(device) / 1024**3, 3),
        "max_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
        "max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 3),
        "total_gib": round(props.total_memory / 1024**3, 3),
    }


def load_vlm(model_dir: Path, load_mode: str, device_index: int, lora_path: Path | None = None) -> tuple[Any, Any]:
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if lora_path is not None and not lora_path.exists():
        raise FileNotFoundError(f"VLM LoRA adapter not found: {lora_path}")
    compute_dtype = select_dtype(load_mode)
    quant_config = build_quant_config(load_mode, compute_dtype)
    kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": str(model_dir),
        "local_files_only": True,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    else:
        kwargs["dtype"] = compute_dtype
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": device_index}
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(**kwargs).eval()
    if lora_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False).eval()
    return model, processor


def load_text_model(model_dir: Path, load_mode: str, device_index: int) -> tuple[Any, Any]:
    if not model_dir.exists():
        raise FileNotFoundError(f"Text model directory not found: {model_dir}")
    compute_dtype = select_dtype(load_mode)
    quant_config = build_quant_config(load_mode, compute_dtype)
    tokenizer_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "fix_mistral_regex": True,
    }
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), **tokenizer_kwargs)
    except TypeError:
        tokenizer_kwargs.pop("fix_mistral_regex", None)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), **tokenizer_kwargs)
    kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": str(model_dir),
        "local_files_only": True,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    else:
        kwargs["torch_dtype"] = compute_dtype
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": device_index}
    model = AutoModelForCausalLM.from_pretrained(**kwargs).eval()
    return model, tokenizer


def cleanup_model(model: Any | None) -> None:
    if model is not None:
        del model
    gc.collect()
    torch.cuda.empty_cache()


def _context_candidates_from_config(config: Any) -> list[int]:
    candidates: list[int] = []
    if config is None:
        return candidates
    for attr in ("max_position_embeddings", "max_seq_len", "seq_length", "n_positions", "model_max_length"):
        value = getattr(config, attr, None)
        if isinstance(value, int) and 512 <= value < 1_000_000:
            candidates.append(value)
    for nested_attr in ("text_config", "llm_config", "language_config"):
        nested = getattr(config, nested_attr, None)
        candidates.extend(_context_candidates_from_config(nested))
    return candidates


def resolve_generation_budget(
    model: Any,
    tokenizer_or_processor: Any,
    requested_max_new_tokens: int,
    input_token_count: int,
    *,
    auto_cap: int = DEFAULT_AUTO_MAX_NEW_TOKENS_CAP,
    minimum: int = 256,
    margin: int = 64,
) -> int:
    """0/-1 means use the model context budget; auto_cap <= 0 removes the extra cap."""
    if requested_max_new_tokens and requested_max_new_tokens > 0:
        return int(requested_max_new_tokens)

    explicit_cap = int(auto_cap) if auto_cap is not None else DEFAULT_AUTO_MAX_NEW_TOKENS_CAP
    cap = max(explicit_cap, minimum) if explicit_cap > 0 else 0
    context_candidates = _context_candidates_from_config(getattr(model, "config", None))
    model_max_length = getattr(tokenizer_or_processor, "model_max_length", None)
    if isinstance(model_max_length, int) and 512 <= model_max_length < 1_000_000:
        context_candidates.append(model_max_length)
    generation_config = getattr(model, "generation_config", None)
    context_candidates.extend(_context_candidates_from_config(generation_config))

    if context_candidates:
        context_window = max(context_candidates)
        available = max(minimum, context_window - int(input_token_count) - margin)
        return available if cap <= 0 else max(minimum, min(cap, available))
    return DEFAULT_CONTEXT_FALLBACK_MAX_NEW_TOKENS if cap <= 0 else cap


def split_trusted_and_weak_detections(
    detections: list[dict[str, Any]],
    low_conf_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, float]:
    if not detections:
        return [], [], "medgemma_whole_image_review", 0.0
    top_confidence = max(float(item.get("confidence", 0.0) or 0.0) for item in detections)
    if top_confidence < float(low_conf_threshold):
        return [], detections, "medgemma_whole_image_review", top_confidence
    trusted = [item for item in detections if float(item.get("confidence", 0.0) or 0.0) >= float(low_conf_threshold)]
    weak = [item for item in detections if item not in trusted]
    return trusted, weak, "yolo_guided", top_confidence


def detect_blue_candidate_regions(image: Image.Image) -> list[dict[str, Any]]:
    arr = np.asarray(image.convert("RGB"))
    mask = (arr[:, :, 2] > 140) & (arr[:, :, 0] < 90) & (arr[:, :, 1] < 130)
    if int(mask.sum()) < 20:
        return []

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    regions: list[dict[str, Any]] = []
    ys, xs = np.where(mask)
    for start_y, start_x in zip(ys, xs):
        if visited[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        points = []
        while stack:
            y, x = stack.pop()
            points.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(points) < 20:
            continue
        pts = np.asarray(points)
        x1, y1, x2, y2 = int(pts[:, 1].min()), int(pts[:, 0].min()), int(pts[:, 1].max()), int(pts[:, 0].max())
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        regions.append(
            {
                "bbox_xyxy": [x1, y1, x2, y2],
                "center_norm": [round(cx, 3), round(cy, 3)],
                "anatomic_hint": describe_region(cx, cy),
                "note": "蓝色框为检测候选/标注伪影，只用于提示复核位置，不能直接当作病灶。",
            }
        )
    return merge_regions(sorted(regions, key=lambda item: item["bbox_xyxy"][1]), width, height)


def merge_regions(regions: list[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
    if not regions:
        return []
    merged = [regions[0]]
    for region in regions[1:]:
        prev = merged[-1]
        px1, py1, px2, py2 = prev["bbox_xyxy"]
        x1, y1, x2, y2 = region["bbox_xyxy"]
        horizontally_close = min(px2, x2) >= max(px1, x1) - 3
        vertically_close = y1 - py2 <= 14
        if horizontally_close and vertically_close:
            nx1, ny1, nx2, ny2 = min(px1, x1), min(py1, y1), max(px2, x2), max(py2, y2)
            cx = round(((nx1 + nx2) / 2) / width, 3)
            cy = round(((ny1 + ny2) / 2) / height, 3)
            merged[-1] = {
                "bbox_xyxy": [nx1, ny1, nx2, ny2],
                "center_norm": [cx, cy],
                "anatomic_hint": describe_region(cx, cy),
                "note": prev["note"],
            }
        else:
            merged.append(region)
    return merged


def describe_region(cx: float, cy: float) -> str:
    if cy < 0.22:
        vertical = "肺尖/上胸部"
    elif cy < 0.45:
        vertical = "中上肺野或上纵隔附近"
    elif cy < 0.70:
        vertical = "中下肺野"
    else:
        vertical = "肺底/膈面附近"

    if cx < 0.38:
        side = "左侧"
    elif cx > 0.62:
        side = "右侧"
    else:
        side = "中线附近"
    return f"{side}{vertical}"


def translate_location_to_en(text: str) -> str:
    location = normalize_location_phrase(text)
    if not location:
        return ""
    replacements = [
        ("左侧", "left "),
        ("右侧", "right "),
        ("中线附近", "central "),
        ("肺尖/上胸部", "upper thoracic region"),
        ("上肺野", "upper lung zone"),
        ("中上肺野或上纵隔附近", "upper-to-mid lung zone or upper mediastinal region"),
        ("中上肺野", "upper-to-mid lung zone"),
        ("中下肺野", "mid-to-lower lung zone"),
        ("肺底/膈面附近", "lung base or diaphragmatic region"),
        ("下肺野", "lower lung zone"),
        ("肺门", "hilar region"),
        ("胸膜", "pleural region"),
        ("双侧", "bilateral "),
    ]
    output = location
    for src, dst in replacements:
        output = output.replace(src, dst)
    return re.sub(r"\s+", " ", output).strip()


def detection_abnormality_en(detection: dict[str, Any]) -> str:
    class_name = str(detection.get("class", "") or detection.get("class_name", "") or "").strip()
    return CLASS_EN_MAP.get(class_name, "suspicious focal abnormality")


def detector_candidate_phrase_en(detection: dict[str, Any]) -> str:
    region = translate_location_to_en(str(detection.get("region_zh", "")))
    abnormality = detection_abnormality_en(detection)
    return f"{region} {abnormality}".strip() if region else abnormality


def load_report_style_prompt(report_language: str = "zh") -> str:
    report_language = normalize_report_language(report_language)
    try:
        prompt_path = REPORT_STYLE_PROMPT_EN_PATH if report_language == "en" else REPORT_STYLE_PROMPT_PATH
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8").strip()
    except Exception:
        pass
    return ""


def build_safe_style_constraints(style_prompt: str, report_language: str = "zh") -> str:
    """Condense the local prompt into safe style rules without injecting examples."""
    report_language = normalize_report_language(report_language)
    has_source = bool((style_prompt or "").strip())
    if report_language == "en":
        source_note = "Loaded prompt file." if has_source else "No external prompt was loaded; using built-in safety constraints."
        return (
            f"{source_note}\n"
            "- Output only a formal English medical report; do not output reasoning, prompt analysis, code blocks, JSON, or engineering logs.\n"
            "- The report must cover exam information, AI imaging summary, imaging findings, impression, clinical analysis, differential considerations, risk notes, limitations, clinical pathway suggestions, and summary.\n"
            "- All medical statements must be grounded in patient information, trusted AI candidate lesions, real MedGemma model review output, and the model fact draft; do not borrow pathogens, tubes, ICU/ARDS details, drug doses, or treatment plans from examples.\n"
            "- Keep the impression concise and conservative; use possible/suspicious/limited/needs original-image review when evidence is limited.\n"
            "- Clinical suggestions must stay limited to review, follow-up, observation, and additional evaluation; do not prescribe specific drugs, doses, ventilation, or admission orders.\n"
        )
    source_note = "已读取提示词文件。" if has_source else "未读取到外部提示词，使用内置质量约束。"
    return (
        f"{source_note}\n"
        "- 只能输出中文正式医学报告，禁止输出思考过程、英文解释、代码块、JSON或工程日志。\n"
        "- 报告必须覆盖检查信息、AI影像检测摘要、影像所见、印象、病情分析、鉴别诊断、风险提示、局限性、临床路径建议和总结。\n"
        "- 所有医学判断必须来自患者信息、AI候选病灶、MedGemma真实模型复核输出和模型事实底稿；不得借用示例中的病原体、管路、ICU、ARDS、药物剂量或治疗方案。\n"
        "- 印象必须凝练且保守：证据有限时使用“可疑、考虑、需结合原始影像复核”等表述，不得写成确定诊断。\n"
        "- 临床建议只能给检查、复核、随访和风险观察方向，不得开具具体药物、剂量、机械通气或住院处置方案。\n"
    )


def load_excellent_report_examples() -> str:
    example_paths = [
        _PROJECT_ROOT / "docs" / "misc" / "优秀医疗报告1.txt",
        _PROJECT_ROOT / "docs" / "misc" / "优秀医疗报告2.txt",
    ]
    examples: list[str] = []
    for idx, path in enumerate(example_paths, start=1):
        try:
            if path.exists():
                content = path.read_text(encoding="utf-8").strip()
                if content:
                    examples.append(f"示例{idx}：\n{content}")
        except Exception:
            continue
    return "\n\n".join(examples)


def format_patient_info(patient_info: dict[str, Any] | None, report_language: str = "zh") -> str:
    report_language = normalize_report_language(report_language)
    if not patient_info:
        return "No patient information supplied in upstream facts." if report_language == "en" else "未提供"
    fields = (
        [
            ("Name", patient_info.get("name", "")),
            ("Age", patient_info.get("age", "")),
            ("Sex", patient_info.get("gender", "")),
            ("Symptoms", patient_info.get("symptoms", "")),
            ("Symptom duration", patient_info.get("symptom_duration", "")),
            ("Medical history", patient_info.get("medical_history", "")),
            ("Known diagnosis/context", patient_info.get("known_diagnosis") or patient_info.get("case_label") or patient_info.get("ground_truth_label") or ""),
        ]
        if report_language == "en"
        else [
            ("姓名", patient_info.get("name", "")),
            ("年龄", patient_info.get("age", "")),
            ("性别", patient_info.get("gender", "")),
            ("主要症状", patient_info.get("symptoms", "")),
            ("症状持续时间", patient_info.get("symptom_duration", "")),
            ("既往病史", patient_info.get("medical_history", "")),
            ("已知诊断/病例标签", patient_info.get("known_diagnosis") or patient_info.get("case_label") or patient_info.get("ground_truth_label") or ""),
        ]
    )
    lines = []
    for label, value in fields:
        text = str(value).strip() if value is not None else ""
        if text:
            lines.append(f"- {label}: {text}")
    if lines:
        return "\n".join(lines)
    return "No patient information supplied in upstream facts." if report_language == "en" else "未提供"


def patient_summary(patient_info: dict[str, Any] | None) -> str:
    if not patient_info:
        return "未随影像提供"
    parts = []
    for key, suffix in (("name", ""), ("age", "岁"), ("gender", "")):
        value = str(patient_info.get(key, "")).strip()
        if value:
            parts.append(f"{value}{suffix}" if suffix and not value.endswith(suffix) else value)
    return "，".join(parts) if parts else "未随影像提供"


def normalize_detection_record(detection: dict[str, Any], image_size: tuple[int, int]) -> dict[str, Any]:
    width, height = image_size
    bbox = [float(v) for v in detection.get("bbox", [0, 0, 0, 0])[:4]]
    if len(bbox) < 4:
        bbox = [0.0, 0.0, 0.0, 0.0]
    x1, y1, x2, y2 = bbox
    class_name = str(detection.get("class_name") or detection.get("class") or "Unknown").strip() or "Unknown"
    class_cn = str(detection.get("class_cn") or CLASS_CN_MAP.get(class_name, class_name)).strip()
    confidence = float(detection.get("confidence", 0.0) or 0.0)
    region_zh = str(detection.get("region_zh") or describe_region(((x1 + x2) / 2) / max(width, 1), ((y1 + y2) / 2) / max(height, 1)))
    candidate_phrase = str(detection.get("candidate_phrase_zh") or "").strip()
    if not candidate_phrase:
        area_ratio = max((x2 - x1) * (y2 - y1), 1.0) / max(width * height, 1.0)
        extent = "大片" if area_ratio >= 0.14 else "片状" if area_ratio >= 0.03 else "小片状"
        if class_name in {"Pneumonia", "Consolidation"}:
            candidate_phrase = f"{region_zh}{extent}实变影候选"
        elif class_name == "Infiltration":
            candidate_phrase = f"{region_zh}{extent}浸润影候选"
        elif class_name == "Lung Opacity":
            candidate_phrase = f"{region_zh}{extent}高密度影候选"
        else:
            candidate_phrase = f"{region_zh}{class_cn}候选"
    return {
        **detection,
        "class": class_name,
        "class_name": class_name,
        "class_cn": class_cn,
        "confidence": round(confidence, 4),
        "bbox": [round(v, 2) for v in bbox],
        "region_zh": region_zh,
        "candidate_phrase_zh": candidate_phrase,
        "pneumonia_related": bool(detection.get("pneumonia_related", class_name in PNEUMONIA_RELATED_CLASSES)),
    }


def extract_detection_records(detections: Any) -> list[dict[str, Any]]:
    if isinstance(detections, dict):
        for key in ("detections", "raw_detections", "boxes", "predictions"):
            value = detections.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return []
    if isinstance(detections, list):
        return [item for item in detections if isinstance(item, dict)]
    return []


def normalize_detections(detections: Any, image_size: tuple[int, int]) -> list[dict[str, Any]]:
    detections = extract_detection_records(detections)
    if not detections:
        return []
    normalized = [normalize_detection_record(item, image_size) for item in detections]
    normalized.sort(key=lambda item: item.get("confidence", 0.0), reverse=True)
    return normalized


def confidence_to_zh(confidence: float) -> str:
    if confidence >= 0.85:
        return "高置信度"
    if confidence >= 0.60:
        return "中高置信度"
    if confidence >= 0.35:
        return "中等置信度"
    return "低置信度"


def candidate_phrase_to_report_phrase(phrase: str) -> str:
    text = str(phrase or "").strip().rstrip("。")
    if not text:
        return "可疑异常影"
    text = text.replace("候选区", "区域")
    text = text.replace("候选", "")
    text = text.replace("结节/肿块样病灶", "结节/肿块样影")
    text = text.replace("病灶影", "病灶")
    text = re.sub(r"影影+", "影", text)
    return text or "可疑异常影"


def normalize_location_phrase(text: str) -> str:
    location = str(text or "").strip().strip("，。；:：")
    if not location:
        return ""
    replacements = {
        "中上肺野或上纵隔附近": "中上肺野",
        "肺尖/上胸部": "上肺野",
        "肺底/膈面附近": "下肺野",
    }
    for src, dst in replacements.items():
        location = location.replace(src, dst)
    location = location.replace("附近附近", "附近")
    location = location.replace("左右侧", "双侧")
    location = re.sub(r"(左侧|右侧|中线附近)(左侧|右侧|中线附近)", r"\1", location)
    return location


def infer_abnormality_phrase(detection: dict[str, Any]) -> str:
    class_name = str(detection.get("class", "") or "").strip()
    class_cn = str(detection.get("class_cn", "") or "").strip()
    phrase = candidate_phrase_to_report_phrase(
        detection.get("candidate_phrase_zh", class_cn or class_name or "可疑异常影")
    )
    if any(token in phrase for token in ("结节", "肿块")):
        return "结节/肿块样影"
    if class_name == "Pleural Effusion" or any(token in phrase for token in ("胸腔积液", "积液", "液性")):
        return "可疑液性密度影"
    if class_name in {"Pneumonia", "Consolidation"} or "实变" in phrase:
        return "局灶性片状实变影"
    if class_name == "Infiltration" or "浸润" in phrase:
        return "局灶性片状浸润影"
    if "斑片" in phrase:
        return "局灶性斑片状高密度影"
    if class_name == "Lung Opacity" or "高密度" in phrase or "opacity" in class_name.lower():
        return "局灶性片状高密度影"
    if "异常" in phrase:
        return "可疑异常影"
    if class_cn and class_cn != class_name:
        return f"可疑{class_cn}"
    return "可疑异常影"


def combine_location_abnormality(location_phrase: str, abnormality_phrase: str) -> str:
    location = normalize_location_phrase(location_phrase)
    abnormality = str(abnormality_phrase or "").strip().strip("，。；")
    if location and abnormality:
        return f"{location}{abnormality}"
    return abnormality or location or "可疑异常影"


def lesion_severity_label(abnormality_phrase: str, confidence: float) -> str:
    abnormality = str(abnormality_phrase or "")
    if any(token in abnormality for token in ("实变", "大片")) or confidence >= 0.88:
        return "high"
    if any(token in abnormality for token in ("浸润", "高密度", "斑片")) or confidence >= 0.70:
        return "medium"
    return "low"


def build_primary_finding_sentence(
    location_phrase: str,
    abnormality_phrase: str,
    pneumonia_related: bool,
    confidence: float,
) -> str:
    location = normalize_location_phrase(location_phrase)
    abnormality = str(abnormality_phrase or "").strip() or "可疑异常影"
    if confidence < 0.55 and not abnormality.startswith("可疑"):
        abnormality = f"可疑{abnormality}"
    prefix = f"{location}可见{abnormality}" if location else f"可见{abnormality}"
    if pneumonia_related and lesion_severity_label(abnormality_phrase, confidence) in {"medium", "high"}:
        return f"{prefix}。"
    return f"{prefix}。"


def build_primary_impression_sentence(
    location_phrase: str,
    abnormality_phrase: str,
    pneumonia_related: bool,
    confidence: float,
) -> str:
    location = normalize_location_phrase(location_phrase) or "相应区域"
    abnormality = str(abnormality_phrase or "").strip() or "可疑异常影"
    if pneumonia_related:
        if confidence >= 0.80:
            return f"{location}斑片状密度增高影，考虑炎性病变可能。"
        if confidence >= 0.55:
            return f"{location}可疑炎性浸润。"
        return f"{location}可疑异常影。"
    if "液性密度影" in abnormality:
        return f"{location}可疑液性密度影。"
    return f"{location}可疑异常影。"


def build_adaptive_negative_findings(
    detections: list[dict[str, Any]],
    abnormality_phrase: str,
    confidence: float,
) -> list[str]:
    whitelist = build_negative_whitelist(detections)
    severity = lesion_severity_label(abnormality_phrase, confidence)
    negatives: list[str] = []
    if severity == "low":
        return negatives
    if "未见明确胸腔积液征象" in whitelist:
        negatives.append("未见明确胸腔积液征象。")
    if severity == "high" and "未见明确气胸征象" in whitelist:
        negatives.append("未见明确气胸征象。")
    return negatives


def build_clinical_recommendation(
    patient_info: dict[str, Any] | None,
    pneumonia_related: bool,
    confidence: float,
) -> str:
    symptoms = str((patient_info or {}).get("symptoms", "")).strip()
    has_fever_or_cough = any(token in symptoms for token in ("发热", "咳嗽", "咳痰", "气促", "胸闷"))
    if pneumonia_related and confidence >= 0.75:
        if has_fever_or_cough:
            return "建议结合发热、咳嗽等临床表现及原始影像综合评估，必要时短期复查胸部影像。"
        return "建议结合临床表现及原始影像综合评估，必要时短期复查胸部影像。"
    if pneumonia_related:
        return "建议结合临床表现及原始影像进一步复核。"
    return "建议结合临床表现综合判断。"


def _patient_value(patient_info: dict[str, Any] | None, key: str, default: str = "未提供") -> str:
    value = str((patient_info or {}).get(key, "")).strip()
    return value if value else default


def build_patient_profile_sentence(patient_info: dict[str, Any] | None) -> str:
    age = _patient_value(patient_info, "age", "年龄未提供")
    gender = _patient_value(patient_info, "gender", "性别未提供")
    symptoms = _patient_value(patient_info, "symptoms", "症状未提供")
    duration = _patient_value(patient_info, "symptom_duration", "病程未提供")
    history = _patient_value(patient_info, "medical_history", "既往病史未提供")
    age_text = age if age.endswith("岁") or age == "年龄未提供" else f"{age}岁"
    return f"基于患者画像（{age_text}{gender}，主要症状：{symptoms}，病程：{duration}，既往病史：{history}）及当前影像表现，形成以下医学影像综合分析。"


def build_detection_summary_line(detections: list[dict[str, Any]]) -> str:
    if not detections:
        return "AI检测未提供明确肺炎相关候选病灶。"
    top_det = detections[0]
    conf_pct = float(top_det.get("confidence", 0.0) or 0.0) * 100
    class_cn = str(top_det.get("class_cn", top_det.get("class", "异常候选"))).strip()
    region = normalize_location_phrase(top_det.get("region_zh", ""))
    abnormality = infer_abnormality_phrase(top_det)
    return f"AI检测提示{len(detections)}处候选异常区域，主要位于{region or '标注区域'}，表现为{abnormality}，类别倾向为{class_cn}，置信度约{conf_pct:.1f}%。"


def build_evidence_chain_items(
    patient_info: dict[str, Any] | None,
    location_phrase: str,
    abnormality_phrase: str,
    pneumonia_related: bool,
    confidence: float,
) -> list[str]:
    symptoms = _patient_value(patient_info, "symptoms", "")
    duration = _patient_value(patient_info, "symptom_duration", "")
    location = normalize_location_phrase(location_phrase) or "标注提示区域"
    abnormality = str(abnormality_phrase or "可疑异常影").strip()
    items = []
    if symptoms and symptoms != "未提供":
        duration_text = f"，病程{duration}" if duration and duration != "未提供" else ""
        items.append(f"文本证据：患者主诉{symptoms}{duration_text}，具备呼吸道感染或炎性病变需要排查的临床背景。")
    else:
        items.append("文本证据：当前未提供充分症状与生命体征信息，临床相关性判断受到限制。")
    items.append(f"影像证据：{location}可见{abnormality}，属于需要结合原始影像复核的局灶性肺部异常密度影。")
    if pneumonia_related:
        confidence_text = "较高" if confidence >= 0.80 else "中等" if confidence >= 0.55 else "偏低"
        items.append(f"一致性分析：该候选区域与肺炎相关影像模式存在一定相关性，检测置信度{confidence_text}；若临床同时存在发热、咳嗽、炎症指标升高，则感染性炎性浸润的可能性进一步增加。")
    else:
        items.append("一致性分析：当前候选并非典型肺炎相关类别，需避免仅凭单张标注图上升为确定性肺炎诊断。")
    return items


def build_differential_items(
    location_phrase: str,
    abnormality_phrase: str,
    pneumonia_related: bool,
    confidence: float,
) -> list[str]:
    location = normalize_location_phrase(location_phrase) or "相应区域"
    abnormality = str(abnormality_phrase or "异常影").strip()
    items = []
    if pneumonia_related:
        items.append(f"感染性炎性浸润/早期肺炎：{location}{abnormality}与肺炎相关候选相符，是当前优先考虑方向，但仍需结合原始胸片、体温、血常规、CRP/PCT等证据。")
        items.append("非感染性炎性改变或吸入性改变：若缺乏发热、炎症指标升高或病原学证据，应作为鉴别方向。")
    else:
        items.append(f"非特异性肺部异常影：{location}{abnormality}需要结合原始影像复核，暂不宜直接归因于肺炎。")
    if confidence < 0.85:
        items.append("投影重叠或标注影响：单张正位胸片和标注覆盖可能造成局部密度判断偏差，必要时建议复查或胸部CT进一步明确。")
    return items


def build_risk_warning_items(
    detections: list[dict[str, Any]],
    patient_info: dict[str, Any] | None,
    pneumonia_related: bool,
    confidence: float,
) -> list[str]:
    symptoms = _patient_value(patient_info, "symptoms", "")
    items = []
    if pneumonia_related and confidence >= 0.75:
        items.append("当前影像提示局灶性炎性病变可能，但单张正位片无法评估病灶全范围、病原类型及氧合受损程度。")
    else:
        items.append("当前影像证据有限，需警惕候选异常与临床表现不一致导致的误判。")
    if any(token in symptoms for token in ("气促", "呼吸困难", "胸闷", "低氧")):
        items.append("若存在气促、低氧或呼吸频率增快，应优先评估血氧饱和度、血气分析及重症肺炎风险。")
    else:
        items.append("若后续出现气促、低氧、持续高热或炎症指标明显升高，应及时升级评估，避免漏判进展性肺炎。")
    if detections and "未见明确胸腔积液征象" in build_negative_whitelist(detections):
        items.append("当前未见明确胸腔积液征象，暂未提示明显胸膜并发症，但仍需以原始影像复核为准。")
    return items


def build_clinical_path_items(
    patient_info: dict[str, Any] | None,
    pneumonia_related: bool,
    confidence: float,
) -> list[str]:
    items = []
    if pneumonia_related:
        items.append("即刻评估：建议补充体温、SpO2、呼吸频率、血常规、CRP/PCT，必要时行病原学检测，以判断感染活动度和是否需要抗感染治疗。")
        items.append("影像复核：建议调阅无标注原始胸片；若症状明显、病情进展或胸片与临床不一致，可进一步行胸部CT明确病灶范围与性质。")
        items.append("动态随访：如临床按肺炎处理，建议结合症状变化和炎症指标动态评估，必要时短期复查胸部影像。")
    else:
        items.append("建议结合临床表现、原始影像及必要实验室检查进一步复核，避免仅凭单一候选框作出确定诊断。")
    return items


def build_expert_medical_sections(
    detections: list[dict[str, Any]],
    patient_info: dict[str, Any] | None,
    location_phrase: str,
    abnormality_phrase: str,
    pneumonia_related: bool,
    confidence: float,
) -> dict[str, list[str] | str]:
    if not detections:
        positive_context = pneumonia_positive_context(patient_info, report_language="zh")
        symptoms = _patient_value(patient_info, "symptoms", "")
        duration = _patient_value(patient_info, "symptom_duration", "")
        symptom_context = (
            f"患者主诉{symptoms}" + (f"，病程{duration}" if duration and duration != "未提供" else "")
            if symptoms and symptoms != "未提供"
            else "当前症状信息不足"
        )
        if positive_context.get("positive"):
            return {
                "profile": build_patient_profile_sentence(patient_info),
                "ai_summary": "上游病例标签提示肺炎阳性，但本次AI检测未形成可信定位框；当前报告应聚焦阳性背景下的定位不确定性与人工复核需求。",
                "evidence_chain": [
                    f"病例标签证据：{positive_context.get('label')}，可作为肺炎阳性背景，但不能替代影像定位证据。",
                    "影像证据：本次自动检测未提供可信肺炎相关候选框，多模态全图复核若未给出可复用结构化所见，则不能编造具体肺叶、范围或并发症。",
                    "一致性分析：阳性标签与自动定位缺失并不矛盾，可能与病灶轻微、遮挡、图像质量、模型漏检或标注范围不匹配有关，需放射科医生复核原始影像。",
                ],
                "differential": [
                    "肺炎阳性背景下优先复核是否存在肺炎相关影像改变。",
                    "若原片定位仍不明确，应结合症状、体温、血常规、CRP/PCT及必要时复查影像排除其他非感染性肺部异常。",
                ],
                "risk_warning": [
                    "自动检测未定位病灶不能等同于肺炎阴性，存在漏检或早期轻微病灶显示不足风险。",
                    "若存在发热、咳嗽、气促或炎症指标升高，应提高人工复核和短期随访优先级。",
                ],
                "clinical_path": [
                    "建议由影像科医生复核原始胸片，重点确认肺炎相关浸润、实变或间质性改变的部位与范围。",
                    "结合临床症状、体征及炎症指标判断是否需要短期复查胸片或进一步胸部CT评估。",
                ],
                "summary": "该病例存在肺炎阳性上游标签，但本次自动影像链路未形成可靠定位证据；报告应保留阳性背景，同时明确需要人工原片复核确认病灶部位与范围。",
            }
        return {
            "profile": build_patient_profile_sentence(patient_info),
            "ai_summary": "AI检测未提供肺炎相关候选病灶，当前报告以阴性与保守复核结论为主。",
            "evidence_chain": [
                f"文本证据：{symptom_context}，存在呼吸道感染相关临床背景，但影像侧暂未形成可定位异常证据。",
                "影像证据：当前胸部X线正位片未见明确局灶性实变影、胸腔积液或气胸征象。",
                "一致性分析：临床症状与胸片阴性表现并不完全排除早期或轻微感染，需结合体温、血常规、CRP/PCT及病程变化综合判断。",
            ],
            "differential": [
                "上呼吸道感染或早期下呼吸道感染：胸片可暂无明确异常，需结合临床症状和炎症指标判断。",
                "早期隐匿性肺炎：若发热、咳嗽持续或炎症指标升高，单张正位胸片可能低估轻微浸润。",
                "非感染性咳嗽或气道刺激：若缺乏炎症证据，应结合过敏、哮喘、胃食管反流等病因进一步鉴别。",
            ],
            "risk_warning": [
                "单张正位胸片对早期小病灶、隐匿性浸润及弱边界病变显示有限。",
                "若后续出现持续高热、气促、低氧、胸痛或炎症指标升高，应及时复评，避免早期感染漏判。",
                "当前未见胸腔积液或气胸征象，暂未提示明显急性胸膜并发症。",
            ],
            "clinical_path": [
                "建议结合体温、SpO2、呼吸频率、肺部听诊、血常规和CRP/PCT评估感染活动度。",
                "如症状持续加重或实验室指标提示感染，可短期复查胸片；必要时进一步行胸部CT以提高早期病灶检出率。",
                "若临床症状较轻且指标稳定，可进行门诊随访，关注发热、咳嗽、气促等变化。",
            ],
            "summary": "当前胸片未提示明确急性心肺异常，影像结论偏阴性；但因患者存在呼吸道症状，仍建议结合临床指标和病程变化动态判断。",
        }
    main_impression = build_primary_impression_sentence(location_phrase, abnormality_phrase, pneumonia_related, confidence).rstrip("。")
    return {
        "profile": build_patient_profile_sentence(patient_info),
        "ai_summary": build_detection_summary_line(detections),
        "evidence_chain": build_evidence_chain_items(patient_info, location_phrase, abnormality_phrase, pneumonia_related, confidence),
        "differential": build_differential_items(location_phrase, abnormality_phrase, pneumonia_related, confidence),
        "risk_warning": build_risk_warning_items(detections, patient_info, pneumonia_related, confidence),
        "clinical_path": build_clinical_path_items(patient_info, pneumonia_related, confidence),
        "summary": f"本次胸片最核心问题为{main_impression}；目前更支持感染相关炎性改变方向，但仍需结合原始影像、炎症指标及临床演变综合判定。",
    }


def confidence_to_en(confidence: float) -> str:
    if confidence >= 0.85:
        return "high"
    if confidence >= 0.60:
        return "medium-high"
    if confidence >= 0.35:
        return "moderate"
    return "low"


def build_negative_whitelist(detections: list[dict[str, Any]]) -> list[str]:
    classes = {str(det.get("class", "")) for det in detections}
    whitelist: list[str] = []
    if "Pleural Effusion" not in classes:
        whitelist.append("未见明确胸腔积液征象")
    if "Pneumothorax" not in classes:
        whitelist.append("未见明确气胸征象")
    if not detections:
        whitelist.append("心影大小未见明显增大")
    return whitelist


def build_conclusion_strength_constraint(detections: list[dict[str, Any]]) -> str:
    if not detections:
        return "若缺乏直接影像证据，印象宜保持为未见明确急性异常或建议结合临床复核。"
    top_det = detections[0]
    confidence = float(top_det.get("confidence", 0.0))
    if top_det.get("pneumonia_related", False):
        if confidence >= 0.80:
            return "印象可写为对应区域炎性改变可能或可疑炎性高密度影，但除非影像事实明确支持，不得直接下确定性肺炎诊断。"
        if confidence >= 0.55:
            return "印象应使用可疑、考虑、提示可能等表述，不得写为明确肺炎。"
        return "印象应保持为候选异常区域待复核，避免上升为确定诊断。"
    if confidence >= 0.75:
        return "印象可概括为对应区域可疑异常影，建议结合临床与原始影像复核。"
    return "印象应保持保守，不得将弱候选上升为确定结论。"


def build_diagnostic_prior(detections: list[dict[str, Any]]) -> dict[str, Any]:
    if not detections:
        return {
            "main_lesion_summary_zh": "主病灶摘要：未提供明确的肺炎相关候选病灶先验。",
            "main_lesion_summary_en": "Primary lesion prior: no detector-supported pneumonia-related lesion was provided.",
            "negative_whitelist_zh": ["心影大小未见明显增大", "未见明确胸腔积液征象", "未见明确气胸征象"],
            "negative_whitelist_en": ["heart size is not enlarged", "no pleural effusion", "no pneumothorax"],
            "conclusion_strength_zh": "若缺乏直接影像证据，印象宜保持为未见明确急性异常或建议结合临床复核。",
            "conclusion_strength_en": "Keep the impression conservative when direct imaging support is lacking.",
            "main_region_zh": "",
            "main_abnormality_zh": "",
            "main_lesion_report_phrase_zh": "可疑异常影",
        }

    top_det = detections[0]
    location_phrase = normalize_location_phrase(top_det.get("region_zh", ""))
    abnormality_phrase = infer_abnormality_phrase(top_det)
    report_phrase = combine_location_abnormality(location_phrase, abnormality_phrase)
    if report_phrase == "可疑异常影":
        report_phrase = candidate_phrase_to_report_phrase(
            top_det.get("candidate_phrase_zh", top_det.get("class_cn", "可疑异常影"))
        )
    conf_desc_zh = confidence_to_zh(float(top_det.get("confidence", 0.0)))
    conf_desc_en = confidence_to_en(float(top_det.get("confidence", 0.0)))
    relation_zh = "肺炎相关候选" if top_det.get("pneumonia_related", False) else "非特异异常候选"
    relation_en = "pneumonia-related candidate" if top_det.get("pneumonia_related", False) else "non-specific abnormal candidate"
    negative_whitelist_zh = build_negative_whitelist(detections)
    negative_whitelist_en = []
    if "未见明确胸腔积液征象" in negative_whitelist_zh:
        negative_whitelist_en.append("no pleural effusion")
    if "未见明确气胸征象" in negative_whitelist_zh:
        negative_whitelist_en.append("no pneumothorax")
    if "心影大小未见明显增大" in negative_whitelist_zh:
        negative_whitelist_en.append("heart size is not enlarged")
    return {
        "main_lesion_summary_zh": f"主病灶摘要：{report_phrase}，属{relation_zh}，{conf_desc_zh}，应优先围绕该区域组织影像所见。",
        "main_lesion_summary_en": (
            f"Primary lesion prior: {report_phrase}; detector category is {relation_en}; confidence tier is {conf_desc_en}; "
            "prioritize this region when describing image findings."
        ),
        "main_lesion_report_phrase_zh": report_phrase,
        "main_region_zh": location_phrase,
        "main_abnormality_zh": abnormality_phrase,
        "negative_whitelist_zh": negative_whitelist_zh,
        "negative_whitelist_en": negative_whitelist_en,
        "conclusion_strength_zh": build_conclusion_strength_constraint(detections),
        "conclusion_strength_en": build_conclusion_strength_constraint(detections),
    }


def build_detector_fact_bridge(
    diagnostic_prior: dict[str, Any],
    detections: list[dict[str, Any]],
    report_language: str = "zh",
) -> dict[str, list[str]]:
    report_language = normalize_report_language(report_language)
    if not detections:
        return {
            "findings": [],
            "impression": [],
            "limitations": [],
            "recommendations": [],
        }

    report_phrase = str(diagnostic_prior.get("main_lesion_report_phrase_zh", "可疑异常影")).strip()
    top_det = detections[0]
    class_name = str(top_det.get("class", "")).strip()
    confidence = float(top_det.get("confidence", 0.0))
    if report_language == "en":
        report_phrase_en = detector_candidate_phrase_en(top_det)
        findings_en: list[str] = []
        impression_en: list[str] = []
        limitations_en = ["Detector-guided localization was available; fine-detail assessment still requires review of the original unannotated image."]
        recommendations_en = ["Correlate the imaging candidate with clinical symptoms and original image review."]
        if class_name in {"Lung Opacity", "Infiltration"}:
            findings_en.append(f"Possible focal patchy opacity is present in the detector-supported region ({report_phrase_en}).")
        elif class_name in {"Pneumonia", "Consolidation"}:
            findings_en.append(f"Possible focal air-space opacity is present in the detector-supported region ({report_phrase_en}).")
        elif class_name == "Pleural Effusion":
            findings_en.append(f"Possible pleural fluid-density opacity is present in the detector-supported region ({report_phrase_en}).")
        else:
            findings_en.append(f"Possible focal abnormal opacity is present in the detector-supported region ({report_phrase_en}).")
        if top_det.get("pneumonia_related", False):
            if confidence >= 0.80:
                impression_en.append("Detector-supported focal opacity is suspicious for inflammatory change; pneumonia cannot be excluded.")
            elif confidence >= 0.55:
                impression_en.append("Detector-supported focal opacity may reflect inflammatory change; clinical correlation is advised.")
            else:
                impression_en.append("A low-confidence detector-supported focal opacity candidate is present; keep the conclusion uncertain.")
        else:
            impression_en.append("A detector-supported non-specific focal abnormality candidate is present; original image review is needed.")
        for neg in diagnostic_prior.get("negative_whitelist_en", []):
            findings_en.append(str(neg))
        return {
            "findings": unique_keep_order(findings_en)[:4],
            "impression": unique_keep_order(impression_en)[:2],
            "limitations": unique_keep_order(limitations_en)[:2],
            "recommendations": unique_keep_order(recommendations_en)[:2],
        }

    findings: list[str] = []
    impression: list[str] = []
    limitations = ["当前结论结合标注提示区域进行了定位复核，局部细节仍需以原始无标注影像为准。"]
    recommendations = ["建议结合临床症状、体征及原始影像综合判断。"]

    if class_name in {"Lung Opacity", "Infiltration"}:
        findings.append(f"{report_phrase}对应区域可见可疑局灶性片状高密度影。")
    elif class_name in {"Pneumonia", "Consolidation"}:
        findings.append(f"{report_phrase}对应区域可见可疑肺泡性高密度影。")
    elif class_name == "Pleural Effusion":
        findings.append(f"{report_phrase}对应区域可见可疑胸膜腔液性密度影。")
    else:
        findings.append(f"{report_phrase}对应区域可见可疑局灶性异常密度影。")

    if top_det.get("pneumonia_related", False):
        if confidence >= 0.80:
            impression.append("对应标注提示区域可疑炎性高密度影，肺炎可能性不能完全排除。")
        elif confidence >= 0.55:
            impression.append("对应标注提示区域存在可疑炎性高密度影，建议结合临床进一步判断。")
        else:
            impression.append("对应标注提示区域存在局灶性高密度影候选，单张胸片下仍需保持不确定性。")
    else:
        impression.append("对应标注提示区域存在局灶性异常候选，需结合原始影像进一步复核。")

    for neg in diagnostic_prior.get("negative_whitelist_zh", []):
        findings.append(str(neg))

    return {
        "findings": unique_keep_order(findings)[:4],
        "impression": unique_keep_order(impression)[:2],
        "limitations": unique_keep_order(limitations)[:2],
        "recommendations": unique_keep_order(recommendations)[:2],
    }


def build_pneumonia_prior_summary(detections: list[dict[str, Any]]) -> str:
    if not detections:
        return "未提供明确的肺炎相关候选病灶先验；如无清晰影像依据，应保持保守结论。"
    prioritized = [det for det in detections if det.get("pneumonia_related", False)] or detections
    lines = []
    for idx, det in enumerate(prioritized[:3], start=1):
        phrase = det.get("candidate_phrase_zh", det.get("class_cn", "异常候选")).replace("候选", "").strip("，。； ")
        related_text = "肺炎相关候选" if det.get("pneumonia_related", False) else "非特异异常候选"
        lines.append(f"{idx}. {phrase}，{related_text}，{confidence_to_zh(float(det.get('confidence', 0.0)))}。")
    if len(prioritized) == 1:
        lines.append("报告应围绕该候选区域描述影像表现，并仅补充必要的相关阴性征象。")
    else:
        lines.append("报告应优先概括最主要的1到2个候选区域，避免机械罗列全部正常项。")
    return "\n".join(lines)


def build_pneumonia_prior_summary_en(detections: list[dict[str, Any]]) -> str:
    if not detections:
        return "No trusted pneumonia-related detector candidate was provided; keep conclusions conservative unless the visual review clearly supports a finding."
    prioritized = [det for det in detections if det.get("pneumonia_related", False)] or detections
    lines = []
    for idx, det in enumerate(prioritized[:3], start=1):
        conf_pct = float(det.get("confidence", 0.0)) * 100
        relation = "pneumonia-related" if det.get("pneumonia_related", False) else "non-specific"
        lines.append(f"{idx}. {detector_candidate_phrase_en(det)}; {relation} candidate; confidence {conf_pct:.1f}%.")
    return "\n".join(lines)


def build_yolo_context_text(
    detections: list[dict[str, Any]],
    *,
    visual_review_mode: str = "yolo_guided",
    low_conf_threshold: float = DEFAULT_YOLO_LOW_CONF_THRESHOLD,
) -> str:
    if not detections:
        if visual_review_mode == "medgemma_whole_image_review":
            return (
                "YOLO未提供可用候选框；本次进入MedGemma全图复核模式。"
                "MedGemma可以描述其在图像上真实观察到的可疑表现，但不得输出YOLO式置信度或伪造bbox。"
            )
        return "YOLO未检出高于阈值的肺炎相关候选病灶框；报告应保守描述，不能凭空诊断肺炎。"

    if visual_review_mode == "medgemma_whole_image_review":
        lines = [
            f"YOLO存在 {len(detections)} 个低置信度候选，但最高置信度低于阈值 {low_conf_threshold:.2f}；"
            "这些位置只能作为弱提示，不能作为最终病灶事实。",
        ]
    else:
        lines = [f"YOLO共检出 {len(detections)} 个可信候选框，以下候选是报告病灶部位与类型的主要来源："]
    for idx, det in enumerate(detections[:8], start=1):
        conf_pct = float(det.get("confidence", 0.0)) * 100
        lines.append(
            f"{idx}. {det.get('candidate_phrase_zh', det.get('class_cn', '异常候选'))}"
            f"；类别={det.get('class_cn', det.get('class', 'Unknown'))}/{det.get('class', 'Unknown')}"
            f"；置信度={conf_pct:.1f}%；bbox={det.get('bbox', [])}"
            f"；肺炎相关={bool(det.get('pneumonia_related', False))}"
        )
    lines.append("")
    if visual_review_mode == "medgemma_whole_image_review":
        lines.append("复核要求：MedGemma必须以全图真实视觉观察为准；若弱提示区域不可信，应明确不确定或不采纳。")
    else:
        lines.append("肺炎摘要先验：")
        lines.append(build_pneumonia_prior_summary(detections))
    return "\n".join(lines)


def detector_rag_query(
    detections: list[dict[str, Any]],
    patient_info: dict[str, Any] | None,
    user_query: str,
    report_language: str = "zh",
) -> str:
    report_language = normalize_report_language(report_language)
    parts: list[str] = []
    if user_query.strip():
        parts.append(user_query.strip())
    parts.append(format_patient_info(patient_info, report_language=report_language))
    for det in (detections or [])[:5]:
        parts.append(
            " ".join(
                str(value)
                for value in (
                    det.get("class_cn"),
                    det.get("class"),
                    det.get("region_zh"),
                    det.get("candidate_phrase_zh"),
                    "肺炎相关" if det.get("pneumonia_related", False) else "",
                )
                if value
            )
        )
    query = "\n".join(part for part in parts if part.strip())
    if not query.strip():
        query = "肺炎 胸片 影像报告 可疑高密度影 鉴别诊断 临床建议"
    return query


def retrieve_pneumonia_rag_context(
    *,
    enabled: bool,
    db_path: str | Path,
    embedding_model: str | Path,
    query: str,
    top_k: int = DEFAULT_RAG_TOP_K,
    max_context_chars: int = DEFAULT_RAG_MAX_CONTEXT_CHARS,
) -> tuple[str, dict[str, Any]]:
    metadata: dict[str, Any] = {
        "enabled": bool(enabled),
        "db_path": str(db_path),
        "embedding_model": str(embedding_model),
        "top_k": int(top_k),
        "query": query,
        "status": "disabled",
        "doc_count": 0,
    }
    if not enabled:
        return "", metadata
    if HuggingFaceEmbeddings is None or FAISS is None:
        metadata["status"] = "missing_langchain_dependency"
        return "", metadata
    resolved_db_path = Path(db_path)
    resolved_embedding_model = Path(embedding_model)
    if not resolved_db_path.exists():
        metadata["status"] = "missing_db_path"
        return "", metadata
    if not resolved_embedding_model.exists():
        metadata["status"] = "missing_embedding_model"
        return "", metadata
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_key = (str(resolved_db_path.resolve()), str(resolved_embedding_model.resolve()))
    try:
        embeddings = _RAG_EMBEDDINGS_CACHE.get(cache_key)
        if embeddings is None:
            embeddings = HuggingFaceEmbeddings(
                model_name=str(resolved_embedding_model),
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True},
            )
            _RAG_EMBEDDINGS_CACHE[cache_key] = embeddings
        vectorstore = _RAG_VECTORSTORE_CACHE.get(cache_key)
        if vectorstore is None:
            vectorstore = FAISS.load_local(str(resolved_db_path), embeddings, allow_dangerous_deserialization=True)
            _RAG_VECTORSTORE_CACHE[cache_key] = vectorstore
        docs = vectorstore.similarity_search(query, k=max(1, int(top_k)))
    except Exception as exc:  # Retrieval should not block report generation.
        metadata["status"] = f"retrieval_failed: {type(exc).__name__}: {exc}"
        return "", metadata
    context_blocks = []
    sources = []
    for index, doc in enumerate(docs, start=1):
        text = str(getattr(doc, "page_content", "") or "").strip()
        if not text:
            continue
        source = getattr(doc, "metadata", {}) or {}
        source_text = str(source.get("source", "") or source.get("title", "") or "").strip()
        sources.append(source_text)
        context_blocks.append(f"[{index}] {text}")
    context = "\n\n".join(context_blocks).strip()
    if max_context_chars > 0 and len(context) > max_context_chars:
        context = context[:max_context_chars].rstrip() + "\n..."
    metadata.update(
        {
            "status": "ok",
            "doc_count": len(context_blocks),
            "sources": [item for item in sources if item][:8],
            "context_chars": len(context),
        }
    )
    return context, metadata


def is_pneumonia_scope_text(text: str) -> bool:
    normalized = str(text or "").strip().lower()
    if not normalized:
        return True
    return any(keyword.lower() in normalized for keyword in PNEUMONIA_SCOPE_KEYWORDS)


def is_pneumonia_scope_request(
    *,
    user_query: str,
    patient_info: dict[str, Any] | None,
    detections: list[dict[str, Any]] | None,
) -> bool:
    if is_pneumonia_scope_text(user_query):
        return True
    patient_info = patient_info or {}
    patient_text = " ".join(
        str(patient_info.get(key, "")).strip()
        for key in (
            "chief_complaint",
            "symptoms",
            "symptoms_text",
            "known_diagnosis",
            "clinical_note",
            "request_text",
        )
    ).strip()
    if patient_text and is_pneumonia_scope_text(patient_text):
        return True
    normalized_detections = detections or []
    if any(bool(item.get("pneumonia_related", False)) for item in normalized_detections):
        return True
    return not bool(user_query.strip() or patient_text)


def scope_blocked_report(report_language: str = "zh") -> str:
    report_language = normalize_report_language(report_language)
    return OUT_OF_SCOPE_REFUSAL_EN if report_language == "en" else OUT_OF_SCOPE_REFUSAL_ZH


def polish_report_text(text: str, report_language: str = "zh") -> str:
    report_language = normalize_report_language(report_language)
    normalized = normalize_report_markup(text)
    if report_language == "zh":
        normalized = translate_fact(normalized) if "\n" not in normalized and len(normalized) < 160 else normalized
        normalized = re.sub(
            r"(?im)^-\s*Possible focal patchy opacity.*$",
            "- 对应标注提示区域可见可疑局灶性片状高密度影。",
            normalized,
        )
        normalized = re.sub(
            r"(?im)^-\s*Detector-supported regional opacity may reflect inflammatory change.*$",
            "- 对应标注提示区域可疑炎性高密度影，肺炎可能性不能完全排除。",
            normalized,
        )
        normalized = re.sub(r"(?m)^- 患者信息：\?+$", "- 患者信息：未提供", normalized)
        normalized = re.sub(r"(?m)^- 患者信息：\?+，", "- 患者信息：未提供，", normalized)
        normalized = normalized.replace("## 诊断印象", "## 印象")
        normalized = normalized.replace("## 报告", "## 印象")
        normalized = normalized.replace("## 备注", "## 局限性")
    normalized = re.sub(r"(?m)^-\s*$", "", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if report_language == "zh" and "## 建议" not in normalized:
        normalized += "\n\n## 建议\n- 建议结合临床与原始影像综合判断。"
    return normalized


def report_title(report_language: str = "zh") -> str:
    report_language = normalize_report_language(report_language)
    return "# Chest X-ray Medical Report" if report_language == "en" else "# 胸部X线医学综合报告"


def required_sections(report_language: str = "zh") -> tuple[tuple[str, ...], tuple[str, ...]]:
    report_language = normalize_report_language(report_language)
    if report_language == "en":
        return (
            ("## Exam Information", "## AI Imaging Summary", "## Imaging Findings", "## Impression"),
            (
                "## Clinical Analysis",
                "## Differential Considerations",
                "## Risk Notes",
                "## Limitations",
                "## Clinical Pathway Suggestions",
                "## Summary",
            ),
        )
    return REPORT_REQUIRED_CORE_SECTIONS, REPORT_REQUIRED_EXPERT_SECTIONS


def section_name(report_language: str, zh_name: str) -> str:
    report_language = normalize_report_language(report_language)
    if report_language != "en":
        return zh_name
    mapping = {
        "## 检查信息": "## Exam Information",
        "## AI影像检测摘要": "## AI Imaging Summary",
        "## 影像所见": "## Imaging Findings",
        "## 印象": "## Impression",
        "## 病情深度剖析": "## Clinical Analysis",
        "## 鉴别诊断提示": "## Differential Considerations",
        "## 风险提示": "## Risk Notes",
        "## 局限性": "## Limitations",
        "## 临床路径建议": "## Clinical Pathway Suggestions",
        "## 总结": "## Summary",
    }
    return mapping.get(zh_name, zh_name)


def extract_markdown_report(text: str, report_language: str = "zh") -> str:
    report_language = normalize_report_language(report_language)
    normalized = strip_thinking(text)
    candidates: list[str] = []
    markers = ("# Chest X-ray Medical Report", "# Chest X-ray Structured Report", "# Chest X-ray Report") if report_language == "en" else ("# 胸部X线医学综合报告", "# 胸部X线结构化报告", "# 胸部X线报告")
    for marker in markers:
        starts = [match.start() for match in re.finditer(re.escape(marker), normalized)]
        if starts:
            starts.append(len(normalized))
            for start, end in zip(starts, starts[1:]):
                candidate = normalized[start:end].strip()
                if candidate:
                    candidates.append(candidate)
    if candidates:
        clean_candidates = [
            item
            for item in candidates
            if not any(marker in item for marker in ("Constraint", "Quality Gate", "Self-Correction", "Thinking", "JSON"))
        ]
        ranked = clean_candidates or candidates
        finding_section = "## Imaging Findings" if report_language == "en" else "## 影像所见"
        impression_section = "## Impression" if report_language == "en" else "## 印象"
        sectioned = [item for item in ranked if finding_section in item and impression_section in item]
        return polish_report_text((sectioned or ranked)[-1], report_language=report_language)
    match = re.search(r"```markdown\s*(.*?)```", normalized, flags=re.S | re.I)
    if match:
        return polish_report_text(match.group(1), report_language=report_language)
    return polish_report_text(normalized, report_language=report_language)


def render_stage2_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render a no-thinking Qwen-style chat prompt, bypassing templates that force <think>."""
    chat_template = str(getattr(tokenizer, "chat_template", "") or "")
    template_forces_thinking = (
        "{%- if add_generation_prompt %}" in chat_template
        and "<think>" in chat_template
        and "enable_thinking" not in chat_template
    )
    if template_forces_thinking:
        rendered_parts = []
        for message in messages:
            role = str(message.get("role", "user")).strip() or "user"
            content = str(message.get("content", "")).strip()
            rendered_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        rendered_parts.append("<|im_start|>assistant\n")
        return "\n".join(rendered_parts)

    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    apply_signature = inspect.signature(tokenizer.apply_chat_template)
    if "enable_thinking" in apply_signature.parameters:
        template_kwargs["enable_thinking"] = False
    rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
    if "<think>" in rendered and "</think>" not in rendered:
        rendered = rendered.rsplit("<think>", 1)[0] + "\n"
    return rendered


def run_text_stage2(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    auto_max_new_tokens_cap: int = DEFAULT_AUTO_MAX_NEW_TOKENS_CAP,
    report_language: str = "zh",
) -> str:
    report_language = normalize_report_language(report_language)
    title = report_title(report_language)
    system_content = (
        "You are a senior radiology report editor. Output only the final Markdown report. "
        f"The report must start exactly with '{title}'. Do not output reasoning, prompt analysis, constraints, code blocks, JSON, or internal thoughts. /no_think"
        if report_language == "en"
        else (
            "你是一名资深中文放射科报告整理助手。"
            "直接输出最终Markdown报告，必须直接以“# 胸部X线医学综合报告”开头，"
            "不要输出Thinking Process、分析、步骤、解释或任何英文前言。"
            "不要输出<think>、内部推理、约束复述或提示词复述。/no_think"
        )
    )
    user_suffix = (
        "\n\n/no_think\nOutput only the final report body. Do not output reasoning, constraint explanations, prompt restatement, placeholders, examples, or unsupported facts."
        if report_language == "en"
        else "\n\n/no_think\n只输出最终报告正文，不要输出思考过程、约束解释或提示词复述。"
    )
    messages = [
        {
            "role": "system",
            "content": system_content,
        },
        {"role": "user", "content": f"{prompt}{user_suffix}"},
    ]
    rendered = render_stage2_chat_prompt(tokenizer, messages)
    inputs = tokenizer([rendered], return_tensors="pt").to(model.device)
    input_token_count = int(inputs.input_ids.shape[-1])
    generation_budget = resolve_generation_budget(
        model,
        tokenizer,
        max_new_tokens,
        input_token_count,
        auto_cap=auto_max_new_tokens_cap,
    )
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": generation_budget,
        "pad_token_id": tokenizer.eos_token_id,
    }
    bad_words_ids = []
    for item in STAGE2_BAD_OUTPUT_STRINGS:
        token_ids = tokenizer.encode(item, add_special_tokens=False)
        if token_ids:
            bad_words_ids.append(token_ids)
    if bad_words_ids:
        generate_kwargs["bad_words_ids"] = bad_words_ids
    if temperature > 0:
        generate_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
    else:
        generate_kwargs["do_sample"] = False
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)
    trimmed = output_ids[:, inputs.input_ids.shape[1] :]
    return tokenizer.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def detections_to_regions(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    regions = []
    for det in detections[:8]:
        regions.append(
            {
                "bbox_xyxy": det.get("bbox", []),
                "anatomic_hint": det.get("candidate_phrase_zh") or det.get("region_zh") or det.get("class_cn", "候选病灶"),
                "note": "该位置来自YOLO检测候选框，只作为报告候选依据，最终表述需结合图像复核。",
            }
        )
    return regions


def strip_thinking(text: str) -> str:
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", text or "")
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    markers = ["Thinking Process:", "Reasoning:", "Analysis:", "The user wants me to"]
    for marker in markers:
        index = cleaned.find(marker)
        if index >= 0:
            report_index = cleaned.find("#", index + len(marker))
            cleaned = cleaned[report_index:] if report_index >= 0 else cleaned[:index]
    return cleaned.strip()


def generate_text(
    model: Any,
    processor: Any,
    messages: list[dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    disable_thinking: bool,
    auto_max_new_tokens_cap: int = DEFAULT_AUTO_MAX_NEW_TOKENS_CAP,
) -> str:
    template_kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    apply_signature = inspect.signature(processor.apply_chat_template)
    if disable_thinking and "enable_thinking" in apply_signature.parameters:
        template_kwargs["enable_thinking"] = False
    inputs = processor.apply_chat_template(messages, **template_kwargs)
    device = next(model.parameters()).device
    inputs = {key: (value.to(device) if hasattr(value, "to") else value) for key, value in inputs.items()}
    input_length = int(inputs["input_ids"].shape[-1])
    generation_budget = resolve_generation_budget(
        model,
        processor,
        max_new_tokens,
        input_length,
        auto_cap=auto_max_new_tokens_cap,
    )
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": generation_budget,
        "use_cache": True,
    }
    if temperature > 0:
        generate_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
    else:
        generate_kwargs["do_sample"] = False
    with torch.inference_mode():
        output = model.generate(**inputs, **generate_kwargs)
    return processor.decode(output[0][input_length:], skip_special_tokens=True).strip()


def build_stage1_prompt(
    regions: list[dict[str, Any]],
    yolo_context: str = "",
    patient_info: dict[str, Any] | None = None,
    diagnostic_prior: dict[str, Any] | None = None,
    visual_review_mode: str = "yolo_guided",
) -> str:
    region_text = json.dumps(regions, ensure_ascii=False, indent=2) if regions else "No YOLO boxes were provided."
    patient_text = format_patient_info(patient_info, report_language="en")
    positive_context = pneumonia_positive_context(patient_info, report_language="en")
    diagnostic_prior = diagnostic_prior or {}
    main_prior_en = diagnostic_prior.get("main_lesion_summary_en", "No detector-supported primary lesion prior.")
    negative_en = diagnostic_prior.get("negative_whitelist_en", [])
    negative_text = ", ".join(negative_en) if negative_en else "no additional negative whitelist"
    conclusion_strength_en = diagnostic_prior.get("conclusion_strength_en", "Keep the conclusion conservative.")
    if visual_review_mode == "medgemma_whole_image_review":
        return (
            "You are a cautious chest radiograph visual-review assistant.\n"
            "Workflow: the YOLO detector did not provide a reliable lesion box, or all boxes were below the confidence threshold. "
            "Perform a full-image review using the actual image only.\n"
            "You may describe visually apparent abnormalities and text-only localization if they are genuinely visible, but you must not invent bounding boxes, confidence scores, dates, devices, CT results, treatments, or patient facts.\n"
            "If there is no convincing abnormality, say that no definite acute abnormality is visible rather than forcing a diagnosis.\n"
            "Use uncertainty words such as possible, subtle, questionable, or not definite when evidence is limited.\n"
            "Colored boxes, labels, black rectangles, and text overlays are annotations; do not treat them as pathology.\n\n"
            f"Patient context:\n{patient_text}\n\n"
            f"Known disease-label context:\n{positive_context.get('text') or 'No user-provided pneumonia-positive label.'}\n\n"
            f"Detector status and weak hints:\n{yolo_context or 'No reliable detector context was provided.'}\n\n"
            f"Optional visual hint regions JSON, not authoritative facts:\n{region_text}\n\n"
            "Return only compact JSON with these keys: findings, impression, limitations, recommendations.\n"
            "Each value must be an array of short English strings grounded in the image. Do not add markdown. Do not ask for more information."
        )
    return (
        "You are a cautious chest radiograph report assistant for a YOLO-guided pneumonia diagnosis system.\n"
        "Important workflow: YOLO is the detector. You are NOT the detector. Do not create new lesion boxes, new lesion locations, or new disease categories.\n"
        "Task: review the YOLO-annotated frontal chest X-ray and describe only image evidence that corresponds to the YOLO candidate boxes and patient context.\n"
        "Colored boxes, labels, black rectangles, and text overlays are annotations. Use them to localize YOLO candidates, not as pathology.\n"
        "If a YOLO candidate is not visually convincing, say it is uncertain instead of upgrading it to a definite diagnosis.\n"
        "If YOLO provides no candidate box, do not diagnose pneumonia from the image on your own; only provide conservative general observations.\n\n"
        f"Patient context:\n{patient_text}\n\n"
        f"Known disease-label context:\n{positive_context.get('text') or 'No user-provided pneumonia-positive label.'}\n\n"
        f"YOLO detector context:\n{yolo_context or 'No structured YOLO context was provided.'}\n\n"
        f"Primary lesion prior:\n{main_prior_en}\n\n"
        f"Allowed negative findings whitelist:\n{negative_text}\n\n"
        f"Conclusion strength constraint:\n{conclusion_strength_en}\n\n"
        f"YOLO candidate regions JSON:\n{region_text}\n\n"
        "Return only compact JSON with these keys: findings, impression, limitations, recommendations.\n"
        "Each value must be an array of short English strings. Mention YOLO candidate uncertainty when appropriate. Do not add markdown. Do not ask for more information."
    )


def empty_stage1_result(reason: str) -> dict[str, list[str]]:
    return {
        "findings": [],
        "impression": [],
        "limitations": [reason],
        "recommendations": [],
    }


def parse_stage1_json(text: str, allow_free_text_fallback: bool = True) -> dict[str, list[str]]:
    stripped = strip_thinking(text)
    match = re.search(r"\{.*\}", stripped, flags=re.S)
    candidate = match.group(0) if match else stripped
    parsed_json = False
    try:
        payload = json.loads(candidate)
        parsed_json = isinstance(payload, dict)
    except Exception:
        payload = {}
    if not parsed_json and not allow_free_text_fallback:
        return empty_stage1_result("The visual model did not return valid structured JSON, so no image fact was safely reused.")
    result: dict[str, list[str]] = {}
    for key in ("findings", "impression", "limitations", "recommendations"):
        value = payload.get(key, [])
        if isinstance(value, str):
            result[key] = [value.strip()] if value.strip() else []
        elif isinstance(value, list):
            result[key] = [str(item).strip() for item in value if str(item).strip()]
        else:
            result[key] = []
    if not any(result.values()):
        if not allow_free_text_fallback:
            return empty_stage1_result("The visual model returned structured JSON without reusable image facts.")
        result = parse_stage1_free_text(stripped)
    return result


def merge_stage1_with_bridge(stage1: dict[str, list[str]], bridge: dict[str, list[str]]) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    weak_markers = (
        "no definite acute cardiopulmonary process",
        "no acute cardiopulmonary abnormality",
        "does not show an obvious focal acute abnormality",
    )
    for key in ("findings", "impression", "limitations", "recommendations"):
        current = list(stage1.get(key, []) or [])
        bridge_items = list(bridge.get(key, []) or [])
        current_text = " ".join(current).lower()
        is_weak = (not current) or any(marker in current_text for marker in weak_markers)
        if key in {"findings", "impression"} and bridge_items and is_weak:
            merged[key] = unique_keep_order(bridge_items + current)
        else:
            merged[key] = unique_keep_order(current + bridge_items)
    return {
        key: unique_keep_order([translate_fact(item) for item in values])[:4 if key == "findings" else 2]
        for key, values in merged.items()
    }


def merge_stage1_with_bridge_en(stage1: dict[str, list[str]], bridge: dict[str, list[str]]) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    weak_markers = (
        "no definite acute cardiopulmonary process",
        "no acute cardiopulmonary abnormality",
        "does not show an obvious focal acute abnormality",
    )
    for key in ("findings", "impression", "limitations", "recommendations"):
        current = list(stage1.get(key, []) or [])
        bridge_items = list(bridge.get(key, []) or [])
        current_text = " ".join(current).lower()
        is_weak = (not current) or any(marker in current_text for marker in weak_markers)
        if key in {"findings", "impression"} and bridge_items and is_weak:
            merged[key] = unique_keep_order(bridge_items + current)
        else:
            merged[key] = unique_keep_order(current + bridge_items)
    return {
        key: unique_keep_order([str(item).strip().rstrip(".") + "." for item in values if str(item).strip()])[:4 if key == "findings" else 2]
        for key, values in merged.items()
    }


def build_detector_only_stage1(
    detector_fact_bridge: dict[str, list[str]],
    *,
    visual_review_mode: str,
    report_language: str,
) -> dict[str, list[str]]:
    stage1 = {key: list(detector_fact_bridge.get(key, []) or []) for key in ("findings", "impression", "limitations", "recommendations")}
    if report_language == "en":
        if visual_review_mode == "detector_json_only":
            stage1.setdefault("limitations", []).append(
                "The VLM was not loaded because trusted detector localization was available; the report is grounded in detector JSON and patient context."
            )
        else:
            stage1.setdefault("limitations", []).append(
                "The VLM was intentionally disabled; conclusions must remain conservative and detector-grounded."
            )
    else:
        if visual_review_mode == "detector_json_only":
            stage1.setdefault("limitations", []).append(
                "本次检测JSON已提供可信候选定位，系统按轻量路径跳过VLM复核；报告仅基于检测结构化事实、患者信息和肺炎知识库组织。"
            )
        else:
            stage1.setdefault("limitations", []).append(
                "本次按配置禁用VLM复核，结论必须保持保守并以检测结构化事实为依据。"
            )
    return {
        key: unique_keep_order([str(item).strip().rstrip(".。") + ("." if report_language == "en" else "。") for item in values if str(item).strip()])[:4 if key == "findings" else 3]
        for key, values in stage1.items()
    }


def decide_vlm_usage(
    *,
    trigger_policy: str,
    trusted_detections: list[dict[str, Any]],
    weak_detections: list[dict[str, Any]],
    top_yolo_confidence: float,
    positive_context: dict[str, Any],
    skip_min_confidence: float,
) -> tuple[bool, str, str]:
    policy = str(trigger_policy or "auto").strip().lower()
    if policy == "always":
        return True, "vlm_forced", "VLM forced by --vlm-trigger-policy always."
    if policy == "never":
        return False, "detector_json_only_no_vlm", "VLM disabled by --vlm-trigger-policy never."
    if trusted_detections and float(top_yolo_confidence) >= float(skip_min_confidence):
        return False, "detector_json_only", "Trusted detector JSON is sufficient for the lightweight report path."
    if trusted_detections:
        return True, "yolo_guided", "Detector has trusted boxes, but top confidence is below the VLM skip threshold."
    if weak_detections:
        return True, "medgemma_whole_image_review", "Only low-confidence detector hints are available, so VLM review is needed."
    if positive_context.get("positive"):
        return True, "medgemma_whole_image_review", "Pneumonia-positive context is present but no trusted localization exists."
    return True, "medgemma_whole_image_review", "No trusted detector localization exists."


def parse_stage1_free_text(text: str) -> dict[str, list[str]]:
    lower = text.lower()
    findings = []
    impression = []
    limitations = []
    recommendations = []
    if "opacity" in lower and any(token in lower for token in ("patchy", "focal", "candidate", "left lung", "right lung", "lung zone")):
        findings.append("Patchy focal opacity is present in the detector-supported candidate region.")
    if "infiltrate" in lower or "infiltration" in lower:
        findings.append("Subtle infiltrative opacity may be present in the detector-supported candidate region.")
    if "suggestive of pneumonia" in lower or "possible pneumonia" in lower:
        impression.append("Detector-supported focal opacity may reflect inflammatory change and correlation for possible pneumonia is suggested.")
    if "heart" in lower and ("normal" in lower or "not enlarged" in lower):
        findings.append("Heart size is not enlarged.")
    if "mediastinum" in lower and ("unremarkable" in lower or "normal" in lower):
        findings.append("Mediastinum is unremarkable.")
    if "lungs are clear" in lower or "lungs clear" in lower:
        findings.append("Lungs are clear.")
    if "clear" in lower or "no focal" in lower or "no acute" in lower:
        findings.append("No focal air-space consolidation is evident.")
    if "no pleural effusion" in lower:
        findings.append("No pleural effusion is seen.")
    if "no pneumothorax" in lower:
        findings.append("No pneumothorax is seen.")
    if "normal chest x-ray" in lower:
        impression.append("No acute cardiopulmonary abnormality is identified.")
    if "overlay" in lower or "limited" in lower or "box" in lower:
        limitations.append("Image overlays and detection boxes partially limit fine-detail assessment.")
    if "requires clinical correlation" in lower or "clinical correlation" in lower:
        recommendations.append("Correlate with clinical symptoms and the original image review.")
    if "no acute" in lower:
        impression.append("No acute cardiopulmonary abnormality is identified.")
    if not findings:
        limitations.append("The model output did not provide a structured image finding that could be safely reused.")
    if not impression:
        limitations.append("The model output did not provide a structured impression that could be safely reused.")
    if not limitations:
        limitations.append("Single frontal image and annotation overlays limit fine-detail assessment.")
    if not recommendations:
        recommendations.append("Correlate with clinical symptoms and the original image review.")
    return {
        "findings": findings[:4],
        "impression": impression[:2],
        "limitations": limitations[:2],
        "recommendations": recommendations[:2],
    }


def translate_fact(text: str) -> str:
    lower = text.lower()
    if "did not provide a structured image finding" in lower:
        return "自动复核未提供更多可确认的新增影像定位信息。"
    if "did not provide a structured impression" in lower:
        return "自动复核对病变性质判断仍存在不确定性。"
    if "heart" in lower and ("not enlarged" in lower or "normal" in lower):
        return "心影大小未见明显增大。"
    if "mediastinum" in lower and ("normal" in lower or "unremarkable" in lower):
        return "纵隔影未见明显增宽。"
    if "the chest radiograph does not show an obvious focal acute abnormality" in lower:
        return "胸片未见明确局灶性急性异常。"
    if "no focal" in lower and ("consolidation" in lower or "air-space" in lower):
        return "双肺未见明确局灶性肺泡实变影。"
    if "lung" in lower and ("clear" in lower or "grossly clear" in lower or "no air-space" in lower):
        return "双肺透亮度尚可，未见明确局灶性实变影。"
    if "consolidation" in lower and ("no" in lower or "without" in lower):
        return "未见明确肺实变征象。"
    if "pleural effusion" in lower and ("no" in lower or "without" in lower):
        return "未见明确胸腔积液征象。"
    if "pneumothorax" in lower and ("no" in lower or "without" in lower):
        return "未见明确气胸征象。"
    if "overlay" in lower or "box" in lower or "mask" in lower or "limited" in lower:
        return "图像存在检测框或局部遮挡标注，局部细节观察可能受限。"
    if "yolo" in lower and "single frontal view" in lower and "limit" in lower:
        return "YOLO标注框及单张正位胸片均会限制对细微结构的进一步判断。"
    if "corresponding to the yolo candidate box" in lower:
        return "对应YOLO候选框区域可见可疑异常影。"
    if "correlate for possible pneumonia" in lower:
        return "对应YOLO候选区域存在肺炎可能，需结合临床与原始影像进一步复核。"
    if "possible focal patchy opacity" in lower and "detector-supported region" in lower:
        return "对应标注提示区域可见可疑局灶性片状高密度影。"
    if "detector-supported regional opacity may reflect inflammatory change" in lower or "pneumonia cannot be excluded" in lower:
        return "对应标注提示区域可疑炎性高密度影，肺炎可能性不能完全排除。"
    if "detector-supported focal opacity is suspicious for inflammatory change" in lower:
        return "对应标注提示区域存在可疑炎性高密度影，建议结合临床进一步判断。"
    if "detector-supported focal opacity candidate is present" in lower:
        return "对应标注提示区域存在局灶性高密度影候选，单张胸片下仍需保持不确定性。"
    if "detector-supported focal abnormality candidate is present" in lower:
        return "对应标注提示区域存在局灶性异常候选，需结合原始影像进一步复核。"
    if "detector-guided lesion localization was provided" in lower:
        return "当前结论结合标注提示区域进行了定位复核。"
    if "no definite acute cardiopulmonary process" in lower or "no acute cardiopulmonary abnormality" in lower or "normal chest x-ray" in lower:
        return "未见明确急性心肺异常。"
    if "no acute" in lower:
        return "未见明确急性心肺异常。"
    if "correlate" in lower or "clinical" in lower:
        return "建议结合临床症状、体征及原始影像综合判断。"
    return text.strip().rstrip(".。") + "。"


def build_rule_based_report(
    stage1: dict[str, list[str]],
    regions: list[dict[str, Any]],
    detections: list[dict[str, Any]] | None = None,
    patient_info: dict[str, Any] | None = None,
    visual_review_mode: str = "yolo_guided",
    report_language: str = "zh",
) -> str:
    report_language = normalize_report_language(report_language)
    if report_language == "en":
        findings = unique_keep_order([str(item).strip().rstrip(".") + "." for item in stage1.get("findings", []) if str(item).strip()])
        impression = unique_keep_order([str(item).strip().rstrip(".") + "." for item in stage1.get("impression", []) if str(item).strip()])
        limitations = unique_keep_order([str(item).strip().rstrip(".") + "." for item in stage1.get("limitations", []) if str(item).strip()])
        recommendations = unique_keep_order([str(item).strip().rstrip(".") + "." for item in stage1.get("recommendations", []) if str(item).strip()])
        detections = detections or []
        if regions:
            hints = "; ".join(translate_location_to_en(str(item.get("anatomic_hint", ""))) or str(item.get("anatomic_hint", "")) for item in regions[:2])
            if hints:
                limitations.append(f"Candidate visual review was focused on {hints}; final interpretation still requires original-image review.")
        if detections:
            top_det = detections[0]
            findings.insert(0, f"The detector-supported candidate region corresponds to {detector_candidate_phrase_en(top_det)}.")
        whole_image_review = visual_review_mode == "medgemma_whole_image_review"
        findings = unique_keep_order(findings)
        if not findings:
            findings = ["The full-image visual review did not return a structured image finding that could be safely reused."]
        impression = unique_keep_order(impression)
        if not impression:
            impression = (
                ["The full-image visual review did not form a safely reusable structured imaging impression."]
                if whole_image_review
                else ["No definite acute cardiopulmonary abnormality is identified from the reusable upstream facts."]
            )
        limitations = unique_keep_order(limitations) or ["Single frontal chest radiograph and annotation overlays limit fine-detail assessment."]
        recommendations = unique_keep_order(recommendations) or ["Correlate with clinical symptoms and original image review."]
        lines = [
            "# Chest X-ray Structured Report",
            "## Exam Information",
            "- Exam type: Chest radiograph, frontal view.",
        ]
        if patient_info:
            lines.append(f"- Patient context: {format_patient_info(patient_info, report_language='en')}")
        lines.extend(
            [
                "",
                "## Imaging Findings",
                *[f"- {item}" for item in findings[:4]],
                "",
                "## Impression",
                *[f"- {item}" for item in impression[:2]],
                "",
                "## Limitations",
                *[f"- {item}" for item in limitations[:2]],
                "",
                "## Clinical Pathway Suggestions",
                *[f"- {item}" for item in recommendations[:2]],
            ]
        )
        return "\n".join(lines).strip()

    findings = [translate_fact(item) for item in stage1.get("findings", [])]
    impression = [translate_fact(item) for item in stage1.get("impression", [])]
    limitations = [translate_fact(item) for item in stage1.get("limitations", [])]
    recommendations = [translate_fact(item) for item in stage1.get("recommendations", [])]
    detections = detections or []

    if regions:
        hints = "；".join(item["anatomic_hint"] for item in regions[:2])
        limitations.append(f"标注提示区域主要位于{hints}，局部判断仍需结合原始影像进一步复核。")
    if detections:
        top_det = detections[0]
        candidate_phrase = str(top_det.get("candidate_phrase_zh", top_det.get("class_cn", "异常候选"))).replace("候选", "").strip()
        if candidate_phrase and "可疑" not in candidate_phrase:
            candidate_phrase = f"{candidate_phrase}可疑"
        findings.insert(
            0,
            f"{candidate_phrase}对应区域已结合当前标注影像进行复核。",
        )
    whole_image_review = visual_review_mode == "medgemma_whole_image_review"
    positive_context = pneumonia_positive_context(patient_info, report_language="zh")
    findings = unique_keep_order(findings)
    if positive_context.get("positive") and not detections:
        findings = unique_keep_order(
            [
                "本次自动检测未形成可信肺炎相关定位框，不能据此否定肺炎阳性背景。",
                "多模态全图复核未提供可安全复用的具体病灶部位与范围时，应避免编造定位所见。",
                *findings,
            ]
        )
        if not impression or any("未见明确急性心肺异常" in item or "未形成可安全复用" in item for item in impression):
            impression = [
                "结合上游肺炎阳性标签，本次自动影像链路未能可靠定位肺炎相关影像灶，需人工复核原始胸片确认部位与范围。"
            ]
        limitations.append("肺炎阳性标签不是影像定位事实，不能替代放射科医生对原始影像的复核。")
        recommendations.append("建议结合原始影像、症状体征和炎症指标重新确认肺炎病灶位置及范围。")
    if not findings:
        findings = ["MedGemma全图复核未返回可安全复用的结构化影像所见。"]
    if not whole_image_review and not any("心影" in item for item in findings):
        findings.insert(0, "心影大小未见明显增大。")
    if not whole_image_review and not any(any(token in item for token in ("双肺", "透亮度", "局灶性实变", "肺泡实变", "肺实变")) for item in findings):
        findings.append("双肺透亮度尚可，未见明确局灶性实变影。")
    if not whole_image_review and not any("胸腔积液" in item for item in findings):
        findings.append("未见明确胸腔积液征象。")
    if not whole_image_review and not any("气胸" in item for item in findings):
        findings.append("未见明确气胸征象。")
    impression = unique_keep_order(impression)
    if not impression:
        impression = ["模型全图复核未形成可安全复用的确定性影像印象。"] if whole_image_review else ["未见明确急性心肺异常。"]
    limitations = unique_keep_order(limitations) or ["单张正位胸片对细小病灶及隐匿性病变显示有限。"]
    recommendations = unique_keep_order(recommendations) or ["建议结合临床症状、体征及原始影像综合判断。"]

    return "\n".join(
        [
            "# 胸部X线结构化报告",
            "## 检查信息",
            "- 检查类型：胸部X线正位片",
            f"- 患者信息：{patient_summary(patient_info)}",
            "",
            "## 影像所见",
            *[f"- {item}" for item in findings[:4]],
            "",
            "## 印象",
            *[f"- {item}" for item in impression[:2]],
            "",
            "## 局限性",
            *[f"- {item}" for item in limitations[:2]],
            "",
            "## 建议",
            *[f"- {item}" for item in recommendations[:2]],
        ]
    ).strip()


def build_formal_medical_report(
    stage1: dict[str, list[str]],
    detections: list[dict[str, Any]],
    patient_info: dict[str, Any] | None,
) -> str:
    diagnostic_prior = build_diagnostic_prior(detections)
    report_phrase = str(diagnostic_prior.get("main_lesion_report_phrase_zh", "可疑异常影")).strip()
    location_phrase = str(diagnostic_prior.get("main_region_zh", "")).strip()
    abnormality_phrase = str(diagnostic_prior.get("main_abnormality_zh", "可疑异常影")).strip()
    top_det = detections[0] if detections else {}
    confidence = float(top_det.get("confidence", 0.0) or 0.0)
    class_name = str(top_det.get("class", "") or "")
    pneumonia_related = bool(top_det.get("pneumonia_related", False))
    findings: list[str] = []
    impression: list[str] = []
    limitations: list[str] = []
    recommendations: list[str] = []

    if detections:
        findings.append(
            build_primary_finding_sentence(location_phrase, abnormality_phrase, pneumonia_related, confidence)
        )

    for item in stage1.get("findings", []):
        translated = translate_fact(item)
        if translated and translated not in findings and not any(
            token in translated for token in ("建议结合临床", "未见明确急性心肺异常", "当前结论结合标注提示区域进行了定位复核")
        ):
            findings.append(translated)

    if not detections:
        findings.extend(
            [
                "心影大小未见明显增大。",
                "双肺未见明确局灶性实变影。",
                "未见明确胸腔积液征象。",
                "未见明确气胸征象。",
            ]
        )

    adaptive_negatives = build_adaptive_negative_findings(detections, abnormality_phrase, confidence)
    if not any("心影" in item for item in findings) and lesion_severity_label(abnormality_phrase, confidence) == "high":
        findings.insert(0, "心影大小未见明显增大。")
    for negative in adaptive_negatives:
        if negative not in findings:
            findings.append(negative)

    if detections and pneumonia_related:
        impression.append(
            build_primary_impression_sentence(location_phrase, abnormality_phrase, True, confidence)
        )
    elif detections:
        impression.append(
            build_primary_impression_sentence(location_phrase, abnormality_phrase, False, confidence)
        )
    else:
        impression.append("当前图像未见明确急性心肺异常。")

    limitations.append("图像存在检测框或局部遮挡标注，局部细节观察可能受限。")
    if detections:
        limitations.append("当前报告结合标注提示区域进行了定位复核，最终判断仍需结合原始影像。")
    else:
        limitations.append("单张正位胸片对细小病灶及隐匿性改变的显示存在一定局限。")

    recommendations.append(build_clinical_recommendation(patient_info, pneumonia_related, confidence))

    findings = unique_report_items(findings)[:4]
    impression = unique_report_items(impression)[:2]
    limitations = unique_report_items(limitations)[:2]
    recommendations = unique_report_items(recommendations)[:1]
    findings, impression = compress_findings_and_impression(
        findings,
        impression,
        report_phrase,
        location_phrase=location_phrase,
        abnormality_phrase=abnormality_phrase,
        pneumonia_related=pneumonia_related,
        confidence=confidence,
    )
    findings = rewrite_radiology_findings(
        findings,
        location_phrase=location_phrase,
        abnormality_phrase=abnormality_phrase,
        pneumonia_related=pneumonia_related,
        confidence=confidence,
    )
    impression = rewrite_radiology_impression(
        impression,
        location_phrase=location_phrase,
        abnormality_phrase=abnormality_phrase,
        pneumonia_related=pneumonia_related,
        confidence=confidence,
    )
    if not detections:
        findings = unique_report_items(
            [
                "心影大小未见明显增大。",
                "双肺未见明确局灶性实变影。",
                "未见明确胸腔积液征象。",
                "未见明确气胸征象。",
            ]
        )
        impression = ["当前图像未见明确急性心肺异常。"]
    limitations = rewrite_radiology_limitations(limitations)
    recommendations = rewrite_radiology_recommendations(recommendations)
    expert_sections = build_expert_medical_sections(
        detections,
        patient_info,
        location_phrase,
        abnormality_phrase,
        pneumonia_related,
        confidence,
    )

    return "\n".join(
        [
            "# 胸部X线医学综合报告",
            str(expert_sections["profile"]),
            "",
            "## 检查信息",
            "- 检查类型：胸部X线正位片",
            f"- 患者信息：{patient_summary(patient_info)}",
            "",
            "## AI影像检测摘要",
            f"- {expert_sections['ai_summary']}",
            "",
            "## 影像所见",
            *[f"- {item}" for item in findings],
            "",
            "## 印象",
            *[f"- {item}" for item in impression],
            "",
            "## 病情深度剖析",
            *[f"- {item}" for item in expert_sections["evidence_chain"]],
            "",
            "## 鉴别诊断提示",
            *[f"- {item}" for item in expert_sections["differential"]],
            "",
            "## 风险提示",
            *[f"- {item}" for item in expert_sections["risk_warning"]],
            "",
            "## 局限性",
            *[f"- {item}" for item in limitations],
            "",
            "## 临床路径建议",
            *[f"- {item}" for item in expert_sections["clinical_path"]],
            *[f"- {item}" for item in recommendations],
            "",
            "## 总结",
            f"- {expert_sections['summary']}",
        ]
    ).strip()


def compress_findings_and_impression(
    findings: list[str],
    impression: list[str],
    report_phrase: str,
    *,
    location_phrase: str = "",
    abnormality_phrase: str = "",
    pneumonia_related: bool = False,
    confidence: float = 0.0,
) -> tuple[list[str], list[str]]:
    abnormal_like = [
        item for item in findings
        if any(token in item for token in ("高密度影", "炎性", "片状", "局灶性", "可疑异常影"))
    ]
    if len(abnormal_like) >= 2:
        merged_main = build_primary_finding_sentence(
            location_phrase or report_phrase,
            abnormality_phrase or "局灶性片状高密度影",
            pneumonia_related,
            confidence,
        )
        new_findings = []
        inserted = False
        for item in findings:
            if item in abnormal_like:
                if not inserted:
                    new_findings.append(merged_main)
                    inserted = True
                continue
            new_findings.append(item)
        findings = unique_report_items(new_findings)

    if any(any(token in item for token in ("肺炎可能性不能完全排除", "炎性改变", "炎性高密度影")) for item in impression):
        impression = [item for item in impression if "未见明确急性心肺异常" not in item]
    if impression and location_phrase:
        primary_impression = build_primary_impression_sentence(
            location_phrase,
            abnormality_phrase or "可疑异常影",
            pneumonia_related,
            confidence,
        )
        impression_like = [
            item for item in impression
            if any(token in item for token in ("炎性", "肺炎", "病变", "异常影", "进一步复核", "综合判断"))
        ]
        if impression_like:
            new_impression = []
            inserted = False
            for item in impression:
                if item in impression_like:
                    if not inserted:
                        new_impression.append(primary_impression)
                        inserted = True
                    continue
                new_impression.append(item)
            impression = unique_report_items(new_impression)
    return findings[:4], impression[:2]


def rewrite_radiology_findings(
    findings: list[str],
    *,
    location_phrase: str = "",
    abnormality_phrase: str = "",
    pneumonia_related: bool = False,
    confidence: float = 0.0,
) -> list[str]:
    rewritten = []
    severity = lesion_severity_label(abnormality_phrase, confidence)
    canonical_main = build_primary_finding_sentence(
        location_phrase,
        abnormality_phrase or "局灶性片状高密度影",
        pneumonia_related,
        confidence,
    )
    for item in findings:
        text = item.strip()
        text = text.replace("对应标注提示区域可见", "")
        text = text.replace("标注提示区域位于", "")
        text = text.replace("相应部位，局部可见", "")
        text = text.replace("当前标注影像", "当前影像")
        text = re.sub(r"\s+", "", text)
        if "心影大小未见明显增大" in text:
            if severity == "high":
                rewritten.append("心影大小未见明显增大。")
            continue
        if "胸腔积液" in text:
            rewritten.append("未见明确胸腔积液征象。")
            continue
        if "气胸" in text:
            if severity == "high":
                rewritten.append("未见明确气胸征象。")
            continue
        if "纵隔" in text and any(token in text for token in ("未见明显增宽", "无明显增宽")):
            if severity == "high":
                rewritten.append("纵隔影未见明显增宽。")
            continue
        if any(token in text for token in ("高密度影", "浸润影", "实变影", "炎性改变", "可疑异常影")):
            rewritten.append(canonical_main)
            continue
        rewritten.append(item.rstrip("。") + "。")
    result = unique_report_items(rewritten)
    primary_key = report_semantic_key(canonical_main)
    if primary_key:
        primary_count = 0
        filtered = []
        for item in result:
            if report_semantic_key(item) == primary_key:
                primary_count += 1
                if primary_count > 1:
                    continue
            filtered.append(item)
        result = filtered
    if any("高密度影" in item or "浸润影" in item or "实变影" in item for item in result):
        generic_limit = 0
        filtered = []
        for item in result:
            if any(token in item for token in ("心影大小未见明显增大", "未见明确胸腔积液征象", "未见明确气胸征象", "纵隔影未见明显增宽")):
                generic_limit += 1
                max_generics = 2 if severity == "high" else 1
                if generic_limit > max_generics:
                    continue
            filtered.append(item)
        result = filtered
    return result[:4]


def rewrite_radiology_impression(
    impression: list[str],
    *,
    location_phrase: str = "",
    abnormality_phrase: str = "",
    pneumonia_related: bool = False,
    confidence: float = 0.0,
) -> list[str]:
    rewritten = []
    canonical_main = build_primary_impression_sentence(
        location_phrase,
        abnormality_phrase or "可疑异常影",
        pneumonia_related,
        confidence,
    )
    for item in impression:
        text = item.strip()
        if any(token in text for token in ("肺炎可能性不能完全排除", "炎性高密度影", "炎性改变", "炎性病变", "病变可能", "异常影", "进一步复核")):
            rewritten.append(canonical_main)
            continue
        if "建议结合临床" in text:
            continue
        rewritten.append(text.rstrip("。") + "。")
    if not rewritten and location_phrase:
        rewritten.append(canonical_main)
    return unique_report_items(rewritten)[:2]


def rewrite_radiology_limitations(limitations: list[str]) -> list[str]:
    rewritten = []
    for item in limitations:
        text = item.strip()
        if "未返回可安全复用的结构化影像所见" in text:
            rewritten.append("自动复核未提供更多可确认的新增影像定位信息。")
            continue
        if "未形成可安全复用的确定性影像印象" in text:
            rewritten.append("自动复核对病变性质判断仍存在不确定性。")
            continue
        if "肺炎阳性标签不是影像定位事实" in text:
            rewritten.append("肺炎阳性病例背景不能替代原始影像定位复核。")
            continue
        if "检测框" in text or "遮挡" in text:
            rewritten.append("受标注覆盖影响，局部细节观察存在一定局限。")
            continue
        if "定位复核" in text or "原始影像" in text:
            rewritten.append("本次判断主要基于标注提示区域的定位复核，最终结论仍需结合原始影像。")
            continue
        rewritten.append(text.rstrip("。") + "。")
    return unique_report_items(rewritten)[:2]


def rewrite_radiology_recommendations(recommendations: list[str]) -> list[str]:
    rewritten = []
    for item in recommendations:
        text = item.strip()
        if any(token in text for token in ("结合临床", "原始影像", "复查")):
            rewritten.append(text.rstrip("。") + "。")
            continue
        rewritten.append(text.rstrip("。") + "。")
    return unique_report_items(rewritten)[:1]


def unique_keep_order(items: list[str]) -> list[str]:
    result = []
    for item in items:
        normalized = re.sub(r"\s+", "", item)
        if not item or any(re.sub(r"\s+", "", old) == normalized for old in result):
            continue
        result.append(item)
    return result


def report_semantic_key(item: str) -> str:
    normalized = re.sub(r"\s+", "", item or "")
    if not normalized:
        return ""
    if "心影" in normalized and ("未见明显增大" in normalized or "不大" in normalized):
        return "normal_heart_size"
    if "纵隔" in normalized and ("未见明显增宽" in normalized or "无明显增宽" in normalized):
        return "normal_mediastinum"
    if any(token in normalized for token in ("局灶性实变", "肺泡实变", "肺实变", "实变影")) and any(
        token in normalized for token in ("未见明确", "未见", "无明确")
    ):
        return "no_focal_consolidation"
    if "胸腔积液" in normalized and any(token in normalized for token in ("未见明确", "未见", "无明确")):
        return "no_pleural_effusion"
    if "气胸" in normalized and any(token in normalized for token in ("未见明确", "未见", "无明确")):
        return "no_pneumothorax"
    if "急性心肺异常" in normalized and any(token in normalized for token in ("未见明确", "未见", "无明确")):
        return "no_acute_cardiopulmonary_abnormality"
    if any(token in normalized for token in ("检测框", "标注", "遮挡")) and any(
        token in normalized for token in ("受限", "限制", "局限")
    ):
        return "annotation_limitation"
    return normalized


def unique_report_items(items: list[str]) -> list[str]:
    result = []
    seen = set()
    for item in items:
        item = (item or "").strip()
        key = report_semantic_key(item)
        if not item or key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def dedupe_report_sections(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    in_list_section = False
    seen_in_section: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            in_list_section = stripped in {
                "## 影像所见",
                "## 印象",
                "## 局限性",
                "## 建议",
                "## Imaging Findings",
                "## Impression",
                "## Limitations",
                "## Clinical Pathway Suggestions",
            }
            seen_in_section = set()
            output.append(line)
            continue
        if in_list_section and stripped.startswith("- "):
            item = stripped[2:].strip()
            key = report_semantic_key(item)
            if key in seen_in_section:
                continue
            seen_in_section.add(key)
        output.append(line)
    return "\n".join(output).strip()


def extract_report_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current_section = ""
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            current_section = line
            sections.setdefault(current_section, [])
            continue
        if current_section and line.startswith("- "):
            sections[current_section].append(line[2:].strip())
    return sections


def report_has_actionable_impression(text: str, report_language: str = "zh") -> bool:
    sections = extract_report_sections(text)
    items = sections.get(section_name(report_language, "## 印象"), [])
    if not items:
        return False
    lesion_tokens = (
        ("opacity", "inflammatory", "abnormal", "consolidation", "infiltrat", "effusion", "pneumothorax", "pneumonia", "nodule", "mass")
        if report_language == "en"
        else ("高密度影", "炎性", "病变", "异常影", "实变", "浸润", "积液", "气胸", "肺炎")
    )
    for item in items:
        normalized = re.sub(r"\s+", "", item.lower() if report_language == "en" else item)
        if any(token in normalized for token in lesion_tokens):
            return True
    return False


def prune_overgeneric_findings(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    current_section = ""
    finding_items: list[str] = []

    def flush_findings() -> None:
        nonlocal finding_items
        if current_section != "## 影像所见":
            return
        generic_patterns = (
            "心影大小未见明显增大",
            "纵隔影未见明显增宽",
            "双肺透亮度尚可",
            "未见明确胸腔积液征象",
            "未见明确气胸征象",
        )
        abnormal_like = [
            item for item in finding_items
            if any(token in item for token in ("高密度影", "浸润", "实变", "肺炎", "病灶", "候选区域", "对应", "斑片"))
        ]
        if abnormal_like:
            kept: list[str] = []
            generic_count = 0
            for item in finding_items:
                is_generic = any(pattern in item for pattern in generic_patterns)
                if is_generic:
                    generic_count += 1
                    if generic_count > 2:
                        continue
                kept.append(item)
            finding_items = kept
        for item in finding_items:
            output.append(f"- {item}")
        finding_items = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            flush_findings()
            current_section = stripped
            output.append(line)
            continue
        if current_section == "## 影像所见" and stripped.startswith("- "):
            finding_items.append(stripped[2:].strip())
            continue
        flush_findings()
        output.append(line)
    flush_findings()
    return "\n".join(output).strip()


def build_stage2_prompt(
    stage1: dict[str, list[str]],
    rule_report: str,
    detections: list[dict[str, Any]] | None = None,
    patient_info: dict[str, Any] | None = None,
    visual_review_mode: str = "yolo_guided",
    weak_detections: list[dict[str, Any]] | None = None,
    report_language: str = "zh",
    rag_context: str = "",
) -> str:
    report_language = normalize_report_language(report_language)
    style_prompt = build_safe_style_constraints(load_report_style_prompt(report_language), report_language)
    pneumonia_prior = build_pneumonia_prior_summary_en(detections or []) if report_language == "en" else build_pneumonia_prior_summary(detections or [])
    diagnostic_prior = build_diagnostic_prior(detections or [])
    patient_text = format_patient_info(patient_info, report_language=report_language)
    positive_context = pneumonia_positive_context(patient_info, report_language=report_language)
    negative_whitelist_text = "；".join(diagnostic_prior.get("negative_whitelist_zh", [])) or "无额外阴性征象白名单"
    if report_language == "en":
        if visual_review_mode == "medgemma_whole_image_review":
            workflow_text = (
                "YOLO did not provide reliable detection boxes, or all boxes were below the confidence threshold. "
                "The real MedGemma full-image review output is the primary visual fact source for this run. "
                "You may organize suspicious visual findings and text-only localization only if they are present in the upstream facts; never fabricate bbox, confidence, or definite lesions from weak hints."
            )
            yolo_status_text = f"Trusted YOLO detections: none. Low-confidence weak hints: {len(weak_detections or [])}. Weak hints are not reportable lesion facts."
            pneumonia_prior = "No trusted YOLO pneumonia-related candidate was provided. If MedGemma did not clearly describe a suspicious visual finding, keep the conclusion conservative."
            if positive_context.get("positive"):
                pneumonia_prior = (
                    str(positive_context.get("text") or "")
                    + " If imaging localization is not reliable, write a pneumonia-positive-context report with explicit localization uncertainty, not a normal report."
                )
            negative_whitelist_text = "No automatic negative-finding whitelist; do not add normal heart size, no pleural effusion, or no pneumothorax unless supported by upstream facts."
        else:
            workflow_text = "The detector provides candidate lesion locations, the multimodal model reviews those regions, and you only organize the upstream fact draft into a formal English report."
            yolo_status_text = f"Trusted YOLO detection count: {len(detections or [])}."
        return (
            f"You are a rigorous chest X-ray report editor. {workflow_text}\n"
            "Do not add new lesion locations, classes, severity, treatment plans, or pneumonia conclusions that are not supported by detector results or upstream model facts.\n"
            "If candidate regions and visual review are inconsistent, use conservative wording such as possible, suspicious, limited, or needs original-image review.\n"
            "Write in formal radiology style, not as engineering logs or model explanations. Do not mention YOLO, bbox, JSON, candidate-box IDs, or algorithm names in the final report.\n"
            "Do not add exam dates, staff, device details, CT results, portable CT, inpatient interventions, medication doses, or any fact absent from the fact draft.\n"
            "Do not include fake data, simulated data, virtual data, example data, placeholders, file paths, data-source notes, or filler unknown/not-provided lines.\n"
            "Do not repeat one candidate abnormality across sections as filler. Each section must serve a distinct clinical documentation purpose.\n"
            "Do not output reasoning, English prefaces outside the report, references, notes, placeholders, JSON, or code blocks.\n\n"
            f"Visual review mode: {visual_review_mode}\n"
            f"{yolo_status_text}\n"
            f"MedGemma capability boundary: {medgemma_detection_capability_note(report_language)}\n\n"
            f"Patient information:\n{patient_text}\n\n"
            f"Known pneumonia-positive context:\n{positive_context.get('text') or 'No user-provided pneumonia-positive label.'}\n\n"
            f"Pneumonia prior:\n{pneumonia_prior}\n\n"
            f"Primary lesion prior:\n{diagnostic_prior.get('main_lesion_summary_en', diagnostic_prior.get('main_lesion_summary_zh', ''))}\n\n"
            f"Allowed negative findings:\n{negative_whitelist_text}\n\n"
            f"Pneumonia RAG knowledge snippets, for Chinese medical knowledge grounding only; do not copy citations into the report or add patient facts from literature:\n{rag_context or 'No RAG context was retrieved.'}\n\n"
            f"Conclusion strength constraint:\n{diagnostic_prior.get('conclusion_strength_en', diagnostic_prior.get('conclusion_strength_zh', ''))}\n\n"
            f"Fact draft. You may only polish and organize these facts; do not add medical facts:\n{rule_report}\n\n"
            f"Report style requirements:\n{style_prompt}\n\n"
            "Now produce the final report directly from the fact draft.\n"
            "The final report must contain only these headings and grounded English bullet items:\n"
            "# Chest X-ray Medical Report\n"
            "## Exam Information\n"
            "## AI Imaging Summary\n"
            "## Imaging Findings\n"
            "## Impression\n"
            "## Clinical Analysis\n"
            "## Differential Considerations\n"
            "## Risk Notes\n"
            "## Limitations\n"
            "## Clinical Pathway Suggestions\n"
            "## Summary\n"
        )
    if visual_review_mode == "medgemma_whole_image_review":
        workflow_text = (
            "当前流程中，YOLO未提供可信检测框或检测置信度低于阈值；"
            "MedGemma全图复核输出是本轮可整理的主要影像事实来源。"
            "你可以整理MedGemma真实输出中的可疑影像表现和文字定位，但不得伪造bbox、置信度或把弱YOLO提示写成确定病灶。"
        )
        yolo_status_text = (
            f"YOLO可信检测：无；低置信度弱提示数量：{len(weak_detections or [])}。"
            "弱提示仅用于提示模型复核，不得作为正式病灶证据。"
        )
        pneumonia_prior = "YOLO未提供可信肺炎相关候选病灶；若MedGemma复核未明确可疑影像表现，应保持保守结论。"
        if positive_context.get("positive"):
            pneumonia_prior = (
                str(positive_context.get("text") or "")
                + " 如果影像链路无法可靠定位病灶，应输出“肺炎阳性背景下自动定位不足、需人工复核”的报告，不得写成阴性报告。"
            )
        negative_whitelist_text = "无自动阴性征象白名单；不得自行补写心影正常、无胸腔积液、无气胸等未由上游事实支持的阴性所见"
    else:
        workflow_text = "当前流程中，检测模型负责提供候选病灶部位，多模态模型负责区域复核，你只负责把事实底稿整理成正式中文报告。"
        yolo_status_text = f"YOLO可信检测数量：{len(detections or [])}。"
    return (
        f"你是一名严谨的中文胸部X线报告整理助手。{workflow_text}\n"
        "你不能自己新增新的病灶部位、类别、严重程度、治疗方案或未被检测结果/上游事实支持的肺炎结论。\n"
        "如果存在上游肺炎阳性标签，可以把它写为“病例背景/阳性先验”，但必须说明它不能替代影像定位证据。\n"
        "如果候选区域与图像复核并不一致，必须使用“可疑/候选/待结合原始影像复核”等保守表述。\n"
        "如果事实提示无明显急性异常，应保持保守结论，不要为了详细而编造肺炎、结节、纵隔肿块等。\n"
        "请写得像正式放射科中文报告，而不是工程日志或模型说明。最终输出中不要出现 YOLO、bbox、JSON、候选框编号、算法全称 等工程术语。\n"
        "RAG知识库只用于补充肺炎影像学和报告表达常识，不能把文献中的病例事实、部位、严重程度或治疗过程写成本患者事实。\n"
        "“影像所见”优先写异常相关所见，再补最少量必要阴性征象；不要机械补全一串泛化正常项。\n"
        "“印象”应比“影像所见”更凝练，尽量落到影像结论层，但若证据有限要明确保留不确定性；不要把“所见”整句重复一遍。\n"
        "“印象”不得只写成“建议结合临床/原始影像综合判断”这类建议句，必须先给出影像结论。\n"
        "“局限性”可提及标注区域、单张正位片、图像遮挡或信息有限，但表述应保持医学文书风格。\n"
        "禁止添加检查日期、检查人员、检查设备、检查环境、CT扫描结果、便携式CT、住院处置、药物剂量等事实底稿中没有的信息。\n"
        "禁止任何形式的假数据、模拟数据、虚拟数据、示例数据、占位符、文件路径、检查信息来源或为了凑字数而写的“未提供”条目。\n"
        "禁止用同一句候选异常反复填充病情剖析、鉴别诊断、风险提示、总结；每个章节必须承担不同医学功能。\n"
        "禁止输出“建议在影像提示区域内进行进一步检查和评估、密切监测和随访、风险评估和预防措施”等空泛模板句。\n"
        "禁止输出思考过程、英文前言、参考文献、备注、占位符、JSON。\n"
        "若你准备输出“Thinking Process”或步骤说明，请立即停止，并直接从标题开始输出最终报告。\n\n"
        f"视觉复核模式：{visual_review_mode}\n"
        f"{yolo_status_text}\n"
        f"MedGemma检测能力边界：{medgemma_detection_capability_note(report_language)}\n\n"
        f"患者信息：\n{patient_text}\n\n"
        f"已知肺炎阳性上下文：\n{positive_context.get('text') or '未提供肺炎阳性标签。'}\n\n"
        f"肺炎摘要先验：\n{pneumonia_prior}\n\n"
        f"主病灶摘要：\n{diagnostic_prior.get('main_lesion_summary_zh', '')}\n\n"
        f"阴性征象白名单：\n{negative_whitelist_text}\n\n"
        f"结论强度约束：\n{diagnostic_prior.get('conclusion_strength_zh', '')}\n\n"
        f"肺炎RAG知识片段（只用于医学知识和中文报告表达支撑，不得当成本患者新增事实，不得输出参考文献）：\n{rag_context or '未检索到可用补充知识。'}\n\n"
        f"事实底稿（只能在此基础上做语言润色和结构整理，不得新增医学事实）：\n{rule_report}\n\n"
        f"报告风格要求：\n{style_prompt}\n\n"
        "现在请以“事实底稿”为底稿进行医学文书化改写，直接输出正式报告正文。\n"
        "每个章节下面必须写真实报告内容，禁止复制“1条、2到4条、必须忠实、不得越权、概括主要候选异常”等任务说明文字。\n"
        "最终报告只能包含下面这些标题及其中文条目：\n"
        "# 胸部X线医学综合报告\n"
        "## 检查信息\n"
        "## AI影像检测摘要\n"
        "## 影像所见\n"
        "## 印象\n"
        "## 病情深度剖析\n"
        "## 鉴别诊断提示\n"
        "## 风险提示\n"
        "## 局限性\n"
        "## 临床路径建议\n"
        "## 总结\n"
    )


def normalize_report_markup(text: str) -> str:
    cleaned = strip_thinking(text)
    cleaned = re.sub(r"(?im)^```(?:markdown)?\s*$", "", cleaned)
    replacements = {
        "# Chest X-ray Structured Report": "# Chest X-ray Medical Report",
        "# Chest X-ray Report": "# Chest X-ray Medical Report",
        "# Chest X-Ray Medical Report": "# Chest X-ray Medical Report",
        "# Chest Xray Medical Report": "# Chest X-ray Medical Report",
        "## Examination Information": "## Exam Information",
        "## Exam information": "## Exam Information",
        "## AI Imaging summary": "## AI Imaging Summary",
        "## AI imaging summary": "## AI Imaging Summary",
        "## Imaging Findings": "## Imaging Findings",
        "## Imaging findings": "## Imaging Findings",
        "## Findings": "## Imaging Findings",
        "## Clinical Impression": "## Impression",
        "## Diagnostic Impression": "## Impression",
        "## impression": "## Impression",
        "## Clinical Analysis": "## Clinical Analysis",
        "## Clinical analysis": "## Clinical Analysis",
        "## Differential Considerations": "## Differential Considerations",
        "## Differential considerations": "## Differential Considerations",
        "## Risk Notes": "## Risk Notes",
        "## Risk notes": "## Risk Notes",
        "## Limitations": "## Limitations",
        "## Clinical Pathway Suggestions": "## Clinical Pathway Suggestions",
        "## Clinical pathway suggestions": "## Clinical Pathway Suggestions",
        "## Clinical Recommendations": "## Clinical Pathway Suggestions",
        "## Summary": "## Summary",
        "# 胸部 X 线结构化报告": "# 胸部X线结构化报告",
        "胸部 X 线正位片": "胸部X线正位片",
        "胸部 X 线": "胸部X线",
        "## AI 影像检测摘要": "## AI影像检测摘要",
        "AI（You Only Look Once）算法": "AI检测模型",
        "You Only Look Once": "AI检测模型",
        "## 检查信息": "## 检查信息",
        "## 影像所见": "## 影像所见",
        "## 印象": "## 印象",
        "## 局限性": "## 局限性",
        "## 建议": "## 建议",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    if "# 胸部" in cleaned or re.search(r"[\u4e00-\u9fff]", cleaned):
        zh_replacements = {
            "YOLO检测": "AI检测",
            "YOLO候选": "AI候选",
            "YOLO标注": "AI标注",
            "YOLO": "AI",
            "MedGemma": "多模态模型",
            "medgemma": "多模态模型",
        }
        for src, dst in zh_replacements.items():
            cleaned = cleaned.replace(src, dst)
    known_sections = (
        "检查信息",
        "AI影像检测摘要",
        "AI 影像检测摘要",
        "影像所见",
        "印象",
        "病情深度剖析",
        "鉴别诊断提示",
        "风险提示",
        "局限性",
        "临床路径建议",
        "总结",
        "建议",
        "Exam Information",
        "AI Imaging Summary",
        "Imaging Findings",
        "Impression",
        "Clinical Analysis",
        "Differential Considerations",
        "Risk Notes",
        "Limitations",
        "Clinical Pathway Suggestions",
        "Summary",
    )
    for section in known_sections:
        canonical = section.replace("AI 影像", "AI影像")
        cleaned = re.sub(rf"(?m)^#{{3,6}}\s*{re.escape(section)}\s*$", f"## {canonical}", cleaned)
    cleaned = re.sub(r"(?m)^-\s*(检查日期|诊断日期|检查人员|检查环境|检查设备|检查方法)[：:].*$", "", cleaned)
    cleaned = re.sub(r"(?im)^-\s*(exam date|report date|diagnosis date|staff|radiologist|reviewing physician|device|equipment|method)\s*[:：].*$", "", cleaned)
    cleaned = re.sub(r"(?m)^-.*(CT扫描|便携式CT|通过X光和CT扫描).*$", "", cleaned)
    cleaned = re.sub(r"(?im)^-.*(CT scan|portable CT|computed tomography|ventilation|intubation|ICU|antibiotic dose).*$", "", cleaned)
    return cleaned.strip()


def remove_model_prompt_echoes(text: str) -> str:
    cleaned = text
    echo_markers = (
        "\n报告风格要求：",
        "\n### 📊",
        "\n上一轮模型输出已被质量门禁拦截",
        "\n必须输出以下完整结构：",
        "\n```",
    )
    cut_positions = [cleaned.find(marker) for marker in echo_markers if cleaned.find(marker) >= 0]
    if cut_positions:
        cleaned = cleaned[: min(cut_positions)]
    return cleaned.strip()


def promote_inline_ai_summary_section(text: str) -> str:
    if "## AI影像检测摘要" in text:
        return text
    lines = text.splitlines()
    output: list[str] = []
    promoted = False
    for line in lines:
        stripped = line.strip()
        match = re.match(r"^-\s*AI影像检测摘要[：:]\s*(.+)$", stripped)
        if match and not promoted:
            output.append("")
            output.append("## AI影像检测摘要")
            output.append(f"- {match.group(1).strip()}")
            promoted = True
            continue
        output.append(line)
    return "\n".join(output).strip()


def truncate_after_summary_section(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    in_summary = False
    for line in lines:
        stripped = line.strip()
        if in_summary and (stripped.startswith("## ") or stripped.startswith("#### ") or stripped == "---"):
            break
        output.append(line)
        if stripped in {"## 总结", "## Summary"}:
            in_summary = True
    return "\n".join(output).strip()


REPORT_REQUIRED_CORE_SECTIONS = ("## 检查信息", "## AI影像检测摘要", "## 影像所见", "## 印象")
REPORT_REQUIRED_EXPERT_SECTIONS = (
    "## 病情深度剖析",
    "## 鉴别诊断提示",
    "## 风险提示",
    "## 局限性",
    "## 临床路径建议",
    "## 总结",
)


def sanitize_model_report(text: str) -> str:
    cleaned = normalize_report_markup(text)
    starts = [idx for idx in (cleaned.find("# 胸部"), cleaned.find("# Chest X-ray")) if idx >= 0]
    report_start = min(starts) if starts else -1
    if report_start >= 0:
        cleaned = cleaned[report_start:]
    cleaned = remove_model_prompt_echoes(cleaned)
    cleaned = promote_inline_ai_summary_section(cleaned)
    cleaned = truncate_after_summary_section(cleaned)
    cleaned = dedupe_report_sections(cleaned)
    cleaned = prune_overgeneric_findings(cleaned)
    return cleaned.strip()


def sanitize_report(text: str, fallback: str) -> str:
    """Compatibility wrapper: never substitutes rule-based text as final output."""
    del fallback
    return sanitize_model_report(text)


def _section_items(text: str, section_name: str) -> list[str]:
    return extract_report_sections(text).get(section_name, [])


def _contains_any(text: str, tokens: tuple[str, ...] | list[str]) -> bool:
    return any(token and token in text for token in tokens)


def detect_unsupported_generation_markers(text: str) -> list[str]:
    raw = str(text or "")
    lower_raw = raw.lower()
    marker_groups = {
        "假/模拟/虚拟/示例数据": (
            "模拟数据",
            "虚拟数据",
            "假数据",
            "示例数据",
            "示例日期",
            "假设患者",
            "示例患者",
            "fake data",
            "simulated data",
            "virtual data",
            "example data",
            "sample data",
            "hypothetical patient",
        ),
        "占位符或凑字数条目": (
            "占位符",
            "诊断标准：未提供",
            "诊断依据：未提供",
            "诊断方法：未提供",
            "诊断结果：未提供",
            "临床路径：未提供",
            "placeholder",
            "not provided",
            "unknown",
            "n/a",
        ),
        "文件路径或来源信息": ("检查信息来源", "文件路径", "目录", "file path", "source path"),
        "编造检查日期": ("检查日期", "诊断日期", "2023年", "2024年", "2025年", "exam date", "report date", "diagnosis date"),
        "编造检查人员": ("检查人员", "报告医师", "审核医师", "radiologist", "reviewing physician", "staff"),
        "编造检查设备/环境": ("检查环境", "检查设备", "专用X光机", "便携式CT", "device", "equipment", "portable CT"),
        "编造CT结果": ("CT扫描显示", "通过X光和CT扫描", "CT扫描中", "ct scan shows", "computed tomography"),
        "编造处置方案": ("机械通气", "插管", "ICU", "药物剂量", "mechanical ventilation", "intubation", "drug dose", "antibiotic"),
    }
    hits: list[str] = []
    for label, markers in marker_groups.items():
        if any(marker in raw or marker.lower() in lower_raw for marker in markers):
            hits.append(label)
    return hits


def quality_issue_text(report_language: str, key: str, detail: str = "") -> str:
    report_language = normalize_report_language(report_language)
    if report_language == "en":
        messages = {
            "bad_title": "The report does not start with the required chest X-ray Markdown title",
            "too_short": "The report is too short for a complete medical summary",
            "banned": "The report contains reasoning, engineering, or JSON artifacts",
            "long_english": "The report contains long English text and does not meet Chinese output requirements",
            "placeholder": "The report copied prompt placeholders or task instructions",
            "fake": "The report contains fake, simulated, placeholder, source-path, or unsupported unknown/not-provided content",
            "unsupported_example": "The report contains unsupported example, treatment, date, device, staff, or CT content",
            "generic_advice": "The report contains generic template-style advice",
            "unsupported_facts": "The report contains findings not supported by reusable full-image visual-review facts",
            "missing_core": "Missing core sections",
            "missing_expert": "Missing analytic sections",
            "finding_count": "The Imaging Findings item count is unreasonable; expected 2 to 5 bullet items",
            "impression_count": "The Impression item count is unreasonable; expected 1 to 2 bullet items",
            "no_actionable_impression": "The Impression lacks an actionable imaging conclusion and only gives advice or vague wording",
            "candidate_contradiction": "The report contradicts the detector-supported candidate facts",
            "localized_hallucination": "A localized detector candidate was expanded into unsupported diffuse or severe disease",
            "missing_region": "The report does not reflect the detector-supported primary lesion location",
            "missing_abnormality": "The report does not reflect the primary abnormal imaging pattern",
            "empty_ai_summary": "The AI Imaging Summary section is empty",
            "normal_contradiction": "The Impression contains both a candidate abnormality and a no-acute-abnormality conclusion",
            "overstrong_without_yolo": "An overstrong abnormal diagnosis appears without a trusted YOLO candidate",
            "repeated_sections": "Multiple sections repeat the same abnormality description, suggesting template stacking",
            "repeated_terms": "Abnormality terms are repeated too often, suggesting template stacking",
            "repeated_terms_hard": "Abnormality terms appear excessively often, suggesting one fact was reused as filler",
        }
        base = messages.get(key, key)
        return f"{base}: {detail}" if detail else base
    messages = {
        "bad_title": "报告未以规定的胸部X线Markdown标题开头",
        "too_short": "报告内容偏短，未达到完整医学综合报告信息量",
        "banned": "报告包含工程/思考/JSON痕迹",
        "long_english": "报告中存在较长英文片段，未满足中文成稿要求",
        "placeholder": "报告复制了提示词占位说明",
        "fake": "报告包含假/模拟/占位/来源路径类内容",
        "unsupported_example": "报告包含未由当前病例事实支持的示例/处置内容",
        "generic_advice": "报告存在空泛模板化表述",
        "unsupported_facts": "报告包含未由MedGemma全图复核事实支持的内容",
        "missing_core": "缺少核心章节",
        "missing_expert": "缺少深度分析章节",
        "finding_count": "影像所见条目数量不合理，应为2到5条",
        "impression_count": "印象条目数量不合理，应为1到2条",
        "no_actionable_impression": "印象缺少可执行影像结论，不能只写建议或空泛判断",
        "candidate_contradiction": "报告与AI候选病灶事实矛盾",
        "localized_hallucination": "局灶性YOLO候选被扩写成未支持的弥漫/重症表现",
        "missing_region": "报告未体现YOLO主病灶部位先验",
        "missing_abnormality": "报告未体现主病灶异常影像学表现",
        "empty_ai_summary": "AI影像检测摘要章节为空",
        "normal_contradiction": "印象同时包含候选异常和未见明确急性心肺异常，存在结论矛盾",
        "overstrong_without_yolo": "无YOLO候选时出现过强异常诊断表述",
        "repeated_sections": "多个章节反复复制同一异常描述，报告存在模板堆叠",
        "repeated_terms": "异常描述重复过多，报告存在模板化堆叠",
        "repeated_terms_hard": "异常术语出现频次过高，疑似用同一事实填充多个章节",
    }
    base = messages.get(key, key)
    return f"{base}：{detail}" if detail else base


def add_quality_gate_issue(
    quality_result: dict[str, Any],
    message: str,
    penalty: int,
    *,
    hard: bool = True,
) -> dict[str, Any]:
    updated = dict(quality_result)
    issues = list(updated.get("issues", []))
    if message not in issues:
        issues.append(message)
    updated["issues"] = issues
    updated["score"] = max(0, int(updated.get("score", 0)) - penalty)
    updated["hard_fail"] = bool(updated.get("hard_fail", False) or hard)
    updated["passed"] = bool(updated.get("passed", False) and updated["score"] >= 90 and not updated["hard_fail"])
    return updated


def _main_region_tokens(detections: list[dict[str, Any]], report_language: str = "zh") -> list[str]:
    if not detections:
        return []
    report_language = normalize_report_language(report_language)
    top_det = detections[0]
    if report_language == "en":
        region_en = translate_location_to_en(str(top_det.get("region_zh", "")))
        phrase_en = detector_candidate_phrase_en(top_det)
        class_en = detection_abnormality_en(top_det)
        tokens = [region_en, phrase_en, class_en]
        for token in ("left", "right", "upper", "mid", "lower", "lung", "hilar", "pleural", "opacity", "effusion", "pneumothorax"):
            if token in " ".join(tokens).lower():
                tokens.append(token)
        return [token for token in tokens if token]
    region = normalize_location_phrase(top_det.get("region_zh", ""))
    phrase = str(top_det.get("candidate_phrase_zh", "") or "")
    tokens = [region, phrase]
    for token in ("左", "右", "上肺", "中肺", "下肺", "肺野", "肺门", "胸膜"):
        if token in region or token in phrase:
            tokens.append(token)
    return [token for token in tokens if token]


def _token_supported(token: str, source_text: str) -> bool:
    aliases = {
        "高密度影": ("高密度影", "密度增高", "opacity", "opac"),
        "opacity": ("高密度影", "密度增高", "opacity", "opac"),
        "片状": ("片状", "斑片", "patchy"),
        "patchy": ("片状", "斑片", "patchy"),
        "斑片": ("斑片", "片状", "patchy"),
        "浸润": ("浸润", "infiltrat"),
        "infiltration": ("浸润", "infiltrat"),
        "实变": ("实变", "consolidat"),
        "consolidation": ("实变", "consolidat"),
        "炎性": ("炎性", "感染", "inflammatory", "pneumonia"),
        "inflammatory": ("炎性", "感染", "inflammatory", "pneumonia"),
        "肺炎": ("肺炎", "pneumonia", "infectious", "inflammatory"),
        "pneumonia": ("肺炎", "pneumonia", "infectious", "inflammatory"),
        "积液": ("积液", "effusion"),
        "effusion": ("积液", "effusion"),
        "气胸": ("气胸", "pneumothorax"),
        "pneumothorax": ("气胸", "pneumothorax"),
        "结节": ("结节", "nodule"),
        "nodule": ("结节", "nodule"),
        "肿块": ("肿块", "mass"),
        "mass": ("肿块", "mass"),
        "纤维化": ("纤维化", "fibrosis"),
        "fibrosis": ("纤维化", "fibrosis"),
        "心影": ("心影", "heart"),
        "heart": ("心影", "heart"),
        "纵隔": ("纵隔", "mediastin"),
        "mediastinum": ("纵隔", "mediastin"),
        "胸膜": ("胸膜", "pleural", "pleura"),
        "pleural": ("胸膜", "pleural", "pleura"),
    }
    checks = aliases.get(token, (token,))
    lower_source = source_text.lower()
    return any(item in source_text or item.lower() in lower_source for item in checks)


def find_unsupported_report_facts(
    cleaned: str,
    fact_source_text: str,
    *,
    visual_review_mode: str = "yolo_guided",
    detections: list[dict[str, Any]] | None = None,
    report_language: str = "zh",
) -> list[str]:
    report_language = normalize_report_language(report_language)
    if visual_review_mode != "medgemma_whole_image_review":
        return []
    if detections:
        return []
    source = str(fact_source_text or "").strip()
    if not source:
        return (
            ["Full-image visual-review mode has no auditable upstream fact draft"]
            if report_language == "en"
            else ["MedGemma全图复核模式缺少可审计的上游事实底稿"]
        )

    no_reusable_fact = any(
        marker in source
        for marker in (
            "未返回可安全复用的结构化影像所见",
            "未形成可安全复用的确定性影像印象",
            "多模态模型全图复核未返回可安全复用的结构化影像所见",
            "多模态模型全图复核未形成可安全复用的确定性影像印象",
            "did not provide a structured image finding",
            "did not provide a structured impression",
            "did not return valid structured json",
            "no image fact was safely reused",
            "without reusable image facts",
        )
    )
    fact_tokens = (
        "高密度影",
        "opacity",
        "片状",
        "patchy",
        "斑片",
        "浸润",
        "infiltration",
        "实变",
        "consolidation",
        "炎性",
        "inflammatory",
        "肺炎",
        "pneumonia",
        "积液",
        "effusion",
        "气胸",
        "pneumothorax",
        "结节",
        "nodule",
        "肿块",
        "mass",
        "纤维化",
        "fibrosis",
        "心影",
        "heart",
        "纵隔",
        "mediastin",
        "胸膜",
        "pleural",
    )
    lower_cleaned = cleaned.lower()
    found_tokens = [token for token in fact_tokens if token in cleaned or token.lower() in lower_cleaned]
    if no_reusable_fact and found_tokens:
        positive_label_context = "肺炎阳性" in source or "pneumonia-positive" in source.lower()
        context_only_tokens = {"肺炎", "pneumonia", "炎性", "inflammatory"}
        visual_tokens = [token for token in found_tokens if token not in context_only_tokens]
        if not positive_label_context or visual_tokens:
            return (
                ["No safely reusable visual-review imaging fact was provided, but the report still contains abnormal or negative imaging conclusions"]
                if report_language == "en"
                else ["MedGemma未提供可安全复用的影像事实，但报告仍写入了异常/阴性影像结论"]
            )

    unsupported = [token for token in found_tokens if not _token_supported(token, source)]
    specific_regions = (
        "左上肺",
        "左中肺",
        "左下肺",
        "右上肺",
        "右中肺",
        "右下肺",
        "左肺门",
        "右肺门",
        "双肺",
        "肺尖",
        "肺底",
        "left upper lung",
        "left mid lung",
        "left lower lung",
        "right upper lung",
        "right mid lung",
        "right lower lung",
        "bilateral lungs",
        "lung apex",
        "lung base",
    )
    lower_source = source.lower()
    unsupported.extend(
        token
        for token in specific_regions
        if (token in cleaned or token.lower() in lower_cleaned) and token not in source and token.lower() not in lower_source
    )
    return unique_keep_order(unsupported)


def score_report_quality(
    text: str,
    detections: list[dict[str, Any]] | None = None,
    *,
    fact_source_text: str = "",
    visual_review_mode: str = "yolo_guided",
    report_language: str = "zh",
) -> dict[str, Any]:
    report_language = normalize_report_language(report_language)
    cleaned = sanitize_model_report(text)
    detections = detections or []
    positive_context = pneumonia_positive_context({"known_pneumonia_positive": True}, report_language) if "肺炎阳性" in fact_source_text or "pneumonia-positive" in fact_source_text.lower() else {"positive": False}
    score = 100
    issues: list[str] = []
    hard_fail = False

    def add_issue(message: str, penalty: int, *, hard: bool = False) -> None:
        nonlocal score, hard_fail
        issues.append(message)
        score -= penalty
        hard_fail = hard_fail or hard

    expected_title = report_title(report_language)
    if not cleaned.startswith(expected_title):
        add_issue(quality_issue_text(report_language, "bad_title"), 8)

    min_chars = 520 if report_language == "zh" else 650
    if len(cleaned) < min_chars:
        add_issue(quality_issue_text(report_language, "too_short"), 12)

    banned_markers = ("Thinking", "Based on", "Placeholder", "```", "{", "}", "bbox", "YOLO", "MedGemma", "Qwen", "JSON")
    found_banned = [marker for marker in banned_markers if marker in cleaned]
    if found_banned:
        add_issue(quality_issue_text(report_language, "banned", ", ".join(found_banned[:5])), 22, hard=True)

    if report_language == "zh":
        english_tokens = [
            token
            for token in re.findall(r"[A-Za-z]{4,}", cleaned)
            if token.lower() not in {"ai", "crp", "pct"}
        ]
        if english_tokens:
            add_issue(quality_issue_text(report_language, "long_english"), 18, hard=True)

    placeholder_markers = (
        "1条，",
        "2到4条",
        "2到3条",
        "3到4条",
        "必须忠实",
        "不得越权",
        "概括主要候选异常",
        "2 to 4",
        "2-4",
        "must faithfully",
        "do not exceed",
        "summarize the candidate",
    )
    found_placeholders = [marker for marker in placeholder_markers if marker in cleaned]
    if found_placeholders:
        add_issue(quality_issue_text(report_language, "placeholder", ", ".join(found_placeholders[:5])), 20, hard=True)

    fake_or_placeholder_markers = (
        "模拟数据",
        "虚拟数据",
        "假数据",
        "示例数据",
        "占位符",
        "fake data",
        "simulated data",
        "virtual data",
        "example data",
        "sample data",
        "placeholder",
        "检查信息来源",
        "文件路径",
        "file path",
        "source path",
        "诊断标准：未提供",
        "诊断依据：未提供",
        "诊断方法：未提供",
        "诊断结果：未提供",
        "临床路径：未提供",
        "附录信息：未提供",
        "not provided",
        "unknown",
        "n/a",
    )
    lower_cleaned = cleaned.lower()
    found_fake_or_placeholder = [marker for marker in fake_or_placeholder_markers if marker in cleaned or marker.lower() in lower_cleaned]
    if found_fake_or_placeholder:
        add_issue(quality_issue_text(report_language, "fake", ", ".join(found_fake_or_placeholder[:6])), 28, hard=True)

    unsupported_markers = (
        "RSV",
        "COVID",
        "新冠",
        "ARDS",
        "ICU",
        "插管",
        "导管",
        "呼吸机",
        "机械通气",
        "抗生素",
        "药物剂量",
        "2023年X月X日",
        "CT扫描",
        "CT扫描显示",
        "便携式CT",
        "检查人员",
        "检查环境",
        "检查设备",
        "检查方法",
        "CT scan",
        "computed tomography",
        "portable CT",
        "mechanical ventilation",
        "intubation",
        "antibiotic",
        "drug dose",
        "exam date",
        "report date",
        "radiologist",
        "reviewing physician",
        "device",
        "equipment",
    )
    found_unsupported = [marker for marker in unsupported_markers if marker in cleaned or marker.lower() in lower_cleaned]
    if found_unsupported:
        add_issue(quality_issue_text(report_language, "unsupported_example", ", ".join(found_unsupported[:6])), 22, hard=True)

    generic_advice_markers = (
        "建议在影像提示区域内进行进一步检查和评估",
        "建议在影像提示区域内进行密切监测和随访",
        "建议在影像提示区域内进行风险评估和预防措施",
        "本次影像结果显示",
        "further examination and evaluation in the image-indicated area",
        "close monitoring and follow-up in the image-indicated area",
        "risk assessment and preventive measures",
        "this imaging result shows",
    )
    found_generic_advice = [marker for marker in generic_advice_markers if marker in cleaned]
    if found_generic_advice:
        add_issue(quality_issue_text(report_language, "generic_advice", ", ".join(found_generic_advice[:4])), 16, hard=True)

    unsupported_facts = find_unsupported_report_facts(
        cleaned,
        fact_source_text,
        visual_review_mode=visual_review_mode,
        detections=detections,
        report_language=report_language,
    )
    if unsupported_facts:
        add_issue(quality_issue_text(report_language, "unsupported_facts", ", ".join(unsupported_facts[:8])), 28, hard=True)

    required_core, required_expert = required_sections(report_language)
    missing_core = [section for section in required_core if section not in cleaned]
    if missing_core:
        add_issue(quality_issue_text(report_language, "missing_core", ", ".join(missing_core)), 24, hard=True)

    missing_expert = [section for section in required_expert if section not in cleaned]
    if missing_expert:
        add_issue(quality_issue_text(report_language, "missing_expert", ", ".join(missing_expert)), min(24, 4 * len(missing_expert)))

    findings = _section_items(cleaned, section_name(report_language, "## 影像所见"))
    impressions = _section_items(cleaned, section_name(report_language, "## 印象"))
    if not (2 <= len(findings) <= 5):
        add_issue(quality_issue_text(report_language, "finding_count"), 8)
    if not (1 <= len(impressions) <= 2):
        add_issue(quality_issue_text(report_language, "impression_count"), 10)

    if report_language == "en":
        normal_tokens = ("no definite acute", "no acute cardiopulmonary", "no definite focal acute")
    else:
        normal_tokens = ("未见明确急性心肺异常", "当前图像未见明确急性心肺异常", "未见明确局灶性急性异常")
    normal_impression_allowed = not detections and _contains_any(" ".join(impressions).lower(), normal_tokens)
    if not report_has_actionable_impression(cleaned, report_language=report_language) and not normal_impression_allowed:
        add_issue(quality_issue_text(report_language, "no_actionable_impression"), 18, hard=True)

    if positive_context.get("positive") and not detections:
        normal_negative_tokens = (
            ("no acute cardiopulmonary abnormality", "normal chest", "no definite acute")
            if report_language == "en"
            else ("未见明确急性心肺异常", "当前图像未见明确急性心肺异常", "未见明确局灶性急性异常")
        )
        if _contains_any(lower_cleaned if report_language == "en" else cleaned, normal_negative_tokens):
            add_issue(
                (
                    "The report treats a pneumonia-positive case as a normal/negative chest report despite missing localization"
                    if report_language == "en"
                    else "报告在肺炎阳性病例背景下写成阴性/正常胸片结论"
                ),
                24,
                hard=True,
            )
        localization_uncertainty_tokens = (
            ("localization uncertainty", "not reliably localized", "requires original-image review", "pneumonia-positive context")
            if report_language == "en"
            else ("阳性", "定位", "复核", "不能替代影像定位", "自动定位不足")
        )
        if not _contains_any(lower_cleaned if report_language == "en" else cleaned, localization_uncertainty_tokens):
            add_issue(
                (
                    "The report does not preserve pneumonia-positive context and localization uncertainty"
                    if report_language == "en"
                    else "报告未保留肺炎阳性背景及定位不确定性"
                ),
                16,
                hard=True,
            )

    if detections:
        region_tokens = _main_region_tokens(detections, report_language=report_language)
        if report_language == "en":
            abnormal_tokens = (
                "opacity",
                "patchy",
                "infiltrat",
                "consolidation",
                "inflammatory",
                "lesion",
                "effusion",
                "pneumothorax",
                "nodule",
                "fibrosis",
                "pleural",
                "abnormal",
            )
            contradiction_markers = (
                "no obvious structural lesion",
                "no obvious abnormal feature",
                "no abnormal region",
                "no abnormal finding",
                "no abnormality detected",
            )
        else:
            abnormal_tokens = ("高密度影", "片状", "斑片", "浸润", "实变", "炎性", "病灶", "积液", "气胸", "结节", "纤维化", "胸膜")
            contradiction_markers = ("未发现明显的结构性病变", "未见明显异常特征", "未检测到异常区域", "无异常发现")
        found_contradictions = [marker for marker in contradiction_markers if marker in cleaned]
        if found_contradictions:
            add_issue(quality_issue_text(report_language, "candidate_contradiction", ", ".join(found_contradictions[:3])), 24, hard=True)
        localized_hallucinations = (
            "双肺弥漫",
            "弥漫性",
            "对称性",
            "毛玻璃",
            "重症肺炎",
            "呼吸衰竭",
            "diffuse bilateral",
            "diffuse",
            "symmetric",
            "ground-glass",
            "severe pneumonia",
            "respiratory failure",
        )
        found_localized_hallucinations = [marker for marker in localized_hallucinations if marker in cleaned or marker.lower() in lower_cleaned]
        if found_localized_hallucinations:
            add_issue(quality_issue_text(report_language, "localized_hallucination", ", ".join(found_localized_hallucinations[:5])), 18, hard=True)
        localization_text = lower_cleaned if report_language == "en" else cleaned
        localization_tokens = [token.lower() for token in region_tokens] if report_language == "en" else region_tokens
        if region_tokens and not _contains_any(localization_text, localization_tokens):
            add_issue(quality_issue_text(report_language, "missing_region"), 12, hard=True)
        if not _contains_any(lower_cleaned if report_language == "en" else cleaned, abnormal_tokens):
            add_issue(quality_issue_text(report_language, "missing_abnormality"), 12, hard=True)
        ai_summary_section = section_name(report_language, "## AI影像检测摘要")
        if ai_summary_section in cleaned and not _section_items(cleaned, ai_summary_section):
            add_issue(quality_issue_text(report_language, "empty_ai_summary"), 8)
        contradiction_normal_tokens = ("no definite acute", "no acute cardiopulmonary") if report_language == "en" else ("未见明确急性心肺异常",)
        if any(_contains_any(item.lower(), contradiction_normal_tokens) for item in impressions) and _contains_any(lower_cleaned if report_language == "en" else cleaned, abnormal_tokens):
            add_issue(quality_issue_text(report_language, "normal_contradiction"), 18, hard=True)
    else:
        strong_unsupported = (
            ("definite pneumonia", "diagnostic of pneumonia", "large consolidation", "large pleural effusion", "obvious pneumothorax")
            if report_language == "en"
            else ("明确肺炎", "诊断肺炎", "大片实变", "大量胸腔积液", "明显气胸")
        )
        cleaned_without_negated_pneumonia = cleaned
        for negated_phrase in (
            "未见明确肺炎相关候选病灶",
            "未提示明确肺炎相关候选病灶",
            "未提供明确的肺炎相关候选病灶",
            "未提供肺炎相关候选病灶",
            "当前影像未见明确肺炎相关候选病灶",
            "no detector-supported pneumonia-related lesion",
            "no trusted yolo pneumonia-related candidate",
            "no definite pneumonia-related candidate",
        ):
            cleaned_without_negated_pneumonia = cleaned_without_negated_pneumonia.replace(negated_phrase, "")
        if _contains_any(cleaned_without_negated_pneumonia.lower() if report_language == "en" else cleaned_without_negated_pneumonia, strong_unsupported):
            add_issue(quality_issue_text(report_language, "overstrong_without_yolo"), 18, hard=True)

    sections = extract_report_sections(cleaned)
    repeated_keys: dict[str, int] = {}
    for required_section_name in required_expert + required_core:
        for item in sections.get(required_section_name, []):
            key = report_semantic_key(item)
            if len(key) >= 8:
                repeated_keys[key] = repeated_keys.get(key, 0) + 1
    repeated_items = [key for key, count in repeated_keys.items() if count >= 3]
    if repeated_items:
        add_issue(quality_issue_text(report_language, "repeated_sections"), 18, hard=True)

    repeated_pattern = r"(opacity|inflammatory change|pneumonia-related change)" if report_language == "en" else r"(高密度影|炎性改变|肺炎相关改变)"
    repeated_abnormal = len(re.findall(repeated_pattern, cleaned, flags=re.I))
    if repeated_abnormal >= 10:
        add_issue(quality_issue_text(report_language, "repeated_terms"), 8)
    if repeated_abnormal >= 12:
        add_issue(quality_issue_text(report_language, "repeated_terms_hard"), 12, hard=True)

    score = max(0, min(100, score))
    passed = score >= 82 and not hard_fail
    passed = passed and score >= 90
    return {
        "score": score,
        "passed": passed,
        "issues": issues,
        "hard_fail": hard_fail,
        "cleaned_report": cleaned,
    }


def build_quality_repair_prompt(
    failed_report: str,
    quality_result: dict[str, Any],
    stage1: dict[str, list[str]],
    rule_report: str,
    detections: list[dict[str, Any]] | None = None,
    patient_info: dict[str, Any] | None = None,
    visual_review_mode: str = "yolo_guided",
    weak_detections: list[dict[str, Any]] | None = None,
    report_language: str = "zh",
    rag_context: str = "",
) -> str:
    report_language = normalize_report_language(report_language)
    diagnostic_prior = build_diagnostic_prior(detections or [])
    positive_context = pneumonia_positive_context(patient_info, report_language=report_language)
    issues = "\n".join(f"- {item}" for item in quality_result.get("issues", [])) or "- 未知质量问题"
    if visual_review_mode == "medgemma_whole_image_review":
        source_constraint = (
            (
                "YOLO has no trusted detection boxes, or the detection confidence is too low. "
                "Use only the real MedGemma full-image review output and patient information. "
                f"Low-confidence YOLO weak hints: {len(weak_detections or [])}; do not write them as confirmed detection facts."
                + (
                    " The user-provided pneumonia-positive context may be preserved as case background, but do not invent imaging localization."
                    if positive_context.get("positive")
                    else ""
                )
            )
            if report_language == "en"
            else (
                "本轮YOLO无可信检测框或检测置信度过低；只能整理MedGemma全图复核真实输出和患者信息。"
                f"低置信度YOLO弱提示数量为{len(weak_detections or [])}，不得写成确定检测事实。"
                + (
                    "可以保留用户提供的肺炎阳性病例背景，但不得编造影像定位。"
                    if positive_context.get("positive")
                    else ""
                )
            )
        )
    else:
        source_constraint = (
            "Use trusted YOLO candidates, real MedGemma regional-review output, and patient information only."
            if report_language == "en"
            else "本轮可使用可信YOLO候选、MedGemma区域复核真实输出和患者信息。"
        )
    if report_language == "en":
        return (
            "Your previous report failed the quality gate. Regenerate a formal English chest X-ray medical report using only the real upstream facts below.\n"
            "Do not fabricate lesions, locations, severity, treatment plans, dates, devices, CT findings, staff names, placeholder data, simulated data, or any unsupported clinical fact.\n"
            "Do not output quality explanations, reasoning, JSON, code blocks, engineering terms, or prompt restatements. Start directly with the report title.\n\n"
            f"Fact-source constraint: {source_constraint}\n"
            f"MedGemma capability boundary: {medgemma_detection_capability_note(report_language)}\n\n"
            f"Quality-gate issues:\n{issues}\n\n"
            f"Patient information:\n{format_patient_info(patient_info, report_language=report_language)}\n\n"
            f"Known pneumonia-positive context:\n{positive_context.get('text') or 'No user-provided pneumonia-positive label.'}\n\n"
            f"Primary lesion prior:\n{diagnostic_prior.get('main_lesion_summary_en', diagnostic_prior.get('main_lesion_summary_zh', ''))}\n\n"
            f"Allowed negative findings:\n{'; '.join(diagnostic_prior.get('negative_whitelist_en', [])) or 'No automatic negative-finding whitelist'}\n\n"
            f"Pneumonia RAG knowledge snippets, for report wording and medical background only; do not add patient facts from literature:\n{rag_context or 'No RAG context was retrieved.'}\n\n"
            f"Conclusion strength constraint:\n{diagnostic_prior.get('conclusion_strength_en', diagnostic_prior.get('conclusion_strength_zh', ''))}\n\n"
            f"Fact draft. You may only polish and organize this text; do not add medical facts:\n{rule_report}\n\n"
            "Required structure:\n"
            "# Chest X-ray Medical Report\n"
            "## Exam Information\n"
            "## AI Imaging Summary\n"
            "## Imaging Findings\n"
            "## Impression\n"
            "## Clinical Analysis\n"
            "## Differential Considerations\n"
            "## Risk Notes\n"
            "## Limitations\n"
            "## Clinical Pathway Suggestions\n"
            "## Summary\n"
        )
    return (
        "你上一轮生成的报告没有通过质量门禁。请只基于下面真实上游事实重新输出一份正式中文胸部X线医学综合报告。\n"
        "禁止编造未被图像、AI候选、患者信息或上游事实支持的病灶、严重程度、治疗方案。\n"
        "禁止任何形式的假数据、模拟数据、虚拟数据、示例数据、占位符、文件路径、检查信息来源和凑字数的“未提供”条目。\n"
        "禁止输出质量问题解释、思考过程、英文、JSON、代码块或工程术语；最终必须直接从标题开始。\n\n"
        f"事实来源约束：{source_constraint}\n"
        f"MedGemma检测能力边界：{medgemma_detection_capability_note(report_language)}\n\n"
        f"质量门禁未通过原因：\n{issues}\n\n"
        f"患者信息：\n{format_patient_info(patient_info, report_language=report_language)}\n\n"
        f"已知肺炎阳性上下文：\n{positive_context.get('text') or '未提供肺炎阳性标签。'}\n\n"
        f"主病灶摘要：\n{diagnostic_prior.get('main_lesion_summary_zh', '')}\n\n"
        f"阴性征象白名单：\n{'；'.join(diagnostic_prior.get('negative_whitelist_zh', [])) or '无额外阴性征象白名单'}\n\n"
        f"结论强度约束：\n{diagnostic_prior.get('conclusion_strength_zh', '')}\n\n"
        f"肺炎RAG知识片段（只用于医学知识和中文报告表达支撑，不得当成本患者新增事实）：\n{rag_context or '未检索到可用补充知识。'}\n\n"
        f"事实底稿，只能在此基础上做语言润色和结构整理，不得新增医学事实：\n{rule_report}\n\n"
        "上一轮模型输出已被质量门禁拦截，不在此处重复展示，避免你继续复制错误内容。\n\n"
        "必须输出以下完整结构：\n"
        "# 胸部X线医学综合报告\n"
        "## 检查信息\n"
        "## AI影像检测摘要\n"
        "## 影像所见\n"
        "## 印象\n"
        "## 病情深度剖析\n"
        "## 鉴别诊断提示\n"
        "## 风险提示\n"
        "## 局限性\n"
        "## 临床路径建议\n"
        "## 总结\n"
    )


def build_quality_blocked_report(
    model_report: str,
    quality_result: dict[str, Any],
    report_language: str = "zh",
    patient_info: dict[str, Any] | None = None,
    visual_review_mode: str = "",
) -> str:
    report_language = normalize_report_language(report_language)
    issues = quality_result.get("issues", []) or ["模型输出未达到正式报告展示标准"]
    issue_lines = "\n".join(f"- {item}" for item in issues)
    positive_context = pneumonia_positive_context(patient_info, report_language=report_language)
    if report_language == "zh" and positive_context.get("positive") and visual_review_mode == "medgemma_whole_image_review":
        return (
            "# 胸部X线医学综合报告\n\n"
            "## 质量拦截\n"
            "- 模型真实输出未通过自动质量门禁，系统未生成正式可采信的定位报告。\n"
            "- 本次不使用固定模板、模拟内容或规则兜底替代模型输出。\n"
            "- 已保留用户提供的肺炎阳性病例背景，但该背景不能替代影像定位证据。\n"
            f"- 质量评分：{quality_result.get('score', 0)}/100。\n"
            f"{issue_lines}\n\n"
            "## 阳性病例背景说明\n"
            f"- {positive_context.get('text')}\n"
            "- 当前自动检测未提供可信病灶框，多模态全图复核也未形成可安全复用的结构化定位事实。\n"
            "- 因此，本系统不能在不编造的前提下写出具体肺叶、范围、严重程度或并发症。\n\n"
            "## 后续处理建议\n"
            "- 建议放射科医生直接复核原始胸片，确认肺炎相关影像改变的具体部位、范围和性质。\n"
            "- 建议结合症状、体温、血常规、CRP/PCT等临床资料判断是否需要短期复查胸片或进一步胸部CT评估。\n"
            "- 若临床已确诊肺炎，应以临床诊断和人工影像复核为准，本次自动报告仅记录模型未能可靠定位。"
        ).strip()
    if report_language == "en":
        return (
            "# Chest X-ray Medical Report\n\n"
            "## Quality Gate Blocked\n"
            "- The real model output did not pass the automatic quality gate, so the system did not generate a formal medical report.\n"
            "- This run does not use a fixed template, simulated content, or rule fallback as a substitute for model output.\n"
            "- By default, JSON metadata stores only output summaries and hashes; raw failed output is not persisted unless explicitly enabled.\n"
            f"- Quality score: {quality_result.get('score', 0)}/100.\n"
            f"{issue_lines}\n\n"
            "## Status\n"
            "- No displayable formal model report was generated."
        ).strip()
    return (
        "# 胸部X线医学综合报告\n\n"
        "## 质量拦截\n"
        "- 模型真实输出未通过自动质量门禁，系统未生成正式医疗报告。\n"
        "- 本次不使用固定模板、模拟内容或规则兜底替代模型输出。\n"
        "- 默认仅在JSON元数据中保留模型输出摘要和哈希；除非显式开启原文保存，否则不落盘原始输出。\n"
        f"- 质量评分：{quality_result.get('score', 0)}/100。\n"
        f"{issue_lines}\n\n"
        "## 状态\n"
        "- 未生成可展示的正式模型报告。"
    ).strip()


def build_strict_fixed_template_report(
    stage1: dict[str, list[str]],
    detections: list[dict[str, Any]],
    patient_info: dict[str, Any] | None,
) -> str:
    """Deprecated compatibility wrapper: never fabricates a report."""
    del stage1, detections, patient_info
    return build_quality_blocked_report(
        "",
        {
            "score": 0,
            "issues": ["固定模板兜底已禁用；最终报告必须来自模型真实输出并通过质量门禁。"],
        },
    )


def _coerce_image(image_input: str | Path | Image.Image) -> tuple[Image.Image, str]:
    if isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
        source_name = getattr(image_input, "filename", "") or "in_memory_image"
        return image, source_name
    path = Path(image_input)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    image = Image.open(path).convert("RGB")
    return image, str(path)


def _load_optional_json(raw_value: str) -> Any:
    raw_value = str(raw_value or "").strip()
    if not raw_value:
        return None
    path = Path(raw_value)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(raw_value)


def _save_report_outputs(
    output_root: Path,
    final_report: str,
    meta: dict[str, Any],
) -> tuple[Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_language = normalize_report_language(str(meta.get("report_language", "zh")))
    stem = f"chest_{report_language}_report_{timestamp}"
    report_file = output_root / f"{stem}.md"
    meta_file = output_root / f"{stem}.json"
    report_file.write_text(final_report + "\n", encoding="utf-8")
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report_file, meta_file


def raw_text_summary(text: str) -> dict[str, Any]:
    raw = str(text or "")
    return {
        "chars": len(raw),
        "sha256": hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest() if raw else "",
    }


def generate_report_result(
    image_input: str | Path | Image.Image,
    *,
    detections: list[dict[str, Any]] | None = None,
    patient_info: dict[str, Any] | None = None,
    device_index: int = 0,
    stage2_device_index: int | None = None,
    medgemma_dir: str | Path = DEFAULT_MEDGEMMA_DIR,
    medgemma_lora_path: str | Path | None = None,
    qwen_dir: str | Path = DEFAULT_QWEN_DIR,
    stage1_qwen_dir: str | Path | None = None,
    stage2_qwen_dir: str | Path | None = None,
    stage1_model: str = "medgemma",
    stage2_model: str = "qwen",
    vlm_trigger_policy: str = "auto",
    vlm_skip_min_confidence: float = DEFAULT_VLM_SKIP_MIN_CONFIDENCE,
    report_language: str = "zh",
    load_mode: str = "4bit",
    stage1_max_new_tokens: int = 0,
    stage2_max_new_tokens: int = 0,
    auto_max_new_tokens_cap: int = DEFAULT_AUTO_MAX_NEW_TOKENS_CAP,
    stage1_auto_max_new_tokens_cap: int = DEFAULT_STAGE1_AUTO_MAX_NEW_TOKENS_CAP,
    enable_rag: bool = True,
    rag_db_path: str | Path = DEFAULT_RAG_DB_PATH,
    embedding_model: str | Path = DEFAULT_EMBEDDING_MODEL_DIR,
    rag_top_k: int = DEFAULT_RAG_TOP_K,
    rag_max_context_chars: int = DEFAULT_RAG_MAX_CONTEXT_CHARS,
    user_query: str = "",
    yolo_low_conf_threshold: float = DEFAULT_YOLO_LOW_CONF_THRESHOLD,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int = 42,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    save_outputs: bool = True,
    export_reference_template: bool = False,
    save_raw_model_output: bool = False,
) -> dict[str, Any]:
    ensure_utf8_stdio()
    report_language = normalize_report_language(report_language)
    if stage2_device_index is None or int(stage2_device_index) < 0:
        stage2_device_index = device_index
    else:
        stage2_device_index = int(stage2_device_index)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.set_device(device_index)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device_index)

    image, image_source = _coerce_image(image_input)
    medgemma_dir = Path(medgemma_dir)
    resolved_medgemma_lora_path = Path(medgemma_lora_path) if medgemma_lora_path else None
    qwen_dir = Path(qwen_dir)
    stage1_qwen_dir = Path(stage1_qwen_dir) if stage1_qwen_dir else DEFAULT_QWEN_VL_DIR
    stage2_qwen_dir = Path(stage2_qwen_dir) if stage2_qwen_dir else qwen_dir
    output_root = Path(output_root)
    positive_context = pneumonia_positive_context(patient_info, report_language=report_language)
    normalized_detections = normalize_detections(detections, image.size)
    if not is_pneumonia_scope_request(user_query=user_query, patient_info=patient_info, detections=normalized_detections):
        final_report = scope_blocked_report(report_language)
        result = {
            "image_path": image_source,
            "stage1_model": stage1_model,
            "stage2_model": stage2_model,
            "report_language": report_language,
            "scope_allowed": False,
            "scope_refusal": True,
            "user_query": user_query,
            "patient_info": patient_info or {},
            "yolo_detections": normalized_detections,
            "final_report_source": "scope_blocked_pneumonia_only",
            "final_report_is_model_output": False,
            "final_report": final_report,
        }
        if save_outputs:
            report_file, meta_file = _save_report_outputs(
                output_root,
                final_report,
                {
                    **result,
                    "final_report_file": "",
                },
            )
            result["final_report_file"] = str(report_file)
            result["meta_file"] = str(meta_file)
            meta_file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result
    trusted_detections, weak_detections, visual_review_mode, top_yolo_confidence = split_trusted_and_weak_detections(
        normalized_detections,
        yolo_low_conf_threshold,
    )
    use_vlm, resolved_visual_review_mode, vlm_decision_reason = decide_vlm_usage(
        trigger_policy=vlm_trigger_policy,
        trusted_detections=trusted_detections,
        weak_detections=weak_detections,
        top_yolo_confidence=top_yolo_confidence,
        positive_context=positive_context,
        skip_min_confidence=vlm_skip_min_confidence,
    )
    visual_review_mode = resolved_visual_review_mode
    if trusted_detections:
        regions = detections_to_regions(trusted_detections)
    elif weak_detections:
        regions = detections_to_regions(weak_detections)
        for region in regions:
            region["note"] = "该位置来自低置信度YOLO弱提示，只能帮助MedGemma全图复核，不能直接当作病灶事实。"
    else:
        regions = detect_blue_candidate_regions(image)
    yolo_context = build_yolo_context_text(
        trusted_detections if visual_review_mode in {"yolo_guided", "detector_json_only", "detector_json_only_no_vlm"} else weak_detections,
        visual_review_mode=visual_review_mode,
        low_conf_threshold=yolo_low_conf_threshold,
    )
    diagnostic_prior = build_diagnostic_prior(trusted_detections)
    detector_fact_bridge = build_detector_fact_bridge(diagnostic_prior, trusted_detections, report_language=report_language)
    rag_query = detector_rag_query(
        trusted_detections or weak_detections,
        patient_info,
        user_query,
        report_language=report_language,
    )
    rag_context, rag_metadata = retrieve_pneumonia_rag_context(
        enabled=enable_rag,
        db_path=rag_db_path,
        embedding_model=embedding_model,
        query=rag_query,
        top_k=rag_top_k,
        max_context_chars=rag_max_context_chars,
    )

    start = time.time()
    stage1_dir = medgemma_dir if stage1_model == "medgemma" else stage1_qwen_dir
    stage1_lora_path = resolved_medgemma_lora_path if stage1_model == "medgemma" else None
    stage1_raw = ""
    if use_vlm:
        stage1_model_obj, stage1_processor = load_vlm(stage1_dir, load_mode, device_index, lora_path=stage1_lora_path)
        stage1_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {
                        "type": "text",
                        "text": build_stage1_prompt(
                            regions,
                            yolo_context=yolo_context,
                            patient_info=patient_info,
                            diagnostic_prior=diagnostic_prior,
                            visual_review_mode=visual_review_mode,
                        ),
                    },
                ],
            }
        ]
        stage1_raw = generate_text(
            stage1_model_obj,
            stage1_processor,
            stage1_messages,
            stage1_max_new_tokens,
            temperature,
            top_p,
            disable_thinking=stage1_model == "qwen",
            auto_max_new_tokens_cap=stage1_auto_max_new_tokens_cap,
        )
        parsed_stage1 = parse_stage1_json(
            stage1_raw,
            allow_free_text_fallback=visual_review_mode != "medgemma_whole_image_review",
        )
        stage1 = (
            merge_stage1_with_bridge_en(parsed_stage1, detector_fact_bridge)
            if report_language == "en"
            else merge_stage1_with_bridge(parsed_stage1, detector_fact_bridge)
        )
        cleanup_model(stage1_model_obj)
        stage1_processor = None
    else:
        stage1 = build_detector_only_stage1(
            detector_fact_bridge,
            visual_review_mode=visual_review_mode,
            report_language=report_language,
        )
        stage1_raw = json.dumps(
            {
                "source": visual_review_mode,
                "vlm_used": False,
                "reason": vlm_decision_reason,
                "stage1": stage1,
            },
            ensure_ascii=False,
        )
    rule_report = build_rule_based_report(
        stage1,
        regions,
        detections=trusted_detections,
        patient_info=patient_info,
        visual_review_mode=visual_review_mode,
        report_language=report_language,
    )
    fact_source_text = "\n".join(
        [
            stage1_raw,
            json.dumps(stage1, ensure_ascii=False),
            json.dumps(positive_context, ensure_ascii=False),
            rag_context,
            rule_report,
        ]
    )
    # Do not export deterministic report prose by default; final user-facing text must be model output or a block notice.
    formal_report = build_formal_medical_report(stage1, trusted_detections, patient_info) if export_reference_template else ""

    stage2_repair_raw = ""
    stage2_repair_report = ""
    final_report_source = "blocked_no_stage2_model_output"
    report_quality: dict[str, Any]
    reference_template_report = ""
    reference_template_quality: dict[str, Any] = {}
    stage2_raw_unsupported_markers: list[str] = []
    stage2_repair_unsupported_markers: list[str] = []
    if stage2_model == "qwen":
        if torch.cuda.is_available():
            torch.cuda.set_device(stage2_device_index)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(stage2_device_index)
        stage2_model_obj, stage2_tokenizer = load_text_model(stage2_qwen_dir, load_mode, stage2_device_index)
        stage2_prompt = build_stage2_prompt(
            stage1,
            rule_report,
            detections=trusted_detections,
            patient_info=patient_info,
            visual_review_mode=visual_review_mode,
            weak_detections=weak_detections,
            report_language=report_language,
            rag_context=rag_context,
        )
        stage2_raw = run_text_stage2(
            stage2_model_obj,
            stage2_tokenizer,
            stage2_prompt,
            stage2_max_new_tokens,
            temperature,
            top_p,
            auto_max_new_tokens_cap=auto_max_new_tokens_cap,
            report_language=report_language,
        )
        candidate_report = sanitize_model_report(extract_markdown_report(stage2_raw, report_language=report_language))
        report_quality = score_report_quality(
            candidate_report,
            trusted_detections,
            fact_source_text=fact_source_text,
            visual_review_mode=visual_review_mode,
            report_language=report_language,
        )
        stage2_raw_unsupported_markers = detect_unsupported_generation_markers(stage2_raw)
        if stage2_raw_unsupported_markers:
            report_quality = add_quality_gate_issue(
                report_quality,
                (
                    "Stage2 raw output contains visible unsupported or fabricated content before cleaning: "
                    + ", ".join(stage2_raw_unsupported_markers)
                    if report_language == "en"
                    else "Stage2原始输出包含清洗前可见的事实幻觉：" + "、".join(stage2_raw_unsupported_markers)
                ),
                28,
                hard=True,
            )
        final_report_source = "stage2_first_pass_model_output"
        final_report = report_quality["cleaned_report"]

        if not report_quality["passed"]:
            repair_prompt = build_quality_repair_prompt(
                report_quality["cleaned_report"],
                report_quality,
                stage1,
                rule_report,
                detections=trusted_detections,
                patient_info=patient_info,
                visual_review_mode=visual_review_mode,
                weak_detections=weak_detections,
                report_language=report_language,
                rag_context=rag_context,
            )
            stage2_repair_raw = run_text_stage2(
                stage2_model_obj,
                stage2_tokenizer,
                repair_prompt,
                max(stage2_max_new_tokens, 900) if stage2_max_new_tokens > 0 else 0,
                temperature,
                top_p,
                auto_max_new_tokens_cap=auto_max_new_tokens_cap,
                report_language=report_language,
            )
            stage2_repair_report = sanitize_model_report(extract_markdown_report(stage2_repair_raw, report_language=report_language))
            repair_quality = score_report_quality(
                stage2_repair_report,
                trusted_detections,
                fact_source_text=fact_source_text,
                visual_review_mode=visual_review_mode,
                report_language=report_language,
            )
            stage2_repair_unsupported_markers = detect_unsupported_generation_markers(stage2_repair_raw)
            if stage2_repair_unsupported_markers:
                repair_quality = add_quality_gate_issue(
                    repair_quality,
                    (
                        "Stage2 repair output still contains visible unsupported or fabricated content before cleaning: "
                        + ", ".join(stage2_repair_unsupported_markers)
                        if report_language == "en"
                        else "Stage2修复输出仍包含清洗前可见的事实幻觉：" + "、".join(stage2_repair_unsupported_markers)
                    ),
                    28,
                    hard=True,
                )
            if repair_quality["passed"] or repair_quality["score"] >= report_quality["score"]:
                report_quality = repair_quality
                final_report = repair_quality["cleaned_report"]
                final_report_source = "stage2_repair_model_output"

        if not report_quality["passed"]:
            final_report = build_quality_blocked_report(
                final_report,
                report_quality,
                report_language=report_language,
                patient_info=patient_info,
                visual_review_mode=visual_review_mode,
            )
            final_report_source = f"quality_blocked_{final_report_source}"
        cleanup_model(stage2_model_obj)
    else:
        stage2_raw = ""
        report_quality = {
            "score": 0,
            "passed": False,
            "issues": [
                "Stage2 report-writing model is disabled; rule drafts are not allowed to masquerade as real model output."
                if report_language == "en"
                else "未启用Stage2中文成稿模型；为避免使用规则草稿冒充模型输出，已拦截。"
            ],
            "hard_fail": True,
            "cleaned_report": sanitize_model_report(stage1_raw),
        }
        final_report = build_quality_blocked_report(
            stage1_raw,
            report_quality,
            report_language=report_language,
            patient_info=patient_info,
            visual_review_mode=visual_review_mode,
        )

    elapsed = round(time.time() - start, 2)
    stored_report_quality = dict(report_quality)
    if not save_raw_model_output and not bool(report_quality.get("passed")):
        cleaned_report_text = str(stored_report_quality.get("cleaned_report", ""))
        stored_report_quality["cleaned_report"] = ""
        stored_report_quality["cleaned_report_summary"] = raw_text_summary(cleaned_report_text)
    result: dict[str, Any] = {
        "image_path": image_source,
        "stage1_model": stage1_model,
        "stage2_model": stage2_model,
        "vlm_used": bool(use_vlm),
        "vlm_trigger_policy": vlm_trigger_policy,
        "vlm_skip_min_confidence": vlm_skip_min_confidence,
        "vlm_decision_reason": vlm_decision_reason,
        "report_language": report_language,
        "medgemma_dir": str(medgemma_dir),
        "medgemma_lora_path": str(resolved_medgemma_lora_path) if resolved_medgemma_lora_path is not None else "",
        "qwen_dir": str(qwen_dir),
        "stage1_qwen_dir": str(stage1_qwen_dir),
        "stage2_qwen_dir": str(stage2_qwen_dir),
        "load_mode": load_mode,
        "device_index": device_index,
        "stage2_device_index": stage2_device_index,
        "elapsed_sec": elapsed,
        "patient_info": patient_info or {},
        "scope_allowed": True,
        "user_query": user_query,
        "pneumonia_positive_context": positive_context,
        "yolo_detections": normalized_detections,
        "trusted_yolo_detections": trusted_detections,
        "weak_yolo_detections": weak_detections,
        "yolo_low_conf_threshold": yolo_low_conf_threshold,
        "top_yolo_confidence": top_yolo_confidence,
        "visual_review_mode": visual_review_mode,
        "medgemma_detection_capability": medgemma_detection_capability_note(report_language),
        "yolo_context_text": yolo_context,
        "diagnostic_prior": diagnostic_prior,
        "detector_fact_bridge": detector_fact_bridge,
        "rag_query": rag_query,
        "rag_context": rag_context if save_raw_model_output else "",
        "rag_context_summary": raw_text_summary(rag_context),
        "rag_metadata": rag_metadata,
        "fact_source_summary": raw_text_summary(fact_source_text),
        "stage1_max_new_tokens_requested": stage1_max_new_tokens,
        "stage2_max_new_tokens_requested": stage2_max_new_tokens,
        "auto_max_new_tokens_cap": auto_max_new_tokens_cap,
        "stage1_auto_max_new_tokens_cap": stage1_auto_max_new_tokens_cap,
        "formal_report": formal_report,
        "formal_report_exported": bool(export_reference_template),
        "candidate_regions": regions,
        "stage1_raw": stage1_raw if save_raw_model_output else "",
        "stage1_raw_summary": raw_text_summary(stage1_raw),
        "stage1_parsed": stage1,
        "stage2_raw": stage2_raw if save_raw_model_output else "",
        "stage2_raw_summary": raw_text_summary(stage2_raw),
        "stage2_repair_raw": stage2_repair_raw if save_raw_model_output else "",
        "stage2_repair_raw_summary": raw_text_summary(stage2_repair_raw),
        "stage2_repair_report": stage2_repair_report if save_raw_model_output else "",
        "stage2_repair_report_summary": raw_text_summary(stage2_repair_report),
        "stage2_raw_unsupported_markers": stage2_raw_unsupported_markers,
        "stage2_repair_unsupported_markers": stage2_repair_unsupported_markers,
        "reference_template_report": reference_template_report,
        "reference_template_quality": reference_template_quality,
        "report_quality": stored_report_quality,
        "final_report_source": final_report_source,
        "final_report_is_model_output": bool(report_quality.get("passed") and final_report_source in {"stage2_first_pass_model_output", "stage2_repair_model_output"}),
        "cuda": cuda_snapshot(device_index),
        "stage2_cuda": cuda_snapshot(stage2_device_index),
        "final_report": final_report,
    }
    if save_outputs:
        report_file, meta_file = _save_report_outputs(
            output_root,
            final_report,
            {
                **result,
                "final_report_file": "",
            },
        )
        result["final_report_file"] = str(report_file)
        result["meta_file"] = str(meta_file)
        meta_payload = dict(result)
        meta_file.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    args = parse_args()
    detections = _load_optional_json(args.detections_json)
    patient_info = _load_optional_json(args.patient_json)
    if args.known_pneumonia_positive:
        patient_info = dict(patient_info or {})
        patient_info["known_pneumonia_positive"] = True
        patient_info.setdefault("known_diagnosis", "肺炎阳性")
        patient_info.setdefault("known_diagnosis_source", "user_provided_context")
    result = generate_report_result(
        args.image_path,
        detections=detections,
        patient_info=patient_info,
        device_index=args.device_index,
        stage2_device_index=args.stage2_device_index,
        medgemma_dir=args.medgemma_dir,
        medgemma_lora_path=args.medgemma_lora_path,
        qwen_dir=args.qwen_dir,
        stage1_qwen_dir=args.stage1_qwen_dir,
        stage2_qwen_dir=args.stage2_qwen_dir,
        stage1_model=args.stage1_model,
        stage2_model=args.stage2_model,
        vlm_trigger_policy=args.vlm_trigger_policy,
        vlm_skip_min_confidence=args.vlm_skip_min_confidence,
        report_language=args.report_language,
        load_mode=args.load_mode,
        stage1_max_new_tokens=args.stage1_max_new_tokens,
        stage2_max_new_tokens=args.stage2_max_new_tokens,
        auto_max_new_tokens_cap=args.auto_max_new_tokens_cap,
        stage1_auto_max_new_tokens_cap=args.stage1_auto_max_new_tokens_cap,
        enable_rag=args.enable_rag,
        rag_db_path=args.rag_db_path,
        embedding_model=args.embedding_model,
        rag_top_k=args.rag_top_k,
        rag_max_context_chars=args.rag_max_context_chars,
        user_query=args.user_query,
        yolo_low_conf_threshold=args.yolo_low_conf_threshold,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        output_root=args.output_root,
        save_outputs=True,
        export_reference_template=args.export_reference_template,
        save_raw_model_output=args.save_raw_model_output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
