#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, BitsAndBytesConfig


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT / "ultralytics") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))

from ultralytics import YOLO  # noqa: E402


DEFAULT_IMAGE_PATH = Path(r"C:\Users\46523\Desktop\6.png")
DEFAULT_YOLO_WEIGHTS = Path(os.environ.get("BIYESHEJI_YOLO_WEIGHTS", str(_PROJECT_ROOT / "runs" / "detect" / "train_v1_from_scratch_currentparams_20260422_030522" / "weights" / "best.pt")))
DEFAULT_MEDGEMMA_DIR = Path(os.environ.get("BIYESHEJI_MEDGEMMA_DIR", r"E:\medgemma-1.5-4b-it"))
DEFAULT_TEXT_MODEL_CANDIDATES = [
    Path(p.strip())
    for p in os.environ.get(
        "BIYESHEJI_TEXT_MODEL_CANDIDATES",
        r"E:\Qwen2.5-0.5B-Instruct;E:\Qwen3.5-4B;E:\Qwopus3.5-9B-v3.5;E:\Qwen3.5-2B",
    ).split(";")
    if p.strip()
]
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("BIYESHEJI_REPORT_OUTPUT_ROOT", str(_PROJECT_ROOT / "runs" / "vlm_reports")))
REPORT_STYLE_PROMPT_PATH = _PROJECT_ROOT / "docs" / "prompts" / "肺炎诊断提示词1.md"
FALLBACK_REPORT_STYLE_PROMPT_PATH = _PROJECT_ROOT / "docs" / "prompts" / "肺炎诊断提示词.md"

STAGE2_ASSISTANT_PREFIX = (
    "# 胸部X线结构化报告\n"
    "## 检查信息\n"
    "- 检查类型：胸部X线正位片\n"
    "- 患者信息：未提供\n\n"
    "## 影像所见\n"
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

CLASS_NAME_ALIASES = {
    "aortic enlargement": "Aortic Enlargement",
    "atelectasis": "Atelectasis",
    "calcification": "Calcification",
    "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation",
    "ild": "ILD",
    "infiltration": "Infiltration",
    "interstitial lung disease": "Interstitial Lung Disease",
    "lung opacity": "Lung Opacity",
    "nodule/mass": "Nodule/Mass",
    "other lesion": "Other Lesion",
    "pleural effusion": "Pleural Effusion",
    "pleural thickening": "Pleural Thickening",
    "pneumonia": "Pneumonia",
    "pneumothorax": "Pneumothorax",
    "pulmonary fibrosis": "Pulmonary Fibrosis",
}

PNEUMONIA_RELATED_CLASSES = {
    "Atelectasis",
    "Consolidation",
    "Infiltration",
    "Lung Opacity",
    "Pleural Effusion",
    "Pneumonia",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO + MedGemma + Chinese report pipeline")
    parser.add_argument("--image-path", default=str(DEFAULT_IMAGE_PATH))
    parser.add_argument("--yolo-weights", default=str(DEFAULT_YOLO_WEIGHTS))
    parser.add_argument("--medgemma-dir", default=str(DEFAULT_MEDGEMMA_DIR))
    parser.add_argument("--medgemma-lora-path", default="")
    parser.add_argument("--text-model-candidates", default=";".join(str(p) for p in DEFAULT_TEXT_MODEL_CANDIDATES))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--device-index", type=int, default=1)
    parser.add_argument("--yolo-conf", type=float, default=0.20)
    parser.add_argument("--yolo-iou", type=float, default=0.60)
    parser.add_argument("--yolo-imgsz", type=int, default=960)
    parser.add_argument("--max-det", type=int, default=12)
    parser.add_argument("--stage1-image-mode", choices=["original", "annotated"], default="original")
    parser.add_argument("--medgemma-load-mode", choices=["bf16", "fp16", "8bit", "4bit"], default="bf16")
    parser.add_argument("--stage2-load-mode", choices=["bf16", "fp16", "8bit", "4bit"], default="4bit")
    parser.add_argument("--stage1-max-new-tokens", type=int, default=220)
    parser.add_argument("--stage2-max-new-tokens", type=int, default=420)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_utf8_stdio() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def resolve_dtype(load_mode: str) -> torch.dtype:
    if load_mode == "bf16":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16 if torch.cuda.is_available() else torch.float32
    if load_mode == "fp16":
        return torch.float16 if torch.cuda.is_available() else torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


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


def parse_candidate_paths(raw_value: str) -> list[Path]:
    return [Path(part.strip()) for part in raw_value.split(";") if part.strip()]


def cuda_snapshot() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    return {
        "device": torch.cuda.get_device_name(device),
        "allocated_gib": round(torch.cuda.memory_allocated(device) / 1024**3, 3),
        "reserved_gib": round(torch.cuda.memory_reserved(device) / 1024**3, 3),
        "max_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
        "max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 3),
        "total_gib": round(props.total_memory / 1024**3, 3),
    }


def prepare_cuda_for_stage(device_index: int) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_device(device_index)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def cleanup_cuda_objects(*objects: Any) -> None:
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def patch_ultralytics_custom_modules() -> None:
    patch_errors: list[str] = []
    for module_name in ("train_yolo_detection_v1", "app_streamlit"):
        try:
            module = __import__(module_name, fromlist=["_patch_ultralytics_custom_modules"])
            patch_fn = getattr(module, "_patch_ultralytics_custom_modules", None)
            if callable(patch_fn):
                patch_fn(enable_custom_arch=True)
                return
        except Exception as exc:
            patch_errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Failed to patch Ultralytics custom modules: " + " | ".join(patch_errors))


def normalize_class_name(class_name: str) -> str:
    normalized = re.sub(r"\s+", " ", str(class_name).strip()).lower()
    return CLASS_NAME_ALIASES.get(normalized, str(class_name).strip())


def class_to_chinese(class_name: str) -> str:
    canonical = normalize_class_name(class_name)
    return CLASS_CN_MAP.get(canonical, canonical)


def load_report_style_prompt() -> str:
    if REPORT_STYLE_PROMPT_PATH.exists():
        return REPORT_STYLE_PROMPT_PATH.read_text(encoding="utf-8").strip()
    if FALLBACK_REPORT_STYLE_PROMPT_PATH.exists():
        return FALLBACK_REPORT_STYLE_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return ""


def bbox_to_region(x1: float, y1: float, x2: float, y2: float, width: float, height: float) -> tuple[str, str]:
    cx = ((x1 + x2) / 2.0) / max(width, 1.0)
    cy = ((y1 + y2) / 2.0) / max(height, 1.0)

    if cx < 0.38:
        side_en, side_zh, half_range = "left", "左", (0.0, 0.5)
    elif cx > 0.62:
        side_en, side_zh, half_range = "right", "右", (0.5, 1.0)
    else:
        side_en, side_zh, half_range = "central", "", (0.0, 1.0)

    if cy < 0.30:
        zone_en, zone_zh = "upper", "上肺野"
    elif cy < 0.64:
        zone_en, zone_zh = "mid", "中肺野"
    else:
        zone_en, zone_zh = "lower", "下肺野"

    band_zh = ""
    if side_en in {"left", "right"}:
        half_start, half_end = half_range
        half_ratio = (cx - half_start) / max(half_end - half_start, 1e-6)
        if half_ratio < 0.28:
            band_zh = "外带"
        elif half_ratio > 0.72:
            band_zh = "内带"

    if side_en == "central":
        return f"{zone_en} central thorax", zone_zh
    region_zh = f"{side_zh}{zone_zh}"
    if band_zh:
        region_zh = f"{region_zh}{band_zh}"
    return f"{side_en} {zone_en} lung zone", region_zh


def build_candidate_phrase_zh(class_name: str, region_zh: str, bbox: list[float], width: float, height: float) -> str:
    canonical_name = normalize_class_name(class_name)
    x1, y1, x2, y2 = bbox
    area_ratio = max((x2 - x1) * (y2 - y1), 1.0) / max(width * height, 1.0)
    side_zh = region_zh[0] if region_zh.startswith(("左", "右")) else ""

    extent = "大片" if area_ratio >= 0.14 else "片状" if area_ratio >= 0.03 else "小片状"
    if canonical_name == "Pleural Effusion":
        return f"{side_zh}侧胸腔积液候选" if side_zh else "胸腔积液候选"
    if canonical_name == "Pleural Thickening":
        return f"{side_zh}侧胸膜增厚候选" if side_zh else "胸膜增厚候选"
    if canonical_name == "Pneumothorax":
        return f"{side_zh}侧气胸候选" if side_zh else "气胸候选"
    if canonical_name == "Cardiomegaly":
        return "心影增大候选"
    if canonical_name == "Aortic Enlargement":
        return "主动脉增宽候选"
    if canonical_name in {"Consolidation", "Pneumonia"}:
        return f"{region_zh}{extent}实变影候选"
    if canonical_name == "Infiltration":
        return f"{region_zh}{extent}浸润影候选"
    if canonical_name == "Lung Opacity":
        return f"{region_zh}{extent}高密度影候选"
    if canonical_name == "Atelectasis":
        return f"{region_zh}肺不张候选"
    if canonical_name == "Nodule/Mass":
        lesion_phrase = "小结节样病灶候选" if area_ratio < 0.02 else "结节/肿块样病灶候选"
        return f"{region_zh}{lesion_phrase}"
    if canonical_name == "Calcification":
        return f"{region_zh}钙化灶候选"
    if canonical_name in {"ILD", "Interstitial Lung Disease", "Pulmonary Fibrosis"}:
        return f"{region_zh}间质纤维化样改变候选"
    if canonical_name == "Other Lesion":
        return f"{region_zh}异常影候选"
    return f"{region_zh}{class_to_chinese(canonical_name)}候选"


def enrich_detection_records(detections: list[dict[str, Any]], width: float, height: float) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for detection in detections:
        bbox = [round(float(v), 2) for v in detection.get("bbox", [0, 0, 0, 0])]
        class_name = normalize_class_name(str(detection.get("class_name") or detection.get("class") or "Unknown"))
        region_en, region_zh = bbox_to_region(*bbox, width, height)
        candidate_phrase_zh = build_candidate_phrase_zh(class_name, region_zh, bbox, width, height)
        enriched_item = dict(detection)
        enriched_item["class"] = class_name
        enriched_item["class_name"] = class_name
        enriched_item["class_cn"] = class_to_chinese(class_name)
        enriched_item["bbox"] = bbox
        enriched_item["confidence"] = round(float(detection.get("confidence", 0.0)), 4)
        enriched_item["region_en"] = region_en
        enriched_item["region_zh"] = region_zh
        enriched_item["candidate_phrase_zh"] = candidate_phrase_zh
        enriched_item["pneumonia_related"] = class_name in PNEUMONIA_RELATED_CLASSES
        enriched.append(enriched_item)
    enriched.sort(key=lambda item: item["confidence"], reverse=True)
    return enriched


def extract_blue_annotation_detections(image_path: Path) -> list[dict[str, Any]]:
    """Recover upstream YOLO-style blue boxes from an already annotated image.

    This is only a fallback for demo images that are already YOLO renderings.
    It does not replace model inference on raw images.
    """
    image = Image.open(image_path).convert("RGB")
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return []
    red = arr[:, :, 0]
    green = arr[:, :, 1]
    blue = arr[:, :, 2]
    mask = (blue > 150) & (red < 90) & (green < 140)
    if int(mask.sum()) < 20:
        return []

    height, width = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    detections: list[dict[str, Any]] = []
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        pts: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(pts) < 8:
            continue
        comp_y = [p[0] for p in pts]
        comp_x = [p[1] for p in pts]
        x1, x2 = min(comp_x), max(comp_x)
        y1, y2 = min(comp_y), max(comp_y)
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            continue
        detections.append(
            {
                "class_name": "Lung Opacity",
                "confidence": 0.50,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "source": "input_blue_annotation_fallback",
            }
        )

    if not detections:
        return []
    x1 = min(det["bbox"][0] for det in detections)
    y1 = min(det["bbox"][1] for det in detections)
    x2 = max(det["bbox"][2] for det in detections)
    y2 = max(det["bbox"][3] for det in detections)
    return [
        {
            "class_name": "Lung Opacity",
            "confidence": 0.50,
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "source": "input_blue_annotation_fallback",
        }
    ]


def run_yolo_detection(
    weights_path: Path,
    image_path: Path,
    output_dir: Path,
    device_index: int,
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
) -> tuple[list[dict[str, Any]], str]:
    model = YOLO(str(weights_path))
    names = model.names
    results = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        device=device_index if torch.cuda.is_available() else "cpu",
        verbose=False,
        save=False,
    )
    result = results[0]
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    detections: list[dict[str, Any]] = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.detach().cpu().tolist()
        confs = result.boxes.conf.detach().cpu().tolist()
        clss = result.boxes.cls.detach().cpu().tolist()
        for bbox, score, cls_idx in zip(boxes, confs, clss):
            detections.append(
                {
                    "class_name": names[int(cls_idx)],
                    "confidence": round(float(score), 4),
                    "bbox": [round(float(v), 2) for v in bbox],
                }
            )
    detections = enrich_detection_records(detections, width, height)
    if not detections:
        detections = enrich_detection_records(extract_blue_annotation_detections(image_path), width, height)

    annotated_bgr = result.plot()
    annotated_path = output_dir / "yolo_annotated.png"
    Image.fromarray(annotated_bgr[..., ::-1]).save(annotated_path)
    cleanup_cuda_objects(model, results, result)
    return detections, str(annotated_path)


def build_detector_hint_text(detections: list[dict[str, Any]]) -> tuple[str, str]:
    if not detections:
        empty = "No detector boxes were retained above threshold."
        return empty, "未检出高于阈值的候选病灶框。"

    english_lines = []
    chinese_lines = []
    for index, det in enumerate(detections[:6], start=1):
        english_lines.append(
            f"{index}. {det['class_name']} ({det['confidence']:.2f}) at {det['region_en']}, bbox={det['bbox']}"
        )
        chinese_lines.append(
            f"{index}. {det.get('candidate_phrase_zh', det['class_cn'])}（类别：{det['class_cn']}，置信度 {det['confidence']:.2f}，框坐标={det['bbox']}）"
        )
    return "\n".join(english_lines), "\n".join(chinese_lines)


def load_medgemma_model(
    model_dir: Path,
    device_index: int,
    load_mode: str,
    lora_path: Path | None = None,
) -> tuple[Any, Any, torch.dtype]:
    compute_dtype = resolve_dtype(load_mode)
    quant_config = build_quant_config(load_mode, compute_dtype)
    load_kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": str(model_dir),
        "local_files_only": True,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config
    else:
        load_kwargs["torch_dtype"] = compute_dtype
    if torch.cuda.is_available():
        load_kwargs["device_map"] = {"": device_index}
    else:
        load_kwargs["device_map"] = "cpu"
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(**load_kwargs).eval()
    if lora_path is not None:
        model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False).eval()
    return model, processor, compute_dtype


def build_stage1_prompt(detector_hint_en: str) -> str:
    return (
        "You are a cautious chest radiograph reporting assistant.\n"
        "Analyze the chest X-ray directly from the image itself.\n"
        "An external YOLO detector or upstream annotated image has suggested possible regions of interest below. "
        "Use these hints as localization priors: preserve the location wording when it is visually plausible, "
        "but describe the abnormality as suspected/candidate rather than definitive if image evidence is limited.\n"
        "Do not mention detector confidences in the final report. "
        "Do not invent unsupported diagnoses, laterality, severity, tubes, or treatment.\n"
        "Focus especially on pneumonia-relevant findings such as consolidation, infiltration, or lung opacity, but do not force a pneumonia diagnosis if the image does not support it.\n"
        "If no clear acute abnormality is seen, say so plainly.\n"
        "Output exactly in this format:\n"
        "<report>\n"
        "Findings: ...\n"
        "Impression: ...\n"
        "Limitations: ...\n"
        "</report>\n\n"
        "External detector hints:\n"
        f"{detector_hint_en}"
    )


def run_medgemma_stage(
    model: Any,
    processor: Any,
    image_path: Path,
    detector_hint_en: str,
    max_new_tokens: int,
) -> str:
    image = Image.open(image_path).convert("RGB")
    prompt = build_stage1_prompt(detector_hint_en)
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    model_device = next(model.parameters()).device
    inputs = {key: (value.to(model_device) if hasattr(value, "to") else value) for key, value in inputs.items()}
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "eos_token_id": model.config.eos_token_id,
    }
    thought_token_id = processor.tokenizer.convert_tokens_to_ids("<unused94>")
    if isinstance(thought_token_id, int) and thought_token_id >= 0:
        generate_kwargs["bad_words_ids"] = [[thought_token_id]]
    input_length = int(inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        generated = model.generate(**inputs, **generate_kwargs)
    new_tokens = generated[0][input_length:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def extract_stage1_fields(text: str) -> dict[str, str]:
    report_text = text.strip()
    match = re.search(r"<report>\s*(.*?)\s*</report>", report_text, flags=re.S | re.I)
    if match:
        report_text = match.group(1).strip()
    fields = {"findings": "", "impression": "", "limitations": ""}
    patterns = {
        "findings": r"Findings\s*:\s*(.*?)(?=\n[A-Z][A-Za-z ]+\s*:|\Z)",
        "impression": r"Impression\s*:\s*(.*?)(?=\n[A-Z][A-Za-z ]+\s*:|\Z)",
        "limitations": r"Limitations\s*:\s*(.*?)(?=\n[A-Z][A-Za-z ]+\s*:|\Z)",
    }
    for key, pattern in patterns.items():
        found = re.search(pattern, report_text, flags=re.S)
        if found:
            fields[key] = re.sub(r"\s+", " ", found.group(1)).strip()
    return fields


def load_text_model(candidate_paths: list[Path], device_index: int, load_mode: str) -> tuple[Any, Any, Path, torch.dtype, list[dict[str, str]]]:
    compute_dtype = resolve_dtype(load_mode)
    quant_config = build_quant_config(load_mode, compute_dtype)
    errors: list[dict[str, str]] = []
    for candidate in candidate_paths:
        if not candidate.exists():
            errors.append({"path": str(candidate), "error": "path_not_found"})
            continue
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(candidate),
                trust_remote_code=True,
                local_files_only=True,
                fix_mistral_regex=True,
            )
            kwargs: dict[str, Any] = {
                "pretrained_model_name_or_path": str(candidate),
                "trust_remote_code": True,
                "local_files_only": True,
                "low_cpu_mem_usage": True,
            }
            if quant_config is not None:
                kwargs["quantization_config"] = quant_config
            else:
                kwargs["torch_dtype"] = compute_dtype
            if torch.cuda.is_available():
                kwargs["device_map"] = {"": device_index}
            else:
                kwargs["device_map"] = "cpu"
            model = AutoModelForCausalLM.from_pretrained(**kwargs).eval()
            return model, tokenizer, candidate, compute_dtype, errors
        except Exception as exc:
            errors.append({"path": str(candidate), "error": f"{type(exc).__name__}: {exc}"})
    raise RuntimeError(f"No stage2 text model could be loaded: {json.dumps(errors, ensure_ascii=False)}")


def build_stage2_messages(stage1_fields: dict[str, str], detector_hint_zh: str) -> list[dict[str, str]]:
    style_prompt = load_report_style_prompt()
    user_content = (
        "Please rewrite the following chest X-ray interpretation into a polished Chinese radiology report.\n"
        "Hard rules:\n"
        "- Output Chinese only.\n"
        "- Do not repeat template instructions.\n"
        "- Do not explain what you are doing.\n"
        "- Do not output analysis, notes, or reasoning.\n"
        "- Avoid repetitive generic normal statements.\n"
        "- Do not add unsupported diseases, treatment plans, or strong diagnoses.\n"
        "- If pneumonia is not clearly supported, write '倾向炎性改变/肺炎相关改变需结合临床' rather than forcing a definite pneumonia diagnosis.\n"
        "- Treat YOLO hints as upstream lesion priors. If a hint exists, preserve its location in 所见 unless it clearly conflicts with the image.\n"
        "- If Stage1 says normal but YOLO hints exist, do not simply output a normal report; instead write a cautious candidate finding and state the limitation.\n"
        "- Recommendations must stay conservative.\n\n"
        "Stage1 image interpretation:\n"
        f"Findings: {stage1_fields.get('findings') or 'Not clearly provided'}\n"
        f"Impression: {stage1_fields.get('impression') or 'Not clearly provided'}\n"
        f"Limitations: {stage1_fields.get('limitations') or 'Not clearly provided'}\n\n"
        "YOLO detector hints:\n"
        f"{detector_hint_zh}\n\n"
        "Continue the report directly from the provided markdown prefix."
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a senior Chinese radiology report editor. "
                "Your job is to rewrite factual image findings into a natural, professional Chinese chest X-ray report.\n\n"
                f"{style_prompt}"
            ),
        },
        {"role": "user", "content": user_content},
    ]


def run_stage2_text_model(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + STAGE2_ASSISTANT_PREFIX
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
    else:
        kwargs.update({"do_sample": False})
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **kwargs)
    trimmed = output_ids[:, inputs.input_ids.shape[1] :]
    decoded = tokenizer.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    return (STAGE2_ASSISTANT_PREFIX + decoded).strip()


def normalize_stage2_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = re.sub(r"(?is)<unused94>thought.*?(?=#\s*胸部X线结构化报告)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def score_report_candidate(text: str) -> tuple[int, int, int, int]:
    normalized = text.strip()
    section_score = sum(
        marker in normalized
        for marker in ("## 影像所见", "## 印象", "## 诊断印象", "## 局限性", "## 备注", "## 建议")
    )
    chinese_char_count = len(re.findall(r"[\u4e00-\u9fff]", normalized))
    bullet_count = len(re.findall(r"(?m)^-\s+", normalized))
    return (section_score, chinese_char_count, bullet_count, len(normalized))


def translate_with_simple_rules(text: str) -> str:
    replacements = [
        ("Lung Opacity (0.50) at mid central thorax.", "中肺野标注提示区域可见小片状高密度影候选，倾向炎性改变可能。"),
        ("The lungs are clear.", "双肺未见明确局灶性实变影。"),
        ("The heart size is normal.", "心影大小未见明显增大。"),
        ("The mediastinum is normal.", "纵隔影未见明显异常增宽。"),
        ("The mediastinum is unremarkable.", "纵隔影未见明显异常增宽。"),
        ("No pleural effusion or pneumothorax is seen.", "未见明确胸腔积液或气胸征象。"),
        ("No acute abnormality is seen.", "当前胸片未见明确急性异常。"),
        ("No acute cardiopulmonary process.", "未见明确急性心肺异常。"),
        ("This is a single image.", "当前结果基于单张图像。"),
        ("The image is limited by the presence of annotation artifacts.", "图像存在标注覆盖物，对局部解读造成一定干扰。"),
    ]
    output = text
    for src, dst in replacements:
        output = output.replace(src, dst)
    return output


def reorder_report_sections(text: str) -> str:
    marker = "# 胸部X线结构化报告"
    if marker not in text:
        return text
    start = text.find(marker)
    body = text[start + len(marker) :].strip()
    matches = list(re.finditer(r"(?ms)^##\s+([^\n]+)\n(.*?)(?=^##\s+|\Z)", body))
    if not matches:
        return text
    sections: dict[str, str] = {}
    for match in matches:
        title = match.group(1).strip()
        content = match.group(2).strip()
        if title:
            sections[title] = content
    ordered_titles = ["检查信息", "影像所见", "印象", "局限性", "建议"]
    lines = [marker]
    for title in ordered_titles:
        content = sections.get(title, "").strip()
        if content:
            lines.append(f"## {title}\n{content}")
    for title, content in sections.items():
        if title not in ordered_titles and content.strip():
            lines.append(f"## {title}\n{content.strip()}")
    return "\n\n".join(lines).strip()


def polish_report_text(text: str) -> str:
    normalized = normalize_stage2_text(text)
    normalized = translate_with_simple_rules(normalized)
    normalized = normalized.replace("## 诊断意见", "## 印象")
    normalized = normalized.replace("## 诊断印象", "## 印象")
    normalized = normalized.replace("## 报告", "## 印象")
    normalized = normalized.replace("## 备注", "## 局限性")
    normalized = normalized.replace("# 胸部X线报告", "# 胸部X线结构化报告")
    normalized = normalized.replace("建议复查胸部CT以进一步明确诊断。", "必要时可复查胸片或完善胸部CT以进一步评估。")
    normalized = re.sub(r"(?m)^- 建议完善血常规、C反应蛋白、降钙素原等检查。\n?", "", normalized)
    normalized = re.sub(r"(?m)^- 建议患者及时就诊，遵医嘱治疗。\n?", "", normalized)
    normalized = re.sub(r"(?m)^-\s*$", "", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if "## 建议" not in normalized:
        normalized += "\n\n## 建议\n- 建议结合临床与原始影像综合判断。"
    normalized = reorder_report_sections(normalized)
    return normalized


def extract_markdown_report(text: str) -> str:
    normalized = normalize_stage2_text(text)
    candidates: list[str] = []
    for marker in ("# 胸部X线结构化报告", "# 胸部X线报告"):
        starts = [match.start() for match in re.finditer(re.escape(marker), normalized)]
        if starts:
            starts.append(len(normalized))
            for start, end in zip(starts, starts[1:]):
                candidate = normalized[start:end].strip()
                if candidate:
                    candidates.append(candidate)
    if candidates:
        best = max(candidates, key=score_report_candidate)
        return polish_report_text(best)
    match = re.search(r"```markdown\s*(.*?)```", normalized, flags=re.S | re.I)
    if match:
        return polish_report_text(match.group(1))
    return polish_report_text(normalized)


def looks_like_valid_report(text: str) -> bool:
    normalized = polish_report_text(extract_markdown_report(text))
    required = ["# 胸部X线结构化报告", "## 影像所见", "## 印象", "## 局限性", "## 建议"]
    invalid_markers = [
        "用2到4条",
        "用1到2条",
        "仅给出保守",
        "说明覆盖物",
        "Continue the report directly",
        "Do not repeat template instructions",
    ]
    if not all(marker in normalized for marker in required):
        return False
    if any(marker in normalized for marker in invalid_markers):
        return False
    bullet_count = len(re.findall(r"(?m)^-\s+", normalized))
    return bullet_count >= 5


def build_fallback_report(stage1_fields: dict[str, str]) -> str:
    findings = translate_with_simple_rules(stage1_fields.get("findings", "")).strip() or "双肺所见信息有限，未见足够明确的异常描述。"
    impression = translate_with_simple_rules(stage1_fields.get("impression", "")).strip() or "当前图像未提示足够明确的异常结论。"
    limitations = translate_with_simple_rules(stage1_fields.get("limitations", "")).strip() or "当前报告基于单张图像与模型输出整理，仍需结合原始影像复核。"
    return (
        "# 胸部X线结构化报告\n"
        "## 检查信息\n"
        "- 检查类型：胸部X线正位片\n"
        "- 患者信息：未提供\n\n"
        "## 影像所见\n"
        f"- {findings}\n\n"
        "## 印象\n"
        f"- {impression}\n\n"
        "## 局限性\n"
        f"- {limitations}\n\n"
        "## 建议\n"
        "- 建议结合临床与原始影像综合判断。"
    )


def resolve_stage1_image_path(original_path: Path, annotated_path: Path, mode: str) -> Path:
    return annotated_path if mode == "annotated" else original_path


def ensure_local_image_path(image_input: str | Path | Image.Image, output_dir: Path, stem: str = "input_image") -> Path:
    if isinstance(image_input, (str, Path)):
        image_path = Path(image_input)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        return image_path
    if isinstance(image_input, Image.Image):
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / f"{stem}.png"
        image_input.convert("RGB").save(image_path)
        return image_path
    raise TypeError(f"Unsupported image input type: {type(image_input)!r}")


def format_patient_info(patient_info: dict[str, Any] | None) -> str:
    if not patient_info:
        return "未提供"
    parts: list[str] = []
    name = str(patient_info.get("name", "")).strip()
    age = str(patient_info.get("age", "")).strip()
    gender = str(patient_info.get("gender", "")).strip()
    if name:
        parts.append(name)
    if age:
        parts.append(f"{age}岁")
    if gender:
        parts.append(gender)
    return "，".join(parts) if parts else "未提供"


def apply_patient_info_to_report(report: str, patient_info: dict[str, Any] | None) -> str:
    patient_summary = format_patient_info(patient_info)
    updated_report, replacements = re.subn(
        r"(?m)^- 患者信息：.*$",
        f"- 患者信息：{patient_summary}",
        report,
        count=1,
    )
    if replacements:
        return updated_report
    if "## 检查信息" in report:
        return report.replace("## 检查信息\n", f"## 检查信息\n- 患者信息：{patient_summary}\n", 1)
    return report


def save_pipeline_outputs(
    output_root: Path,
    stage1_raw: str,
    stage1_fields: dict[str, str],
    stage2_raw: str,
    final_report: str,
    metadata: dict[str, Any],
) -> dict[str, str]:
    run_dir = output_root / f"yolo_medgemma_zh_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "stage1_raw": str(run_dir / "stage1_raw.txt"),
        "stage1_fields": str(run_dir / "stage1_fields.json"),
        "stage2_raw": str(run_dir / "stage2_raw.txt"),
        "final_report": str(run_dir / "final_report.md"),
        "metadata": str(run_dir / "run_metadata.json"),
    }
    Path(paths["stage1_raw"]).write_text(stage1_raw + "\n", encoding="utf-8")
    Path(paths["stage1_fields"]).write_text(json.dumps(stage1_fields, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(paths["stage2_raw"]).write_text(stage2_raw + "\n", encoding="utf-8")
    Path(paths["final_report"]).write_text(final_report + "\n", encoding="utf-8")
    Path(paths["metadata"]).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


def run_two_stage_zh_report(
    image_input: str | Path | Image.Image,
    detections: list[dict[str, Any]] | None = None,
    patient_info: dict[str, Any] | None = None,
    *,
    device_index: int = 1,
    medgemma_dir: str | Path = DEFAULT_MEDGEMMA_DIR,
    medgemma_lora_path: str | Path | None = None,
    text_model_candidates: list[str | Path] | str | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    stage1_image_mode: str = "original",
    medgemma_load_mode: str = "bf16",
    stage2_load_mode: str = "4bit",
    stage1_max_new_tokens: int = 220,
    stage2_max_new_tokens: int = 420,
    temperature: float = 0.0,
    top_p: float = 0.8,
) -> dict[str, Any]:
    ensure_utf8_stdio()
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    medgemma_dir = Path(medgemma_dir)
    lora_path = Path(medgemma_lora_path) if medgemma_lora_path else None
    if not medgemma_dir.exists():
        raise FileNotFoundError(f"MedGemma directory not found: {medgemma_dir}")
    if lora_path is not None and not lora_path.exists():
        raise FileNotFoundError(f"MedGemma LoRA adapter not found: {lora_path}")

    if text_model_candidates is None:
        candidate_paths = list(DEFAULT_TEXT_MODEL_CANDIDATES)
    elif isinstance(text_model_candidates, str):
        candidate_paths = parse_candidate_paths(text_model_candidates)
    else:
        candidate_paths = [Path(item) for item in text_model_candidates]

    working_dir = output_root / "_tmp_yolo_medgemma"
    working_dir.mkdir(parents=True, exist_ok=True)
    image_path = ensure_local_image_path(image_input, working_dir, stem=f"pipeline_input_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    with Image.open(image_path) as image_handle:
        width, height = image_handle.size

    if detections is None:
        raise ValueError("run_two_stage_zh_report currently requires precomputed detections when used as an imported function.")

    detections = enrich_detection_records(detections, width, height)
    detector_hint_en, detector_hint_zh = build_detector_hint_text(detections)

    meta: dict[str, Any] = {
        "image_path": str(image_path),
        "medgemma_dir": str(medgemma_dir),
        "medgemma_lora_path": str(lora_path) if lora_path is not None else "",
        "device_index": device_index,
        "patient_info": patient_info or {},
        "detections": detections,
        "stage1_image_mode": stage1_image_mode,
    }

    prepare_cuda_for_stage(device_index)
    t1 = time.perf_counter()
    medgemma_model, medgemma_processor, medgemma_dtype = load_medgemma_model(
        medgemma_dir,
        device_index,
        medgemma_load_mode,
        lora_path=lora_path,
    )
    stage1_raw = run_medgemma_stage(
        model=medgemma_model,
        processor=medgemma_processor,
        image_path=image_path,
        detector_hint_en=detector_hint_en,
        max_new_tokens=stage1_max_new_tokens,
    )
    stage1_elapsed = round(time.perf_counter() - t1, 2)
    meta["stage1_elapsed_sec"] = stage1_elapsed
    meta["stage1_cuda_snapshot"] = cuda_snapshot()
    meta["stage1_dtype"] = str(medgemma_dtype)
    stage1_fields = extract_stage1_fields(stage1_raw)
    cleanup_cuda_objects(medgemma_model, medgemma_processor)

    prepare_cuda_for_stage(device_index)
    t2 = time.perf_counter()
    text_model, tokenizer, text_model_path, text_dtype, load_errors = load_text_model(candidate_paths, device_index, stage2_load_mode)
    stage2_messages = build_stage2_messages(stage1_fields, detector_hint_zh)
    stage2_raw = run_stage2_text_model(
        model=text_model,
        tokenizer=tokenizer,
        messages=stage2_messages,
        max_new_tokens=stage2_max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    stage2_elapsed = round(time.perf_counter() - t2, 2)
    meta["stage2_elapsed_sec"] = stage2_elapsed
    meta["stage2_model_path"] = str(text_model_path)
    meta["stage2_dtype"] = str(text_dtype)
    meta["stage2_load_errors"] = load_errors
    meta["stage2_cuda_snapshot"] = cuda_snapshot()
    cleanup_cuda_objects(text_model, tokenizer)

    if looks_like_valid_report(stage2_raw):
        final_report = extract_markdown_report(stage2_raw)
    else:
        final_report = build_fallback_report(stage1_fields)
    final_report = apply_patient_info_to_report(final_report, patient_info)
    meta["detector_hint_zh"] = detector_hint_zh
    meta["detector_hint_en"] = detector_hint_en

    paths = save_pipeline_outputs(
        output_root=output_root,
        stage1_raw=stage1_raw,
        stage1_fields=stage1_fields,
        stage2_raw=stage2_raw,
        final_report=final_report,
        metadata=meta,
    )
    return {
        "final_report": final_report,
        "stage1_fields": stage1_fields,
        "stage1_raw": stage1_raw,
        "stage2_raw": stage2_raw,
        "detections": detections,
        "paths": paths,
        "metadata": meta,
    }


def main() -> None:
    ensure_utf8_stdio()
    args = parse_args()
    torch.manual_seed(args.seed)

    image_path = Path(args.image_path)
    yolo_weights = Path(args.yolo_weights)
    medgemma_dir = Path(args.medgemma_dir)
    medgemma_lora_path = Path(args.medgemma_lora_path) if str(args.medgemma_lora_path).strip() else None
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not yolo_weights.exists():
        raise FileNotFoundError(f"YOLO weights not found: {yolo_weights}")
    if not medgemma_dir.exists():
        raise FileNotFoundError(f"MedGemma directory not found: {medgemma_dir}")
    if medgemma_lora_path is not None and not medgemma_lora_path.exists():
        raise FileNotFoundError(f"MedGemma LoRA adapter not found: {medgemma_lora_path}")

    patch_ultralytics_custom_modules()

    run_tmp_dir = output_root / "_tmp_yolo_medgemma"
    run_tmp_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "image_path": str(image_path),
        "yolo_weights": str(yolo_weights),
        "medgemma_dir": str(medgemma_dir),
        "medgemma_lora_path": str(medgemma_lora_path) if medgemma_lora_path is not None else "",
        "device_index": args.device_index,
        "stage1_image_mode": args.stage1_image_mode,
    }

    prepare_cuda_for_stage(args.device_index)
    t0 = time.perf_counter()
    detections, annotated_path_str = run_yolo_detection(
        weights_path=yolo_weights,
        image_path=image_path,
        output_dir=run_tmp_dir,
        device_index=args.device_index,
        conf=args.yolo_conf,
        iou=args.yolo_iou,
        imgsz=args.yolo_imgsz,
        max_det=args.max_det,
    )
    yolo_elapsed = round(time.perf_counter() - t0, 2)
    annotated_path = Path(annotated_path_str)
    detector_hint_en, detector_hint_zh = build_detector_hint_text(detections)
    meta["detections"] = detections
    meta["annotated_image_path"] = str(annotated_path)
    meta["yolo_elapsed_sec"] = yolo_elapsed

    prepare_cuda_for_stage(args.device_index)
    stage1_image_path = resolve_stage1_image_path(image_path, annotated_path, args.stage1_image_mode)
    t1 = time.perf_counter()
    medgemma_model, medgemma_processor, medgemma_dtype = load_medgemma_model(
        medgemma_dir,
        args.device_index,
        args.medgemma_load_mode,
        lora_path=medgemma_lora_path,
    )
    stage1_raw = run_medgemma_stage(
        model=medgemma_model,
        processor=medgemma_processor,
        image_path=stage1_image_path,
        detector_hint_en=detector_hint_en,
        max_new_tokens=args.stage1_max_new_tokens,
    )
    stage1_elapsed = round(time.perf_counter() - t1, 2)
    stage1_fields = extract_stage1_fields(stage1_raw)
    meta["stage1_elapsed_sec"] = stage1_elapsed
    meta["stage1_dtype"] = str(medgemma_dtype)
    meta["stage1_cuda"] = cuda_snapshot()
    cleanup_cuda_objects(medgemma_model, medgemma_processor)

    prepare_cuda_for_stage(args.device_index)
    stage2_messages = build_stage2_messages(stage1_fields, detector_hint_zh)
    stage2_raw = ""
    final_report = ""
    stage2_model_path = None
    stage2_errors: list[dict[str, str]] = []
    t2 = time.perf_counter()
    try:
        stage2_model, stage2_tokenizer, loaded_path, stage2_dtype, stage2_errors = load_text_model(
            parse_candidate_paths(args.text_model_candidates),
            args.device_index,
            args.stage2_load_mode,
        )
        stage2_model_path = str(loaded_path)
        stage2_raw = run_stage2_text_model(
            model=stage2_model,
            tokenizer=stage2_tokenizer,
            messages=stage2_messages,
            max_new_tokens=args.stage2_max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        final_report = extract_markdown_report(stage2_raw)
        if not looks_like_valid_report(final_report):
            final_report = build_fallback_report(stage1_fields)
        meta["stage2_dtype"] = str(stage2_dtype)
        meta["stage2_cuda"] = cuda_snapshot()
        cleanup_cuda_objects(stage2_model, stage2_tokenizer)
    except Exception as exc:
        stage2_raw = f"STAGE2_ERROR: {type(exc).__name__}: {exc}"
        final_report = build_fallback_report(stage1_fields)
    stage2_elapsed = round(time.perf_counter() - t2, 2)

    meta["stage2_model_path"] = stage2_model_path
    meta["stage2_errors"] = stage2_errors
    meta["stage2_elapsed_sec"] = stage2_elapsed

    saved = save_pipeline_outputs(
        output_root=output_root,
        stage1_raw=stage1_raw,
        stage1_fields=stage1_fields,
        stage2_raw=stage2_raw,
        final_report=final_report,
        metadata=meta,
    )
    print(json.dumps({"saved": saved, "final_report": final_report, "meta": meta}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
