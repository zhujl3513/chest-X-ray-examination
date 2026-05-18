#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Two-stage chest X-ray report generation pipeline with VRAM cap awareness.

Stage 1: NV-Reason-CXR-3B (+ optional LoRA) extracts conservative findings.
Stage 2: A Chinese text model rewrites those findings into a formal report.

The pipeline loads the two models sequentially and frees CUDA memory between
stages to keep single-GPU peak VRAM under the configured budget.
"""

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

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault(
    "PYTORCH_ALLOC_CONF",
    "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.8",
)

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
from transformers.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE_PATH = Path(r"C:\Users\46523\Desktop\6.png")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "vlm_reports"
DEFAULT_STAGE1_MODEL = PROJECT_ROOT / "models" / "NV-Reason-CXR-3B"
DEFAULT_STAGE1_ADAPTER = PROJECT_ROOT / "knowledge" / "nv_reason_cxr_3b_lora_output_nlmcxr400_gpu10g" / "final"
DEFAULT_STAGE2_PROMPT_FILE = PROJECT_ROOT / "肺炎诊断提示词.md"
DEFAULT_TEXT_MODEL_CANDIDATES = [
    Path(r"E:\Qwopus3.5-9B-v3.5"),
    Path(r"E:\Qwen3.5-4B"),
    Path(r"E:\Qwen3.5-2B"),
]


STAGE1_SYSTEM_PROMPT = """You are a conservative chest X-ray interpretation assistant for research use.
Rules:
- Use only findings supported by the image.
- Blue boxes, black blocks, arrows, labels, or overlays are annotation artifacts, not anatomy or pathology.
- If the image quality or overlays limit interpretation, say so explicitly.
- Do not invent coordinates, confidence scores, patient demographics, support devices, or unsupported diagnoses.
- Prefer cautious descriptive findings over definitive disease claims.

Output exactly in this format:
<answer>
Findings: ...
Impression: ...
Limitations: ...
</answer>
"""


STAGE1_USER_PROMPT = (
    "Analyze this frontal chest X-ray conservatively. "
    "Summarize visible cardiopulmonary findings and any interpretation limits."
)


STAGE2_SYSTEM_PROMPT = """你是严谨、保守、可审阅的中文胸部X线报告整理助手。
你只能根据上游模型明确给出的 Findings、Impression、Limitations 和补充临床背景进行翻译、改写和归并，绝对不能新增医学事实。

规则：
- 不得新增病灶、部位、数量、坐标、置信度、患者信息或治疗方案。
- 如果上游表达不确定，必须保留这种不确定性。
- 如果上游没有明确提到肺炎、积液、气胸、心影增大等，就不要自行补写。
- 建议部分只允许写保守、通用、不过度承诺的下一步建议。
- 只输出最终 Markdown 报告，不要输出思维链、解释或英文前言。
"""


STAGE2_ASSISTANT_PREFIX = """# 胸部X线结构化报告
## 检查信息
- 检查类型：胸部X线正位片
- 患者信息：未提供

## 影像所见
- """


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage chest X-ray report pipeline")
    parser.add_argument("--image-path", default=str(DEFAULT_IMAGE_PATH))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--stage1-model", default=str(DEFAULT_STAGE1_MODEL))
    parser.add_argument("--stage1-adapter", default=str(DEFAULT_STAGE1_ADAPTER))
    parser.add_argument("--stage2-prompt-file", default=str(DEFAULT_STAGE2_PROMPT_FILE))
    parser.add_argument("--disable-stage1-adapter", action="store_true")
    parser.add_argument("--stage1-load-mode", choices=["bf16", "8bit", "4bit"], default="bf16")
    parser.add_argument("--stage1-max-new-tokens", type=int, default=768)
    parser.add_argument("--text-model-candidates", default=";".join(str(p) for p in DEFAULT_TEXT_MODEL_CANDIDATES))
    parser.add_argument("--stage2-load-mode", choices=["bf16", "8bit", "4bit"], default="4bit")
    parser.add_argument("--stage2-max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-vram-gib", type=float, default=18.0)
    parser.add_argument("--clinical-context", default="", help="Optional extra clinical context or symptoms.")
    parser.add_argument("--device-index", type=int, default=1, help="Physical GPU index to expose via CUDA_VISIBLE_DEVICES.")
    return parser.parse_args()


def ensure_utf8_stdio() -> None:
    if sys.platform.startswith("win"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass


def parse_candidate_paths(raw_value: str) -> list[Path]:
    return [Path(part.strip()) for part in raw_value.split(";") if part.strip()]


def load_stage2_prompt(prompt_path: Path) -> str:
    try:
        prompt_text = prompt_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return STAGE2_SYSTEM_PROMPT
    except OSError:
        return STAGE2_SYSTEM_PROMPT
    return prompt_text or STAGE2_SYSTEM_PROMPT


def resolve_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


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


def get_runtime_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def cuda_snapshot() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    device = get_runtime_device()
    total_gib = torch.cuda.get_device_properties(device).total_memory / 1024**3
    return {
        "device": torch.cuda.get_device_name(device),
        "allocated_gib": round(torch.cuda.memory_allocated(device) / 1024**3, 3),
        "reserved_gib": round(torch.cuda.memory_reserved(device) / 1024**3, 3),
        "max_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
        "max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 3),
        "total_gib": round(total_gib, 3),
    }


def prepare_cuda_for_stage() -> None:
    if torch.cuda.is_available():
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


def load_stage1_model(
    model_dir: Path,
    adapter_dir: Path | None,
    load_mode: str,
) -> tuple[Qwen2_5_VLForConditionalGeneration, AutoProcessor, torch.dtype, dict[str, Any]]:
    compute_dtype = resolve_dtype()
    quant_config = build_quant_config(load_mode, compute_dtype)
    kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": str(model_dir),
        "local_files_only": True,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    else:
        kwargs["torch_dtype"] = compute_dtype

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(**kwargs).eval()
    adapter_loaded = False
    if adapter_dir and adapter_dir.exists():
        base_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        base_model.eval()
        adapter_loaded = True
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    return base_model, processor, compute_dtype, {"adapter_loaded": adapter_loaded}


def run_stage1(
    model: Qwen2_5_VLForConditionalGeneration,
    processor: AutoProcessor,
    image_path: Path,
    clinical_context: str,
    max_new_tokens: int,
) -> str:
    image = Image.open(image_path).convert("RGB")
    user_prompt = STAGE1_USER_PROMPT
    if clinical_context.strip():
        user_prompt += f"\nClinical context: {clinical_context.strip()}"
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": STAGE1_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def extract_answer_block(text: str) -> str:
    for tag in ("answer", "Answer"):
        match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.S)
        if match:
            return match.group(1).strip()
    return text.strip()


def extract_stage1_fields(text: str) -> dict[str, str]:
    answer = extract_answer_block(text)
    fields = {"findings": "", "impression": "", "limitations": ""}
    patterns = {
        "findings": r"Findings\s*:\s*(.*?)(?=\n[A-Z][A-Za-z ]+\s*:|\Z)",
        "impression": r"Impression\s*:\s*(.*?)(?=\n[A-Z][A-Za-z ]+\s*:|\Z)",
        "limitations": r"Limitations\s*:\s*(.*?)(?=\n[A-Z][A-Za-z ]+\s*:|\Z)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, answer, flags=re.S)
        if match:
            fields[key] = re.sub(r"\s+", " ", match.group(1)).strip()
    if not any(fields.values()):
        fields["findings"] = re.sub(r"\s+", " ", answer).strip()
    return fields


def load_stage2_text_model(
    candidate_paths: list[Path],
    load_mode: str,
) -> tuple[Any, Any, torch.dtype, Path, list[dict[str, str]]]:
    compute_dtype = resolve_dtype()
    quant_config = build_quant_config(load_mode, compute_dtype)
    load_errors: list[dict[str, str]] = []

    for candidate in candidate_paths:
        if not candidate.exists():
            load_errors.append({"path": str(candidate), "error": "path_not_found"})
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
            if torch.cuda.is_available():
                kwargs["device_map"] = {"": 0}
            if quant_config is not None:
                kwargs["quantization_config"] = quant_config
            else:
                kwargs["torch_dtype"] = compute_dtype
            model = AutoModelForCausalLM.from_pretrained(**kwargs).eval()
            return model, tokenizer, compute_dtype, candidate, load_errors
        except Exception as exc:
            load_errors.append({"path": str(candidate), "error": f"{type(exc).__name__}: {exc}"})
    raise RuntimeError(f"无法加载任何第二阶段文本模型: {json.dumps(load_errors, ensure_ascii=False)}")


def build_stage2_prompt(
    stage2_system_prompt: str,
    stage1_fields: dict[str, str],
    raw_stage1_answer: str,
    clinical_context: str,
) -> list[dict[str, str]]:
    structured_summary = (
        "请将以下上游胸片结果整理为正式中文胸片结构化报告。\n"
        "改写要求：\n"
        "- 先忠实翻译，再做医学书面化整理。\n"
        "- 相同事实不要重复堆叠。\n"
        "- 未提及的疾病、部位、程度、趋势不要补写。\n"
        "- 建议仅允许写保守建议，如结合临床、必要时复查、建议医师复核。\n\n"
        "上游胸片模型输出（仅可改写，不可新增事实）:\n"
        f"- Findings: {stage1_fields.get('findings') or '未明确给出'}\n"
        f"- Impression: {stage1_fields.get('impression') or '未明确给出'}\n"
        f"- Limitations: {stage1_fields.get('limitations') or '未明确给出'}\n"
    )
    if clinical_context.strip():
        structured_summary += f"- 临床信息: {clinical_context.strip()}\n"
    structured_summary += (
        "\n原始上游文本如下，若结构化摘要不完整，可参考原文，但仍然不得新增事实：\n"
        f"{raw_stage1_answer.strip()}"
    )
    return [
        {"role": "system", "content": stage2_system_prompt},
        {"role": "user", "content": structured_summary},
    ]


def run_stage2(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + STAGE2_ASSISTANT_PREFIX
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generation_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_kwargs)
    trimmed = output_ids[:, inputs.input_ids.shape[1] :]
    decoded = tokenizer.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    return (STAGE2_ASSISTANT_PREFIX + decoded).strip()


def _normalize_stage2_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"(?is)<think>.*?</think>", "", text)
    text = re.sub(r"(?i)</?think>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _score_stage2_report(text: str) -> tuple[int, int, int, int]:
    header_score = 1 if text.lstrip().startswith("# ") else 0
    section_count = len(re.findall(r"(?m)^##\s+", text))
    bullet_count = len(re.findall(r"(?m)^-\s+", text))
    return (header_score, section_count, bullet_count, len(text))


def extract_markdown_report(text: str) -> str:
    cleaned = _normalize_stage2_text(text)
    report_header = STAGE2_ASSISTANT_PREFIX.splitlines()[0].strip()
    if report_header:
        positions = [match.start() for match in re.finditer(re.escape(report_header), cleaned)]
        if positions:
            positions.append(len(cleaned))
            candidates = []
            for start, end in zip(positions, positions[1:]):
                candidate = cleaned[start:end].strip()
                if candidate:
                    candidates.append(candidate)
            if candidates:
                return _normalize_stage2_text(max(candidates, key=_score_stage2_report))

    markers = [
        "# 胸部X线结构化报告",
        "# 胸部X线报告",
        "## 检查信息",
        "## 影像所见",
        "影像所见",
    ]
    for marker in markers:
        idx = cleaned.find(marker)
        if idx != -1:
            return _normalize_stage2_text(cleaned[idx:])
    match = re.search(r"```markdown\s*(.*?)```", cleaned, flags=re.S)
    if match:
        return _normalize_stage2_text(match.group(1))
    return cleaned


def looks_like_valid_report(text: str) -> bool:
    normalized = _normalize_stage2_text(text)
    report_header = STAGE2_ASSISTANT_PREFIX.splitlines()[0].strip()
    required_markers = ["# 胸部X线结构化报告", "## 影像所见", "## 印象", "## 局限性", "## 建议"]
    if any(marker not in normalized for marker in required_markers):
        return False
    if report_header and normalized.count(report_header) > 1:
        return False
    if "Thinking Process" in normalized:
        return False
    if "<think>" in normalized.lower() or "</think>" in normalized.lower():
        return False
    if "????" in normalized:
        return False
    return True


def translate_findings_to_chinese(findings_text: str) -> list[str]:
    if not findings_text.strip():
        return ["上游模型未提供可直接落表的明确影像所见。"]

    translation_map = {
        "atelectasis": "肺不张相关表现",
        "lung opacity": "肺部阴影",
        "opacity": "密度增高影",
        "effusion": "胸腔积液",
        "pleural effusion": "胸腔积液",
        "pneumothorax": "气胸",
        "cardiomegaly": "心影增大",
    }
    parts = [part.strip(" .;") for part in re.split(r"[,;/]\s*", findings_text) if part.strip()]
    translated: list[str] = []
    for part in parts:
        normalized = part.lower()
        mapped = None
        for key, value in translation_map.items():
            if key in normalized:
                mapped = value
                break
        translated.append(mapped or part)
    if not translated:
        translated.append("上游模型未提供可直接落表的明确影像所见。")
    return translated


def build_fallback_report(stage1_fields: dict[str, str], clinical_context: str) -> str:
    findings_items = translate_findings_to_chinese(stage1_fields.get("findings", ""))
    findings_lines = "\n".join(f"- {item}" for item in findings_items)

    impression_lines = []
    if stage1_fields.get("impression", "").strip():
        impression_lines.append(f"- {stage1_fields['impression'].strip()}")
    elif stage1_fields.get("findings", "").strip():
        impression_lines.append(f"- 上游模型提示：{stage1_fields['findings'].strip()}。")
        impression_lines.append("- 由于未提供更完整部位、范围和确定性描述，最终印象需结合原始影像复核。")
    else:
        impression_lines.append("- 上游模型未提供足够明确的印象信息。")

    limitation_lines = []
    if clinical_context.strip():
        limitation_lines.append("- 当前报告仅整合单张图像与有限临床上下文，不能替代专业影像阅片。")
    else:
        limitation_lines.append("- 当前报告仅基于单张图像与上游模型摘要整理，未结合完整临床信息。")
    if stage1_fields.get("limitations", "").strip():
        limitation_lines.append(f"- 上游模型提示的局限性：{stage1_fields['limitations'].strip()}")
    else:
        limitation_lines.append("- 上游摘要未明确给出图像质量或标注框影响范围，需结合原图再次确认。")

    recommendation_lines = [
        "- 建议结合临床症状、体征及既往检查结果综合判断。",
        "- 如临床症状持续或加重，可结合需要复查胸片或进一步行胸部CT。",
        "- 最终结论建议由影像科医师结合原始影像复核。",
    ]

    return (
        "# 胸部X线结构化报告\n"
        "## 检查信息\n"
        "- 检查类型：胸部X线正位片\n"
        "- 患者信息：未提供\n\n"
        "## 影像所见\n"
        f"{findings_lines}\n\n"
        "## 印象\n"
        f"{chr(10).join(impression_lines)}\n\n"
        "## 局限性\n"
        f"{chr(10).join(limitation_lines)}\n\n"
        "## 建议\n"
        f"{chr(10).join(recommendation_lines)}"
    )


def save_outputs(
    output_root: Path,
    image_path: Path,
    stage1_raw: str,
    stage1_fields: dict[str, str],
    stage2_raw: str,
    stage2_report: str,
    metadata: dict[str, Any],
) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"two_stage_medical_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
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
    Path(paths["final_report"]).write_text(stage2_report + "\n", encoding="utf-8")
    metadata["image_path"] = str(image_path)
    Path(paths["metadata"]).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


def main() -> None:
    ensure_utf8_stdio()
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_index)

    image_path = Path(args.image_path)
    stage2_prompt_file = Path(args.stage2_prompt_file)
    stage2_system_prompt = load_stage2_prompt(stage2_prompt_file)
    if not image_path.exists():
        raise FileNotFoundError(f"图像不存在: {image_path}")
    Image.open(image_path).verify()

    stage1_model_dir = Path(args.stage1_model)
    stage1_adapter_dir = None if args.disable_stage1_adapter else Path(args.stage1_adapter)
    stage2_candidates = parse_candidate_paths(args.text_model_candidates)

    run_meta: dict[str, Any] = {
        "device_index": args.device_index,
        "max_vram_gib_target": args.max_vram_gib,
        "stage1_model": str(stage1_model_dir),
        "stage1_adapter": str(stage1_adapter_dir) if stage1_adapter_dir else None,
        "stage2_prompt_file": str(stage2_prompt_file),
        "stage1_load_mode": args.stage1_load_mode,
        "stage2_load_mode": args.stage2_load_mode,
        "stage2_candidates": [str(p) for p in stage2_candidates],
        "clinical_context": args.clinical_context,
    }

    # Stage 1
    prepare_cuda_for_stage()
    t0 = time.perf_counter()
    stage1_model, stage1_processor, stage1_dtype, stage1_info = load_stage1_model(
        stage1_model_dir,
        stage1_adapter_dir,
        args.stage1_load_mode,
    )
    stage1_load_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    stage1_raw = run_stage1(
        stage1_model,
        stage1_processor,
        image_path,
        args.clinical_context,
        args.stage1_max_new_tokens,
    )
    stage1_generate_s = time.perf_counter() - t1
    stage1_fields = extract_stage1_fields(stage1_raw)
    stage1_cuda = cuda_snapshot()
    cleanup_cuda_objects(stage1_model, stage1_processor)

    # Stage 2
    prepare_cuda_for_stage()
    t2 = time.perf_counter()
    stage2_model, stage2_tokenizer, stage2_dtype, stage2_model_path, stage2_load_errors = load_stage2_text_model(
        stage2_candidates,
        args.stage2_load_mode,
    )
    stage2_load_s = time.perf_counter() - t2

    stage2_messages = build_stage2_prompt(
        stage2_system_prompt,
        stage1_fields,
        extract_answer_block(stage1_raw),
        args.clinical_context,
    )
    t3 = time.perf_counter()
    stage2_raw = run_stage2(
        stage2_model,
        stage2_tokenizer,
        stage2_messages,
        args.stage2_max_new_tokens,
        args.temperature,
        args.top_p,
    )
    stage2_generate_s = time.perf_counter() - t3
    stage2_report = extract_markdown_report(stage2_raw)
    if not looks_like_valid_report(stage2_report):
        stage2_report = build_fallback_report(stage1_fields, args.clinical_context)
    stage2_cuda = cuda_snapshot()
    cleanup_cuda_objects(stage2_model, stage2_tokenizer)

    overall_peak = max(
        float(stage1_cuda.get("max_reserved_gib", 0.0)),
        float(stage2_cuda.get("max_reserved_gib", 0.0)),
    )

    run_meta.update(
        {
            "stage1": {
                "dtype": str(stage1_dtype),
                "adapter_loaded": stage1_info["adapter_loaded"],
                "timings_seconds": {
                    "load": round(stage1_load_s, 3),
                    "generate": round(stage1_generate_s, 3),
                },
                "cuda": stage1_cuda,
            },
            "stage2": {
                "selected_model": str(stage2_model_path),
                "dtype": str(stage2_dtype),
                "load_errors": stage2_load_errors,
                "timings_seconds": {
                    "load": round(stage2_load_s, 3),
                    "generate": round(stage2_generate_s, 3),
                },
                "cuda": stage2_cuda,
            },
            "overall_peak_reserved_gib": round(overall_peak, 3),
            "within_vram_budget": overall_peak <= args.max_vram_gib,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
    )

    output_paths = save_outputs(
        output_root=Path(args.output_root),
        image_path=image_path,
        stage1_raw=stage1_raw,
        stage1_fields=stage1_fields,
        stage2_raw=stage2_raw,
        stage2_report=stage2_report,
        metadata=run_meta,
    )

    print(json.dumps({"stage": "stage1_cuda", "value": stage1_cuda}, ensure_ascii=False))
    print(json.dumps({"stage": "stage2_selected_model", "value": str(stage2_model_path)}, ensure_ascii=False))
    print(json.dumps({"stage": "stage2_cuda", "value": stage2_cuda}, ensure_ascii=False))
    print(json.dumps({"stage": "overall_peak_reserved_gib", "value": round(overall_peak, 3)}, ensure_ascii=False))
    print(json.dumps({"stage": "within_vram_budget", "value": overall_peak <= args.max_vram_gib}, ensure_ascii=False))
    print(json.dumps({"stage": "output_paths", "value": output_paths}, ensure_ascii=False))
    print("\n===== FINAL REPORT =====\n")
    print(stage2_report)


if __name__ == "__main__":
    main()
