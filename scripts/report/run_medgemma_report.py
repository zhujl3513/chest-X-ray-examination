#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


DEFAULT_MODEL_DIR = Path(r"E:\medgemma-1.5-4b-it")
DEFAULT_IMAGE_PATH = Path(r"C:\Users\46523\Desktop\6.png")
DEFAULT_OUTPUT_ROOT = Path(r"E:\biyesheji\runs\vlm_reports")
DEFAULT_PROMPT_FILE = Path(r"E:\biyesheji\肺炎诊断提示词.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MedGemma for chest X-ray report generation.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--image-path", default=str(DEFAULT_IMAGE_PATH))
    parser.add_argument("--prompt-file", default=str(DEFAULT_PROMPT_FILE))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--load-mode", choices=["bf16", "fp16", "8bit", "4bit"], default="bf16")
    parser.add_argument("--report-language", choices=["zh", "en"], default="zh")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-thought-trace", action="store_true")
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


def load_prompt_constraints(prompt_path: Path) -> str:
    if not prompt_path.exists():
        return ""
    text = prompt_path.read_text(encoding="utf-8", errors="replace")
    distilled: list[str] = []
    if "不允许新增医学事实" in text or "不要自行补写" in text:
        distilled.append("Do not add unsupported findings, diagnoses, laterality, severity, or treatment.")
    if "局限性" in text or "图像质量受限" in text or "遮挡" in text:
        distilled.append("If overlays or image quality limit interpretation, mention this in the limitations section.")
    if "建议" in text and "保守" in text:
        distilled.append("Recommendations must stay conservative and generic.")
    if "Markdown" in text and "结构化报告" in text:
        distilled.append("Return only the final structured report.")
    return " ".join(distilled).strip()


def build_user_prompt(report_language: str, prompt_constraints: str) -> str:
    if report_language == "en":
        extra = ("\n" + prompt_constraints) if prompt_constraints else ""
        return (
            "You are a cautious chest radiograph reporting assistant for research use. "
            "Analyze this frontal chest X-ray directly from the image. "
            "Blue boxes, arrows, labels, and black rectangles are annotation artifacts, not pathology. "
            "Do not ask for more information. Do not invent unsupported diagnoses, laterality, severity, or treatment recommendations. "
            "If the overlays or image quality limit interpretation, say so in the limitations section. "
            "Output only in this exact format:\n"
            "Findings: ...\n"
            "Impression: ...\n"
            "Limitations: ..."
            + extra
        )

    extra = ("\n" + prompt_constraints) if prompt_constraints else ""
    return (
        "You are a cautious chest radiograph reporting assistant for research use. "
        "Analyze this frontal chest X-ray directly from the image itself. "
        "Blue detection boxes, arrows, labels, and black rectangles are annotation artifacts rather than pathology. "
        "Do not ask for upstream findings. Do not invent unsupported diagnoses, severity, laterality, or treatment. "
        "If overlays or image quality limit interpretation, state that clearly in the limitations section. "
        "Keep the report concise and clinically relevant. "
        "Do not enumerate every normal organ or disease category. "
        "Only mention findings directly supported by the image. "
        "Avoid unsupported statements about nodules, fractures, soft tissue lesions, or detailed bone findings unless they are clearly visible. "
        "If there is no obvious acute abnormality, it is acceptable to say the lungs are grossly clear, heart size is not enlarged, and no pleural effusion or pneumothorax is seen.\n\n"
        "请直接输出中文 Markdown 报告，且只输出最终报告，严格使用以下结构：\n"
        "# 胸部X线结构化报告\n"
        "## 检查信息\n"
        "- 检查类型：胸部X线正位片\n"
        "- 患者信息：未提供\n\n"
        "## 影像所见\n"
        "- 用 2 到 4 条要点概括真正有信息量的胸片所见，不要机械罗列过多“未见异常”。\n\n"
        "## 印象\n"
        "- 用 1 到 2 条总结主要结论。\n\n"
        "## 局限性\n"
        "- 用 1 到 2 条说明图像覆盖物、标注框或信息不足造成的影响；若影响很小，可简短说明。\n\n"
        "## 建议\n"
        "- 仅给出保守、通用、不过度承诺的建议；若无需特殊建议，可写“建议结合临床与原始影像综合判断”。\n"
        + extra
    )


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


def main() -> None:
    ensure_utf8_stdio()
    args = parse_args()
    torch.manual_seed(args.seed)

    model_dir = Path(args.model_dir)
    lora_path = Path(args.lora_path) if str(args.lora_path).strip() else None
    image_path = Path(args.image_path)
    prompt_file = Path(args.prompt_file)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if lora_path is not None and not lora_path.exists():
        raise FileNotFoundError(f"LoRA adapter directory not found: {lora_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if torch.cuda.is_available():
        if args.device_index < 0 or args.device_index >= torch.cuda.device_count():
            raise ValueError(f"Invalid CUDA device index {args.device_index}, found {torch.cuda.device_count()} devices.")
        torch.cuda.set_device(args.device_index)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    compute_dtype = resolve_dtype(args.load_mode)
    quant_config = build_quant_config(args.load_mode, compute_dtype)

    load_kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": str(model_dir),
        "local_files_only": True,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config
    else:
        load_kwargs["dtype"] = compute_dtype
    if torch.cuda.is_available():
        load_kwargs["device_map"] = {"": args.device_index}
    else:
        load_kwargs["device_map"] = "cpu"

    prompt_constraints = load_prompt_constraints(prompt_file)
    user_prompt = build_user_prompt(args.report_language, prompt_constraints)

    start_time = time.time()
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(**load_kwargs).eval()
    if lora_path is not None:
        model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False).eval()

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    model_device = next(model.parameters()).device
    inputs = {key: (value.to(model_device) if hasattr(value, "to") else value) for key, value in inputs.items()}
    input_length = int(inputs["input_ids"].shape[-1])

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "use_cache": True,
        "eos_token_id": model.config.eos_token_id,
    }
    if args.temperature > 0:
        generate_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p})
    else:
        generate_kwargs.update({"do_sample": False})
    if not args.allow_thought_trace:
        thought_token_id = processor.tokenizer.convert_tokens_to_ids("<unused94>")
        if isinstance(thought_token_id, int) and thought_token_id >= 0:
            generate_kwargs["bad_words_ids"] = [[thought_token_id]]

    with torch.inference_mode():
        generated = model.generate(**inputs, **generate_kwargs)

    new_tokens = generated[0][input_length:]
    report_text = processor.decode(new_tokens, skip_special_tokens=True).strip()
    elapsed = round(time.time() - start_time, 2)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"medgemma_{args.report_language}_{args.load_mode}_{timestamp}"
    report_file = output_root / f"{stem}.md"
    meta_file = output_root / f"{stem}.json"

    report_file.write_text(report_text + "\n", encoding="utf-8")
    meta = {
        "model_dir": str(model_dir),
        "lora_path": str(lora_path) if lora_path is not None else "",
        "image_path": str(image_path),
        "prompt_file": str(prompt_file),
        "report_language": args.report_language,
        "load_mode": args.load_mode,
        "device_index": args.device_index,
        "device": str(model_device),
        "dtype": str(compute_dtype),
        "elapsed_sec": elapsed,
        "input_tokens": input_length,
        "output_tokens": int(new_tokens.shape[-1]),
        "allow_thought_trace": args.allow_thought_trace,
        "cuda": cuda_snapshot(),
        "report_file": str(report_file),
        "report_text": report_text,
    }
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
