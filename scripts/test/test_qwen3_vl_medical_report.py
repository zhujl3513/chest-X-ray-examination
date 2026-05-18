#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GPU1-only Qwen3-VL medical report generation test.

This script does not modify the original model directory. If the checkpoint uses
`.safetensors.xltd` shards, it creates a lightweight proxy directory inside the
project, copies only small config/tokenizer files, and hard-links the original
weight shards so `transformers` can load them safely.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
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
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE_PATH = Path(r"C:\Users\46523\Desktop\6.png")
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "肺炎诊断提示词.md"
DEFAULT_PROXY_ROOT = PROJECT_ROOT / "models" / "qwen3_vl_proxies"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "vlm_reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-VL medical report generation test")
    parser.add_argument("--model-dir", default="", help="Model directory. Default auto-discovers the local Qwen3-VL-4B-Thinking checkpoint.")
    parser.add_argument("--image-path", default=str(DEFAULT_IMAGE_PATH))
    parser.add_argument("--prompt-path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--proxy-root", default=str(DEFAULT_PROXY_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--load-mode", choices=["bf16", "8bit", "4bit"], default="bf16")
    parser.add_argument("--thinking-mode", choices=["enabled", "disabled"], default="enabled")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repetition-penalty", type=float, default=1.02)
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument(
        "--append-instruction",
        default="补充约束：必须严格基于图像可见信息与已提供文本作答。缺失信息写“未提供”，不要自行补造患者资料、病灶坐标、置信度或检查结论。",
        help="Extra instruction appended after the prompt file.",
    )
    return parser.parse_args()


def ensure_utf8_stdio() -> None:
    if sys.platform.startswith("win"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass


def resolve_model_dir(model_dir_arg: str) -> Path:
    if model_dir_arg:
        candidate = Path(model_dir_arg)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"指定模型目录不存在: {candidate}")

    preferred = Path(r"E:\千问3-VL-4B-Thinking")
    if preferred.exists():
        return preferred

    root = Path("E:/")
    candidates = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        if "VL-4B-Thinking" not in path.name or "GGUF" in path.name:
            continue
        if (path / "config.json").exists() and (path / "model.safetensors.index.json").exists():
            candidates.append(path)
    if candidates:
        return candidates[0]
    raise FileNotFoundError("未找到本地 Qwen3-VL-4B-Thinking 模型目录。")


def read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    return path.read_text(encoding="utf-8")


def choose_compute_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def build_quantization_config(load_mode: str, compute_dtype: torch.dtype) -> BitsAndBytesConfig | None:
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


def is_small_file(path: Path) -> bool:
    return not (path.name.endswith(".xltd") or path.name.endswith(".xltd.cfg"))


def hardlink_or_verify(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError as exc:
        raise OSError(f"无法为权重创建硬链接: {src} -> {dst}: {exc}") from exc


def ensure_proxy_dir(model_dir: Path, proxy_root: Path) -> Path:
    proxy_dir = proxy_root / f"{model_dir.name}_xltd_proxy"
    proxy_dir.mkdir(parents=True, exist_ok=True)

    for item in model_dir.iterdir():
        if item.is_file() and is_small_file(item):
            target = proxy_dir / item.name
            if not target.exists():
                shutil.copy2(item, target)

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        return model_dir

    with index_path.open("r", encoding="utf-8") as f:
        index_data = json.load(f)

    updated_map: dict[str, str] = {}
    unique_targets = set(index_data.get("weight_map", {}).values())
    for shard_name in unique_targets:
        original_plain = model_dir / shard_name
        original_xltd = model_dir / f"{shard_name}.xltd"
        if original_plain.exists():
            target_name = shard_name
            hardlink_or_verify(original_plain, proxy_dir / target_name)
        elif original_xltd.exists():
            # Keep the proxy filename as ".safetensors" so transformers routes it
            # through the safetensors loader instead of torch.load.
            target_name = shard_name
            hardlink_or_verify(original_xltd, proxy_dir / target_name)
            cfg_src = model_dir / f"{shard_name}.xltd.cfg"
            cfg_dst = proxy_dir / f"{shard_name}.xltd.cfg"
            if cfg_src.exists() and not cfg_dst.exists():
                shutil.copy2(cfg_src, cfg_dst)
        else:
            raise FileNotFoundError(f"未找到权重分片: {shard_name} 或 {shard_name}.xltd")

        for weight_name, mapped_name in index_data["weight_map"].items():
            if mapped_name == shard_name:
                updated_map[weight_name] = target_name

    proxy_index = dict(index_data)
    proxy_index["weight_map"] = updated_map
    with (proxy_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
        json.dump(proxy_index, f, ensure_ascii=False, indent=2)

    manifest = {
        "source_model_dir": str(model_dir),
        "proxy_created_at": datetime.now().isoformat(timespec="seconds"),
        "note": "Small files are copied; weight shards are hard-linked. Original model files are untouched.",
    }
    with (proxy_dir / "proxy_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return proxy_dir


def detect_load_dir(model_dir: Path, proxy_root: Path) -> Path:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        return model_dir
    with index_path.open("r", encoding="utf-8") as f:
        index_data = json.load(f)
    missing_files = [name for name in set(index_data.get("weight_map", {}).values()) if not (model_dir / name).exists()]
    if not missing_files:
        return model_dir
    return ensure_proxy_dir(model_dir, proxy_root)


def get_runtime_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def current_cuda_stats() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    device = torch.device("cuda:0")
    total_gib = torch.cuda.get_device_properties(device).total_memory / 1024**3
    return {
        "device": torch.cuda.get_device_name(device),
        "allocated_gib": round(torch.cuda.memory_allocated(device) / 1024**3, 3),
        "reserved_gib": round(torch.cuda.memory_reserved(device) / 1024**3, 3),
        "max_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
        "max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 3),
        "total_gib": round(total_gib, 3),
    }


def load_model_and_processor(load_dir: Path, load_mode: str) -> tuple[Qwen3VLForConditionalGeneration, AutoProcessor, torch.dtype]:
    compute_dtype = choose_compute_dtype()
    quant_config = build_quantization_config(load_mode, compute_dtype)
    common_kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": str(load_dir),
        "local_files_only": True,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    if torch.cuda.is_available():
        common_kwargs["device_map"] = {"": 0}

    if quant_config is not None:
        common_kwargs["quantization_config"] = quant_config
    else:
        common_kwargs["torch_dtype"] = compute_dtype

    model = Qwen3VLForConditionalGeneration.from_pretrained(**common_kwargs)
    model.eval()
    processor = AutoProcessor.from_pretrained(str(load_dir), trust_remote_code=True, local_files_only=True)
    return model, processor, compute_dtype


def build_prompt(prompt_path: Path, append_instruction: str) -> str:
    prompt_text = read_text(prompt_path).strip()
    extra = append_instruction.strip()
    if extra:
        prompt_text = f"{prompt_text}\n\n{extra}"
    return prompt_text


def build_messages(image_path: Path, prompt_text: str, thinking_mode: str) -> list[dict[str, Any]]:
    if thinking_mode == "enabled":
        user_text = (
            "请基于这张胸部X线图像完成医学报告生成。"
            "可以先进行必要推理，但请把推理控制在简洁、与图像直接相关的范围内，"
            "并且必须在推理结束后给出最终中文 Markdown 医学报告。"
            "如果患者基本信息缺失，请明确写“未提供”。"
            "如果图像中存在蓝色框或黑色块，请将其视为关注区域标记，不要当作解剖结构或病灶名称。"
            "禁止编造患者信息、病灶坐标、检测置信度、检测框数量或不存在的临床结论。"
        )
    else:
        user_text = (
            "请基于这张胸部X线图像，严格按照系统要求直接输出最终中文 Markdown 医学报告。"
            "如果患者基本信息缺失，请明确写“未提供”。"
            "如果图像中存在蓝色框或黑色块，请将其视为关注区域标记，不要当作解剖结构或病灶名称。"
            "不要复述任务，不要解释你将如何完成，不要输出思维链、<think>标签或过程说明。"
            "禁止编造患者信息、病灶坐标、检测置信度、检测框数量或不存在的临床结论。"
        )
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": prompt_text}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": user_text},
            ],
        }
    ]


def run_generation(
    model: Qwen3VLForConditionalGeneration,
    processor: AutoProcessor,
    image_path: Path,
    prompt_text: str,
    args: argparse.Namespace,
) -> str:
    device = get_runtime_device()
    messages = build_messages(image_path, prompt_text, args.thinking_mode)
    chat_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    forced_think_prefix = "<|im_start|>assistant\n<think>\n"
    if args.thinking_mode == "disabled" and chat_text.endswith(forced_think_prefix):
        chat_text = chat_text[: -len(forced_think_prefix)] + "<|im_start|>assistant\n</think>\n\n"

    image = Image.open(image_path).convert("RGB")
    inputs = processor(
        text=[chat_text],
        images=[image],
        return_tensors="pt",
    )
    inputs = inputs.to(device)

    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": not args.no_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
    }
    if args.no_sample:
        generation_kwargs.pop("temperature", None)
        generation_kwargs.pop("top_p", None)
        generation_kwargs.pop("top_k", None)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generation_kwargs)

    trimmed_ids = [
        output_ids[len(input_ids) :] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return output_text.strip()


def split_generation_output(text: str) -> dict[str, Any]:
    raw = text.strip()
    reasoning = ""
    answer = raw
    has_think = False

    match = re.search(r"<think>\s*(.*?)\s*</think>\s*(.*)", raw, flags=re.S)
    if match:
        has_think = True
        reasoning = match.group(1).strip()
        answer = match.group(2).strip()
    elif raw.startswith("<think>"):
        has_think = True
        reasoning = raw[len("<think>") :].strip()
        answer = ""

    return {
        "raw": raw,
        "has_think": has_think,
        "reasoning": reasoning,
        "answer": answer,
        "has_final_answer": bool(answer),
    }


def save_outputs(
    output_root: Path,
    generation: dict[str, Any],
    image_path: Path,
    prompt_path: Path,
    load_dir: Path,
    source_model_dir: Path,
    load_mode: str,
    thinking_mode: str,
    compute_dtype: torch.dtype,
    timings: dict[str, float],
) -> tuple[Path, Path, Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"qwen3_vl_medical_report_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    report_path = run_dir / "generated_report.md"
    raw_path = run_dir / "raw_generation.md"
    answer_path = run_dir / "final_answer.md"
    reasoning_path = run_dir / "reasoning_trace.txt"
    meta_path = run_dir / "run_metadata.json"

    raw_path.write_text(generation["raw"] + "\n", encoding="utf-8")
    reasoning_path.write_text((generation["reasoning"] or "") + "\n", encoding="utf-8")
    answer_text = generation["answer"] if generation["has_final_answer"] else generation["raw"]
    answer_path.write_text(answer_text + "\n", encoding="utf-8")
    report_path.write_text(answer_text + "\n", encoding="utf-8")

    metadata = {
        "image_path": str(image_path),
        "prompt_path": str(prompt_path),
        "source_model_dir": str(source_model_dir),
        "load_dir": str(load_dir),
        "load_mode": load_mode,
        "thinking_mode": thinking_mode,
        "compute_dtype": str(compute_dtype),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "timings_seconds": timings,
        "generation_summary": {
            "has_think": generation["has_think"],
            "has_final_answer": generation["has_final_answer"],
            "raw_chars": len(generation["raw"]),
            "reasoning_chars": len(generation["reasoning"]),
            "answer_chars": len(generation["answer"]),
        },
        "cuda_stats": current_cuda_stats(),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path, raw_path, answer_path, meta_path


def main() -> None:
    ensure_utf8_stdio()
    args = parse_args()

    image_path = Path(args.image_path)
    prompt_path = Path(args.prompt_path)
    proxy_root = Path(args.proxy_root)
    output_root = Path(args.output_root)

    if not image_path.exists():
        raise FileNotFoundError(f"图像不存在: {image_path}")
    Image.open(image_path).verify()

    model_dir = resolve_model_dir(args.model_dir)
    load_dir = detect_load_dir(model_dir, proxy_root)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    model, processor, compute_dtype = load_model_and_processor(load_dir, args.load_mode)
    load_seconds = time.perf_counter() - start_time

    prompt_text = build_prompt(prompt_path, args.append_instruction)

    generate_start = time.perf_counter()
    output_text = run_generation(model, processor, image_path, prompt_text, args)
    generate_seconds = time.perf_counter() - generate_start
    generation = split_generation_output(output_text)

    report_path, raw_path, answer_path, meta_path = save_outputs(
        output_root=output_root,
        generation=generation,
        image_path=image_path,
        prompt_path=prompt_path,
        load_dir=load_dir,
        source_model_dir=model_dir,
        load_mode=args.load_mode,
        thinking_mode=args.thinking_mode,
        compute_dtype=compute_dtype,
        timings={
            "load": round(load_seconds, 3),
            "generate": round(generate_seconds, 3),
            "total": round(load_seconds + generate_seconds, 3),
        },
    )

    print(json.dumps({"stage": "model_dir", "value": str(model_dir)}, ensure_ascii=False))
    print(json.dumps({"stage": "load_dir", "value": str(load_dir)}, ensure_ascii=False))
    print(json.dumps({"stage": "load_mode", "value": args.load_mode}, ensure_ascii=False))
    print(json.dumps({"stage": "thinking_mode", "value": args.thinking_mode}, ensure_ascii=False))
    print(json.dumps({"stage": "cuda_stats", "value": current_cuda_stats()}, ensure_ascii=False))
    print(json.dumps({"stage": "report_path", "value": str(report_path)}, ensure_ascii=False))
    print(json.dumps({"stage": "raw_path", "value": str(raw_path)}, ensure_ascii=False))
    print(json.dumps({"stage": "answer_path", "value": str(answer_path)}, ensure_ascii=False))
    print(json.dumps({"stage": "meta_path", "value": str(meta_path)}, ensure_ascii=False))
    print(json.dumps({"stage": "generation_summary", "value": generation}, ensure_ascii=False))
    print("\n===== GENERATED REPORT =====\n")
    print(generation["answer"] if generation["has_final_answer"] else generation["raw"])

    del model
    del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
