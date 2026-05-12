import argparse
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NV-Reason-CXR-3B 多模态 LoRA 微调脚本")
    parser.add_argument("--model-id", default=r"E:\NV-Reason-CXR-3B")
    parser.add_argument("--data-path", default=r"E:\biyesheji\knowledge\nv_reason_cxr_lora_dataset.jsonl")
    parser.add_argument("--output-dir", default=r"E:\biyesheji\knowledge\nv_reason_cxr_3b_lora_output")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--logging-steps", type=int, default=2)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,qkv,proj")
    parser.add_argument("--gpu-memory-limit-gib", type=int, default=20)
    parser.add_argument("--cpu-offload-gib", type=int, default=48)
    parser.add_argument("--resume-mode", choices=["latest", "none"], default="latest")
    parser.add_argument("--disable-4bit", action="store_true")
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--bootstrap-nlmcxr-root", default=r"Z:\datasets\NLMCXR")
    parser.add_argument("--bootstrap-limit", type=int, default=400)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--bootstrap-only", action="store_true")
    return parser.parse_args()


def build_user_message(instruction: str, input_text: str, symptoms_text: str) -> str:
    segments = [instruction.strip()]
    if input_text.strip():
        segments.append(f"补充信息：\n{input_text.strip()}")
    if symptoms_text.strip():
        segments.append(f"患者症状：\n{symptoms_text.strip()}")
    return "\n\n".join(segment for segment in segments if segment.strip())


def resolve_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def build_quantization_config(args: argparse.Namespace, compute_dtype: torch.dtype) -> BitsAndBytesConfig | None:
    if not torch.cuda.is_available() or args.disable_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def resolve_resume_checkpoint(output_dir: Path, resume_mode: str) -> str | None:
    if resume_mode == "none" or not output_dir.exists():
        return None
    return get_last_checkpoint(str(output_dir))


def normalize_text(text: str) -> str:
    return "\n".join(line.strip() for line in str(text).replace("\x00", " ").splitlines() if line.strip()).strip()


def get_report_section(xml_root: ET.Element, label: str) -> str:
    for element in xml_root.findall(".//AbstractText"):
        if str(element.attrib.get("Label", "")).strip().upper() == label.upper():
            return normalize_text(element.text or "")
    return ""


def score_pneumonia_case(mesh_terms: list[str], findings: str, impression: str) -> int:
    normalized_terms = [term.lower() for term in mesh_terms if term.strip()]
    mesh_text = " ".join(normalized_terms)
    report_text = " ".join([findings, impression]).lower()
    negative_phrases = [
        "normal chest",
        "no acute cardiopulmonary",
        "no acute cardiopulmonary abnormality",
        "no acute cardiopulmonary findings",
        "no acute cardiopulmonary process",
        "negative for acute abnormality",
        "no acute radiographic cardiopulmonary process",
        "without demonstration of an acute intrathoracic abnormality",
        "no focal consolidation",
        "no focal area of consolidation",
        "no focal airspace consolidation",
        "no focal pulmonary opacity",
        "no focal airspace opacities to suggest pneumonia",
        "no definite airspace consolidation",
        "no definite acute findings",
        "no visible active cardiopulmonary disease",
        "no pneumonia",
        "no focal infiltrate",
        "no infiltrates",
        "no acute disease",
        "without acute disease",
        "grossly clear lungs",
        "lungs are grossly clear",
        "no lobar consolidation",
        "no acute intrathoracic abnormality",
        "lungs are clear",
        "negative.",
    ]
    strong_mesh_keywords = [
        "pneumonia",
        "consolidation",
        "infiltrate",
        "airspace",
        "ground glass",
        "infection",
    ]
    if mesh_text.strip() == "normal":
        return 0
    weighted_patterns = [
        (7, [r"\bpneumonia\b", r"\binfect(?:ion|ious)\b"]),
        (6, [r"\bconsolidat(?:ion|ive)\b"]),
        (5, [r"\binfiltrat(?:e|es|ion)\b", r"\binterstitial infiltrates?\b"]),
        (4, [r"\bground glass\b", r"\bairspace opacit(?:y|ies)\b", r"\bairspace disease\b"]),
        (3, [r"\bmultifocal opacit(?:y|ies)\b", r"\bpatchy opacit(?:y|ies)\b", r"\bbibasilar opacit(?:y|ies)\b"]),
        (2, [r"\bfocal opacit(?:y|ies)\b"]),
    ]
    negative_patterns = [
        r"\bno (?:focal |lobar |definite )?(?:airspace |alveolar )?(?:consolidation|infiltrate|infiltrates|pneumonia|opacity|opacities)\b",
        r"\bwithout acute disease\b",
        r"\bno acute findings\b",
        r"\bgrossly clear lungs\b",
        r"\blungs are grossly clear\b",
        r"\bnormal x-[x]{4} of chest\b",
        r"\bno acute intrathoracic abnormality\b",
    ]
    mesh_negative_tokens = [
        "normal",
        "nodule",
        "granuloma",
        "calcified",
        "calcinosis",
        "cicatrix",
        "scar",
        "scarring",
        "emphysema",
    ]
    score = 0
    if any(keyword in mesh_text for keyword in strong_mesh_keywords):
        score += 5
    if any("opacity/lung" in term for term in normalized_terms) and not any(
        any(token in term for token in mesh_negative_tokens) or "round" in term for term in normalized_terms
    ):
        score += 2
    for weight, patterns in weighted_patterns:
        if any(re.search(pattern, report_text) for pattern in patterns):
            score += weight
    if any(phrase in report_text for phrase in negative_phrases):
        score -= 6
    if any(re.search(pattern, report_text) for pattern in negative_patterns):
        score -= 6
    return score


def is_pneumonia_like_case(mesh_terms: list[str], findings: str, impression: str) -> bool:
    return score_pneumonia_case(mesh_terms, findings, impression) >= 4


def build_bootstrap_output(findings: str, impression: str) -> str:
    return (
        "<think>\n"
        "先根据影像描述归纳病灶形态、密度变化、受累肺叶与肺炎相关性，必要时给出鉴别方向。\n"
        f"FINDINGS: {findings or 'Not provided.'}\n"
        f"IMPRESSION: {impression or 'Not provided.'}\n"
        "</think>\n"
        "<answer>\n"
        f"影像所见：{findings or impression or '未提供'}\n"
        f"结论：{impression or findings or '未提供'}\n"
        "建议：结合临床症状、炎症指标与必要时复查胸片/CT 进一步确认。\n"
        "</answer>"
    )


def build_bootstrap_instruction(modality: str) -> str:
    return (
        f"请分析这张{modality}影像，结合给定症状输出肺炎相关推理。"
        "必须关注毛玻璃影、实变影、浸润影、病灶部位、受累范围和肺炎可能性，"
        "并按照 <think> 与 <answer> 两段输出。"
    )


def bootstrap_nlmcxr_dataset(args: argparse.Namespace) -> Path:
    source_root = Path(args.bootstrap_nlmcxr_root)
    reports_root = source_root / "ecgen-radiology"
    images_root = source_root / "NLMCXR_png"
    if not reports_root.exists() or not images_root.exists():
        raise FileNotFoundError(f"未找到 NLMCXR 报告或图像目录: {source_root}")
    output_path = Path(args.data_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for xml_path in sorted(reports_root.glob("*.xml"), key=lambda item: item.name):
        try:
            xml_root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue
        mesh_terms = [
            normalize_text(element.text or "")
            for element in xml_root.findall(".//MeSH//major")
            if normalize_text(element.text or "")
        ]
        findings = get_report_section(xml_root, "FINDINGS")
        impression = get_report_section(xml_root, "IMPRESSION")
        indication = get_report_section(xml_root, "INDICATION")
        bootstrap_score = score_pneumonia_case(mesh_terms, findings, impression)
        if bootstrap_score < 4:
            continue
        for parent_image in xml_root.findall(".//parentImage"):
            image_id = str(parent_image.attrib.get("id", "")).strip()
            if not image_id:
                continue
            image_path = images_root / f"{image_id}.png"
            if not image_path.exists():
                continue
            candidates.append(
                {
                    "image_path": str(image_path),
                    "instruction": build_bootstrap_instruction("胸部 X 光"),
                    "input": (
                        f"影像来源：NLMCXR\n"
                        f"MeSH 标签：{', '.join(mesh_terms) if mesh_terms else '未标注'}\n"
                        f"检查指征：{indication or '未提供'}"
                    ),
                    "symptoms": indication or "咳嗽、发热、气促",
                    "output": build_bootstrap_output(findings, impression),
                    "report_findings": findings,
                    "report_impression": impression,
                    "mesh_terms": mesh_terms,
                    "source_xml": str(xml_path),
                    "bootstrap_score": bootstrap_score,
                }
            )
    if not candidates:
        raise RuntimeError("未从 NLMCXR 中筛选到可用于肺炎微调的样本。")
    rng = random.Random(args.bootstrap_seed)
    rng.shuffle(candidates)
    candidates.sort(key=lambda item: int(item.get("bootstrap_score", 0)), reverse=True)
    selected = candidates[: args.bootstrap_limit]
    with output_path.open("w", encoding="utf-8") as handle:
        for item in selected:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"已构建 NV-Reason-CXR-3B 微调数据: {output_path}")
    print(f"样本数: {len(selected)} / 候选总数: {len(candidates)}")
    return output_path


class MultimodalCollator:
    def __init__(self, processor: object, max_length: int) -> None:
        self.processor = processor
        self.max_length = max_length
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("当前 processor 未暴露 tokenizer，无法构建训练标签。")
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def _build_messages(
        self,
        example: dict[str, Any],
        image: Image.Image,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        user_message = build_user_message(
            str(example.get("instruction", "")),
            str(example.get("input", "")),
            str(example.get("symptoms", "")),
        )
        user_content: list[dict[str, Any]] = [
            {"type": "image", "image": image},
            {"type": "text", "text": user_message},
        ]
        full_user_content = list(user_content)
        full_messages = [
            {"role": "system", "content": "你是严谨的胸部影像助手，输出需专业、克制、结构化。"},
            {"role": "user", "content": full_user_content},
            {"role": "assistant", "content": [{"type": "text", "text": str(example.get("output", "")).strip()}]},
        ]
        prompt_messages = [
            {"role": "system", "content": "你是严谨的胸部影像助手，输出需专业、克制、结构化。"},
            {"role": "user", "content": user_content},
        ]
        return prompt_messages, full_messages

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images: list[Image.Image] = []
        prompt_texts: list[str] = []
        full_texts: list[str] = []
        for feature in features:
            image_path = Path(str(feature.get("image_path", "")))
            if not image_path.exists():
                raise FileNotFoundError(f"训练样本图像不存在: {image_path}")
            image = Image.open(image_path).convert("RGB")
            prompt_messages, full_messages = self._build_messages(feature, image)
            prompt_texts.append(self.processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True))
            full_texts.append(self.processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False))
            images.append(image)

        prompt_batch = self.processor(
            text=prompt_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        full_batch = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = full_batch["input_ids"].clone()
        for index in range(labels.shape[0]):
            prompt_len = int(prompt_batch["attention_mask"][index].sum().item())
            labels[index, :prompt_len] = -100
        labels[full_batch["attention_mask"] == 0] = -100
        labels[labels == self.pad_token_id] = -100
        batch = dict(full_batch)
        batch["labels"] = labels
        return batch


def main() -> None:
    args = parse_args()
    model_id = Path(args.model_id)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data_path)
    if not data_path.exists() or args.bootstrap_only:
        data_path = bootstrap_nlmcxr_dataset(args)
    elif args.bootstrap_limit > 0 and not data_path.exists():
        data_path = bootstrap_nlmcxr_dataset(args)

    if args.bootstrap_only:
        return

    compute_dtype = resolve_dtype()
    quantization_config = build_quantization_config(args, compute_dtype)
    device_map = None
    max_memory = None
    if args.gpu_only:
        if not torch.cuda.is_available():
            raise RuntimeError("已启用 --gpu-only，但当前环境未检测到 CUDA。")
        device_map = {"": 0}
        max_memory = {0: f"{args.gpu_memory_limit_gib}GiB"}
    elif torch.cuda.is_available():
        device_map = "auto"
        max_memory = {0: f"{args.gpu_memory_limit_gib}GiB", "cpu": f"{args.cpu_offload_gib}GiB"}

    print(f"基础模型: {model_id}")
    print(f"训练数据: {data_path}")
    print(f"输出目录: {output_dir}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        print(f"当前空闲显存: {free_bytes / 1024 ** 3:.2f} GiB / 总显存: {total_bytes / 1024 ** 3:.2f} GiB")
    print(f"使用 4bit: {quantization_config is not None}")
    print(f"单进程显存上限: {args.gpu_memory_limit_gib} GiB")
    print(f"纯 GPU 模式: {args.gpu_only}")

    processor = AutoProcessor.from_pretrained(str(model_id), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_id),
        device_map=device_map,
        max_memory=max_memory,
        torch_dtype=compute_dtype,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)

    model.gradient_checkpointing_enable()

    target_modules = [item.strip() for item in args.target_modules.split(",") if item.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=str(data_path), split="train")
    collator = MultimodalCollator(processor=processor, max_length=args.max_length)

    bf16 = compute_dtype == torch.bfloat16 and torch.cuda.is_available()
    fp16 = compute_dtype == torch.float16 and torch.cuda.is_available()
    optim_name = "paged_adamw_8bit" if quantization_config is not None else "adamw_torch"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=bf16,
        fp16=fp16,
        optim=optim_name,
        report_to="none",
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    resume_from_checkpoint = resolve_resume_checkpoint(output_dir, args.resume_mode)
    if resume_from_checkpoint:
        print(f"找到断点，继续训练: {resume_from_checkpoint}")
    else:
        print("未找到可用断点，将从当前配置启动训练。")

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    final_save_path = output_dir / "final"
    trainer.model.save_pretrained(str(final_save_path))
    processor.save_pretrained(str(final_save_path))
    print(f"训练完成，LoRA 已保存到: {final_save_path}")


if __name__ == "__main__":
    main()
