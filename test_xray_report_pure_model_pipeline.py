import sys
import os
import json
import time
import gc
import traceback
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

MODEL_PATHS = {
    "medgemma": r"E:\medgemma-1.5-4b-it",
    "qwen35_4b": r"E:\Qwen3.5-4B",
    "qwen3_vl_thinking": r"E:\千问3-VL-4B-Thinking",
    "qwen3_vl_instruct": r"E:\千问3-VL-4B-Instruct",
}

LORA_PATHS = {
    "medgemma_r1": r"E:\biyesheji\knowledge\medgemma_report_lora_output_gpu1_16g_r1\final",
    "medgemma_expert": r"E:\biyesheji\knowledge\medgemma_report_lora_expert_style_gpu1_18g_resume_r1\final",
}

RF_DETR_CHECKPOINT = r"E:\biyesheji\runs\detect_rf_detr\gpu1_rfdetr_full14_stage2_refine_vf_960_20260510_r1\checkpoint_best_ema.pth"

CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis"
]

CLASS_NAMES_CN = {
    "Aortic enlargement": "主动脉增宽",
    "Atelectasis": "肺不张",
    "Calcification": "钙化",
    "Cardiomegaly": "心脏增大",
    "Consolidation": "实变",
    "ILD": "间质性肺病",
    "Infiltration": "浸润",
    "Lung Opacity": "肺透亮度减低",
    "Nodule/Mass": "结节/肿块",
    "Other lesion": "其他病变",
    "Pleural effusion": "胸腔积液",
    "Pleural thickening": "胸膜增厚",
    "Pneumothorax": "气胸",
    "Pulmonary fibrosis": "肺纤维化"
}

OUTPUT_ROOT = Path(r"C:\Users\46523\Desktop\yolo")


def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_rf_detr_model():
    sys.path.insert(0, str(PROJECT_ROOT))
    from rfdetr.rfdetr_model import RFDETRLarge

    print("[RF-DETR] Loading detection model...")
    t0 = time.time()
    model = RFDETRLarge(
        num_classes=14,
        resolution=960,
        positional_encoding_size=60,
    )
    state = torch.load(RF_DETR_CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(DEVICE)
    model.eval()
    print(f"[RF-DETR] Loaded in {time.time() - t0:.1f}s, VRAM: {torch.cuda.memory_allocated() / 1e9:.2f}GB")
    return model


def run_detection(model, image_path: str, conf_threshold: float = 0.25):
    img = Image.open(image_path).convert("RGB")
    t0 = time.time()
    detections = model.predict(img, conf_threshold=conf_threshold)
    print(f"[RF-DETR] Detection done in {time.time() - t0:.1f}s, found {len(detections)} objects")

    findings_by_class = {}
    for det in detections:
        cls_name = det.get("class_name", "")
        conf = det.get("confidence", 0.0)
        bbox = det.get("bbox", [])
        if cls_name not in findings_by_class:
            findings_by_class[cls_name] = []
        findings_by_class[cls_name].append({"confidence": conf, "bbox": bbox})

    return findings_by_class


def format_detection_text(findings_by_class: dict) -> str:
    if not findings_by_class:
        return "未检测到明显异常征象。"

    lines = []
    sorted_classes = sorted(findings_by_class.items(),
                            key=lambda x: max(d["confidence"] for d in x[1]),
                            reverse=True)
    for cls_name, dets in sorted_classes:
        cn_name = CLASS_NAMES_CN.get(cls_name, cls_name)
        max_conf = max(d["confidence"] for d in dets)
        count = len(dets)
        conf_str = f"{max_conf:.1%}" if max_conf <= 1 else f"{max_conf:.2f}"
        if count > 1:
            lines.append(f"  - {cn_name}（{CLASS_NAMES_CN.get(cls_name, cls_name)}）: {count}处，最高置信度 {conf_str}")
        else:
            lines.append(f"  - {cn_name}（{CLASS_NAMES_CN.get(cls_name, cls_name)}）: 置信度 {conf_str}")

    return "\n".join(lines)


def load_medgemma_vlm():
    from transformers import Gemma3ForConditionalGeneration, AutoProcessor

    print("[MedGemma] Loading VLM...")
    t0 = time.time()
    model = Gemma3ForConditionalGeneration.from_pretrained(
        MODEL_PATHS["medgemma"],
        torch_dtype=DTYPE,
        device_map="auto",
        attn_implementation="eager",
    )
    processor = AutoProcessor.from_pretrained(MODEL_PATHS["medgemma"])
    model.eval()
    print(f"[MedGemma] Loaded in {time.time() - t0:.1f}s, VRAM: {torch.cuda.memory_allocated() / 1e9:.2f}GB")
    return model, processor


def load_medgemma_with_lora():
    from transformers import Gemma3ForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    print("[MedGemma+LoRA] Loading VLM with LoRA adapter...")
    t0 = time.time()
    base_model = Gemma3ForConditionalGeneration.from_pretrained(
        MODEL_PATHS["medgemma"],
        torch_dtype=DTYPE,
        device_map="auto",
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(base_model, LORA_PATHS["medgemma_expert"])
    model = model.merge_and_unload()
    processor = AutoProcessor.from_pretrained(MODEL_PATHS["medgemma"])
    model.eval()
    print(f"[MedGemma+LoRA] Loaded in {time.time() - t0:.1f}s, VRAM: {torch.cuda.memory_allocated() / 1e9:.2f}GB")
    return model, processor


def generate_vlm_findings(model, processor, image_path: str, detection_text: str,
                           use_lora: bool = False) -> str:
    img = Image.open(image_path).convert("RGB")

    if use_lora:
        prompt = (
            "You are a senior radiologist reviewing a chest X-ray.\n"
            "Based on the image, write a detailed radiological findings section in Chinese.\n"
            "Describe what you observe: lung fields, cardiac silhouette, mediastinum, pleura, bones, soft tissues.\n"
            "Be specific about any abnormalities you see. Use professional medical terminology.\n"
            f"For reference, an automated detection system found:\n{detection_text}\n\n"
            "Please write only the findings, no other text:\n"
        )
    else:
        prompt = (
            "You are an expert radiologist. Please examine this chest X-ray carefully "
            "and write a detailed findings report in Chinese.\n"
            "Describe all observations systematically:\n"
            "1. Lung fields and pulmonary vasculature\n"
            "2. Cardiac silhouette and mediastinum\n"
            "3. Pleural spaces and costophrenic angles\n"
            "4. Bones and soft tissues\n"
            "5. Any abnormal findings with location, size, and characteristics\n\n"
            f"For reference, automated detection found:\n{detection_text}\n\n"
            "Write the radiological findings report in Chinese (at least 300 words):\n"
        )

    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt}
        ]}
    ]

    text_input = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        text=text_input,
        images=[img],
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.6,
            top_p=0.92,
            repetition_penalty=1.08,
        )
    gen_time = time.time() - t0

    input_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0, input_len:]
    result = processor.decode(generated_ids, skip_special_tokens=True)

    print(f"[MedGemma] Generated {len(result)} chars in {gen_time:.1f}s")
    return result.strip()


def load_qwen35_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("[Qwen3.5-4B] Loading LLM...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATHS["qwen35_4b"],
        torch_dtype=DTYPE,
        device_map="auto",
        attn_implementation="eager",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATHS["qwen35_4b"], trust_remote_code=True)
    model.eval()
    print(f"[Qwen3.5-4B] Loaded in {time.time() - t0:.1f}s, VRAM: {torch.cuda.memory_allocated() / 1e9:.2f}GB")
    return model, tokenizer


def generate_final_report(model, tokenizer, detection_text: str, vlm_findings: str,
                           patient_info: str = "") -> str:
    system_prompt = (
        "你是一位资深放射科主任医师，拥有30年胸部X线诊断经验。"
        "请根据提供的检测结果和影像分析，生成一份完整的、专业的中文胸部X线影像诊断报告。"
        "报告必须包含以下部分：\n"
        "1. 影像所见（详细描述所有观察到的异常和正常结构）\n"
        "2. 诊断意见（按临床重要性排序，给出明确的诊断结论和建议）\n"
        "使用专业医学术语，语言严谨、客观。"
    )

    user_content = f"请根据以下信息，生成一份完整的胸部X线影像诊断报告：\n\n"
    if patient_info:
        user_content += f"患者信息：{patient_info}\n\n"
    user_content += f"【自动检测系统结果】\n{detection_text}\n\n"
    user_content += f"【医学影像分析模型初步观察】\n{vlm_findings}\n\n"
    user_content += "请生成完整的影像诊断报告："

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1536,
            do_sample=True,
            temperature=0.55,
            top_p=0.90,
            repetition_penalty=1.06,
        )
    gen_time = time.time() - t0

    input_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0, input_len:]
    result = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print(f"[Qwen3.5-4B] Generated {len(result)} chars in {gen_time:.1f}s")
    return result.strip()


def build_report(findings_by_class: dict, detection_text: str,
                  vlm_findings: str, final_report: str) -> dict:
    detected = list(findings_by_class.keys())
    detected_cn = [f"{CLASS_NAMES_CN.get(c, c)}" for c in detected]
    not_detected = [c for c in CLASS_NAMES if c not in detected]

    return {
        "patient_info": "",
        "examination_type": "胸部X线正位片",
        "detection_results": {
            "total_findings": sum(len(v) for v in findings_by_class.values()),
            "detected_classes": detected_cn,
            "not_detected_classes": [CLASS_NAMES_CN.get(c, c) for c in not_detected],
            "detailed": {
                CLASS_NAMES_CN.get(cls, cls): [
                    {"confidence": round(d["confidence"], 4), "bbox": d["bbox"]}
                    for d in dets
                ]
                for cls, dets in findings_by_class.items()
            }
        },
        "vlm_raw_findings": vlm_findings,
        "final_report": final_report,
        "generation_info": {
            "pipeline": "RF-DETR → MedGemma VLM → Qwen3.5-4B LLM",
            "detection_model": "RFDETRLarge 14-class EMA best",
            "vlm_model": "MedGemma-1.5-4B-IT",
            "llm_model": "Qwen3.5-4B",
            "note": "纯本地模型生成，无规则引擎，无API调用"
        }
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="X-ray image path")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_ROOT))
    parser.add_argument("--patient-info", type=str, default="")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--use-lora", action="store_true", help="Use MedGemma+LoRA instead of base")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip VLM stage, use detection-only")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM formatting stage")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: Image not found: {image_path}")
        return 1

    output_dir = Path(args.output_dir) / f"report_{image_path.stem}_{int(time.time())}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  纯本地模型医学影像报告生成系统")
    print("  Pipeline: RF-DETR → MedGemma VLM → Qwen3.5-4B LLM")
    print(f"  Device: {DEVICE}, dtype: {DTYPE}")
    print(f"  Image: {image_path}")
    print(f"  Output: {output_dir}")
    print("=" * 60)

    Image.open(image_path).convert("RGB").save(output_dir / "input_image.jpg")

    # ============ Stage 1: RF-DETR Detection ============
    print("\n[Stage 1/3] RF-DETR Detection")
    detection_model = load_rf_detr_model()
    findings_by_class = run_detection(detection_model, str(image_path), args.conf)
    detection_text = format_detection_text(findings_by_class)
    print(f"Detection text:\n{detection_text}")
    del detection_model
    free_gpu_memory()

    # ============ Stage 2: MedGemma VLM Analysis ============
    vlm_findings = ""
    if not args.skip_vlm:
        print("\n[Stage 2/3] MedGemma VLM Analysis")
        try:
            if args.use_lora:
                vlm_model, vlm_processor = load_medgemma_with_lora()
            else:
                vlm_model, vlm_processor = load_medgemma_vlm()

            vlm_findings = generate_vlm_findings(
                vlm_model, vlm_processor, str(image_path), detection_text, args.use_lora
            )
            print(f"VLM Findings ({len(vlm_findings)} chars):\n{vlm_findings[:300]}...")

            del vlm_model, vlm_processor
            free_gpu_memory()
        except Exception as e:
            print(f"[WARN] MedGemma failed: {e}, continuing with detection-only")
            traceback.print_exc()
            free_gpu_memory()

    # ============ Stage 3: Qwen3.5-4B Report Formatting ============
    final_report = ""
    if not args.skip_llm and (vlm_findings or detection_text):
        print("\n[Stage 3/3] Qwen3.5-4B Report Formatting")
        try:
            llm_model, llm_tokenizer = load_qwen35_llm()
            combined_findings = vlm_findings if vlm_findings else detection_text
            final_report = generate_final_report(
                llm_model, llm_tokenizer, detection_text, combined_findings, args.patient_info
            )
            print(f"Final Report ({len(final_report)} chars):\n{final_report[:400]}...")

            del llm_model, llm_tokenizer
            free_gpu_memory()
        except Exception as e:
            print(f"[WARN] Qwen3.5-4B failed: {e}, using raw output")
            traceback.print_exc()
            free_gpu_memory()

    # ============ Save Results ============
    report_data = build_report(findings_by_class, detection_text, vlm_findings, final_report)

    (output_dir / "report_data.json").write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_txt = f"""\
{'='*60}
                    胸部X线影像诊断报告
                    生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}
                    检查类型：{report_data['examination_type']}
{'='*60}

"""
    if args.patient_info:
        report_txt += f"【患者信息】\n{args.patient_info}\n\n"

    report_txt += f"【检测结果概要】\n"
    report_txt += f"共检测到 {report_data['detection_results']['total_findings']} 个异常征象\n"
    detected_cn = report_data['detection_results']['detected_classes']
    not_detected_cn = report_data['detection_results']['not_detected_classes']
    if detected_cn:
        report_txt += f"检测类别：{'、'.join(detected_cn)}\n"
    if not_detected_cn:
        report_txt += f"未检出类别：{'、'.join(not_detected_cn)}\n"

    report_txt += f"\n【检测详情】\n{detection_text}\n"

    if vlm_findings:
        report_txt += f"\n【VLM影像分析（MedGemma）】\n{vlm_findings}\n"

    if final_report:
        report_txt += f"\n【最终诊断报告】\n{final_report}\n"
    else:
        report_txt += f"\n【说明】\n"
        if args.skip_llm:
            report_txt += "LLM格式化阶段已跳过，以上为原始检测和VLM分析结果。\n"
        else:
            report_txt += "LLM格式化阶段未能完成，以上为检测和VLM分析结果。\n"

    report_txt += f"\n{'='*60}\n"
    report_txt += f"报告生成管线：RF-DETR(14类检测) → MedGemma-1.5-4B-IT(影像分析) → Qwen3.5-4B(报告格式化)\n"
    report_txt += f"注：本报告完全由本地模型生成，无规则引擎，无API调用\n"

    (output_dir / "report.txt").write_text(report_txt, encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"  报告生成完成!")
    print(f"  输出目录: {output_dir}")
    print(f"  - report_data.json (结构化数据)")
    print(f"  - report.txt (完整报告)")
    print(f"  - input_image.jpg (输入图像)")
    print(f"{'='*60}")

    return 0


if __name__ == "__main__":
    sys.exit(main())