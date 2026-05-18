#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build expert-style Chinese chest X-ray report SFT data.

The source JSONL already contains image paths and structured Chinese reports.
This script rewrites the target field into a richer medical report format so a
LoRA run can learn the same high-density style used by the inference pipeline.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_INPUT_JSONL = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_zh_structured_focus_v1.jsonl")
DEFAULT_OUTPUT_JSONL = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_zh_expert_style_v1.jsonl")
DEFAULT_STATS_JSON = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_zh_expert_style_stats_v1.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create expert-style Chinese medical report SFT JSONL.")
    parser.add_argument("--input-jsonl", default=str(DEFAULT_INPUT_JSONL))
    parser.add_argument("--output-jsonl", default=str(DEFAULT_OUTPUT_JSONL))
    parser.add_argument("--stats-json", default=str(DEFAULT_STATS_JSON))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--require-existing-image", action="store_true")
    return parser.parse_args()


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split()).strip()


def extract_section_items(markdown: str, section: str) -> list[str]:
    items: list[str] = []
    current = ""
    for raw_line in str(markdown or "").splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            current = line
            continue
        if current == section and line.startswith("- "):
            items.append(line[2:].strip())
    return items


def has_pneumonia_related_label(labels: list[Any]) -> bool:
    text = " ".join(str(item).lower() for item in labels)
    tokens = ("pneumonia", "opacity", "infiltrate", "infiltration", "consolidation", "airspace", "alveolar", "increased density")
    return any(token in text for token in tokens)


def main_abnormality_text(record: dict[str, Any], findings: list[str]) -> str:
    abnormal_findings = [
        item for item in findings
        if any(token in item for token in ("高密度", "浸润", "实变", "肺炎", "胸腔积液", "气胸", "不张", "间质"))
    ]
    if abnormal_findings:
        return abnormal_findings[0].rstrip("。")
    labels = [str(item) for item in record.get("labels", [])]
    if labels and not bool(record.get("is_normal_case", False)):
        return "、".join(labels[:3])
    return "未见明确急性心肺异常"


def build_instruction() -> str:
    return (
        "请根据胸部X线图像、参考标签和患者信息，生成完整、详细、正式的中文医学综合报告。"
        "报告必须包含影像所见、印象、病情深度剖析、鉴别诊断提示、风险提示、局限性、临床路径建议和总结。"
        "仅依据影像和已给信息作答，不得编造确定病原体、治疗处方或未被支持的诊断。"
    )


def build_input(record: dict[str, Any]) -> str:
    parts = [normalize_text(record.get("input", ""))]
    symptoms = normalize_text(record.get("symptoms", ""))
    if symptoms:
        parts.append(f"患者相关信息：{symptoms}")
    labels = [str(item) for item in record.get("labels", [])[:8]]
    if labels:
        parts.append(f"参考标签：{', '.join(labels)}")
    return "\n".join(part for part in parts if part)


def build_expert_output(record: dict[str, Any]) -> str:
    original_output = str(record.get("output", ""))
    findings = extract_section_items(original_output, "## 影像所见")
    impressions = extract_section_items(original_output, "## 印象")
    is_normal = bool(record.get("is_normal_case", False))
    pneumonia_related = has_pneumonia_related_label(record.get("labels", []))
    abnormality = main_abnormality_text(record, findings)
    patient_text = normalize_text(record.get("symptoms", "")) or "未提供"
    check_type = "胸部X线正位片"
    projection_match = re.search(r"检查体位：(.+)", str(record.get("input", "")))
    if projection_match:
        check_type = projection_match.group(1).strip()

    if not findings:
        findings = ["心肺影未见明确急性异常" if is_normal else f"胸片可见{abnormality}"]
    if not impressions:
        impressions = ["未见明确急性心肺异常" if is_normal else f"{abnormality}，建议结合临床及原始影像综合判断"]

    if is_normal:
        evidence_chain = [
            "文本证据：当前未提供足够临床危险信息，需结合症状、体征和检查目的综合判断。",
            "影像证据：本次胸片未见明确局灶性肺部浸润、实变、胸腔积液或气胸等急性异常征象。",
            "一致性分析：影像未提示明确急性心肺异常，如临床症状持续或加重，仍需动态复查。",
        ]
        differential = [
            "早期感染或隐匿性病变：单张胸片对早期小病灶敏感性有限，症状明显时不能完全排除。",
            "非肺部原因相关症状：若胸片阴性，应结合临床考虑上呼吸道感染、气道反应或其他系统原因。",
        ]
        risk_warning = [
            "当前影像未见明确急性异常，但不能替代临床评估和生命体征判断。",
            "如出现持续高热、气促、低氧或炎症指标升高，应及时复查或进一步检查。",
        ]
        clinical_path = [
            "建议结合症状、体征、血氧饱和度和感染指标综合判断。",
            "若临床高度怀疑肺炎而胸片阴性，可短期复查胸片或行胸部CT。",
        ]
        summary = "当前胸片未见明确急性心肺异常，建议结合临床动态观察。"
    else:
        evidence_chain = [
            f"文本证据：患者相关信息为{patient_text}，需结合症状时程、体温、血氧及炎症指标判断病变临床意义。",
            f"影像证据：胸片提示{abnormality}，属于需要结合原始影像复核的异常影像表现。",
            "一致性分析：若同时存在发热、咳嗽、咳痰或炎症指标升高，则感染性炎性病变可能性增加；若临床证据不足，应保持保守结论。",
        ]
        differential = [
            f"感染性炎性浸润/肺炎：{abnormality}可作为优先鉴别方向，但不能仅凭单张胸片确定病原体。",
            "非感染性炎症、吸入性改变或慢性结构性改变：需结合病程、既往病史和原始影像鉴别。",
            "投影重叠或图像质量因素：胸片存在解剖结构重叠，弱边界密度影需谨慎解释。",
        ]
        risk_warning = [
            "单张正位胸片难以完整评估病灶范围、病原类型和氧合受损程度。",
            "如出现气促、低氧、持续高热或炎症指标明显升高，应警惕进展性肺炎或重症化风险。",
        ]
        if pneumonia_related:
            risk_warning.append("当前影像存在肺炎相关候选表现，建议避免延误感染活动度评估。")
        clinical_path = [
            "建议补充体温、SpO2、呼吸频率、血常规、CRP/PCT等信息，评估感染活动度。",
            "建议调阅无标注原始影像；若症状明显或影像与临床不一致，可进一步行胸部CT。",
            "建议根据临床演变和实验室结果决定是否短期复查胸片或调整诊疗方案。",
        ]
        summary = f"本次胸片核心问题为{abnormality}；需结合临床表现、炎症指标和原始影像综合判断。"

    lines = [
        "# 胸部X线医学综合报告",
        f"基于患者画像（{patient_text}）及当前影像表现，形成以下医学影像综合分析。",
        "",
        "## 检查信息",
        f"- 检查类型：{check_type}",
        "- 患者信息：未提供",
        "",
        "## AI影像检测摘要",
        f"- 参考标签提示：{', '.join(str(item) for item in record.get('labels', [])[:6]) or '未提供明确异常标签'}。",
        "",
        "## 影像所见",
        *[f"- {item.rstrip('。')}。" for item in findings[:4]],
        "",
        "## 印象",
        *[f"- {item.rstrip('。')}。" for item in impressions[:2]],
        "",
        "## 病情深度剖析",
        *[f"- {item}" for item in evidence_chain],
        "",
        "## 鉴别诊断提示",
        *[f"- {item}" for item in differential],
        "",
        "## 风险提示",
        *[f"- {item}" for item in risk_warning],
        "",
        "## 局限性",
        "- 本报告由既有标签、影像信息和模型输出规则化整理生成，仍需结合原始影像复核。",
        "- 单张胸片对早期小病灶、弱边界浸润及病变范围评估存在局限。",
        "",
        "## 临床路径建议",
        *[f"- {item}" for item in clinical_path],
        "",
        "## 总结",
        f"- {summary}",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    stats_path = Path(args.stats_json)
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    written = 0
    skipped_missing_image = 0
    normal = 0
    pneumonia_related = 0
    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if args.limit and total >= args.limit:
                break
            total += 1
            record = json.loads(line)
            image_path = Path(str(record.get("image_path", "")))
            if args.require_existing_image and not image_path.exists():
                skipped_missing_image += 1
                continue
            out = {
                **record,
                "instruction": build_instruction(),
                "input": build_input(record),
                "output": build_expert_output(record),
                "expert_style_version": "v1",
            }
            dst.write(json.dumps(out, ensure_ascii=False) + "\n")
            written += 1
            normal += int(bool(record.get("is_normal_case", False)))
            pneumonia_related += int(has_pneumonia_related_label(record.get("labels", [])))

    stats = {
        "input_jsonl": str(input_path),
        "output_jsonl": str(output_path),
        "total_read": total,
        "written": written,
        "skipped_missing_image": skipped_missing_image,
        "normal_count": normal,
        "pneumonia_related_count": pneumonia_related,
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
