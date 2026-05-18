import argparse
import json
import re
from collections import Counter
from pathlib import Path


DEFAULT_INPUT_JSONL = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_padchest_nlmcxr_curated_v1.jsonl")
DEFAULT_OUTPUT_JSONL = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_zh_structured_v1.jsonl")
DEFAULT_FOCUS_JSONL = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_zh_structured_focus_v1.jsonl")
DEFAULT_STATS_JSON = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_zh_structured_stats_v1.json")


LOCATION_MAP = {
    "loc right": "右侧",
    "loc left": "左侧",
    "loc bilateral": "双侧",
    "loc basal": "基底部",
    "loc basal bilateral": "双肺基底部",
    "loc apical": "肺尖部",
    "loc hilar": "肺门区",
    "loc hilar bilateral": "双肺门区",
    "loc perihilar": "肺门周围",
    "loc infrahilar": "肺门下区",
    "loc retrocardiac": "心后区",
    "loc right upper lobe": "右上肺",
    "loc right lower lobe": "右下肺",
    "loc left upper lobe": "左上肺",
    "loc left lower lobe": "左下肺",
    "loc upper lobe": "上肺",
    "loc middle lobe": "右中叶",
    "loc middle lung field": "中肺野",
    "loc lower lung field": "下肺野",
    "loc lingula": "舌叶",
    "loc diffuse bilateral": "双肺弥漫性",
    "loc pleural": "胸膜",
    "loc costophrenic angle": "肋膈角",
    "loc left costophrenic angle": "左侧肋膈角",
    "loc right costophrenic angle": "右侧肋膈角",
    "loc cardiac": "心影区",
    "loc aortic": "主动脉区",
    "loc diaphragm": "膈面",
    "loc mediastinum": "纵隔",
    "loc lung field": "肺野",
    "loc hemithorax": "胸腔",
}


LABEL_MAP = {
    "normal": "心肺影未见明确急性异常",
    "cardiomegaly": "心影增大",
    "pleural effusion": "胸腔积液",
    "pneumothorax": "气胸",
    "pneumonia": "片状炎性实变影",
    "infiltrates": "浸润影",
    "infiltration": "浸润影",
    "consolidation": "实变影",
    "alveolar pattern": "肺泡性密度增高影",
    "interstitial pattern": "间质性纹理增多",
    "atelectasis": "肺不张",
    "laminar atelectasis": "条索状肺不张",
    "air trapping": "肺过度充气表现",
    "copd signs": "慢性阻塞性肺疾病样改变",
    "chronic changes": "慢性改变",
    "aortic elongation": "主动脉迂曲延长",
    "aortic atheromatosis": "主动脉粥样硬化改变",
    "costophrenic angle blunting": "肋膈角变钝",
    "apical pleural thickening": "肺尖胸膜增厚",
    "pleural thickening": "胸膜增厚",
    "fibrotic band": "纤维条索影",
    "volume loss": "肺容积减低",
    "hilar congestion": "肺门充血样改变",
    "vascular hilar enlargement": "肺门血管影增粗",
    "increased density": "局灶性密度增高影",
    "nodule": "结节影",
    "nodule/mass": "结节或肿块影",
    "pseudonodule": "结节样影",
    "calcified granuloma": "钙化肉芽肿",
    "hemidiaphragm elevation": "膈面抬高",
    "hiatal hernia": "食管裂孔疝影",
    "suboptimal study": "图像质量欠佳",
    "pacemaker": "心脏起搏器影",
    "sternotomy": "胸骨正中切开术后改变",
    "nsg tube": "胃管影",
    "scoliosis": "脊柱侧弯",
    "kyphosis": "脊柱后凸",
    "vertebral degenerative changes": "脊柱退行性改变",
    "callus rib fracture": "肋骨骨痂形成",
    "lung/hypoinflation": "肺扩张不足",
    "opacity": "高密度影",
    "mass": "肿块影",
    "airspace disease": "气腔实变样改变",
    "other lesion": "其他异常影",
}


LABEL_LOCATION_TOKEN_MAP = {
    "right": "右侧",
    "left": "左侧",
    "bilateral": "双侧",
    "base": "肺底部",
    "basal": "肺底部",
    "apex": "肺尖部",
    "apical": "肺尖部",
    "upper": "上肺野",
    "middle": "中肺野",
    "lower": "下肺野",
    "hilar": "肺门区",
    "perihilar": "肺门周围",
    "retrocardiac": "心后区",
    "costophrenic": "肋膈角",
    "pleural": "胸膜",
    "mediastinal": "纵隔区",
    "mediastinum": "纵隔区",
}


LABEL_MODIFIER_TOKEN_MAP = {
    "small": "少量",
    "tiny": "少量",
    "mild": "轻度",
    "moderate": "中等量",
    "large": "大量",
    "patchy": "斑片状",
    "focal": "局灶性",
    "diffuse": "弥漫性",
    "linear": "线状",
    "streaky": "条索状",
    "chronic": "慢性",
}


FOCUS_LABEL_KEYWORDS = {
    "normal",
    "cardiomegaly",
    "pleural effusion",
    "pneumothorax",
    "pneumonia",
    "infiltrates",
    "infiltration",
    "consolidation",
    "alveolar pattern",
    "interstitial pattern",
    "atelectasis",
    "laminar atelectasis",
    "air trapping",
    "copd signs",
    "fibrotic band",
    "volume loss",
    "hilar congestion",
    "vascular hilar enlargement",
    "increased density",
    "lung/hypoinflation",
    "pleural thickening",
    "apical pleural thickening",
    "costophrenic angle blunting",
}


ACUTE_LABEL_KEYWORDS = {
    "pleural effusion",
    "pneumothorax",
    "pneumonia",
    "infiltrates",
    "infiltration",
    "consolidation",
    "alveolar pattern",
    "atelectasis",
    "laminar atelectasis",
    "increased density",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Chinese structured chest X-ray SFT dataset from existing curated JSONL.")
    parser.add_argument("--input-jsonl", default=str(DEFAULT_INPUT_JSONL))
    parser.add_argument("--output-jsonl", default=str(DEFAULT_OUTPUT_JSONL))
    parser.add_argument("--focus-output-jsonl", default=str(DEFAULT_FOCUS_JSONL))
    parser.add_argument("--stats-json", default=str(DEFAULT_STATS_JSON))
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def normalize_text(value: str) -> str:
    return " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split()).strip()


def build_location_prefix(localizations: list[str]) -> str:
    mapped = []
    for item in localizations:
        key = str(item).strip().lower()
        if key in LOCATION_MAP:
            mapped.append(LOCATION_MAP[key])
    ordered = []
    for item in mapped:
        if item not in ordered:
            ordered.append(item)
    if not ordered:
        return ""
    if len(ordered) == 1:
        return ordered[0]
    return "、".join(ordered[:2])


def normalize_label_key(label: str) -> str:
    return re.sub(r"\s+", " ", str(label or "").strip().lower())


def canonical_label_key(label: str) -> str:
    key = normalize_label_key(label)
    if key in LABEL_MAP:
        return key
    if "/" not in key:
        return key
    for base_key in sorted(LABEL_MAP, key=len, reverse=True):
        if key == base_key or key.startswith(f"{base_key}/") or f"/{base_key}/" in key or key.endswith(f"/{base_key}"):
            return base_key
    parts = [part.strip() for part in key.split("/") if part.strip()]
    for part in parts:
        if part in LABEL_MAP:
            return part
    if "opacity" in parts or "opacity" in key:
        return "opacity"
    if "mass" in parts or "mass" in key:
        return "mass"
    if "airspace" in key:
        return "airspace disease"
    return key


def extract_label_location_prefix(label: str, localizations: list[str]) -> str:
    mapped = []
    mapped.extend([item for item in build_location_prefix(localizations).split("、") if item])
    parts = [part.strip().lower() for part in str(label or "").split("/") if part.strip()]
    for token in parts:
        if token in LABEL_LOCATION_TOKEN_MAP:
            mapped.append(LABEL_LOCATION_TOKEN_MAP[token])
    ordered = unique_keep_order([item for item in mapped if item])
    if not ordered:
        return ""
    if len(ordered) == 1:
        return ordered[0]
    return "、".join(ordered[:2])


def extract_label_modifiers(label: str) -> list[str]:
    modifiers = []
    for token in [part.strip().lower() for part in str(label or "").split("/") if part.strip()]:
        mapped = LABEL_MODIFIER_TOKEN_MAP.get(token)
        if mapped:
            modifiers.append(mapped)
    return unique_keep_order(modifiers)


def label_to_phrase(label: str, location_prefix: str) -> str | None:
    key = canonical_label_key(label)
    if key not in LABEL_MAP:
        return None
    phrase = LABEL_MAP[key]
    if phrase == "心肺影未见明确急性异常":
        return phrase
    compound_location = extract_label_location_prefix(label, [])
    effective_location = compound_location or location_prefix
    modifiers = extract_label_modifiers(label)
    modifier_prefix = "".join(modifiers)

    if key == "pleural effusion":
        return f"{effective_location}{modifier_prefix}{phrase}".strip()
    if key in {"opacity", "increased density"}:
        if effective_location:
            return f"{effective_location}{modifier_prefix}{phrase}".strip()
        return f"{modifier_prefix}{phrase}".strip()
    if key in {"pneumonia", "infiltrates", "infiltration", "consolidation", "alveolar pattern", "atelectasis", "laminar atelectasis", "nodule", "nodule/mass", "pseudonodule", "pleural thickening", "apical pleural thickening", "fibrotic band", "volume loss", "costophrenic angle blunting"} and effective_location:
        return f"{effective_location}{modifier_prefix}{phrase}".strip()
    if modifier_prefix:
        return f"{modifier_prefix}{phrase}".strip()
    if effective_location and any(token in key for token in ("effusion", "pneumothorax", "pneumonia", "infil", "consolid", "atelect", "density", "nodule", "pleural", "fibrotic", "volume loss", "costophrenic")):
        return f"{effective_location}{phrase}"
    return phrase


def unique_keep_order(items: list[str]) -> list[str]:
    result = []
    for item in items:
        if item and item not in result:
            result.append(item)
    return result


def build_findings(labels: list[str], localizations: list[str], is_normal_case: bool, quality_score: int) -> list[str]:
    location_prefix = build_location_prefix(localizations)
    findings = []
    for label in labels:
        phrase = label_to_phrase(label, location_prefix)
        if phrase:
            findings.append(phrase)
    findings = unique_keep_order(findings)

    if is_normal_case and not findings:
        findings = [
            "心影大小未见明显异常",
            "双肺未见明确局灶性实变或明显急性异常",
            "未见明显胸腔积液或气胸",
        ]
    elif not findings:
        findings = ["胸片可见非特异性改变，未能从标签中稳定归纳出更明确的结构化所见"]

    if quality_score and quality_score <= 4 and "图像质量欠佳" not in findings:
        findings.append("图像质量一般，细小病变显示可能受限")
    return findings[:5]


def build_impression(findings: list[str], labels: list[str], is_normal_case: bool) -> list[str]:
    label_keys = {canonical_label_key(str(item)) for item in labels}
    impression = []
    if is_normal_case or label_keys == {"normal"}:
        impression.append("未见明确急性心肺异常")
        return impression
    if any(key in label_keys for key in {"pneumonia", "infiltrates", "infiltration", "consolidation", "alveolar pattern"}):
        impression.append("肺部炎性或浸润性改变可能")
    if "pleural effusion" in label_keys:
        impression.append("合并胸腔积液")
    if "pneumothorax" in label_keys:
        impression.append("可见气胸表现")
    if "cardiomegaly" in label_keys:
        impression.append("心影增大")
    if not impression:
        impression.extend(findings[:2])
    return unique_keep_order(impression)[:3]


def build_limitations(labels: list[str], quality_score: int) -> list[str]:
    label_keys = {canonical_label_key(str(item)) for item in labels}
    items = []
    if "suboptimal study" in label_keys or (quality_score and quality_score <= 4):
        items.append("图像质量或采集条件有限，细小病灶检出可能受影响")
    items.append("本结构化报告由既有标签与报告信息规则化整理生成，仍需结合原始影像复核")
    return items[:2]


def build_recommendations(labels: list[str], is_normal_case: bool) -> list[str]:
    label_keys = {canonical_label_key(str(item)) for item in labels}
    if is_normal_case or label_keys == {"normal"}:
        return ["建议结合临床与原始影像综合判断"]
    if any(key in label_keys for key in ACUTE_LABEL_KEYWORDS):
        return [
            "建议结合临床症状、体征及感染相关指标综合判断",
            "必要时复查胸片或进一步行胸部CT评估",
        ]
    return ["建议结合临床与原始影像综合判断"]


def build_projection_text(view_position: str) -> str:
    value = normalize_text(view_position).upper()
    if value:
        return f"胸部X线片（{value}）"
    return "胸部X线正位片"


def build_output(record: dict) -> str:
    labels = [str(item) for item in record.get("labels", [])]
    localizations = [str(item) for item in record.get("localizations", [])]
    is_normal_case = bool(record.get("is_normal_case", False))
    quality_score = int(record.get("quality_score", 0) or 0)
    findings = build_findings(labels, localizations, is_normal_case, quality_score)
    impression = build_impression(findings, labels, is_normal_case)
    limitations = build_limitations(labels, quality_score)
    recommendations = build_recommendations(labels, is_normal_case)
    check_type = build_projection_text(str(record.get("view_position", "")))
    return "\n".join(
        [
            "# 胸部X线结构化报告",
            "## 检查信息",
            f"- 检查类型：{check_type}",
            "- 患者信息：未提供",
            "",
            "## 影像所见",
            *[f"- {item}" for item in findings],
            "",
            "## 印象",
            *[f"- {item}" for item in impression],
            "",
            "## 局限性",
            *[f"- {item}" for item in limitations],
            "",
            "## 建议",
            *[f"- {item}" for item in recommendations],
        ]
    ).strip()


def build_instruction() -> str:
    return "请根据胸部X线图像生成完整、详细、正式的中文结构化报告。仅依据影像可支持信息作答，不得编造未见病变。"


def build_input_text(record: dict) -> str:
    parts = ["目标报告语言：中文", f"检查体位：{build_projection_text(str(record.get('view_position', '')))}"]
    source_dataset = normalize_text(record.get("source_dataset", ""))
    if source_dataset:
        parts.append(f"数据来源：{source_dataset}")
    raw_labels = [str(item) for item in record.get("labels", [])][:8]
    if raw_labels:
        parts.append(f"参考标签：{', '.join(raw_labels)}")
    raw_locs = [str(item) for item in record.get("localizations", [])][:6]
    if raw_locs:
        parts.append(f"参考定位：{', '.join(raw_locs)}")
    return "\n".join(parts)


def is_focus_record(record: dict) -> bool:
    labels = {canonical_label_key(str(item)) for item in record.get("labels", [])}
    if bool(record.get("is_normal_case", False)):
        return True
    return any(label in FOCUS_LABEL_KEYWORDS for label in labels)


def transform_record(record: dict) -> dict:
    transformed = {
        "sample_id": record.get("sample_id", ""),
        "source_dataset": record.get("source_dataset", ""),
        "language": "zh",
        "image_path": record.get("image_path", ""),
        "instruction": build_instruction(),
        "input": build_input_text(record),
        "symptoms": normalize_text(record.get("indication", "")),
        "output": build_output(record),
        "source_language": record.get("language", ""),
        "source_report_text_raw": record.get("report_text_raw", ""),
        "labels": record.get("labels", []),
        "localizations": record.get("localizations", []),
        "view_position": record.get("view_position", ""),
        "is_normal_case": bool(record.get("is_normal_case", False)),
        "quality_score": record.get("quality_score", 0),
    }
    return transformed


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    focus_output_path = Path(args.focus_output_jsonl)
    stats_path = Path(args.stats_json)

    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    transformed_rows = []
    focus_rows = []
    label_counter = Counter()
    source_counter = Counter()
    normal_counter = Counter()

    with input_path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if args.limit and index >= args.limit:
                break
            record = json.loads(line)
            transformed = transform_record(record)
            transformed_rows.append(transformed)
            if is_focus_record(record):
                focus_rows.append(transformed)
            for label in record.get("labels", []):
                label_counter[str(label)] += 1
            source_counter[str(record.get("source_dataset", ""))] += 1
            normal_counter[str(bool(record.get("is_normal_case", False)))] += 1

    write_jsonl(output_path, transformed_rows)
    write_jsonl(focus_output_path, focus_rows)

    stats = {
        "input_jsonl": str(input_path),
        "output_jsonl": str(output_path),
        "focus_output_jsonl": str(focus_output_path),
        "total_count": len(transformed_rows),
        "focus_count": len(focus_rows),
        "by_source": dict(source_counter),
        "normal_distribution": dict(normal_counter),
        "top_labels": label_counter.most_common(50),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
