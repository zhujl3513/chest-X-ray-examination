import argparse
import ast
import csv
import json
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_PADCHEST_ROOT = Path(r"Z:\datasets\BIMCV-PadChest-FULL")
DEFAULT_NLMCXR_ROOT = Path(r"Z:\datasets\NLMCXR")
DEFAULT_OUTPUT_DIR = Path(r"C:\Users\46523\Desktop\datasets")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a unified chest X-ray report SFT dataset")
    parser.add_argument("--padchest-root", default=str(DEFAULT_PADCHEST_ROOT))
    parser.add_argument("--nlmcxr-root", default=str(DEFAULT_NLMCXR_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--padchest-curated-abnormal-limit", type=int, default=24000)
    parser.add_argument("--padchest-curated-normal-limit", type=int, default=6000)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    text = str(text or "").replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,;:.])", r"\1", text)
    return text


def safe_literal_list(raw_value: str) -> list[str]:
    value = str(raw_value or "").strip()
    if not value:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list):
        return []
    return [normalize_text(item) for item in parsed if normalize_text(item)]


def is_frontal_projection(projection: str) -> bool:
    normalized = normalize_text(projection).upper()
    if not normalized:
        return False
    return normalized.startswith("PA") or normalized.startswith("AP")


def build_padchest_instruction() -> str:
    return (
        "Generate a concise formal chest X-ray report in the target report language. "
        "Use only visible image evidence, keep the report clinically faithful, and do not invent findings."
    )


def build_nlmcxr_instruction() -> str:
    return (
        "Generate a concise formal chest X-ray report in English. "
        "Use standard radiology style and keep Findings and Impression faithful to the image."
    )


def padchest_quality_score(report_text: str, labels: list[str], method_label: str, projection: str) -> int:
    score = 0
    token_count = len(report_text.split())
    if normalize_text(method_label).lower() == "physician":
        score += 3
    if is_frontal_projection(projection):
        score += 2
    if 12 <= len(report_text) <= 400:
        score += 2
    if token_count >= 4:
        score += 1
    if labels:
        score += 1
    if "xxxx" in report_text.lower():
        score -= 1
    return score


def build_padchest_records(root: Path) -> list[dict[str, Any]]:
    csv_path = root / "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"PadChest CSV not found: {csv_path}")

    records: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_id = normalize_text(row.get("ImageID", ""))
            image_dir = normalize_text(row.get("ImageDir", ""))
            report_text = normalize_text(row.get("Report", ""))
            if not image_id or not image_dir or not report_text:
                continue

            image_path = root / image_dir / image_id
            if not image_path.exists():
                continue

            projection = normalize_text(row.get("Projection", ""))
            method_label = normalize_text(row.get("MethodLabel", ""))
            labels = safe_literal_list(row.get("Labels", ""))
            localizations = safe_literal_list(row.get("Localizations", ""))
            normalized_labels = [item.upper() for item in labels]
            is_normal = set(normalized_labels) in ({"NORMAL"}, {"NORMAL", "UNCHANGED"}) if normalized_labels else False
            quality_score = padchest_quality_score(report_text, labels, method_label, projection)

            records.append(
                {
                    "sample_id": f"padchest::{image_id}",
                    "source_dataset": "padchest",
                    "language": "es",
                    "image_path": str(image_path),
                    "instruction": build_padchest_instruction(),
                    "input": (
                        "Target report language: Spanish\n"
                        f"Projection: {projection or 'Unknown'}"
                    ),
                    "symptoms": "",
                    "output": report_text,
                    "report_text_raw": report_text,
                    "report_findings": "",
                    "report_impression": "",
                    "view_position": projection,
                    "patient_id": normalize_text(row.get("PatientID", "")),
                    "study_id": normalize_text(row.get("StudyID", "")),
                    "method_label": method_label,
                    "labels": labels,
                    "localizations": localizations,
                    "report_id": normalize_text(row.get("ReportID", "")),
                    "is_frontal": is_frontal_projection(projection),
                    "is_normal_case": is_normal,
                    "quality_score": quality_score,
                }
            )
    return records


def get_nlmcxr_section(xml_root: ET.Element, label: str) -> str:
    for element in xml_root.findall(".//AbstractText"):
        if normalize_text(element.attrib.get("Label", "")).upper() == label.upper():
            return normalize_text(element.text or "")
    return ""


def build_nlmcxr_output(findings: str, impression: str) -> str:
    sections: list[str] = []
    if findings:
        sections.append(f"Findings: {findings}")
    if impression:
        sections.append(f"Impression: {impression}")
    if sections:
        return "\n".join(sections)
    return "Findings: Not provided.\nImpression: Not provided."


def build_nlmcxr_records(root: Path) -> list[dict[str, Any]]:
    reports_root = root / "ecgen-radiology"
    images_root = root / "NLMCXR_png"
    if not reports_root.exists() or not images_root.exists():
        raise FileNotFoundError(f"NLMCXR reports or images not found: {root}")

    records: list[dict[str, Any]] = []
    for xml_path in sorted(reports_root.glob("*.xml"), key=lambda item: item.name):
        try:
            xml_root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue

        findings = get_nlmcxr_section(xml_root, "FINDINGS")
        impression = get_nlmcxr_section(xml_root, "IMPRESSION")
        indication = get_nlmcxr_section(xml_root, "INDICATION")
        output_text = build_nlmcxr_output(findings, impression)
        mesh_terms = [
            normalize_text(element.text or "")
            for element in xml_root.findall(".//MeSH//major")
            if normalize_text(element.text or "")
        ]

        for parent_image in xml_root.findall(".//parentImage"):
            image_id = normalize_text(parent_image.attrib.get("id", ""))
            if not image_id:
                continue
            image_path = images_root / f"{image_id}.png"
            if not image_path.exists():
                continue
            records.append(
                {
                    "sample_id": f"nlmcxr::{image_id}",
                    "source_dataset": "nlmcxr",
                    "language": "en",
                    "image_path": str(image_path),
                    "instruction": build_nlmcxr_instruction(),
                    "input": "Target report language: English",
                    "symptoms": "",
                    "output": output_text,
                    "report_text_raw": output_text,
                    "report_findings": findings,
                    "report_impression": impression,
                    "view_position": "",
                    "patient_id": "",
                    "study_id": xml_path.stem,
                    "method_label": "report_xml",
                    "labels": mesh_terms,
                    "localizations": [],
                    "report_id": xml_path.stem,
                    "indication": indication,
                    "is_frontal": True,
                    "is_normal_case": "normal chest" in output_text.lower() and "no focal consolidation" in output_text.lower(),
                    "quality_score": 5,
                }
            )
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_curated_subset(
    padchest_records: list[dict[str, Any]],
    nlmcxr_records: list[dict[str, Any]],
    seed: int,
    abnormal_limit: int,
    normal_limit: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)

    curated_padchest = [
        item
        for item in padchest_records
        if item.get("is_frontal")
        and normalize_text(item.get("method_label", "")).lower() == "physician"
        and int(item.get("quality_score", 0)) >= 4
    ]

    abnormal = [item for item in curated_padchest if not item.get("is_normal_case")]
    normal = [item for item in curated_padchest if item.get("is_normal_case")]
    rng.shuffle(abnormal)
    rng.shuffle(normal)

    selected = list(nlmcxr_records)
    selected.extend(abnormal[:abnormal_limit])
    selected.extend(normal[:normal_limit])
    rng.shuffle(selected)
    return selected


def build_stats(full_records: list[dict[str, Any]], curated_records: list[dict[str, Any]]) -> dict[str, Any]:
    source_counter = Counter(item["source_dataset"] for item in full_records)
    lang_counter = Counter(item["language"] for item in full_records)
    curated_source_counter = Counter(item["source_dataset"] for item in curated_records)
    return {
        "full_count": len(full_records),
        "curated_count": len(curated_records),
        "full_by_source": dict(source_counter),
        "full_by_language": dict(lang_counter),
        "curated_by_source": dict(curated_source_counter),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    padchest_records = build_padchest_records(Path(args.padchest_root))
    nlmcxr_records = build_nlmcxr_records(Path(args.nlmcxr_root))

    full_records = padchest_records + nlmcxr_records
    curated_records = build_curated_subset(
        padchest_records,
        nlmcxr_records,
        seed=args.seed,
        abnormal_limit=args.padchest_curated_abnormal_limit,
        normal_limit=args.padchest_curated_normal_limit,
    )

    full_path = output_dir / "medical_report_sft_padchest_nlmcxr_full_v1.jsonl"
    curated_path = output_dir / "medical_report_sft_padchest_nlmcxr_curated_v1.jsonl"
    stats_path = output_dir / "medical_report_sft_padchest_nlmcxr_stats_v1.json"

    write_jsonl(full_path, full_records)
    write_jsonl(curated_path, curated_records)
    stats = build_stats(full_records, curated_records)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"full_path": str(full_path), "curated_path": str(curated_path), "stats_path": str(stats_path)}, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
