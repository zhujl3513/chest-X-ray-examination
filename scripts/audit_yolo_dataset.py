import argparse
import json
from collections import Counter
from pathlib import Path

import yaml


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def load_yaml(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML must be a mapping: {path}")
    return payload


def resolve_split_images(dataset_root: Path, entry: str) -> tuple[str, list[Path]]:
    if str(entry).lower().endswith(".txt"):
        txt_path = Path(entry)
        images = []
        for raw in txt_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            path = Path(line)
            if not path.is_absolute():
                path = dataset_root / path
            images.append(path)
        return "txt", images
    base_dir = dataset_root / str(entry)
    images = sorted(path for path in base_dir.iterdir() if path.suffix.lower() in IMG_EXTS)
    return "dir", images


def image_prefix(stem: str) -> str:
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def chestx_patient_id(stem: str) -> str | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] == "chestx":
        return "_".join(parts[:2])
    return None


def infer_label_path_from_image(image_path: Path) -> Path | None:
    parts = list(image_path.parts)
    for idx, part in enumerate(parts):
        if part == "images":
            swapped = list(parts)
            swapped[idx] = "labels"
            return Path(*swapped).with_suffix(".txt")
    return None


def resolve_label_path(dataset_root: Path, split: str, image_path: Path) -> Path:
    inferred = infer_label_path_from_image(image_path)
    if inferred is not None:
        return inferred
    return dataset_root / "labels" / split / f"{image_path.stem}.txt"


def percentile(values: list[float | int], q: float) -> float | int | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = int((len(ordered) - 1) * q)
    return ordered[idx]


def summarize_split(dataset_root: Path, split: str, entry: str, nc: int) -> tuple[dict, set[str], set[str], set[str]]:
    source_kind, image_paths = resolve_split_images(dataset_root, entry)
    counts = Counter(str(path) for path in image_paths) if source_kind == "txt" else Counter()
    empty_labels = 0
    missing_labels = 0
    invalid_lines = 0
    invalid_class_ids = 0
    out_of_range_boxes = 0
    non_positive_boxes = 0
    tiny_boxes = 0
    duplicate_boxes = 0
    boxes = 0
    class_counts = Counter()
    boxes_per_image = []
    issue_examples = []
    stems = set()
    prefixes = set()
    chestx_patients = set()

    for image_path in image_paths:
        stems.add(image_path.stem)
        prefixes.add(image_prefix(image_path.stem))
        patient_id = chestx_patient_id(image_path.stem)
        if patient_id:
            chestx_patients.add(patient_id)

        label_path = resolve_label_path(dataset_root, split, image_path)
        if not label_path.exists():
            missing_labels += 1
            continue

        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            empty_labels += 1
            boxes_per_image.append(0)
            continue

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        boxes_per_image.append(len(lines))
        seen = set()
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                invalid_lines += 1
                if len(issue_examples) < 20:
                    issue_examples.append({"file": label_path.name, "kind": "bad_parts", "line": line})
                continue
            try:
                class_id = int(float(parts[0]))
                x, y, w, h = map(float, parts[1:])
            except Exception:
                invalid_lines += 1
                if len(issue_examples) < 20:
                    issue_examples.append({"file": label_path.name, "kind": "parse_error", "line": line})
                continue

            boxes += 1
            class_counts[class_id] += 1
            if not 0 <= class_id < nc:
                invalid_class_ids += 1
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                out_of_range_boxes += 1
            if w <= 0 or h <= 0:
                non_positive_boxes += 1
            if w * h < 1e-4:
                tiny_boxes += 1

            key = (class_id, round(x, 6), round(y, 6), round(w, 6), round(h, 6))
            if key in seen:
                duplicate_boxes += 1
            seen.add(key)

    positive_class_counts = [count for count in class_counts.values() if count > 0]
    summary = {
        "source_kind": source_kind,
        "entry": entry,
        "images": len(image_paths),
        "unique_images": len(set(str(path) for path in image_paths)),
        "duplicate_train_entries": sum(count - 1 for count in counts.values() if count > 1),
        "repeated_image_count": sum(1 for count in counts.values() if count > 1),
        "max_repeat": max(counts.values()) if counts else 1,
        "missing_label_files": missing_labels,
        "empty_label_files": empty_labels,
        "empty_label_ratio": round(empty_labels / len(image_paths), 4) if image_paths else 0.0,
        "chestx_patient_count": len(chestx_patients),
        "boxes": boxes,
        "invalid_lines": invalid_lines,
        "invalid_class_ids": invalid_class_ids,
        "out_of_range_boxes": out_of_range_boxes,
        "non_positive_boxes": non_positive_boxes,
        "tiny_boxes_area_lt_1e4": tiny_boxes,
        "duplicate_boxes_within_file": duplicate_boxes,
        "boxes_per_image_p50": percentile(boxes_per_image, 0.5) or 0,
        "boxes_per_image_p90": percentile(boxes_per_image, 0.9) or 0,
        "class_counts": dict(sorted(class_counts.items())),
        "class_count_min": min(positive_class_counts) if positive_class_counts else 0,
        "class_count_max": max(positive_class_counts) if positive_class_counts else 0,
        "class_imbalance_ratio": round(max(positive_class_counts) / min(positive_class_counts), 2)
        if len(positive_class_counts) > 1 and min(positive_class_counts) > 0
        else None,
        "top5_classes": class_counts.most_common(5),
        "bottom5_classes": sorted(class_counts.items(), key=lambda item: item[1])[:5],
        "issue_examples": issue_examples,
    }
    return summary, stems, prefixes, chestx_patients


def build_recommendations(summary: dict) -> list[str]:
    recs = []
    train = summary["splits"]["train"]
    if train["empty_label_ratio"] >= 0.3:
        recs.append("Background-heavy dataset: keep early training stages off duplicated train txt lists and avoid aggressive oversampling.")
    if train["class_imbalance_ratio"] and train["class_imbalance_ratio"] >= 20:
        recs.append("Severe class imbalance: reserve a short late-stage class-coverage pass instead of global aggressive retuning.")
    if any(item["count"] > 0 for item in summary["cross_split_chestx_patient_id"].values()):
        recs.append("Potential patient leakage across splits by filename prefix: rebuild ChestX split by patient ID before trusting final leaderboard numbers.")
    if train["duplicate_train_entries"] > 0:
        recs.append("Rebalanced txt train list contains repeated images: only use it in a short final stage with low learning rate.")
    if train["tiny_boxes_area_lt_1e4"] > 0:
        recs.append("Tiny objects exist: avoid strong scale jitter and patch crop in stabilization stages.")
    return recs


def write_markdown(report_path: Path, summary: dict) -> None:
    lines = [
        "# YOLO Dataset Audit",
        "",
        f"- Dataset YAML: `{summary['dataset_yaml']}`",
        f"- Dataset root: `{summary['dataset_root']}`",
        "",
        "## Split Summary",
        "",
        "| Split | Source | Images | Empty Labels | Empty Ratio | Boxes | Imbalance | Dup Train Entries |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in SPLITS:
        item = summary["splits"][split]
        lines.append(
            f"| {split} | {item['source_kind']} | {item['images']} | {item['empty_label_files']} | "
            f"{item['empty_label_ratio']:.2%} | {item['boxes']} | {item['class_imbalance_ratio']} | {item['duplicate_train_entries']} |"
        )

    lines.extend(["", "## Leakage Checks", ""])
    for key, item in summary["cross_split_chestx_patient_id"].items():
        lines.append(f"- `{key}` ChestX patient overlap: {item['count']} examples={item['examples'][:8]}")

    lines.extend(["", "## Recommendations", ""])
    for rec in summary["recommendations"]:
        lines.append(f"- {rec}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-yaml", required=True)
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--report-md", default=None)
    args = parser.parse_args()

    data_yaml = Path(args.data_yaml)
    payload = load_yaml(data_yaml)
    dataset_root = Path(payload["path"])
    nc = int(payload["nc"])

    summary = {
        "dataset_yaml": str(data_yaml),
        "dataset_root": str(dataset_root),
        "splits": {},
        "cross_split_same_stem": {},
        "cross_split_generic_prefix": {},
        "cross_split_chestx_patient_id": {},
    }
    split_stems = {}
    split_prefixes = {}
    split_chestx_patients = {}

    for split in SPLITS:
        split_summary, stems, prefixes, chestx_patients = summarize_split(dataset_root, split, str(payload[split]), nc)
        summary["splits"][split] = split_summary
        split_stems[split] = stems
        split_prefixes[split] = prefixes
        split_chestx_patients[split] = chestx_patients

    for left in SPLITS:
        for right in SPLITS:
            if left >= right:
                continue
            same_stem = sorted(split_stems[left] & split_stems[right])
            same_prefix = sorted(split_prefixes[left] & split_prefixes[right])
            same_chestx_patient = sorted(split_chestx_patients[left] & split_chestx_patients[right])
            summary["cross_split_same_stem"][f"{left}__{right}"] = {
                "count": len(same_stem),
                "examples": same_stem[:20],
            }
            summary["cross_split_generic_prefix"][f"{left}__{right}"] = {
                "count": len(same_prefix),
                "examples": same_prefix[:20],
            }
            summary["cross_split_chestx_patient_id"][f"{left}__{right}"] = {
                "count": len(same_chestx_patient),
                "examples": same_chestx_patient[:20],
            }

    summary["recommendations"] = build_recommendations(summary)

    if args.report_json:
        report_json = Path(args.report_json)
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.report_md:
        write_markdown(Path(args.report_md), summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
