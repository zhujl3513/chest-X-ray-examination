from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML payload: {path}")
    return payload


def _resolve_label_path(image_path: Path) -> Path:
    raw = str(image_path)
    if "\\images\\" in raw:
        return Path(raw.replace("\\images\\", "\\labels\\")).with_suffix(".txt")
    if "/images/" in raw:
        return Path(raw.replace("/images/", "/labels/")).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def _parse_class_weights(value: str, class_names: list[str]) -> dict[int, int]:
    name_to_id = {name: index for index, name in enumerate(class_names)}
    weights: dict[int, int] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Expected CLASS:REPEAT item, got: {item}")
        raw_key, raw_weight = [part.strip() for part in item.split(":", 1)]
        class_id = int(raw_key) if raw_key.isdigit() else name_to_id.get(raw_key)
        if class_id is None or class_id < 0 or class_id >= len(class_names):
            raise ValueError(f"Unknown class in weak-class weights: {raw_key}")
        repeat = int(raw_weight)
        if repeat < 1:
            raise ValueError(f"Repeat must be >= 1 for {raw_key}, got {repeat}")
        weights[class_id] = repeat
    return weights


def _classes_for_image(image_path: Path) -> set[int]:
    label_path = _resolve_label_path(image_path)
    if not label_path.exists():
        return set()
    class_ids: set[int] = set()
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_ids.add(int(float(parts[0])))
        except ValueError:
            continue
    return class_ids


def build_resample_split(args: argparse.Namespace) -> dict[str, Any]:
    source_yaml = args.source_yaml.resolve()
    payload = _read_yaml(source_yaml)
    class_names = [str(name) for name in payload["names"]]
    class_weights = _parse_class_weights(args.class_weights, class_names)
    train_path = Path(payload["train"])
    train_images = [Path(line.strip()) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    repeated_lines: list[str] = []
    repeat_histogram: Counter[int] = Counter()
    weak_image_counts: Counter[int] = Counter()
    weak_instance_counts: Counter[int] = Counter()

    for image_path in train_images:
        class_ids = _classes_for_image(image_path)
        matched_weights = [class_weights[class_id] for class_id in class_ids if class_id in class_weights]
        repeat = max(matched_weights, default=1)
        repeat = min(repeat, args.max_repeat)
        repeated_lines.extend([str(image_path)] * repeat)
        repeat_histogram[repeat] += 1
        for class_id in class_ids:
            if class_id in class_weights:
                weak_image_counts[class_id] += 1
                weak_instance_counts[class_id] += repeat

    args.output_train.parent.mkdir(parents=True, exist_ok=True)
    args.output_yaml.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_train.write_text("\n".join(repeated_lines) + "\n", encoding="utf-8")

    output_payload = dict(payload)
    output_payload["train"] = str(args.output_train.resolve())
    output_payload["weak_class_resample"] = {
        "source_yaml": str(source_yaml),
        "source_train": str(train_path),
        "output_train": str(args.output_train.resolve()),
        "strategy": "repeat train-list rows by max matched weak-class repeat",
        "max_repeat": args.max_repeat,
        "class_weights": {class_names[class_id]: class_weights[class_id] for class_id in sorted(class_weights)},
        "note": "Validation and test paths are copied unchanged from source_yaml.",
    }
    args.output_yaml.write_text(yaml.safe_dump(output_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    summary = {
        "source_yaml": str(source_yaml),
        "output_yaml": str(args.output_yaml.resolve()),
        "source_train": str(train_path),
        "output_train": str(args.output_train.resolve()),
        "source_train_rows": len(train_images),
        "output_train_rows": len(repeated_lines),
        "unique_train_images": len(set(map(str, train_images))),
        "repeat_histogram": {str(key): value for key, value in sorted(repeat_histogram.items())},
        "class_weights": {class_names[class_id]: class_weights[class_id] for class_id in sorted(class_weights)},
        "weak_source_image_counts": {class_names[class_id]: weak_image_counts[class_id] for class_id in sorted(class_weights)},
        "weak_effective_row_counts": {class_names[class_id]: weak_instance_counts[class_id] for class_id in sorted(class_weights)},
        "val_unchanged": payload.get("val"),
        "test_unchanged": payload.get("test"),
    }
    args.output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a YOLO train-list-only weak-class resampling split.")
    parser.add_argument("--source-yaml", type=Path, required=True)
    parser.add_argument("--output-train", type=Path, required=True)
    parser.add_argument("--output-yaml", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--class-weights", required=True, help="Comma-separated CLASS:REPEAT items; CLASS can be name or id.")
    parser.add_argument("--max-repeat", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    summary = build_resample_split(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
