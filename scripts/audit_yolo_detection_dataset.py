from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".npy"}


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML payload: {path}")
    return payload


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _iter_images(split_source: Path) -> list[Path]:
    if split_source.is_file():
        return [Path(line.strip()) for line in split_source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split_source.is_dir():
        return sorted(path for path in split_source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"Missing split source: {split_source}")


def _label_path_for_image(image_path: Path) -> Path:
    raw = str(image_path)
    if "\\images\\" in raw:
        return Path(raw.replace("\\images\\", "\\labels\\")).with_suffix(".txt")
    if "/images/" in raw:
        return Path(raw.replace("/images/", "/labels/")).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def _parse_label(label_path: Path, class_count: int) -> tuple[list[tuple[int, float]], list[str]]:
    boxes: list[tuple[int, float]] = []
    errors: list[str] = []
    if not label_path.exists():
        return boxes, ["missing_label"]
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            errors.append(f"bad_columns:{line_no}")
            continue
        try:
            class_id = int(float(parts[0]))
            x, y, w, h = [float(value) for value in parts[1:5]]
        except ValueError:
            errors.append(f"bad_number:{line_no}")
            continue
        if not (0 <= class_id < class_count):
            errors.append(f"bad_class:{line_no}:{class_id}")
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            errors.append(f"bad_box:{line_no}")
            continue
        boxes.append((class_id, w * h))
    return boxes, errors


def audit_dataset(args: argparse.Namespace) -> dict[str, Any]:
    data_yaml = args.data_yaml.resolve()
    payload = _read_yaml(data_yaml)
    dataset_root = Path(payload.get("path", data_yaml.parent))
    class_names = [str(name) for name in payload["names"]]
    splits: dict[str, Any] = {}
    review_candidates: list[dict[str, Any]] = []

    for split in args.splits:
        split_source = _resolve_path(dataset_root, str(payload[split]))
        images = _iter_images(split_source)
        unique_images = [Path(value) for value in dict.fromkeys(str(path) for path in images)]
        image_counts: Counter[int] = Counter()
        box_counts: Counter[int] = Counter()
        small_counts: Counter[int] = Counter()
        tiny_counts: Counter[int] = Counter()
        area_by_class: dict[int, list[float]] = defaultdict(list)
        empty_images = 0
        missing_labels = 0
        invalid_labels = 0

        for image_path in unique_images:
            label_path = _label_path_for_image(image_path)
            boxes, errors = _parse_label(label_path, len(class_names))
            if "missing_label" in errors:
                missing_labels += 1
            if errors:
                invalid_labels += 1
                review_candidates.append({"split": split, "image": str(image_path), "label": str(label_path), "errors": errors})
            if not boxes:
                empty_images += 1
            class_ids = {class_id for class_id, _area in boxes}
            for class_id in class_ids:
                image_counts[class_id] += 1
            for class_id, area in boxes:
                box_counts[class_id] += 1
                area_by_class[class_id].append(area)
                if area < args.small_area:
                    small_counts[class_id] += 1
                if area < args.tiny_area:
                    tiny_counts[class_id] += 1
                    if split == "train":
                        review_candidates.append(
                            {
                                "split": split,
                                "image": str(image_path),
                                "label": str(label_path),
                                "class": class_names[class_id],
                                "reason": "tiny_box_review",
                                "area": area,
                            }
                        )

        per_class = []
        for class_id, class_name in enumerate(class_names):
            areas = area_by_class[class_id]
            per_class.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "image_count": image_counts[class_id],
                    "box_count": box_counts[class_id],
                    "small_box_count": small_counts[class_id],
                    "tiny_box_count": tiny_counts[class_id],
                    "median_area": statistics.median(areas) if areas else 0.0,
                }
            )
        splits[split] = {
            "source": str(split_source),
            "rows": len(images),
            "unique_images": len(unique_images),
            "empty_images": empty_images,
            "missing_labels": missing_labels,
            "invalid_label_files": invalid_labels,
            "per_class": per_class,
        }

    review_path = args.output.with_suffix(".review_candidates.json")
    review_path.write_text(json.dumps(review_candidates[: args.max_review], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "data_yaml": str(data_yaml),
        "small_area": args.small_area,
        "tiny_area": args.tiny_area,
        "splits": splits,
        "review_candidates": str(review_path),
        "review_candidate_count_capped": min(len(review_candidates), args.max_review),
        "review_candidate_count_total": len(review_candidates),
        "note": "This audit is read-only. It does not edit labels or images.",
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only audit for YOLO detection datasets.")
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--small-area", type=float, default=0.01)
    parser.add_argument("--tiny-area", type=float, default=0.003)
    parser.add_argument("--max-review", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    report = audit_dataset(parse_args())
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
