from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"YAML must be a mapping: {path}")
    return payload


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_lines(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def load_names(payload: dict[str, Any]) -> list[str]:
    names = payload.get("names")
    if isinstance(names, dict):
        return [str(names[i]) for i in sorted(names)]
    if isinstance(names, list):
        return [str(item) for item in names]
    raise ValueError("data yaml must contain names")


def label_path(dataset_root: Path, image_row: str) -> Path:
    image_path = Path(image_row)
    return dataset_root / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def labels_for(dataset_root: Path, image_row: str) -> set[int]:
    path = label_path(dataset_root, image_row)
    labels: set[int] = set()
    if not path.exists():
        return labels
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        try:
            labels.add(int(float(parts[0])))
        except ValueError:
            continue
    return labels


def parse_focus_repeats(spec: str) -> dict[str, int]:
    repeats: dict[str, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"repeat spec must be Class:repeat, got {item!r}")
        name, value = item.rsplit(":", 1)
        repeats[name.strip()] = int(value)
    return repeats


def build_split(
    *,
    source_yaml: Path,
    base_unique_train: Path,
    focus_repeats: dict[str, int],
    output_prefix: str,
) -> dict[str, Any]:
    payload = read_yaml(source_yaml)
    names = load_names(payload)
    dataset_root = Path(str(payload["path"]))
    source_rows = read_lines(Path(str(payload["train"])))
    base_unique_rows = list(dict.fromkeys(read_lines(base_unique_train)))
    val_rows = read_lines(Path(str(payload["val"])))
    test_rows = read_lines(Path(str(payload["test"])))
    holdout_stems = {Path(row).stem for row in val_rows + test_rows}

    focus_ids: dict[int, str] = {}
    for class_name in focus_repeats:
        if class_name not in names:
            raise ValueError(f"Unknown class {class_name!r}; available={names}")
        focus_ids[names.index(class_name)] = class_name

    per_class_rows: dict[str, list[str]] = {class_name: [] for class_name in focus_repeats}
    per_image_extra_repeat: dict[str, int] = {}
    per_image_classes: dict[str, list[str]] = {}
    for row in base_unique_rows:
        if Path(row).stem in holdout_stems:
            continue
        labels = labels_for(dataset_root, row)
        matched_classes = [class_name for class_id, class_name in focus_ids.items() if class_id in labels]
        if not matched_classes:
            continue
        for class_name in matched_classes:
            per_class_rows[class_name].append(row)
        # Use max repeat per image to avoid excessive duplicate stacking when classes co-occur.
        repeat = max(focus_repeats[class_name] for class_name in matched_classes)
        per_image_extra_repeat[row] = max(per_image_extra_repeat.get(row, 0), repeat)
        per_image_classes[row] = matched_classes

    output_rows = list(source_rows)
    for row, repeat in per_image_extra_repeat.items():
        output_rows.extend([row] * max(0, repeat))

    output_train = source_yaml.parent / f"{output_prefix}_train.txt"
    output_yaml = source_yaml.parent / f"data_{output_prefix}.yaml"
    output_summary = source_yaml.parent / f"{output_prefix}_summary.json"
    write_lines(output_train, output_rows)

    data_payload = {
        key: payload[key]
        for key in (
            "path",
            "val",
            "test",
            "roi_crop",
            "roi_crop_prob",
            "roi_crop_margin",
            "roi_min_area_ratio",
            "nc",
            "names",
        )
        if key in payload
    }
    data_payload["train"] = str(output_train)
    data_payload["multi_lesion_focus"] = {
        "source_yaml": str(source_yaml),
        "base_unique_train": str(base_unique_train),
        "focus_repeats": focus_repeats,
        "base_rows": len(source_rows),
        "base_unique_images": len(base_unique_rows),
        "focus_unique_images_by_class": {k: len(v) for k, v in per_class_rows.items()},
        "combined_focus_unique_images": len(per_image_extra_repeat),
        "added_rows": len(output_rows) - len(source_rows),
        "output_rows": len(output_rows),
        "output_unique_images": len(dict.fromkeys(output_rows)),
        "strategy": "multi-weak-class real-positive replay; keep all 14-class labels and detector head unchanged",
        "note": "Validation/test unchanged; real existing images only; per-image repeat uses max class repeat to avoid over-stacking.",
    }
    output_yaml.write_text(yaml.safe_dump(data_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    output_summary.write_text(json.dumps(data_payload["multi_lesion_focus"], ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "output_yaml": str(output_yaml),
        "output_train": str(output_train),
        **data_payload["multi_lesion_focus"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data-yaml", required=True)
    parser.add_argument("--base-unique-train", required=True)
    parser.add_argument("--focus-repeats", required=True)
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    summary = build_split(
        source_yaml=Path(args.source_data_yaml).resolve(),
        base_unique_train=Path(args.base_unique_train).resolve(),
        focus_repeats=parse_focus_repeats(args.focus_repeats),
        output_prefix=args.output_prefix,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
