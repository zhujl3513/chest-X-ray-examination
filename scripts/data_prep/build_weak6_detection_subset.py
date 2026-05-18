from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


WEAK6_CLASSES = [
    "Atelectasis",
    "Calcification",
    "Consolidation",
    "Other lesion",
    "Pleural thickening",
    "Pulmonary fibrosis",
]


def read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML: {path}")
    return payload


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index, part in enumerate(parts):
        if part.lower() == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Cannot infer label path from image path: {image_path}")


def read_list(path: Path) -> list[Path]:
    result: list[Path] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        result.append(Path(line))
    return result


def parse_label(label_path: Path) -> list[tuple[int, str, str, str, str]]:
    if not label_path.exists():
        return []
    rows: list[tuple[int, str, str, str, str]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(float(parts[0]))
        except ValueError:
            continue
        rows.append((class_id, parts[1], parts[2], parts[3], parts[4]))
    return rows


def link_or_copy(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    if mode == "copy":
        shutil.copy2(source, target)
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def unique_by_path(paths: list[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def sample_train_images(
    images: list[Path],
    labels_by_image: dict[Path, list[tuple[int, str, str, str, str]]],
    selected_original_ids: set[int],
    *,
    max_images: int,
    seed: int,
) -> list[Path]:
    positives_by_class: dict[int, list[Path]] = defaultdict(list)
    negative_images: list[Path] = []
    for image_path in images:
        rows = labels_by_image.get(image_path, [])
        selected_ids = {row[0] for row in rows if row[0] in selected_original_ids}
        if selected_ids:
            for class_id in selected_ids:
                positives_by_class[class_id].append(image_path)
        else:
            negative_images.append(image_path)
    rng = random.Random(seed)
    for value in positives_by_class.values():
        rng.shuffle(value)
    rng.shuffle(negative_images)
    if max_images <= 0:
        ordered = []
        for class_id in sorted(positives_by_class):
            ordered.extend(positives_by_class[class_id])
        ordered.extend(negative_images)
        return unique_by_path(ordered)

    selected: list[Path] = []
    selected_keys: set[str] = set()
    positive_budget = max(1, int(round(max_images * 0.9)))
    per_class_quota = max(1, positive_budget // max(1, len(selected_original_ids)))
    for class_id in sorted(selected_original_ids):
        for image_path in positives_by_class.get(class_id, [])[:per_class_quota]:
            key = str(image_path).lower()
            if key not in selected_keys:
                selected.append(image_path)
                selected_keys.add(key)

    cursor = 0
    class_ids = sorted(selected_original_ids)
    while len(selected) < positive_budget and class_ids:
        progressed = False
        for class_id in class_ids:
            bucket = positives_by_class.get(class_id, [])
            if cursor < len(bucket):
                image_path = bucket[cursor]
                key = str(image_path).lower()
                if key not in selected_keys:
                    selected.append(image_path)
                    selected_keys.add(key)
                    progressed = True
                    if len(selected) >= positive_budget:
                        break
        cursor += 1
        if not progressed:
            break

    negative_budget = max_images - len(selected)
    if negative_budget > 0:
        for image_path in negative_images:
            key = str(image_path).lower()
            if key in selected_keys:
                continue
            selected.append(image_path)
            selected_keys.add(key)
            if len(selected) >= max_images:
                break
    return selected[:max_images]


def materialize_split(
    *,
    split_name: str,
    images: list[Path],
    output_root: Path,
    original_to_new_id: dict[int, int],
    link_mode: str,
) -> dict[str, Any]:
    image_output_dir = output_root / "images" / split_name
    label_output_dir = output_root / "labels" / split_name
    list_path = output_root / f"{split_name}.txt"
    class_counter: Counter[int] = Counter()
    positive_images = 0
    empty_images = 0
    written_images: list[str] = []
    for index, image_path in enumerate(images, start=1):
        if not image_path.exists():
            continue
        target_name = f"{index:06d}_{image_path.name}"
        target_image = image_output_dir / target_name
        target_label = label_output_dir / f"{Path(target_name).stem}.txt"
        rows = parse_label(label_path_for_image(image_path))
        remapped_lines: list[str] = []
        for row in rows:
            original_id = row[0]
            if original_id not in original_to_new_id:
                continue
            class_counter[original_to_new_id[original_id]] += 1
            remapped_lines.append(" ".join([str(original_to_new_id[original_id]), *row[1:]]))
        if remapped_lines:
            positive_images += 1
        else:
            empty_images += 1
        link_or_copy(image_path, target_image, link_mode)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        target_label.write_text("\n".join(remapped_lines) + ("\n" if remapped_lines else ""), encoding="utf-8")
        written_images.append(str(target_image.resolve()))
        if index % 500 == 0:
            print(json.dumps({"stage": "weak6_materialize_progress", "split": split_name, "processed": index, "written": len(written_images)}, ensure_ascii=False), flush=True)
    list_path.write_text("\n".join(written_images) + ("\n" if written_images else ""), encoding="utf-8")
    return {
        "split": split_name,
        "list": str(list_path.resolve()),
        "images": len(written_images),
        "positive_images": positive_images,
        "empty_images": empty_images,
        "boxes_by_new_class_id": {str(key): value for key, value in sorted(class_counter.items())},
    }


def build_subset(args: argparse.Namespace) -> dict[str, Any]:
    source_yaml = Path(args.source_yaml)
    source = read_yaml(source_yaml)
    names = [str(item) for item in source.get("names", [])]
    missing = [name for name in args.classes if name not in names]
    if missing:
        raise ValueError(f"Missing classes in source YAML: {missing}")
    original_ids = [names.index(name) for name in args.classes]
    original_to_new_id = {original_id: new_id for new_id, original_id in enumerate(original_ids)}
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    source_train = read_list(Path(source["train"]))
    source_val = read_list(Path(source["val"]))
    source_test = read_list(Path(source["test"]))
    print(json.dumps({"stage": "weak6_source_lists_loaded", "train": len(source_train), "val": len(source_val), "test": len(source_test)}, ensure_ascii=False), flush=True)
    labels_by_train_image = {image: parse_label(label_path_for_image(image)) for image in source_train}
    print(json.dumps({"stage": "weak6_train_labels_loaded", "images": len(labels_by_train_image)}, ensure_ascii=False), flush=True)
    selected_train = sample_train_images(
        source_train,
        labels_by_train_image,
        set(original_ids),
        max_images=int(args.max_train_images),
        seed=int(args.seed),
    )
    print(json.dumps({"stage": "weak6_train_sampling_done", "selected_train": len(selected_train)}, ensure_ascii=False), flush=True)
    selected_val = unique_by_path(source_val)
    selected_test = unique_by_path(source_test)

    split_summaries = {
        "train": materialize_split(
            split_name="train",
            images=selected_train,
            output_root=output_root,
            original_to_new_id=original_to_new_id,
            link_mode=args.link_mode,
        ),
        "val": materialize_split(
            split_name="val",
            images=selected_val,
            output_root=output_root,
            original_to_new_id=original_to_new_id,
            link_mode=args.link_mode,
        ),
        "test": materialize_split(
            split_name="test",
            images=selected_test,
            output_root=output_root,
            original_to_new_id=original_to_new_id,
            link_mode=args.link_mode,
        ),
    }
    data_yaml = {
        "path": str(output_root.resolve()),
        "train": str((output_root / "train.txt").resolve()),
        "val": str((output_root / "val.txt").resolve()),
        "test": str((output_root / "test.txt").resolve()),
        "roi_crop": True,
        "roi_crop_prob": 1.0,
        "roi_crop_margin": 0.08,
        "roi_min_area_ratio": 0.35,
        "nc": len(args.classes),
        "names": list(args.classes),
        "weak6_remap": {
            "source_yaml": str(source_yaml.resolve()),
            "source_names": names,
            "original_to_new_id": {str(key): value for key, value in original_to_new_id.items()},
            "classes": list(args.classes),
            "max_train_images": int(args.max_train_images),
            "seed": int(args.seed),
            "link_mode": args.link_mode,
            "note": "Real images only. Labels are filtered to weak6 classes and remapped to 0..5 for a true weak-class detector head.",
        },
    }
    data_yaml_path = Path(args.output_yaml)
    data_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = {
        "data_yaml": str(data_yaml_path.resolve()),
        "output_root": str(output_root.resolve()),
        "source_yaml": str(source_yaml.resolve()),
        "classes": list(args.classes),
        "original_ids": original_ids,
        "original_to_new_id": {str(key): value for key, value in original_to_new_id.items()},
        "splits": split_summaries,
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a real weak-6-class YOLO detection subset with class-id remapping.")
    parser.add_argument("--source-yaml", default=r"E:\biyesheji\configs\data_splits\data_patientfix_20260423_patientfix.yaml")
    parser.add_argument("--output-root", default=r"C:\Users\46523\Desktop\datasets\yolo_weak6_detection_20260503")
    parser.add_argument("--output-yaml", default=r"E:\biyesheji\configs\data_splits\data_patientfix_20260503_weak6_remap.yaml")
    parser.add_argument("--summary-json", default=r"E:\biyesheji\configs\data_splits\patientfix_20260503_weak6_remap_summary.json")
    parser.add_argument("--classes", nargs="+", default=WEAK6_CLASSES)
    parser.add_argument("--max-train-images", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=5303)
    parser.add_argument("--link-mode", choices=["hardlink", "copy"], default="hardlink")
    return parser.parse_args()


def main() -> None:
    summary = build_subset(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
