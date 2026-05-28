from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(r"C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1")
DEFAULT_OUT = PROJECT_ROOT / "configs" / "data_splits" / "yolo_combined_14class_pointer_20260526"

NAMES = [
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Consolidation",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
    "Pleural effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
]


def iter_images(image_dir: Path) -> Iterable[Path]:
    for suffix in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
        yield from image_dir.glob(suffix)


def label_path_for(source_root: Path, image_path: Path, split: str) -> Path:
    return source_root / "labels" / split / f"{image_path.stem}.txt"


def parse_label_file(label_path: Path) -> list[int]:
    classes: list[int] = []
    if not label_path.exists():
        return classes
    try:
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            try:
                cls_id = int(float(parts[0]))
            except ValueError:
                continue
            if 0 <= cls_id < len(NAMES):
                classes.append(cls_id)
    except OSError:
        return classes
    return classes


def write_list(path: Path, images: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(p) for p in images) + ("\n" if images else ""), encoding="utf-8")


def prepare(source_root: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, object] = {
        "source_root": str(source_root),
        "out_dir": str(out_dir),
        "splits": {},
        "names": NAMES,
    }

    split_lists: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        image_dir = source_root / "images" / split
        images = sorted(iter_images(image_dir))
        class_counter: Counter[int] = Counter()
        positive_images = 0
        missing_labels = 0
        empty_labels = 0
        invalid_label_refs = 0

        for image_path in images:
            label_path = label_path_for(source_root, image_path, split)
            if not label_path.exists():
                missing_labels += 1
                continue
            classes = parse_label_file(label_path)
            if not classes:
                empty_labels += 1
                continue
            positive_images += 1
            class_counter.update(classes)

        list_path = out_dir / f"{split}_images.txt"
        write_list(list_path, images)
        split_lists[split] = list_path
        stats["splits"][split] = {
            "images": len(images),
            "positive_images": positive_images,
            "missing_labels_treated_as_negative": missing_labels,
            "empty_labels": empty_labels,
            "boxes_per_class": {str(i): int(class_counter.get(i, 0)) for i in range(len(NAMES))},
            "class_names": {str(i): NAMES[i] for i in range(len(NAMES))},
            "invalid_label_refs": invalid_label_refs,
            "list_file": str(list_path),
        }

    data_yaml = {
        "path": str(source_root),
        "train": str(split_lists["train"]),
        "val": str(split_lists["val"]),
        "test": str(split_lists["test"]),
        "nc": len(NAMES),
        "names": NAMES,
    }
    data_yaml_path = out_dir / "data_14class_pointer.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return data_yaml_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    data_yaml = prepare(args.source_root, args.out_dir)
    print(f"[OK] data_yaml={data_yaml}")
    print(f"[OK] summary={args.out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
