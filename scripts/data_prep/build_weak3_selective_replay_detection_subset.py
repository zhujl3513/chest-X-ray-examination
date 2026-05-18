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


WEAK3_CLASSES = [
    "Other lesion",
    "Atelectasis",
    "Pleural thickening",
]

# Gentler replay than the older posheavy line:
# prioritize Other lesion first, then Atelectasis, while keeping Pleural thickening near-natural.
COMBO_REPEAT_POLICY = {
    ("Other lesion",): 4,
    ("Other lesion", "Atelectasis"): 5,
    ("Other lesion", "Atelectasis", "Pleural thickening"): 4,
    ("Other lesion", "Pleural thickening"): 3,
    ("Atelectasis",): 3,
    ("Atelectasis", "Pleural thickening"): 2,
    ("Pleural thickening",): 1,
}


def read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML: {path}")
    return payload


def read_list(path: Path) -> list[Path]:
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index, part in enumerate(parts):
        if part.lower() == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Cannot infer label path from image path: {image_path}")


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


def combo_for_rows(rows: list[tuple[int, str, str, str, str]], class_names: list[str]) -> tuple[str, ...]:
    names = sorted({class_names[row[0]] for row in rows if 0 <= row[0] < len(class_names)})
    return tuple(names)


def build_replayed_train_images(
    images: list[Path],
    *,
    class_names: list[str],
    negative_count: int,
    seed: int,
) -> tuple[list[Path], dict[str, Any]]:
    rng = random.Random(seed)
    positive_by_combo: dict[tuple[str, ...], list[Path]] = defaultdict(list)
    negatives: list[Path] = []
    for image_path in images:
        rows = parse_label(label_path_for_image(image_path))
        combo = combo_for_rows(rows, class_names)
        if combo:
            positive_by_combo[combo].append(image_path)
        else:
            negatives.append(image_path)

    for bucket in positive_by_combo.values():
        rng.shuffle(bucket)
    rng.shuffle(negatives)

    materialized_train: list[Path] = []
    replay_summary: dict[str, Any] = {}
    for combo, bucket in sorted(positive_by_combo.items(), key=lambda item: (len(item[0]), item[0])):
        repeat_factor = int(COMBO_REPEAT_POLICY.get(combo, 1))
        for image_path in bucket:
            materialized_train.extend([image_path] * repeat_factor)
        replay_summary[str(combo)] = {
            "unique_images": len(bucket),
            "repeat_factor": repeat_factor,
            "materialized_images": len(bucket) * repeat_factor,
        }

    sampled_negatives = negatives[: max(0, int(negative_count))]
    materialized_train.extend(sampled_negatives)
    rng.shuffle(materialized_train)
    return materialized_train, {
        "positive_unique_images": sum(len(bucket) for bucket in positive_by_combo.values()),
        "negative_unique_images_available": len(negatives),
        "negative_images_sampled": len(sampled_negatives),
        "replay_summary": replay_summary,
        "materialized_train_images": len(materialized_train),
    }


def materialize_split(
    *,
    split_name: str,
    images: list[Path],
    output_root: Path,
    link_mode: str,
) -> dict[str, Any]:
    image_output_dir = output_root / "images" / split_name
    label_output_dir = output_root / "labels" / split_name
    list_path = output_root / f"{split_name}.txt"
    class_counter: Counter[int] = Counter()
    image_presence_counter: Counter[int] = Counter()
    positive_images = 0
    empty_images = 0
    written_images: list[str] = []

    for index, image_path in enumerate(images, start=1):
        if not image_path.exists():
            continue
        target_name = f"{index:06d}_{image_path.stem}{image_path.suffix}"
        target_image = image_output_dir / target_name
        target_label = label_output_dir / f"{Path(target_name).stem}.txt"
        rows = parse_label(label_path_for_image(image_path))
        remapped_lines: list[str] = []
        present_ids: set[int] = set()
        for row in rows:
            class_id = row[0]
            if class_id < 0:
                continue
            class_counter[class_id] += 1
            present_ids.add(class_id)
            remapped_lines.append(" ".join([str(class_id), *row[1:]]))
        for class_id in present_ids:
            image_presence_counter[class_id] += 1
        if remapped_lines:
            positive_images += 1
        else:
            empty_images += 1
        link_or_copy(image_path, target_image, link_mode)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        target_label.write_text("\n".join(remapped_lines) + ("\n" if remapped_lines else ""), encoding="utf-8")
        written_images.append(str(target_image.resolve()))
        if index % 500 == 0:
            print(
                json.dumps(
                    {"stage": "weak3_selective_replay_materialize_progress", "split": split_name, "processed": index},
                    ensure_ascii=False,
                ),
                flush=True,
            )

    list_path.write_text("\n".join(written_images) + ("\n" if written_images else ""), encoding="utf-8")
    return {
        "split": split_name,
        "list": str(list_path.resolve()),
        "images": len(written_images),
        "positive_images": positive_images,
        "empty_images": empty_images,
        "boxes_by_new_class_id": {str(key): value for key, value in sorted(class_counter.items())},
        "image_presence_by_new_class_id": {str(key): value for key, value in sorted(image_presence_counter.items())},
    }


def build_subset(args: argparse.Namespace) -> dict[str, Any]:
    source_yaml = Path(args.source_yaml)
    source = read_yaml(source_yaml)
    class_names = [str(item) for item in source["names"]]
    if class_names != WEAK3_CLASSES:
        raise ValueError(f"Expected weak3 source names {WEAK3_CLASSES}, got {class_names}")

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    train_images = read_list(Path(source["train"]))
    val_images = read_list(Path(source["val"]))
    test_images = read_list(Path(source["test"]))
    replayed_train_images, sampling_summary = build_replayed_train_images(
        train_images,
        class_names=class_names,
        negative_count=int(args.negative_count),
        seed=int(args.seed),
    )
    print(json.dumps({"stage": "weak3_selective_replay_sampling_done", **sampling_summary}, ensure_ascii=False), flush=True)

    split_summaries = {
        "train": materialize_split(
            split_name="train",
            images=replayed_train_images,
            output_root=output_root,
            link_mode=args.link_mode,
        ),
        "val": materialize_split(
            split_name="val",
            images=val_images,
            output_root=output_root,
            link_mode=args.link_mode,
        ),
        "test": materialize_split(
            split_name="test",
            images=test_images,
            output_root=output_root,
            link_mode=args.link_mode,
        ),
    }

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": str((output_root / "train.txt").resolve()),
        "val": str((output_root / "val.txt").resolve()),
        "test": str((output_root / "test.txt").resolve()),
        "nc": len(class_names),
        "names": class_names,
        "weak3_selective_replay": {
            "source_yaml": str(source_yaml.resolve()),
            "negative_count": int(args.negative_count),
            "seed": int(args.seed),
            "link_mode": args.link_mode,
            "replay_policy": {str(key): value for key, value in COMBO_REPEAT_POLICY.items()},
            "note": "Real images only. Full-image weak3 selective replay focused on Other lesion and Atelectasis, with moderated background retention and no ROI crops.",
        },
    }
    output_yaml = Path(args.output_yaml)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")

    summary = {
        "data_yaml": str(output_yaml.resolve()),
        "output_root": str(output_root.resolve()),
        "source_yaml": str(source_yaml.resolve()),
        "classes": class_names,
        "sampling_summary": sampling_summary,
        "splits": split_summaries,
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a real-image weak3 selective replay dataset.")
    parser.add_argument("--source-yaml", default=r"E:\biyesheji\configs\data_splits\data_patientfix_20260503_weak3_remap.yaml")
    parser.add_argument("--output-root", default=r"C:\Users\46523\Desktop\datasets\yolo_weak3_selective_replay_20260505")
    parser.add_argument("--output-yaml", default=r"E:\biyesheji\configs\data_splits\data_patientfix_20260505_weak3_selective_replay.yaml")
    parser.add_argument("--summary-json", default=r"E:\biyesheji\configs\data_splits\patientfix_20260505_weak3_selective_replay_summary.json")
    parser.add_argument("--negative-count", type=int, default=1100)
    parser.add_argument("--seed", type=int, default=53055)
    parser.add_argument("--link-mode", choices=["hardlink", "copy"], default="hardlink")
    return parser.parse_args()


def main() -> None:
    summary = build_subset(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
