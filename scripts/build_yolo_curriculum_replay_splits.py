from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


DEFAULT_STAGES = [
    {
        "name": "stage1_anchor_strong",
        "targets": ["Cardiomegaly", "Aortic enlargement"],
        "target_repeat": 2,
        "note": "Protect high-AP anchor classes before weak-class pressure.",
    },
    {
        "name": "stage2_global_recall",
        "targets": ["Lung Opacity", "Infiltration", "Pleural effusion", "Pulmonary fibrosis", "ILD"],
        "target_repeat": 2,
        "note": "Improve medium-frequency recall while retaining full global replay.",
    },
    {
        "name": "stage3_tiny_localize",
        "targets": ["Nodule/Mass", "Pleural thickening", "Calcification"],
        "target_repeat": 3,
        "note": "Tiny-object localization stage; all labels are preserved.",
    },
    {
        "name": "stage4_rare_noise",
        "targets": ["Pneumothorax", "Atelectasis", "Consolidation", "Other lesion"],
        "target_repeat": 3,
        "note": "Rare/noisy weak-class stage with full replay to limit forgetting.",
    },
]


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


def _classes_for_image(image_path: Path, class_count: int) -> set[int]:
    label_path = _label_path_for_image(image_path)
    if not label_path.exists():
        return set()
    class_ids: set[int] = set()
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
        except ValueError:
            continue
        if 0 <= class_id < class_count:
            class_ids.add(class_id)
    return class_ids


def _dedupe_keep_order(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    deduped: list[Path] = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def _parse_stage_json(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return DEFAULT_STAGES
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("--stages-json must contain a list")
    return payload


def build_curriculum(args: argparse.Namespace) -> dict[str, Any]:
    source_yaml = args.source_yaml.resolve()
    source_payload = _read_yaml(source_yaml)
    dataset_root = Path(source_payload.get("path", source_yaml.parent))
    class_names = [str(name) for name in source_payload["names"]]
    name_to_id = {name: index for index, name in enumerate(class_names)}

    train_source = _resolve_path(dataset_root, str(source_payload["train"]))
    source_train_rows = _iter_images(train_source)
    unique_train_images = _dedupe_keep_order(source_train_rows)
    class_by_image = {str(path): _classes_for_image(path, len(class_names)) for path in unique_train_images}
    bg_images = [path for path in unique_train_images if not class_by_image[str(path)]]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stages = _parse_stage_json(args.stages_json)
    rng = random.Random(args.seed)
    outputs: list[dict[str, Any]] = []

    for stage_index, stage in enumerate(stages, start=1):
        target_names = [str(name) for name in stage["targets"]]
        target_ids = []
        for name in target_names:
            if name not in name_to_id:
                raise ValueError(f"Unknown target class {name!r} in stage {stage.get('name')}")
            target_ids.append(name_to_id[name])
        target_repeat = max(int(stage.get("target_repeat", args.default_target_repeat)), 1)
        stage_name = str(stage.get("name") or f"stage{stage_index}")
        output_prefix = f"{args.prefix}_{stage_index:02d}_{stage_name}"
        output_train = args.output_dir / f"{output_prefix}_train.txt"
        output_yaml = args.output_dir / f"{output_prefix}.yaml"

        target_images = [
            path
            for path in unique_train_images
            if class_by_image[str(path)].intersection(target_ids)
        ]
        replay_rows = list(source_train_rows if args.replay_source == "source_rows" else unique_train_images)
        extra_rows: list[Path] = []
        if target_repeat > 1:
            for path in target_images:
                extra_rows.extend([path] * (target_repeat - 1))

        # Keep some explicit background in every stage even if source train rows are later changed.
        bg_extra: list[Path] = []
        if args.background_extra > 0 and bg_images:
            bg_extra = [rng.choice(bg_images) for _ in range(args.background_extra)]

        stage_rows = replay_rows + extra_rows + bg_extra
        output_train.write_text("\n".join(str(path) for path in stage_rows) + "\n", encoding="utf-8")

        output_payload = dict(source_payload)
        output_payload["train"] = str(output_train.resolve())
        output_payload["curriculum_replay"] = {
            "source_yaml": str(source_yaml),
            "stage_index": stage_index,
            "stage_name": stage_name,
            "targets": target_names,
            "target_repeat": target_repeat,
            "replay_source": args.replay_source,
            "background_extra": args.background_extra,
            "note": "Only train image list is changed. Full multi-class labels remain untouched.",
        }
        output_yaml.write_text(yaml.safe_dump(output_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

        target_counter: Counter[str] = Counter()
        for path in target_images:
            for class_id in class_by_image[str(path)].intersection(target_ids):
                target_counter[class_names[class_id]] += 1

        outputs.append(
            {
                "stage_index": stage_index,
                "stage_name": stage_name,
                "output_yaml": str(output_yaml.resolve()),
                "output_train": str(output_train.resolve()),
                "target_classes": target_names,
                "target_repeat": target_repeat,
                "source_train_rows": len(source_train_rows),
                "source_unique_images": len(unique_train_images),
                "stage_train_rows": len(stage_rows),
                "stage_unique_images": len(set(map(str, stage_rows))),
                "target_unique_images": len(target_images),
                "target_unique_images_by_class": dict(target_counter),
                "background_unique_images": len(bg_images),
                "note": stage.get("note", ""),
            }
        )

    summary = {
        "source_yaml": str(source_yaml),
        "source_train": str(train_source),
        "source_train_rows": len(source_train_rows),
        "source_unique_images": len(unique_train_images),
        "replay_source": args.replay_source,
        "background_extra": args.background_extra,
        "outputs": outputs,
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build YOLO curriculum+replay train lists without editing labels.")
    parser.add_argument("--source-yaml", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--prefix", default="curriculum_replay")
    parser.add_argument("--stages-json", type=Path, default=None)
    parser.add_argument("--replay-source", choices=["source_rows", "unique"], default="source_rows")
    parser.add_argument("--default-target-repeat", type=int, default=2)
    parser.add_argument("--background-extra", type=int, default=120)
    parser.add_argument("--seed", type=int, default=4401)
    return parser.parse_args()


def main() -> None:
    summary = build_curriculum(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
