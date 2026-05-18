from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class StageDef:
    stage_index: int
    stage_name: str
    targets: list[str]
    target_repeat: int = 2
    background_extra: int = 120
    replay_source: str = "source_rows"
    # If True, further filter positives to those that contain at least one "small" box.
    tiny_only: bool = False
    small_box_area_ratio_threshold: float = 0.015


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"YAML 必须是字典结构: {path}")
    return payload


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"找不到列表文件: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _yolo_label_path(dataset_root: Path, image_path: Path) -> Path:
    # Expected layout: {root}/images/{split}/{name}.jpg and {root}/labels/{split}/{name}.txt
    split_name = image_path.parent.name
    return dataset_root / "labels" / split_name / f"{image_path.stem}.txt"


def _parse_yolo_labels(label_path: Path) -> list[tuple[int, float]]:
    """
    Returns: list of (class_id, area_ratio) for each box.
    area_ratio uses normalized coordinates: (w*h)
    """
    if not label_path.exists():
        return []
    out: list[tuple[int, float]] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        w = float(parts[3])
        h = float(parts[4])
        out.append((class_id, max(w, 0.0) * max(h, 0.0)))
    return out


def _resolve_images_list(dataset_root: Path, train_value: str) -> list[str]:
    """
    Ultralytics YOLO-style:
      - train can be a txt list
      - or a directory with images
    We only implement those two.
    """
    train_path = Path(train_value)
    if not train_path.is_absolute():
        train_path = dataset_root / train_path

    if train_path.is_file():
        return _read_lines(train_path)
    if train_path.is_dir():
        # Collect files by suffix
        files = []
        for p in train_path.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                files.append(str(p))
        if not files:
            raise RuntimeError(f"目录没有找到可用图片: {train_path}")
        return sorted(files)
    raise FileNotFoundError(f"无法解析 train: {train_value} -> {train_path}")


def _default_stages() -> list[StageDef]:
    # Mirrors existing repo curriculum splits in configs/data_splits/curriculum_replay_20260429/
    return [
        StageDef(
            stage_index=1,
            stage_name="stage1_anchor_strong",
            targets=["Cardiomegaly", "Aortic enlargement"],
            target_repeat=2,
            background_extra=120,
        ),
        StageDef(
            stage_index=2,
            stage_name="stage2_global_recall",
            targets=["Lung Opacity", "Infiltration", "Pleural effusion", "Pulmonary fibrosis", "ILD"],
            target_repeat=2,
            background_extra=120,
        ),
        StageDef(
            stage_index=3,
            stage_name="stage3_tiny_localize",
            targets=["Nodule/Mass", "Pleural thickening", "Calcification"],
            target_repeat=3,
            background_extra=120,
            tiny_only=True,
            small_box_area_ratio_threshold=0.015,
        ),
        StageDef(
            stage_index=4,
            stage_name="stage4_rare_noise",
            targets=["Pneumothorax", "Atelectasis", "Consolidation", "Other lesion"],
            target_repeat=3,
            background_extra=120,
        ),
    ]


def build_stage_train_list(
    *,
    dataset_root: Path,
    dataset_names: list[str],
    base_rows: list[str],
    stage: StageDef,
    seed: int,
) -> list[str]:
    # Map class names -> YOLO class_id
    name_to_id = {n: i for i, n in enumerate(dataset_names)}
    missing = [t for t in stage.targets if t not in name_to_id]
    if missing:
        raise ValueError(f"stage={stage.stage_name} targets 在数据集中不存在: {missing}")
    target_ids = {name_to_id[t] for t in stage.targets}

    rng = random.Random(seed + stage.stage_index * 1000)

    # Cache label parsing per unique image path
    unique_rows = list(dict.fromkeys(base_rows))
    image_pos: dict[str, bool] = {}
    image_tiny_pos: dict[str, bool] = {}
    for row in unique_rows:
        image_path = Path(row)
        label_path = _yolo_label_path(dataset_root, image_path)
        labels = _parse_yolo_labels(label_path)
        has_target = any(class_id in target_ids for class_id, _ in labels)
        has_target_small = False
        if labels:
            for class_id, area_ratio in labels:
                if class_id in target_ids and area_ratio <= stage.small_box_area_ratio_threshold:
                    has_target_small = True
                    break
        image_pos[row] = has_target
        image_tiny_pos[row] = has_target_small

    def is_positive(row: str) -> bool:
        if not image_pos.get(row, False):
            return False
        if stage.tiny_only:
            return bool(image_tiny_pos.get(row, False))
        return True

    positives: list[str] = []
    negatives: list[str] = []
    for row in unique_rows:
        if is_positive(row):
            positives.append(row)
        else:
            negatives.append(row)

    # Replay policy:
    # - keep the original base_rows as "full labels pool" (including any rebalancing duplicates already present)
    # - for each positive row occurrence in base_rows: multiply by target_repeat
    # - then add extra background images (sampled from negatives) once each
    stage_rows: list[str] = []
    for row in base_rows:
        if is_positive(row):
            stage_rows.extend([row] * int(max(stage.target_repeat, 1)))
        else:
            stage_rows.append(row)

    if stage.background_extra > 0:
        if not negatives:
            raise RuntimeError(f"stage={stage.stage_name}: negatives 为空，无法补 background_extra={stage.background_extra}")
        chosen = [negatives[i % len(negatives)] for i in range(stage.background_extra)]
        # Shuffle to avoid any systematic ordering effect
        rng.shuffle(chosen)
        stage_rows.extend(chosen)

    return stage_rows


def parse_stage_defs(stages_json_path: str | None) -> list[StageDef]:
    if stages_json_path is None:
        return _default_stages()
    payload = json.loads(Path(stages_json_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("stages_json 必须是 list[object]")
    stages: list[StageDef] = []
    for item in payload:
        stages.append(
            StageDef(
                stage_index=int(item["stage_index"]),
                stage_name=str(item["stage_name"]),
                targets=[str(x) for x in item.get("targets", [])],
                target_repeat=int(item.get("target_repeat", 2)),
                background_extra=int(item.get("background_extra", 120)),
                replay_source=str(item.get("replay_source", "source_rows")),
                tiny_only=bool(item.get("tiny_only", False)),
                small_box_area_ratio_threshold=float(item.get("small_box_area_ratio_threshold", 0.015)),
            )
        )
    return stages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data-yaml", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42814)
    parser.add_argument("--stages-json", default=None, help="可选：自定义 stage 定义 JSON 文件路径")
    args = parser.parse_args()

    source_yaml_path = Path(args.source_data_yaml).resolve()
    dataset_payload = _read_yaml(source_yaml_path)
    dataset_root = Path(dataset_payload.get("path", source_yaml_path.parent)).resolve()
    dataset_names = list(dataset_payload.get("names") or [])
    if not dataset_names:
        raise ValueError(f"{source_yaml_path} 缺少 names")

    train_value = dataset_payload.get("train")
    if not train_value:
        raise ValueError(f"{source_yaml_path} 缺少 train 字段")

    base_rows = _resolve_images_list(dataset_root, str(train_value))

    stages = parse_stage_defs(args.stages_json)
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "source_data_yaml": str(source_yaml_path),
        "dataset_root": str(dataset_root),
        "output_dir": str(out_root),
        "stages": [],
    }

    for stage in stages:
        stage_rows = build_stage_train_list(
            dataset_root=dataset_root,
            dataset_names=dataset_names,
            base_rows=base_rows,
            stage=stage,
            seed=args.seed,
        )
        out_train_txt = out_root / f"{source_yaml_path.stem}_{stage.stage_name}_train.txt"
        _write_lines(out_train_txt, stage_rows)
        manifest["stages"].append(
            {
                "stage_index": stage.stage_index,
                "stage_name": stage.stage_name,
                "train_txt": str(out_train_txt),
                "rows": len(stage_rows),
                "targets": stage.targets,
                "target_repeat": stage.target_repeat,
                "background_extra": stage.background_extra,
                "tiny_only": stage.tiny_only,
                "small_box_area_ratio_threshold": stage.small_box_area_ratio_threshold,
            }
        )
        print(f"[stage {stage.stage_index}] {stage.stage_name}: wrote {len(stage_rows)} lines -> {out_train_txt}")

    (out_root / "curriculum_replay_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

