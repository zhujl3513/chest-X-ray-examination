from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


yaml: Any = importlib.import_module("yaml")
PROJECT_ROOT = Path(__file__).resolve().parent
MEMORY_PATH = PROJECT_ROOT / "记忆.md"
RUNS_ROOT = PROJECT_ROOT / "runs" / "detect_rf_detr"
_RF_DETR_RESUME_METRICS_DIRS: set[str] = set()


def _configure_console_output() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _hash_config(config: dict[str, Any]) -> str:
    raw = json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _ensure_memory_file() -> None:
    if MEMORY_PATH.exists():
        return
    MEMORY_PATH.write_text("# 训练记忆\n", encoding="utf-8")


def _read_memory_text() -> str:
    _ensure_memory_file()
    return MEMORY_PATH.read_text(encoding="utf-8")


def _resolve_device(device: Any) -> str:
    requested = str(device)
    if requested.lower() == "auto":
        try:
            torch = __import__("torch")
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if requested.lower() == "cuda":
        try:
            torch = __import__("torch")
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return requested


def _preferred_pretrain_candidates(model_class_name: str) -> list[str]:
    normalized = str(model_class_name).strip().lower()
    candidate_map = {
        "rfdetrbase": ["rf-detr-base.pth", "rf-detr-base-coco.pth", "rf-detr-base-2.pth"],
        "rfdetrnano": ["rf-detr-nano.pth"],
        "rfdetrsmall": ["rf-detr-small.pth", "lwdetr_dinov2_small_o365_checkpoint.pth.xltd"],
        "rfdetrmedium": ["rf-detr-medium.pth"],
        "rfdetrlarge": ["rf-detr-large-2026.pth", "rf-detr-large.pth"],
        "rfdetrlargedeprecated": ["rf-detr-large.pth", "rf-detr-large-2026.pth"],
    }
    return candidate_map.get(normalized, [])


def _resolve_pretrain_weights(pretrain_weights: Any, model_class_name: str) -> str | None:
    if pretrain_weights is None:
        return None
    raw_value = str(pretrain_weights).strip()
    if not raw_value:
        return None
    candidate_path = Path(raw_value).expanduser()
    if candidate_path.is_dir():
        preferred_names = _preferred_pretrain_candidates(model_class_name)
        for preferred_name in preferred_names:
            preferred_path = candidate_path / preferred_name
            if preferred_path.exists():
                return str(preferred_path.resolve())
        available_files = sorted(path.name for path in candidate_path.iterdir() if path.is_file())
        raise FileNotFoundError(
            f"未在目录 {candidate_path} 中找到适用于 {model_class_name} 的预训练权重。"
            f"已查找: {preferred_names}。当前目录文件: {available_files}"
        )
    if candidate_path.exists():
        return str(candidate_path.resolve())
    return raw_value


def _append_memory_entry(
    *,
    config: dict[str, Any],
    stage: str,
    save_dir: Path,
    summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    _ensure_memory_file()
    lines = [
        f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | rf_detr_detection_{stage}",
        f"- run_name: {config['name']}",
        f"- save_dir: {save_dir}",
        f"- iteration_label: {config['iteration_label']}",
        f"- source_data_yaml: {config['source_data_yaml']}",
        f"- prepared_dataset_dir: {config['prepared_dataset_dir']}",
        f"- target_class_names: {config['target_class_names']}",
        f"- model_class: {config['model_class']}",
        f"- pretrain_weights: {config['pretrain_weights']}",
        f"- resolved_pretrain_weights: {config['resolved_pretrain_weights']}",
        f"- resume_checkpoint: {config.get('resolved_resume_checkpoint')}",
        f"- epochs/resolution/batch/grad_accum: {config['epochs']} / {config['resolution']} / {config['batch_size']} / {config['grad_accum_steps']}",
        f"- lr/lr_encoder/weight_decay: {config['lr']} / {config['lr_encoder']} / {config['weight_decay']}",
        f"- device: {config['device']}",
        f"- resolved_device: {config['resolved_device']}",
        f"- dataloader_workers/persistent/prefetch: {config['num_workers']} / {config['persistent_workers']} / {config['prefetch_factor']}",
        f"- repeat_policy(target/small/max): {config['target_image_repeat_factor']} / {config['small_box_repeat_factor']} / {config['max_repeat_factor']}",
    ]
    resume_metrics = config.get("resume_metrics_preservation")
    if isinstance(resume_metrics, dict):
        lines.append(f"- resume_metrics_preservation: {json.dumps(resume_metrics, ensure_ascii=False)}")
    if summary is not None:
        lines.append(f"- prepared_summary: {json.dumps(summary.get('prepared_summary', {}), ensure_ascii=False)}")
        lines.append(f"- best_path: {summary.get('best_path')}")
    if error:
        lines.append(f"- error: {error}")
    prefix = "" if not _read_memory_text().rstrip() else "\n"
    with MEMORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "\n".join(lines) + "\n")


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"配置文件格式错误: {path}")
    return payload


def _resolve_split_dir(root: Path, value: str) -> Path:
    split_path = Path(value)
    return split_path if split_path.is_absolute() else root / split_path


def _resolve_label_path(image_path: Path) -> Path:
    split_name = image_path.parent.name
    return image_path.parents[2] / "labels" / split_name / f"{image_path.stem}.txt"


def _parse_target_class_names(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _build_class_mapping(
    categories: list[dict[str, Any]],
    target_class_names: list[str],
) -> tuple[list[dict[str, Any]], dict[int, int], set[int]]:
    source_name_to_id = {str(category["name"]): int(category["id"]) for category in categories}
    if not target_class_names:
        class_id_map = {int(category["id"]): index + 1 for index, category in enumerate(categories)}
        selected_ids = set(class_id_map)
        remapped_categories = [{"id": mapped_id, "name": next(name for name, original_id in source_name_to_id.items() if original_id == source_id)} for source_id, mapped_id in class_id_map.items()]
        return remapped_categories, class_id_map, selected_ids
    missing = [name for name in target_class_names if name not in source_name_to_id]
    if missing:
        raise ValueError(f"目标类别不存在于数据集中: {missing}")
    remapped_categories = []
    class_id_map: dict[int, int] = {}
    selected_ids: set[int] = set()
    for new_id, class_name in enumerate(target_class_names, start=1):
        source_id = source_name_to_id[class_name]
        class_id_map[source_id] = new_id
        selected_ids.add(source_id)
        remapped_categories.append({"id": new_id, "name": class_name})
    return remapped_categories, class_id_map, selected_ids


def _to_uint8_image(array: np.ndarray) -> np.ndarray:
    image = np.asarray(array)
    if image.ndim == 3 and image.shape[0] in {1, 3} and image.shape[-1] not in {1, 3}:
        image = np.moveaxis(image, 0, -1)
    image = np.squeeze(image)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"不支持的数组图像形状: {tuple(image.shape)}")
    image = image.astype(np.float32)
    finite_mask = np.isfinite(image)
    if not finite_mask.any():
        image = np.zeros_like(image, dtype=np.uint8)
        return image
    valid_values = image[finite_mask]
    min_value = float(valid_values.min())
    max_value = float(valid_values.max())
    if max_value <= min_value:
        image = np.zeros_like(image, dtype=np.uint8)
    elif min_value >= 0.0 and max_value <= 255.0:
        image = np.clip(image, 0, 255).astype(np.uint8)
    else:
        image = ((image - min_value) / (max_value - min_value) * 255.0).clip(0, 255).astype(np.uint8)
    return image


def _save_npy_as_png(source: Path, target: Path) -> tuple[int, int]:
    array = np.load(source)
    image = _to_uint8_image(array)
    pil_image = Image.fromarray(image)
    target.parent.mkdir(parents=True, exist_ok=True)
    pil_image.save(target)
    return pil_image.width, pil_image.height


def _link_or_copy_file(source: Path, target: Path, link_mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    if link_mode == "copy":
        shutil.copy2(source, target)
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.width, image.height


def _iter_image_files(split_dir: Path, include_npy: bool) -> list[Path]:
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if include_npy:
        allowed_suffixes.add(".npy")
    files = [path for path in split_dir.iterdir() if path.is_file() and path.suffix.lower() in allowed_suffixes]
    return sorted(files)


def _convert_yolo_annotations(
    *,
    label_path: Path,
    image_id: int,
    image_width: int,
    image_height: int,
    annotation_start_id: int,
    selected_category_ids: set[int],
    category_id_map: dict[int, int],
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    next_annotation_id = annotation_start_id
    stats = {"selected_annotation_count": 0, "small_box_count": 0}
    if not label_path.exists():
        return annotations, next_annotation_id, stats
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        class_id, x_center, y_center, box_width, box_height = parts
        source_category_id = int(class_id) + 1
        if source_category_id not in selected_category_ids:
            continue
        x_center_f = float(x_center) * image_width
        y_center_f = float(y_center) * image_height
        box_width_f = float(box_width) * image_width
        box_height_f = float(box_height) * image_height
        x_min = x_center_f - box_width_f / 2.0
        y_min = y_center_f - box_height_f / 2.0
        area_ratio = (box_width_f * box_height_f) / max(float(image_width * image_height), 1.0)
        if area_ratio <= 0.015:
            stats["small_box_count"] += 1
        annotations.append(
            {
                "id": next_annotation_id,
                "image_id": image_id,
                "category_id": category_id_map[source_category_id],
                "bbox": [
                    round(x_min, 3),
                    round(y_min, 3),
                    round(box_width_f, 3),
                    round(box_height_f, 3),
                ],
                "area": round(box_width_f * box_height_f, 3),
                "iscrowd": 0,
            }
        )
        stats["selected_annotation_count"] += 1
        next_annotation_id += 1
    return annotations, next_annotation_id, stats


def _build_coco_split(
    *,
    split_name: str,
    source_image_dir: Path,
    target_split_dir: Path,
    categories: list[dict[str, Any]],
    selected_category_ids: set[int],
    category_id_map: dict[int, int],
    link_mode: str,
    refresh_existing: bool,
    target_image_repeat_factor: int,
    small_box_repeat_factor: int,
    small_box_area_ratio_threshold: float,
    max_repeat_factor: int,
    include_npy_images: bool,
    progress_interval: int,
) -> dict[str, Any]:
    if refresh_existing and target_split_dir.exists():
        shutil.rmtree(target_split_dir)
    target_split_dir.mkdir(parents=True, exist_ok=True)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    converted_npy = 0
    linked_files = 0
    annotation_id = 1
    image_id = 1
    repeated_images = 0
    target_positive_images = 0
    small_box_images = 0
    source_images = _iter_image_files(source_image_dir, include_npy=include_npy_images)
    for source_index, source_image in enumerate(source_images, start=1):
        target_name = f"{source_image.stem}.png" if source_image.suffix.lower() == ".npy" else source_image.name
        target_image = target_split_dir / target_name
        if source_image.suffix.lower() == ".npy":
            if refresh_existing or not target_image.exists():
                width, height = _save_npy_as_png(source_image, target_image)
            else:
                width, height = _image_size(target_image)
            converted_npy += 1
        else:
            _link_or_copy_file(source_image, target_image, link_mode)
            width, height = _image_size(target_image)
            linked_files += 1
        label_path = _resolve_label_path(source_image)
        base_annotations, annotation_id, sample_stats = _convert_yolo_annotations(
            label_path=label_path,
            image_id=image_id,
            image_width=width,
            image_height=height,
            annotation_start_id=annotation_id,
            selected_category_ids=selected_category_ids,
            category_id_map=category_id_map,
        )
        has_target = sample_stats["selected_annotation_count"] > 0
        has_small_box = False
        for annotation in base_annotations:
            box_width_f = float(annotation["bbox"][2])
            box_height_f = float(annotation["bbox"][3])
            area_ratio = (box_width_f * box_height_f) / max(float(width * height), 1.0)
            if area_ratio <= float(small_box_area_ratio_threshold):
                has_small_box = True
                break
        if has_target:
            target_positive_images += 1
        if has_small_box:
            small_box_images += 1
        repeat_factor = 1
        if has_target:
            repeat_factor = max(repeat_factor, int(target_image_repeat_factor))
        if has_small_box:
            repeat_factor = max(repeat_factor, int(small_box_repeat_factor))
        repeat_factor = max(1, min(repeat_factor, int(max_repeat_factor)))
        for repeat_index in range(repeat_factor):
            repeated_target_image = target_image if repeat_index == 0 else target_split_dir / f"{target_image.stem}__rep{repeat_index}{target_image.suffix}"
            if repeat_index > 0:
                _link_or_copy_file(target_image, repeated_target_image, link_mode)
                repeated_images += 1
            images.append(
                {
                    "id": image_id,
                    "file_name": repeated_target_image.name,
                    "width": width,
                    "height": height,
                }
            )
            repeated_annotations = []
            for annotation in base_annotations:
                cloned = dict(annotation)
                cloned["id"] = annotation_id
                cloned["image_id"] = image_id
                repeated_annotations.append(cloned)
                annotation_id += 1
            annotations.extend(repeated_annotations)
            image_id += 1
        if progress_interval > 0 and source_index % progress_interval == 0:
            print(
                json.dumps(
                    {
                        "stage": "prepare_split_progress",
                        "split_name": split_name,
                        "processed_source_images": source_index,
                        "total_source_images": len(source_images),
                        "written_images": len(images),
                        "written_annotations": len(annotations),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    coco_payload = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    _write_json(target_split_dir / "_annotations.coco.json", coco_payload)
    return {
        "split_name": split_name,
        "image_count": len(images),
        "annotation_count": len(annotations),
        "converted_npy": converted_npy,
        "linked_or_copied": linked_files,
        "repeated_images": repeated_images,
        "target_positive_images": target_positive_images,
        "small_box_images": small_box_images,
        "directory": str(target_split_dir),
    }


def prepare_coco_dataset(config: dict[str, Any]) -> dict[str, Any]:
    data_yaml_path = Path(config["source_data_yaml"])
    dataset_payload = _read_yaml(data_yaml_path)
    dataset_root = Path(dataset_payload.get("path", data_yaml_path.parent))
    categories = [{"id": index + 1, "name": name} for index, name in enumerate(dataset_payload.get("names", []))]
    target_class_names = _parse_target_class_names(config.get("target_class_names"))
    remapped_categories, category_id_map, selected_category_ids = _build_class_mapping(categories, target_class_names)
    prepared_root = Path(config["prepared_dataset_dir"])
    if prepared_root.exists() and not config["refresh_prepared_data"]:
        expected = [prepared_root / "train" / "_annotations.coco.json", prepared_root / "valid" / "_annotations.coco.json", prepared_root / "test" / "_annotations.coco.json"]
        if all(path.exists() for path in expected):
            prepared_summary = {
                "prepared_root": str(prepared_root),
                "reused": True,
                "target_class_names": target_class_names,
                "splits": {
                    "train": str(prepared_root / "train"),
                    "valid": str(prepared_root / "valid"),
                    "test": str(prepared_root / "test"),
                },
                "categories": remapped_categories,
            }
            return _maybe_prepare_subset_dataset(prepared_summary, config)
    split_mapping = {
        "train": _resolve_split_dir(dataset_root, str(dataset_payload["train"])),
        "valid": _resolve_split_dir(dataset_root, str(dataset_payload["val"])),
        "test": _resolve_split_dir(dataset_root, str(dataset_payload["test"])),
    }
    split_summaries = {}
    for split_name, source_dir in split_mapping.items():
        target_dir = prepared_root / split_name
        print(json.dumps({"stage": "prepare_split_start", "split_name": split_name, "source_dir": str(source_dir)}, ensure_ascii=False), flush=True)
        split_summaries[split_name] = _build_coco_split(
            split_name=split_name,
            source_image_dir=source_dir,
            target_split_dir=target_dir,
            categories=remapped_categories,
            selected_category_ids=selected_category_ids,
            category_id_map=category_id_map,
            link_mode=str(config["image_link_mode"]),
            refresh_existing=bool(config["refresh_prepared_data"]),
            target_image_repeat_factor=int(config["target_image_repeat_factor"]),
            small_box_repeat_factor=int(config["small_box_repeat_factor"]),
            small_box_area_ratio_threshold=float(config["small_box_area_ratio_threshold"]),
            max_repeat_factor=int(config["max_repeat_factor"]),
            include_npy_images=bool(config.get("include_npy_images", False)),
            progress_interval=int(config.get("progress_interval", 1000)),
        )
        print(json.dumps({"stage": "prepare_split_done", "split_name": split_name, "summary": split_summaries[split_name]}, ensure_ascii=False), flush=True)
    prepared_summary = {
        "prepared_root": str(prepared_root),
        "reused": False,
        "target_class_names": target_class_names,
        "splits": split_summaries,
        "categories": remapped_categories,
    }
    _write_json(prepared_root / "dataset_manifest.json", prepared_summary)
    return _maybe_prepare_subset_dataset(prepared_summary, config)


def _subset_limit_for_split(config: dict[str, Any], split_name: str) -> int:
    mapping = {
        "train": int(config.get("subset_train_images", 0) or 0),
        "valid": int(config.get("subset_valid_images", 0) or 0),
        "test": int(config.get("subset_test_images", 0) or 0),
    }
    return mapping[split_name]


def _subset_requested(config: dict[str, Any]) -> bool:
    return any(_subset_limit_for_split(config, split_name) > 0 for split_name in ("train", "valid", "test"))


def _subset_root_from_config(config: dict[str, Any]) -> Path:
    prepared_root = Path(config["prepared_dataset_dir"])
    suffix = (
        f"_subset_t{int(config.get('subset_train_images', 0) or 0)}"
        f"_v{int(config.get('subset_valid_images', 0) or 0)}"
        f"_te{int(config.get('subset_test_images', 0) or 0)}"
        f"_p{str(float(config.get('subset_positive_fraction', 0.75))).replace('.', '_')}"
        f"_s{int(config.get('subset_seed', 42) or 42)}"
    )
    return Path(f"{prepared_root}{suffix}")


def _build_subset_split(
    split_name: str,
    source_split_dir: Path,
    target_split_dir: Path,
    image_limit: int,
    *,
    seed: int,
    positive_fraction: float,
    link_mode: str,
) -> dict[str, Any]:
    annotation_path = source_split_dir / "_annotations.coco.json"
    with annotation_path.open("r", encoding="utf-8") as handle:
        coco_payload = json.load(handle)
    images = list(coco_payload.get("images", []))
    annotations = list(coco_payload.get("annotations", []))
    categories = list(coco_payload.get("categories", []))
    if image_limit <= 0 or image_limit >= len(images):
        image_limit = len(images)
    annotation_by_image_id: dict[int, list[dict[str, Any]]] = {}
    for annotation in annotations:
        annotation_by_image_id.setdefault(int(annotation["image_id"]), []).append(annotation)
    positive_images = [image for image in images if annotation_by_image_id.get(int(image["id"]))]
    negative_images = [image for image in images if not annotation_by_image_id.get(int(image["id"]))]
    rng = random.Random(f"{seed}:{split_name}")
    rng.shuffle(positive_images)
    rng.shuffle(negative_images)
    positive_target = min(len(positive_images), max(0, min(image_limit, int(round(image_limit * positive_fraction)))))
    selected_images = list(positive_images[:positive_target])
    remaining_slots = image_limit - len(selected_images)
    if remaining_slots > 0:
        selected_images.extend(negative_images[:remaining_slots])
        remaining_slots = image_limit - len(selected_images)
    if remaining_slots > 0:
        selected_images.extend(positive_images[positive_target : positive_target + remaining_slots])
    selected_images = selected_images[:image_limit]
    if not selected_images:
        raise RuntimeError(f"子集构建失败，split={split_name} 未选中任何图片。")
    target_split_dir.mkdir(parents=True, exist_ok=True)
    id_map: dict[int, int] = {}
    subset_images: list[dict[str, Any]] = []
    subset_annotations: list[dict[str, Any]] = []
    next_annotation_id = 1
    for new_image_id, image in enumerate(selected_images, start=1):
        source_image_path = source_split_dir / str(image["file_name"])
        target_image_path = target_split_dir / str(image["file_name"])
        target_image_path.parent.mkdir(parents=True, exist_ok=True)
        if target_image_path.exists():
            target_image_path.unlink()
        if link_mode == "hardlink":
            os.link(source_image_path, target_image_path)
        else:
            shutil.copy2(source_image_path, target_image_path)
        old_image_id = int(image["id"])
        id_map[old_image_id] = new_image_id
        subset_image = dict(image)
        subset_image["id"] = new_image_id
        subset_images.append(subset_image)
        for annotation in annotation_by_image_id.get(old_image_id, []):
            subset_annotation = dict(annotation)
            subset_annotation["id"] = next_annotation_id
            subset_annotation["image_id"] = new_image_id
            subset_annotations.append(subset_annotation)
            next_annotation_id += 1
    subset_payload = {
        "images": subset_images,
        "annotations": subset_annotations,
        "categories": categories,
    }
    _write_json(target_split_dir / "_annotations.coco.json", subset_payload)
    return {
        "source_split_dir": str(source_split_dir),
        "target_split_dir": str(target_split_dir),
        "selected_images": len(subset_images),
        "selected_annotations": len(subset_annotations),
        "positive_images": sum(1 for image in selected_images if annotation_by_image_id.get(int(image["id"]))),
        "negative_images": sum(1 for image in selected_images if not annotation_by_image_id.get(int(image["id"]))),
        "image_limit": image_limit,
        "link_mode": link_mode,
    }


def _maybe_prepare_subset_dataset(prepared_summary: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    if not _subset_requested(config):
        return prepared_summary
    subset_root = _subset_root_from_config(config)
    expected = [subset_root / "train" / "_annotations.coco.json", subset_root / "valid" / "_annotations.coco.json", subset_root / "test" / "_annotations.coco.json"]
    if subset_root.exists() and not config["refresh_prepared_data"] and all(path.exists() for path in expected):
        with (subset_root / "dataset_manifest.json").open("r", encoding="utf-8") as handle:
            return json.load(handle)
    positive_fraction = float(config.get("subset_positive_fraction", 0.75))
    seed = int(config.get("subset_seed", 42) or 42)
    link_mode = str(config.get("image_link_mode", "hardlink"))
    split_summaries: dict[str, Any] = {}
    for split_name in ("train", "valid", "test"):
        split_value = prepared_summary["splits"][split_name]
        source_split_dir = Path(split_value["directory"] if isinstance(split_value, dict) else split_value)
        target_split_dir = subset_root / split_name
        split_summaries[split_name] = _build_subset_split(
            split_name,
            source_split_dir,
            target_split_dir,
            _subset_limit_for_split(config, split_name),
            seed=seed,
            positive_fraction=positive_fraction,
            link_mode=link_mode,
        )
    subset_summary = {
        "prepared_root": str(subset_root),
        "reused": False,
        "subset": True,
        "source_prepared_root": prepared_summary["prepared_root"],
        "target_class_names": prepared_summary["target_class_names"],
        "categories": prepared_summary["categories"],
        "subset_config": {
            "subset_train_images": int(config.get("subset_train_images", 0) or 0),
            "subset_valid_images": int(config.get("subset_valid_images", 0) or 0),
            "subset_test_images": int(config.get("subset_test_images", 0) or 0),
            "subset_positive_fraction": positive_fraction,
            "subset_seed": seed,
            "image_link_mode": link_mode,
        },
        "splits": split_summaries,
    }
    _write_json(subset_root / "dataset_manifest.json", subset_summary)
    return subset_summary


def _default_config() -> dict[str, Any]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return {
        "source_data_yaml": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
        "prepared_dataset_dir": r"F:\medical_dataset_line_v1\detection\rf_detr_detection_dataset_v1",
        "project": str(RUNS_ROOT),
        "name": f"rf_detr_medical_recall_{timestamp}",
        "iteration_label": "rf_detr_medical_recall_v1",
        "target_class_names": "Consolidation,Infiltration,Lung Opacity,Pleural effusion",
        "model_class": "RFDETRBase",
        "pretrain_weights": str(PROJECT_ROOT / "models" / "rf-detr"),
        "device": "auto",
        "epochs": 80,
        "batch_size": 2,
        "grad_accum_steps": 8,
        "num_workers": 0,
        "persistent_workers": False,
        "prefetch_factor": None,
        "lr": 1.0e-04,
        "lr_encoder": 1.0e-05,
        "weight_decay": 1.0e-04,
        "resolution": 1120,
        "use_ema": True,
        "gradient_checkpointing": True,
        "checkpoint_interval": 5,
        "early_stopping": True,
        "early_stopping_patience": 12,
        "early_stopping_min_delta": 0.001,
        "tensorboard": False,
        "wandb": False,
        "resume": None,
        "refresh_prepared_data": False,
        "image_link_mode": "hardlink",
        "target_image_repeat_factor": 3,
        "small_box_repeat_factor": 4,
        "small_box_area_ratio_threshold": 0.015,
        "max_repeat_factor": 4,
        "include_npy_images": False,
        "progress_interval": 1000,
        "subset_train_images": 0,
        "subset_valid_images": 0,
        "subset_test_images": 0,
        "subset_positive_fraction": 0.75,
        "subset_seed": 42,
    }


def _normalize_dataloader_config(config: dict[str, Any]) -> None:
    num_workers = max(0, int(config.get("num_workers", 0) or 0))
    config["num_workers"] = num_workers
    if num_workers <= 0:
        config["persistent_workers"] = False
        config["prefetch_factor"] = None
        return
    config["persistent_workers"] = bool(config.get("persistent_workers", False))
    raw_prefetch_factor = config.get("prefetch_factor")
    if raw_prefetch_factor in (None, "", 0, "0", False):
        config["prefetch_factor"] = 1
    else:
        config["prefetch_factor"] = max(1, int(raw_prefetch_factor))


def _is_dataloader_memory_error(exc: Exception) -> bool:
    message = f"{type(exc).__name__}: {exc}"
    if "DataLoader worker process" not in message:
        return False
    return any(marker in message for marker in ("MemoryError", "ArrayMemoryError", "Unable to allocate"))


def _load_rf_detr_model_class(model_class_name: str) -> type[Any]:
    try:
        module = importlib.import_module("rfdetr")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"当前环境缺少 rfdetr 包，当前 Python={sys.version.split()[0]}。请在兼容环境中安装 rfdetr 后再运行该训练线。"
        ) from exc
    model_class = getattr(module, model_class_name, None)
    if model_class is None:
        raise AttributeError(f"rfdetr 包中不存在模型类: {model_class_name}")
    return model_class


def _find_best_checkpoint(save_dir: Path) -> Path | None:
    for filename in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "checkpoint.pth"):
        candidate = save_dir / filename
        if candidate.exists():
            return candidate
    return None


def _find_resume_checkpoint(save_dir: Path) -> Path | None:
    for filename in ("last.ckpt", "checkpoint_last.pth", "checkpoint.pth"):
        candidate = save_dir / filename
        if candidate.exists():
            return candidate
    return _find_best_checkpoint(save_dir)


def _resolve_resume_checkpoint(resume_value: Any, save_dir: Path) -> str | None:
    if resume_value in (None, False):
        return None
    raw_value = str(resume_value).strip()
    if not raw_value or raw_value.lower() in {"0", "false", "none", "null"}:
        return None
    if raw_value.lower() in {"1", "true", "auto", "last"}:
        resume_path = _find_resume_checkpoint(save_dir)
        if resume_path is not None:
            return str(resume_path)
        return None
    candidate_path = Path(raw_value).expanduser()
    if candidate_path.is_dir():
        resume_path = _find_resume_checkpoint(candidate_path)
        if resume_path is not None:
            return str(resume_path)
        raise FileNotFoundError(f"未在目录中找到可续训的 RF-DETR checkpoint: {candidate_path}")
    if candidate_path.exists():
        return str(candidate_path)
    raise FileNotFoundError(f"未找到可续训的 RF-DETR checkpoint: {candidate_path}")


def _patch_lightning_csv_logger_for_resume() -> None:
    for module_name in ("lightning_fabric.loggers.csv_logs", "lightning.pytorch.loggers.csv_logs"):
        try:
            csv_logs_module = importlib.import_module(module_name)
        except Exception:
            continue
        experiment_writer = getattr(csv_logs_module, "_ExperimentWriter", None)
        if experiment_writer is None or getattr(experiment_writer, "_rfdetr_resume_patch", False):
            continue
        original_init = experiment_writer.__init__

        def patched_init(self: Any, log_dir: str, _module: Any = csv_logs_module, _original_init: Any = original_init) -> None:
            normalized_log_dir = os.path.normcase(os.path.abspath(log_dir))
            preserve_existing_metrics = normalized_log_dir in _RF_DETR_RESUME_METRICS_DIRS
            if not preserve_existing_metrics:
                _original_init(self, log_dir)
                return
            self.metrics = []
            self.metrics_keys = []
            self._fs = _module.get_filesystem(log_dir)
            self.log_dir = log_dir
            self.metrics_file_path = os.path.join(self.log_dir, self.NAME_METRICS_FILE)
            self._fs.makedirs(self.log_dir, exist_ok=True)
            if self._fs.isfile(self.metrics_file_path):
                try:
                    with self._fs.open(self.metrics_file_path, "r", newline="") as file:
                        reader = csv.DictReader(file)
                        self.metrics_keys = list(reader.fieldnames or [])
                except Exception:
                    self.metrics_keys = []

        patched_init._rfdetr_resume_patch = True
        experiment_writer.__init__ = patched_init


def _count_csv_data_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def _prepare_resume_metrics_preservation(save_dir: Path, resume_checkpoint: str | None) -> dict[str, Any]:
    metrics_path = save_dir / "metrics.csv"
    normalized_save_dir = os.path.normcase(os.path.abspath(str(save_dir)))
    if not resume_checkpoint:
        _RF_DETR_RESUME_METRICS_DIRS.discard(normalized_save_dir)
        return {
            "status": "skipped",
            "reason": "resume_disabled",
            "metrics_path": str(metrics_path),
        }
    _patch_lightning_csv_logger_for_resume()
    _RF_DETR_RESUME_METRICS_DIRS.add(normalized_save_dir)
    if not metrics_path.exists():
        return {
            "status": "armed",
            "reason": "metrics_missing_before_resume",
            "metrics_path": str(metrics_path),
        }
    backup_path = save_dir / "metrics.pre_resume_backup.csv"
    current_bytes = metrics_path.read_bytes()
    if (not backup_path.exists()) or backup_path.read_bytes() != current_bytes:
        backup_path.write_bytes(current_bytes)
    return {
        "status": "armed",
        "reason": "preserve_existing_metrics_csv",
        "metrics_path": str(metrics_path),
        "backup_path": str(backup_path),
        "existing_rows": _count_csv_data_rows(metrics_path),
    }


def run_training_experiment(config: dict[str, Any] | None = None) -> dict[str, Any]:
    _configure_console_output()
    prepared = _default_config()
    if config:
        prepared.update(config)
    _normalize_dataloader_config(prepared)
    prepared["resolved_device"] = _resolve_device(prepared["device"])
    prepared["resolved_pretrain_weights"] = _resolve_pretrain_weights(prepared.get("pretrain_weights"), str(prepared["model_class"]))
    save_dir = Path(prepared["project"]) / prepared["name"]
    save_dir.mkdir(parents=True, exist_ok=True)
    prepared["resolved_resume_checkpoint"] = _resolve_resume_checkpoint(prepared.get("resume"), save_dir)
    prepared["resume_metrics_preservation"] = _prepare_resume_metrics_preservation(
        save_dir,
        prepared["resolved_resume_checkpoint"],
    )
    prepared["config_hash"] = _hash_config(prepared)
    _read_memory_text()
    print(json.dumps({"stage": "prepare_dataset_start", "name": prepared["name"], "prepared_dataset_dir": prepared["prepared_dataset_dir"]}, ensure_ascii=False), flush=True)
    prepared_summary = prepare_coco_dataset(prepared)
    print(json.dumps({"stage": "prepare_dataset_done", "prepared_summary": prepared_summary}, ensure_ascii=False), flush=True)
    manifest = {
        "mode": "rf_detr_detection_train",
        "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": prepared["config_hash"],
        "name": prepared["name"],
        "save_dir": str(save_dir),
        "source_data_yaml": prepared["source_data_yaml"],
        "prepared_dataset_dir": prepared["prepared_dataset_dir"],
        "target_class_names": prepared["target_class_names"],
        "prepared_summary": prepared_summary,
        "hyperparameters": {
            key: prepared[key]
            for key in (
                "target_class_names",
                "model_class",
                "pretrain_weights",
                "resolved_pretrain_weights",
                "epochs",
                "batch_size",
                "grad_accum_steps",
                "num_workers",
                "persistent_workers",
                "prefetch_factor",
                "lr",
                "lr_encoder",
                "weight_decay",
                "resolution",
                "use_ema",
                "gradient_checkpointing",
                "checkpoint_interval",
                "early_stopping",
                "early_stopping_patience",
                "early_stopping_min_delta",
                "tensorboard",
                "wandb",
                "resume",
                "resolved_resume_checkpoint",
                "resume_metrics_preservation",
                "image_link_mode",
                "refresh_prepared_data",
                "target_image_repeat_factor",
                "small_box_repeat_factor",
                "small_box_area_ratio_threshold",
                "max_repeat_factor",
                "subset_train_images",
                "subset_valid_images",
                "subset_test_images",
                "subset_positive_fraction",
                "subset_seed",
            )
        },
    }
    _write_json(save_dir / "config_snapshot.json", prepared)
    _write_json(save_dir / "experiment_manifest.json", manifest)
    _append_memory_entry(config=prepared, stage="started", save_dir=save_dir, summary={"prepared_summary": prepared_summary})

    try:
        model_class = _load_rf_detr_model_class(str(prepared["model_class"]))
        model = model_class(pretrain_weights=prepared["resolved_pretrain_weights"])
        train_kwargs: dict[str, Any] = {
            "dataset_dir": prepared_summary["prepared_root"],
            "output_dir": str(save_dir),
            "epochs": int(prepared["epochs"]),
            "batch_size": int(prepared["batch_size"]),
            "grad_accum_steps": int(prepared["grad_accum_steps"]),
            "num_workers": int(prepared["num_workers"]),
            "persistent_workers": bool(prepared["persistent_workers"]),
            "prefetch_factor": prepared["prefetch_factor"],
            "lr": float(prepared["lr"]),
            "lr_encoder": float(prepared["lr_encoder"]),
            "resolution": int(prepared["resolution"]),
            "weight_decay": float(prepared["weight_decay"]),
            "device": prepared["resolved_device"],
            "use_ema": bool(prepared["use_ema"]),
            "gradient_checkpointing": bool(prepared["gradient_checkpointing"]),
            "checkpoint_interval": int(prepared["checkpoint_interval"]),
            "tensorboard": bool(prepared["tensorboard"]),
            "wandb": bool(prepared["wandb"]),
            "early_stopping": bool(prepared["early_stopping"]),
            "early_stopping_patience": int(prepared["early_stopping_patience"]),
            "early_stopping_min_delta": float(prepared["early_stopping_min_delta"]),
        }
        if prepared.get("resolved_resume_checkpoint"):
            train_kwargs["resume"] = prepared["resolved_resume_checkpoint"]
        print(json.dumps({"stage": "train_start", "train_kwargs": train_kwargs}, ensure_ascii=False), flush=True)
        try:
            train_result = model.train(**train_kwargs)
        except Exception as exc:
            if (not _is_dataloader_memory_error(exc)) or int(prepared["num_workers"]) <= 0:
                raise
            prepared["num_workers"] = 0
            prepared["persistent_workers"] = False
            prepared["prefetch_factor"] = None
            manifest["hyperparameters"]["num_workers"] = prepared["num_workers"]
            manifest["hyperparameters"]["persistent_workers"] = prepared["persistent_workers"]
            manifest["hyperparameters"]["prefetch_factor"] = prepared["prefetch_factor"]
            _write_json(save_dir / "config_snapshot.json", prepared)
            _write_json(save_dir / "experiment_manifest.json", manifest)
            print(
                json.dumps(
                    {
                        "stage": "train_retry_after_dataloader_memory_error",
                        "reason": str(exc),
                        "retry_num_workers": prepared["num_workers"],
                        "retry_persistent_workers": prepared["persistent_workers"],
                        "retry_prefetch_factor": prepared["prefetch_factor"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            model = model_class(pretrain_weights=prepared["resolved_pretrain_weights"])
            train_kwargs["num_workers"] = prepared["num_workers"]
            train_kwargs["persistent_workers"] = prepared["persistent_workers"]
            train_kwargs["prefetch_factor"] = prepared["prefetch_factor"]
            print(json.dumps({"stage": "train_restart", "train_kwargs": train_kwargs}, ensure_ascii=False), flush=True)
            train_result = model.train(**train_kwargs)
        best_path = _find_best_checkpoint(save_dir)
        summary = {
            "mode": "rf_detr_detection_train",
            "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": prepared["config_hash"],
            "name": prepared["name"],
            "save_dir": str(save_dir),
            "source_data_yaml": prepared["source_data_yaml"],
            "prepared_dataset_dir": prepared["prepared_dataset_dir"],
            "target_class_names": prepared["target_class_names"],
            "prepared_summary": prepared_summary,
            "best_path": str(best_path) if best_path else None,
            "train_result": train_result if isinstance(train_result, (dict, list, str, int, float, bool, type(None))) else str(train_result),
        }
        _write_json(save_dir / "experiment_summary.json", summary)
        _append_memory_entry(config=prepared, stage="completed", save_dir=save_dir, summary=summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    except Exception as exc:
        _append_memory_entry(config=prepared, stage="failed", save_dir=save_dir, error=str(exc))
        raise


def main() -> None:
    defaults = _default_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data-yaml", dest="source_data_yaml", default=defaults["source_data_yaml"])
    parser.add_argument("--prepared-dataset-dir", dest="prepared_dataset_dir", default=defaults["prepared_dataset_dir"])
    parser.add_argument("--project", default=defaults["project"])
    parser.add_argument("--name", default=defaults["name"])
    parser.add_argument("--iteration-label", dest="iteration_label", default=defaults["iteration_label"])
    parser.add_argument("--target-class-names", dest="target_class_names", default=defaults["target_class_names"])
    parser.add_argument("--model-class", dest="model_class", default=defaults["model_class"])
    parser.add_argument("--pretrain-weights", dest="pretrain_weights", default=defaults["pretrain_weights"])
    parser.add_argument("--device", default=defaults["device"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=defaults["batch_size"])
    parser.add_argument("--grad-accum-steps", dest="grad_accum_steps", type=int, default=defaults["grad_accum_steps"])
    parser.add_argument("--num-workers", dest="num_workers", type=int, default=defaults["num_workers"])
    parser.add_argument("--persistent-workers", dest="persistent_workers", action="store_true", default=defaults["persistent_workers"])
    parser.add_argument("--no-persistent-workers", dest="persistent_workers", action="store_false")
    parser.add_argument("--prefetch-factor", dest="prefetch_factor", type=int, default=defaults["prefetch_factor"])
    parser.add_argument("--lr", type=float, default=defaults["lr"])
    parser.add_argument("--lr-encoder", dest="lr_encoder", type=float, default=defaults["lr_encoder"])
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=defaults["weight_decay"])
    parser.add_argument("--resolution", type=int, default=defaults["resolution"])
    parser.add_argument("--checkpoint-interval", dest="checkpoint_interval", type=int, default=defaults["checkpoint_interval"])
    parser.add_argument("--early-stopping-patience", dest="early_stopping_patience", type=int, default=defaults["early_stopping_patience"])
    parser.add_argument("--early-stopping-min-delta", dest="early_stopping_min_delta", type=float, default=defaults["early_stopping_min_delta"])
    parser.add_argument("--resume", default=defaults["resume"])
    parser.add_argument("--image-link-mode", dest="image_link_mode", choices=["hardlink", "copy"], default=defaults["image_link_mode"])
    parser.add_argument("--refresh-prepared-data", dest="refresh_prepared_data", action="store_true", default=defaults["refresh_prepared_data"])
    parser.add_argument("--target-image-repeat-factor", dest="target_image_repeat_factor", type=int, default=defaults["target_image_repeat_factor"])
    parser.add_argument("--small-box-repeat-factor", dest="small_box_repeat_factor", type=int, default=defaults["small_box_repeat_factor"])
    parser.add_argument("--small-box-area-ratio-threshold", dest="small_box_area_ratio_threshold", type=float, default=defaults["small_box_area_ratio_threshold"])
    parser.add_argument("--max-repeat-factor", dest="max_repeat_factor", type=int, default=defaults["max_repeat_factor"])
    parser.add_argument("--include-npy-images", dest="include_npy_images", action="store_true", default=defaults["include_npy_images"])
    parser.add_argument("--no-include-npy-images", dest="include_npy_images", action="store_false")
    parser.add_argument("--progress-interval", dest="progress_interval", type=int, default=defaults["progress_interval"])
    parser.add_argument("--subset-train-images", dest="subset_train_images", type=int, default=defaults["subset_train_images"])
    parser.add_argument("--subset-valid-images", dest="subset_valid_images", type=int, default=defaults["subset_valid_images"])
    parser.add_argument("--subset-test-images", dest="subset_test_images", type=int, default=defaults["subset_test_images"])
    parser.add_argument("--subset-positive-fraction", dest="subset_positive_fraction", type=float, default=defaults["subset_positive_fraction"])
    parser.add_argument("--subset-seed", dest="subset_seed", type=int, default=defaults["subset_seed"])
    parser.add_argument("--use-ema", dest="use_ema", action="store_true", default=defaults["use_ema"])
    parser.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    parser.add_argument("--gradient-checkpointing", dest="gradient_checkpointing", action="store_true", default=defaults["gradient_checkpointing"])
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--early-stopping", dest="early_stopping", action="store_true", default=defaults["early_stopping"])
    parser.add_argument("--no-early-stopping", dest="early_stopping", action="store_false")
    parser.add_argument("--tensorboard", dest="tensorboard", action="store_true", default=defaults["tensorboard"])
    parser.add_argument("--wandb", dest="wandb", action="store_true", default=defaults["wandb"])
    args = parser.parse_args()
    run_training_experiment(vars(args))


if __name__ == "__main__":
    main()
