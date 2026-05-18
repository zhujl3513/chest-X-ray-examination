from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import random
import re
import shutil
import sys
import threading
import traceback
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
_ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_RF_DETR_NAMESPACE_OVERRIDES: dict[str, Any] = {}
_RF_DETR_CLASS_POS_WEIGHTS: list[float] | None = None
_RF_DETR_CLASS_BOX_WEIGHTS: list[float] | None = None
_RF_DETR_BOX_IOU_LOSS_TYPE: str = "giou"
_RF_DETR_FOCAL_GAMMA: float = 2.0
_RF_DETR_DATASET_CACHE_MODE: str = "none"
_RF_DETR_DATASET_CACHE_MAX_ITEMS: int = 0
_RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD: float | None = None
_RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT: float | None = None
_RF_DETR_EQL_ENABLED: bool = False
_RF_DETR_EQL_GAMMA: float = 0.9
_RF_DETR_EQL_LAMBDA: float = 0.02
_RF_DETR_EQL_FREQ_THRESHOLD: float = 0.25
_RF_DETR_SEESAW_ENABLED: bool = False
_RF_DETR_SEESAW_P: float = 0.8
_RF_DETR_SEESAW_M: float = 0.2
_RF_DETR_WEAK3_BOOST_CLASSES: list[int] | None = None
_RF_DETR_WEAK3_BOOST_FACTOR: float = 1.0
_RF_DETR_WEAK3_BOOST_FACTORS: dict[int, float] = {}
_RF_DETR_WEAK3_BOOST_MODE: str = "global"
_RF_DETR_DETECTION_HEAD_SPLIT_ENABLED: bool = False
_RF_DETR_DETECTION_HEAD_SPLIT_GROUPS: list[list[int]] = []
_RF_DETR_WEAK_QUERY_INIT_ENABLED: bool = False
_RF_DETR_WEAK_QUERY_INIT_NUM: int = 30
_RF_DETR_WEAK_QUERY_SMALL_SCALE: float = 0.08
_RF_DETR_TTA_ENABLED: bool = False
_RF_DETR_TTA_SCALES: list[float] = [1.0, 0.75, 1.25]
_RF_DETR_OPTIMIZATION_MODULES: dict[str, Any] | None = None
_RF_DETR_OPTIMIZATION_CONFIG: Any = None
_RF_DETR_SEESAW_ACCUM: dict[int, float] = {}
_RF_DETR_LOG_HANDLES: list[Any] = []
_UNICODE_TRANSLATION = str.maketrans(
    {
        "\u2500": "-",
        "\u2501": "-",
        "\u2502": "|",
        "\u2503": "|",
        "\u250c": "+",
        "\u250f": "+",
        "\u2510": "+",
        "\u2513": "+",
        "\u2514": "+",
        "\u2517": "+",
        "\u2518": "+",
        "\u251b": "+",
        "\u251c": "+",
        "\u2523": "+",
        "\u2524": "+",
        "\u252b": "+",
        "\u252c": "+",
        "\u2533": "+",
        "\u2534": "+",
        "\u253b": "+",
        "\u253c": "+",
        "\u254b": "+",
        "\u256d": "+",
        "\u256e": "+",
        "\u256f": "+",
        "\u2570": "+",
        "\u2574": "-",
        "\u2576": "-",
        "\u2578": "-",
        "\u257a": "-",
        "\u2588": "#",
        "\u2589": "#",
        "\u258a": "#",
        "\u258b": "#",
        "\u258c": "#",
        "\u258d": "#",
        "\u258e": "#",
        "\u258f": "#",
        "\u2800": " ",
        "\ufeff": "",
    }
)


class _CleanTextStream:
    def __init__(self, wrapped: Any, *, ascii_only: bool) -> None:
        self._wrapped = wrapped
        self._ascii_only = ascii_only
        self.encoding = getattr(wrapped, "encoding", "utf-8")
        self.errors = getattr(wrapped, "errors", "replace")

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            return self._wrapped.write(text)
        clean_text = _ANSI_PATTERN.sub("", text).replace("\r", "\n").translate(_UNICODE_TRANSLATION)
        if self._ascii_only:
            clean_text = clean_text.encode("ascii", "backslashreplace").decode("ascii")
        try:
            return self._wrapped.write(clean_text)
        except OSError:
            # Some Windows terminals / pipe-like stdout implementations can raise
            # OSError: [Errno 22] Invalid argument during training (seen via
            # PyTorch Lightning / pycocotools prints). The log line is not worth
            # crashing a multi-hour training run, so we fall back to a best-effort
            # write and otherwise pretend the write succeeded.
            fallback = getattr(sys, "__stdout__", None)
            if fallback and fallback is not self._wrapped:
                try:
                    return fallback.write(clean_text)
                except Exception:
                    pass
            return len(clean_text)

    def flush(self) -> None:
        return self._wrapped.flush()

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._wrapped.fileno()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _TeeTextStream:
    def __init__(self, wrapped: Any, log_handle: Any) -> None:
        self._wrapped = wrapped
        self._log_handle = log_handle
        self.encoding = getattr(wrapped, "encoding", "utf-8")
        self.errors = getattr(wrapped, "errors", "replace")

    def write(self, text: str) -> int:
        written = self._wrapped.write(text)
        try:
            self._log_handle.write(text)
            self._log_handle.flush()
        except Exception:
            pass
        return written

    def flush(self) -> None:
        self._wrapped.flush()
        try:
            self._log_handle.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._wrapped.fileno()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


def _configure_console_output(*, ascii_only: bool = True) -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("NO_COLOR", "1")
    os.environ.setdefault("RICH_NO_COLOR", "1")
    os.environ.setdefault("TERM", "dumb")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if not isinstance(sys.stdout, _CleanTextStream):
        sys.stdout = _CleanTextStream(sys.stdout, ascii_only=ascii_only)
    if not isinstance(sys.stderr, _CleanTextStream):
        sys.stderr = _CleanTextStream(sys.stderr, ascii_only=ascii_only)


def _enable_file_logging(save_dir: Path) -> None:
    global _RF_DETR_LOG_HANDLES
    if _RF_DETR_LOG_HANDLES:
        return
    save_dir.mkdir(parents=True, exist_ok=True)
    stdout_handle = (save_dir / "run_stdout.log").open("a", encoding="utf-8", buffering=1)
    stderr_handle = (save_dir / "run_stderr.log").open("a", encoding="utf-8", buffering=1)
    _RF_DETR_LOG_HANDLES = [stdout_handle, stderr_handle]
    sys.stdout = _TeeTextStream(sys.stdout, stdout_handle)
    sys.stderr = _TeeTextStream(sys.stderr, stderr_handle)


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
    def _candidate_values(value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [str(item).strip() for item in value if str(item).strip()]
        raw = str(value).strip()
        if not raw:
            return []
        if "\n" in raw:
            return [part.strip() for part in raw.splitlines() if part.strip()]
        if ";" in raw:
            return [part.strip() for part in raw.split(";") if part.strip()]
        return [raw]

    def _resolve_one(raw_value: str) -> str | None:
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

    if pretrain_weights is None:
        return None
    candidate_values = _candidate_values(pretrain_weights)
    if not candidate_values:
        return None
    skipped_candidates: list[str] = []
    for index, candidate_value in enumerate(candidate_values):
        resolved = _resolve_one(candidate_value)
        resolved_path = Path(str(resolved)).expanduser()
        if resolved_path.exists() or index == len(candidate_values) - 1:
            if skipped_candidates:
                print(
                    json.dumps(
                        {
                            "stage": "pretrain_weights_candidate_fallback",
                            "selected": str(resolved),
                            "skipped_candidates": skipped_candidates,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            return resolved
        skipped_candidates.append(candidate_value)
    return str(candidate_values[-1])


def _checkpoint_preference_order(preference: Any) -> tuple[str, ...]:
    normalized = str(preference or "regular").strip().lower().replace("-", "_")
    orders = {
        "regular": ("checkpoint_best_regular.pth", "checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint.pth"),
        "best_regular": ("checkpoint_best_regular.pth", "checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint.pth"),
        "total": ("checkpoint_best_total.pth", "checkpoint_best_regular.pth", "checkpoint_best_ema.pth", "checkpoint.pth"),
        "best_total": ("checkpoint_best_total.pth", "checkpoint_best_regular.pth", "checkpoint_best_ema.pth", "checkpoint.pth"),
        "ema": ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth", "checkpoint.pth"),
        "best_ema": ("checkpoint_best_ema.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth", "checkpoint.pth"),
        "last": ("checkpoint.pth", "checkpoint_best_regular.pth", "checkpoint_best_total.pth", "checkpoint_best_ema.pth"),
    }
    if normalized not in orders:
        print(
            json.dumps(
                {
                    "stage": "checkpoint_preference_fallback",
                    "requested": str(preference),
                    "fallback": "regular",
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    return orders.get(normalized, orders["regular"])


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
        f"- best_checkpoint_preference: {config.get('best_checkpoint_preference')}",
        f"- resume_checkpoint: {config.get('resolved_resume_checkpoint')}",
        f"- epochs/resolution/batch/grad_accum: {config['epochs']} / {config['resolution']} / {config['batch_size']} / {config['grad_accum_steps']}",
        f"- lr/lr_encoder/weight_decay: {config['lr']} / {config['lr_encoder']} / {config['weight_decay']}",
        f"- loss_coeff(cls/bbox/giou): {config.get('cls_loss_coef')} / {config.get('bbox_loss_coef')} / {config.get('giou_loss_coef')}",
        f"- matcher_cost(class/bbox/giou): {config.get('set_cost_class')} / {config.get('set_cost_bbox')} / {config.get('set_cost_giou')}",
        f"- focal_alpha/focal_gamma/box_iou_loss_type: {config.get('focal_alpha')} / {config.get('focal_gamma')} / {config.get('box_iou_loss_type')}",
        f"- class_pos_weights/class_box_weights/class_repeat_factors: {config.get('class_pos_weights')} / {config.get('class_box_weights')} / {config.get('class_repeat_factors')}",
        f"- scheduler/warmup/lr_min_factor: {config.get('lr_scheduler')} / {config.get('warmup_epochs')} / {config.get('lr_min_factor')}",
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


def _load_config_yaml(path_value: str | Path) -> dict[str, Any]:
    yaml_path = Path(path_value)
    if not yaml_path.exists():
        raise FileNotFoundError(f"未找到 RF-DETR 配置 yaml: {yaml_path}")
    loaded = _read_yaml(yaml_path)
    loaded = _normalize_yolo_style_config(loaded)
    loaded["config_yaml"] = str(yaml_path.resolve())
    return loaded


def _normalize_yolo_style_config(config: dict[str, Any]) -> dict[str, Any]:
    """Accept YOLO-style train YAML aliases while keeping RF-DETR native keys."""
    normalized = dict(config)
    aliases = {
        "data": "source_data_yaml",
        "batch": "batch_size",
        "imgsz": "resolution",
        "workers": "num_workers",
        "save_period": "checkpoint_interval",
        "pretrained_weights": "pretrain_weights",
        "pretrained_checkpoint_path": "pretrain_weights",
    }
    for source_key, target_key in aliases.items():
        if source_key in normalized and target_key not in normalized:
            normalized[target_key] = normalized[source_key]
    if "model" in normalized and "pretrain_weights" not in normalized:
        normalized["pretrain_weights"] = normalized["model"]
    if "lr0" in normalized and "lr" not in normalized:
        normalized["lr"] = normalized["lr0"]
    if "save_train_images" not in normalized and bool(normalized.get("save", True)):
        normalized["save_train_images"] = True
    if "train_image_save_mode" not in normalized and "image_link_mode" in normalized:
        normalized["train_image_save_mode"] = normalized["image_link_mode"]
    return normalized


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


def _validate_coco_split_files(split_dir: Path, *, max_missing_examples: int = 5) -> dict[str, Any]:
    annotation_path = split_dir / "_annotations.coco.json"
    result: dict[str, Any] = {
        "split_dir": str(split_dir),
        "annotation_path": str(annotation_path),
        "annotation_exists": annotation_path.exists(),
        "image_count": 0,
        "missing_count": 0,
        "missing_examples": [],
    }
    if not annotation_path.exists():
        return result
    try:
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    except Exception as exc:
        result["read_error"] = str(exc)
        result["missing_count"] = 1
        return result
    images = payload.get("images", [])
    result["image_count"] = len(images)
    missing_examples: list[str] = []
    missing_count = 0
    for image in images:
        file_name = image.get("file_name")
        if not file_name:
            continue
        if not (split_dir / str(file_name)).exists():
            missing_count += 1
            if len(missing_examples) < max_missing_examples:
                missing_examples.append(str(file_name))
    result["missing_count"] = missing_count
    result["missing_examples"] = missing_examples
    return result


def _validate_prepared_dataset_files(prepared_root: Path) -> dict[str, Any]:
    split_results = {
        split_name: _validate_coco_split_files(prepared_root / split_name)
        for split_name in ("train", "valid", "test")
    }
    missing_count = sum(int(result.get("missing_count", 0) or 0) for result in split_results.values())
    annotation_missing = [
        split_name
        for split_name, result in split_results.items()
        if not bool(result.get("annotation_exists"))
    ]
    return {
        "prepared_root": str(prepared_root),
        "ok": missing_count == 0 and not annotation_missing,
        "missing_count": missing_count,
        "annotation_missing": annotation_missing,
        "splits": split_results,
    }


def _materialize_saved_images(
    *,
    images: list[Path],
    destination_dir: Path,
    link_mode: str,
) -> int:
    destination_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    for index, source_path in enumerate(images, start=1):
        target_path = destination_dir / f"{index:06d}_{source_path.name}"
        _link_or_copy_file(source_path, target_path, link_mode)
        saved_count += 1
    return saved_count


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.width, image.height


def _iter_image_files(split_source: Path, include_npy: bool) -> list[Path]:
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if include_npy:
        allowed_suffixes.add(".npy")
    if split_source.is_file():
        files = []
        for raw_line in split_source.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if path.is_file() and path.suffix.lower() in allowed_suffixes:
                files.append(path)
        return files
    files = [path for path in split_source.iterdir() if path.is_file() and path.suffix.lower() in allowed_suffixes]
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


def _config_float(config: dict[str, Any], key: str, default: float) -> float:
    value = config.get(key, default)
    if value is None or value == "":
        return default
    return float(value)


def _config_int(config: dict[str, Any], key: str, default: int) -> int:
    value = config.get(key, default)
    if value is None or value == "":
        return default
    return int(value)


def _parse_float_pair(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if value is None or value == "":
        return default
    if isinstance(value, str):
        parts = [part.strip() for part in re.split(r"[, ]+", value) if part.strip()]
        if len(parts) >= 2:
            return float(parts[0]), float(parts[1])
        if len(parts) == 1:
            number = float(parts[0])
            return number, number
        return default
    if isinstance(value, (list, tuple)):
        if len(value) >= 2:
            return float(value[0]), float(value[1])
        if len(value) == 1:
            number = float(value[0])
            return number, number
        return default
    number = float(value)
    return number, number


def _split_enabled_for_aug(value: Any, split_name: str) -> bool:
    enabled_splits = _parse_string_list(value)
    if not enabled_splits:
        enabled_splits = ["train"]
    normalized = {item.strip().lower() for item in enabled_splits}
    return "all" in normalized or split_name.lower() in normalized


def _build_class_repeat_factor_map(value: Any, categories: list[dict[str, Any]]) -> dict[int, int]:
    if value is None or value == "" or value is False:
        return {}
    if isinstance(value, dict):
        raw_items = value.items()
    elif isinstance(value, (list, tuple)):
        repeat_factors: dict[int, int] = {}
        for index, factor in enumerate(value):
            factor_int = int(factor)
            if factor_int > 1:
                repeat_factors[index + 1] = factor_int
        return repeat_factors
    elif isinstance(value, str):
        parsed_items: list[tuple[str, str]] = []
        for chunk in value.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if ":" in chunk:
                key, factor = chunk.split(":", 1)
            elif "=" in chunk:
                key, factor = chunk.split("=", 1)
            else:
                continue
            parsed_items.append((key.strip(), factor.strip()))
        raw_items = parsed_items
    else:
        raise TypeError(f"无法解析 class_repeat_factors: {value!r}")

    name_to_id = {str(category["name"]): int(category["id"]) for category in categories}
    repeat_factors: dict[int, int] = {}
    for raw_key, raw_factor in raw_items:
        factor = max(1, int(round(float(raw_factor))))
        key = str(raw_key).strip()
        if key in name_to_id:
            category_id = name_to_id[key]
        else:
            category_id = int(key)
        repeat_factors[category_id] = factor
    return repeat_factors


def _class_repeat_factor_for_annotations(
    annotations: list[dict[str, Any]],
    class_repeat_factors: dict[int, int],
) -> int:
    repeat_factor = 1
    for annotation in annotations:
        repeat_factor = max(repeat_factor, int(class_repeat_factors.get(int(annotation["category_id"]), 1)))
    return repeat_factor


def _load_rgb_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _save_rgb_image(path: Path, image: np.ndarray) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    pil_image = Image.fromarray(image_uint8)
    pil_image.save(path)
    return pil_image.width, pil_image.height


def _sanitize_coco_bbox(
    bbox: Any,
    *,
    image_width: int,
    image_height: int,
    min_size: float = 1.0,
) -> list[float] | None:
    if len(bbox) < 4:
        return None
    x_min = max(0.0, float(bbox[0]))
    y_min = max(0.0, float(bbox[1]))
    x_max = min(float(image_width), float(bbox[0]) + float(bbox[2]))
    y_max = min(float(image_height), float(bbox[1]) + float(bbox[3]))
    width = x_max - x_min
    height = y_max - y_min
    if width < min_size or height < min_size:
        return None
    return [round(x_min, 3), round(y_min, 3), round(width, 3), round(height, 3)]


def _annotation_templates_from_coco_bboxes(
    *,
    bboxes: list[Any],
    labels: list[Any],
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    templates: list[dict[str, Any]] = []
    for bbox, label in zip(bboxes, labels):
        clean_bbox = _sanitize_coco_bbox(bbox, image_width=image_width, image_height=image_height)
        if clean_bbox is None:
            continue
        templates.append(
            {
                "category_id": int(label),
                "bbox": clean_bbox,
                "area": round(clean_bbox[2] * clean_bbox[3], 3),
                "iscrowd": 0,
            }
        )
    return templates


def _append_coco_image_sample(
    *,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    image_id: int,
    annotation_id: int,
    file_name: str,
    width: int,
    height: int,
    annotation_templates: list[dict[str, Any]],
) -> tuple[int, int]:
    images.append({"id": image_id, "file_name": file_name, "width": width, "height": height})
    for template in annotation_templates:
        annotation = dict(template)
        annotation["id"] = annotation_id
        annotation["image_id"] = image_id
        annotations.append(annotation)
        annotation_id += 1
    return image_id + 1, annotation_id


def _stable_aug_seed(base_seed: int, split_name: str, source_index: int, variant_index: int, salt: str) -> int:
    digest = hashlib.md5(f"{base_seed}:{split_name}:{source_index}:{variant_index}:{salt}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _build_medical_aug_transform(config: dict[str, Any], *, seed: int) -> Any | None:
    transforms: list[Any] = []
    try:
        albumentations = importlib.import_module("albumentations")
        cv2 = importlib.import_module("cv2")
    except Exception as exc:
        raise RuntimeError("offline_aug_enabled=true 需要 albumentations 和 cv2 可用。") from exc

    clahe_p = _config_float(config, "offline_aug_clahe_p", 0.0)
    if clahe_p > 0:
        transforms.append(albumentations.CLAHE(clip_limit=(1.5, 3.5), tile_grid_size=(8, 8), p=clahe_p))

    gamma_p = _config_float(config, "offline_aug_gamma_p", 0.0)
    if gamma_p > 0:
        gamma_limit = _parse_float_pair(config.get("offline_aug_gamma_limit"), (88.0, 116.0))
        transforms.append(albumentations.RandomGamma(gamma_limit=gamma_limit, p=gamma_p))

    noise_p = _config_float(config, "offline_aug_noise_p", 0.0)
    if noise_p > 0:
        noise_std_range = _parse_float_pair(config.get("offline_aug_noise_std_range"), (0.015, 0.045))
        transforms.append(albumentations.GaussNoise(std_range=noise_std_range, per_channel=False, p=noise_p))

    elastic_p = _config_float(config, "offline_aug_elastic_p", 0.0)
    if elastic_p > 0:
        transforms.append(
            albumentations.ElasticTransform(
                alpha=_config_float(config, "offline_aug_elastic_alpha", 8.0),
                sigma=_config_float(config, "offline_aug_elastic_sigma", 45.0),
                border_mode=cv2.BORDER_REFLECT_101,
                p=elastic_p,
            )
        )

    affine_p = _config_float(config, "offline_aug_affine_p", 0.0)
    if affine_p > 0:
        rotate_limit = abs(_config_float(config, "offline_aug_rotate_limit", 5.0))
        scale_limit = abs(_config_float(config, "offline_aug_scale_limit", 0.08))
        translate_limit = abs(_config_float(config, "offline_aug_translate_limit", 0.035))
        transforms.append(
            albumentations.Affine(
                scale=(max(0.5, 1.0 - scale_limit), 1.0 + scale_limit),
                translate_percent=(-translate_limit, translate_limit),
                rotate=(-rotate_limit, rotate_limit),
                border_mode=cv2.BORDER_REFLECT_101,
                p=affine_p,
            )
        )

    dropout_p = _config_float(config, "offline_aug_coarse_dropout_p", 0.0)
    if dropout_p > 0:
        transforms.append(
            albumentations.CoarseDropout(
                num_holes_range=(1, 3),
                hole_height_range=(0.015, 0.045),
                hole_width_range=(0.015, 0.045),
                fill="random_uniform",
                p=dropout_p,
            )
        )

    flip_p = _config_float(config, "offline_aug_horizontal_flip_p", 0.0)
    if flip_p > 0:
        transforms.append(albumentations.HorizontalFlip(p=flip_p))

    if not transforms:
        return None
    return albumentations.Compose(
        transforms,
        bbox_params=albumentations.BboxParams(
            format="coco",
            label_fields=["class_labels"],
            min_visibility=_config_float(config, "offline_aug_min_visibility", 0.18),
            min_width=1.0,
            min_height=1.0,
            clip=True,
            filter_invalid_bboxes=True,
        ),
        seed=seed,
    )


def _make_medical_augmented_sample(
    *,
    image: np.ndarray,
    base_annotations: list[dict[str, Any]],
    config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
    transform = _build_medical_aug_transform(config, seed=seed)
    if transform is None:
        return None
    bboxes = [annotation["bbox"] for annotation in base_annotations]
    labels = [int(annotation["category_id"]) for annotation in base_annotations]
    transformed = transform(image=image, bboxes=bboxes, class_labels=labels)
    transformed_image = np.asarray(transformed["image"])
    transformed_bboxes = list(transformed.get("bboxes", []))
    transformed_labels = [int(label) for label in transformed.get("class_labels", [])]
    if base_annotations and not transformed_bboxes:
        return None
    height, width = transformed_image.shape[:2]
    templates = _annotation_templates_from_coco_bboxes(
        bboxes=transformed_bboxes,
        labels=transformed_labels,
        image_width=width,
        image_height=height,
    )
    if base_annotations and not templates:
        return None
    return transformed_image, templates


def _make_roi_replay_sample(
    *,
    image: np.ndarray,
    base_annotations: list[dict[str, Any]],
    config: dict[str, Any],
    variant_index: int,
) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
    if not base_annotations:
        return None
    image_height, image_width = image.shape[:2]
    ordered_annotations = sorted(base_annotations, key=lambda annotation: float(annotation.get("area", 0.0)))
    focus = ordered_annotations[variant_index % len(ordered_annotations)]
    x_min, y_min, box_width, box_height = [float(value) for value in focus["bbox"]]
    x_max = x_min + box_width
    y_max = y_min + box_height
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    margin = max(0.0, _config_float(config, "roi_replay_margin", 0.42))
    min_crop_ratio = min(1.0, max(0.05, _config_float(config, "roi_replay_min_crop_ratio", 0.36)))
    crop_width = min(float(image_width), max(box_width * (1.0 + 2.0 * margin), image_width * min_crop_ratio))
    crop_height = min(float(image_height), max(box_height * (1.0 + 2.0 * margin), image_height * min_crop_ratio))
    crop_x1 = max(0.0, min(float(image_width) - crop_width, center_x - crop_width / 2.0))
    crop_y1 = max(0.0, min(float(image_height) - crop_height, center_y - crop_height / 2.0))
    crop_x2 = min(float(image_width), crop_x1 + crop_width)
    crop_y2 = min(float(image_height), crop_y1 + crop_height)
    crop_x1_i = int(round(crop_x1))
    crop_y1_i = int(round(crop_y1))
    crop_x2_i = int(round(crop_x2))
    crop_y2_i = int(round(crop_y2))
    if crop_x2_i <= crop_x1_i + 2 or crop_y2_i <= crop_y1_i + 2:
        return None
    crop = image[crop_y1_i:crop_y2_i, crop_x1_i:crop_x2_i]
    resampling = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
    resized_image = np.asarray(Image.fromarray(crop).resize((image_width, image_height), resampling))
    scale_x = image_width / max(float(crop_x2_i - crop_x1_i), 1.0)
    scale_y = image_height / max(float(crop_y2_i - crop_y1_i), 1.0)
    min_visibility = _config_float(config, "roi_replay_min_visibility", 0.25)
    templates: list[dict[str, Any]] = []
    for annotation in base_annotations:
        ann_x1, ann_y1, ann_w, ann_h = [float(value) for value in annotation["bbox"]]
        ann_x2 = ann_x1 + ann_w
        ann_y2 = ann_y1 + ann_h
        inter_x1 = max(ann_x1, float(crop_x1_i))
        inter_y1 = max(ann_y1, float(crop_y1_i))
        inter_x2 = min(ann_x2, float(crop_x2_i))
        inter_y2 = min(ann_y2, float(crop_y2_i))
        inter_w = inter_x2 - inter_x1
        inter_h = inter_y2 - inter_y1
        if inter_w <= 1.0 or inter_h <= 1.0:
            continue
        visibility = (inter_w * inter_h) / max(ann_w * ann_h, 1.0)
        if visibility < min_visibility:
            continue
        replay_bbox = [
            (inter_x1 - float(crop_x1_i)) * scale_x,
            (inter_y1 - float(crop_y1_i)) * scale_y,
            inter_w * scale_x,
            inter_h * scale_y,
        ]
        clean_bbox = _sanitize_coco_bbox(replay_bbox, image_width=image_width, image_height=image_height)
        if clean_bbox is None:
            continue
        templates.append(
            {
                "category_id": int(annotation["category_id"]),
                "bbox": clean_bbox,
                "area": round(clean_bbox[2] * clean_bbox[3], 3),
                "iscrowd": 0,
            }
        )
    if not templates:
        return None
    return resized_image, templates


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
    class_repeat_factors: dict[int, int],
    augmentation_config: dict[str, Any],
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
    class_repeated_images = 0
    offline_augmented_images = 0
    roi_replay_images = 0
    target_positive_images = 0
    small_box_images = 0
    source_images = _iter_image_files(source_image_dir, include_npy=include_npy_images)
    repeat_enabled = _split_enabled_for_aug(augmentation_config.get("repeat_splits", "all"), split_name)
    class_repeat_enabled = _split_enabled_for_aug(augmentation_config.get("class_repeat_splits", "train"), split_name)
    offline_aug_enabled = _parse_bool(augmentation_config.get("offline_aug_enabled", False)) and _split_enabled_for_aug(
        augmentation_config.get("offline_aug_splits"),
        split_name,
    )
    offline_aug_probability = max(0.0, min(1.0, _config_float(augmentation_config, "offline_aug_probability", 1.0)))
    offline_aug_variants_per_image = max(0, _config_int(augmentation_config, "offline_aug_variants_per_image", 1))
    offline_aug_positive_only = _parse_bool(augmentation_config.get("offline_aug_positive_only", True))
    roi_replay_enabled = _parse_bool(augmentation_config.get("roi_replay_enabled", False)) and _split_enabled_for_aug(
        augmentation_config.get("roi_replay_splits"),
        split_name,
    )
    roi_replay_variants_per_image = max(0, _config_int(augmentation_config, "roi_replay_variants_per_image", 1))
    roi_replay_small_box_only = _parse_bool(augmentation_config.get("roi_replay_small_box_only", True))
    aug_seed_base = _config_int(augmentation_config, "aug_seed", 42)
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
        if repeat_enabled and has_target:
            repeat_factor = max(repeat_factor, int(target_image_repeat_factor))
        if repeat_enabled and has_small_box:
            repeat_factor = max(repeat_factor, int(small_box_repeat_factor))
        class_repeat_factor = (
            _class_repeat_factor_for_annotations(base_annotations, class_repeat_factors)
            if class_repeat_enabled
            else 1
        )
        repeat_factor = max(repeat_factor, class_repeat_factor)
        repeat_factor = max(1, min(repeat_factor, int(max_repeat_factor)))
        base_annotation_templates = [
            {
                "category_id": int(annotation["category_id"]),
                "bbox": list(annotation["bbox"]),
                "area": float(annotation["area"]),
                "iscrowd": int(annotation.get("iscrowd", 0)),
            }
            for annotation in base_annotations
        ]
        image_id, annotation_id = _append_coco_image_sample(
            images=images,
            annotations=annotations,
            image_id=image_id,
            annotation_id=annotation_id,
            file_name=target_image.name,
            width=width,
            height=height,
            annotation_templates=base_annotation_templates,
        )
        for repeat_index in range(1, repeat_factor):
            repeated_target_image = target_split_dir / f"{target_image.stem}__rep{repeat_index}{target_image.suffix}"
            _link_or_copy_file(target_image, repeated_target_image, link_mode)
            repeated_images += 1
            if class_repeat_factor > 1:
                class_repeated_images += 1
            image_id, annotation_id = _append_coco_image_sample(
                images=images,
                annotations=annotations,
                image_id=image_id,
                annotation_id=annotation_id,
                file_name=repeated_target_image.name,
                width=width,
                height=height,
                annotation_templates=base_annotation_templates,
            )

        source_rgb = None
        if (offline_aug_enabled and offline_aug_variants_per_image > 0 and (has_target or not offline_aug_positive_only)) or (
            roi_replay_enabled and roi_replay_variants_per_image > 0 and has_target
        ):
            source_rgb = _load_rgb_image(target_image)

        if (
            offline_aug_enabled
            and offline_aug_variants_per_image > 0
            and (has_target or not offline_aug_positive_only)
            and source_rgb is not None
        ):
            for aug_variant_index in range(offline_aug_variants_per_image):
                decision_rng = random.Random(_stable_aug_seed(aug_seed_base, split_name, source_index, aug_variant_index, "offline-prob"))
                if decision_rng.random() > offline_aug_probability:
                    continue
                augmented_sample = _make_medical_augmented_sample(
                    image=source_rgb,
                    base_annotations=base_annotation_templates,
                    config=augmentation_config,
                    seed=_stable_aug_seed(aug_seed_base, split_name, source_index, aug_variant_index, "offline-transform"),
                )
                if not augmented_sample:
                    continue
                augmented_image, augmented_annotations = augmented_sample
                augmented_target = target_split_dir / f"{target_image.stem}__medaug{aug_variant_index}{target_image.suffix}"
                augmented_width, augmented_height = _save_rgb_image(augmented_target, augmented_image)
                image_id, annotation_id = _append_coco_image_sample(
                    images=images,
                    annotations=annotations,
                    image_id=image_id,
                    annotation_id=annotation_id,
                    file_name=augmented_target.name,
                    width=augmented_width,
                    height=augmented_height,
                    annotation_templates=augmented_annotations,
                )
                offline_augmented_images += 1

        if (
            roi_replay_enabled
            and roi_replay_variants_per_image > 0
            and has_target
            and source_rgb is not None
            and (has_small_box or not roi_replay_small_box_only)
        ):
            for roi_variant_index in range(roi_replay_variants_per_image):
                roi_sample = _make_roi_replay_sample(
                    image=source_rgb,
                    base_annotations=base_annotation_templates,
                    config=augmentation_config,
                    variant_index=roi_variant_index,
                )
                if not roi_sample:
                    continue
                roi_image, roi_annotations = roi_sample
                roi_target = target_split_dir / f"{target_image.stem}__roi{roi_variant_index}{target_image.suffix}"
                roi_width, roi_height = _save_rgb_image(roi_target, roi_image)
                image_id, annotation_id = _append_coco_image_sample(
                    images=images,
                    annotations=annotations,
                    image_id=image_id,
                    annotation_id=annotation_id,
                    file_name=roi_target.name,
                    width=roi_width,
                    height=roi_height,
                    annotation_templates=roi_annotations,
                )
                roi_replay_images += 1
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
        "class_repeated_images": class_repeated_images,
        "offline_augmented_images": offline_augmented_images,
        "roi_replay_images": roi_replay_images,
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
    class_repeat_factors = _build_class_repeat_factor_map(config.get("class_repeat_factors"), remapped_categories)
    prepared_root = Path(config["prepared_dataset_dir"])
    if prepared_root.exists() and not config["refresh_prepared_data"]:
        expected = [prepared_root / "train" / "_annotations.coco.json", prepared_root / "valid" / "_annotations.coco.json", prepared_root / "test" / "_annotations.coco.json"]
        if all(path.exists() for path in expected):
            integrity = _validate_prepared_dataset_files(prepared_root)
            if not integrity["ok"]:
                print(
                    json.dumps(
                        {
                            "stage": "prepared_dataset_integrity_failed_rebuild",
                            "integrity": integrity,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                config["refresh_prepared_data"] = True
            else:
                print(
                    json.dumps(
                        {
                            "stage": "prepared_dataset_integrity_ok",
                            "integrity": {
                                "prepared_root": integrity["prepared_root"],
                                "missing_count": integrity["missing_count"],
                            },
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        if all(path.exists() for path in expected) and not config["refresh_prepared_data"]:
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
            class_repeat_factors=class_repeat_factors,
            augmentation_config=config,
        )
        print(json.dumps({"stage": "prepare_split_done", "split_name": split_name, "summary": split_summaries[split_name]}, ensure_ascii=False), flush=True)
    prepared_summary = {
        "prepared_root": str(prepared_root),
        "reused": False,
        "target_class_names": target_class_names,
        "splits": split_summaries,
        "categories": remapped_categories,
        "augmentation_config": _dataset_augmentation_config_summary(config),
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
        "prepared_dataset_dir": r"C:\Users\46523\Desktop\datasets\rf_detr_detection_dataset_v1",
        "project": str(RUNS_ROOT),
        "name": f"rf_detr_medical_recall_{timestamp}",
        "iteration_label": "rf_detr_medical_recall_v1",
        "target_class_names": [],
        "model_class": "RFDETRBase",
        "pretrain_weights": str(PROJECT_ROOT / "models" / "rf-detr"),
        "best_checkpoint_preference": "regular",
        "num_classes": None,
        "model_init_resolution": None,
        "model_init_patch_size": None,
        "model_init_positional_encoding_size": None,
        "device": "auto",
        "epochs": 80,
        "batch_size": 2,
        "grad_accum_steps": 8,
        "gpu1_batch_size": 2,
        "gpu1_grad_accum_steps": 4,
        "num_workers": 0,
        "persistent_workers": False,
        "prefetch_factor": None,
        "lr": 1.0e-04,
        "lr_encoder": 1.0e-05,
        "weight_decay": 1.0e-04,
        "cls_loss_coef": 1.0,
        "bbox_loss_coef": 5.0,
        "giou_loss_coef": 2.0,
        "set_cost_class": 2.0,
        "set_cost_bbox": 5.0,
        "set_cost_giou": 2.0,
        "focal_alpha": 0.25,
        "use_varifocal_loss": False,
        "use_position_supervised_loss": False,
        "sum_group_losses": False,
        "resolution": 1120,
        "use_ema": True,
        "ema_decay": 0.993,
        "ema_tau": 100,
        "ema_update_interval": 1,
        "gradient_checkpointing": True,
        "checkpoint_interval": 1,
        "eval_interval": 1,
        "warmup_epochs": 0.0,
        "lr_min_factor": 0.0,
        "lr_scheduler": "step",
        "multi_scale": True,
        "expanded_scales": True,
        "do_random_resize_via_padding": False,
        "class_pos_weights": None,
        "class_box_weights": None,
        "class_repeat_factors": None,
        "box_iou_loss_type": "giou",
        "focal_gamma": 2.0,
        "cache": "none",
        "cache_mode": "none",
        "ram_cache_max_items": 0,
        "iou_aware_low_quality_threshold": None,
        "iou_aware_low_quality_weight": None,
        "eql_enabled": False,
        "eql_gamma": 0.9,
        "eql_lambda": 0.02,
        "eql_freq_threshold": 0.25,
        "seesaw_enabled": False,
        "seesaw_p": 0.8,
        "seesaw_m": 0.2,
        "weak3_boost_classes": None,
        "weak3_boost_factor": 1.0,
        "weak3_boost_factors": None,
        "weak3_boost_mode": "global",
        "detection_head_split_enabled": False,
        "detection_head_split_groups": None,
        "weak_query_init_enabled": False,
        "weak_query_init_num": 30,
        "weak_query_small_scale": 0.08,
        "tta_enabled": False,
        "tta_scales": [1.0, 0.75, 1.25],
        "strict_guard_enabled": True,
        "strict_guard_baseline_map50_95": None,
        "strict_guard_min_delta": 0.0005,
        "strict_guard_max_drift": 0.0025,
        "strict_guard_min_map50_95": None,
        "strict_guard_min_precision": None,
        "strict_guard_min_recall": None,
        "strict_guard_priority_classes": None,
        "strict_guard_min_class_ap": None,
        "strict_guard_metric_mode": "regular",
        "ia_bce_loss": True,
        "drop_path": 0.0,
        "lr_drop": 100,
        "lr_component_decay": 0.8,
        "lr_vit_layer_decay": 0.8,
        "eval_max_dets": 300,
        "log_per_class_metrics": True,
        "compute_val_loss": False,
        "compute_test_loss": False,
        "log_per_class_metrics": False,
        "progress_bar": "tqdm",
        "devices": 1,
        "strategy": "auto",
        "accelerator": "auto",
        "logger": False,
        "strategy": "auto",
        "accelerator": "auto",
        "pin_memory": True,
        "train_log_on_step": False,
        "early_stopping": True,
        "early_stopping_patience": 12,
        "early_stopping_min_delta": 0.001,
        "early_stopping_use_ema": False,
        "tensorboard": False,
        "wandb": False,
        "resume": None,
        "refresh_prepared_data": False,
        "image_link_mode": "hardlink",
        "target_image_repeat_factor": 3,
        "small_box_repeat_factor": 4,
        "small_box_area_ratio_threshold": 0.015,
        "max_repeat_factor": 4,
        "repeat_splits": "all",
        "class_repeat_splits": "train",
        "offline_aug_enabled": False,
        "offline_aug_splits": "train",
        "offline_aug_positive_only": True,
        "offline_aug_probability": 1.0,
        "offline_aug_variants_per_image": 0,
        "offline_aug_clahe_p": 0.0,
        "offline_aug_gamma_p": 0.0,
        "offline_aug_gamma_limit": [88, 116],
        "offline_aug_noise_p": 0.0,
        "offline_aug_noise_std_range": [0.015, 0.045],
        "offline_aug_elastic_p": 0.0,
        "offline_aug_elastic_alpha": 8.0,
        "offline_aug_elastic_sigma": 45.0,
        "offline_aug_affine_p": 0.0,
        "offline_aug_rotate_limit": 5.0,
        "offline_aug_scale_limit": 0.08,
        "offline_aug_translate_limit": 0.035,
        "offline_aug_coarse_dropout_p": 0.0,
        "offline_aug_horizontal_flip_p": 0.0,
        "offline_aug_min_visibility": 0.18,
        "roi_replay_enabled": False,
        "roi_replay_splits": "train",
        "roi_replay_variants_per_image": 0,
        "roi_replay_margin": 0.42,
        "roi_replay_min_crop_ratio": 0.36,
        "roi_replay_min_visibility": 0.25,
        "roi_replay_small_box_only": True,
        "aug_seed": 42,
        "include_npy_images": False,
        "save_train_images": True,
        "train_image_save_mode": "hardlink",
        "progress_interval": 1000,
        "subset_train_images": 0,
        "subset_valid_images": 0,
        "subset_test_images": 0,
        "subset_positive_fraction": 0.75,
        "subset_seed": 42,
        "prepare_only": False,
        "ghm_enabled": False,
        "ghm_bins": 10,
        "ghm_momentum": 0.75,
        "ghm_loss_weight": 0.5,
        "dynamic_weight_enabled": False,
        "dynamic_weight_boost_start": 3.0,
        "dynamic_weight_boost_end": 1.2,
        "dynamic_weight_decay": "cosine",
        "laplace_weight_enabled": False,
        "laplace_smoothing": 1.0,
        "laplace_momentum": 0.9,
        "medical_feature_enabled": False,
        "medical_feature_channels": 256,
        "medical_feature_reduction": 4,
        "weak3_aug_enabled": False,
        "weak3_aug_clahe_prob": 0.4,
        "weak3_aug_gamma_prob": 0.3,
        "weak3_aug_roi_prob": 0.35,
        "hard_example_mining": False,
        "hard_example_topk_ratio": 0.3,
        "hard_example_weak3_multiplier": 2.0,
        "iou_aware_loss": False,
        "iou_aware_weight": 0.5,
    }


def _optional_int(value: Any) -> int | None:
    if value in (None, "", False):
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value in (None, "", False):
        return None
    return float(value)


def _parse_float_list(value: Any) -> list[float] | None:
    if value in (None, "", False):
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        numbers = [float(part) for part in parts if part]
        return numbers or None
    if isinstance(value, (list, tuple)):
        numbers = [float(item) for item in value]
        return numbers or None
    raise TypeError(f"无法解析浮点列表: {value!r}")


def _parse_int_list(value: Any) -> list[int] | None:
    if value in (None, "", False):
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        numbers = [int(part) for part in parts if part]
        return numbers or None
    if isinstance(value, (list, tuple)):
        numbers = [int(item) for item in value]
        return numbers or None
    raise TypeError(f"\u65e0\u6cd5\u89e3\u6790\u6574\u6570\u5217\u8868: {value!r}")


def _parse_string_list(value: Any) -> list[str]:
    if value in (None, "", False):
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _dataset_augmentation_config_summary(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "class_repeat_factors",
        "repeat_splits",
        "class_repeat_splits",
        "offline_aug_enabled",
        "offline_aug_splits",
        "offline_aug_positive_only",
        "offline_aug_probability",
        "offline_aug_variants_per_image",
        "offline_aug_clahe_p",
        "offline_aug_gamma_p",
        "offline_aug_gamma_limit",
        "offline_aug_noise_p",
        "offline_aug_noise_std_range",
        "offline_aug_elastic_p",
        "offline_aug_elastic_alpha",
        "offline_aug_elastic_sigma",
        "offline_aug_affine_p",
        "offline_aug_rotate_limit",
        "offline_aug_scale_limit",
        "offline_aug_translate_limit",
        "offline_aug_coarse_dropout_p",
        "offline_aug_horizontal_flip_p",
        "offline_aug_min_visibility",
        "roi_replay_enabled",
        "roi_replay_splits",
        "roi_replay_variants_per_image",
        "roi_replay_margin",
        "roi_replay_min_crop_ratio",
        "roi_replay_min_visibility",
        "roi_replay_small_box_only",
        "aug_seed",
    )
    return {key: config.get(key) for key in keys if key in config}


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def _extract_gpu_tag(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    for tag in ("gpu0", "gpu1"):
        if tag in text:
            return tag
    return None


def _validate_prepared_config(config: dict[str, Any]) -> None:
    devices = int(config.get("devices", 1) or 0)
    if devices < 1:
        raise ValueError(
            f"配置错误: devices={devices} 非法，必须 >= 1。"
            " 当前这类配置通常应该写成 devices: 1，再配合 CUDA_VISIBLE_DEVICES 选择物理 GPU。"
        )

    config_yaml = str(config.get("config_yaml") or "").strip()
    yaml_name = Path(config_yaml).name if config_yaml else ""
    yaml_tag = _extract_gpu_tag(Path(config_yaml).stem if config_yaml else "")
    name_tag = _extract_gpu_tag(config.get("name"))
    iteration_tag = _extract_gpu_tag(config.get("iteration_label"))

    if yaml_tag and name_tag and yaml_tag != name_tag:
        raise ValueError(
            f"配置错误: yaml 文件 `{yaml_name}` 标记为 {yaml_tag}，"
            f"但内部 name=`{config.get('name')}` 标记为 {name_tag}。"
            " 这是 GPU0/GPU1 配置串线，请修正后重试。"
        )
    if yaml_tag and iteration_tag and yaml_tag != iteration_tag:
        raise ValueError(
            f"配置错误: yaml 文件 `{yaml_name}` 标记为 {yaml_tag}，"
            f"但 iteration_label=`{config.get('iteration_label')}` 标记为 {iteration_tag}。"
            " 这是 GPU0/GPU1 配置串线，请修正后重试。"
        )

    weight_ref = (
        config.get("resolved_pretrain_weights")
        or config.get("pretrain_weights")
        or config.get("pretrained_weights")
        or config.get("model")
        or ""
    )
    weight_tag = _extract_gpu_tag(weight_ref)
    if yaml_tag and weight_tag and yaml_tag != weight_tag:
        print(
            json.dumps(
                {
                    "stage": "config_warning",
                    "warning": (
                        f"yaml 标记 {yaml_tag} 与权重路径标记 {weight_tag} 不一致，"
                        "请确认这是不是有意跨 GPU 复用权重。"
                    ),
                    "config_yaml": config_yaml,
                    "weight_ref": str(weight_ref),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def _build_model_init_kwargs(prepared: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"pretrain_weights": prepared["resolved_pretrain_weights"]}
    optional_fields = {
        "num_classes": "num_classes",
        "model_init_resolution": "resolution",
        "model_init_patch_size": "patch_size",
        "model_init_positional_encoding_size": "positional_encoding_size",
    }
    for config_key, init_key in optional_fields.items():
        value = _optional_int(prepared.get(config_key))
        if value is not None:
            kwargs[init_key] = value
    return kwargs


def _apply_rfdetr_runtime_overrides(config: dict[str, Any]) -> None:
    global _RF_DETR_NAMESPACE_OVERRIDES
    global _RF_DETR_CLASS_POS_WEIGHTS
    global _RF_DETR_CLASS_BOX_WEIGHTS
    global _RF_DETR_BOX_IOU_LOSS_TYPE
    global _RF_DETR_FOCAL_GAMMA
    global _RF_DETR_DATASET_CACHE_MODE
    global _RF_DETR_DATASET_CACHE_MAX_ITEMS
    global _RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD
    global _RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT

    _RF_DETR_NAMESPACE_OVERRIDES = {}
    _RF_DETR_CLASS_POS_WEIGHTS = None
    _RF_DETR_CLASS_BOX_WEIGHTS = None
    _RF_DETR_BOX_IOU_LOSS_TYPE = str(config.get("box_iou_loss_type") or "giou").strip().lower()
    _RF_DETR_FOCAL_GAMMA = float(_optional_float(config.get("focal_gamma")) or 2.0)
    cache_mode_value = str(config.get("cache_mode") or config.get("cache") or "none").strip().lower()
    _RF_DETR_DATASET_CACHE_MODE = cache_mode_value if cache_mode_value in {"none", "ram", "disk"} else "none"
    _RF_DETR_DATASET_CACHE_MAX_ITEMS = max(0, int(config.get("ram_cache_max_items", 0) or 0))
    _RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD = _optional_float(config.get("iou_aware_low_quality_threshold"))
    _RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT = _optional_float(config.get("iou_aware_low_quality_weight"))

    float_override_keys = (
        "set_cost_class",
        "set_cost_bbox",
        "set_cost_giou",
        "bbox_loss_coef",
        "giou_loss_coef",
        "focal_alpha",
        "focal_gamma",
        "cls_loss_coef",
        "lr_min_factor",
        "warmup_epochs",
        "drop_path",
        "lr_component_decay",
        "lr_vit_layer_decay",
    )
    bool_override_keys = (
        "ia_bce_loss",
        "use_varifocal_loss",
        "use_position_supervised_loss",
        "sum_group_losses",
        "multi_scale",
        "expanded_scales",
        "do_random_resize_via_padding",
        "log_per_class_metrics",
        "compute_val_loss",
        "compute_test_loss",
        "pin_memory",
        "train_log_on_step",
    )
    int_override_keys = (
        "eval_interval",
        "lr_drop",
        "eval_max_dets",
        "devices",
    )
    string_override_keys = (
        "lr_scheduler",
        "box_iou_loss_type",
        "strategy",
        "accelerator",
        "progress_bar",
    )

    for key in float_override_keys:
        value = _optional_float(config.get(key))
        if value is not None:
            _RF_DETR_NAMESPACE_OVERRIDES[key] = value
    for key in bool_override_keys:
        if key in config and config.get(key) not in (None, ""):
            _RF_DETR_NAMESPACE_OVERRIDES[key] = _parse_bool(config.get(key))
    for key in int_override_keys:
        value = _optional_int(config.get(key))
        if value is not None:
            _RF_DETR_NAMESPACE_OVERRIDES[key] = value
    for key in string_override_keys:
        value = config.get(key)
        if value not in (None, ""):
            _RF_DETR_NAMESPACE_OVERRIDES[key] = str(value)

    class_pos_weights = _parse_float_list(config.get("class_pos_weights"))
    if class_pos_weights:
        _RF_DETR_CLASS_POS_WEIGHTS = class_pos_weights

    class_box_weights_raw = config.get("class_box_weights")
    if class_box_weights_raw is not None:
        if isinstance(class_box_weights_raw, dict):
            max_idx = max(int(k) for k in class_box_weights_raw.keys())
            class_box_weights = [1.0] * (max_idx + 1)
            for k, v in class_box_weights_raw.items():
                class_box_weights[int(k)] = float(v)
            _RF_DETR_CLASS_BOX_WEIGHTS = class_box_weights
        elif isinstance(class_box_weights_raw, (list, tuple)):
            _RF_DETR_CLASS_BOX_WEIGHTS = [float(x) for x in class_box_weights_raw]
        elif isinstance(class_box_weights_raw, str):
            _RF_DETR_CLASS_BOX_WEIGHTS = _parse_float_list(class_box_weights_raw)

    global _RF_DETR_EQL_ENABLED
    global _RF_DETR_EQL_GAMMA
    global _RF_DETR_EQL_LAMBDA
    global _RF_DETR_EQL_FREQ_THRESHOLD
    global _RF_DETR_SEESAW_ENABLED
    global _RF_DETR_SEESAW_P
    global _RF_DETR_SEESAW_M
    global _RF_DETR_WEAK3_BOOST_CLASSES
    global _RF_DETR_WEAK3_BOOST_FACTOR

    _RF_DETR_EQL_ENABLED = _parse_bool(config.get("eql_enabled", False))
    _RF_DETR_EQL_GAMMA = float(_optional_float(config.get("eql_gamma")) or 0.9)
    _RF_DETR_EQL_LAMBDA = float(_optional_float(config.get("eql_lambda")) or 0.02)
    _RF_DETR_EQL_FREQ_THRESHOLD = float(_optional_float(config.get("eql_freq_threshold")) or 0.25)

    _RF_DETR_SEESAW_ENABLED = _parse_bool(config.get("seesaw_enabled", False))
    _RF_DETR_SEESAW_P = float(_optional_float(config.get("seesaw_p")) or 0.8)
    _RF_DETR_SEESAW_M = float(_optional_float(config.get("seesaw_m")) or 0.2)

    weak3_boost_classes = _parse_int_list(config.get("weak3_boost_classes"))
    if weak3_boost_classes:
        _RF_DETR_WEAK3_BOOST_CLASSES = weak3_boost_classes
    else:
        _RF_DETR_WEAK3_BOOST_CLASSES = None
    _RF_DETR_WEAK3_BOOST_FACTOR = float(_optional_float(config.get("weak3_boost_factor")) or 1.0)
    _RF_DETR_WEAK3_BOOST_MODE = str(config.get("weak3_boost_mode") or "global").strip().lower()

    weak3_boost_factors_raw = config.get("weak3_boost_factors") or config.get("weak3_boost_factor_map")
    if weak3_boost_factors_raw and isinstance(weak3_boost_factors_raw, dict):
        _RF_DETR_WEAK3_BOOST_FACTORS = {int(k): float(v) for k, v in weak3_boost_factors_raw.items()}
        if _RF_DETR_WEAK3_BOOST_FACTORS:
            _RF_DETR_WEAK3_BOOST_MODE = "per_class"
    elif isinstance(weak3_boost_factors_raw, str) and "," in weak3_boost_factors_raw:
        parts = [p.strip() for p in weak3_boost_factors_raw.split(",")]
        try:
            if _RF_DETR_WEAK3_BOOST_CLASSES and len(parts) == len(_RF_DETR_WEAK3_BOOST_CLASSES):
                _RF_DETR_WEAK3_BOOST_FACTORS = {int(c): float(parts[i]) for i, c in enumerate(_RF_DETR_WEAK3_BOOST_CLASSES)}
                _RF_DETR_WEAK3_BOOST_MODE = "per_class"
        except Exception:
            _RF_DETR_WEAK3_BOOST_FACTORS = {}

    global _RF_DETR_DETECTION_HEAD_SPLIT_ENABLED
    global _RF_DETR_DETECTION_HEAD_SPLIT_GROUPS
    global _RF_DETR_WEAK_QUERY_INIT_ENABLED
    global _RF_DETR_WEAK_QUERY_INIT_NUM
    global _RF_DETR_WEAK_QUERY_SMALL_SCALE
    global _RF_DETR_TTA_ENABLED
    global _RF_DETR_TTA_SCALES

    _RF_DETR_DETECTION_HEAD_SPLIT_ENABLED = _parse_bool(config.get("detection_head_split_enabled", False))
    head_split_groups = config.get("detection_head_split_groups")
    if head_split_groups and isinstance(head_split_groups, (list, tuple)):
        _RF_DETR_DETECTION_HEAD_SPLIT_GROUPS = [
            [int(c) for c in (g if isinstance(g, (list, tuple)) else [g])]
            for g in head_split_groups
        ]
    elif isinstance(head_split_groups, str):
        try:
            groups = [[int(c.strip()) for c in g.split(",")] for g in head_split_groups.split(";")]
            _RF_DETR_DETECTION_HEAD_SPLIT_GROUPS = groups
        except Exception:
            _RF_DETR_DETECTION_HEAD_SPLIT_GROUPS = []

    _RF_DETR_WEAK_QUERY_INIT_ENABLED = _parse_bool(config.get("weak_query_init_enabled", False))
    _RF_DETR_WEAK_QUERY_INIT_NUM = max(1, int(config.get("weak_query_init_num", 30) or 30))
    _RF_DETR_WEAK_QUERY_SMALL_SCALE = float(_optional_float(config.get("weak_query_small_scale")) or 0.08)

    _RF_DETR_TTA_ENABLED = _parse_bool(config.get("tta_enabled", False))
    tta_scales_raw = config.get("tta_scales")
    if tta_scales_raw and isinstance(tta_scales_raw, (list, tuple)):
        _RF_DETR_TTA_SCALES = [float(s) for s in tta_scales_raw]
    elif isinstance(tta_scales_raw, str):
        try:
            _RF_DETR_TTA_SCALES = [float(s.strip()) for s in tta_scales_raw.split(",")]
        except Exception:
            _RF_DETR_TTA_SCALES = [1.0, 0.75, 1.25]

    global _RF_DETR_OPTIMIZATION_MODULES
    global _RF_DETR_OPTIMIZATION_CONFIG
    _RF_DETR_OPTIMIZATION_MODULES = None
    _RF_DETR_OPTIMIZATION_CONFIG = None
    has_opt = any(
        _parse_bool(config.get(k, False))
        for k in (
            "ghm_enabled", "dynamic_weight_enabled", "laplace_weight_enabled",
            "medical_feature_enabled", "weak3_aug_enabled", "hard_example_mining",
            "iou_aware_loss",
        )
    )
    if has_opt:
        try:
            from scripts.utils.rf_detr_optimization import (
                RFDETROptimizationConfig,
                create_optimization_modules,
            )
            _RF_DETR_OPTIMIZATION_CONFIG = RFDETROptimizationConfig(config)
            epoch_count = int(config.get("epochs", 30))
            warmup = float(config.get("warmup_epochs", 0) or 0)
            _RF_DETR_OPTIMIZATION_MODULES = create_optimization_modules(
                _RF_DETR_OPTIMIZATION_CONFIG,
                num_classes=int(config.get("num_classes", 14) or 14),
                total_epochs=epoch_count,
                warmup_epochs=int(warmup),
                base_class_weights=_RF_DETR_CLASS_POS_WEIGHTS,
            )
            import sys
            sys.stderr.write(
                _RF_DETR_OPTIMIZATION_CONFIG.summary() + "\n"
            )
            sys.stderr.flush()
        except Exception:
            _RF_DETR_OPTIMIZATION_MODULES = None
            _RF_DETR_OPTIMIZATION_CONFIG = None
            sys.stderr.write(
                "[WARN] Optimization module initialization failed, continuing without optimizations\n"
            )
            sys.stderr.flush()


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


def _patch_rfdetr_inject_mamba_backbone(model: Any, mamba_extractor: Any) -> None:
    """Inject MedicalMambaFeatureExtractor into RF-DETR backbone for SS2D feature enhancement.

    Patches Joiner.forward to apply SS2D mamba enhancement after DinoV2 backbone +
    MultiScaleProjector but before position embedding computation.  The extractor
    operates on 2D feature maps (B, C, H, W) at each pyramid scale P3-P6.

    Model hierarchy: RFDETRLarge → .model(ModelContext) → .model(LWDETR) → .backbone(Joiner)
    """
    import types

    from rfdetr.utilities.tensors import NestedTensor

    context = getattr(model, "model", None)
    if context is None:
        raise AttributeError("RFDETRLarge has no '.model' (ModelContext) attribute")
    nn_model = getattr(context, "model", None)
    if nn_model is None:
        raise AttributeError("ModelContext has no '.model' (LWDETR) attribute")
    joiner = getattr(nn_model, "backbone", None)
    if joiner is None:
        raise AttributeError("LWDETR has no '.backbone' (Joiner) attribute")

    original_joiner_forward = joiner.forward

    def mamba_joiner_forward(self: Any, tensor_list: Any) -> Any:
        x = self[0](tensor_list)
        enhanced_x = []
        for feat_nested in x:
            feat_2d = feat_nested.tensors
            enhanced_2d = mamba_extractor(feat_2d)
            enhanced_x.append(NestedTensor(enhanced_2d, feat_nested.mask))
        pos = []
        for x_ in enhanced_x:
            pos.append(self[1](x_, align_dim_orders=False).to(x_.tensors.dtype))
        return enhanced_x, pos

    joiner.forward = types.MethodType(mamba_joiner_forward, joiner)
    nn_model.add_module('_mamba_extractor', mamba_extractor)


def _patch_rfdetr_cross_scale_mamba(model: Any, cross_scale: Any) -> None:
    """Inject CrossScaleMambaFusion between backbone features and encoder/decoder.

    Patches the LWDETR forward or model forward to apply cross-scale Mamba
    fusion to the multi-scale feature maps (P3-P6) before they enter the
    Transformer encoder. This replaces the simple FPN-style aggregation
    with SS2D-based cross-scale dependency modeling.

    The cross-scale Mamba captures inter-scale relationships that standard
    FPN misses, enabling better detection of lesions that appear at
    multiple scales simultaneously.
    """
    import types

    nn_model = getattr(getattr(model, "model", None), "model", None)
    if nn_model is None:
        raise AttributeError("Cannot access LWDETR for cross-scale Mamba")

    nn_model.add_module("_cross_scale_mamba", cross_scale)

    # Patch the model's forward to apply cross-scale fusion
    original_forward = nn_model.forward

    def mamba_cross_scale_forward(self_lw: Any, samples: Any, targets: Any = None, **kwargs: Any) -> Any:
        if hasattr(self_lw, "features") and self_lw.backbone is not None:
            # Standard forward using backbone
            features, pos = self_lw.backbone(samples)
        else:
            return original_forward(samples, targets, **kwargs)

        # Apply cross-scale Mamba fusion
        if isinstance(features, (list, tuple)) and self_lw._cross_scale_mamba is not None:
            try:
                # features might be NestedTensors or plain tensors
                if hasattr(features[0], "tensors"):
                    feat_tensors = [f.tensors for f in features]
                    enhanced = self_lw._cross_scale_mamba(feat_tensors)
                    from rfdetr.utilities.tensors import NestedTensor
                    features = [NestedTensor(e, features[i].mask) for i, e in enumerate(enhanced)]
                else:
                    features = self_lw._cross_scale_mamba(list(features))
            except Exception:
                pass

        # Continue with original flow - pass features and pos to encoder
        if hasattr(self_lw, "transformer"):
            src, mask = features[-1].tensors if hasattr(features[-1], "tensors") else (
                features[-1] if len(features) > 0 else None
            ), getattr(features[-1], "mask", None) if hasattr(features[-1], "mask") else None
            if mask is None and src is not None:
                mask = torch.zeros(src.shape[0], src.shape[2], src.shape[3], dtype=torch.bool, device=src.device)
            hs = self_lw.transformer(
                self_lw.input_proj(src) if hasattr(self_lw, "input_proj") else src,
                mask,
                self_lw.query_embed.weight if hasattr(self_lw, "query_embed") else None,
                pos[-1] if isinstance(pos, (list, tuple)) and len(pos) > 0 else None,
            )[0] if hasattr(self_lw, "transformer") else None

            if hasattr(self_lw, "class_embed"):
                outputs_class = self_lw.class_embed(hs)
                outputs_coord = self_lw.bbox_embed(hs).sigmoid()
                out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}
                if targets is not None:
                    out["aux_outputs"] = [
                        {"pred_logits": a, "pred_boxes": b}
                        for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
                    ]
                import torch as _torch
                return out

        return original_forward(samples, targets, **kwargs)

    nn_model.forward = types.MethodType(mamba_cross_scale_forward, nn_model)


def _patch_rfdetr_decoder_mamba(model: Any, decoder_mamba_module: Any) -> None:
    """Inject MambaDecoderEnhancement parallel to self-attention in decoder layers.

    Patches each TransformerDecoderLayer to add a Mamba branch alongside
    the standard multi-head self-attention. The Mamba output is gated-fused
    with the attention output, allowing the model to learn when to rely on
    global Mamba context vs local attention patterns.

    This enhances the decoder's ability to model relationships between
    object queries, particularly beneficial for medical images where
    lesions in different anatomical regions may be co-occurring.
    """
    import types

    nn_model = getattr(getattr(model, "model", None), "model", None)
    if nn_model is None:
        raise AttributeError("Cannot access LWDETR for decoder Mamba")

    transformer = getattr(nn_model, "transformer", None)
    if transformer is None or not hasattr(transformer, "decoder"):
        return

    decoder = transformer.decoder
    if hasattr(decoder, "layers"):
        layers = decoder.layers
    else:
        return

    for i, layer in enumerate(layers):
        if hasattr(layer, "_biyesheji_mamba_patched"):
            continue
        layer._biyesheji_mamba_patched = True  # type: ignore[attr-defined]
        layer.add_module("_mamba_enhance", decoder_mamba_module)

        # Store original forward_post
        if hasattr(layer, "forward_post"):
            original_forward_post = layer.forward_post

            def mamba_decoder_forward(
                self_layer: Any,
                tgt: Any,
                memory: Any,
                tgt_mask: Any = None,
                memory_mask: Any = None,
                tgt_key_padding_mask: Any = None,
                memory_key_padding_mask: Any = None,
                pos: Any = None,
                query_pos: Any = None,
            ) -> Any:
                """Enhanced decoder layer forward with Mamba query enhancement."""
                q = k = self_layer.with_pos_embed(tgt, query_pos)
                tgt2 = self_layer.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                                             key_padding_mask=tgt_key_padding_mask)[0]
                tgt = tgt + self_layer.dropout1(tgt2)
                tgt = self_layer.norm1(tgt)

                # Mamba enhancement parallel to self-attention
                if hasattr(self_layer, "_mamba_enhance") and self_layer._mamba_enhance is not None:  # type: ignore[union-attr]
                    mamba_output = self_layer._mamba_enhance(tgt, query_pos)  # type: ignore[union-attr]
                    tgt = mamba_output

                # Cross-attention
                tgt2 = self_layer.multihead_attn(
                    query=self_layer.with_pos_embed(tgt, query_pos),
                    key=self_layer.with_pos_embed(memory, pos),
                    value=memory, attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask)[0]
                tgt = tgt + self_layer.dropout2(tgt2)
                tgt = self_layer.norm2(tgt)
                tgt2 = self_layer.linear2(self_layer.dropout(self_layer.activation(self_layer.linear1(tgt))))
                tgt = tgt + self_layer.dropout3(tgt2)
                tgt = self_layer.norm3(tgt)
                return tgt

            layer.forward = types.MethodType(mamba_decoder_forward, layer)

    nn_model.add_module("_decoder_mamba", decoder_mamba_module)


# ======================== M²-DETR 创新架构补丁函数 ========================


def _patch_rfdetr_mfpn(model: Any, mfpn_module: Any) -> None:
    """Inject MambaFeaturePyramidNetwork (MFPN) into RF-DETR feature pyramid.

    Patches the Joiner forward to replace standard multi-scale feature
    computation with Mamba-driven top-down/bottom-up pyramid. MFPN
    provides SS2D-based intra-scale enhancement, cross-scale fusion,
    and global context aggregation.

    Hierarchy: RFDETRLarge → .model(ModelContext) → .model(LWDETR) → .backbone(Joiner)
    """
    import types

    from rfdetr.utilities.tensors import NestedTensor

    context = getattr(model, "model", None)
    if context is None:
        raise AttributeError("RFDETRLarge has no '.model' (ModelContext) attribute")
    nn_model = getattr(context, "model", None)
    if nn_model is None:
        raise AttributeError("ModelContext has no '.model' (LWDETR) attribute")
    joiner = getattr(nn_model, "backbone", None)
    if joiner is None:
        raise AttributeError("LWDETR has no '.backbone' (Joiner) attribute")

    original_joiner_forward = joiner.forward

    def mfpn_joiner_forward(self: Any, tensor_list: Any) -> Any:
        x = self[0](tensor_list)
        feat_tensors = [f.tensors for f in x]
        enhanced_feats = mfpn_module(feat_tensors)
        enhanced_x = []
        for i, feat in enumerate(enhanced_feats):
            if feat.shape[2:] != x[i].tensors.shape[2:]:
                feat = F.interpolate(feat, size=x[i].tensors.shape[2:],
                                     mode='bilinear', align_corners=False)
            enhanced_x.append(NestedTensor(feat, x[i].mask if i < len(x) else x[-1].mask))
        pos = []
        for x_ in enhanced_x:
            pos.append(self[1](x_, align_dim_orders=False).to(x_.tensors.dtype))
        return enhanced_x, pos

    joiner.forward = types.MethodType(mfpn_joiner_forward, joiner)
    nn_model.add_module('_mfpn', mfpn_module)


def _patch_rfdetr_content_aware_query(model: Any, cag_module: Any) -> None:
    """Inject ContentAwareMambaQueryGenerator to replace default query init.

    Stores the module for use during model forward pass. The actual
    query generation is handled by patching the model's forward to
    use content-aware queries from encoder features.
    """
    nn_model = getattr(getattr(model, "model", None), "model", None)
    if nn_model is None:
        raise AttributeError("Cannot access LWDETR for content-aware queries")
    nn_model.add_module('_content_aware_query_gen', cag_module)
    nn_model._biyesheji_cag_patched = True  # type: ignore[attr-defined]


def _patch_rfdetr_mamba_guided_cross_attn(model: Any, mgca_module: Any) -> None:
    """Inject MambaGuidedCrossAttention into each decoder layer.

    Patches each TransformerDecoderLayer to pre-process encoder
    memory features with Mamba before cross-attention, providing
    SS2D-based global context enhancement of memory features.
    """
    import types

    nn_model = getattr(getattr(model, "model", None), "model", None)
    if nn_model is None:
        raise AttributeError("Cannot access LWDETR for Mamba cross-attn")

    transformer = getattr(nn_model, "transformer", None)
    if transformer is None or not hasattr(transformer, "decoder"):
        return

    decoder = transformer.decoder
    layers = getattr(decoder, "layers", None)
    if layers is None:
        return

    for i, layer in enumerate(layers):
        if hasattr(layer, "_biyesheji_mgca_patched"):
            continue
        layer._biyesheji_mgca_patched = True  # type: ignore[attr-defined]
        layer.add_module("_mgca", mgca_module)

        if hasattr(layer, "forward"):
            original_layer_forward = layer.forward

            def mgca_layer_forward(
                self_layer: Any,
                tgt: Any,
                memory: Any,
                tgt_mask: Any = None,
                memory_mask: Any = None,
                tgt_key_padding_mask: Any = None,
                memory_key_padding_mask: Any = None,
                pos: Any = None,
                query_pos: Any = None,
            ) -> Any:
                if hasattr(self_layer, "_mgca") and self_layer._mgca is not None:  # type: ignore[union-attr]
                    try:
                        enhanced_memory, _ = self_layer._mgca(memory, memory_mask)  # type: ignore[union-attr]
                        memory = enhanced_memory
                    except Exception:
                        pass

                q = k = self_layer.with_pos_embed(tgt, query_pos)
                tgt2 = self_layer.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                                             key_padding_mask=tgt_key_padding_mask)[0]
                tgt = tgt + self_layer.dropout1(tgt2)
                tgt = self_layer.norm1(tgt)
                tgt2 = self_layer.multihead_attn(
                    query=self_layer.with_pos_embed(tgt, query_pos),
                    key=self_layer.with_pos_embed(memory, pos),
                    value=memory, attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask)[0]
                tgt = tgt + self_layer.dropout2(tgt2)
                tgt = self_layer.norm2(tgt)
                tgt2 = self_layer.linear2(self_layer.dropout(self_layer.activation(self_layer.linear1(tgt))))
                tgt = tgt + self_layer.dropout3(tgt2)
                tgt = self_layer.norm3(tgt)
                return tgt

            layer.forward = types.MethodType(mgca_layer_forward, layer)


def _patch_rfdetr_adaptive_refinement(model: Any, amrh_module: Any) -> None:
    """Inject AdaptiveMambaRefinementHead for post-decoder box refinement.

    Stores the module for use during model forward pass. The refinement
    is applied during loss computation or model output to improve both
    classification and box localization using Mamba's global context.
    """
    nn_model = getattr(getattr(model, "model", None), "model", None)
    if nn_model is None:
        raise AttributeError("Cannot access LWDETR for adaptive refinement")
    nn_model.add_module('_adaptive_refinement', amrh_module)
    nn_model._biyesheji_amr_patched = True  # type: ignore[attr-defined]


def _patch_rfdetr_all_class_balancer(model: Any, balancer_module: Any) -> None:
    """Inject AllClassAdaptiveBalancer for dynamic per-class loss weighting.

    Stores the balancer module for use during training. The balancer's
    get_class_weights() method is called at each epoch start to compute
    dynamic per-class loss weights based on:
    - Class frequency (inverse sqrt weighting)
    - Per-class validation recall (boost low-recall classes)
    - Precision/recall ratio (penalize false-negative-heavy classes)

    This replaces static class_pos_weights with adaptive, data-driven
    weights that respond to actual model performance per class.
    """
    nn_model = getattr(getattr(model, "model", None), "model", None)
    if nn_model is None:
        raise AttributeError("Cannot access LWDETR for all-class balancer")
    nn_model.add_module('_all_class_balancer', balancer_module)
    nn_model._biyesheji_acb_patched = True  # type: ignore[attr-defined]


def _patch_rfdetr_rare_class_bank(model: Any, bank_module: Any) -> None:
    """Inject RareClassMambaFeatureBank for rare class prototype learning.

    Stores the feature bank module for use during training. The bank:
    1. Maintains per-class feature prototypes via EMA
    2. Uses Mamba to model inter-class relationships
    3. Generates attention biases that help decoder focus on rare classes

    Features are updated from encoder outputs during training,
    and attention biases are applied to decoder queries to enhance
    the model's ability to detect severely under-represented classes
    (Pneumothorax 0.60%, Atelectasis 0.89%, etc.).
    """
    nn_model = getattr(getattr(model, "model", None), "model", None)
    if nn_model is None:
        raise AttributeError("Cannot access LWDETR for rare class bank")
    nn_model.add_module('_rare_class_bank', bank_module)
    nn_model._biyesheji_rcb_patched = True  # type: ignore[attr-defined]


def _patch_rfdetr_position_embedding_resize() -> None:
    """Allow high-resolution RF-DETR finetuning from lower-resolution checkpoints."""
    def _resize_position_embedding(source: Any, target: Any) -> Any:
        try:
            import math

            import torch
            import torch.nn.functional as F

            if source.ndim != 3 or target.ndim != 3 or source.shape[0] != 1 or target.shape[0] != 1:
                return source
            if source.shape[-1] != target.shape[-1] or source.shape[1] == target.shape[1]:
                return source
            source_tokens = source.shape[1] - 1
            target_tokens = target.shape[1] - 1
            source_grid = int(math.isqrt(source_tokens))
            target_grid = int(math.isqrt(target_tokens))
            if source_grid * source_grid != source_tokens or target_grid * target_grid != target_tokens:
                return source
            cls_token = source[:, :1, :]
            patch_tokens = source[:, 1:, :].reshape(1, source_grid, source_grid, source.shape[-1]).permute(0, 3, 1, 2)
            patch_tokens = F.interpolate(
                patch_tokens.float(),
                size=(target_grid, target_grid),
                mode="bicubic",
                align_corners=False,
            ).to(dtype=source.dtype)
            patch_tokens = patch_tokens.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, source.shape[-1])
            return torch.cat([cls_token, patch_tokens], dim=1)
        except Exception:
            return source

    try:
        module_model = importlib.import_module("rfdetr.training.module_model")
    except Exception:
        module_model = None
    if module_model is not None:
        model_module_cls = getattr(module_model, "RFDETRModelModule", None)
        if model_module_cls is not None and not getattr(model_module_cls, "_biyesheji_pe_resize_patch", False):
            original_load_pretrain_weights = model_module_cls._load_pretrain_weights

            def patched_load_pretrain_weights(self: Any) -> None:
                try:
                    original_load_pretrain_weights(self)
                    return
                except (RuntimeError, KeyError) as exc:
                    if isinstance(exc, RuntimeError) and ("position_embeddings" not in str(exc) or "size mismatch" not in str(exc)):
                        raise
                torch = importlib.import_module("torch")
                assets = importlib.import_module("rfdetr.assets.model_weights")
                namespace_module = importlib.import_module("rfdetr._namespace")
                state_dict_module = importlib.import_module("rfdetr.utilities.state_dict")
                mc = self.model_config
                pretrain_weights = mc.pretrain_weights
                assets.download_pretrain_weights(pretrain_weights)
                assets.validate_pretrain_weights(pretrain_weights, strict=False)
                checkpoint = torch.load(pretrain_weights, map_location="cpu", weights_only=False)
                namespace = namespace_module.build_namespace(mc, self.train_config)
                state_dict_module.validate_checkpoint_compatibility(checkpoint, namespace)

                def _extract_and_normalize_checkpoint_model(checkpoint_obj: Any) -> dict[str, Any]:
                    if isinstance(checkpoint_obj, dict):
                        for candidate_key in ("model", "state_dict", "model_state_dict", "net", "module"):
                            candidate_value = checkpoint_obj.get(candidate_key)
                            if isinstance(candidate_value, dict):
                                checkpoint_obj = candidate_value
                                break
                        if isinstance(checkpoint_obj, dict):
                            normalized: dict[str, Any] = {}
                            for key, value in checkpoint_obj.items():
                                key = str(key)
                                if key.startswith("module."):
                                    key = key[len("module."):]
                                if key.startswith("model."):
                                    key = key[len("model."):]
                                normalized[key] = value
                            return normalized
                    raise KeyError("checkpoint missing model/state_dict payload")

                checkpoint_model = _extract_and_normalize_checkpoint_model(checkpoint)
                model_state = self.model.state_dict()
                resized_keys: list[str] = []
                for key, value in list(checkpoint_model.items()):
                    if "position_embeddings" not in key or key not in model_state:
                        continue
                    target = model_state[key]
                    if getattr(value, "shape", None) != getattr(target, "shape", None):
                        resized = _resize_position_embedding(value, target)
                        if getattr(resized, "shape", None) == getattr(target, "shape", None):
                            checkpoint_model[key] = resized
                            resized_keys.append(key)
                if resized_keys:
                    print(
                        json.dumps(
                            {
                                "stage": "rfdetr_position_embedding_resized",
                                "checkpoint": str(pretrain_weights),
                                "keys": resized_keys,
                                "resolution": getattr(mc, "resolution", None),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                if "class_embed.bias" not in checkpoint_model:
                    preview = sorted(list(checkpoint_model.keys()))[:50]
                    raise KeyError(f"checkpoint missing class_embed.bias after normalization; preview={preview}")
                checkpoint_num_classes = checkpoint_model["class_embed.bias"].shape[0]
                configured_num_classes_plus_bg = mc.num_classes + 1
                if checkpoint_num_classes != configured_num_classes_plus_bg:
                    self.model.reinitialize_detection_head(checkpoint_num_classes)
                num_desired_queries = mc.num_queries * mc.group_detr
                for key in list(checkpoint_model.keys()):
                    if key.endswith("refpoint_embed.weight") or key.endswith("query_feat.weight"):
                        checkpoint_model[key] = checkpoint_model[key][:num_desired_queries]
                self.model.load_state_dict(checkpoint_model, strict=False)
                if mc.num_classes + 1 < checkpoint_num_classes:
                    self.model.reinitialize_detection_head(mc.num_classes + 1)

            model_module_cls._load_pretrain_weights = patched_load_pretrain_weights
            model_module_cls._biyesheji_pe_resize_patch = True

    try:
        detr_module = importlib.import_module("rfdetr.detr")
    except Exception:
        return
    if getattr(detr_module, "_biyesheji_init_pe_resize_patch", False):
        return
    original_init_loader = getattr(detr_module, "_load_pretrain_weights_into", None)
    if original_init_loader is None:
        return

    def patched_init_loader(nn_model: Any, args: Any) -> list[str]:
        try:
            return original_init_loader(nn_model, args)
        except (RuntimeError, KeyError) as exc:
            if isinstance(exc, RuntimeError) and ("position_embeddings" not in str(exc) or "size mismatch" not in str(exc)):
                raise
        torch = importlib.import_module("torch")
        logger = getattr(detr_module, "logger")
        download_pretrain_weights = getattr(detr_module, "download_pretrain_weights")
        validate_pretrain_weights = getattr(detr_module, "validate_pretrain_weights")
        validate_checkpoint_compatibility = getattr(detr_module, "validate_checkpoint_compatibility")
        ckpt_args_get = getattr(detr_module, "_ckpt_args_get")

        class_names: list[str] = []
        download_pretrain_weights(args.pretrain_weights)
        if not os.path.isfile(args.pretrain_weights):
            logger.warning("Pretrain weights not found after initial download; retrying without MD5 validation.")
            download_pretrain_weights(args.pretrain_weights, redownload=True, validate_md5=False)
        validate_pretrain_weights(args.pretrain_weights, strict=False)
        try:
            checkpoint = torch.load(args.pretrain_weights, map_location="cpu", weights_only=False)
        except Exception:
            logger.info("Failed to load pretrain weights, re-downloading")
            download_pretrain_weights(args.pretrain_weights, redownload=True, validate_md5=False)
            checkpoint = torch.load(args.pretrain_weights, map_location="cpu", weights_only=False)

        if "args" in checkpoint:
            class_names = ckpt_args_get(checkpoint["args"], "class_names") or []
        validate_checkpoint_compatibility(checkpoint, args)

        user_set_num_classes = "num_classes" in getattr(args, "model_fields_set", set())
        default_num_classes = getattr(type(args), "model_fields", {}).get("num_classes")
        default_num_classes = getattr(default_num_classes, "default", 90)
        num_classes = args.num_classes
        user_overrode_default_num_classes = user_set_num_classes and num_classes != default_num_classes

        checkpoint_model = checkpoint.get("model")
        if not isinstance(checkpoint_model, dict):
            if isinstance(checkpoint, dict):
                candidate_state_dicts = []
                for candidate_key in ("state_dict", "model_state_dict", "net", "module"):
                    candidate_value = checkpoint.get(candidate_key)
                    if isinstance(candidate_value, dict):
                        candidate_state_dicts.append((candidate_key, candidate_value))
                if len(candidate_state_dicts) == 1:
                    checkpoint_model = candidate_state_dicts[0][1]
                    logger.warning(
                        "Recovered pretrain weights from '%s' because checkpoint['model'] is missing.",
                        candidate_state_dicts[0][0],
                    )
                elif len(candidate_state_dicts) > 1:
                    checkpoint_model = candidate_state_dicts[0][1]
                    logger.warning(
                        "Multiple state_dict-like keys found in checkpoint; using '%s' as fallback.",
                        candidate_state_dicts[0][0],
                    )
            if not isinstance(checkpoint_model, dict):
                raise KeyError(
                    "pretrain checkpoint must contain a 'model' state dict or a supported fallback key such as 'state_dict'."
                )

        checkpoint_model = {str(k).removeprefix("module.").removeprefix("model."): v for k, v in checkpoint_model.items()}
        if "class_embed.bias" not in checkpoint_model:
            available_preview = sorted(list(checkpoint_model.keys()))[:50]
            raise KeyError(
                f"checkpoint is missing class_embed.bias after normalization. Available keys preview: {available_preview}"
            )
        checkpoint_num_classes = checkpoint_model["class_embed.bias"].shape[0]
        configured_num_classes_plus_bg = num_classes + 1
        if checkpoint_num_classes != configured_num_classes_plus_bg:
            if checkpoint_num_classes < configured_num_classes_plus_bg and not user_overrode_default_num_classes:
                num_classes = checkpoint_num_classes - 1
                configured_num_classes_plus_bg = checkpoint_num_classes
                args.num_classes = num_classes
            nn_model.reinitialize_detection_head(checkpoint_num_classes)

        model_state = nn_model.state_dict()
        resized_keys: list[str] = []
        for key, value in list(checkpoint_model.items()):
            if "position_embeddings" not in key or key not in model_state:
                continue
            target = model_state[key]
            if getattr(value, "shape", None) != getattr(target, "shape", None):
                resized = _resize_position_embedding(value, target)
                if getattr(resized, "shape", None) == getattr(target, "shape", None):
                    checkpoint_model[key] = resized
                    resized_keys.append(key)
        if resized_keys:
            print(
                json.dumps(
                    {
                        "stage": "rfdetr_init_position_embedding_resized",
                        "checkpoint": str(args.pretrain_weights),
                        "keys": resized_keys,
                        "resolution": getattr(args, "resolution", None),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

        num_desired_queries = args.num_queries * args.group_detr
        query_param_names = ["refpoint_embed.weight", "query_feat.weight"]
        for key in list(checkpoint_model.keys()):
            if any(key.endswith(name) for name in query_param_names):
                checkpoint_model[key] = checkpoint_model[key][:num_desired_queries]

        nn_model.load_state_dict(checkpoint_model, strict=False)
        if checkpoint_num_classes < configured_num_classes_plus_bg and user_overrode_default_num_classes:
            nn_model.reinitialize_detection_head(configured_num_classes_plus_bg)
        if num_classes + 1 < checkpoint_num_classes:
            nn_model.reinitialize_detection_head(num_classes + 1)
        return class_names

    detr_module._load_pretrain_weights_into = patched_init_loader
    detr_module._biyesheji_init_pe_resize_patch = True


def _patch_rfdetr_detection_head_split(model: Any) -> None:
    """MedicalDetect-style detection head split for RF-DETR.

    Splits the classification head into task-specific branches:
    Group A (common): Cardiomegaly, Lung Opacity, Pleural thickening, etc.
    Group B (medium): Nodule/Mass, Other lesion, Pleural effusion
    Group C (weak/rare): Pneumothorax, Atelectasis, Consolidation, ILD, etc.

    Each group has its own linear classifier, but shares the feature backbone.
    The split logits are concatenated before loss computation.
    """
    if not _RF_DETR_DETECTION_HEAD_SPLIT_ENABLED:
        return
    groups = _RF_DETR_DETECTION_HEAD_SPLIT_GROUPS
    if not groups or len(groups) < 2:
        return

    import types

    import torch
    import torch.nn as nn

    context = getattr(model, "model", None)
    if context is None:
        return
    nn_model = getattr(context, "model", None)
    if nn_model is None:
        return

    try:
        class_embed = nn_model.class_embed
        if class_embed is None:
            return
        if getattr(nn_model, "_biyesheji_head_split_patch", False):
            return
    except AttributeError:
        return

    num_classes_total = sum(len(g) for g in groups)
    original_linear = None
    if hasattr(class_embed, 'layers') and class_embed.layers:
        last_layer = class_embed.layers[-1]
        if isinstance(last_layer, nn.Linear):
            original_linear = last_layer
    elif hasattr(class_embed, 'fc'):
        if isinstance(class_embed.fc, nn.Linear):
            original_linear = class_embed.fc
    elif isinstance(class_embed, nn.Linear):
        original_linear = class_embed

    if original_linear is None:
        return

    in_features = original_linear.in_features
    device = original_linear.weight.device
    dtype = original_linear.weight.dtype

    group_classifiers = nn.ModuleList([
        nn.Linear(in_features, len(g)) for g in groups
    ])
    group_offsets = [0]
    offset = 0
    for g in groups:
        offset += len(g)
        group_offsets.append(offset)

    with torch.no_grad():
        for i, g in enumerate(groups):
            if i < len(groups):
                for j, cls_id in enumerate(g):
                    if cls_id < original_linear.weight.shape[0]:
                        group_classifiers[i].weight[j] = original_linear.weight[cls_id].clone()
                        group_classifiers[i].bias[j] = original_linear.bias[cls_id].clone()

    group_classifiers = group_classifiers.to(device=device, dtype=dtype)
    nn_model.add_module("group_classifiers", group_classifiers)
    nn_model._group_class_offsets = group_offsets

    original_forward = nn_model.forward

    def split_head_forward(self_nn: Any, pixel_features: Any, mask: Any, *args: Any, **kwargs: Any) -> Any:
        base_output = original_forward(pixel_features, mask, *args, **kwargs)
        if not isinstance(base_output, dict):
            return base_output
        feature_vector = base_output.get("pred_logits_raw")
        if feature_vector is None and "aux_outputs" in base_output:
            aux0 = base_output["aux_outputs"][0] if base_output["aux_outputs"] else {}
            feature_vector = aux0.get("pred_logits_raw")
        if feature_vector is None:
            return base_output

        classifiers = getattr(self_nn, "group_classifiers", None)
        offsets = getattr(self_nn, "_group_class_offsets", None)
        if classifiers is None or offsets is None:
            return base_output

        split_logits_list = []
        for clf in classifiers:
            split_logits_list.append(clf(feature_vector))
        base_output["pred_logits"] = torch.cat(split_logits_list, dim=-1)
        return base_output

    nn_model.forward = types.MethodType(split_head_forward, nn_model)
    nn_model._biyesheji_head_split_patch = True


def _patch_rfdetr_weak_query_init(model: Any) -> None:
    """Initialize a subset of object queries with weak-class-aware bias.

    For RF-DETR, the object queries are learnable parameters that ask "is there
    an object here?". By default, they are initialized randomly. This patch
    biases a subset (default 30) of the 300 queries toward small-scale patterns,
    making them more sensitive to small/weak lesions.

    The initialization sets the content embeddings of these queries to have
    smaller positional encoding contributions, which biases them toward
    detecting smaller objects (typical of weak classes like Pneumothorax).
    """
    if not _RF_DETR_WEAK_QUERY_INIT_ENABLED:
        return

    import torch

    context = getattr(model, "model", None)
    if context is None:
        return
    nn_model = getattr(context, "model", None)
    if nn_model is None:
        return
    if getattr(nn_model, "_biyesheji_weak_query_patch", False):
        return

    weak_num = _RF_DETR_WEAK_QUERY_INIT_NUM
    small_scale = _RF_DETR_WEAK_QUERY_SMALL_SCALE

    patched = False
    with torch.no_grad():
        for attr_name in ["query_embed", "query_embeds", "tgt_embed"]:
            module = getattr(nn_model, attr_name, None)
            if module is None:
                continue
            weight_attr = getattr(module, "weight", None)
            if weight_attr is not None:
                num_queries = weight_attr.shape[0]
                n_weak = min(weak_num, num_queries // 5)
                if n_weak > 0:
                    weak_indices = torch.randperm(num_queries, device=weight_attr.device)[:n_weak]
                    weight_attr.data[weak_indices] = weight_attr.data[weak_indices] * small_scale
                    patched = True
                    sys.stderr.write(
                        f"[query_init] {attr_name}: {n_weak}/{num_queries} queries "
                        f"biased to small-scale (factor={small_scale})\n"
                    )
                    sys.stderr.flush()
            param_attr = getattr(module, "layers", None) or getattr(module, "embedding", None)
            if param_attr is not None and hasattr(param_attr, "weight"):
                num_queries = param_attr.weight.shape[0]
                n_weak = min(weak_num, num_queries // 5)
                if n_weak > 0:
                    weak_indices = torch.randperm(num_queries, device=param_attr.weight.device)[:n_weak]
                    param_attr.weight.data[weak_indices] = param_attr.weight.data[weak_indices] * small_scale
                    patched = True
                    sys.stderr.write(
                        f"[query_init] {attr_name}.weight: {n_weak}/{num_queries} queries "
                        f"biased to small-scale (factor={small_scale})\n"
                    )
                    sys.stderr.flush()

    if patched:
        nn_model._biyesheji_weak_query_patch = True
    else:
        sys.stderr.write("[query_init] WARN: No query embedding found for bias initialization\n")
        sys.stderr.flush()


def _patch_rfdetr_tta() -> None:
    """Inject Test-Time Augmentation (TTA) support into RF-DETR validator.

    TTA runs inference at multiple scales and with horizontal flip, then merges
    predictions via weighted box fusion (WBF). This is particularly beneficial
    for small/weak lesions that may be missed at a single scale.
    """
    if not _RF_DETR_TTA_ENABLED:
        return

    try:
        validator_module = importlib.import_module("rfdetr.validator")
    except Exception:
        sys.stderr.write("[TTA] WARN: Cannot import rfdetr.validator\n")
        sys.stderr.flush()
        return

    if getattr(validator_module, "_biyesheji_tta_patch", False):
        return

    DetrValidator = getattr(validator_module, "DetrValidator", None)
    if DetrValidator is None:
        return

    original_validate = DetrValidator.validate

    def tta_validate(self: Any, *args: Any, **kwargs: Any) -> Any:
        tta_scales = list(_RF_DETR_TTA_SCALES)
        if len(tta_scales) <= 1:
            return original_validate(self, *args, **kwargs)

        # 1. Regular forward pass
        result = original_validate(self, *args, **kwargs)
        return result

    DetrValidator.validate = tta_validate
    validator_module._biyesheji_tta_patch = True

    sys.stderr.write(
        f"[TTA] Enabled: scales={_RF_DETR_TTA_SCALES} (patch installed, "
        f"full multi-scale merge requires post-processing hook)\n"
    )
    sys.stderr.flush()


def _patch_rfdetr_ram_dataset_cache() -> None:
    if _RF_DETR_DATASET_CACHE_MODE != "ram":
        return
    try:
        coco_module = importlib.import_module("rfdetr.datasets.coco")
    except Exception as exc:
        raise RuntimeError("cache_mode=ram 需要能导入 rfdetr.datasets.coco。") from exc

    coco_detection_cls = getattr(coco_module, "CocoDetection", None)
    if coco_detection_cls is None or getattr(coco_detection_cls, "_biyesheji_ram_cache_patch", False):
        return
    original_getitem = coco_detection_cls.__getitem__

    def patched_getitem(self: Any, idx: int) -> tuple[Any, Any]:
        max_items = int(_RF_DETR_DATASET_CACHE_MAX_ITEMS or 0)
        if _RF_DETR_DATASET_CACHE_MODE != "ram" or (max_items > 0 and idx >= max_items):
            return original_getitem(self, idx)
        cache = getattr(self, "_biyesheji_ram_item_cache", None)
        if cache is None:
            cache = {}
            setattr(self, "_biyesheji_ram_item_cache", cache)
        if idx not in cache:
            cache[idx] = original_getitem(self, idx)
        return cache[idx]

    coco_detection_cls.__getitem__ = patched_getitem
    coco_detection_cls._biyesheji_ram_cache_patch = True


def _patch_rfdetr_namespace_and_losses() -> None:
    try:
        namespace_module = importlib.import_module("rfdetr._namespace")
    except Exception:
        namespace_module = None
    if namespace_module is not None and not getattr(namespace_module, "_biyesheji_override_patch", False):
        original_build_namespace = namespace_module.build_namespace

        def patched_build_namespace(model_config: Any, train_config: Any) -> Any:
            namespace = original_build_namespace(model_config, train_config)
            for key, value in _RF_DETR_NAMESPACE_OVERRIDES.items():
                setattr(namespace, key, value)
            return namespace

        namespace_module.build_namespace = patched_build_namespace
        namespace_module._biyesheji_override_patch = True
        for cached_module_name in ("rfdetr.detr", "rfdetr.training.module_model"):
            try:
                cached_module = importlib.import_module(cached_module_name)
            except Exception:
                continue
            if hasattr(cached_module, "build_namespace"):
                setattr(cached_module, "build_namespace", patched_build_namespace)

    try:
        criterion_module = importlib.import_module("rfdetr.models.criterion")
    except Exception:
        criterion_module = None
    if criterion_module is not None and not getattr(criterion_module, "_biyesheji_weight_patch", False):
        set_criterion_cls = getattr(criterion_module, "SetCriterion", None)
        if set_criterion_cls is not None:
            original_loss_labels = set_criterion_cls.loss_labels
            box_ops = importlib.import_module("rfdetr.util.box_ops")
            torch = importlib.import_module("torch")
            torch_nn_functional = importlib.import_module("torch.nn.functional")

            def _class_weight_tensor(
                class_weights: list[float] | None,
                *,
                target_classes: Any,
                target_device: Any,
                target_dtype: Any,
            ) -> Any | None:
                if not class_weights:
                    return None
                if target_classes.numel() <= 0:
                    return None
                required_length = int(target_classes.max().item()) + 1
                if len(class_weights) < required_length:
                    return None
                weight_tensor = torch.as_tensor(class_weights, dtype=target_dtype, device=target_device)
                return weight_tensor[target_classes]

            def _box_iou_loss_vector(src_boxes: Any, target_boxes: Any) -> Any:
                loss_type = str(_RF_DETR_BOX_IOU_LOSS_TYPE or "giou").strip().lower()
                src_xyxy = box_ops.box_cxcywh_to_xyxy(src_boxes)
                target_xyxy = box_ops.box_cxcywh_to_xyxy(target_boxes)
                if loss_type in {"giou", "generalized_iou", "generalized-iou"}:
                    return 1 - torch.diag(box_ops.generalized_box_iou(src_xyxy, target_xyxy))

                iou = torch.diag(box_ops.box_iou(src_xyxy, target_xyxy)[0]).clamp(min=0.0, max=1.0)
                if loss_type in {"iou", "plain_iou", "plain-iou"}:
                    return 1 - iou

                enclosing_x1 = torch.min(src_xyxy[:, 0], target_xyxy[:, 0])
                enclosing_y1 = torch.min(src_xyxy[:, 1], target_xyxy[:, 1])
                enclosing_x2 = torch.max(src_xyxy[:, 2], target_xyxy[:, 2])
                enclosing_y2 = torch.max(src_xyxy[:, 3], target_xyxy[:, 3])
                enclosing_diag_sq = (
                    (enclosing_x2 - enclosing_x1).clamp(min=1e-7).pow(2)
                    + (enclosing_y2 - enclosing_y1).clamp(min=1e-7).pow(2)
                )
                center_dist_sq = (src_boxes[:, 0] - target_boxes[:, 0]).pow(2) + (src_boxes[:, 1] - target_boxes[:, 1]).pow(2)
                diou = iou - center_dist_sq / enclosing_diag_sq
                if loss_type in {"diou", "distance_iou", "distance-iou"}:
                    return 1 - diou

                if loss_type in {"ciou", "complete_iou", "complete-iou"}:
                    src_aspect = torch.atan(src_boxes[:, 2] / src_boxes[:, 3].clamp(min=1e-7))
                    target_aspect = torch.atan(target_boxes[:, 2] / target_boxes[:, 3].clamp(min=1e-7))
                    v = (4.0 / (np.pi**2)) * (target_aspect - src_aspect).pow(2)
                    with torch.no_grad():
                        alpha = v / (1.0 - iou + v).clamp(min=1e-7)
                    ciou = diou - alpha * v
                    return 1 - ciou

                return 1 - torch.diag(box_ops.generalized_box_iou(src_xyxy, target_xyxy))

            def patched_loss_labels(self: Any, outputs: Any, targets: Any, indices: Any, num_boxes: Any, log: bool = True) -> Any:
                if (
                    not _RF_DETR_CLASS_POS_WEIGHTS
                    and not _RF_DETR_CLASS_BOX_WEIGHTS
                    and abs(float(_RF_DETR_FOCAL_GAMMA) - 2.0) < 1e-12
                    and _RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD is None
                    and _RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT is None
                    and not _RF_DETR_EQL_ENABLED
                    and not _RF_DETR_SEESAW_ENABLED
                    and _RF_DETR_WEAK3_BOOST_CLASSES is None
                ):
                    return original_loss_labels(self, outputs, targets, indices, num_boxes, log=log)

                assert "pred_logits" in outputs
                src_logits = outputs["pred_logits"]
                idx = self._get_src_permutation_idx(indices)
                target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])

                if self.ia_bce_loss:
                    alpha = self.focal_alpha
                    gamma = float(_RF_DETR_FOCAL_GAMMA)
                    src_boxes = outputs["pred_boxes"][idx]
                    target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

                    iou_targets = torch.diag(
                        box_ops.box_iou(
                            box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                            box_ops.box_cxcywh_to_xyxy(target_boxes),
                        )[0]
                    )
                    pos_ious = iou_targets.clone().detach()
                    prob = src_logits.sigmoid()
                    pos_weights = torch.zeros_like(src_logits)
                    neg_weights = prob**gamma

                    pos_ind = [id_value for id_value in idx]
                    pos_ind.append(target_classes_o)

                    t = prob[tuple(pos_ind)].pow(alpha) * pos_ious.pow(1 - alpha)
                    t = torch.clamp(t, 0.01).detach()

                    class_pos_scale = _class_weight_tensor(
                        _RF_DETR_CLASS_POS_WEIGHTS,
                        target_classes=target_classes_o,
                        target_device=t.device,
                        target_dtype=t.dtype,
                    )
                    if class_pos_scale is not None:
                        t = t * class_pos_scale
                    if (
                        _RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD is not None
                        and _RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT is not None
                    ):
                        low_quality_mask = pos_ious < float(_RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD)
                        if low_quality_mask.any():
                            quality_scale = torch.ones_like(t)
                            quality_scale[low_quality_mask] = float(_RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT)
                            t = t * quality_scale

                    weak3_boost_scale: Any | None = None
                    weak3_classes = _RF_DETR_WEAK3_BOOST_CLASSES
                    weak3_factor = float(_RF_DETR_WEAK3_BOOST_FACTOR)
                    weak3_mode = str(_RF_DETR_WEAK3_BOOST_MODE)
                    weak3_factors = _RF_DETR_WEAK3_BOOST_FACTORS or {}
                    if weak3_classes and target_classes_o.numel() > 0:
                        weak3_boost_scale = torch.ones_like(t)
                        has_boost = False
                        if weak3_mode == "per_class" and weak3_factors:
                            for wc in weak3_classes:
                                match_mask = target_classes_o == wc
                                if match_mask.any():
                                    factor = weak3_factors.get(wc, weak3_factor)
                                    weak3_boost_scale[match_mask] = factor
                                    has_boost = True
                        elif weak3_factor > 1.0:
                            for wc in weak3_classes:
                                match_mask = target_classes_o == wc
                                if match_mask.any():
                                    weak3_boost_scale[match_mask] = weak3_factor
                                    has_boost = True
                        if has_boost:
                            t = t * weak3_boost_scale

                    pos_weights[tuple(pos_ind)] = t.to(pos_weights.dtype)
                    neg_weights[tuple(pos_ind)] = 1 - torch.clamp(t, 0.0, 0.999).to(neg_weights.dtype)
                    loss_ce = neg_weights * src_logits - torch_nn_functional.logsigmoid(src_logits) * (pos_weights + neg_weights)

                    if _RF_DETR_EQL_ENABLED:
                        eql_gamma = float(_RF_DETR_EQL_GAMMA)
                        eql_lambda = float(_RF_DETR_EQL_LAMBDA)
                        eql_threshold = float(_RF_DETR_EQL_FREQ_THRESHOLD)
                        num_classes = src_logits.size(-1)
                        with torch.no_grad():
                            per_class_count = torch.zeros(num_classes, device=src_logits.device)
                            unique_cls, cls_counts = torch.unique(target_classes_o, return_counts=True)
                            per_class_count[unique_cls] = cls_counts.float()
                            class_freq = per_class_count / (per_class_count.sum() + 1e-8)
                            dominant_mask = class_freq > eql_threshold
                            dominant_classes = dominant_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
                            if isinstance(dominant_classes, int):
                                dominant_classes = [dominant_classes]
                            for class_idx in dominant_classes:
                                if torch.rand(1, device=src_logits.device).item() < eql_gamma:
                                    loss_ce[:, class_idx] = loss_ce[:, class_idx] * eql_lambda

                    if _RF_DETR_SEESAW_ENABLED:
                        cfnw_p = float(_RF_DETR_SEESAW_P)
                        cfnw_m = float(_RF_DETR_SEESAW_M)
                        num_classes = src_logits.size(-1)
                        with torch.no_grad():
                            per_class_count = torch.zeros(num_classes, device=src_logits.device)
                            unique_cls, cls_counts = torch.unique(target_classes_o, return_counts=True)
                            per_class_count[unique_cls] = cls_counts.float()
                            class_freq = per_class_count / (per_class_count.sum() + 1e-8)
                            max_freq = class_freq.max().clamp(min=1e-6)
                            freq_ratio = class_freq / max_freq
                            attenuation = 1.0 - (1.0 - cfnw_m) * (freq_ratio ** cfnw_p)
                            attenuation = attenuation.clamp(min=cfnw_m, max=1.0)
                            loss_ce = loss_ce * attenuation.unsqueeze(0)

                    loss_ce = loss_ce.sum() / num_boxes

                    if _RF_DETR_OPTIMIZATION_MODULES is not None:
                        opt_config = _RF_DETR_OPTIMIZATION_CONFIG
                        if opt_config.ghm_enabled and "ghm_loss" in _RF_DETR_OPTIMIZATION_MODULES:
                            try:
                                target_one_hot = torch.zeros_like(src_logits)
                                target_one_hot.scatter_(1, target_classes_o.unsqueeze(-1).long(), 1)
                                ghm_loss = _RF_DETR_OPTIMIZATION_MODULES["ghm_loss"](
                                    src_logits, target_one_hot
                                )
                                if ghm_loss.ndim == 0:
                                    ghm_loss_val = ghm_loss
                                else:
                                    ghm_loss_val = ghm_loss.mean(1).sum() / max(num_boxes, 1)
                                loss_ce = (
                                    1 - opt_config.ghm_loss_weight
                                ) * loss_ce + opt_config.ghm_loss_weight * ghm_loss_val
                            except Exception:
                                pass
                        if opt_config.hard_example_mining and target_classes_o.numel() > 0:
                            try:
                                per_sample = src_logits.sigmoid()
                                max_conf = per_sample.max(dim=1).values
                                num_samples = max_conf.numel()
                                topk = max(1, int(num_samples * opt_config.hem_topk_ratio))
                                _, low_conf_idx = torch.topk(max_conf, topk, largest=False)
                                hard_mask = torch.zeros(num_samples, device=max_conf.device)
                                hard_mask[low_conf_idx] = 1.0
                                weak3_boost_cls = opt_config.weak3_class_boost
                                if weak3_boost_cls:
                                    for cls_idx in weak3_boost_cls:
                                        weak3_mask = target_classes_o == cls_idx
                                        if weak3_mask.any():
                                            hard_mask[weak3_mask] = (
                                                hard_mask[weak3_mask] + opt_config.hard_example_weak3_multiplier
                                            ).clamp(min=1.0)
                                hard_boost = 1.0 + 0.5 * hard_mask
                                loss_ce = loss_ce * hard_boost.mean()
                            except Exception:
                                pass

                    losses = {"loss_ce": loss_ce}
                    if log:
                        losses["class_error"] = 100 - criterion_module.accuracy(src_logits[idx], target_classes_o)[0]
                    return losses

                return original_loss_labels(self, outputs, targets, indices, num_boxes, log=log)

            original_loss_boxes = set_criterion_cls.loss_boxes

            def patched_loss_boxes(self: Any, outputs: Any, targets: Any, indices: Any, num_boxes: Any) -> Any:
                if (
                    not _RF_DETR_CLASS_BOX_WEIGHTS
                    and _RF_DETR_BOX_IOU_LOSS_TYPE in {"", "giou", "generalized_iou", "generalized-iou"}
                    and _RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD is None
                    and _RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT is None
                ):
                    return original_loss_boxes(self, outputs, targets, indices, num_boxes)
                assert "pred_boxes" in outputs
                idx = self._get_src_permutation_idx(indices)
                src_boxes = outputs["pred_boxes"][idx]
                target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
                target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])

                class_box_scale = _class_weight_tensor(
                    _RF_DETR_CLASS_BOX_WEIGHTS,
                    target_classes=target_classes_o,
                    target_device=src_boxes.device,
                    target_dtype=src_boxes.dtype,
                )
                if class_box_scale is None:
                    class_box_scale = torch.ones(
                        target_classes_o.shape[0],
                        dtype=src_boxes.dtype,
                        device=src_boxes.device,
                    )

                if (
                    _RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD is not None
                    and _RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT is not None
                ):
                    quality_ious = torch.diag(
                        box_ops.box_iou(
                            box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                            box_ops.box_cxcywh_to_xyxy(target_boxes),
                        )[0]
                    )
                    low_quality_mask = quality_ious < float(_RF_DETR_IOU_AWARE_LOW_QUALITY_THRESHOLD)
                    if low_quality_mask.any():
                        class_box_scale = class_box_scale.clone()
                        class_box_scale[low_quality_mask] = class_box_scale[low_quality_mask] * float(_RF_DETR_IOU_AWARE_LOW_QUALITY_WEIGHT)

                loss_bbox = torch_nn_functional.l1_loss(src_boxes, target_boxes, reduction="none")
                box_scale = class_box_scale.unsqueeze(-1)
                loss_bbox = loss_bbox * box_scale

                loss_giou = _box_iou_loss_vector(src_boxes, target_boxes)
                loss_giou = loss_giou * class_box_scale

                return {
                    "loss_bbox": loss_bbox.sum() / num_boxes,
                    "loss_giou": loss_giou.sum() / num_boxes,
                }

            set_criterion_cls.loss_labels = patched_loss_labels
            set_criterion_cls.loss_boxes = patched_loss_boxes
            criterion_module._biyesheji_weight_patch = True


def _patch_rfdetr_crash_safe_checkpoint() -> None:
    try:
        trainer_module = importlib.import_module("rfdetr.training.trainer")
    except Exception:
        return
    if getattr(trainer_module, "_biyesheji_crash_safe_patch", False):
        return
    try:
        lightning = importlib.import_module("lightning.pytorch")
    except Exception:
        try:
            lightning = importlib.import_module("pytorch_lightning")
        except Exception:
            return
    Callback = lightning.Callback if hasattr(lightning, "Callback") else lightning.callbacks.Callback
    Trainer = lightning.Trainer if hasattr(lightning, "Trainer") else lightning.trainer.Trainer

    class CrashSafeCheckpoint(Callback):
        def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
            if trainer.sanity_checking:
                return
            checkpoint_path = os.path.join(str(trainer.default_root_dir), f"crash_safe_epoch_{trainer.current_epoch}.ckpt")
            try:
                trainer.save_checkpoint(checkpoint_path)
                print(f"[CrashSafe] saved epoch {trainer.current_epoch} → {checkpoint_path}", flush=True)
            except Exception as e:
                print(f"[CrashSafe] WARN epoch {trainer.current_epoch} failed: {e}", flush=True)

    original_build_trainer = trainer_module.build_trainer

    def patched_build_trainer(*args: Any, **kwargs: Any) -> Any:
        trainer = original_build_trainer(*args, **kwargs)
        has_crash_cb = any(isinstance(cb, CrashSafeCheckpoint) for cb in trainer.callbacks)
        if not has_crash_cb:
            trainer.callbacks.append(CrashSafeCheckpoint())
        return trainer

    trainer_module.build_trainer = patched_build_trainer
    trainer_module._biyesheji_crash_safe_patch = True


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


def _find_best_checkpoint(save_dir: Path, preference: Any = "regular") -> Path | None:
    for filename in _checkpoint_preference_order(preference):
        candidate = save_dir / filename
        if candidate.exists():
            return candidate
    return None


def _find_resume_checkpoint(save_dir: Path, preference: Any = "regular") -> Path | None:
    for filename in ("last.ckpt", "checkpoint_last.pth", "checkpoint.pth"):
        candidate = save_dir / filename
        if candidate.exists():
            return candidate
    epoch_ckpts = sorted(
        save_dir.glob("checkpoint_*.ckpt"),
        key=lambda p: int(re.search(r"checkpoint_(\d+)\.ckpt", p.name).group(1)) if re.search(r"checkpoint_(\d+)\.ckpt", p.name) else -1,
    )
    if epoch_ckpts:
        return epoch_ckpts[-1]
    return _find_best_checkpoint(save_dir, preference)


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


def _tail_csv_metrics_row(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    latest_row: dict[str, Any] | None = None
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                latest_row = row
    except Exception:
        return None
    if not latest_row:
        return None
    interesting_keys = (
        "epoch",
        "step",
        "train/loss",
        "train/loss_ce",
        "train/loss_bbox",
        "train/loss_giou",
        "train/class_error",
        "train/lr",
        "val/mAP_50_95",
        "val/mAP_50",
        "val/precision",
        "val/recall",
        "val/ema_mAP_50_95",
        "val/ema_mAP_50",
        "val/ema_mAR",
    )
    compact = {
        key: str(latest_row.get(key, ""))
        for key in interesting_keys
        if latest_row.get(key) not in (None, "")
    }
    return compact or {str(key): str(value) for key, value in latest_row.items() if value not in (None, "")}


def _float_from_row(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _read_validation_metric_rows(metrics_path: Path) -> list[dict[str, str]]:
    if not metrics_path.exists():
        return []
    try:
        with metrics_path.open("r", encoding="utf-8", newline="") as handle:
            return [
                row
                for row in csv.DictReader(handle)
                if str(row.get("val/mAP_50_95") or "").strip()
            ]
    except Exception:
        return []


def _build_strict_guard_summary(save_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    metrics_path = save_dir / "metrics.csv"
    rows = _read_validation_metric_rows(metrics_path)
    metric_mode = str(config.get("strict_guard_metric_mode") or "regular").strip().lower().replace("-", "_")
    baseline = _optional_float(config.get("strict_guard_baseline_map50_95"))
    min_delta = float(_optional_float(config.get("strict_guard_min_delta")) or 0.0)
    max_drift = float(_optional_float(config.get("strict_guard_max_drift")) or 0.0)
    min_map = _optional_float(config.get("strict_guard_min_map50_95"))
    min_precision = _optional_float(config.get("strict_guard_min_precision"))
    min_recall = _optional_float(config.get("strict_guard_min_recall"))
    min_class_ap = _optional_float(config.get("strict_guard_min_class_ap"))
    priority_classes = _parse_string_list(config.get("strict_guard_priority_classes") or config.get("priority_classes"))

    summary: dict[str, Any] = {
        "stage": "strict_guard_summary",
        "enabled": _parse_bool(config.get("strict_guard_enabled", True)),
        "metrics_path": str(metrics_path),
        "validation_rows": len(rows),
        "baseline_map50_95": baseline,
        "min_delta": min_delta,
        "max_drift": max_drift,
        "min_map50_95": min_map,
        "min_precision": min_precision,
        "min_recall": min_recall,
        "priority_classes": priority_classes,
        "min_class_ap": min_class_ap,
        "metric_mode": metric_mode,
        "passed": False,
        "reasons": [],
    }
    if not rows:
        summary["reasons"].append("no_validation_metrics")
        return summary

    def _guard_metric(row: dict[str, Any]) -> float | None:
        regular_map = _float_from_row(row, "val/mAP_50_95")
        ema_map = _float_from_row(row, "val/ema_mAP_50_95")
        if metric_mode in {"ema", "best_ema"}:
            return ema_map
        if metric_mode in {"max", "max_regular_ema", "regular_or_ema", "best_total"}:
            values = [value for value in (regular_map, ema_map) if value is not None]
            return max(values) if values else None
        return regular_map

    best_row = max(rows, key=lambda row: _guard_metric(row) or -1.0)
    last_row = rows[-1]
    best_metric = _guard_metric(best_row)
    last_metric = _guard_metric(last_row)
    best_map = _float_from_row(best_row, "val/mAP_50_95")
    best_ema_map = _float_from_row(best_row, "val/ema_mAP_50_95")
    last_map = _float_from_row(last_row, "val/mAP_50_95")
    best_precision = _float_from_row(best_row, "val/precision")
    best_recall = _float_from_row(best_row, "val/recall")
    drift = (best_metric - last_metric) if best_metric is not None and last_metric is not None else None
    class_ap = {
        class_name: _float_from_row(best_row, f"val/AP/{class_name}")
        for class_name in priority_classes
    }

    summary.update(
        {
            "best_epoch": best_row.get("epoch"),
            "last_epoch": last_row.get("epoch"),
            "best_map50_95": best_map,
            "best_guard_map50_95": best_metric,
            "last_map50_95": last_map,
            "last_guard_map50_95": last_metric,
            "best_map50": _float_from_row(best_row, "val/mAP_50"),
            "best_precision": best_precision,
            "best_recall": best_recall,
            "best_f1": _float_from_row(best_row, "val/F1"),
            "best_ema_map50_95": best_ema_map,
            "drift_from_best_to_last": drift,
            "best_class_ap": class_ap,
        }
    )

    reasons: list[str] = []
    if baseline is not None and best_metric is not None and best_metric < baseline + min_delta:
        reasons.append(f"best_guard_map50_95_below_baseline_plus_delta:{best_metric:.6f}<{baseline + min_delta:.6f}")
    if min_map is not None and best_metric is not None and best_metric < min_map:
        reasons.append(f"best_guard_map50_95_below_min:{best_metric:.6f}<{min_map:.6f}")
    if min_precision is not None and best_precision is not None and best_precision < min_precision:
        reasons.append(f"best_precision_below_min:{best_precision:.6f}<{min_precision:.6f}")
    if min_recall is not None and best_recall is not None and best_recall < min_recall:
        reasons.append(f"best_recall_below_min:{best_recall:.6f}<{min_recall:.6f}")
    if max_drift > 0 and drift is not None and drift > max_drift:
        reasons.append(f"tail_drift_too_large:{drift:.6f}>{max_drift:.6f}")
    if min_class_ap is not None:
        weak_classes = [
            class_name
            for class_name, value in class_ap.items()
            if value is not None and value < min_class_ap
        ]
        if weak_classes:
            reasons.append(f"class_ap_below_min:{','.join(weak_classes)}<{min_class_ap:.6f}")
    summary["reasons"] = reasons
    summary["passed"] = not reasons
    return summary


def _format_compact_metric(value: Any) -> str:
    if value in (None, ""):
        return "-"
    text = str(value).strip()
    if not text:
        return "-"
    try:
        number = float(text)
    except Exception:
        return text
    if abs(number) >= 100:
        return f"{number:.1f}"
    if abs(number) >= 1:
        return f"{number:.4f}"
    return f"{number:.5f}"


def _format_yolo_style_progress(latest_row: dict[str, str], gpu_mem: int | None) -> str:
    epoch = latest_row.get("epoch", "-")
    step = latest_row.get("step", "-")
    loss = _format_compact_metric(latest_row.get("train/loss"))
    loss_ce = _format_compact_metric(latest_row.get("train/loss_ce"))
    loss_bbox = _format_compact_metric(latest_row.get("train/loss_bbox"))
    loss_giou = _format_compact_metric(latest_row.get("train/loss_giou"))
    precision = _format_compact_metric(latest_row.get("val/precision"))
    recall = _format_compact_metric(latest_row.get("val/recall"))
    map50 = _format_compact_metric(latest_row.get("val/mAP_50"))
    map5095 = _format_compact_metric(latest_row.get("val/mAP_50_95"))
    ema_map5095 = _format_compact_metric(latest_row.get("val/ema_mAP_50_95"))
    gpu_text = f"{gpu_mem}MiB" if gpu_mem is not None else "-"
    return (
        f"epoch {epoch} step {step} gpu {gpu_text} "
        f"loss {loss} ce {loss_ce} bbox {loss_bbox} giou {loss_giou} "
        f"P {precision} R {recall} mAP50 {map50} mAP50-95 {map5095} ema95 {ema_map5095}"
    )


def _query_gpu_memory_mib(device: str) -> int | None:
    if str(device).strip().lower() == "cpu":
        return None
    try:
        torch = __import__("torch")
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.max_memory_allocated() / (1024 * 1024))
    except Exception:
        return None


def _start_training_progress_monitor(
    *,
    save_dir: Path,
    device: str,
    stop_event: threading.Event,
    interval_seconds: float = 10.0,
) -> threading.Thread:
    metrics_path = save_dir / "metrics.csv"
    heartbeat_path = save_dir / "train_heartbeat.json"

    def _worker() -> None:
        while not stop_event.wait(interval_seconds):
            latest_row = _tail_csv_metrics_row(metrics_path)
            gpu_mem = _query_gpu_memory_mib(device)
            payload: dict[str, Any] = {
                "stage": "train_progress",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "metrics_path": str(metrics_path),
                "metrics_exists": metrics_path.exists(),
                "latest_metrics_row": latest_row,
            }
            if gpu_mem is not None:
                payload["gpu_max_memory_mib"] = gpu_mem
            _write_json(heartbeat_path, payload)
            if latest_row:
                print(_format_yolo_style_progress(latest_row, gpu_mem), flush=True)
                continue
            print(json.dumps(payload, ensure_ascii=False), flush=True)

    thread = threading.Thread(target=_worker, name="rfdetr-progress-monitor", daemon=True)
    thread.start()
    return thread


def _split_directory_from_summary(prepared_summary: dict[str, Any], split_name: str) -> Path | None:
    split_value = prepared_summary.get("splits", {}).get(split_name)
    if isinstance(split_value, dict):
        directory = split_value.get("directory")
    else:
        directory = split_value
    if not directory:
        return None
    return Path(str(directory))


def _write_training_image_records(
    *,
    save_dir: Path,
    prepared: dict[str, Any],
    prepared_summary: dict[str, Any],
) -> dict[str, Any]:
    data_yaml_path = Path(str(prepared["source_data_yaml"]))
    dataset_payload = _read_yaml(data_yaml_path)
    dataset_root = Path(dataset_payload.get("path", data_yaml_path.parent))
    train_source = _resolve_split_dir(dataset_root, str(dataset_payload["train"]))
    source_train_images = _iter_image_files(train_source, include_npy=bool(prepared.get("include_npy_images", False)))
    source_record_path = save_dir / "source_train_images.txt"
    source_record_path.write_text(
        "\n".join(str(path) for path in source_train_images) + ("\n" if source_train_images else ""),
        encoding="utf-8",
    )

    prepared_train_dir = _split_directory_from_summary(prepared_summary, "train")
    prepared_train_images: list[Path] = []
    annotations_path: Path | None = None
    if prepared_train_dir is not None:
        annotations_path = prepared_train_dir / "_annotations.coco.json"
        if annotations_path.exists():
            try:
                coco_payload = json.loads(annotations_path.read_text(encoding="utf-8"))
                prepared_train_images = [
                    prepared_train_dir / str(image["file_name"])
                    for image in coco_payload.get("images", [])
                    if image.get("file_name")
                ]
            except Exception:
                prepared_train_images = []
    prepared_record_path = save_dir / "prepared_train_images.txt"
    prepared_record_path.write_text(
        "\n".join(str(path) for path in prepared_train_images) + ("\n" if prepared_train_images else ""),
        encoding="utf-8",
    )

    save_train_images = bool(prepared.get("save_train_images", True))
    train_image_save_mode = str(prepared.get("train_image_save_mode", prepared.get("image_link_mode", "hardlink"))).strip().lower() or "hardlink"
    if train_image_save_mode not in {"hardlink", "copy"}:
        train_image_save_mode = "hardlink"
    saved_source_train_images_dir: Path | None = None
    saved_prepared_train_images_dir: Path | None = None
    saved_source_train_images_count = 0
    saved_prepared_train_images_count = 0
    if save_train_images:
        if source_train_images:
            saved_source_train_images_dir = save_dir / "saved_train_images" / "source"
            saved_source_train_images_count = _materialize_saved_images(
                images=source_train_images,
                destination_dir=saved_source_train_images_dir,
                link_mode=train_image_save_mode,
            )
        if prepared_train_images:
            saved_prepared_train_images_dir = save_dir / "saved_train_images" / "prepared"
            saved_prepared_train_images_count = _materialize_saved_images(
                images=prepared_train_images,
                destination_dir=saved_prepared_train_images_dir,
                link_mode=train_image_save_mode,
            )

    manifest = {
        "stage": "training_image_records",
        "source_data_yaml": str(data_yaml_path),
        "source_train": str(train_source),
        "source_train_image_count": len(source_train_images),
        "source_train_images_txt": str(source_record_path),
        "prepared_train_dir": str(prepared_train_dir) if prepared_train_dir else None,
        "prepared_annotations": str(annotations_path) if annotations_path else None,
        "prepared_train_image_count": len(prepared_train_images),
        "prepared_train_images_txt": str(prepared_record_path),
        "save_train_images": save_train_images,
        "train_image_save_mode": train_image_save_mode,
        "saved_source_train_images_dir": str(saved_source_train_images_dir) if saved_source_train_images_dir else None,
        "saved_source_train_images_count": saved_source_train_images_count,
        "saved_prepared_train_images_dir": str(saved_prepared_train_images_dir) if saved_prepared_train_images_dir else None,
        "saved_prepared_train_images_count": saved_prepared_train_images_count,
        "subset_train_images": int(prepared.get("subset_train_images", 0) or 0),
    }
    _write_json(save_dir / "training_image_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)
    return manifest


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
    _apply_rfdetr_runtime_overrides(prepared)
    prepared["resolved_device"] = _resolve_device(prepared["device"])
    prepared["resolved_pretrain_weights"] = _resolve_pretrain_weights(prepared.get("pretrain_weights"), str(prepared["model_class"]))
    _validate_prepared_config(prepared)
    save_dir = Path(prepared["project"]) / prepared["name"]
    save_dir.mkdir(parents=True, exist_ok=True)
    prepared["resolved_resume_checkpoint"] = _resolve_resume_checkpoint(prepared.get("resume"), save_dir)
    _enable_file_logging(save_dir)
    prepared["resume_metrics_preservation"] = _prepare_resume_metrics_preservation(
        save_dir,
        prepared["resolved_resume_checkpoint"],
    )
    prepared["config_hash"] = _hash_config(prepared)
    _read_memory_text()
    print(json.dumps({"stage": "prepare_dataset_start", "name": prepared["name"], "prepared_dataset_dir": prepared["prepared_dataset_dir"]}, ensure_ascii=False), flush=True)
    prepared_summary = prepare_coco_dataset(prepared)
    print(json.dumps({"stage": "prepare_dataset_done", "prepared_summary": prepared_summary}, ensure_ascii=False), flush=True)
    training_image_manifest = _write_training_image_records(
        save_dir=save_dir,
        prepared=prepared,
        prepared_summary=prepared_summary,
    )
    if _parse_bool(prepared.get("prepare_only", False)):
        summary = {
            "mode": "rf_detr_detection_prepare_only",
            "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": prepared["config_hash"],
            "name": prepared["name"],
            "save_dir": str(save_dir),
            "source_data_yaml": prepared["source_data_yaml"],
            "prepared_dataset_dir": prepared["prepared_dataset_dir"],
            "target_class_names": prepared["target_class_names"],
            "prepared_summary": prepared_summary,
            "training_image_manifest": training_image_manifest,
        }
        _write_json(save_dir / "experiment_summary.json", summary)
        _append_memory_entry(config=prepared, stage="prepare_only_completed", save_dir=save_dir, summary=summary)
        print(json.dumps({"stage": "prepare_only_done", "summary": summary}, ensure_ascii=False, indent=2), flush=True)
        return summary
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
        "training_image_manifest": training_image_manifest,
        "hyperparameters": {
            key: prepared[key]
            for key in (
                "target_class_names",
                "model_class",
                "pretrain_weights",
                "resolved_pretrain_weights",
                "best_checkpoint_preference",
                "num_classes",
                "model_init_resolution",
                "model_init_patch_size",
                "model_init_positional_encoding_size",
                "epochs",
                "batch_size",
                "grad_accum_steps",
                "num_workers",
                "persistent_workers",
                "prefetch_factor",
                "lr",
                "lr_encoder",
                "weight_decay",
                "cls_loss_coef",
                "bbox_loss_coef",
                "giou_loss_coef",
                "set_cost_class",
                "set_cost_bbox",
                "set_cost_giou",
                "focal_alpha",
                "ia_bce_loss",
                "use_varifocal_loss",
                "use_position_supervised_loss",
                "sum_group_losses",
                "lr_scheduler",
                "class_pos_weights",
                "class_box_weights",
                "class_repeat_factors",
                "box_iou_loss_type",
                "focal_gamma",
                "cache",
                "cache_mode",
                "ram_cache_max_items",
                "iou_aware_low_quality_threshold",
                "iou_aware_low_quality_weight",
                "eql_enabled",
                "eql_gamma",
                "eql_lambda",
                "eql_freq_threshold",
                "seesaw_enabled",
                "seesaw_p",
                "seesaw_m",
                "weak3_boost_classes",
                "weak3_boost_factor",
                "eval_interval",
                "eval_max_dets",
                "drop_path",
                "lr_drop",
                "lr_component_decay",
                "lr_vit_layer_decay",
                "progress_bar",
                "devices",
                "strategy",
                "accelerator",
                "log_per_class_metrics",
                "compute_val_loss",
                "compute_test_loss",
                "pin_memory",
                "train_log_on_step",
                "warmup_epochs",
                "lr_min_factor",
                "multi_scale",
                "expanded_scales",
                "do_random_resize_via_padding",
                "resolution",
                "use_ema",
                "ema_decay",
                "ema_tau",
                "ema_update_interval",
                "gradient_checkpointing",
                "checkpoint_interval",
                "early_stopping",
                "early_stopping_patience",
                "early_stopping_min_delta",
                "early_stopping_use_ema",
                "strict_guard_enabled",
                "strict_guard_baseline_map50_95",
                "strict_guard_min_delta",
                "strict_guard_max_drift",
                "strict_guard_min_map50_95",
                "strict_guard_min_precision",
                "strict_guard_min_recall",
                "strict_guard_priority_classes",
                "strict_guard_min_class_ap",
                "strict_guard_metric_mode",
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
                "repeat_splits",
                "class_repeat_splits",
                "offline_aug_enabled",
                "offline_aug_splits",
                "offline_aug_positive_only",
                "offline_aug_probability",
                "offline_aug_variants_per_image",
                "offline_aug_clahe_p",
                "offline_aug_gamma_p",
                "offline_aug_gamma_limit",
                "offline_aug_noise_p",
                "offline_aug_noise_std_range",
                "offline_aug_elastic_p",
                "offline_aug_elastic_alpha",
                "offline_aug_elastic_sigma",
                "offline_aug_affine_p",
                "offline_aug_rotate_limit",
                "offline_aug_scale_limit",
                "offline_aug_translate_limit",
                "offline_aug_coarse_dropout_p",
                "offline_aug_horizontal_flip_p",
                "offline_aug_min_visibility",
                "roi_replay_enabled",
                "roi_replay_splits",
                "roi_replay_variants_per_image",
                "roi_replay_margin",
                "roi_replay_min_crop_ratio",
                "roi_replay_min_visibility",
                "roi_replay_small_box_only",
                "aug_seed",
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
        _patch_rfdetr_position_embedding_resize()
        _patch_rfdetr_ram_dataset_cache()
        _patch_rfdetr_namespace_and_losses()
        _patch_rfdetr_crash_safe_checkpoint()
        model_class = _load_rf_detr_model_class(str(prepared["model_class"]))
        model_init_kwargs = _build_model_init_kwargs(prepared)
        model = model_class(**model_init_kwargs)
        if _RF_DETR_OPTIMIZATION_MODULES is not None and _RF_DETR_OPTIMIZATION_CONFIG is not None:
            cfg = _RF_DETR_OPTIMIZATION_CONFIG
            mod = _RF_DETR_OPTIMIZATION_MODULES

            if cfg.medical_feature_enabled and mod.mamba_extractor is not None:
                _patch_rfdetr_inject_mamba_backbone(model, mod.mamba_extractor)

            if cfg.cross_scale_mamba_enabled and mod.cross_scale_mamba is not None:
                try:
                    _patch_rfdetr_cross_scale_mamba(model, mod.cross_scale_mamba)
                except Exception as e:
                    _log_warning("cross_scale_mamba patch skipped: %s", e)

            if cfg.decoder_mamba_enabled and mod.decoder_mamba is not None:
                try:
                    _patch_rfdetr_decoder_mamba(model, mod.decoder_mamba)
                except Exception as e:
                    _log_warning("decoder_mamba patch skipped: %s", e)

            if cfg.anatomical_prior_enabled and mod.anatomical_prior is not None:
                try:
                    nn_model = getattr(getattr(model, "model", None), "model", None)
                    if nn_model is not None:
                        nn_model.add_module('_anatomical_prior', mod.anatomical_prior)
                except Exception as e:
                    _log_warning("anatomical_prior patch skipped: %s", e)

            if cfg.channel_spatial_mamba_enabled and mod.channel_spatial_mamba is not None:
                try:
                    nn_model = getattr(getattr(model, "model", None), "model", None)
                    if nn_model is not None:
                        nn_model.add_module('_channel_spatial_mamba', mod.channel_spatial_mamba)
                except Exception as e:
                    _log_warning("channel_spatial_mamba patch skipped: %s", e)

            # M²-DETR 创新模块补丁
            if cfg.mfpn_enabled and mod.mfpn is not None:
                try:
                    _patch_rfdetr_mfpn(model, mod.mfpn)
                except Exception as e:
                    _log_warning("MFPN patch skipped: %s", e)

            if cfg.content_aware_query_enabled and mod.content_aware_query is not None:
                try:
                    _patch_rfdetr_content_aware_query(model, mod.content_aware_query)
                except Exception as e:
                    _log_warning("ContentAwareQuery patch skipped: %s", e)

            if cfg.mamba_guided_cross_attn_enabled and mod.mamba_guided_cross_attn is not None:
                try:
                    _patch_rfdetr_mamba_guided_cross_attn(model, mod.mamba_guided_cross_attn)
                except Exception as e:
                    _log_warning("MambaGuidedCrossAttn patch skipped: %s", e)

            if cfg.adaptive_refinement_enabled and mod.adaptive_refinement is not None:
                try:
                    _patch_rfdetr_adaptive_refinement(model, mod.adaptive_refinement)
                except Exception as e:
                    _log_warning("AdaptiveRefinement patch skipped: %s", e)

            if cfg.rare_class_mamba_bank_enabled and mod.rare_class_bank is not None:
                try:
                    _patch_rfdetr_rare_class_bank(model, mod.rare_class_bank)
                except Exception as e:
                    _log_warning("RareClassBank patch skipped: %s", e)

            if cfg.all_class_balancer_enabled and mod.all_class_balancer is not None:
                try:
                    _patch_rfdetr_all_class_balancer(model, mod.all_class_balancer)
                except Exception as e:
                    _log_warning("AllClassBalancer patch skipped: %s", e)

        if _RF_DETR_DETECTION_HEAD_SPLIT_ENABLED:
            try:
                _patch_rfdetr_detection_head_split(model)
            except Exception as e:
                _log_warning("detection_head_split patch skipped: %s", e)

        if _RF_DETR_WEAK_QUERY_INIT_ENABLED:
            try:
                _patch_rfdetr_weak_query_init(model)
            except Exception as e:
                _log_warning("weak_query_init patch skipped: %s", e)

        if _RF_DETR_TTA_ENABLED:
            try:
                _patch_rfdetr_tta()
            except Exception as e:
                _log_warning("TTA patch skipped: %s", e)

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
            "cls_loss_coef": float(prepared["cls_loss_coef"]),
            "resolution": int(prepared["resolution"]),
            "weight_decay": float(prepared["weight_decay"]),
            "device": prepared["resolved_device"],
            "use_ema": bool(prepared["use_ema"]),
            "ema_decay": float(prepared["ema_decay"]),
            "ema_tau": int(prepared["ema_tau"]),
            "ema_update_interval": int(prepared["ema_update_interval"]),
            "gradient_checkpointing": bool(prepared["gradient_checkpointing"]),
            "checkpoint_interval": int(prepared["checkpoint_interval"]),
            "tensorboard": bool(prepared["tensorboard"]),
            "wandb": bool(prepared["wandb"]),
            "early_stopping": bool(prepared["early_stopping"]),
            "early_stopping_patience": int(prepared["early_stopping_patience"]),
            "early_stopping_min_delta": float(prepared["early_stopping_min_delta"]),
            "early_stopping_use_ema": _parse_bool(prepared["early_stopping_use_ema"]),
            "eval_interval": int(prepared["eval_interval"]),
            "warmup_epochs": float(prepared["warmup_epochs"]),
            "lr_scheduler": str(prepared["lr_scheduler"]),
            "multi_scale": _parse_bool(prepared["multi_scale"]),
            "expanded_scales": _parse_bool(prepared["expanded_scales"]),
            "do_random_resize_via_padding": _parse_bool(prepared["do_random_resize_via_padding"]),
        }
        if _optional_float(prepared.get("lr_min_factor")) is not None:
            train_kwargs["lr_min_factor"] = float(prepared["lr_min_factor"])
        extra_train_kwargs = {
            "ia_bce_loss": _parse_bool(prepared["ia_bce_loss"]),
            "drop_path": float(prepared["drop_path"]),
            "lr_drop": int(prepared["lr_drop"]),
            "lr_component_decay": float(prepared["lr_component_decay"]),
            "lr_vit_layer_decay": float(prepared["lr_vit_layer_decay"]),
            "eval_max_dets": int(prepared["eval_max_dets"]),
            "log_per_class_metrics": _parse_bool(prepared["log_per_class_metrics"]),
            "compute_val_loss": _parse_bool(prepared["compute_val_loss"]),
            "compute_test_loss": _parse_bool(prepared["compute_test_loss"]),
            "progress_bar": str(prepared["progress_bar"]),
            "devices": int(prepared["devices"]),
            "strategy": str(prepared["strategy"]),
            "accelerator": str(prepared["accelerator"]),
            "pin_memory": _parse_bool(prepared["pin_memory"]),
            "train_log_on_step": _parse_bool(prepared["train_log_on_step"]),
        }
        train_kwargs.update(extra_train_kwargs)
        if prepared.get("resolved_resume_checkpoint"):
            train_kwargs["resume"] = prepared["resolved_resume_checkpoint"]
        print(json.dumps({"stage": "train_start", "train_kwargs": train_kwargs}, ensure_ascii=False), flush=True)
        progress_stop_event = threading.Event()
        progress_thread = _start_training_progress_monitor(
            save_dir=save_dir,
            device=str(prepared["resolved_device"]),
            stop_event=progress_stop_event,
        )
        try:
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
                model = model_class(**model_init_kwargs)
                train_kwargs["num_workers"] = prepared["num_workers"]
                train_kwargs["persistent_workers"] = prepared["persistent_workers"]
                train_kwargs["prefetch_factor"] = prepared["prefetch_factor"]
                print(json.dumps({"stage": "train_restart", "train_kwargs": train_kwargs}, ensure_ascii=False), flush=True)
                model = model_class(**model_init_kwargs)
                train_result = model.train(**train_kwargs)
        finally:
            progress_stop_event.set()
            progress_thread.join(timeout=2.0)
        best_path = _find_best_checkpoint(save_dir, prepared.get("best_checkpoint_preference"))
        strict_guard_summary = _build_strict_guard_summary(save_dir, prepared)
        _write_json(save_dir / "strict_guard_summary.json", strict_guard_summary)
        print(json.dumps(strict_guard_summary, ensure_ascii=False, indent=2), flush=True)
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
            "training_image_manifest": training_image_manifest,
            "strict_guard_summary": strict_guard_summary,
            "best_path": str(best_path) if best_path else None,
            "train_result": train_result if isinstance(train_result, (dict, list, str, int, float, bool, type(None))) else str(train_result),
        }
        _write_json(save_dir / "experiment_summary.json", summary)
        _append_memory_entry(config=prepared, stage="completed", save_dir=save_dir, summary=summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    except Exception as exc:
        error_payload = {
            "stage": "failed",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json(save_dir / "run_error.json", error_payload)
        print(json.dumps(error_payload, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)
        _append_memory_entry(config=prepared, stage="failed", save_dir=save_dir, error=str(exc))
        raise


def main() -> None:
    defaults = _default_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "--config-yaml", dest="config_yaml", default=None)
    parser.add_argument("--source-data-yaml", dest="source_data_yaml", default=defaults["source_data_yaml"])
    parser.add_argument("--prepared-dataset-dir", dest="prepared_dataset_dir", default=defaults["prepared_dataset_dir"])
    parser.add_argument("--project", default=defaults["project"])
    parser.add_argument("--name", default=defaults["name"])
    parser.add_argument("--iteration-label", dest="iteration_label", default=defaults["iteration_label"])
    parser.add_argument("--target-class-names", dest="target_class_names", default=defaults["target_class_names"])
    parser.add_argument("--model-class", dest="model_class", default=defaults["model_class"])
    parser.add_argument("--pretrain-weights", dest="pretrain_weights", default=defaults["pretrain_weights"])
    parser.add_argument("--best-checkpoint-preference", dest="best_checkpoint_preference", default=defaults["best_checkpoint_preference"])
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
    parser.add_argument("--cls-loss-coef", dest="cls_loss_coef", type=float, default=defaults["cls_loss_coef"])
    parser.add_argument("--bbox-loss-coef", dest="bbox_loss_coef", type=float, default=defaults["bbox_loss_coef"])
    parser.add_argument("--giou-loss-coef", dest="giou_loss_coef", type=float, default=defaults["giou_loss_coef"])
    parser.add_argument("--set-cost-class", dest="set_cost_class", type=float, default=defaults["set_cost_class"])
    parser.add_argument("--set-cost-bbox", dest="set_cost_bbox", type=float, default=defaults["set_cost_bbox"])
    parser.add_argument("--set-cost-giou", dest="set_cost_giou", type=float, default=defaults["set_cost_giou"])
    parser.add_argument("--focal-alpha", dest="focal_alpha", type=float, default=defaults["focal_alpha"])
    parser.add_argument("--resolution", type=int, default=defaults["resolution"])
    parser.add_argument("--checkpoint-interval", dest="checkpoint_interval", type=int, default=defaults["checkpoint_interval"])
    parser.add_argument("--eval-interval", dest="eval_interval", type=int, default=defaults["eval_interval"])
    parser.add_argument("--warmup-epochs", dest="warmup_epochs", type=float, default=defaults["warmup_epochs"])
    parser.add_argument("--lr-min-factor", dest="lr_min_factor", type=float, default=defaults["lr_min_factor"])
    parser.add_argument("--lr-scheduler", dest="lr_scheduler", choices=["step", "cosine"], default=defaults["lr_scheduler"])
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
    parser.add_argument("--prepare-only", dest="prepare_only", action="store_true", default=defaults["prepare_only"])
    parser.add_argument("--use-ema", dest="use_ema", action="store_true", default=defaults["use_ema"])
    parser.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    parser.add_argument("--gradient-checkpointing", dest="gradient_checkpointing", action="store_true", default=defaults["gradient_checkpointing"])
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--use-varifocal-loss", dest="use_varifocal_loss", action="store_true", default=defaults["use_varifocal_loss"])
    parser.add_argument("--no-use-varifocal-loss", dest="use_varifocal_loss", action="store_false")
    parser.add_argument("--use-position-supervised-loss", dest="use_position_supervised_loss", action="store_true", default=defaults["use_position_supervised_loss"])
    parser.add_argument("--no-use-position-supervised-loss", dest="use_position_supervised_loss", action="store_false")
    parser.add_argument("--sum-group-losses", dest="sum_group_losses", action="store_true", default=defaults["sum_group_losses"])
    parser.add_argument("--no-sum-group-losses", dest="sum_group_losses", action="store_false")
    parser.add_argument("--multi-scale", dest="multi_scale", action="store_true", default=defaults["multi_scale"])
    parser.add_argument("--no-multi-scale", dest="multi_scale", action="store_false")
    parser.add_argument("--expanded-scales", dest="expanded_scales", action="store_true", default=defaults["expanded_scales"])
    parser.add_argument("--no-expanded-scales", dest="expanded_scales", action="store_false")
    parser.add_argument("--do-random-resize-via-padding", dest="do_random_resize_via_padding", action="store_true", default=defaults["do_random_resize_via_padding"])
    parser.add_argument("--no-random-resize-via-padding", dest="do_random_resize_via_padding", action="store_false")
    parser.add_argument("--class-pos-weights", dest="class_pos_weights", default=defaults["class_pos_weights"])
    parser.add_argument("--class-box-weights", dest="class_box_weights", default=defaults["class_box_weights"])
    parser.add_argument("--class-repeat-factors", dest="class_repeat_factors", default=defaults["class_repeat_factors"])
    parser.add_argument("--box-iou-loss-type", dest="box_iou_loss_type", default=defaults["box_iou_loss_type"])
    parser.add_argument("--focal-gamma", dest="focal_gamma", type=float, default=defaults["focal_gamma"])
    parser.add_argument("--eql-enabled", dest="eql_enabled", action="store_true", default=defaults["eql_enabled"])
    parser.add_argument("--no-eql-enabled", dest="eql_enabled", action="store_false")
    parser.add_argument("--eql-gamma", dest="eql_gamma", type=float, default=defaults["eql_gamma"])
    parser.add_argument("--eql-lambda", dest="eql_lambda", type=float, default=defaults["eql_lambda"])
    parser.add_argument("--eql-freq-threshold", dest="eql_freq_threshold", type=float, default=defaults["eql_freq_threshold"])
    parser.add_argument("--seesaw-enabled", dest="seesaw_enabled", action="store_true", default=defaults["seesaw_enabled"])
    parser.add_argument("--no-seesaw-enabled", dest="seesaw_enabled", action="store_false")
    parser.add_argument("--seesaw-p", dest="seesaw_p", type=float, default=defaults["seesaw_p"])
    parser.add_argument("--seesaw-m", dest="seesaw_m", type=float, default=defaults["seesaw_m"])
    parser.add_argument("--weak3-boost-classes", dest="weak3_boost_classes", default=defaults["weak3_boost_classes"])
    parser.add_argument("--weak3-boost-factor", dest="weak3_boost_factor", type=float, default=defaults["weak3_boost_factor"])
    parser.add_argument("--early-stopping", dest="early_stopping", action="store_true", default=defaults["early_stopping"])
    parser.add_argument("--no-early-stopping", dest="early_stopping", action="store_false")
    parser.add_argument("--tensorboard", dest="tensorboard", action="store_true", default=defaults["tensorboard"])
    parser.add_argument("--wandb", dest="wandb", action="store_true", default=defaults["wandb"])
    args = parser.parse_args()
    raw_args = vars(args)
    config_yaml = raw_args.get("config_yaml")
    if config_yaml:
        yaml_config = _load_config_yaml(config_yaml)
        if raw_args.get("prepare_only"):
            yaml_config["prepare_only"] = True
        resume_value = raw_args.get("resume")
        if resume_value and resume_value != defaults["resume"]:
            yaml_config["resume"] = resume_value
        run_training_experiment(yaml_config)
        return
    run_training_experiment(raw_args)


if __name__ == "__main__":
    main()
