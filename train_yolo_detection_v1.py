from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import json
import math
import multiprocessing
import numpy as np
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

BOOTSTRAP_PROJECT_ROOT = Path(__file__).resolve().parent
BOOTSTRAP_EMBEDDED_ULTRALYTICS = BOOTSTRAP_PROJECT_ROOT / "ultralytics"
if BOOTSTRAP_EMBEDDED_ULTRALYTICS.is_dir():
    embedded_ultralytics_path = str(BOOTSTRAP_EMBEDDED_ULTRALYTICS)
    if embedded_ultralytics_path not in sys.path:
        # Prefer the repo-pinned Ultralytics fork over whatever is installed in the venv.
        sys.path.insert(0, embedded_ultralytics_path)

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

yaml: Any = importlib.import_module("yaml")
try:
    import albumentations as A
except Exception:
    A = None

PROJECT_ROOT = Path(__file__).resolve().parent
MEMORY_PATH = PROJECT_ROOT / "记忆.md"
EXTERNAL_PROFILE_DIR = PROJECT_ROOT / "configs" / "profiles"
LOCAL_MODEL_DIRS = [PROJECT_ROOT / "models"]


if A is not None:
    class LungROIAutoCrop(A.DualTransform):
        def __init__(self, margin: float = 0.08, min_area_ratio: float = 0.35, p: float = 1.0) -> None:
            super().__init__(p=p)
            self.margin = float(margin)
            self.min_area_ratio = float(min_area_ratio)

        @property
        def targets_as_params(self) -> list[str]:
            return ["image"]

        def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
            image = data["image"]
            return {"crop_coords": self._resolve_crop(image), "image_shape": image.shape[:2]}

        def apply(
            self,
            img: Any,
            crop_coords: tuple[int, int, int, int] = (),
            image_shape: tuple[int, int] = (),
            **params: Any,
        ) -> Any:
            x1, y1, x2, y2 = crop_coords
            cropped = img[y1:y2, x1:x2]
            if not image_shape:
                return cropped
            target_h, target_w = image_shape
            if cropped.shape[0] == target_h and cropped.shape[1] == target_w:
                return cropped
            try:
                import cv2

                return cv2.resize(cropped, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)
            except Exception:
                return cropped

        def apply_to_bboxes(
            self,
            bboxes: Any,
            crop_coords: tuple[int, int, int, int] = (),
            image_shape: tuple[int, int] = (),
            **params: Any,
        ) -> Any:
            if len(bboxes) == 0:
                return bboxes
            import numpy as np

            boxes = np.array(bboxes, dtype=np.float32, copy=True)
            if boxes.ndim != 2 or boxes.shape[1] < 4:
                return bboxes
            x1, y1, x2, y2 = crop_coords
            image_h, image_w = image_shape
            crop_w = max(x2 - x1, 1)
            crop_h = max(y2 - y1, 1)
            centers_x = boxes[:, 0] * image_w
            centers_y = boxes[:, 1] * image_h
            widths = boxes[:, 2] * image_w
            heights = boxes[:, 3] * image_h
            boxes_x1 = centers_x - widths * 0.5
            boxes_y1 = centers_y - heights * 0.5
            boxes_x2 = centers_x + widths * 0.5
            boxes_y2 = centers_y + heights * 0.5
            boxes_x1 = np.clip(boxes_x1, x1, x2)
            boxes_y1 = np.clip(boxes_y1, y1, y2)
            boxes_x2 = np.clip(boxes_x2, x1, x2)
            boxes_y2 = np.clip(boxes_y2, y1, y2)
            valid = (boxes_x2 > boxes_x1 + 1e-3) & (boxes_y2 > boxes_y1 + 1e-3)
            if not valid.any():
                return boxes[:0]
            boxes_x1 = boxes_x1[valid]
            boxes_y1 = boxes_y1[valid]
            boxes_x2 = boxes_x2[valid]
            boxes_y2 = boxes_y2[valid]
            transformed = np.stack(
                (
                    ((boxes_x1 + boxes_x2) * 0.5 - x1) / crop_w,
                    ((boxes_y1 + boxes_y2) * 0.5 - y1) / crop_h,
                    (boxes_x2 - boxes_x1) / crop_w,
                    (boxes_y2 - boxes_y1) / crop_h,
                ),
                axis=1,
            )
            if boxes.shape[1] > 4:
                transformed = np.concatenate((transformed, boxes[valid, 4:]), axis=1)
            return transformed.astype(np.float32, copy=False)

        def get_transform_init_args_names(self) -> tuple[str, ...]:
            return ("margin", "min_area_ratio")

        def _resolve_crop(self, image: Any) -> tuple[int, int, int, int]:
            try:
                import cv2
            except Exception:
                h, w = image.shape[:2]
                return (0, 0, w, h)
            h, w = image.shape[:2]
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else np.asarray(image)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                rows = np.flatnonzero(binary.max(axis=1) > 0)
                cols = np.flatnonzero(binary.max(axis=0) > 0)
            except Exception:
                return (0, 0, w, h)
            if rows.size == 0 or cols.size == 0:
                return (0, 0, w, h)
            x1 = int(cols[0])
            y1 = int(rows[0])
            x2 = int(cols[-1] + 1)
            y2 = int(rows[-1] + 1)
            margin_x = int((x2 - x1) * self.margin)
            margin_y = int((y2 - y1) * self.margin)
            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(w, x2 + margin_x)
            y2 = min(h, y2 + margin_y)
            if (x2 - x1) * (y2 - y1) < h * w * self.min_area_ratio:
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                target_w = max(int(w * self.min_area_ratio**0.5), x2 - x1)
                target_h = max(int(h * self.min_area_ratio**0.5), y2 - y1)
                x1 = max(0, center_x - target_w // 2)
                y1 = max(0, center_y - target_h // 2)
                x2 = min(w, x1 + target_w)
                y2 = min(h, y1 + target_h)
            return (x1, y1, x2, y2)


    class LungPatchCrop(A.DualTransform):
        def __init__(
            self,
            min_scale: float = 0.38,
            max_scale: float = 0.68,
            jitter: float = 0.08,
            focus_small: bool = True,
            p: float = 1.0,
        ) -> None:
            super().__init__(p=p)
            self.min_scale = float(min_scale)
            self.max_scale = float(max_scale)
            self.jitter = float(jitter)
            self.focus_small = bool(focus_small)

        @property
        def targets_as_params(self) -> list[str]:
            return ["image", "bboxes"]

        def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
            image = data["image"]
            return {
                "crop_coords": self._resolve_crop(image, data.get("bboxes")),
                "image_shape": image.shape[:2],
            }

        def apply(
            self,
            img: Any,
            crop_coords: tuple[int, int, int, int] = (),
            image_shape: tuple[int, int] = (),
            **params: Any,
        ) -> Any:
            x1, y1, x2, y2 = crop_coords
            cropped = img[y1:y2, x1:x2]
            if not image_shape:
                return cropped
            target_h, target_w = image_shape
            if cropped.shape[0] == target_h and cropped.shape[1] == target_w:
                return cropped
            try:
                import cv2

                return cv2.resize(cropped, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)
            except Exception:
                return cropped

        def apply_to_bboxes(
            self,
            bboxes: Any,
            crop_coords: tuple[int, int, int, int] = (),
            image_shape: tuple[int, int] = (),
            **params: Any,
        ) -> Any:
            if len(bboxes) == 0:
                return bboxes
            boxes = np.array(bboxes, dtype=np.float32, copy=True)
            if boxes.ndim != 2 or boxes.shape[1] < 4:
                return bboxes
            x1, y1, x2, y2 = crop_coords
            image_h, image_w = image_shape
            crop_w = max(x2 - x1, 1)
            crop_h = max(y2 - y1, 1)
            centers_x = boxes[:, 0] * image_w
            centers_y = boxes[:, 1] * image_h
            widths = boxes[:, 2] * image_w
            heights = boxes[:, 3] * image_h
            boxes_x1 = centers_x - widths * 0.5
            boxes_y1 = centers_y - heights * 0.5
            boxes_x2 = centers_x + widths * 0.5
            boxes_y2 = centers_y + heights * 0.5
            boxes_x1 = np.clip(boxes_x1, x1, x2)
            boxes_y1 = np.clip(boxes_y1, y1, y2)
            boxes_x2 = np.clip(boxes_x2, x1, x2)
            boxes_y2 = np.clip(boxes_y2, y1, y2)
            valid = (boxes_x2 > boxes_x1 + 1e-3) & (boxes_y2 > boxes_y1 + 1e-3)
            if not valid.any():
                return boxes[:0]
            boxes_x1 = boxes_x1[valid]
            boxes_y1 = boxes_y1[valid]
            boxes_x2 = boxes_x2[valid]
            boxes_y2 = boxes_y2[valid]
            transformed = np.stack(
                (
                    ((boxes_x1 + boxes_x2) * 0.5 - x1) / crop_w,
                    ((boxes_y1 + boxes_y2) * 0.5 - y1) / crop_h,
                    (boxes_x2 - boxes_x1) / crop_w,
                    (boxes_y2 - boxes_y1) / crop_h,
                ),
                axis=1,
            )
            if boxes.shape[1] > 4:
                transformed = np.concatenate((transformed, boxes[valid, 4:]), axis=1)
            return transformed.astype(np.float32, copy=False)

        def get_transform_init_args_names(self) -> tuple[str, ...]:
            return ("min_scale", "max_scale", "jitter", "focus_small")

        def _resolve_crop(self, image: Any, bboxes: Any) -> tuple[int, int, int, int]:
            h, w = image.shape[:2]
            if bboxes is not None and len(bboxes):
                boxes = np.array(bboxes, dtype=np.float32, copy=True)
                if boxes.ndim == 2 and boxes.shape[1] >= 4:
                    areas = boxes[:, 2] * boxes[:, 3]
                    index = int(np.argmin(areas)) if self.focus_small else int(np.random.randint(0, len(boxes)))
                    cx = float(boxes[index, 0] * w)
                    cy = float(boxes[index, 1] * h)
                    bw = float(max(boxes[index, 2] * w, 4.0))
                    bh = float(max(boxes[index, 3] * h, 4.0))
                    patch_scale = float(np.random.uniform(self.min_scale, self.max_scale))
                    crop_side = max(int(max(h, w) * patch_scale), int(max(bw, bh) * 2.4), min(h, w) // 5)
                    crop_w = min(w, max(crop_side, int(bw * 1.8)))
                    crop_h = min(h, max(crop_side, int(bh * 1.8)))
                    cx += float(np.random.uniform(-self.jitter, self.jitter) * crop_w)
                    cy += float(np.random.uniform(-self.jitter, self.jitter) * crop_h)
                    x1 = int(round(cx - crop_w * 0.5))
                    y1 = int(round(cy - crop_h * 0.5))
                    x1 = min(max(x1, 0), max(w - crop_w, 0))
                    y1 = min(max(y1, 0), max(h - crop_h, 0))
                    x2 = min(w, x1 + crop_w)
                    y2 = min(h, y1 + crop_h)
                    return (x1, y1, x2, y2)
            crop_scale = float(np.random.uniform(max(self.min_scale, 0.45), self.max_scale))
            crop_w = max(int(w * crop_scale), min(w, max(256, w // 2)))
            crop_h = max(int(h * crop_scale), min(h, max(256, h // 2)))
            x1 = max((w - crop_w) // 2, 0)
            y1 = max((h - crop_h) // 2, 0)
            return (x1, y1, min(w, x1 + crop_w), min(h, y1 + crop_h))


def _configure_console_output() -> None:
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    try:
        from ultralytics.utils import LOGGER

        for handler in LOGGER.handlers:
            if hasattr(handler, "setStream"):
                try:
                    handler.setStream(sys.stdout)
                except Exception:
                    pass
    except Exception:
        pass
    try:
        from ultralytics.utils.tqdm import TQDM
    except Exception:
        return
    if getattr(TQDM, "_ascii_console_patch", False):
        return

    def _generate_ascii_bar(self: Any, width: int = 12) -> str:
        if self.total is None:
            return "=" * width if self.closed else "-" * width
        frac = min(1.0, self.n / self.total)
        filled = int(frac * width)
        bar = "#" * filled + "-" * (width - filled)
        if filled < width and frac * width - filled > 0.5:
            bar = f"{bar[:filled]}>{bar[filled + 1:]}"
        return bar

    TQDM._generate_bar = _generate_ascii_bar
    TQDM._ascii_console_patch = True


def _patch_matplotlib_font_manager() -> None:
    try:
        import matplotlib.font_manager as font_manager
    except Exception:
        return
    manager = getattr(font_manager, "fontManager", None)
    addfont = getattr(manager, "addfont", None)
    if manager is None or addfont is None or getattr(addfont, "_biyesheji_safe_addfont_patch", False):
        return

    def patched_addfont(path: str | os.PathLike[str]) -> Any:
        try:
            return addfont(path)
        except RuntimeError as exc:
            message = str(exc)
            if "Can not load face" not in message and "unknown file format" not in message:
                raise
            print(
                json.dumps(
                    {
                        "stage": "matplotlib_font_skipped",
                        "font_path": str(path),
                        "error": message,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return None

    patched_addfont._biyesheji_safe_addfont_patch = True
    manager.addfont = patched_addfont


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    last_error: PermissionError | None = None
    for _ in range(15):
        try:
            with path.open("w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, indent=2)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.5)
    if last_error is not None:
        raise last_error


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    last_error: PermissionError | None = None
    for _ in range(15):
        try:
            path.write_text(content, encoding="utf-8")
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.5)
    if last_error is not None:
        raise last_error


def _backup_existing_run_artifacts(save_dir: Path, *, resume_mode: bool) -> Path | None:
    if not resume_mode or not save_dir.exists():
        return None
    candidates = [
        save_dir / "args.yaml",
        save_dir / "results.csv",
        save_dir / "results.png",
        save_dir / "confusion_matrix.png",
        save_dir / "confusion_matrix_normalized.png",
        save_dir / "train_batch0.jpg",
        save_dir / "train_batch1.jpg",
        save_dir / "train_batch2.jpg",
        save_dir / "val_batch0_labels.jpg",
        save_dir / "val_batch0_pred.jpg",
        save_dir / "val_batch1_labels.jpg",
        save_dir / "val_batch1_pred.jpg",
        save_dir / "val_batch2_labels.jpg",
        save_dir / "val_batch2_pred.jpg",
        save_dir / "experiment_manifest.json",
        save_dir / "evaluation_summary.json",
        save_dir / "experiment_summary.json",
        save_dir / "weights" / "best.pt",
        save_dir / "weights" / "last.pt",
    ]
    seen_candidate_keys = {str(path.resolve()) for path in candidates if path.exists()}
    for pattern in ("weights/*.pt", "train_batch*.jpg", "val_batch*.jpg", "*.png", "*.json"):
        for candidate in save_dir.glob(pattern):
            if not candidate.is_file():
                continue
            candidate_key = str(candidate.resolve())
            if candidate_key in seen_candidate_keys:
                continue
            candidates.append(candidate)
            seen_candidate_keys.add(candidate_key)
    existing = [path for path in candidates if path.exists()]
    if not existing:
        return None
    backup_dir = save_dir / f"backup_before_resume_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    for source in existing:
        target = backup_dir / source.relative_to(save_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return backup_dir


def _read_results_last_epoch(results_csv_path: Path) -> int:
    if not results_csv_path.exists():
        return 0
    last_epoch = 0
    with results_csv_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("epoch,"):
                continue
            epoch_text = line.split(",", 1)[0].strip()
            try:
                last_epoch = int(float(epoch_text))
            except ValueError:
                continue
    return max(last_epoch, 0)


def _read_results_best_row(results_csv_path: Path, metric_key: str = "metrics/mAP50-95(B)") -> dict[str, Any] | None:
    """Best row by metric_key from Ultralytics results.csv.

    Used for graceful summaries when training is interrupted (no results object returned).
    """
    if not results_csv_path.exists():
        return None
    best_row: dict[str, Any] | None = None
    best_metric = float("-inf")
    try:
        with results_csv_path.open("r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                if not row:
                    continue
                raw_metric = row.get(metric_key)
                try:
                    metric = float(raw_metric) if raw_metric is not None and str(raw_metric).strip() != "" else float("-inf")
                except Exception:
                    metric = float("-inf")
                if not math.isfinite(metric):
                    continue
                if metric > best_metric:
                    best_metric = metric
                    best_row = dict(row)
    except Exception:
        return None
    return best_row


def _float_or_none(value: Any) -> float | None:
    try:
        number = float(str(value).strip())
    except Exception:
        return None
    return number if np.isfinite(number) else None


def _read_numeric_results_rows(results_csv_path: Path) -> tuple[list[str], list[dict[str, float]]]:
    if not results_csv_path.exists():
        return [], []
    with results_csv_path.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        raw_rows = [dict(row) for row in reader if row]
    if not raw_rows:
        return [], []

    deduped_rows: dict[int, tuple[int, float, dict[str, float]]] = {}
    ordered_rows: list[dict[str, float]] = []
    for index, row in enumerate(raw_rows):
        epoch = _float_or_none(row.get("epoch"))
        if epoch is None:
            continue
        numeric_row: dict[str, float] = {"epoch": epoch}
        for key, value in row.items():
            key = str(key).strip()
            if not key:
                continue
            number = _float_or_none(value)
            if number is not None:
                numeric_row[key] = number
        epoch_key = int(epoch)
        time_value = numeric_row.get("time", float(index))
        previous = deduped_rows.get(epoch_key)
        if previous is None or (time_value, index) >= (previous[1], previous[0]):
            deduped_rows[epoch_key] = (index, time_value, numeric_row)
    if deduped_rows:
        ordered_rows = [item[2] for _, item in sorted(deduped_rows.items(), key=lambda pair: pair[0])]

    numeric_keys: list[str] = []
    for key in raw_rows[0].keys():
        key = str(key).strip()
        if key and key != "epoch" and any(key in row for row in ordered_rows):
            numeric_keys.append(key)
    return numeric_keys, ordered_rows


def _smooth_points(values: list[float], window: int = 5) -> list[float]:
    if len(values) < 3:
        return values
    window = min(max(int(window), 3), len(values))
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return values
    radius = window // 2
    smoothed: list[float] = []
    for idx in range(len(values)):
        start = max(0, idx - radius)
        end = min(len(values), idx + radius + 1)
        smoothed.append(float(np.mean(values[start:end])))
    return smoothed


def _plot_results_all_metrics(
    file: str | Path = "path/to/results.csv",
    dir: str | Path = "",
    on_plot: Any | None = None,
) -> list[Path]:
    import matplotlib.pyplot as plt

    save_dir = Path(file).parent if file else Path(dir)
    files = sorted(save_dir.glob("results*.csv"))
    if not files:
        raise AssertionError(f"No results.csv files found in {save_dir.resolve()}, nothing to plot.")

    first_keys, _ = _read_numeric_results_rows(files[0])
    columns = [key for key in first_keys if key != "epoch"]
    if not columns:
        raise AssertionError(f"No numeric result columns found in {files[0].resolve()}, nothing to plot.")

    if "metrics/mAP50-95(B)" in columns:
        columns = ["metrics/mAP50-95(B)"] + [key for key in columns if key != "metrics/mAP50-95(B)"]

    ncols = 4 if len(columns) >= 9 else min(3, max(1, len(columns)))
    nrows = int(math.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(max(14, 4.2 * ncols), max(5, 2.75 * nrows)), squeeze=False)
    flat_axes = axes.ravel()

    for csv_file in files:
        _, rows = _read_numeric_results_rows(csv_file)
        if not rows:
            continue
        x_values = [row["epoch"] for row in rows]
        for index, column in enumerate(columns):
            values = [row.get(column, float("nan")) for row in rows]
            if not any(np.isfinite(value) for value in values):
                continue
            ax = flat_axes[index]
            is_primary = column == "metrics/mAP50-95(B)"
            ax.plot(
                x_values,
                values,
                marker=".",
                linewidth=2.4 if is_primary else 1.5,
                markersize=5 if is_primary else 3,
                label=csv_file.stem,
            )
            if len(values) >= 5:
                ax.plot(x_values, _smooth_points(values), ":", linewidth=1.5, label="smooth")
            ax.set_title(column, fontsize=9, color="tab:red" if is_primary else "black")
            ax.grid(True, linewidth=0.4, alpha=0.35)

    for index in range(len(columns), len(flat_axes)):
        flat_axes[index].axis("off")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    output_paths = [save_dir / "results.png", save_dir / "results_all_metrics.png"]
    for output_path in output_paths:
        fig.savefig(output_path, dpi=220)
        if on_plot:
            on_plot(output_path)
    plt.close(fig)
    return output_paths


def _try_write_results_all_metrics_plots(save_dir: Path) -> list[str]:
    try:
        return [str(path) for path in _plot_results_all_metrics(file=save_dir / "results.csv")]
    except Exception as exc:
        print(
            json.dumps(
                {
                    "stage": "all_metrics_plot_skipped",
                    "results_csv": str(save_dir / "results.csv"),
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return []


def _patch_ultralytics_results_plotter() -> None:
    plotting_module = importlib.import_module("ultralytics.utils.plotting")
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    current = getattr(plotting_module, "plot_results", None)
    if getattr(current, "_biyesheji_all_metrics_plot_patch", False):
        return

    def patched_plot_results(
        file: str = "path/to/results.csv",
        dir: str = "",
        on_plot: Any | None = None,
    ) -> None:
        try:
            _plot_results_all_metrics(file=file, dir=dir, on_plot=on_plot)
        except Exception as exc:
            logger = getattr(plotting_module, "LOGGER", None)
            if logger is not None:
                logger.error(f"Plotting error for {file or dir}: {exc}")
            else:
                print(f"ERROR Plotting error for {file or dir}: {exc}", flush=True)

    patched_plot_results._biyesheji_all_metrics_plot_patch = True
    plotting_module.plot_results = patched_plot_results
    trainer_module.plot_results = patched_plot_results


def _select_resume_results_source(save_dir: Path, backup_dir: Path | None = None) -> tuple[Path | None, int]:
    candidates: list[Path] = []
    direct_results = save_dir / "results.csv"
    if direct_results.exists():
        candidates.append(direct_results)
    if backup_dir is not None:
        backup_results = backup_dir / "results.csv"
        if backup_results.exists():
            candidates.append(backup_results)
    for backup_path in sorted(save_dir.glob("backup_before_resume_*"), reverse=True):
        candidate = backup_path / "results.csv"
        if candidate.exists():
            candidates.append(candidate)
    best_path: Path | None = None
    best_epoch = -1
    seen: set[str] = set()
    for candidate in candidates:
        candidate_key = str(candidate.resolve())
        if candidate_key in seen:
            continue
        seen.add(candidate_key)
        candidate_epoch = _read_results_last_epoch(candidate)
        if candidate_epoch > best_epoch:
            best_path = candidate
            best_epoch = candidate_epoch
    return best_path, max(best_epoch, 0)


def _restore_resume_results_csv(save_dir: Path, backup_dir: Path | None = None) -> tuple[Path | None, int]:
    source_path, last_epoch = _select_resume_results_source(save_dir, backup_dir=backup_dir)
    if source_path is None:
        return None, 0
    target_path = save_dir / "results.csv"
    target_epoch = _read_results_last_epoch(target_path)
    if source_path != target_path and target_epoch < last_epoch:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
    return source_path, last_epoch


def _inspect_resume_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    try:
        checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return {
            "path": str(checkpoint_path),
            "resumable": False,
            "epoch": -1,
            "has_optimizer": False,
            "error": str(exc),
        }
    if not isinstance(checkpoint_payload, dict):
        return {
            "path": str(checkpoint_path),
            "resumable": False,
            "epoch": -1,
            "has_optimizer": False,
            "error": f"unexpected_checkpoint_type:{type(checkpoint_payload).__name__}",
        }
    epoch = checkpoint_payload.get("epoch")
    try:
        epoch_value = int(epoch) if epoch is not None else -1
    except Exception:
        epoch_value = -1
    has_optimizer = checkpoint_payload.get("optimizer") is not None
    return {
        "path": str(checkpoint_path),
        "resumable": epoch_value >= 0 and has_optimizer,
        "epoch": epoch_value,
        "has_optimizer": bool(has_optimizer),
        "error": None,
    }


def _extract_metric(results: Any) -> float:
    if hasattr(results, "results_dict"):
        metrics = getattr(results, "results_dict", {})
        if isinstance(metrics, dict):
            for key in ("metrics/mAP50-95(B)", "metrics/mAP50(B)"):
                if key in metrics:
                    return float(metrics[key])
    box_obj = getattr(results, "box", None)
    if box_obj is not None and hasattr(box_obj, "map"):
        return float(box_obj.map)
    return 0.0


def _patch_ultralytics_csv_write_retry() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer = trainer_module.BaseTrainer
    current = getattr(base_trainer, "save_metrics", None)
    if current is None or getattr(current, "_csv_retry_patch", False):
        return

    def _read_csv_header(path: Path) -> list[str]:
        if not path.exists() or path.stat().st_size == 0:
            return []
        with path.open("r", encoding="utf-8", newline="") as file:
            header = file.readline().strip()
        return [part.strip() for part in header.split(",")] if header else []

    def _format_csv_value(value: Any) -> str:
        if value is None:
            return ""
        try:
            numeric = float(value)
        except Exception:
            return str(value)
        if not math.isfinite(numeric):
            return ""
        return f"{numeric:.6g}"

    def _rewrite_csv_with_header(path: Path, fieldnames: list[str]) -> None:
        existing_rows: list[dict[str, Any]] = []
        if path.exists() and path.stat().st_size > 0:
            with path.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                existing_rows = [dict(row) for row in reader]
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in existing_rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        temp_path.replace(path)

    def save_metrics(self: Any, metrics: dict[str, Any]) -> None:
        keys, vals = list(metrics.keys()), list(metrics.values())
        t = time.time() - self.train_time_start
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        epoch_offset = int(str(os.environ.get("BIYESHEJI_CSV_EPOCH_OFFSET", "0")).strip() or "0")
        row_values = {"epoch": self.epoch + 1 + epoch_offset, "time": t, **dict(zip(keys, vals))}
        desired_fieldnames = ["epoch", "time", *keys]
        last_error: PermissionError | None = None
        for _ in range(30):
            try:
                fieldnames = _read_csv_header(self.csv)
                if not fieldnames:
                    fieldnames = desired_fieldnames
                    _rewrite_csv_with_header(self.csv, fieldnames)
                missing = [key for key in desired_fieldnames if key not in fieldnames]
                if missing:
                    fieldnames = [*fieldnames, *missing]
                    _rewrite_csv_with_header(self.csv, fieldnames)
                with self.csv.open("a", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=fieldnames)
                    writer.writerow({key: _format_csv_value(row_values.get(key, "")) for key in fieldnames})
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(1.0)
        if last_error is not None:
            raise last_error

    save_metrics._csv_retry_patch = True
    base_trainer.save_metrics = save_metrics


def _patch_ultralytics_resume_optimizer_mismatch() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer = trainer_module.BaseTrainer
    current = getattr(base_trainer, "_load_checkpoint_state", None)
    if current is None or getattr(current, "_biyesheji_resume_optimizer_patch", False):
        return

    def load_checkpoint_state(self: Any, ckpt: dict[str, Any]) -> None:
        optimizer_state = ckpt.get("optimizer")
        if optimizer_state is not None:
            # Fix KeyError: 'momentum' etc for SGD/AdamW optimizer state mismatch
            for group in optimizer_state.get("param_groups", []):
                if "momentum" not in group:
                    group["momentum"] = getattr(self.args, "momentum", 0.937)
                if "dampening" not in group:
                    group["dampening"] = 0.0
                if "weight_decay" not in group:
                    group["weight_decay"] = getattr(self.args, "weight_decay", 0.0005)
                if "nesterov" not in group:
                    group["nesterov"] = True
                if "maximize" not in group:
                    group["maximize"] = False
                if "foreach" not in group:
                    group["foreach"] = None
                if "differentiable" not in group:
                    group["differentiable"] = False
            try:
                self.optimizer.load_state_dict(optimizer_state)
            except ValueError as exc:
                message = str(exc)
                if "parameter group" not in message:
                    raise
                print(
                    json.dumps(
                        {
                            "stage": "resume_optimizer_state_skipped",
                            "reason": message,
                            "checkpoint": str(getattr(self.args, "model", "")),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        if ckpt.get("scaler") is not None:
            self.scaler.load_state_dict(ckpt["scaler"])
        if self.ema and ckpt.get("ema"):
            self.ema = trainer_module.ModelEMA(self.model)
            ema_state = ckpt["ema"].float().state_dict()
            try:
                incompatible = self.ema.ema.load_state_dict(ema_state, strict=False)
                if incompatible.missing_keys or incompatible.unexpected_keys:
                    print(
                        json.dumps(
                            {
                                "stage": "resume_ema_state_partial",
                                "missing_keys": list(incompatible.missing_keys),
                                "unexpected_keys": list(incompatible.unexpected_keys),
                                "checkpoint": str(getattr(self.args, "model", "")),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            except RuntimeError as exc:
                print(
                    json.dumps(
                        {
                            "stage": "resume_ema_state_skipped",
                            "reason": str(exc),
                            "checkpoint": str(getattr(self.args, "model", "")),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            self.ema.updates = ckpt.get("updates", getattr(self.ema, "updates", 0))
        self.best_fitness = ckpt.get("best_fitness", 0.0)

    load_checkpoint_state._biyesheji_resume_optimizer_patch = True
    base_trainer._load_checkpoint_state = load_checkpoint_state


def _read_forced_args_source_payload() -> dict[str, Any]:
    source_yaml = str(os.environ.get("BIYESHEJI_FORCE_ARGS_SOURCE", "")).strip()
    if not source_yaml:
        return {}
    source_path = Path(source_yaml)
    if not source_path.exists():
        return {}
    payload = yaml.safe_load(source_path.read_text(encoding="utf-8")) or {}
    return _normalize_yaml_payload_keys(payload) if isinstance(payload, dict) else {}


def _normalize_yaml_payload_keys(payload: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        normalized[str(key).replace("-", "_")] = value
    return normalized


def _get_resume_override_keys() -> set[str]:
    return {
        "data",
        "epochs",
        "imgsz",
        "batch",
        "device",
        "project",
        "name",
        "exist_ok",
        "close_mosaic",
        "augmentations",
        "save_period",
        "workers",
        "cache",
        "patience",
        "time",
        "freeze",
        "val",
        "plots",
        "deterministic",
        "amp",
        "rect",
        "fraction",
        "multi_scale",
        "prefetch_factor",
        "pin_memory",
        "persistent_workers",
        "ram_cache_max_workers",
        "optimizer",
        "momentum",
        "warmup_momentum",
        "cos_lr",
        "mosaic",
        "mixup",
        "copy_paste",
        "fliplr",
        "translate",
        "scale",
        "degrees",
        "erasing",
        "auto_augment",
        "single_cls",
        "save_json",
    }


def _get_ultralytics_passthrough_only_keys() -> set[str]:
    return {
        "profile",
        "config_yaml",
        "iteration_label",
        "parent_run_name",
        "parent_checkpoint",
        "resume_checkpoint",
        "final_eval",
        "final_eval_splits",
        "eval_conf",
        "eval_iou",
        "eval_imgsz",
        "eval_tta",
        "plot_label_mode",
        "advanced_flags",
        "prefetch_factor",
        "pin_memory",
        "persistent_workers",
        "ram_cache_max_workers",
        "to_gray_prob",
        "clahe_prob",
        "brightness_contrast_prob",
        "gamma_prob",
        "gauss_noise_prob",
        "image_compression_prob",
        "focal_gamma",
        "focal_alpha",
        "cls_loss_mode",
        "cls_pos_weight",
        "cls_neg_weight",
        "cls_quality_min_score",
        "cls_quality_gamma",
        "cls_per_class_weights",
        "cls_per_class_weights_mode",
        "cls_loss_display_scale",
        "roi_crop",
        "roi_crop_prob",
        "roi_crop_margin",
        "roi_min_area_ratio",
        "patch_crop",
        "patch_crop_prob",
        "patch_crop_min_scale",
        "patch_crop_max_scale",
        "patch_crop_jitter",
        "patch_crop_focus_small",
        "ciou_top_weight",
        "ciou_bottom_weight",
        "ciou_left_weight",
        "ciou_right_weight",
        "dice_loss_gain",
        "thin_box_enabled",
        "thin_box_threshold",
        "thin_box_boost",
        "enable_dcnv2",
        "model_cfg",
        "pretrained_weights",
        "fallback_model",
        "init_from_scratch",
        "multitask_cls",
        "multitask_cls_gain",
        "multitask_cls_loss",
        "multitask_cls_pos_weight",
        "multitask_cls_neg_weight",
        "multitask_cls_focal_gamma",
        "multitask_cls_focal_alpha",
        "multitask_cls_mode",
        "multitask_cls_backbone",
        "multitask_cls_backbone_path",
        "multitask_cls_backbone_trainable",
        "multitask_cls_backbone_dropout",
        "multitask_cls_refine_det",
        "multitask_cls_refine_aux",
        "progressive_unfreeze_epoch",
        "progressive_unfreeze_freeze",
        "smart_early_stop",
        "smart_early_stop_min_epochs",
        "smart_early_stop_overfit_patience",
        "smart_early_stop_metric_delta",
        "smart_early_stop_val_delta",
        "smart_early_stop_gap_ratio",
        "smart_early_stop_plateau_window",
        "smart_early_stop_plateau_spread",
        "smart_early_stop_post_unfreeze_grace",
        "smart_early_stop_degrade_patience",
        "smart_early_stop_metric_drop",
        "smart_early_stop_min_gain_after_unfreeze",
        "smart_early_stop_precision_delta",
        "smart_early_stop_recall_delta",
        "smart_early_stop_hard_patience",
        "smart_early_stop_plateau_patience",
        "smart_early_stop_loss_patience",
        "smart_early_stop_val_box_delta",
        "smart_early_stop_val_cls_delta",
        "smart_early_stop_val_dfl_delta",
        "smart_early_stop_aux_cls_delta",
        "smart_early_stop_raw_bce_delta",
        "smart_early_stop_metric_floor",
        "smart_early_stop_map50_floor",
        "smart_early_stop_precision_floor",
        "smart_early_stop_recall_floor",
        "smart_early_stop_floor_patience",
        "smart_early_stop_min_acceptable_metric",
        "smart_early_stop_catastrophic_epochs",
        "smart_early_stop_map50_delta",
        "smart_early_stop_map50_drop",
        "smart_early_stop_early_gap_window",
        "smart_early_stop_early_gap_drop",
        "smart_early_stop_zero_metric_epochs",
        "smart_early_stop_cls_zero_patience",
        "sam_rho",
        "sam_adaptive",
    }


def _patch_ultralytics_cfg_custom_keys() -> None:
    cfg_module = importlib.import_module("ultralytics.cfg")
    current = getattr(cfg_module, "check_dict_alignment", None)
    if current is None or getattr(current, "_biyesheji_custom_cfg_keys_patch", False):
        return

    ignored_keys = _get_ultralytics_passthrough_only_keys()

    def patched_check_dict_alignment(base: Any, custom: Any) -> Any:
        if isinstance(custom, dict):
            custom = {key: value for key, value in custom.items() if key not in ignored_keys}
        return current(base, custom)

    patched_check_dict_alignment._biyesheji_custom_cfg_keys_patch = True
    cfg_module.check_dict_alignment = patched_check_dict_alignment


def _patch_ultralytics_resume_runtime_overrides() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer = trainer_module.BaseTrainer
    current = getattr(base_trainer, "check_resume", None)
    if current is None or getattr(current, "_biyesheji_resume_runtime_override_patch", False):
        return

    override_keys = _get_resume_override_keys()

    def patched_check_resume(self: Any, overrides: dict[str, Any]) -> None:
        current(self, overrides)
        if not getattr(self.args, "resume", False):
            return
        source_payload = _read_forced_args_source_payload()
        for key in override_keys:
            if key in source_payload:
                setattr(self.args, key, source_payload[key])
        if isinstance(overrides, dict):
            for key in override_keys:
                if key in overrides:
                    setattr(self.args, key, overrides[key])

    patched_check_resume._biyesheji_resume_runtime_override_patch = True
    base_trainer.check_resume = patched_check_resume


def _patch_ultralytics_args_yaml_resume_flag() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer = trainer_module.BaseTrainer
    current = getattr(base_trainer, "__init__", None)
    if current is None or getattr(current, "_biyesheji_args_yaml_resume_patch", False):
        return

    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        current(self, *args, **kwargs)
        args_path = Path(str(self.save_dir)) / "args.yaml"
        results_path = Path(str(self.save_dir)) / "results.csv"
        if not args_path.exists():
            if not results_path.exists():
                source_csv = str(os.environ.get("BIYESHEJI_FORCE_RESULTS_SOURCE", "")).strip()
                if source_csv:
                    source_path = Path(source_csv)
                    if source_path.exists():
                        results_path.write_text(source_path.read_text(encoding="utf-8"), encoding="utf-8")
            return
        source_yaml = str(os.environ.get("BIYESHEJI_FORCE_ARGS_SOURCE", "")).strip()
        if source_yaml:
            source_path = Path(source_yaml)
            if source_path.exists():
                args_path.write_text(source_path.read_text(encoding="utf-8"), encoding="utf-8")
        source_csv = str(os.environ.get("BIYESHEJI_FORCE_RESULTS_SOURCE", "")).strip()
        if source_csv and not results_path.exists():
            source_path = Path(source_csv)
            if source_path.exists():
                results_path.write_text(source_path.read_text(encoding="utf-8"), encoding="utf-8")
        if str(os.environ.get("BIYESHEJI_FORCE_ARGS_RESUME_TRUE", "")).strip().lower() not in {"1", "true", "yes", "y", "on"}:
            return
        payload = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            return
        payload["resume"] = True
        args_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    patched_init._biyesheji_args_yaml_resume_patch = True
    base_trainer.__init__ = patched_init


def _patch_ultralytics_albumentations() -> None:
    augment_module = importlib.import_module("ultralytics.data.augment")
    albumentations_cls = augment_module.Albumentations
    current = getattr(albumentations_cls, "__init__", None)
    if current is None or getattr(current, "_biyesheji_albumentations_patch", False):
        return

    original_init = current

    def patched_init(self: Any, p: float = 1.0, transforms: list | None = None) -> None:
        if transforms is not None:
            original_init(self, p=p, transforms=transforms)
            return
        try:
            import albumentations as A
        except Exception:
            original_init(self, p=p, transforms=transforms)
            return

        def _env_float(name: str, default: float) -> float:
            raw = os.environ.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            return float(raw)

        def _env_bool(name: str, default: bool = False) -> bool:
            raw = os.environ.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

        custom_transforms = []
        if _env_bool("BIYESHEJI_ROI_CROP", False) and _env_float("BIYESHEJI_ROI_CROP_P", 0.0) > 0:
            custom_transforms.append(
                LungROIAutoCrop(
                    margin=_env_float("BIYESHEJI_ROI_CROP_MARGIN", 0.08),
                    min_area_ratio=_env_float("BIYESHEJI_ROI_MIN_AREA_RATIO", 0.35),
                    p=_env_float("BIYESHEJI_ROI_CROP_P", 1.0),
                )
            )
        if _env_bool("BIYESHEJI_PATCH_CROP", False) and _env_float("BIYESHEJI_PATCH_CROP_P", 0.0) > 0:
            custom_transforms.append(
                LungPatchCrop(
                    min_scale=_env_float("BIYESHEJI_PATCH_CROP_MIN_SCALE", 0.38),
                    max_scale=_env_float("BIYESHEJI_PATCH_CROP_MAX_SCALE", 0.68),
                    jitter=_env_float("BIYESHEJI_PATCH_CROP_JITTER", 0.08),
                    focus_small=_env_bool("BIYESHEJI_PATCH_CROP_FOCUS_SMALL", True),
                    p=_env_float("BIYESHEJI_PATCH_CROP_P", 1.0),
                )
            )
        # 医学专用数据增强 - 论文 3.5 节
        if _env_bool("BIYESHEJI_MEDICAL_ENHANCE", True):
            # 对比度增强
            if _env_float("BIYESHEJI_CLAHE_P", 0.1) > 0:
                custom_transforms.append(A.CLAHE(p=_env_float("BIYESHEJI_CLAHE_P", 0.1)))
            # 亮度对比度调整
            if _env_float("BIYESHEJI_BRIGHTNESS_CONTRAST_P", 0.06) > 0:
                custom_transforms.append(A.RandomBrightnessContrast(p=_env_float("BIYESHEJI_BRIGHTNESS_CONTRAST_P", 0.06)))
            # Gamma调整
            if _env_float("BIYESHEJI_GAMMA_P", 0.05) > 0:
                custom_transforms.append(A.RandomGamma(p=_env_float("BIYESHEJI_GAMMA_P", 0.05)))
            # 高斯噪声
            if _env_float("BIYESHEJI_GAUSS_NOISE_P", 0.04) > 0:
                custom_transforms.append(A.GaussNoise(p=_env_float("BIYESHEJI_GAUSS_NOISE_P", 0.04)))
        custom_transforms.extend(
            [
            A.Blur(p=0.01),
            A.MedianBlur(p=0.01),
            A.ToGray(p=_env_float("BIYESHEJI_TO_GRAY_P", 0.01)),
            A.ImageCompression(quality_range=(80, 100), p=_env_float("BIYESHEJI_IMAGE_COMPRESSION_P", 0.0)),
            ]
        )
        original_init(self, p=p, transforms=custom_transforms)
        requires_bbox_targets = any(
            hasattr(transform, "apply_to_bboxes")
            or "bboxes" in getattr(transform, "targets_as_params", [])
            for transform in custom_transforms
        )
        if requires_bbox_targets and not getattr(self, "contains_spatial", False):
            self.contains_spatial = True
            self.transform = A.Compose(
                custom_transforms,
                bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
            )
            if hasattr(self.transform, "set_random_seed"):
                self.transform.set_random_seed(torch.initial_seed())

    patched_init._biyesheji_albumentations_patch = True
    albumentations_cls.__init__ = patched_init


def _patch_ultralytics_dataloader() -> None:
    build_module = importlib.import_module("ultralytics.data.build")
    detect_train_module = importlib.import_module("ultralytics.models.yolo.detect.train")
    current = getattr(build_module, "build_dataloader", None)
    if current is None or getattr(current, "_biyesheji_dataloader_patch", False):
        return

    def _env_int(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return int(raw)

    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

    loader_cls = build_module.InfiniteDataLoader
    reset_current = getattr(loader_cls, "reset", None)
    if reset_current is not None and not getattr(reset_current, "_biyesheji_reset_patch", False):
        original_reset = reset_current

        def patched_reset(self: Any) -> None:
            iterator = getattr(self, "iterator", None)
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
            self.iterator = None
            gc.collect()
            original_reset(self)

        patched_reset._biyesheji_reset_patch = True
        loader_cls.reset = patched_reset

    def patched_build_dataloader(
        dataset: Any,
        batch: int,
        workers: int,
        shuffle: bool = True,
        rank: int = -1,
        drop_last: bool = False,
        pin_memory: bool = True,
    ) -> Any:
        batch = min(batch, len(dataset))
        nd = torch.cuda.device_count()
        cpu_count = os.cpu_count() or 1
        requested_workers = max(int(workers), 0)
        nw = min(cpu_count // max(nd, 1), requested_workers)
        dataset_cache = str(getattr(dataset, "cache", "") or "").strip().lower()
        if os.name == "nt" and dataset_cache == "ram" and nw > 0:
            nw = min(nw, max(_env_int("BIYESHEJI_RAM_CACHE_MAX_WORKERS", 1), 0))
        sampler = (
            None
            if rank == -1
            else build_module.distributed.DistributedSampler(dataset, shuffle=shuffle)
            if shuffle
            else build_module.ContiguousDistributedSampler(dataset)
        )
        generator = torch.Generator()
        generator.manual_seed(6148914691236517205 + build_module.RANK)
        prefetch_factor = None
        if nw > 0:
            prefetch_factor = max(_env_int("BIYESHEJI_DATALOADER_PREFETCH_FACTOR", 4), 1)
        loader_kwargs = {
            "dataset": dataset,
            "batch_size": batch,
            "shuffle": shuffle and sampler is None,
            "num_workers": nw,
            "sampler": sampler,
            "prefetch_factor": prefetch_factor,
            "pin_memory": nd > 0 and pin_memory and _env_bool("BIYESHEJI_DATALOADER_PIN_MEMORY", True),
            "persistent_workers": nw > 0 and _env_bool("BIYESHEJI_DATALOADER_PERSISTENT_WORKERS", True),
            "collate_fn": getattr(dataset, "collate_fn", None),
            "worker_init_fn": build_module.seed_worker,
            "generator": generator,
            "drop_last": drop_last and len(dataset) % batch != 0,
        }
        try:
            dataloader = build_module.InfiniteDataLoader(**loader_kwargs)
        except PermissionError as exc:
            if nw <= 0:
                raise
            print(
                json.dumps(
                    {
                        "stage": "dataloader_worker_fallback",
                        "reason": str(exc),
                        "requested_workers": nw,
                        "fallback_workers": 0,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            loader_kwargs["num_workers"] = 0
            loader_kwargs["prefetch_factor"] = None
            loader_kwargs["persistent_workers"] = False
            dataloader = build_module.InfiniteDataLoader(**loader_kwargs)
        return dataloader

    patched_build_dataloader._biyesheji_dataloader_patch = True
    build_module.build_dataloader = patched_build_dataloader
    detect_train_module.build_dataloader = patched_build_dataloader


def _patch_ultralytics_ram_cache_check() -> None:
    base_module = importlib.import_module("ultralytics.data.base")
    dataset_cls = base_module.BaseDataset
    current = getattr(dataset_cls, "check_cache_ram", None)
    if current is None or getattr(current, "_biyesheji_ram_cache_margin_patch", False):
        return

    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return float(raw)

    def _env_str(name: str, default: str = "") -> str:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return str(raw).strip()

    def patched_check_cache_ram(self: Any, safety_margin: float = 0.5) -> bool:
        margin = max(_env_float("BIYESHEJI_RAM_CACHE_SAFETY_MARGIN", safety_margin), 0.0)
        return current(self, safety_margin=margin)

    patched_check_cache_ram._biyesheji_ram_cache_margin_patch = True
    dataset_cls.check_cache_ram = patched_check_cache_ram


def _configure_torch_runtime(prepared: dict[str, Any]) -> None:
    cuda_alloc_conf = str(prepared.get("cuda_alloc_conf") or "").strip()
    if cuda_alloc_conf:
        use_new_allocator_env = True
        version_text = str(getattr(torch, "__version__", "") or "")
        try:
            version_parts = version_text.split(".")
            major = int(version_parts[0])
            minor_text = "".join(ch for ch in version_parts[1] if ch.isdigit()) if len(version_parts) > 1 else "0"
            minor = int(minor_text or "0")
            use_new_allocator_env = (major, minor) >= (2, 9)
        except Exception:
            use_new_allocator_env = True

        allocator_env_name = "PYTORCH_ALLOC_CONF" if use_new_allocator_env else "PYTORCH_CUDA_ALLOC_CONF"
        legacy_env_name = "PYTORCH_CUDA_ALLOC_CONF" if use_new_allocator_env else "PYTORCH_ALLOC_CONF"
        os.environ[allocator_env_name] = cuda_alloc_conf
        os.environ.pop(legacy_env_name, None)
        print(
            json.dumps(
                {
                    "stage": "torch_allocator_config",
                    "env": allocator_env_name,
                    "value": cuda_alloc_conf,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            torch.backends.cudnn.benchmark = not bool(prepared.get("deterministic"))
        except Exception:
            pass
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
        except Exception:
            pass
        try:
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
        gpu_memory_fraction = prepared.get("gpu_memory_fraction")
        primary_device = _primary_cuda_device_index(prepared.get("device"))
        if gpu_memory_fraction is not None and primary_device is not None:
            try:
                fraction = float(gpu_memory_fraction)
                if 0.0 < fraction <= 1.0:
                    torch.cuda.init()
                    torch.cuda.set_device(primary_device)
                    torch.cuda.current_device()
                    memory_api = getattr(torch.cuda, "memory", None)
                    setter = getattr(memory_api, "set_per_process_memory_fraction", None)
                    if setter is None:
                        setter = torch.cuda.set_per_process_memory_fraction
                    setter(fraction)
                    print(
                        json.dumps(
                            {
                                "stage": "single_gpu_memory_fraction",
                                "device": primary_device,
                                "gpu_memory_fraction": fraction,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            except Exception as exc:
                print(
                    json.dumps(
                        {
                            "stage": "single_gpu_memory_fraction_warning",
                            "device": primary_device,
                            "gpu_memory_fraction": gpu_memory_fraction,
                            "error": str(exc),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _numeric_multi_scale_value(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return max(float(value), 0.0)
    if value is None:
        return 0.0
    text = str(value).strip().lower()
    if text in {"", "none", "null", "false", "off", "no", "n", "0"}:
        return 0.0
    if text in {"true", "on", "yes", "y"}:
        return 1.0
    try:
        return max(float(text), 0.0)
    except Exception:
        return 0.0


def _ultralytics_multi_scale_enabled(value: Any) -> bool:
    return _numeric_multi_scale_value(value) > 0.0


def _patch_ultralytics_detection_loss() -> None:
    loss_module = importlib.import_module("ultralytics.utils.loss")
    train_module = importlib.import_module("ultralytics.models.yolo.detect.train")
    detection_loss_cls = loss_module.v8DetectionLoss
    detection_trainer_cls = train_module.DetectionTrainer
    current = getattr(detection_loss_cls, "__init__", None)
    if current is None or getattr(current, "_biyesheji_loss_patch", False):
        return

    original_init = current
    original_call = getattr(detection_loss_cls, "__call__", None)
    original_trainer_init = getattr(detection_trainer_cls, "__init__", None)
    original_label_loss_items = getattr(detection_trainer_cls, "label_loss_items", None)
    if original_call is None or original_trainer_init is None or original_label_loss_items is None:
        return

    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return float(raw)

    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        text = str(raw).strip().lower()
        return text in {"1", "true", "on", "yes"}

    def _hyp_float(hyp: Any, key: str, default: float) -> float:
        if isinstance(hyp, dict):
            return float(hyp.get(key, default))
        return float(getattr(hyp, key, default))

    class MedicalBboxLoss(loss_module.BboxLoss):
        def __init__(self, reg_max: int = 16) -> None:
            super().__init__(reg_max)
            self.top_weight = _env_float("BIYESHEJI_CIOU_TOP_WEIGHT", 1.0)
            self.bottom_weight = _env_float("BIYESHEJI_CIOU_BOTTOM_WEIGHT", 1.0)
            self.left_weight = _env_float("BIYESHEJI_CIOU_LEFT_WEIGHT", 1.0)
            self.right_weight = _env_float("BIYESHEJI_CIOU_RIGHT_WEIGHT", 1.0)
            self.dice_gain = _env_float("BIYESHEJI_DICE_LOSS_GAIN", 0.0)
            self.thin_box_enabled = _env_bool("BIYESHEJI_THIN_BOX_ENABLED", False)
            self.thin_box_threshold = _env_float("BIYESHEJI_THIN_BOX_THRESHOLD", 5.0)
            self.thin_box_boost = _env_float("BIYESHEJI_THIN_BOX_BOOST", 2.0)

        def forward(
            self,
            pred_dist: torch.Tensor,
            pred_bboxes: torch.Tensor,
            anchor_points: torch.Tensor,
            target_bboxes: torch.Tensor,
            target_scores: torch.Tensor,
            target_scores_sum: torch.Tensor,
            fg_mask: torch.Tensor,
            imgsz: torch.Tensor | None = None,
            stride: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            if weight.numel() == 0:
                zero = pred_dist.sum() * 0.0
                return zero, zero
            fg_target_bboxes = target_bboxes[fg_mask]
            if self.thin_box_enabled:
                gt_w = fg_target_bboxes[:, 2] - fg_target_bboxes[:, 0]
                gt_h = fg_target_bboxes[:, 3] - fg_target_bboxes[:, 1]
                gt_ar = torch.maximum(gt_w / gt_h.clamp_min(1e-6), gt_h / gt_w.clamp_min(1e-6))
                thin_boost = torch.where(gt_ar > self.thin_box_threshold, self.thin_box_boost, 1.0)
                weight = weight * thin_boost.unsqueeze(-1)
            if imgsz is not None:
                scale = torch.as_tensor(imgsz, device=target_bboxes.device, dtype=target_bboxes.dtype).flatten()
                image_h = float(scale[0].item()) if scale.numel() > 0 else 1.0
                image_w = float(scale[1].item()) if scale.numel() > 1 else image_h
            else:
                # Newer Ultralytics versions no longer pass imgsz/stride into BboxLoss.forward().
                # Fall back to the positive target extent so the directional weighting still works.
                image_w = float(fg_target_bboxes[:, 2].amax().detach().item()) if fg_target_bboxes.numel() else 1.0
                image_h = float(fg_target_bboxes[:, 3].amax().detach().item()) if fg_target_bboxes.numel() else 1.0
            image_w = max(image_w, 1.0)
            image_h = max(image_h, 1.0)
            center_x = (((fg_target_bboxes[:, 0] + fg_target_bboxes[:, 2]) * 0.5) / image_w).clamp(0.0, 1.0)
            center_y = (((fg_target_bboxes[:, 1] + fg_target_bboxes[:, 3]) * 0.5) / image_h).clamp(0.0, 1.0)
            horizontal_weight = (1.0 - center_x) * self.left_weight + center_x * self.right_weight
            vertical_weight = (1.0 - center_y) * self.top_weight + center_y * self.bottom_weight
            direction_weight = ((horizontal_weight + vertical_weight) * 0.5).unsqueeze(-1)
            safe_target_scores_sum = torch.as_tensor(
                target_scores_sum,
                device=pred_dist.device,
                dtype=pred_dist.dtype,
            ).clamp_min(1e-6)
            iou = loss_module.bbox_iou(pred_bboxes[fg_mask], fg_target_bboxes, xywh=False, CIoU=True)
            iou = torch.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)
            loss_iou = ((1.0 - iou) * weight * direction_weight).sum() / safe_target_scores_sum
            if self.dice_gain > 0:
                pred_fg = pred_bboxes[fg_mask]
                inter_x1 = torch.maximum(pred_fg[:, 0], fg_target_bboxes[:, 0])
                inter_y1 = torch.maximum(pred_fg[:, 1], fg_target_bboxes[:, 1])
                inter_x2 = torch.minimum(pred_fg[:, 2], fg_target_bboxes[:, 2])
                inter_y2 = torch.minimum(pred_fg[:, 3], fg_target_bboxes[:, 3])
                inter_w = (inter_x2 - inter_x1).clamp_min(0.0)
                inter_h = (inter_y2 - inter_y1).clamp_min(0.0)
                inter_area = inter_w * inter_h
                pred_area = (pred_fg[:, 2] - pred_fg[:, 0]).clamp_min(0.0) * (
                    pred_fg[:, 3] - pred_fg[:, 1]
                ).clamp_min(0.0)
                target_area = (fg_target_bboxes[:, 2] - fg_target_bboxes[:, 0]).clamp_min(0.0) * (
                    fg_target_bboxes[:, 3] - fg_target_bboxes[:, 1]
                ).clamp_min(0.0)
                dice = (2.0 * inter_area + 1e-6) / (pred_area + target_area + 1e-6)
                dice = torch.nan_to_num(dice, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(-1)
                loss_dice = ((1.0 - dice) * weight * direction_weight).sum() / safe_target_scores_sum
                loss_iou = loss_iou + loss_dice * self.dice_gain
            if self.dfl_loss:
                target_ltrb = loss_module.bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
                loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
                loss_dfl = torch.nan_to_num(loss_dfl, nan=0.0, posinf=0.0, neginf=0.0)
                loss_dfl = loss_dfl.sum() / safe_target_scores_sum
            else:
                loss_dfl = pred_dist.sum() * 0.0
            return loss_iou, loss_dfl

    MedicalBboxLoss.__module__ = loss_module.__name__
    MedicalBboxLoss.__qualname__ = MedicalBboxLoss.__name__
    setattr(loss_module, "MedicalBboxLoss", MedicalBboxLoss)
    globals()["MedicalBboxLoss"] = MedicalBboxLoss

    def _resolve_loss_device(model: Any) -> torch.device:
        if torch.cuda.is_available():
            try:
                return torch.device("cuda", torch.cuda.current_device())
            except Exception:
                pass
        parameter = next(model.parameters(), None)
        if parameter is not None:
            return parameter.device
        buffer = next(model.buffers(), None)
        if buffer is not None:
            return buffer.device
        layers = getattr(model, "model", None)
        if isinstance(layers, (list, tuple, nn.ModuleList)):
            for layer in reversed(layers):
                parameter = next(layer.parameters(), None)
                if parameter is not None:
                    return parameter.device
                buffer = next(layer.buffers(), None)
                if buffer is not None:
                    return buffer.device
        if torch.cuda.is_available():
            return torch.device("cuda", 0)
        return torch.device("cpu")

    def _safe_init_detection_loss(self: Any, model: Any, tal_topk: int = 10, tal_topk2: int | None = None) -> None:
        device = _resolve_loss_device(model)
        h = model.args
        m = model.model[-1]
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.hyp = h
        self.stride = m.stride.to(device) if isinstance(m.stride, torch.Tensor) else m.stride
        self.nc = m.nc
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device
        self.use_dfl = m.reg_max > 1
        assigner_kwargs = {
            "topk": tal_topk,
            "num_classes": self.nc,
            "alpha": 0.5,
            "beta": 6.0,
            "stride": self.stride.tolist(),
        }
        if tal_topk2 is not None:
            assigner_kwargs["topk2"] = tal_topk2
        try:
            self.assigner = loss_module.TaskAlignedAssigner(**assigner_kwargs)
        except TypeError:
            assigner_kwargs.pop("topk2", None)
            self.assigner = loss_module.TaskAlignedAssigner(**assigner_kwargs)
        self.bbox_loss = loss_module.BboxLoss(m.reg_max).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)

    def patched_init(self: Any, model: Any, tal_topk: int = 10, tal_topk2: int | None = None) -> None:
        try:
            original_init(self, model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        except StopIteration:
            _safe_init_detection_loss(self, model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        except TypeError as exc:
            if "tal_topk2" not in str(exc):
                raise
            original_init(self, model, tal_topk=tal_topk)
        gamma = _env_float("BIYESHEJI_FOCAL_GAMMA", 0.0)
        alpha = _env_float("BIYESHEJI_FOCAL_ALPHA", 0.25)
        if gamma > 0:
            self.bce = loss_module.FocalLoss(gamma=gamma, alpha=alpha)
        self.cls_loss_mode = str(os.environ.get("BIYESHEJI_CLS_LOSS_MODE", "auto")).strip().lower()
        self.cls_pos_weight = max(_env_float("BIYESHEJI_CLS_POS_WEIGHT", 1.0), 0.0)
        self.cls_neg_weight = max(_env_float("BIYESHEJI_CLS_NEG_WEIGHT", 1.0), 0.0)
        self.cls_quality_min_score = min(max(_env_float("BIYESHEJI_CLS_QUALITY_MIN_SCORE", 0.0), 0.0), 1.0)
        self.cls_quality_gamma = max(_env_float("BIYESHEJI_CLS_QUALITY_GAMMA", 2.0), 0.0)
        self.cls_loss_display_scale = max(_env_float("BIYESHEJI_CLS_LOSS_DISPLAY_SCALE", 1.0), 0.0)
        per_class_env = os.environ.get("BIYESHEJI_CLS_PER_CLASS_WEIGHTS", "").strip()
        if per_class_env:
            weights = [float(w.strip()) for w in per_class_env.split(",") if w.strip()]
            self.cls_per_class_weights = torch.tensor(weights, dtype=torch.float32)
        else:
            self.cls_per_class_weights = None
        ciou_weights = (
            _env_float("BIYESHEJI_CIOU_TOP_WEIGHT", 1.0),
            _env_float("BIYESHEJI_CIOU_BOTTOM_WEIGHT", 1.0),
            _env_float("BIYESHEJI_CIOU_LEFT_WEIGHT", 1.0),
            _env_float("BIYESHEJI_CIOU_RIGHT_WEIGHT", 1.0),
        )
        dice_gain = _env_float("BIYESHEJI_DICE_LOSS_GAIN", 0.0)
        if any(abs(value - 1.0) > 1e-6 for value in ciou_weights) or dice_gain > 0:
            self.bbox_loss = MedicalBboxLoss(self.reg_max)

    def patched_call(self: Any, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = loss_module.make_anchors(feats, self.stride, 0.5)

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)
        box_gain = _hyp_float(self.hyp, "box", 1.0)
        cls_gain = _hyp_float(self.hyp, "cls", 1.0)
        dfl_gain = _hyp_float(self.hyp, "dfl", 1.0)

        raw_bce = F.binary_cross_entropy_with_logits(pred_scores, target_scores.to(dtype), reduction="none")
        cls_per_class_weights = getattr(self, "cls_per_class_weights", None)
        if cls_per_class_weights is not None and not isinstance(cls_per_class_weights, bool):
            raw_bce = raw_bce * cls_per_class_weights.to(device=raw_bce.device, dtype=raw_bce.dtype).view(1, -1)
        raw_bce_cls_loss = raw_bce.sum() / target_scores_sum
        self._biyesheji_last_raw_bce_cls_loss = (raw_bce_cls_loss * cls_gain).detach()

        target_scores_for_cls = target_scores.to(dtype)
        cls_loss_mode = getattr(self, "cls_loss_mode", "auto")
        if cls_loss_mode in {"", "auto"}:
            cls_loss_mode = "focal" if _env_float("BIYESHEJI_FOCAL_GAMMA", 0.0) > 0 else "bce"

        if cls_loss_mode in {"balanced_bce", "weighted_bce"}:
            pos_mask = target_scores_for_cls > 0
            cls_weights = torch.full_like(target_scores_for_cls, float(getattr(self, "cls_neg_weight", 1.0)))
            cls_weights[pos_mask] = float(getattr(self, "cls_pos_weight", 1.0))
            loss[1] = (raw_bce * cls_weights).sum() / cls_weights.sum().clamp_min(1.0)
        elif cls_loss_mode in {"pos_norm_bce", "positive_norm_bce", "target_norm_bce", "target_normalized_bce"}:
            pos_mask = target_scores_for_cls > 0
            cls_weights = torch.full_like(target_scores_for_cls, float(getattr(self, "cls_neg_weight", 1.0)))
            cls_weights[pos_mask] = float(getattr(self, "cls_pos_weight", 1.0))
            loss[1] = (raw_bce * cls_weights).sum() / target_scores_sum
        elif cls_loss_mode in {"sqrt_norm_bce", "sqrt_target_norm_bce", "mid_norm_bce"}:
            pos_mask = target_scores_for_cls > 0
            cls_weights = torch.full_like(target_scores_for_cls, float(getattr(self, "cls_neg_weight", 1.0)))
            cls_weights[pos_mask] = float(getattr(self, "cls_pos_weight", 1.0))
            weight_sum = cls_weights.sum().clamp_min(1.0)
            target_norm = target_scores_sum if isinstance(target_scores_sum, torch.Tensor) else torch.as_tensor(
                target_scores_sum, dtype=pred_scores.dtype, device=pred_scores.device
            )
            norm = torch.sqrt(weight_sum * target_norm.clamp_min(1.0))
            loss[1] = (raw_bce * cls_weights).sum() / norm.clamp_min(1.0)
        elif cls_loss_mode in {"quality_focal_bce", "qfocal_bce", "quality_bce"}:
            quality_target = target_scores_for_cls
            min_score = float(getattr(self, "cls_quality_min_score", 0.0))
            if min_score > 0:
                pos_mask = quality_target > 0
                quality_target = quality_target.clone()
                quality_target[pos_mask] = torch.clamp(quality_target[pos_mask], min=min_score, max=1.0)
            prob = pred_scores.sigmoid()
            pt = prob * quality_target + (1.0 - prob) * (1.0 - quality_target)
            alpha_factor = quality_target * float(getattr(self, "cls_pos_weight", 1.0)) + (1.0 - quality_target) * float(
                getattr(self, "cls_neg_weight", 1.0)
            )
            modulating = (1.0 - pt).pow(float(getattr(self, "cls_quality_gamma", 2.0)))
            loss[1] = (raw_bce * alpha_factor * modulating).sum() / alpha_factor.sum().clamp_min(1.0)
        elif cls_loss_mode in {"bce", "plain_bce"}:
            loss[1] = raw_bce.sum() / target_scores_sum
        else:
            loss[1] = self.bce(pred_scores, target_scores_for_cls).sum() / target_scores_sum

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )

        loss[0] *= box_gain
        loss[1] *= cls_gain
        loss[2] *= dfl_gain

        return loss * batch_size, loss.detach()

    def patched_trainer_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_trainer_init(self, *args, **kwargs)
        if getattr(self, "_biyesheji_raw_bce_callbacks_installed", False):
            return

        def _on_train_epoch_start(trainer: Any) -> None:
            trainer._biyesheji_raw_bce_cls_running = 0.0
            trainer._biyesheji_raw_bce_cls_batches = 0
            trainer._biyesheji_epoch_raw_bce_cls_loss = None
            trainer._biyesheji_raw_aux_cls_running = 0.0
            trainer._biyesheji_raw_aux_cls_batches = 0
            trainer._biyesheji_epoch_raw_aux_cls_loss = None

        def _on_train_batch_end(trainer: Any) -> None:
            model = getattr(trainer.model, "module", trainer.model)
            criterion = getattr(model, "criterion", None)
            raw_loss = getattr(criterion, "_biyesheji_last_raw_bce_cls_loss", None)
            if raw_loss is not None:
                try:
                    value = float(raw_loss.detach().item()) if isinstance(raw_loss, torch.Tensor) else float(raw_loss)
                except Exception:
                    value = None
                if value is not None:
                    count = int(getattr(trainer, "_biyesheji_raw_bce_cls_batches", 0)) + 1
                    previous = float(getattr(trainer, "_biyesheji_raw_bce_cls_running", 0.0))
                    average = value if count == 1 else (previous * (count - 1) + value) / count
                    trainer._biyesheji_raw_bce_cls_batches = count
                    trainer._biyesheji_raw_bce_cls_running = average
                    trainer._biyesheji_epoch_raw_bce_cls_loss = average
            raw_aux_loss = getattr(criterion, "_biyesheji_last_raw_aux_cls_loss", None)
            if raw_aux_loss is not None:
                try:
                    value = (
                        float(raw_aux_loss.detach().item()) if isinstance(raw_aux_loss, torch.Tensor) else float(raw_aux_loss)
                    )
                except Exception:
                    value = None
                if value is not None:
                    count = int(getattr(trainer, "_biyesheji_raw_aux_cls_batches", 0)) + 1
                    previous = float(getattr(trainer, "_biyesheji_raw_aux_cls_running", 0.0))
                    average = value if count == 1 else (previous * (count - 1) + value) / count
                    trainer._biyesheji_raw_aux_cls_batches = count
                    trainer._biyesheji_raw_aux_cls_running = average
                    trainer._biyesheji_epoch_raw_aux_cls_loss = average

        self.add_callback("on_train_epoch_start", _on_train_epoch_start)
        self.add_callback("on_train_batch_end", _on_train_batch_end)
        self._biyesheji_raw_bce_callbacks_installed = True

    def patched_label_loss_items(self: Any, loss_items: list[float] | None = None, prefix: str = "train") -> Any:
        payload = original_label_loss_items(self, loss_items=loss_items, prefix=prefix)
        if prefix != "train":
            return payload
        bce_key = f"{prefix}/raw_bce_cls_loss"
        aux_key = f"{prefix}/raw_aux_cls_loss"
        if loss_items is None:
            if isinstance(payload, list):
                enriched_keys = list(payload)
                cls_scale = float(os.environ.get("BIYESHEJI_CLS_LOSS_DISPLAY_SCALE", "1.0") or 1.0)
                scale_key = (
                    f"{prefix}/cls_loss_x{int(cls_scale) if cls_scale.is_integer() else cls_scale}"
                    if cls_scale > 1.0
                    else None
                )
                for key in (scale_key, bce_key, aux_key):
                    if key and key not in enriched_keys:
                        enriched_keys.append(key)
                return enriched_keys
            return payload
        if not isinstance(payload, dict):
            return payload
        enriched = dict(payload)
        cls_scale = float(os.environ.get("BIYESHEJI_CLS_LOSS_DISPLAY_SCALE", "1.0") or 1.0)
        cls_key = f"{prefix}/cls_loss"
        if cls_scale > 1.0 and cls_key in enriched:
            enriched[f"{prefix}/cls_loss_x{int(cls_scale) if cls_scale.is_integer() else cls_scale}"] = round(
                float(enriched[cls_key]) * cls_scale,
                5,
            )
        raw_value = getattr(self, "_biyesheji_epoch_raw_bce_cls_loss", None)
        if raw_value is not None:
            enriched[bce_key] = round(float(raw_value), 5)
        raw_aux_value = getattr(self, "_biyesheji_epoch_raw_aux_cls_loss", None)
        if raw_aux_value is not None:
            enriched[aux_key] = round(float(raw_aux_value), 5)
        return enriched

    patched_init._biyesheji_loss_patch = True
    patched_call._biyesheji_raw_bce_patch = True
    patched_trainer_init._biyesheji_raw_bce_patch = True
    patched_label_loss_items._biyesheji_raw_bce_patch = True
    detection_loss_cls.__init__ = patched_init
    detection_loss_cls.__call__ = patched_call
    detection_trainer_cls.__init__ = patched_trainer_init
    detection_trainer_cls.label_loss_items = patched_label_loss_items


def _patch_ultralytics_multitask_detection() -> None:
    tasks_module = importlib.import_module("ultralytics.nn.tasks")
    train_module = importlib.import_module("ultralytics.models.yolo.detect.train")
    loss_module = importlib.import_module("ultralytics.utils.loss")
    current_init_criterion = getattr(tasks_module.DetectionModel, "init_criterion", None)
    current_get_validator = getattr(train_module.DetectionTrainer, "get_validator", None)
    if current_init_criterion is None or current_get_validator is None:
        return
    if getattr(current_init_criterion, "_biyesheji_multitask_patch", False):
        return

    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return float(raw)

    class MedicalMultiTaskDetectionLoss(loss_module.v8DetectionLoss):
        def __init__(self, model: Any, tal_topk: int = 10) -> None:
            super().__init__(model, tal_topk=tal_topk)
            self._head = model.model[-1]
            self.aux_gain = _env_float("BIYESHEJI_MULTITASK_CLS_GAIN", 0.35)
            self.aux_loss_mode = str(os.environ.get("BIYESHEJI_MULTITASK_CLS_LOSS", "focal")).strip().lower()
            self.aux_pos_weight = max(_env_float("BIYESHEJI_MULTITASK_CLS_POS_WEIGHT", 1.0), 0.0)
            self.aux_neg_weight = max(_env_float("BIYESHEJI_MULTITASK_CLS_NEG_WEIGHT", 1.0), 0.0)
            self.aux_gamma = _env_float("BIYESHEJI_MULTITASK_CLS_FOCAL_GAMMA", 1.5)
            self.aux_alpha = _env_float("BIYESHEJI_MULTITASK_CLS_FOCAL_ALPHA", 0.25)
            self.aux_mode = str(os.environ.get("BIYESHEJI_MULTITASK_CLS_MODE", "multilabel")).strip().lower()
            self._biyesheji_last_raw_aux_cls_loss = None

        def _binary_focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            if self.aux_loss_mode in {"balanced_bce", "weighted_bce"}:
                weights = targets * self.aux_pos_weight + (1.0 - targets) * self.aux_neg_weight
                return (bce * weights).sum() / weights.sum().clamp_min(1.0)
            if self.aux_loss_mode in {"bce", "plain_bce"}:
                return bce.mean()
            if self.aux_gamma <= 0:
                return bce.mean()
            probs = torch.sigmoid(logits)
            pt = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_factor = self.aux_alpha * targets + (1.0 - self.aux_alpha) * (1.0 - targets)
            return (bce * alpha_factor * (1.0 - pt).pow(self.aux_gamma)).mean()

        def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            det_loss, det_items = super().__call__(preds, batch)
            aux_component = det_loss.new_zeros(1)
            aux_item = det_items.new_zeros(1)
            self._biyesheji_last_raw_aux_cls_loss = None
            aux_logits = getattr(self._head, "last_aux_logits", None)
            self._head.last_aux_logits = None
            if aux_logits is not None and aux_logits.numel():
                logits = aux_logits if aux_logits.ndim == 2 else aux_logits.view(aux_logits.shape[0], -1)
                targets = torch.zeros_like(logits)
                batch_idx = batch.get("batch_idx")
                if batch_idx is not None and batch_idx.numel():
                    image_indices = batch_idx.view(-1).long().to(logits.device)
                    valid_images = (image_indices >= 0) & (image_indices < logits.shape[0])
                    if self.aux_mode == "multilabel" and logits.shape[1] == self.nc:
                        class_ids = batch.get("cls")
                        if class_ids is not None and class_ids.numel():
                            class_ids = class_ids.view(-1).long().to(logits.device)
                            valid = valid_images & (class_ids >= 0) & (class_ids < logits.shape[1])
                            if valid.any():
                                targets[image_indices[valid], class_ids[valid]] = 1.0
                    else:
                        positive_indices = image_indices[valid_images]
                        if positive_indices.numel():
                            targets[positive_indices.unique(), 0] = 1.0
                aux_raw = self._binary_focal_loss(logits, targets)
                self._biyesheji_last_raw_aux_cls_loss = aux_raw.detach()
                aux_item = aux_item + aux_raw.detach() * self.aux_gain
                aux_component = aux_component + aux_raw * self.aux_gain * max(logits.shape[0], 1)
            return torch.cat((det_loss, aux_component)), torch.cat((det_items, aux_item))

    MedicalMultiTaskDetectionLoss.__module__ = loss_module.__name__
    MedicalMultiTaskDetectionLoss.__qualname__ = MedicalMultiTaskDetectionLoss.__name__
    setattr(loss_module, "MedicalMultiTaskDetectionLoss", MedicalMultiTaskDetectionLoss)
    globals()["MedicalMultiTaskDetectionLoss"] = MedicalMultiTaskDetectionLoss

    def patched_init_criterion(self: Any) -> Any:
        head = self.model[-1] if hasattr(self, "model") and self.model else None
        if _env_bool("BIYESHEJI_MULTITASK_CLS", False) and hasattr(head, "aux_classifier"):
            return MedicalMultiTaskDetectionLoss(self)
        return current_init_criterion(self)

    def patched_get_validator(self: Any) -> Any:
        validator = current_get_validator(self)
        if _env_bool("BIYESHEJI_MULTITASK_CLS", False):
            self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "aux_cls_loss")
        return validator

    patched_init_criterion._biyesheji_multitask_patch = True
    tasks_module.DetectionModel.init_criterion = patched_init_criterion
    train_module.DetectionTrainer.get_validator = patched_get_validator


def _bind_multiprocessing_to_current_python() -> None:
    try:
        multiprocessing.set_executable(sys.executable)
    except Exception:
        pass


def _patch_ultralytics_custom_modules(enable_custom_arch: bool = False) -> None:
    tasks_module = importlib.import_module("ultralytics.nn.tasks")
    modules_module = importlib.import_module("ultralytics.nn.modules")
    block_module = importlib.import_module("ultralytics.nn.modules.block")
    cbam_cls = modules_module.CBAM
    head_module = importlib.import_module("ultralytics.nn.modules.head")
    conv_cls = modules_module.Conv
    dwconv_cls = modules_module.DWConv
    original_detect_cls = head_module.Detect
    original_c3k2_cls = block_module.C3k2

    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return float(raw)

    if getattr(tasks_module, "_biyesheji_custom_modules_registered", False):
        if enable_custom_arch:
            selected_detect_name = "MedicalMultiTaskDetect" if _env_bool("BIYESHEJI_MULTITASK_CLS", False) else "MedicalDetect"
            selected_detect = getattr(tasks_module, selected_detect_name, tasks_module.MedicalDetect)
            head_module.Detect = selected_detect
            block_module.C3k2 = tasks_module.MedicalC3k2DCN
            modules_module.C3k2 = tasks_module.MedicalC3k2DCN
            tasks_module.Detect = selected_detect
            tasks_module.C3k2 = tasks_module.MedicalC3k2DCN
            tasks_module._biyesheji_custom_modules_arch_patch = True
        return

    class MedicalSimAM(nn.Module):
        def __init__(self, e_lambda: float = 1e-4) -> None:
            super().__init__()
            self.e_lambda = float(e_lambda)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[2:]
            n = max(h * w - 1, 1)
            mean = x.mean(dim=(2, 3), keepdim=True)
            centered_square = (x - mean).pow(2)
            variance = centered_square.sum(dim=(2, 3), keepdim=True) / n
            attention = centered_square / (4 * (variance + self.e_lambda)) + 0.5
            return x * torch.sigmoid(attention)

    class MedicalCBAM(nn.Module):
        def __init__(self, kernel_size: int = 7) -> None:
            super().__init__()
            self.kernel_size = int(kernel_size)
            self.block: nn.Module | None = None

        def forward(self, x: Any) -> Any:
            if self.block is None:
                self.block = cbam_cls(int(x.shape[1]), kernel_size=self.kernel_size).to(device=x.device, dtype=x.dtype)
            return self.block(x)

    class MedicalDeformConv(nn.Module):
        def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, p: int | None = None, g: int = 1) -> None:
            super().__init__()
            padding = k // 2 if p is None else p
            self.offset = nn.Conv2d(c1, 2 * k * k * g, k, s, padding)
            self.use_dcn = False
            allow_dcn = _env_bool("BIYESHEJI_ENABLE_DCNV2", False) and os.name != "nt"
            try:
                from torchvision.ops import DeformConv2d

                if allow_dcn:
                    self.conv = DeformConv2d(c1, c2, k, s, padding, groups=g, bias=False)
                    self.use_dcn = True
                else:
                    self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=g, bias=False)
            except Exception:
                self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=g, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_dcn:
                x = self.conv(x, self.offset(x))
            else:
                x = self.conv(x)
            return self.act(self.bn(x))

    class MedicalDCNBottleneck(nn.Module):
        def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 1.0) -> None:
            super().__init__()
            hidden = max(int(c2 * e), 1)
            self.cv1 = conv_cls(c1, hidden, 1, 1)
            self.cv2 = MedicalDeformConv(hidden, c2, 3, 1, g=g)
            self.cv3 = MedicalDeformConv(c2, c2, 3, 1, g=g)
            self.add = shortcut and c1 == c2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.cv3(self.cv2(self.cv1(x)))
            return x + y if self.add else y

    class MedicalC3k2DCN(original_c3k2_cls):
        def __init__(
            self,
            c1: int,
            c2: int,
            n: int = 1,
            c3k: bool = False,
            e: float = 0.5,
            attn: bool = False,
            g: int = 1,
            shortcut: bool = True,
        ) -> None:
            super().__init__(c1=c1, c2=c2, n=n, c3k=c3k, e=e, attn=attn, g=g, shortcut=shortcut)
            self.m = nn.ModuleList(MedicalDCNBottleneck(self.c, self.c, shortcut=shortcut, g=g, e=1.0) for _ in range(n))

    class MedicalMambaBlock(nn.Module):
        def __init__(self, c: int, expansion: float = 1.5, kernel_size: int = 7, dropout: float = 0.0) -> None:
            super().__init__()
            hidden = max(int(c * expansion), 64)
            kernel = max(int(kernel_size), 3)
            if kernel % 2 == 0:
                kernel += 1
            self.norm = nn.LayerNorm(c)
            self.in_proj = nn.Linear(c, hidden * 2)
            self.dwconv = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden)
            self.out_proj = nn.Linear(hidden, c)
            self.dropout = nn.Dropout(float(dropout))
            self.gamma = nn.Parameter(torch.ones(c) * 1e-2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, h, w = x.shape
            tokens = x.flatten(2).transpose(1, 2)
            residual = tokens
            tokens = self.norm(tokens)
            value, gate = self.in_proj(tokens).chunk(2, dim=-1)
            value = self.dwconv(value.transpose(1, 2)).transpose(1, 2)
            value = F.silu(value) * torch.sigmoid(gate)
            value = self.dropout(self.out_proj(value)) * self.gamma.view(1, 1, -1)
            tokens = residual + value
            return tokens.transpose(1, 2).reshape(b, c, h, w)

    class MedicalLiteTransformer(nn.Module):
        def __init__(
            self,
            c: int,
            num_heads: int = 4,
            mlp_ratio: float = 2.0,
            pool_size: int = 32,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            heads = max(int(num_heads), 1)
            while heads > 1 and c % heads != 0:
                heads -= 1
            hidden = max(int(c * mlp_ratio), c)
            self.pool_size = max(int(pool_size), 8)
            self.norm1 = nn.LayerNorm(c)
            self.attn = nn.MultiheadAttention(c, heads, dropout=float(dropout), batch_first=True)
            self.norm2 = nn.LayerNorm(c)
            self.mlp = nn.Sequential(
                nn.Linear(c, hidden),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
                nn.Linear(hidden, c),
            )
            self.fuse = conv_cls(c, c, 1, 1)
            self.gamma_attn = nn.Parameter(torch.ones(c) * 1e-2)
            self.gamma_mlp = nn.Parameter(torch.ones(c) * 1e-2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, h, w = x.shape
            pooled = x
            if max(h, w) > self.pool_size:
                pooled = F.adaptive_avg_pool2d(x, (min(h, self.pool_size), min(w, self.pool_size)))
            _, _, pooled_h, pooled_w = pooled.shape
            tokens = pooled.flatten(2).transpose(1, 2)
            attn_in = self.norm1(tokens)
            attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
            tokens = tokens + attn_out * self.gamma_attn.view(1, 1, -1)
            tokens = tokens + self.mlp(self.norm2(tokens)) * self.gamma_mlp.view(1, 1, -1)
            features = tokens.transpose(1, 2).reshape(b, c, pooled_h, pooled_w)
            if (pooled_h, pooled_w) != (h, w):
                features = F.interpolate(features, size=(h, w), mode="bilinear", align_corners=False)
            return x + self.fuse(features)

    class MedicalDetect(original_detect_cls):
        def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()) -> None:
            if not ch and isinstance(reg_max, (list, tuple)):
                ch = tuple(int(channel) for channel in reg_max)
                reg_max = 16
            if isinstance(end2end, (list, tuple)):
                if not ch:
                    ch = tuple(int(channel) for channel in end2end)
                end2end = False
            try:
                super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
            except TypeError:
                super().__init__(nc=nc, ch=ch)
                if hasattr(self, "reg_max"):
                    self.reg_max = int(reg_max)
                if hasattr(self, "no"):
                    self.no = self.nc + self.reg_max * 4
                if hasattr(self, "end2end"):
                    self.end2end = bool(end2end)
            hidden_channels = [max(int(channel), max(int(channel) // 2, 32)) for channel in ch]
            self.box_refine = nn.ModuleList(
                nn.Sequential(conv_cls(channel, hidden, 1), MedicalSimAM(), conv_cls(hidden, channel, 1))
                for channel, hidden in zip(ch, hidden_channels)
            )
            self.cls_refine = nn.ModuleList(
                nn.Sequential(dwconv_cls(channel, channel, 3), MedicalSimAM(), conv_cls(channel, channel, 1))
                for channel in ch
            )

        def _refine_features(self, x: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
            box_feats = [self.box_refine[i](x[i]) for i in range(self.nl)]
            cls_feats = [self.cls_refine[i](x[i]) for i in range(self.nl)]
            return box_feats, cls_feats

        def forward_head(
            self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
        ) -> dict[str, torch.Tensor]:
            if box_head is None or cls_head is None:
                return dict()
            bs = x[0].shape[0]
            box_feats, cls_feats = self._refine_features(x)
            boxes = torch.cat([box_head[i](box_feats[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([cls_head[i](cls_feats[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
            return dict(boxes=boxes, scores=scores, feats=cls_feats)

    class MedicalEfficientNetAuxClassifier(nn.Module):
        def __init__(
            self,
            ch: tuple[int, ...],
            model_path: str,
            dropout: float = 0.10,
            trainable: bool = False,
            num_outputs: int = 1,
        ) -> None:
            super().__init__()
            channels = tuple(int(channel) for channel in ch) if ch else (128,)
            fused_channels = 96
            self.trainable = bool(trainable)
            self.projections = nn.ModuleList(conv_cls(channel, fused_channels, 1, 1) for channel in channels)
            self.fuse = nn.Sequential(
                conv_cls(fused_channels * len(channels), 128, 3, 1),
                MedicalSimAM(),
                nn.Conv2d(128, 3, kernel_size=1, stride=1, padding=0, bias=True),
            )
            self.backbone, hidden_dim = self._load_backbone(model_path)
            for parameter in self.backbone.parameters():
                parameter.requires_grad = self.trainable
            self.classifier = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(hidden_dim, max(int(num_outputs), 1)))

        @staticmethod
        def _load_backbone(model_path: str) -> tuple[nn.Module, int]:
            from transformers import EfficientNetModel

            backbone = EfficientNetModel.from_pretrained(model_path, local_files_only=True)
            hidden_dim = int(getattr(backbone.config, "hidden_dim", 1280))
            return backbone, hidden_dim

        def train(self, mode: bool = True) -> "MedicalEfficientNetAuxClassifier":
            super().train(mode)
            if not self.trainable:
                self.backbone.eval()
            return self

        def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
            target_h = max(int(feat.shape[2]) for feat in feats)
            target_w = max(int(feat.shape[3]) for feat in feats)
            fused_inputs = []
            for projection, feat in zip(self.projections, feats):
                projected = projection(feat)
                if projected.shape[2] != target_h or projected.shape[3] != target_w:
                    projected = F.interpolate(projected, size=(target_h, target_w), mode="bilinear", align_corners=False)
                fused_inputs.append(projected)
            pseudo_rgb = self.fuse(torch.cat(fused_inputs, dim=1))
            pseudo_rgb = F.interpolate(pseudo_rgb, size=(224, 224), mode="bilinear", align_corners=False)
            outputs = self.backbone(pixel_values=pseudo_rgb)
            pooled = getattr(outputs, "pooler_output", None)
            if pooled is None:
                last_hidden = getattr(outputs, "last_hidden_state", None)
                if last_hidden is None:
                    raise RuntimeError("EfficientNet backbone 未返回可用特征。")
                pooled = last_hidden.flatten(2).mean(-1) if last_hidden.ndim > 2 else last_hidden.mean(dim=1)
            return self.classifier(pooled)

    class MedicalMultiTaskDetect(MedicalDetect):
        def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()) -> None:
            aux_channels = tuple(int(channel) for channel in ch) if ch else ()
            if not aux_channels and isinstance(reg_max, (list, tuple)):
                aux_channels = tuple(int(channel) for channel in reg_max)
            if not aux_channels and isinstance(end2end, (list, tuple)):
                aux_channels = tuple(int(channel) for channel in end2end)
            super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
            aux_input_dim = max(sum(aux_channels), int(aux_channels[-1]) if aux_channels else 128)
            aux_hidden = max(min(aux_input_dim // 2, 512), 128)
            self.aux_pool = nn.AdaptiveAvgPool2d(1)
            aux_backbone = str(os.environ.get("BIYESHEJI_MULTITASK_CLS_BACKBONE", "")).strip().lower()
            aux_backbone_path = str(os.environ.get("BIYESHEJI_MULTITASK_CLS_BACKBONE_PATH", "")).strip()
            aux_backbone_trainable = _env_bool("BIYESHEJI_MULTITASK_CLS_BACKBONE_TRAINABLE", False)
            aux_backbone_dropout = _env_float("BIYESHEJI_MULTITASK_CLS_BACKBONE_DROPOUT", 0.10)
            aux_mode = str(os.environ.get("BIYESHEJI_MULTITASK_CLS_MODE", "multilabel")).strip().lower()
            aux_outputs = int(self.nc) if aux_mode == "multilabel" else 1
            self.aux_refine_det = _env_bool("BIYESHEJI_MULTITASK_CLS_REFINE_DET", False)
            self.aux_refine_aux = _env_bool("BIYESHEJI_MULTITASK_CLS_REFINE_AUX", False)
            if aux_backbone == "efficientnet_b0" and aux_backbone_path and Path(aux_backbone_path).exists():
                self.aux_classifier = MedicalEfficientNetAuxClassifier(
                    ch=aux_channels,
                    model_path=aux_backbone_path,
                    dropout=aux_backbone_dropout,
                    trainable=aux_backbone_trainable,
                    num_outputs=aux_outputs,
                )
            else:
                self.aux_classifier = nn.Sequential(
                    nn.Linear(aux_input_dim, aux_hidden),
                    nn.SiLU(),
                    nn.Dropout(0.10),
                    nn.Linear(aux_hidden, aux_outputs),
            )
            self.last_aux_logits: torch.Tensor | None = None

        def _stride_ready(self) -> bool:
            try:
                stride = torch.as_tensor(self.stride).detach()
                return bool(stride.numel() and float(stride.max().item()) > 0.0)
            except Exception:
                return False

        def forward(self, x: list[torch.Tensor]) -> list[torch.Tensor] | tuple:
            if self.end2end:
                self.last_aux_logits = None
                return super().forward(x)
            if self.aux_refine_det or self.aux_refine_aux:
                refined_box_feats, refined_cls_feats = self._refine_features(x)
            else:
                refined_box_feats, refined_cls_feats = x, x
            det_box_feats = refined_box_feats if self.aux_refine_det else x
            det_cls_feats = refined_cls_feats if self.aux_refine_det else x
            aux_feats = refined_cls_feats if self.aux_refine_aux else x
            if isinstance(self.aux_classifier, MedicalEfficientNetAuxClassifier):
                aux_logits = self.aux_classifier(aux_feats).view(x[0].shape[0], -1)
            else:
                pooled_features = [self.aux_pool(feat).flatten(1) for feat in aux_feats]
                aux_logits = self.aux_classifier(torch.cat(pooled_features, dim=1)).view(x[0].shape[0], -1)
            self.last_aux_logits = aux_logits if self._stride_ready() else None
            outputs = [
                torch.cat((self.cv2[i](det_box_feats[i]), self.cv3[i](det_cls_feats[i])), 1)
                for i in range(self.nl)
            ]
            if self.training:
                return outputs
            y = self._inference(outputs)
            return y if self.export else (y, outputs)

        def forward_head(
            self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
        ) -> dict[str, torch.Tensor]:
            if box_head is None or cls_head is None:
                self.last_aux_logits = None
                return dict()
            bs = x[0].shape[0]
            if self.aux_refine_det or self.aux_refine_aux:
                refined_box_feats, refined_cls_feats = self._refine_features(x)
            else:
                refined_box_feats, refined_cls_feats = x, x
            det_box_feats = refined_box_feats if self.aux_refine_det else x
            det_cls_feats = refined_cls_feats if self.aux_refine_det else x
            aux_feats = refined_cls_feats if self.aux_refine_aux else x
            if isinstance(self.aux_classifier, MedicalEfficientNetAuxClassifier):
                self.last_aux_logits = self.aux_classifier(aux_feats).view(bs, -1)
            else:
                pooled_features = [self.aux_pool(feat).flatten(1) for feat in aux_feats]
                self.last_aux_logits = self.aux_classifier(torch.cat(pooled_features, dim=1)).view(bs, -1)
            boxes = torch.cat([box_head[i](det_box_feats[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([cls_head[i](det_cls_feats[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
            return dict(boxes=boxes, scores=scores, feats=det_cls_feats, aux_logits=self.last_aux_logits)

    for custom_cls in (
        MedicalSimAM,
        MedicalCBAM,
        MedicalDeformConv,
        MedicalDCNBottleneck,
        MedicalC3k2DCN,
        MedicalMambaBlock,
        MedicalLiteTransformer,
        MedicalDetect,
        MedicalEfficientNetAuxClassifier,
        MedicalMultiTaskDetect,
    ):
        custom_cls.__module__ = "ultralytics.nn.tasks"
        custom_cls.__qualname__ = custom_cls.__name__
        globals()[custom_cls.__name__] = custom_cls

    head_module.MedicalDetect = MedicalDetect
    head_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect
    head_module.MedicalEfficientNetAuxClassifier = MedicalEfficientNetAuxClassifier
    modules_module.MedicalSimAM = MedicalSimAM
    modules_module.MedicalCBAM = MedicalCBAM
    modules_module.MedicalDeformConv = MedicalDeformConv
    modules_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    modules_module.MedicalC3k2DCN = MedicalC3k2DCN
    modules_module.MedicalMambaBlock = MedicalMambaBlock
    modules_module.MedicalLiteTransformer = MedicalLiteTransformer
    tasks_module.MedicalDetect = MedicalDetect
    tasks_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect
    tasks_module.MedicalEfficientNetAuxClassifier = MedicalEfficientNetAuxClassifier
    tasks_module.MedicalSimAM = MedicalSimAM
    tasks_module.MedicalCBAM = MedicalCBAM
    tasks_module.MedicalDeformConv = MedicalDeformConv
    tasks_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    tasks_module.MedicalC3k2DCN = MedicalC3k2DCN
    tasks_module.MedicalMambaBlock = MedicalMambaBlock
    tasks_module.MedicalLiteTransformer = MedicalLiteTransformer
    tasks_module._biyesheji_custom_modules_registered = True
    if enable_custom_arch:
        selected_detect = MedicalMultiTaskDetect if _env_bool("BIYESHEJI_MULTITASK_CLS", False) else MedicalDetect
        head_module.Detect = selected_detect
        block_module.C3k2 = MedicalC3k2DCN
        modules_module.C3k2 = MedicalC3k2DCN
        tasks_module.Detect = selected_detect
        tasks_module.C3k2 = MedicalC3k2DCN
        tasks_module._biyesheji_custom_modules_arch_patch = True


def _set_runtime_env_var(name: str, value: Any) -> None:
    if value is None:
        os.environ.pop(name, None)
        return
    os.environ[name] = str(value)


def _requested_device_count(device: Any) -> int:
    if isinstance(device, (list, tuple, set)):
        values = [str(item).strip() for item in device if str(item).strip()]
        return max(1, len(values))
    raw = str(device).strip()
    if not raw or raw.lower() in {"cpu", "mps", "auto"}:
        return 1
    normalized = raw.replace("[", "").replace("]", "")
    parts = [part.strip() for part in normalized.split(",") if part.strip()]
    return max(1, len(parts))


def _visible_cuda_device_ids(device: Any) -> list[int]:
    if isinstance(device, (list, tuple, set)):
        values = []
        for item in device:
            try:
                values.append(int(str(item).strip()))
            except Exception:
                continue
        return values
    raw = str(device).strip()
    if not raw or raw.lower() in {"cpu", "mps", "auto"}:
        return []
    normalized = raw.replace("[", "").replace("]", "")
    values = []
    for part in normalized.split(","):
        text = part.strip()
        if not text:
            continue
        try:
            values.append(int(text))
        except Exception:
            continue
    if values:
        return values
    count = _requested_device_count(device)
    return list(range(count)) if count > 0 else []


def _primary_cuda_device_index(device: Any) -> int | None:
    if isinstance(device, (list, tuple, set)):
        for item in device:
            try:
                return int(str(item).strip())
            except Exception:
                continue
        return None
    raw = str(device).strip()
    if not raw or raw.lower() in {"cpu", "mps", "auto"}:
        return None
    normalized = raw.replace("[", "").replace("]", "")
    first = normalized.split(",", 1)[0].strip()
    try:
        return int(first)
    except Exception:
        return None


class YOLOBatchDataParallel(nn.DataParallel):
    _target_tensor_keys = {"batch_idx", "cls", "bboxes", "masks", "keypoints", "segments", "obb"}

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)

    @staticmethod
    def _batch_slices(batch_size: int, chunks: int) -> list[tuple[int, int]]:
        if chunks <= 0:
            return [(0, batch_size)]
        base = batch_size // chunks
        remainder = batch_size % chunks
        spans: list[tuple[int, int]] = []
        start = 0
        for index in range(chunks):
            extra = 1 if index < remainder else 0
            end = start + base + extra
            spans.append((start, end))
            start = end
        return spans

    @staticmethod
    def _move_value_to_device(value: Any, device: torch.device) -> Any:
        if torch.is_tensor(value):
            return value.to(device, non_blocking=True)
        if isinstance(value, list):
            return [YOLOBatchDataParallel._move_value_to_device(item, device) for item in value]
        if isinstance(value, tuple):
            return tuple(YOLOBatchDataParallel._move_value_to_device(item, device) for item in value)
        if isinstance(value, dict):
            return {key: YOLOBatchDataParallel._move_value_to_device(item, device) for key, item in value.items()}
        return value

    @classmethod
    def _slice_batch_for_device(
        cls, batch: dict[str, Any], start: int, end: int, device: torch.device
    ) -> dict[str, Any]:
        local_batch: dict[str, Any] = {}
        batch_idx_tensor = batch.get("batch_idx")
        target_mask = None
        if torch.is_tensor(batch_idx_tensor):
            target_mask = (batch_idx_tensor >= start) & (batch_idx_tensor < end)
            local_batch["batch_idx"] = (batch_idx_tensor[target_mask] - start).to(device, non_blocking=True)

        image_count = int(batch["img"].shape[0]) if torch.is_tensor(batch.get("img")) else None
        for key, value in batch.items():
            if key == "batch_idx":
                continue
            if torch.is_tensor(value):
                if image_count is not None and value.ndim > 0 and value.shape[0] == image_count:
                    local_batch[key] = value[start:end].to(device, non_blocking=True)
                    continue
                if (
                    target_mask is not None
                    and key in cls._target_tensor_keys
                    and value.ndim > 0
                    and value.shape[0] == batch_idx_tensor.shape[0]
                ):
                    local_batch[key] = value[target_mask].to(device, non_blocking=True)
                    continue
                local_batch[key] = value.to(device, non_blocking=True)
                continue
            if image_count is not None and isinstance(value, list) and len(value) == image_count:
                local_batch[key] = value[start:end]
                continue
            if image_count is not None and isinstance(value, tuple) and len(value) == image_count:
                local_batch[key] = value[start:end]
                continue
            local_batch[key] = cls._move_value_to_device(value, device)
        return local_batch

    def scatter(self, inputs: tuple[Any, ...], kwargs: dict[str, Any], device_ids: list[int]) -> tuple[tuple[Any, ...], tuple[dict[str, Any], ...]]:
        if (
            len(inputs) != 1
            or not isinstance(inputs[0], dict)
            or "img" not in inputs[0]
            or not torch.is_tensor(inputs[0]["img"])
        ):
            return super().scatter(inputs, kwargs, device_ids)

        batch = inputs[0]
        spans = self._batch_slices(int(batch["img"].shape[0]), len(device_ids))
        scattered_inputs: list[tuple[Any, ...]] = []
        scattered_kwargs: list[dict[str, Any]] = []
        for device_id, (start, end) in zip(device_ids, spans):
            device = torch.device("cuda", device_id)
            local_batch = self._slice_batch_for_device(batch, start, end, device)
            scattered_inputs.append((local_batch,))
            scattered_kwargs.append({})
        return tuple(scattered_inputs), tuple(scattered_kwargs)

    def gather(self, outputs: list[Any], output_device: int) -> Any:
        if outputs and isinstance(outputs[0], tuple) and len(outputs[0]) == 2:
            device = torch.device("cuda", output_device) if isinstance(output_device, int) else output_device
            losses = []
            loss_items = []
            for loss, items in outputs:
                losses.append(loss.to(device).sum().reshape(()))
                loss_items.append(items.to(device).reshape(-1))
            return torch.stack(losses, 0), torch.stack(loss_items, 0).mean(0)
        return super().gather(outputs, output_device)


def _configure_windows_ddp_environment(device: Any) -> None:
    if os.name != "nt":
        return
    if _requested_device_count(device) < 2:
        return
    if str(os.environ.get("USE_LIBUV", "")).strip() == "0":
        return
    os.environ["USE_LIBUV"] = "0"
    print(
        json.dumps(
            {
                "stage": "windows_ddp_libuv_compat",
                "device": str(device),
                "use_libuv": 0,
                "reason": "PyTorch on Windows was built without libuv support; disable libuv for DDP rendezvous.",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def _patch_ultralytics_windows_multi_gpu_data_parallel() -> None:
    if os.name != "nt":
        return

    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer = trainer_module.BaseTrainer
    current_init = getattr(base_trainer, "__init__", None)
    current_train = getattr(base_trainer, "train", None)
    current_setup_train = getattr(base_trainer, "_setup_train", None)
    if (
        current_init is None
        or current_train is None
        or current_setup_train is None
        or getattr(current_train, "_biyesheji_windows_data_parallel_patch", False)
    ):
        return

    logger = getattr(trainer_module, "LOGGER", None)

    def _should_use_data_parallel(args_device: Any) -> bool:
        return (
            "LOCAL_RANK" not in os.environ
            and torch.cuda.is_available()
            and len(_visible_cuda_device_ids(args_device)) >= 2
        )

    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        current_init(self, *args, **kwargs)
        device_ids = _visible_cuda_device_ids(getattr(self.args, "device", None))
        use_data_parallel = _should_use_data_parallel(getattr(self.args, "device", None))
        self._biyesheji_windows_data_parallel = use_data_parallel
        self._biyesheji_windows_data_parallel_device_ids = device_ids
        if use_data_parallel and logger is not None:
            logger.warning(
                "Windows multi-GPU compatibility mode enabled: using torch.nn.DataParallel on CUDA devices "
                f"{device_ids}. Model architecture, batch size, and training config stay unchanged."
            )

    def patched_train(self: Any) -> None:
        if not getattr(self, "_biyesheji_windows_data_parallel", False):
            return current_train(self)

        if self.args.rect:
            trainer_module.LOGGER.warning("'rect=True' is incompatible with Multi-GPU training, setting 'rect=False'")
            self.args.rect = False
        if self.args.batch < 1.0:
            raise ValueError(
                "AutoBatch with batch<1 not supported for Windows multi-GPU compatibility mode, "
                "please specify an explicit batch size."
            )

        original_world_size = getattr(self, "world_size", 1)
        original_ddp = getattr(self, "ddp", False)
        self.world_size = 1
        self.ddp = False
        try:
            self._do_train()
        finally:
            self.world_size = original_world_size
            self.ddp = original_ddp

    def patched_setup_train(self: Any) -> None:
        current_setup_train(self)
        if not getattr(self, "_biyesheji_windows_data_parallel", False):
            return
        device_ids = list(getattr(self, "_biyesheji_windows_data_parallel_device_ids", []) or [])
        if len(device_ids) < 2 or isinstance(self.model, YOLOBatchDataParallel):
            return

        base_model = self.model
        self.model = YOLOBatchDataParallel(base_model, device_ids=device_ids, output_device=device_ids[0])
        if logger is not None:
            logger.info(
                "Wrapped training model with YOLOBatchDataParallel across CUDA devices "
                f"{device_ids} for Windows multi-GPU compatibility."
            )

    patched_train._biyesheji_windows_data_parallel_patch = True
    patched_init._biyesheji_windows_data_parallel_patch = True
    patched_setup_train._biyesheji_windows_data_parallel_patch = True
    base_trainer.__init__ = patched_init
    base_trainer.train = patched_train
    base_trainer._setup_train = patched_setup_train


def _patch_ultralytics_eval_dataloader_limits() -> None:
    detect_train_module = importlib.import_module("ultralytics.models.yolo.detect.train")
    detection_trainer_cls = detect_train_module.DetectionTrainer
    current = getattr(detection_trainer_cls, "get_dataloader", None)
    if current is None or getattr(current, "_biyesheji_eval_dataloader_limit_patch", False):
        return

    logger = getattr(detect_train_module, "LOGGER", None)

    def _env_optional_int(name: str) -> int | None:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return None
        return max(int(raw), 0)

    def patched_get_dataloader(self: Any, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train") -> Any:
        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        eval_batch = _env_optional_int("BIYESHEJI_EVAL_BATCH")
        eval_workers = _env_optional_int("BIYESHEJI_EVAL_WORKERS")
        effective_batch_size = int(batch_size)
        if mode == "val" and eval_batch:
            effective_batch_size = min(effective_batch_size, eval_batch)

        with detect_train_module.torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, effective_batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle and not np.all(dataset.batch_shapes == dataset.batch_shapes[0]):
            detect_train_module.LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False

        worker_count = self.args.workers if mode == "train" else self.args.workers * 2
        if mode == "val" and eval_workers is not None:
            worker_count = eval_workers
        if (
            mode == "val"
            and logger is not None
            and (effective_batch_size != int(batch_size) or eval_workers is not None)
            and not getattr(self, "_biyesheji_logged_eval_loader_override", False)
        ):
            logger.info(
                "Applying validation loader limits: "
                f"batch={effective_batch_size}, workers={worker_count}."
            )
            self._biyesheji_logged_eval_loader_override = True

        return detect_train_module.build_dataloader(
            dataset,
            batch=effective_batch_size,
            workers=worker_count,
            shuffle=shuffle,
            rank=rank,
            drop_last=self.args.compile and mode == "train",
        )

    patched_get_dataloader._biyesheji_eval_dataloader_limit_patch = True
    detection_trainer_cls.get_dataloader = patched_get_dataloader


def _patch_ultralytics_numeric_multi_scale() -> None:
    detect_train_module = importlib.import_module("ultralytics.models.yolo.detect.train")
    detection_trainer_cls = detect_train_module.DetectionTrainer
    current = getattr(detection_trainer_cls, "preprocess_batch", None)
    if current is None or getattr(current, "_biyesheji_numeric_multi_scale_patch", False):
        return

    logger = getattr(detect_train_module, "LOGGER", None)

    def _env_optional_float(name: str) -> float | None:
        raw = os.environ.get(name)
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        try:
            return float(text)
        except Exception:
            return None

    def patched_preprocess_batch(self: Any, batch: dict[str, Any]) -> dict[str, Any]:
        configured_multi_scale = _env_optional_float("BIYESHEJI_MULTI_SCALE_VALUE")
        enabled = bool(getattr(self.args, "multi_scale", False))

        original_multi_scale = getattr(self.args, "multi_scale", False)
        try:
            self.args.multi_scale = False
            batch = current(self, batch)
        finally:
            self.args.multi_scale = original_multi_scale

        if not enabled or configured_multi_scale is None or configured_multi_scale <= 0:
            return batch

        imgs = batch.get("img")
        if not torch.is_tensor(imgs) or imgs.ndim != 4:
            return batch

        numeric_value = min(max(float(configured_multi_scale), 0.0), 1.0)
        delta = 0.5 * numeric_value
        min_scale = max(0.5, 1.0 - delta)
        max_scale = 1.0 + delta

        stride = int(getattr(self, "stride", 32) or 32)
        base_imgsz = getattr(self.args, "imgsz", max(imgs.shape[2:]))
        if isinstance(base_imgsz, (list, tuple)):
            base_imgsz = max(int(x) for x in base_imgsz)
        else:
            base_imgsz = int(base_imgsz)

        low = max(stride, int(base_imgsz * min_scale))
        high = max(low + stride, int(base_imgsz * max_scale + stride))
        sz = random.randrange(low, high) // stride * stride
        sf = sz / max(imgs.shape[2:])
        if sf != 1:
            ns = [math.ceil(x * sf / stride) * stride for x in imgs.shape[2:]]
            imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)
            batch["img"] = imgs

        if logger is not None and not getattr(self, "_biyesheji_logged_numeric_multi_scale", False):
            logger.info(
                "Applying numeric multi-scale override: "
                f"value={numeric_value:.3f}, effective_scale=[{min_scale:.3f}, {max_scale:.3f}]."
            )
            self._biyesheji_logged_numeric_multi_scale = True
        return batch

    patched_preprocess_batch._biyesheji_numeric_multi_scale_patch = True
    detection_trainer_cls.preprocess_batch = patched_preprocess_batch


def _patch_ultralytics_amp_check() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    checks_module = importlib.import_module("ultralytics.utils.checks")
    if getattr(trainer_module.check_amp, "_biyesheji_skip_remote_amp_check", False):
        return

    def patched_check_amp(model: Any) -> bool:
        """Avoid remote model downloads during AMP self-check."""
        try:
            device = next(model.parameters()).device
            if getattr(device, "type", None) in {"cpu", "mps"}:
                return False
        except Exception:
            pass
        print("AMP: skip remote self-check model download, keep amp=True as requested", flush=True)
        return True

    patched_check_amp._biyesheji_skip_remote_amp_check = True
    trainer_module.check_amp = patched_check_amp
    checks_module.check_amp = patched_check_amp


def _patch_ultralytics_training_plot_labels() -> None:
    def _resolve_plot_label_mode() -> str:
        raw = str(os.environ.get("BIYESHEJI_PLOT_LABEL_MODE", "index")).strip().lower()
        if raw in {"name", "names", "text"}:
            return "name"
        return "index"

    def _numeric_plot_names(names: Any, model: Any = None) -> dict[int, str] | Any:
        if _resolve_plot_label_mode() == "name":
            return names
        if isinstance(names, dict) and names:
            numeric_names: dict[int, str] = {}
            for key in sorted(names, key=lambda item: int(item)):
                numeric_names[int(key)] = str(int(key))
            return numeric_names
        if isinstance(names, (list, tuple)) and names:
            return {idx: str(idx) for idx in range(len(names))}
        nc = getattr(model, "nc", None)
        if nc is None:
            nc = getattr(getattr(model, "model", None), "nc", 0)
        return {idx: str(idx) for idx in range(int(nc or 0))}

    plotting_module = importlib.import_module("ultralytics.utils.plotting")
    plot_images = plotting_module.plot_images
    annotator_cls = getattr(plotting_module, "Annotator", None)
    detect_train_module = importlib.import_module("ultralytics.models.yolo.detect.train")
    detect_val_module = importlib.import_module("ultralytics.models.yolo.detect.val")

    current_box_label = getattr(annotator_cls, "box_label", None) if annotator_cls is not None else None
    if current_box_label is not None and not getattr(current_box_label, "_biyesheji_numeric_box_label_patch", False):

        def patched_box_label(
            self: Any,
            box: Any,
            label: str = "",
            color: tuple = (128, 128, 128),
            txt_color: tuple = (255, 255, 255),
        ) -> None:
            if not label or _resolve_plot_label_mode() == "name":
                current_box_label(self, box, label=label, color=color, txt_color=txt_color)
                return

            compact_label = str(label).strip().split()[0]
            current_box_label(self, box, label="", color=color, txt_color=txt_color)
            if not compact_label:
                return
            if isinstance(box, torch.Tensor):
                box = box.tolist()

            multi_points = isinstance(box[0], list)
            p1 = [int(b) for b in box[0]] if multi_points else (int(box[0]), int(box[1]))
            badge_fill = (0, 0, 0)
            badge_text = (255, 255, 255)

            if self.pil:
                try:
                    text_w, text_h = self.font.getsize(compact_label)
                except Exception:
                    bbox = self.font.getbbox(compact_label)
                    text_w = int(bbox[2] - bbox[0])
                    text_h = int(bbox[3] - bbox[1])
                pad_x = max(int(self.lw * 1.5), 4)
                pad_y = max(int(self.lw), 4)
                badge_w = text_w + pad_x * 2
                badge_h = text_h + pad_y * 2
                outside = p1[1] >= badge_h
                x1 = max(0, min(int(p1[0]), int(self.im.size[0]) - badge_w - 1))
                y1 = int(p1[1] - badge_h if outside else p1[1])
                y1 = max(0, min(y1, int(self.im.size[1]) - badge_h - 1))
                x2 = x1 + badge_w
                y2 = y1 + badge_h
                self.draw.rectangle((x1, y1, x2, y2), fill=badge_fill, outline=color, width=max(1, self.lw // 2))
                self.draw.text((x1 + pad_x, y1 + pad_y - 1), compact_label, fill=badge_text, font=self.font)
                return

            try:
                import cv2
            except Exception:
                current_box_label(self, box, label=compact_label, color=color, txt_color=txt_color)
                return

            font_scale = max(float(getattr(self, "sf", 0.7)) * 1.15, 0.7)
            thickness = max(int(getattr(self, "tf", 1)) + 1, 2)
            (text_w, text_h), baseline = cv2.getTextSize(compact_label, 0, fontScale=font_scale, thickness=thickness)
            pad_x = max(int(getattr(self, "lw", 2)) + 2, 4)
            pad_y = max(int(getattr(self, "lw", 2)) + 1, 4)
            badge_w = text_w + pad_x * 2
            badge_h = text_h + baseline + pad_y * 2
            outside = p1[1] >= badge_h
            x1 = max(0, min(int(p1[0]), int(self.im.shape[1]) - badge_w - 1))
            y1 = int(p1[1] - badge_h if outside else p1[1])
            y1 = max(0, min(y1, int(self.im.shape[0]) - badge_h - 1))
            x2 = x1 + badge_w
            y2 = y1 + badge_h
            cv2.rectangle(self.im, (x1, y1), (x2, y2), badge_fill, -1, cv2.LINE_AA)
            cv2.rectangle(self.im, (x1, y1), (x2, y2), color, max(int(getattr(self, "lw", 2)), 1), cv2.LINE_AA)
            text_org = (x1 + pad_x, y2 - pad_y - baseline)
            cv2.putText(
                self.im,
                compact_label,
                text_org,
                0,
                font_scale,
                badge_text,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

        patched_box_label._biyesheji_numeric_box_label_patch = True
        annotator_cls.box_label = patched_box_label

    current_train = getattr(detect_train_module.DetectionTrainer, "plot_training_samples", None)
    if current_train is not None and not getattr(current_train, "_biyesheji_training_plot_labels_patch", False):

        def patched_plot_training_samples(self: Any, batch: dict[str, Any], ni: int) -> None:
            names = _numeric_plot_names(
                getattr(self, "data", {}).get("names") or getattr(getattr(self, "model", None), "names", None),
                getattr(self, "model", None),
            )
            plot_images(
                labels=batch,
                paths=batch["im_file"],
                fname=self.save_dir / f"train_batch{ni}.jpg",
                names=names,
                on_plot=self.on_plot,
            )

        patched_plot_training_samples._biyesheji_training_plot_labels_patch = True
        detect_train_module.DetectionTrainer.plot_training_samples = patched_plot_training_samples

    current_val_samples = getattr(detect_val_module.DetectionValidator, "plot_val_samples", None)
    if current_val_samples is not None and not getattr(
        current_val_samples, "_biyesheji_validation_plot_labels_patch", False
    ):

        def patched_plot_val_samples(self: Any, batch: dict[str, Any], ni: int) -> None:
            plot_images(
                labels=batch,
                paths=batch["im_file"],
                fname=self.save_dir / f"val_batch{ni}_labels.jpg",
                names=_numeric_plot_names(getattr(self, "names", None), getattr(self, "model", None)),
                on_plot=self.on_plot,
            )

        patched_plot_val_samples._biyesheji_validation_plot_labels_patch = True
        detect_val_module.DetectionValidator.plot_val_samples = patched_plot_val_samples

    current_val_preds = getattr(detect_val_module.DetectionValidator, "plot_predictions", None)
    if current_val_preds is not None and not getattr(current_val_preds, "_biyesheji_prediction_plot_labels_patch", False):

        def patched_plot_predictions(
            self: Any,
            batch: dict[str, Any],
            preds: list[dict[str, torch.Tensor]],
            ni: int,
            max_det: int | None = None,
        ) -> None:
            ops = importlib.import_module("ultralytics.utils.ops")

            for i, pred in enumerate(preds):
                pred["batch_idx"] = torch.ones_like(pred["conf"]) * i
            keys = preds[0].keys()
            max_det = max_det or self.args.max_det
            batched_preds = {k: torch.cat([x[k][:max_det] for x in preds], dim=0) for k in keys}
            batched_preds["bboxes"][:, :4] = ops.xyxy2xywh(batched_preds["bboxes"][:, :4])
            plot_images(
                images=batch["img"],
                labels=batched_preds,
                paths=batch["im_file"],
                fname=self.save_dir / f"val_batch{ni}_pred.jpg",
                names=_numeric_plot_names(getattr(self, "names", None), getattr(self, "model", None)),
                on_plot=self.on_plot,
            )

        patched_plot_predictions._biyesheji_prediction_plot_labels_patch = True
        detect_val_module.DetectionValidator.plot_predictions = patched_plot_predictions


def _patch_ultralytics_smart_early_stopping() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    torch_utils_module = importlib.import_module("ultralytics.utils.torch_utils")
    base_trainer = trainer_module.BaseTrainer
    current_validate = getattr(base_trainer, "validate", None)
    if current_validate is None or getattr(current_validate, "_biyesheji_smart_early_stop_patch", False):
        return

    def _env_bool(name: str, default: bool) -> bool:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

    def _env_int(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        try:
            return int(float(raw))
        except Exception:
            return default

    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        try:
            return float(raw)
        except Exception:
            return default

    class SmartEarlyStopping:
        """Use mAP, train loss and val loss trends together to reduce premature stopping."""

        def __init__(self, patience: int = 50):
            self.best_fitness = 0.0
            self.best_epoch = 0
            self.patience = patience or float("inf")
            self.possible_stop = False
            self.enabled = _env_bool("BIYESHEJI_SMART_EARLY_STOP", True)
            patience_int = patience or 0
            self.min_epochs = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_MIN_EPOCHS", max(8, patience_int // 2)), 0)
            default_overfit = max(4, patience_int // 2) if patience_int else 8
            self.overfit_patience = _env_int("BIYESHEJI_SMART_EARLY_STOP_OVERFIT_PATIENCE", default_overfit)
            self.metric_delta = max(_env_float("BIYESHEJI_SMART_EARLY_STOP_METRIC_DELTA", 0.0015), 0.0)
            self.val_delta = max(_env_float("BIYESHEJI_SMART_EARLY_STOP_VAL_DELTA", 0.01), 0.0)
            self.gap_ratio = max(_env_float("BIYESHEJI_SMART_EARLY_STOP_GAP_RATIO", 1.22), 1.0)
            default_plateau_window = min(max(4, patience_int // 2 if patience_int else 4), 8)
            self.plateau_window = max(
                _env_int("BIYESHEJI_SMART_EARLY_STOP_PLATEAU_WINDOW", default_plateau_window),
                2,
            )
            self.plateau_spread = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_PLATEAU_SPREAD", max(self.metric_delta * 0.75, 0.0008)),
                0.0,
            )
            self.post_unfreeze_grace = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_POST_UNFREEZE_GRACE", 3), 0)
            default_degrade_patience = max(3, self.overfit_patience - 2) if self.overfit_patience else 3
            self.degrade_patience = max(
                _env_int("BIYESHEJI_SMART_EARLY_STOP_DEGRADE_PATIENCE", default_degrade_patience),
                1,
            )
            self.hard_patience = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_HARD_PATIENCE", 0), 0)
            self.metric_drop = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_METRIC_DROP", max(self.metric_delta * 1.25, 0.0015)),
                0.0,
            )
            self.min_gain_after_unfreeze = max(
                _env_float(
                    "BIYESHEJI_SMART_EARLY_STOP_MIN_GAIN_AFTER_UNFREEZE",
                    max(self.metric_delta * 0.8, 0.0008),
                ),
                0.0,
            )
            self.precision_delta = max(_env_float("BIYESHEJI_SMART_EARLY_STOP_PRECISION_DELTA", 0.005), 0.0)
            self.recall_delta = max(_env_float("BIYESHEJI_SMART_EARLY_STOP_RECALL_DELTA", 0.005), 0.0)
            default_plateau_patience = max(2, self.plateau_window - 1)
            self.plateau_patience = max(
                _env_int("BIYESHEJI_SMART_EARLY_STOP_PLATEAU_PATIENCE", default_plateau_patience),
                1,
            )
            self.loss_patience = max(
                _env_int("BIYESHEJI_SMART_EARLY_STOP_LOSS_PATIENCE", min(max(2, self.overfit_patience), 5)),
                1,
            )
            self.val_box_delta = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_VAL_BOX_DELTA", max(self.val_delta * 0.35, 0.0006)),
                0.0,
            )
            self.val_dfl_delta = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_VAL_DFL_DELTA", max(self.val_delta * 0.35, 0.0008)),
                0.0,
            )
            self.val_cls_delta = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_VAL_CLS_DELTA", max(self.val_delta * 0.10, 0.00002)),
                0.0,
            )
            self.aux_cls_delta = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_AUX_CLS_DELTA", max(self.val_delta * 0.25, 0.0005)),
                0.0,
            )
            self.raw_bce_delta = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_RAW_BCE_DELTA", 0.035),
                0.0,
            )
            self.metric_floor = _env_float("BIYESHEJI_SMART_EARLY_STOP_METRIC_FLOOR", float("-inf"))
            self.map50_floor = _env_float("BIYESHEJI_SMART_EARLY_STOP_MAP50_FLOOR", float("-inf"))
            self.precision_floor = _env_float("BIYESHEJI_SMART_EARLY_STOP_PRECISION_FLOOR", float("-inf"))
            self.recall_floor = _env_float("BIYESHEJI_SMART_EARLY_STOP_RECALL_FLOOR", float("-inf"))
            self.floor_patience = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_FLOOR_PATIENCE", 3), 1)
            self.map50_delta = max(_env_float("BIYESHEJI_SMART_EARLY_STOP_MAP50_DELTA", 0.0008), 0.0)
            self.map50_drop = max(_env_float("BIYESHEJI_SMART_EARLY_STOP_MAP50_DROP", 0.0015), 0.0)
            self.early_gap_window = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_EARLY_GAP_WINDOW", 5), 0)
            self.early_gap_drop = max(
                _env_float("BIYESHEJI_SMART_EARLY_STOP_EARLY_GAP_DROP", max(self.metric_drop * 2.5, 0.008)),
                0.0,
            )
            self.zero_metric_epochs = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_ZERO_METRIC_EPOCHS", 2), 0)
            self.cls_zero_patience = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_CLS_ZERO_PATIENCE", 2), 1)
            self.cls_zero_counter = 0
            self.min_acceptable_metric = _env_float("BIYESHEJI_SMART_EARLY_STOP_MIN_ACCEPTABLE_METRIC", 0.0)
            self.catastrophic_epochs = max(_env_int("BIYESHEJI_SMART_EARLY_STOP_CATASTROPHIC_EPOCHS", 6), 0)
            self.best_metric = float("-inf")
            self.best_map50 = float("-inf")
            self.best_val_loss = float("inf")
            self.best_train_loss = float("inf")
            self.best_val_box_loss = float("inf")
            self.best_val_cls_loss = float("inf")
            self.best_val_dfl_loss = float("inf")
            self.best_val_aux_cls_loss = float("inf")
            self.best_train_aux_cls_loss = float("inf")
            self.best_raw_bce_cls_loss = float("inf")
            self.best_precision = float("-inf")
            self.best_recall = float("-inf")
            self.no_improve_epochs = 0
            self.overfit_epochs = 0
            self.degrade_epochs = 0
            self.loss_worse_epochs = 0
            self.floor_bad_epochs = 0
            self.map50_degrade_epochs = 0
            self.context: dict[str, float | int | str] = {}
            self.history: list[dict[str, float]] = []
            self.progressive_unfreeze_epoch = _env_int("BIYESHEJI_PROGRESSIVE_UNFREEZE_EPOCH", -1)
            self.metric_at_unfreeze: float | None = None

        def update_context(self, context: dict[str, float | int | str]) -> None:
            self.context = context

        def _basic_stop(self, epoch: int, fitness: float | None) -> bool:
            if fitness is None:
                return False
            if fitness > self.best_fitness or self.best_fitness == 0:
                self.best_epoch = epoch
                self.best_fitness = fitness
            delta = epoch - self.best_epoch
            self.possible_stop = delta >= (self.patience - 1)
            stop = delta >= self.patience
            if stop:
                prefix = trainer_module.colorstr("EarlyStopping: ")
                trainer_module.LOGGER.info(
                    f"{prefix}Training stopped early as no improvement observed in last {self.patience} epochs. "
                    f"Best results observed at epoch {self.best_epoch}, best model saved as best.pt."
                )
            return stop

        def __call__(self, epoch: int, fitness: float | None) -> bool:
            if fitness is None:
                return False
            if not self.enabled or not np.isfinite(self.patience):
                return self._basic_stop(epoch, fitness)

            metric = float(self.context.get("primary_metric", fitness))
            map50 = float(self.context.get("map50", float("-inf")))
            train_total = float(self.context.get("train_total_loss", float("inf")))
            val_total = float(self.context.get("val_total_loss", float("inf")))
            val_box_loss = float(self.context.get("val_box_loss", float("inf")))
            val_cls_loss = float(self.context.get("val_cls_loss", float("inf")))
            val_dfl_loss = float(self.context.get("val_dfl_loss", float("inf")))
            val_aux_cls_loss = float(self.context.get("val_aux_cls_loss", float("inf")))
            train_aux_cls_loss = float(self.context.get("train_aux_cls_loss", float("inf")))
            raw_bce_cls_loss = float(self.context.get("train_raw_bce_cls_loss", float("inf")))
            precision = float(self.context.get("precision", float("-inf")))
            recall = float(self.context.get("recall", float("-inf")))
            self._last_precision = precision
            self._last_recall = recall
            self._last_map50 = map50
            metric_is_finite = np.isfinite(metric)
            map50_is_finite = np.isfinite(map50)
            train_is_finite = np.isfinite(train_total)
            val_is_finite = np.isfinite(val_total)
            val_box_is_finite = np.isfinite(val_box_loss)
            val_cls_is_finite = np.isfinite(val_cls_loss)
            val_dfl_is_finite = np.isfinite(val_dfl_loss)
            val_aux_cls_is_finite = np.isfinite(val_aux_cls_loss)
            train_aux_cls_is_finite = np.isfinite(train_aux_cls_loss)
            raw_bce_is_finite = np.isfinite(raw_bce_cls_loss)
            precision_is_finite = np.isfinite(precision)
            recall_is_finite = np.isfinite(recall)
            self.history.append(
                {
                    "epoch": float(epoch),
                    "metric": metric,
                    "map50": map50,
                    "train_total": train_total,
                    "val_total": val_total,
                    "val_box": val_box_loss,
                    "val_cls": val_cls_loss,
                    "val_dfl": val_dfl_loss,
                    "val_aux_cls": val_aux_cls_loss,
                    "train_aux_cls": train_aux_cls_loss,
                    "raw_bce": raw_bce_cls_loss,
                    "precision": precision,
                    "recall": recall,
                }
            )
            if self.progressive_unfreeze_epoch > 0 and epoch >= self.progressive_unfreeze_epoch and self.metric_at_unfreeze is None:
                baseline_metric = self.best_metric if np.isfinite(self.best_metric) else metric
                self.metric_at_unfreeze = max(float(baseline_metric), float(metric)) if metric_is_finite else float(baseline_metric)
            metric_floor = self.best_metric if metric_is_finite and np.isfinite(self.best_metric) else metric
            metric_improved = metric_is_finite and (
                not np.isfinite(self.best_metric) or metric > self.best_metric + self.metric_delta
            )
            map50_improved = map50_is_finite and (
                not np.isfinite(self.best_map50) or map50 > self.best_map50 + self.map50_delta
            )
            val_improved = val_is_finite and (
                not np.isfinite(self.best_val_loss) or val_total < self.best_val_loss - self.val_delta
            )
            metric_not_worse = (not metric_is_finite) or (not np.isfinite(self.best_metric)) or (
                metric >= self.best_metric - self.metric_delta * 0.5
            )
            precision_improved = precision_is_finite and (
                not np.isfinite(self.best_precision) or precision > self.best_precision + self.precision_delta
            )
            recall_improved = recall_is_finite and (
                not np.isfinite(self.best_recall) or recall > self.best_recall + self.recall_delta
            )
            secondary_metric_improved = metric_not_worse and (map50_improved or precision_improved or recall_improved)
            meaningful_improved = metric_improved or (val_improved and metric_not_worse) or secondary_metric_improved

            if meaningful_improved or self.best_fitness == 0 or fitness > self.best_fitness:
                self.best_epoch = epoch
                self.best_fitness = max(float(fitness), float(self.best_fitness))
                if metric_is_finite:
                    self.best_metric = max(metric_floor, metric)
                if map50_is_finite:
                    self.best_map50 = max(self.best_map50, map50)
                if val_is_finite:
                    self.best_val_loss = min(self.best_val_loss, val_total)
                if train_is_finite:
                    self.best_train_loss = min(self.best_train_loss, train_total)
                if val_box_is_finite:
                    self.best_val_box_loss = min(self.best_val_box_loss, val_box_loss)
                if val_cls_is_finite:
                    self.best_val_cls_loss = min(self.best_val_cls_loss, val_cls_loss)
                if val_dfl_is_finite:
                    self.best_val_dfl_loss = min(self.best_val_dfl_loss, val_dfl_loss)
                if val_aux_cls_is_finite:
                    self.best_val_aux_cls_loss = min(self.best_val_aux_cls_loss, val_aux_cls_loss)
                if train_aux_cls_is_finite:
                    self.best_train_aux_cls_loss = min(self.best_train_aux_cls_loss, train_aux_cls_loss)
                if raw_bce_is_finite:
                    self.best_raw_bce_cls_loss = min(self.best_raw_bce_cls_loss, raw_bce_cls_loss)
                if precision_is_finite:
                    self.best_precision = max(self.best_precision, precision)
                if recall_is_finite:
                    self.best_recall = max(self.best_recall, recall)
                self.no_improve_epochs = 0
                self.overfit_epochs = 0
                self.degrade_epochs = 0
                self.loss_worse_epochs = 0
                self.floor_bad_epochs = 0
                self.map50_degrade_epochs = 0
                self.possible_stop = False
                return False

            self.no_improve_epochs += 1
            train_improving = train_is_finite and (
                not np.isfinite(self.best_train_loss) or train_total < self.best_train_loss - self.val_delta
            )
            val_worsening = val_is_finite and np.isfinite(self.best_val_loss) and val_total > self.best_val_loss + self.val_delta
            gap_ratio = val_total / max(train_total, 1e-6) if train_is_finite and val_is_finite else 1.0
            overfit_signal = train_improving and val_worsening and metric <= metric_floor + self.metric_delta * 0.25 and gap_ratio >= self.gap_ratio
            self.overfit_epochs = self.overfit_epochs + 1 if overfit_signal else 0
            degrade_signal = metric_is_finite and np.isfinite(self.best_metric) and metric <= self.best_metric - self.metric_drop
            self.degrade_epochs = self.degrade_epochs + 1 if degrade_signal else 0
            map50_degrade_signal = map50_is_finite and np.isfinite(self.best_map50) and map50 <= self.best_map50 - self.map50_drop
            self.map50_degrade_epochs = self.map50_degrade_epochs + 1 if map50_degrade_signal else 0
            val_box_worsening = (
                val_box_is_finite
                and np.isfinite(self.best_val_box_loss)
                and val_box_loss > self.best_val_box_loss + self.val_box_delta
            )
            val_cls_worsening = (
                val_cls_is_finite
                and np.isfinite(self.best_val_cls_loss)
                and val_cls_loss > self.best_val_cls_loss + self.val_cls_delta
            )
            val_dfl_worsening = (
                val_dfl_is_finite
                and np.isfinite(self.best_val_dfl_loss)
                and val_dfl_loss > self.best_val_dfl_loss + self.val_dfl_delta
            )
            val_aux_cls_worsening = (
                val_aux_cls_is_finite
                and np.isfinite(self.best_val_aux_cls_loss)
                and val_aux_cls_loss > self.best_val_aux_cls_loss + self.aux_cls_delta
            )
            raw_bce_worsening = (
                raw_bce_is_finite
                and np.isfinite(self.best_raw_bce_cls_loss)
                and raw_bce_cls_loss > self.best_raw_bce_cls_loss + self.raw_bce_delta
            )
            loss_regression_count = (
                int(val_box_worsening)
                + int(val_cls_worsening)
                + int(val_dfl_worsening)
                + int(val_aux_cls_worsening)
                + int(raw_bce_worsening)
            )
            loss_regression_signal = (
                loss_regression_count >= 2
                and metric_is_finite
                and metric <= metric_floor + self.metric_delta * 0.25
            )
            self.loss_worse_epochs = self.loss_worse_epochs + 1 if loss_regression_signal else 0
            below_floor_signal = (
                (metric_is_finite and metric < self.metric_floor)
                or (map50_is_finite and map50 < self.map50_floor)
                or (precision_is_finite and precision < self.precision_floor)
                or (recall_is_finite and recall < self.recall_floor)
            )
            self.floor_bad_epochs = self.floor_bad_epochs + 1 if below_floor_signal else 0
            recent_window = self.history[-self.plateau_window :] if self.plateau_window > 0 else []
            recent_metrics = [float(item["metric"]) for item in recent_window if np.isfinite(item["metric"])]
            recent_spread = (
                max(recent_metrics) - min(recent_metrics)
                if len(recent_window) == self.plateau_window and len(recent_metrics) == len(recent_window)
                else float("inf")
            )
            recent_contains_best = any(int(item["epoch"]) == self.best_epoch for item in recent_window)
            plateau_signal = (
                len(recent_window) == self.plateau_window
                and len(recent_metrics) == len(recent_window)
                and not recent_contains_best
                and recent_spread <= self.plateau_spread
            )
            after_unfreeze_window = (
                self.metric_at_unfreeze is not None
                and self.progressive_unfreeze_epoch > 0
                and epoch >= self.progressive_unfreeze_epoch + self.post_unfreeze_grace
            )
            no_gain_after_unfreeze = (
                after_unfreeze_window
                and np.isfinite(self.best_metric)
                and self.best_metric <= float(self.metric_at_unfreeze) + self.min_gain_after_unfreeze
            )

            reached_min_epochs = epoch >= self.min_epochs
            plateau_stop = reached_min_epochs and self.no_improve_epochs >= self.patience
            overfit_stop = reached_min_epochs and self.overfit_epochs >= self.overfit_patience
            degrade_stop = reached_min_epochs and self.degrade_epochs >= self.degrade_patience
            loss_regression_stop = reached_min_epochs and self.loss_worse_epochs >= self.loss_patience
            floor_stop = reached_min_epochs and self.floor_bad_epochs >= self.floor_patience
            map50_degrade_stop = reached_min_epochs and self.map50_degrade_epochs >= self.degrade_patience
            hard_patience_stop = (
                reached_min_epochs and self.hard_patience > 0 and self.no_improve_epochs >= self.hard_patience
            )
            strict_plateau_stop = (
                reached_min_epochs and plateau_signal and self.no_improve_epochs >= self.plateau_patience
            )
            post_unfreeze_plateau_stop = reached_min_epochs and plateau_signal and no_gain_after_unfreeze
            self.possible_stop = reached_min_epochs and (
                self.no_improve_epochs >= (self.patience - 1)
                or self.overfit_epochs >= (self.overfit_patience - 1)
                or (self.hard_patience > 0 and self.no_improve_epochs >= max(1, self.hard_patience - 1))
            )
            early_gap_signal = False
            if self.early_gap_window > 0 and epoch <= self.early_gap_window and self.best_epoch > 0:
                if metric_is_finite and np.isfinite(self.best_metric):
                    early_gap_signal = metric <= self.best_metric - self.early_gap_drop
            early_gap_stop = early_gap_signal
            zero_metric = False
            if self.zero_metric_epochs > 0 and epoch >= self.zero_metric_epochs:
                if not metric_is_finite or metric <= 0.0:
                    zero_metric = True
                if epoch >= self.zero_metric_epochs:
                    p = getattr(self, "_last_precision", None)
                    r = getattr(self, "_last_recall", None)
                    m50 = getattr(self, "_last_map50", None)
                    if (p is not None and p <= 0.0) or (r is not None and r <= 0.0) or (m50 is not None and m50 <= 0.0):
                        zero_metric = True
            zero_metric_stop = (epoch >= self.zero_metric_epochs and self.zero_metric_epochs > 0) and zero_metric
            catastrophic_stop = False
            if self.min_acceptable_metric > 0 and epoch >= self.catastrophic_epochs:
                if metric_is_finite and metric < self.min_acceptable_metric:
                    catastrophic_stop = True
            catastrophic_reason = ""
            if catastrophic_stop:
                catastrophic_reason = f"catastrophic: mAP50-95={metric:.5f} < min_acceptable={self.min_acceptable_metric:.5f} (严重退化, 父模型权重可能未加载或配置错误)"
            cls_loss_zero = False
            if self.cls_zero_patience > 0:
                if val_cls_is_finite and val_cls_loss == 0.0:
                    self.cls_zero_counter += 1
                else:
                    self.cls_zero_counter = 0
                cls_loss_zero = self.cls_zero_counter >= self.cls_zero_patience
            cls_zero_stop = cls_loss_zero
            stop = (
                plateau_stop
                or overfit_stop
                or degrade_stop
                or map50_degrade_stop
                or loss_regression_stop
                or floor_stop
                or hard_patience_stop
                or strict_plateau_stop
                or post_unfreeze_plateau_stop
                or early_gap_stop
                or zero_metric_stop
                or cls_zero_stop
                or catastrophic_stop
            )
            if stop:
                if catastrophic_stop:
                    reason = catastrophic_reason
                elif zero_metric_stop:
                    reason = "zero-metric: 指标为0"
                elif cls_zero_stop:
                    reason = f"val_cls_loss=0连续{self.cls_zero_counter}个epoch(分类头崩塌)"
                elif early_gap_stop:
                    reason = "early peak-then-fall"
                elif overfit_stop:
                    reason = "overfit trend"
                elif floor_stop:
                    reason = "metric floor"
                elif loss_regression_stop:
                    reason = "loss regression"
                elif map50_degrade_stop:
                    reason = "mAP50 regression"
                elif hard_patience_stop:
                    reason = "hard no-improve patience"
                elif post_unfreeze_plateau_stop:
                    reason = "post-unfreeze no gain"
                elif strict_plateau_stop:
                    reason = "recent plateau"
                elif degrade_stop:
                    reason = "metric regression"
                else:
                    reason = "no joint improvement"
                prefix = trainer_module.colorstr("SmartEarlyStopping: ")
                trainer_module.LOGGER.info(
                    f"{prefix}Stopping at epoch {epoch}. reason={reason}, best_epoch={self.best_epoch}, "
                    f"best_mAP50-95={self.best_metric if np.isfinite(self.best_metric) else metric:.5f}, "
                    f"current_mAP50-95={metric:.5f}, mAP50={map50:.5f}, precision={precision:.5f}, recall={recall:.5f}, "
                    f"train_loss_sum={train_total:.5f}, val_loss_sum={val_total:.5f}, "
                    f"val_box={val_box_loss:.5f}, val_cls={val_cls_loss:.5f}, val_dfl={val_dfl_loss:.5f}, "
                    f"val_aux_cls={val_aux_cls_loss:.5f}, train_aux_cls={train_aux_cls_loss:.5f}, "
                    f"raw_bce_cls={raw_bce_cls_loss:.5f}, loss_regressions={loss_regression_count}, "
                    f"recent_spread={recent_spread:.5f}"
                )
            return stop

    def patched_validate(self: Any) -> tuple[dict[str, Any] | None, float | None]:
        if self.ema and self.world_size > 1:
            for buffer in self.ema.ema.buffers():
                dist.broadcast(buffer, src=0)
        metrics = self.validator(self)
        if metrics is None:
            return None, None
        metrics = dict(metrics)
        fitness = metrics.pop("fitness", -self.loss.detach().cpu().numpy())
        if not self.best_fitness or self.best_fitness < fitness:
            self.best_fitness = fitness
        train_loss_items = self.label_loss_items(self.tloss)
        train_total_loss = float(
            sum(
                float(value)
                for key, value in train_loss_items.items()
                if not str(key).startswith("train/raw_")
            )
        )
        val_total_loss = float(
            sum(
                float(metrics.get(key, 0.0))
                for key in ("val/box_loss", "val/cls_loss", "val/dfl_loss", "val/aux_cls_loss")
            )
        )
        train_raw_bce_cls_loss = float(train_loss_items.get("train/raw_bce_cls_loss", float("nan")))
        train_aux_cls_loss = float(train_loss_items.get("train/aux_cls_loss", float("nan")))
        primary_metric = float(metrics.get("metrics/mAP50-95(B)", fitness))
        context = {
            "epoch": int(getattr(self, "epoch", -1)) + 1,
            "primary_metric": primary_metric,
            "map50": float(metrics.get("metrics/mAP50(B)", float("nan"))),
            "fitness": float(fitness),
            "precision": float(metrics.get("metrics/precision(B)", float("nan"))),
            "recall": float(metrics.get("metrics/recall(B)", float("nan"))),
            "train_total_loss": train_total_loss,
            "train_raw_bce_cls_loss": train_raw_bce_cls_loss,
            "train_aux_cls_loss": train_aux_cls_loss,
            "val_total_loss": val_total_loss,
            "val_box_loss": float(metrics.get("val/box_loss", float("nan"))),
            "val_cls_loss": float(metrics.get("val/cls_loss", float("nan"))),
            "val_dfl_loss": float(metrics.get("val/dfl_loss", float("nan"))),
            "val_aux_cls_loss": float(metrics.get("val/aux_cls_loss", float("nan"))),
            "val_to_train_ratio": float(val_total_loss / max(train_total_loss, 1e-6)),
        }
        if hasattr(self.stopper, "update_context"):
            self.stopper.update_context(context)
        return metrics, fitness

    SmartEarlyStopping.__name__ = "EarlyStopping"
    SmartEarlyStopping.__qualname__ = "EarlyStopping"
    patched_validate._biyesheji_smart_early_stop_patch = True
    base_trainer.validate = patched_validate
    trainer_module.EarlyStopping = SmartEarlyStopping
    torch_utils_module.EarlyStopping = SmartEarlyStopping


def _patch_ultralytics_progressive_unfreeze() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer = trainer_module.BaseTrainer
    current = getattr(base_trainer, "_model_train", None)
    if current is None or getattr(current, "_biyesheji_progressive_unfreeze_patch", False):
        return

    logger = getattr(trainer_module, "LOGGER", None)

    def _env_optional_int(name: str) -> int | None:
        raw = os.environ.get(name)
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        try:
            return int(float(text))
        except Exception:
            return None

    def patched_model_train(self: Any) -> Any:
        target_epoch = _env_optional_int("BIYESHEJI_PROGRESSIVE_UNFREEZE_EPOCH")
        target_freeze = _env_optional_int("BIYESHEJI_PROGRESSIVE_UNFREEZE_FREEZE")
        current_epoch = int(getattr(self, "epoch", -1))
        if (
            target_epoch is not None
            and target_freeze is not None
            and current_epoch >= target_epoch
            and not getattr(self, "_biyesheji_progressive_unfreeze_applied", False)
        ):
            freeze_count = max(target_freeze, 0)
            always_freeze_names = [".dfl"]
            freeze_layer_names = [f"model.{x}." for x in range(freeze_count)] + always_freeze_names
            self.freeze_layer_names = freeze_layer_names
            updated_count = 0
            for name, param in self.model.named_parameters():
                should_freeze = any(token in name for token in freeze_layer_names)
                if should_freeze:
                    param.requires_grad = False
                elif not param.requires_grad and param.dtype.is_floating_point:
                    param.requires_grad = True
                    updated_count += 1
            self._biyesheji_progressive_unfreeze_applied = True
            if logger is not None:
                logger.info(
                    f"Applying progressive unfreeze at epoch {current_epoch + 1}: "
                    f"freeze={freeze_count}, re-enabled {updated_count} parameter tensors"
                )
        return current(self)

    patched_model_train._biyesheji_progressive_unfreeze_patch = True
    base_trainer._model_train = patched_model_train


class SAM(torch.optim.Optimizer):
    """SAM optimizer wrapper - forces model into flat loss minima.

    Designed for use with Ultralytics training loop: replaces the trainer's
    optimizer_step method to implement SAM two-step update inline.
    """

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"rho must be non-negative, got {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p)
                if group["adaptive"]:
                    e_w *= p.pow(2)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = self.state[p].get("e_w", 0)
                p.sub_(e_w)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            closure = torch.enable_grad()(closure)
            self.first_step(zero_grad=True)
            with torch.enable_grad():
                closure()
            self.second_step()
        else:
            self.base_optimizer.step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def _patch_ultralytics_sam_optimizer() -> None:
    sam_rho_str = os.environ.get("BIYESHEJI_SAM_RHO", "0") or "0"
    sam_rho = float(sam_rho_str)
    if sam_rho <= 0.0:
        return

    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer_cls = trainer_module.BaseTrainer

    # Patch build_optimizer to wrap with SAM class
    original_build = base_trainer_cls.build_optimizer
    if getattr(original_build, "_biyesheji_sam_build_patch", False):
        return

    sam_adaptive_str = os.environ.get("BIYESHEJI_SAM_ADAPTIVE", "false")
    sam_adaptive = sam_adaptive_str.strip().lower() in ("true", "1", "yes")

    def patched_build_optimizer(self: Any, *args: Any, **kwargs: Any) -> Any:
        base_opt = original_build(self, *args, **kwargs)
        base_opt_class = type(base_opt)
        params = base_opt.param_groups
        import inspect
        valid_keys = set(inspect.signature(base_opt_class.__init__).parameters.keys()) - {"self", "params"}
        base_kwargs = {k: v for k, v in base_opt.defaults.items() if k in valid_keys}
        sam_opt = SAM(params, base_opt_class, rho=sam_rho, adaptive=sam_adaptive, **base_kwargs)
        print(json.dumps({"stage": "sam_optimizer", "rho": sam_rho, "adaptive": sam_adaptive, "base": base_opt_class.__name__}, ensure_ascii=False), flush=True)
        return sam_opt

    patched_build_optimizer._biyesheji_sam_build_patch = True
    base_trainer_cls.build_optimizer = patched_build_optimizer

    # Patch preprocess_batch to cache the current batch for SAM second forward
    original_preprocess = base_trainer_cls.preprocess_batch
    if not getattr(original_preprocess, "_biyesheji_sam_preprocess_patch", False):
        def patched_preprocess_batch(self: Any, batch: Any) -> Any:
            result = original_preprocess(self, batch)
            self._sam_batch = result
            return result
        patched_preprocess_batch._biyesheji_sam_preprocess_patch = True
        base_trainer_cls.preprocess_batch = patched_preprocess_batch

    # Patch optimizer_step to implement SAM two-step
    original_optimizer_step = base_trainer_cls.optimizer_step
    if getattr(original_optimizer_step, "_biyesheji_sam_step_patch", False):
        return

    def sam_optimizer_step(self: Any) -> None:
        if not hasattr(self, "_sam_batch") or self._sam_batch is None:
            original_optimizer_step(self)
            return

        sam_opt: SAM = self.optimizer
        batch = self._sam_batch

        # Step 1: unscale + clip + SAM first step (perturb weights)
        self.scaler.unscale_(sam_opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        sam_opt.first_step(zero_grad=True)

        # Step 2: second forward + backward on perturbed weights
        with torch.cuda.amp.autocast(self.amp):
            loss, _ = self.model(batch)
            sam_loss = loss.sum()
        self.scaler.scale(sam_loss).backward()

        # Step 3: unscale + SAM second step (restore + base optimizer step)
        self.scaler.unscale_(sam_opt)
        sam_opt.second_step()

        # Step 4: finalize
        self.scaler.update()
        sam_opt.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    sam_optimizer_step._biyesheji_sam_step_patch = True
    base_trainer_cls.optimizer_step = sam_optimizer_step


def _configure_runtime_feature_flags(prepared: dict[str, Any], dataset_meta: dict[str, Any]) -> None:
    dataset_root = Path(str(dataset_meta.get("path") or Path(str(prepared["data"])).parent)).resolve()
    if str(prepared.get("cache", "")).strip().lower() == "disk":
        npy_root = dataset_root / "npy"
        _set_runtime_env_var("ULTRALYTICS_NPY_CACHE_DIR", npy_root)
        _set_runtime_env_var("BIYESHEJI_NPY_CACHE_DIR", npy_root)
    _set_runtime_env_var("BIYESHEJI_TO_GRAY_P", prepared.get("to_gray_prob"))
    _set_runtime_env_var("BIYESHEJI_CLAHE_P", prepared.get("clahe_prob"))
    _set_runtime_env_var("BIYESHEJI_BRIGHTNESS_CONTRAST_P", prepared.get("brightness_contrast_prob"))
    _set_runtime_env_var("BIYESHEJI_GAMMA_P", prepared.get("gamma_prob"))
    _set_runtime_env_var("BIYESHEJI_GAUSS_NOISE_P", prepared.get("gauss_noise_prob"))
    _set_runtime_env_var("BIYESHEJI_IMAGE_COMPRESSION_P", prepared.get("image_compression_prob"))
    _set_runtime_env_var("BIYESHEJI_FOCAL_GAMMA", prepared.get("focal_gamma"))
    _set_runtime_env_var("BIYESHEJI_FOCAL_ALPHA", prepared.get("focal_alpha"))
    _set_runtime_env_var("BIYESHEJI_CLS_LOSS_MODE", prepared.get("cls_loss_mode"))
    _set_runtime_env_var("BIYESHEJI_CLS_POS_WEIGHT", prepared.get("cls_pos_weight"))
    _set_runtime_env_var("BIYESHEJI_CLS_NEG_WEIGHT", prepared.get("cls_neg_weight"))
    _set_runtime_env_var("BIYESHEJI_CLS_QUALITY_MIN_SCORE", prepared.get("cls_quality_min_score"))
    _set_runtime_env_var("BIYESHEJI_CLS_QUALITY_GAMMA", prepared.get("cls_quality_gamma"))
    per_class_weights_mode = str(prepared.get("cls_per_class_weights_mode", "")).strip()
    per_class_weights_manual = str(prepared.get("cls_per_class_weights", "")).strip()
    if per_class_weights_manual:
        _set_runtime_env_var("BIYESHEJI_CLS_PER_CLASS_WEIGHTS", per_class_weights_manual)
        print(
            json.dumps({"stage": "per_class_weights", "source": "manual", "mode": "manual"}, ensure_ascii=False),
            flush=True,
        )
    elif per_class_weights_mode:
        data_path = prepared.get("data", "")
        weights = _build_per_class_weights(str(data_path), mode=per_class_weights_mode)
        if weights:
            _set_runtime_env_var("BIYESHEJI_CLS_PER_CLASS_WEIGHTS", ",".join(f"{w:.6f}" for w in weights))
            print(
                json.dumps(
                    {"stage": "per_class_weights", "source": "auto", "mode": per_class_weights_mode, "weights": weights},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    _set_runtime_env_var("BIYESHEJI_CLS_LOSS_DISPLAY_SCALE", prepared.get("cls_loss_display_scale"))
    _set_runtime_env_var("BIYESHEJI_ROI_CROP", prepared.get("roi_crop") or dataset_meta.get("roi_crop"))
    _set_runtime_env_var("BIYESHEJI_ROI_CROP_P", prepared.get("roi_crop_prob") or dataset_meta.get("roi_crop_prob"))
    _set_runtime_env_var("BIYESHEJI_ROI_CROP_MARGIN", prepared.get("roi_crop_margin") or dataset_meta.get("roi_crop_margin"))
    _set_runtime_env_var(
        "BIYESHEJI_ROI_MIN_AREA_RATIO", prepared.get("roi_min_area_ratio") or dataset_meta.get("roi_min_area_ratio")
    )
    _set_runtime_env_var("BIYESHEJI_PATCH_CROP", prepared.get("patch_crop") or dataset_meta.get("patch_crop"))
    _set_runtime_env_var(
        "BIYESHEJI_PATCH_CROP_P", prepared.get("patch_crop_prob") or dataset_meta.get("patch_crop_prob")
    )
    _set_runtime_env_var(
        "BIYESHEJI_PATCH_CROP_MIN_SCALE",
        prepared.get("patch_crop_min_scale") or dataset_meta.get("patch_crop_min_scale"),
    )
    _set_runtime_env_var(
        "BIYESHEJI_PATCH_CROP_MAX_SCALE",
        prepared.get("patch_crop_max_scale") or dataset_meta.get("patch_crop_max_scale"),
    )
    _set_runtime_env_var(
        "BIYESHEJI_PATCH_CROP_JITTER", prepared.get("patch_crop_jitter") or dataset_meta.get("patch_crop_jitter")
    )
    _set_runtime_env_var(
        "BIYESHEJI_PATCH_CROP_FOCUS_SMALL",
        prepared.get("patch_crop_focus_small") or dataset_meta.get("patch_crop_focus_small"),
    )
    _set_runtime_env_var("BIYESHEJI_CIOU_TOP_WEIGHT", prepared.get("ciou_top_weight"))
    _set_runtime_env_var("BIYESHEJI_CIOU_BOTTOM_WEIGHT", prepared.get("ciou_bottom_weight"))
    _set_runtime_env_var("BIYESHEJI_CIOU_LEFT_WEIGHT", prepared.get("ciou_left_weight"))
    _set_runtime_env_var("BIYESHEJI_CIOU_RIGHT_WEIGHT", prepared.get("ciou_right_weight"))
    _set_runtime_env_var("BIYESHEJI_DICE_LOSS_GAIN", prepared.get("dice_loss_gain"))
    _set_runtime_env_var("BIYESHEJI_THIN_BOX_ENABLED", prepared.get("thin_box_enabled"))
    _set_runtime_env_var("BIYESHEJI_THIN_BOX_THRESHOLD", prepared.get("thin_box_threshold"))
    _set_runtime_env_var("BIYESHEJI_THIN_BOX_BOOST", prepared.get("thin_box_boost"))
    _set_runtime_env_var("BIYESHEJI_ENABLE_DCNV2", prepared.get("enable_dcnv2"))
    _set_runtime_env_var("BIYESHEJI_INIT_FROM_SCRATCH", prepared.get("init_from_scratch"))
    _set_runtime_env_var("BIYESHEJI_SAM_RHO", prepared.get("sam_rho"))
    _set_runtime_env_var("BIYESHEJI_SAM_ADAPTIVE", prepared.get("sam_adaptive"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS", prepared.get("multitask_cls"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_GAIN", prepared.get("multitask_cls_gain"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_LOSS", prepared.get("multitask_cls_loss"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_POS_WEIGHT", prepared.get("multitask_cls_pos_weight"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_NEG_WEIGHT", prepared.get("multitask_cls_neg_weight"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_FOCAL_GAMMA", prepared.get("multitask_cls_focal_gamma"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_FOCAL_ALPHA", prepared.get("multitask_cls_focal_alpha"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_MODE", prepared.get("multitask_cls_mode"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_BACKBONE", prepared.get("multitask_cls_backbone"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_BACKBONE_PATH", prepared.get("multitask_cls_backbone_path"))
    _set_runtime_env_var(
        "BIYESHEJI_MULTITASK_CLS_BACKBONE_TRAINABLE", prepared.get("multitask_cls_backbone_trainable")
    )
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_BACKBONE_DROPOUT", prepared.get("multitask_cls_backbone_dropout"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_REFINE_DET", prepared.get("multitask_cls_refine_det"))
    _set_runtime_env_var("BIYESHEJI_MULTITASK_CLS_REFINE_AUX", prepared.get("multitask_cls_refine_aux"))
    _set_runtime_env_var("BIYESHEJI_FORCE_ARGS_RESUME_TRUE", prepared.get("resume"))
    _set_runtime_env_var("BIYESHEJI_FORCE_ARGS_SOURCE", prepared.get("config_yaml"))
    _set_runtime_env_var("BIYESHEJI_DATALOADER_PREFETCH_FACTOR", prepared.get("prefetch_factor"))
    _set_runtime_env_var("BIYESHEJI_DATALOADER_PIN_MEMORY", prepared.get("pin_memory"))
    _set_runtime_env_var("BIYESHEJI_DATALOADER_PERSISTENT_WORKERS", prepared.get("persistent_workers"))
    _set_runtime_env_var("BIYESHEJI_RAM_CACHE_MAX_WORKERS", prepared.get("ram_cache_max_workers"))
    _set_runtime_env_var("BIYESHEJI_MULTI_SCALE_VALUE", prepared.get("multi_scale"))
    _set_runtime_env_var("BIYESHEJI_EVAL_BATCH", prepared.get("eval_batch"))
    _set_runtime_env_var("BIYESHEJI_EVAL_WORKERS", prepared.get("eval_workers"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP", prepared.get("smart_early_stop"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_MIN_EPOCHS", prepared.get("smart_early_stop_min_epochs"))
    _set_runtime_env_var(
        "BIYESHEJI_SMART_EARLY_STOP_OVERFIT_PATIENCE", prepared.get("smart_early_stop_overfit_patience")
    )
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_METRIC_DELTA", prepared.get("smart_early_stop_metric_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_PLATEAU_WINDOW", prepared.get("smart_early_stop_plateau_window"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_PLATEAU_SPREAD", prepared.get("smart_early_stop_plateau_spread"))
    _set_runtime_env_var(
        "BIYESHEJI_SMART_EARLY_STOP_POST_UNFREEZE_GRACE", prepared.get("smart_early_stop_post_unfreeze_grace")
    )
    _set_runtime_env_var(
        "BIYESHEJI_SMART_EARLY_STOP_DEGRADE_PATIENCE", prepared.get("smart_early_stop_degrade_patience")
    )
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_METRIC_DROP", prepared.get("smart_early_stop_metric_drop"))
    _set_runtime_env_var(
        "BIYESHEJI_SMART_EARLY_STOP_MIN_GAIN_AFTER_UNFREEZE",
        prepared.get("smart_early_stop_min_gain_after_unfreeze"),
    )
    _set_runtime_env_var(
        "BIYESHEJI_SMART_EARLY_STOP_PRECISION_DELTA", prepared.get("smart_early_stop_precision_delta")
    )
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_RECALL_DELTA", prepared.get("smart_early_stop_recall_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_HARD_PATIENCE", prepared.get("smart_early_stop_hard_patience"))
    _set_runtime_env_var(
        "BIYESHEJI_SMART_EARLY_STOP_PLATEAU_PATIENCE", prepared.get("smart_early_stop_plateau_patience")
    )
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_LOSS_PATIENCE", prepared.get("smart_early_stop_loss_patience"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_VAL_BOX_DELTA", prepared.get("smart_early_stop_val_box_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_VAL_CLS_DELTA", prepared.get("smart_early_stop_val_cls_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_VAL_DFL_DELTA", prepared.get("smart_early_stop_val_dfl_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_AUX_CLS_DELTA", prepared.get("smart_early_stop_aux_cls_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_RAW_BCE_DELTA", prepared.get("smart_early_stop_raw_bce_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_METRIC_FLOOR", prepared.get("smart_early_stop_metric_floor"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_MAP50_FLOOR", prepared.get("smart_early_stop_map50_floor"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_PRECISION_FLOOR", prepared.get("smart_early_stop_precision_floor"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_RECALL_FLOOR", prepared.get("smart_early_stop_recall_floor"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_MIN_ACCEPTABLE_METRIC", prepared.get("smart_early_stop_min_acceptable_metric"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_CATASTROPHIC_EPOCHS", prepared.get("smart_early_stop_catastrophic_epochs"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_FLOOR_PATIENCE", prepared.get("smart_early_stop_floor_patience"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_MAP50_DELTA", prepared.get("smart_early_stop_map50_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_MAP50_DROP", prepared.get("smart_early_stop_map50_drop"))
    _set_runtime_env_var("BIYESHEJI_PLOT_LABEL_MODE", prepared.get("plot_label_mode"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_VAL_DELTA", prepared.get("smart_early_stop_val_delta"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_EARLY_GAP_WINDOW", prepared.get("smart_early_stop_early_gap_window"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_EARLY_GAP_DROP", prepared.get("smart_early_stop_early_gap_drop"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_ZERO_METRIC_EPOCHS", prepared.get("smart_early_stop_zero_metric_epochs"))
    _set_runtime_env_var("BIYESHEJI_SMART_EARLY_STOP_CLS_ZERO_PATIENCE", prepared.get("smart_early_stop_cls_zero_patience"))
    # Register custom blocks before any YOLO/custom checkpoint construction touches parse_model().
    _patch_ultralytics_custom_modules(enable_custom_arch=bool(prepared.get("model_cfg")))
    _patch_ultralytics_amp_check()
    _patch_ultralytics_progressive_unfreeze()
    _patch_ultralytics_albumentations()
    _patch_ultralytics_dataloader()
    _patch_ultralytics_ram_cache_check()
    _patch_ultralytics_detection_loss()
    _patch_ultralytics_multitask_detection()


def _hash_config(config: dict[str, Any]) -> str:
    raw = json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _memory_template() -> str:
    return """# 训练记忆

## 使用约定
- 每次运行训练前，先读取本文件，再开始新的实验。
- 每次训练开始和结束后，都要把关键信息写回这里。
- 每次训练记录同步保存到本地 git 仓库，只跟踪文本记录，不跟踪大体积权重文件。

## 当前状态
- 项目目录：E:\\biyesheji
- 数据集：E:\\biyesheji\\datasets\\yolo_detection_dataset_v1\\data.yaml
- 当前基座模型：E:\\biyesheji\\models\\yolo26\\yolo26l.pt
- 历史 runs 已丢失，当前改为从预训练基座重新训练并保留可追溯记录。

## 已完成工作
- 重建 train_yolo_detection_v1.py
- 修复控制台 UTF-8 与 ASCII 进度条
- 加入训练 manifest 与 summary 记录
- 重新建立 E:\\biyesheji\\runs 目录

## 训练记录
"""


def _ensure_memory_file() -> None:
    if not MEMORY_PATH.exists():
        _write_text(MEMORY_PATH, _memory_template())


def _read_memory_text() -> str:
    _ensure_memory_file()
    text = MEMORY_PATH.read_text(encoding="utf-8")
    print(
        json.dumps(
            {
                "stage": "load_memory",
                "memory_file": str(MEMORY_PATH),
                "memory_chars": len(text),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return text


def _append_memory_entry(
    *,
    prepared: dict[str, Any],
    stage: str,
    model_source: str,
    save_dir: Path,
    summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    _ensure_memory_file()
    lines = [
        f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {stage}",
        f"- run_name: {prepared['name']}",
        f"- save_dir: {save_dir}",
        f"- iteration_label: {prepared['iteration_label']}",
        f"- profile: {prepared['profile']}",
        f"- python_executable: {sys.executable}",
        f"- resolved_model_source: {model_source}",
        f"- data: {prepared['data']}",
        f"- epochs/imgsz/batch: {prepared['epochs']} / {prepared['imgsz']} / {prepared['batch']}",
        f"- workers/prefetch/pin/persistent/ram_workers: {prepared['workers']} / {prepared.get('prefetch_factor')} / {prepared.get('pin_memory')} / {prepared.get('persistent_workers')} / {prepared.get('ram_cache_max_workers')}",
        f"- lr0/lrf/weight_decay: {prepared['lr0']} / {prepared['lrf']} / {prepared['weight_decay']}",
        f"- box/cls/dfl: {prepared['box']} / {prepared['cls']} / {prepared['dfl']}",
    ]
    if prepared.get("progressive_unfreeze_epoch") is not None:
        lines.append(
            f"- progressive_unfreeze(epoch/freeze): {prepared.get('progressive_unfreeze_epoch')} / {prepared.get('progressive_unfreeze_freeze')}"
        )
    if prepared.get("parent_run_name"):
        lines.append(f"- parent_run_name: {prepared['parent_run_name']}")
    if prepared.get("parent_checkpoint"):
        lines.append(f"- parent_checkpoint: {prepared['parent_checkpoint']}")
    if summary is not None:
        lines.append(f"- metric: {summary.get('metric')}")
        lines.append(f"- best_path: {summary.get('best_path')}")
    if error:
        lines.append(f"- error: {error}")
    last_error: PermissionError | None = None
    for _ in range(20):
        try:
            with MEMORY_PATH.open("a", encoding="utf-8") as file:
                file.write("\n" + "\n".join(lines) + "\n")
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.5)
    if last_error is not None:
        print(
            json.dumps(
                {
                    "stage": "memory_append_skipped",
                    "run_name": prepared["name"],
                    "memory_file": str(MEMORY_PATH),
                    "reason": str(last_error),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def _run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        git_executable = r"Z:\Program Files\Git\bin\git.exe"
        if not Path(git_executable).exists():
            git_executable = "git"
        result = subprocess.run(
            [git_executable, *args],
            cwd=cwd,
            check=False,
            text=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise RuntimeError("git executable not found in current environment") from exc
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"git {' '.join(args)} failed")
    return result


def _ensure_local_git_repo(project_root: Path) -> None:
    if not (project_root / ".git").exists():
        _run_git(["init"], cwd=project_root)
    _run_git(["config", "user.name", "biyesheji-local"], cwd=project_root)
    _run_git(["config", "user.email", "local@biyesheji.local"], cwd=project_root)


def _git_commit_training_record(
    *,
    prepared: dict[str, Any],
    save_dir: Path,
    stage: str,
) -> None:
    try:
        _ensure_local_git_repo(PROJECT_ROOT)
        tracked_paths = [
            PROJECT_ROOT / ".gitignore",
            PROJECT_ROOT / "train_yolo_detection_v1.py",
            EXTERNAL_PROFILE_DIR / "yolo11s_medical_profiles.yaml",
            MEMORY_PATH,
            save_dir / "args.yaml",
            save_dir / "results.csv",
            save_dir / "experiment_manifest.json",
            save_dir / "evaluation_summary.json",
            save_dir / "experiment_summary.json",
        ]
        if prepared.get("config_yaml"):
            tracked_paths.append(Path(str(prepared["config_yaml"])))
        if prepared.get("model_cfg"):
            tracked_paths.append(Path(str(prepared["model_cfg"])))
        existing_paths = [path.resolve() for path in tracked_paths if path.exists()]
        if not existing_paths:
            return
        rel_paths = []
        for path in existing_paths:
            try:
                rel_paths.append(str(path.relative_to(PROJECT_ROOT.resolve())))
            except ValueError:
                pass
        if not rel_paths:
            return
        _run_git(["add", "-f", "--", *rel_paths], cwd=PROJECT_ROOT)
        status = _run_git(["status", "--short", "--", *rel_paths], cwd=PROJECT_ROOT, check=False)
        if not status.stdout.strip():
            return
        _run_git(
            ["commit", "-m", f"train-record: {prepared['name']} {stage}"],
            cwd=PROJECT_ROOT,
        )
    except RuntimeError as exc:
        print(
            json.dumps(
                {
                    "stage": "git_commit_skipped",
                    "name": prepared["name"],
                    "reason": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return


def _resolve_model_path(prepared: dict[str, Any]) -> tuple[str, str]:
    candidates = [
        ("model", str(prepared["model"])),
        ("pretrained_weights", str(prepared.get("pretrained_weights", ""))),
        ("parent_checkpoint", str(prepared.get("parent_checkpoint", ""))),
        ("fallback_model", str(prepared["fallback_model"])),
    ]
    for source_tag, candidate_text in candidates:
        candidate_text = candidate_text.strip()
        if not candidate_text or candidate_text.lower() == "none":
            continue
        if Path(candidate_text).exists():
            return candidate_text, source_tag
        if "\\" not in candidate_text and "/" not in candidate_text and ":" not in candidate_text:
            for model_dir in LOCAL_MODEL_DIRS:
                if not model_dir.exists():
                    continue
                matches = sorted(model_dir.rglob(candidate_text))
                if matches:
                    return str(matches[0]), f"local_{source_tag}"
    raise FileNotFoundError(
        "未找到可用本地模型权重，且已禁止按模型名联网下载。"
        f" 请把 yaml 中的 model 改为本地 .pt 绝对路径，或把对应权重放到 {LOCAL_MODEL_DIRS[0]}。"
        f" 当前候选: model={prepared.get('model')}, pretrained_weights={prepared.get('pretrained_weights')}, fallback_model={prepared.get('fallback_model')}, parent_checkpoint={prepared.get('parent_checkpoint')}"
    )


def _discover_actual_run_dir(project: str, config_name: str) -> Path | None:
    """Find the actual run directory, handling Ultralytics auto-increment (r1->r12 etc)."""
    expected = Path(project) / config_name
    if expected.exists() and (expected / "weights" / "last.pt").exists():
        return expected
    base = config_name.rstrip("0123456789")
    if not base:
        base = config_name
    parent = Path(project)
    if not parent.exists():
        return None
    candidates = []
    for d in parent.iterdir():
        if not d.is_dir():
            continue
        last_pt = d / "weights" / "last.pt"
        if last_pt.exists() and d.name.startswith(base):
            candidates.append((d, last_pt.stat().st_mtime))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][0]


def _resolve_resume_checkpoint(prepared: dict[str, Any]) -> Path:
    explicit_path = prepared.get("resume_checkpoint")
    if explicit_path:
        checkpoint_path = Path(str(explicit_path))
    else:
        checkpoint_path = Path(str(prepared["project"])) / str(prepared["name"]) / "weights" / "last.pt"
    if not checkpoint_path.exists():
        save_dir = checkpoint_path.parent.parent
        args_yaml = save_dir / "args.yaml"
        if args_yaml.exists():
            hint = "之前的训练目录存在但未生成 last.pt（可能训练未完成或只有一个 epoch）"
        else:
            hint = "该目录为空目录，没有历史训练记录。请确认 resume: true 是否为误设置，全新训练请设 resume: false"
        raise FileNotFoundError(f"{hint}。未找到可续训的 last.pt: {checkpoint_path}")
    return checkpoint_path


def _apply_resume_args_yaml_override(prepared: dict[str, Any], save_dir: Path) -> None:
    """续训时从 save_dir 目录加载 args.yaml 并覆盖关键配置"""
    args_yaml_path = save_dir / "args.yaml"
    if not args_yaml_path.exists():
        return
    try:
        saved_args = yaml.safe_load(args_yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(saved_args, dict):
            return
        loaded = _normalize_yaml_payload_keys(saved_args)
        resume_sync_keys = {
            "data", "imgsz", "batch", "eval_batch", "epochs", "patience",
            "device", "workers", "eval_workers", "close_mosaic", "freeze",
            "multi_scale", "amp", "cache", "rect", "single_cls",
        }
        for key in resume_sync_keys:
            if key in loaded:
                prepared[key] = loaded[key]
        print(
            json.dumps(
                {
                    "stage": "resume_args_yaml_loaded",
                    "source": str(args_yaml_path),
                    "synced_keys": sorted(resume_sync_keys & loaded.keys()),
                    "data": prepared.get("data"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    except Exception as exc:
        print(
            json.dumps(
                {"stage": "resume_args_yaml_load_warning", "error": str(exc)},
                ensure_ascii=False,
            ),
            flush=True,
        )


def _build_per_class_weights(data_yaml_path: str, mode: str = "inverse_log", nc: int = 14) -> list[float] | None:
    """扫描训练集标签，按统计频率计算每个类别的损失权重"""
    try:
        root = yaml.safe_load(Path(data_yaml_path).read_text(encoding="utf-8")) or {}
    except Exception:
        return None
    base = Path(root.get("path", "")) if root.get("path") else Path(data_yaml_path).parent
    train_image_dir = root.get("train")
    if not train_image_dir or not base.exists():
        return None
    train_path = Path(train_image_dir)
    train_label_dir = base / "labels" / train_path.name
    if not train_label_dir.exists():
        return None
    class_counts = [0.0] * nc
    label_files = sorted(train_label_dir.glob("*.txt"))
    for lf in label_files:
        try:
            for line in lf.read_text().strip().splitlines():
                cls_id_str = line.strip().split()[0] if line.strip().split() else None
                if cls_id_str is not None:
                    cid = int(cls_id_str)
                    if 0 <= cid < nc:
                        class_counts[cid] += 1
        except Exception:
            continue
    min_count = max(min(c for c in class_counts if c > 0), 1.0)
    max_count = max(max(class_counts), min_count + 1.0)
    if mode in {"effective_num", "cbl"}:
        beta = float(os.environ.get("BIYESHEJI_CBL_BETA", "0.9999"))
        weights = [(1.0 - beta) / max(1.0 - beta ** (c + 1.0), 1e-6) for c in class_counts]
    elif mode in {"inverse", "inverse_freq"}:
        weights = [min_count / max(c, 1.0) for c in class_counts]
    elif mode in {"inverse_sqrt", "sqrt"}:
        weights = [(min_count / max(c, 1.0)) ** 0.5 for c in class_counts]
    elif mode in {"inverse_log", "log"}:
        weights = [1.0 / max(1.0 + (c / max_count) * 4.0, 1.0) for c in class_counts]
    elif mode in {"balanced", "cui"}:
        cmax = max(max_count, 1.0)
        weights = [cmax / max(c, 1.0) for c in class_counts]
    else:
        return None
    w_mean = max(sum(weights) / max(len(weights), 1), 1e-6)
    weights = [w / w_mean for w in weights]
    return [float(round(w, 4)) for w in weights]


def _read_dataset_meta(data_yaml: str) -> dict[str, Any]:
    data_yaml_path = Path(data_yaml)
    with data_yaml_path.open("r", encoding="utf-8") as file:
        data_cfg = yaml.safe_load(file) or {}
    return {
        "data_yaml": str(data_yaml_path),
        "path": str(data_cfg.get("path", data_yaml_path.parent)),
        "train": data_cfg.get("train"),
        "val": data_cfg.get("val"),
        "test": data_cfg.get("test"),
        "nc": data_cfg.get("nc"),
        "names": data_cfg.get("names"),
        "roi_crop": data_cfg.get("roi_crop", False),
        "roi_crop_prob": data_cfg.get("roi_crop_prob", 0.0),
        "roi_crop_margin": data_cfg.get("roi_crop_margin", 0.08),
        "roi_min_area_ratio": data_cfg.get("roi_min_area_ratio", 0.35),
        "patch_crop": data_cfg.get("patch_crop", False),
        "patch_crop_prob": data_cfg.get("patch_crop_prob", 0.0),
        "patch_crop_min_scale": data_cfg.get("patch_crop_min_scale", 0.38),
        "patch_crop_max_scale": data_cfg.get("patch_crop_max_scale", 0.68),
        "patch_crop_jitter": data_cfg.get("patch_crop_jitter", 0.08),
        "patch_crop_focus_small": data_cfg.get("patch_crop_focus_small", True),
    }


def _load_training_args_yaml(args_yaml_path: str | Path) -> dict[str, Any]:
    yaml_path = Path(args_yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"未找到训练参数 yaml: {yaml_path}")
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"训练参数 yaml 必须是字典结构: {yaml_path}")
    loaded = _normalize_yaml_payload_keys(payload)
    save_dir = loaded.pop("save_dir", None)
    if save_dir:
        save_dir_path = Path(str(save_dir))
        loaded["project"] = str(save_dir_path.parent)
        loaded["name"] = save_dir_path.name
    if not isinstance(loaded.get("profile"), str) or not str(loaded.get("profile", "")).strip():
        loaded.pop("profile", None)
    loaded["config_yaml"] = str(yaml_path)
    return loaded


def _normalize_prepared_config(prepared: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(prepared)
    expected_last = Path(str(normalized["project"])) / str(normalized["name"]) / "weights" / "last.pt"
    model_value = normalized.get("model")
    resume_checkpoint = normalized.get("resume_checkpoint")
    if normalized.get("resume") and not resume_checkpoint and model_value:
        model_path = Path(str(model_value))
        if model_path.name.lower() in {"best.pt", "last.pt"} and model_path != expected_last:
            if not expected_last.exists():
                normalized["resume"] = False
                print(
                    json.dumps(
                        {
                            "stage": "normalize_resume_mode",
                            "reason": "external_weight_without_current_last",
                            "name": normalized["name"],
                            "yaml_model": str(model_path),
                            "expected_resume_last": str(expected_last),
                            "effective_resume": False,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            else:
                print(
                    json.dumps(
                        {
                            "stage": "normalize_resume_mode",
                            "reason": "external_weight_but_current_last_exists",
                            "name": normalized["name"],
                            "yaml_model": str(model_path),
                            "expected_resume_last": str(expected_last),
                            "effective_resume": True,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    return normalized


def _load_external_profiles(profile_dir: Path = EXTERNAL_PROFILE_DIR) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    if not profile_dir.exists():
        return profiles
    yaml_files = sorted(profile_dir.glob("*.yaml")) + sorted(profile_dir.glob("*.yml"))
    for yaml_file in yaml_files:
        with yaml_file.open("r", encoding="utf-8") as file:
            payload = yaml.safe_load(file) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"外部 profile 文件必须是字典结构: {yaml_file}")
        if payload and all(isinstance(key, str) and isinstance(value, dict) for key, value in payload.items()):
            for profile_name, profile_values in payload.items():
                profiles[str(profile_name)] = dict(profile_values)
            continue
        profiles[yaml_file.stem] = dict(payload)
    return profiles


def _profile_overrides() -> dict[str, dict[str, Any]]:
    profiles = {
        "legacy_default": {},
        "medical_strong_baseline": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "imgsz": 896,
            "batch": 8,
            "epochs": 60,
            "patience": 20,
            "plots": False,
            "save_json": False,
            "lr0": 1.0e-04,
            "lrf": 0.08,
            "weight_decay": 0.001,
            "warmup_epochs": 1.5,
            "box": 6.8,
            "cls": 1.2,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.12,
            "mosaic": 0.2,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.03,
            "close_mosaic": 12,
        },
        "medical_strong_baseline_v2": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
            "imgsz": 1024,
            "batch": 7,
            "epochs": 72,
            "patience": 20,
            "plots": False,
            "save_json": False,
            "lr0": 5.0e-04,
            "lrf": 0.12,
            "weight_decay": 0.001,
            "warmup_epochs": 2.0,
            "box": 6.8,
            "cls": 1.15,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.12,
            "mosaic": 0.15,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.03,
            "close_mosaic": 10,
        },
        "medical_v1_best_refine": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
            "imgsz": 1024,
            "batch": 7,
            "epochs": 24,
            "patience": 20,
            "plots": False,
            "save_json": False,
            "lr0": 1.5e-04,
            "lrf": 0.2,
            "weight_decay": 0.001,
            "warmup_epochs": 1.0,
            "box": 6.8,
            "cls": 1.05,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.05,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.02,
            "close_mosaic": 3,
        },
        "medical_full_data_refine": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
            "imgsz": 1024,
            "batch": 6,
            "epochs": 24,
            "patience": 20,
            "plots": False,
            "save_json": False,
            "lr0": 6.0e-05,
            "lrf": 0.06,
            "weight_decay": 0.001,
            "warmup_epochs": 1.0,
            "box": 6.8,
            "cls": 1.2,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.1,
            "mosaic": 0.1,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.02,
            "close_mosaic": 6,
        },
        "medical_speed_baseline": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "imgsz": 768,
            "batch": 10,
            "epochs": 48,
            "patience": 20,
            "plots": False,
            "save_json": False,
            "lr0": 1.2e-04,
            "lrf": 0.1,
            "weight_decay": 0.0008,
            "warmup_epochs": 1.0,
            "box": 6.4,
            "cls": 1.15,
            "dfl": 1.9,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.1,
            "mosaic": 0.15,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.02,
            "close_mosaic": 10,
        },
    }
    profiles.update(_load_external_profiles())
    return profiles


def _apply_profile_overrides(prepared: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    profiles = _profile_overrides()
    profile = str(prepared.get("profile", "legacy_default"))
    if profile not in profiles:
        raise ValueError(f"未知 profile: {profile}，可选值: {sorted(profiles)}")
    merged = dict(prepared)
    merged.update(profiles[profile])
    if overrides:
        merged.update(overrides)
    return merged


def _coerce_cache_value(value: Any) -> bool | str:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"", "0", "false", "none", "null", "off", "no"}:
        return False
    if text in {"1", "true", "on", "yes"}:
        return True
    return str(value)


def _coerce_multi_scale_value(value: Any) -> float:
    """Preserve numeric multi-scale range instead of collapsing positive values to True."""
    return _numeric_multi_scale_value(value)


def _run_post_training_evaluations(best_path: Path, prepared: dict[str, Any]) -> dict[str, Any]:
    if not prepared["final_eval"]:
        return {}
    evaluation_summary: dict[str, Any] = {}
    model = YOLO(str(best_path))
    eval_imgsz = int(prepared.get("eval_imgsz") or prepared["imgsz"])
    eval_batch = int(prepared.get("eval_batch") or prepared["batch"])
    eval_workers = prepared.get("eval_workers")
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    for split in prepared["final_eval_splits"]:
        results = model.val(
            data=str(prepared["data"]),
            split=str(split),
            imgsz=eval_imgsz,
            batch=eval_batch,
            device=str(prepared["device"]),
            workers=int(eval_workers if eval_workers is not None else prepared["workers"]),
            conf=float(prepared["eval_conf"]),
            iou=float(prepared["eval_iou"]),
            augment=bool(prepared.get("eval_tta", False)),
            save_json=True,
            plots=False,
            rect=True,
            verbose=True,
        )
        evaluation_summary[str(split)] = {
            "metric": _extract_metric(results),
            "results_dict": dict(getattr(results, "results_dict", {}) or {}),
        }
    return evaluation_summary


def _default_train_config() -> dict[str, Any]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return {
        "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
        "model": r"E:\biyesheji\runs\detect\train_v1_gp_opt_20260329_111056_final_continue52\weights\best.pt",
        "fallback_model": r"E:\biyesheji\models\yolo26\yolo26l.pt",
        "project": r"E:\biyesheji\runs\detect",
        "name": f"train_v1_from_scratch_currentparams_{timestamp}",
        "profile": "legacy_default",
        "iteration_label": "baseline",
        "parent_run_name": None,
        "parent_checkpoint": None,
        "device": "0",
        "workers": 8,
        "imgsz": 1024,
        "batch": 7,
        "eval_batch": None,
        "seed": 42,
        "patience": 20,
        "cache": "ram",
        "plots": True,
        "save_period": 1,
        "save_frames": False,
        "save_txt": False,
        "save_conf": False,
        "save_crop": False,
        "epochs": 36,
        "fraction": 1.0,
        "optimizer": "AdamW",
        "cos_lr": True,
        "close_mosaic": 8,
        "freeze": None,
        "amp": True,
        "multi_scale": 0.0,
        "prefetch_factor": 4,
        "pin_memory": True,
        "persistent_workers": True,
        "ram_cache_max_workers": 1,
        "eval_workers": None,
        "gpu_memory_fraction": None,
        "cuda_alloc_conf": None,
        "save_json": True,
        "exist_ok": True,
        "deterministic": True,
        "lr0": 7.5e-05,
        "lrf": 0.12,
        "momentum": 0.937,
        "weight_decay": 0.0015,
        "warmup_epochs": 0.5,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "progressive_unfreeze_epoch": None,
        "progressive_unfreeze_freeze": 0,
        "smart_early_stop": True,
        "smart_early_stop_min_epochs": 8,
        "smart_early_stop_overfit_patience": 6,
        "smart_early_stop_metric_delta": 0.0015,
        "smart_early_stop_val_delta": 0.01,
        "smart_early_stop_gap_ratio": 1.22,
        "smart_early_stop_plateau_window": 5,
        "smart_early_stop_plateau_spread": 0.001,
        "smart_early_stop_post_unfreeze_grace": 3,
        "smart_early_stop_degrade_patience": 4,
        "smart_early_stop_metric_drop": 0.0018,
        "smart_early_stop_min_gain_after_unfreeze": 0.001,
        "smart_early_stop_precision_delta": 0.005,
        "smart_early_stop_recall_delta": 0.005,
        "smart_early_stop_hard_patience": 0,
        "smart_early_stop_plateau_patience": 0,
        "smart_early_stop_loss_patience": 4,
        "smart_early_stop_val_box_delta": 0.0012,
        "smart_early_stop_val_cls_delta": 0.00002,
        "smart_early_stop_val_dfl_delta": 0.0015,
        "smart_early_stop_aux_cls_delta": 0.0008,
        "smart_early_stop_raw_bce_delta": 0.04,
        "smart_early_stop_metric_floor": float("-inf"),
        "smart_early_stop_map50_floor": float("-inf"),
        "smart_early_stop_precision_floor": float("-inf"),
        "smart_early_stop_recall_floor": float("-inf"),
        "smart_early_stop_floor_patience": 3,
        "smart_early_stop_min_acceptable_metric": 0.0,
        "smart_early_stop_catastrophic_epochs": 6,
        "smart_early_stop_map50_delta": 0.0008,
        "smart_early_stop_map50_drop": 0.0015,
        "box": 6.3,
        "cls": 1.05,
        "dfl": 2.15,
        "hsv_h": 0.012,
        "hsv_s": 0.45,
        "hsv_v": 0.12,
        "degrees": 0.2,
        "translate": 0.02,
        "scale": 0.18,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "mosaic": 0.35,
        "mixup": 0.04,
        "cutmix": 0.0,
        "copy_paste": 0.02,
        "fliplr": 0.08,
        "erasing": 0.0,
        "auto_augment": "randaugment",
        "to_gray_prob": 0.01,
        "clahe_prob": 0.01,
        "brightness_contrast_prob": 0.0,
        "gamma_prob": 0.0,
        "gauss_noise_prob": 0.0,
        "image_compression_prob": 0.0,
        "focal_gamma": 0.0,
        "focal_alpha": 0.25,
        "cls_loss_mode": "auto",
        "cls_pos_weight": 1.0,
        "cls_neg_weight": 1.0,
        "cls_quality_min_score": 0.0,
        "cls_quality_gamma": 2.0,
        "cls_per_class_weights": "",
        "cls_per_class_weights_mode": "",
        "cls_loss_display_scale": 1.0,
        "roi_crop": False,
        "roi_crop_prob": 0.0,
        "roi_crop_margin": 0.08,
        "roi_min_area_ratio": 0.35,
        "patch_crop": False,
        "patch_crop_prob": 0.0,
        "patch_crop_min_scale": 0.38,
        "patch_crop_max_scale": 0.68,
        "patch_crop_jitter": 0.08,
        "patch_crop_focus_small": True,
        "ciou_top_weight": 1.0,
        "ciou_bottom_weight": 1.0,
        "ciou_left_weight": 1.0,
        "ciou_right_weight": 1.0,
        "dice_loss_gain": 0.0,
        "thin_box_enabled": False,
        "thin_box_threshold": 5.0,
        "thin_box_boost": 2.0,
        "enable_dcnv2": False,
        "model_cfg": None,
        "pretrained_weights": None,
        "init_from_scratch": False,
        "sam_rho": 0.0,
        "sam_adaptive": False,
        "multitask_cls": False,
        "multitask_cls_gain": 0.35,
        "multitask_cls_loss": "focal",
        "multitask_cls_pos_weight": 1.0,
        "multitask_cls_neg_weight": 1.0,
        "multitask_cls_focal_gamma": 1.5,
        "multitask_cls_focal_alpha": 0.25,
        "multitask_cls_mode": "multilabel",
        "multitask_cls_backbone": None,
        "multitask_cls_backbone_path": None,
        "multitask_cls_backbone_trainable": False,
        "multitask_cls_backbone_dropout": 0.10,
        "multitask_cls_refine_det": False,
        "multitask_cls_refine_aux": False,
        "plot_label_mode": "index",
        "single_cls": False,
        "rect": False,
        "val": True,
        "save": True,
        "resume": False,
        "resume_checkpoint": None,
        "final_eval": True,
        "final_eval_splits": ["val", "test"],
        "eval_conf": 0.001,
        "eval_iou": 0.6,
        "eval_imgsz": None,
        "eval_tta": False,
        "advanced_flags": {
            "utf8_console": True,
            "ascii_progress_bar": True,
            "csv_retry_patch": True,
            "automatic_weight_fallback": True,
            "full_manifest_logging": True,
        },
    }


def run_training_experiment(config: dict[str, Any] | None = None) -> dict[str, Any]:
    _configure_console_output()
    _patch_matplotlib_font_manager()
    _patch_ultralytics_cfg_custom_keys()
    _patch_ultralytics_csv_write_retry()
    _patch_ultralytics_resume_optimizer_mismatch()
    _patch_ultralytics_resume_runtime_overrides()
    _patch_ultralytics_args_yaml_resume_flag()
    _patch_ultralytics_training_plot_labels()
    _patch_ultralytics_results_plotter()
    _patch_ultralytics_smart_early_stopping()
    _patch_ultralytics_windows_multi_gpu_data_parallel()
    _patch_ultralytics_eval_dataloader_limits()
    _patch_ultralytics_numeric_multi_scale()
    prepared = _default_train_config()
    yaml_config: dict[str, Any] = {}
    if config and config.get("config_yaml"):
        yaml_config = _load_training_args_yaml(str(config["config_yaml"]))
    if yaml_config and "profile" in yaml_config:
        prepared["profile"] = yaml_config["profile"]
    if config and "profile" in config:
        prepared["profile"] = config["profile"]
    prepared = _apply_profile_overrides(prepared)
    if yaml_config:
        prepared.update(yaml_config)
    if config:
        prepared.update(config)
    prepared = _normalize_prepared_config(prepared)

    _read_memory_text()
    resume_mode = bool(prepared["resume"])
    save_dir = Path(str(prepared["project"])) / str(prepared["name"])
    save_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = _backup_existing_run_artifacts(save_dir, resume_mode=resume_mode)
    if resume_mode and prepared.get("resume_checkpoint"):
        resume_cp = Path(str(prepared["resume_checkpoint"]))
        if resume_cp.exists():
            run_dir = resume_cp.parent.parent
            _apply_resume_args_yaml_override(prepared, run_dir)
            prepared["project"] = str(run_dir.parent)
            prepared["name"] = run_dir.name
            save_dir = run_dir
    dataset_meta = _read_dataset_meta(str(prepared["data"]))
    _configure_runtime_feature_flags(prepared, dataset_meta)
    _patch_ultralytics_sam_optimizer()
    _configure_windows_ddp_environment(prepared.get("device"))
    ultralytics_resume_mode = False
    resume_epoch_offset = 0
    effective_epochs = int(prepared["epochs"])
    if resume_mode:
        discovered = _discover_actual_run_dir(str(prepared["project"]), str(prepared["name"]))
        if discovered is not None and discovered != save_dir:
            print(json.dumps({"stage": "auto_discovered_run_dir", "config_name": prepared["name"], "actual_dir": discovered.name}))
            prepared["name"] = discovered.name
            save_dir = discovered
            _apply_resume_args_yaml_override(prepared, save_dir)
        resume_checkpoint = _resolve_resume_checkpoint(prepared)
        model_path = str(resume_checkpoint)
        checkpoint_is_current_last = (
            resume_checkpoint.name.lower() == "last.pt"
            and resume_checkpoint.parent.parent.name == str(prepared["name"])
        )
        ultralytics_resume_mode = checkpoint_is_current_last
        checkpoint_meta = _inspect_resume_checkpoint(resume_checkpoint)
        results_source, resume_epoch_offset = _restore_resume_results_csv(save_dir, backup_dir=backup_dir)
        _set_runtime_env_var("BIYESHEJI_FORCE_RESULTS_SOURCE", str(results_source) if results_source is not None else None)
        if ultralytics_resume_mode and not checkpoint_meta["resumable"]:
            ultralytics_resume_mode = False
            effective_epochs = int(prepared["epochs"]) - int(resume_epoch_offset)
            if effective_epochs <= 0:
                raise RuntimeError(
                    f"当前 run 已累计到 epoch {resume_epoch_offset}，目标总 epoch={prepared['epochs']}，没有剩余可继续训练的轮次。"
                )
            model_source = "resume_weights_continue"
            print(
                json.dumps(
                    {
                        "stage": "resume_strategy_fallback",
                        "reason": "checkpoint_not_resumable",
                        "checkpoint": str(resume_checkpoint),
                        "checkpoint_epoch": checkpoint_meta.get("epoch"),
                        "has_optimizer": checkpoint_meta.get("has_optimizer"),
                        "resume_results_epoch": resume_epoch_offset,
                        "remaining_epochs": effective_epochs,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        else:
            model_source = "resume_last_checkpoint" if ultralytics_resume_mode else "resume_weights"
    else:
        model_path, model_source = _resolve_model_path(prepared)
        _set_runtime_env_var("BIYESHEJI_FORCE_RESULTS_SOURCE", None)
    _set_runtime_env_var("BIYESHEJI_CSV_EPOCH_OFFSET", resume_epoch_offset if not ultralytics_resume_mode else 0)
    manifest = {
        "mode": "detection_train",
        "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": _hash_config(prepared),
        "model_source": model_source,
        "resolved_model": model_path,
        "python_executable": sys.executable,
        "requested_model": prepared["model"],
        "fallback_model": prepared["fallback_model"],
        "resume": resume_mode,
        "resume_checkpoint": model_path if resume_mode else None,
        "iteration_label": prepared["iteration_label"],
        "parent_run_name": prepared["parent_run_name"],
        "parent_checkpoint": prepared["parent_checkpoint"],
        "profile": prepared["profile"],
        "project": prepared["project"],
        "name": prepared["name"],
        "backup_dir": str(backup_dir) if backup_dir is not None else None,
        "resume_results_epoch": resume_epoch_offset if resume_mode else 0,
        "effective_train_epochs": effective_epochs,
        "dataset": dataset_meta,
        "hyperparameters": {
            key: prepared[key]
            for key in (
                "epochs",
                "fraction",
                "imgsz",
                "batch",
                "eval_batch",
                "workers",
                "eval_workers",
                "patience",
                "cache",
                "optimizer",
                "cos_lr",
                "close_mosaic",
                "freeze",
                "amp",
                "multi_scale",
                "prefetch_factor",
                "pin_memory",
                "persistent_workers",
                "ram_cache_max_workers",
                "gpu_memory_fraction",
                "cuda_alloc_conf",
                "save_period",
                "plot_label_mode",
                "lr0",
                "lrf",
                "momentum",
                "weight_decay",
                "warmup_epochs",
                "warmup_momentum",
                "warmup_bias_lr",
                "progressive_unfreeze_epoch",
                "progressive_unfreeze_freeze",
                "smart_early_stop",
                "smart_early_stop_min_epochs",
                "smart_early_stop_overfit_patience",
                "smart_early_stop_metric_delta",
                "smart_early_stop_val_delta",
                "smart_early_stop_gap_ratio",
                "smart_early_stop_plateau_window",
                "smart_early_stop_plateau_spread",
                "smart_early_stop_post_unfreeze_grace",
                "smart_early_stop_degrade_patience",
                "smart_early_stop_metric_drop",
                "smart_early_stop_min_gain_after_unfreeze",
                "smart_early_stop_precision_delta",
                "smart_early_stop_recall_delta",
                "smart_early_stop_hard_patience",
                "smart_early_stop_plateau_patience",
                "smart_early_stop_loss_patience",
                "smart_early_stop_val_box_delta",
                "smart_early_stop_val_cls_delta",
                "smart_early_stop_val_dfl_delta",
                "smart_early_stop_aux_cls_delta",
                "smart_early_stop_raw_bce_delta",
                "smart_early_stop_metric_floor",
                "smart_early_stop_map50_floor",
                "smart_early_stop_precision_floor",
                "smart_early_stop_recall_floor",
                "smart_early_stop_floor_patience",
                "smart_early_stop_min_acceptable_metric",
                "smart_early_stop_catastrophic_epochs",
                "smart_early_stop_map50_delta",
                "smart_early_stop_map50_drop",
                "smart_early_stop_zero_metric_epochs",
                "smart_early_stop_cls_zero_patience",
                "box",
                "cls",
                "dfl",
                "hsv_h",
                "hsv_s",
                "hsv_v",
                "degrees",
                "translate",
                "scale",
                "shear",
                "perspective",
                "flipud",
                "mosaic",
                "mixup",
                "cutmix",
                "copy_paste",
                "fliplr",
                "erasing",
                "auto_augment",
                "to_gray_prob",
                "clahe_prob",
                "brightness_contrast_prob",
                "gamma_prob",
                "gauss_noise_prob",
                "image_compression_prob",
                "focal_gamma",
                "focal_alpha",
                "cls_loss_mode",
                "cls_pos_weight",
                "cls_neg_weight",
                "cls_quality_min_score",
                "cls_quality_gamma",
                "cls_per_class_weights",
                "cls_per_class_weights_mode",
                "cls_loss_display_scale",
                "roi_crop",
                "roi_crop_prob",
                "roi_crop_margin",
                "roi_min_area_ratio",
                "patch_crop",
                "patch_crop_prob",
                "patch_crop_min_scale",
                "patch_crop_max_scale",
                "patch_crop_jitter",
                "patch_crop_focus_small",
                "ciou_top_weight",
                "ciou_bottom_weight",
                "ciou_left_weight",
                "ciou_right_weight",
                "dice_loss_gain",
                "thin_box_enabled",
                "thin_box_threshold",
                "thin_box_boost",
                "enable_dcnv2",
                "model_cfg",
                "pretrained_weights",
                "init_from_scratch",
                "multitask_cls",
                "multitask_cls_gain",
                "multitask_cls_loss",
                "multitask_cls_pos_weight",
                "multitask_cls_neg_weight",
                "multitask_cls_focal_gamma",
                "multitask_cls_focal_alpha",
                "multitask_cls_mode",
                "multitask_cls_backbone",
                "multitask_cls_backbone_path",
                "multitask_cls_backbone_trainable",
                "multitask_cls_backbone_dropout",
                "multitask_cls_refine_det",
                "multitask_cls_refine_aux",
                "resume",
                "final_eval",
                "final_eval_splits",
                "eval_conf",
                "eval_iou",
                "eval_imgsz",
                "eval_tta",
            )
        },
        "advanced_flags": prepared["advanced_flags"],
    }
    _write_json(save_dir / "experiment_manifest.json", manifest)
    _append_memory_entry(
        prepared=prepared,
        stage="training_started",
        model_source=model_source,
        save_dir=save_dir,
    )
    _git_commit_training_record(
        prepared=prepared,
        save_dir=save_dir,
        stage="started",
    )
    print(json.dumps({"stage": "launch_train", "name": prepared["name"], "model_source": model_source, "model": model_path}, ensure_ascii=False), flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)

    _configure_torch_runtime(prepared)
    scratch_init = bool(prepared.get("model_cfg") and prepared.get("init_from_scratch") and not resume_mode)
    if prepared.get("model_cfg") and not resume_mode:
        model = YOLO(str(prepared["model_cfg"]))
        if scratch_init:
            model_path = str(prepared["model_cfg"])
            model_source = "custom_cfg_from_scratch"
        else:
            bootstrap_weights = str(prepared.get("pretrained_weights") or model_path)
            model.load(bootstrap_weights)
            model_path = bootstrap_weights
            model_source = f"{model_source}_with_custom_cfg"
    else:
        model = YOLO(model_path)
    train_kwargs = {
        "data": str(prepared["data"]),
        "epochs": int(effective_epochs),
        "imgsz": int(prepared["imgsz"]),
        "batch": int(prepared["batch"]),
        "device": str(prepared["device"]),
        "workers": int(prepared["workers"]),
        "project": str(prepared["project"]),
        "name": str(prepared["name"]),
        "optimizer": str(prepared["optimizer"]),
        "cos_lr": bool(prepared["cos_lr"]),
        "patience": int(prepared["patience"]),
        "seed": int(prepared["seed"]),
        "deterministic": bool(prepared["deterministic"]),
        "pretrained": bool((prepared.get("pretrained_weights") or not prepared.get("model_cfg")) and not scratch_init),
        "exist_ok": bool(prepared["exist_ok"]),
        "amp": bool(prepared["amp"]),
        "cache": _coerce_cache_value(prepared["cache"]),
        "close_mosaic": int(prepared["close_mosaic"]),
        "plots": bool(prepared["plots"]),
        "save": bool(prepared["save"]),
        "save_json": bool(prepared["save_json"]),
        "save_period": int(prepared["save_period"]),
        "save_frames": bool(prepared.get("save_frames", False)),
        "save_txt": bool(prepared.get("save_txt", False)),
        "save_conf": bool(prepared.get("save_conf", False)),
        "save_crop": bool(prepared.get("save_crop", False)),
        "val": bool(prepared["val"]),
        "multi_scale": _ultralytics_multi_scale_enabled(prepared["multi_scale"]),
        "fraction": float(prepared["fraction"]),
        "erasing": float(prepared["erasing"]),
        "auto_augment": prepared["auto_augment"],
        "single_cls": bool(prepared["single_cls"]),
        "rect": bool(prepared["rect"]),
        "lr0": float(prepared["lr0"]),
        "lrf": float(prepared["lrf"]),
        "momentum": float(prepared["momentum"]),
        "weight_decay": float(prepared["weight_decay"]),
        "warmup_epochs": float(prepared["warmup_epochs"]),
        "warmup_momentum": float(prepared["warmup_momentum"]),
        "warmup_bias_lr": float(prepared["warmup_bias_lr"]),
        "box": float(prepared["box"]),
        "cls": float(prepared["cls"]),
        "dfl": float(prepared["dfl"]),
        "hsv_h": float(prepared["hsv_h"]),
        "hsv_s": float(prepared["hsv_s"]),
        "hsv_v": float(prepared["hsv_v"]),
        "degrees": float(prepared["degrees"]),
        "translate": float(prepared["translate"]),
        "scale": float(prepared["scale"]),
        "shear": float(prepared["shear"]),
        "perspective": float(prepared["perspective"]),
        "flipud": float(prepared["flipud"]),
        "mosaic": float(prepared["mosaic"]),
        "mixup": float(prepared["mixup"]),
        "cutmix": float(prepared["cutmix"]),
        "copy_paste": float(prepared["copy_paste"]),
        "fliplr": float(prepared["fliplr"]),
    }
    if prepared["freeze"] is not None:
        train_kwargs["freeze"] = int(prepared["freeze"])
    if ultralytics_resume_mode:
        train_kwargs["resume"] = True

    try:
        results = model.train(**train_kwargs)
        save_dir = Path(results.save_dir)
        metric = _extract_metric(results)
        best_path = save_dir / "weights" / "best.pt"
        evaluation_summary = _run_post_training_evaluations(best_path, prepared)
        _write_json(save_dir / "evaluation_summary.json", evaluation_summary)
        result_plot_paths = _try_write_results_all_metrics_plots(save_dir)
        summary = {
            "mode": "detection_train",
            "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": manifest["config_hash"],
            "run_name": prepared["name"],
            "save_dir": str(save_dir),
            "iteration_label": prepared["iteration_label"],
            "parent_run_name": prepared["parent_run_name"],
            "parent_checkpoint": prepared["parent_checkpoint"],
            "profile": prepared["profile"],
            "model_source": model_source,
            "resolved_model": model_path,
            "data": prepared["data"],
            "metric": metric,
            "evaluation_summary": evaluation_summary,
            "best_path": str(best_path),
            "last_path": str(save_dir / "weights" / "last.pt"),
            "result_plot_paths": result_plot_paths,
        }
        _write_json(save_dir / "experiment_summary.json", summary)
        _append_memory_entry(
            prepared=prepared,
            stage="training_completed",
            model_source=model_source,
            save_dir=save_dir,
            summary=summary,
        )
        _git_commit_training_record(
            prepared=prepared,
            save_dir=save_dir,
            stage="completed",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    except KeyboardInterrupt:
        best_path = save_dir / "weights" / "best.pt"
        last_path = save_dir / "weights" / "last.pt"
        best_row = _read_results_best_row(save_dir / "results.csv")
        best_epoch: int | None = None
        best_metric: float | None = None
        if best_row:
            epoch_text = best_row.get("epoch")
            metric_text = best_row.get("metrics/mAP50-95(B)")
            try:
                best_epoch = int(float(epoch_text)) if epoch_text is not None and str(epoch_text).strip() else None
            except Exception:
                best_epoch = None
            try:
                best_metric = float(metric_text) if metric_text is not None and str(metric_text).strip() else None
            except Exception:
                best_metric = None
        result_plot_paths = _try_write_results_all_metrics_plots(save_dir)
        interrupted_summary = {
            "mode": "detection_train",
            "interrupted_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": manifest["config_hash"],
            "run_name": prepared["name"],
            "save_dir": str(save_dir),
            "iteration_label": prepared["iteration_label"],
            "parent_run_name": prepared["parent_run_name"],
            "parent_checkpoint": prepared["parent_checkpoint"],
            "profile": prepared["profile"],
            "model_source": model_source,
            "resolved_model": model_path,
            "data": prepared["data"],
            "metric": best_metric,
            "best_epoch": best_epoch,
            "best_results_row": best_row,
            "best_path": str(best_path) if best_path.exists() else None,
            "last_path": str(last_path) if last_path.exists() else None,
            "result_plot_paths": result_plot_paths,
        }
        _write_json(save_dir / "experiment_summary.json", interrupted_summary)
        _append_memory_entry(
            prepared=prepared,
            stage="training_interrupted",
            model_source=model_source,
            save_dir=save_dir,
            summary=interrupted_summary,
        )
        _git_commit_training_record(
            prepared=prepared,
            save_dir=save_dir,
            stage="interrupted",
        )
        print(json.dumps(interrupted_summary, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit(130)
    except Exception as exc:
        failure_summary = {
            "mode": "detection_train",
            "failed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": manifest["config_hash"],
            "run_name": prepared["name"],
            "save_dir": str(save_dir),
            "iteration_label": prepared["iteration_label"],
            "parent_run_name": prepared["parent_run_name"],
            "parent_checkpoint": prepared["parent_checkpoint"],
            "model_source": model_source,
            "resolved_model": model_path,
            "data": prepared["data"],
            "error": str(exc),
        }
        _write_json(save_dir / "experiment_summary.json", failure_summary)
        _append_memory_entry(
            prepared=prepared,
            stage="training_failed",
            model_source=model_source,
            save_dir=save_dir,
            error=str(exc),
        )
        _git_commit_training_record(
            prepared=prepared,
            save_dir=save_dir,
            stage="failed",
        )
        raise


def main() -> None:
    _bind_multiprocessing_to_current_python()
    defaults = _default_train_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "--config-yaml", dest="config_yaml", default=None)
    parser.add_argument("--profile", default=defaults["profile"])
    parser.add_argument("--resume", nargs="?", const=True, default=defaults["resume"])
    parser.add_argument("--resume-checkpoint", dest="resume_checkpoint", default=defaults["resume_checkpoint"])
    parser.add_argument("--enable-dcnv2", dest="enable_dcnv2", action="store_true", default=defaults["enable_dcnv2"])
    parser.add_argument("--init-from-scratch", dest="init_from_scratch", action="store_true", default=defaults["init_from_scratch"])
    parser.add_argument("--no-init-from-scratch", dest="init_from_scratch", action="store_false")
    parser.add_argument("--data", default=defaults["data"])
    parser.add_argument("--model", default=defaults["model"])
    parser.add_argument("--fallback-model", dest="fallback_model", default=defaults["fallback_model"])
    parser.add_argument("--model-cfg", dest="model_cfg", default=defaults["model_cfg"])
    parser.add_argument("--pretrained-weights", dest="pretrained_weights", default=defaults["pretrained_weights"])
    parser.add_argument("--project", default=defaults["project"])
    parser.add_argument("--name", default=defaults["name"])
    parser.add_argument("--iteration-label", dest="iteration_label", default=defaults["iteration_label"])
    parser.add_argument("--parent-run-name", dest="parent_run_name", default=defaults["parent_run_name"])
    parser.add_argument("--parent-checkpoint", dest="parent_checkpoint", default=defaults["parent_checkpoint"])
    parser.add_argument("--device", default=defaults["device"])
    parser.add_argument("--workers", type=int, default=defaults["workers"])
    parser.add_argument("--imgsz", type=int, default=defaults["imgsz"])
    parser.add_argument("--eval-imgsz", dest="eval_imgsz", type=int, default=defaults["eval_imgsz"])
    parser.add_argument("--batch", type=int, default=defaults["batch"])
    parser.add_argument("--eval-batch", dest="eval_batch", type=int, default=defaults["eval_batch"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--patience", type=int, default=defaults["patience"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--save-period", dest="save_period", type=int, default=defaults["save_period"])
    parser.add_argument("--plot-label-mode", dest="plot_label_mode", default=defaults["plot_label_mode"])
    parser.add_argument("--save-frames", dest="save_frames", action="store_true", default=defaults["save_frames"])
    parser.add_argument("--no-save-frames", dest="save_frames", action="store_false")
    parser.add_argument("--save-txt", dest="save_txt", action="store_true", default=defaults["save_txt"])
    parser.add_argument("--no-save-txt", dest="save_txt", action="store_false")
    parser.add_argument("--save-conf", dest="save_conf", action="store_true", default=defaults["save_conf"])
    parser.add_argument("--no-save-conf", dest="save_conf", action="store_false")
    parser.add_argument("--save-crop", dest="save_crop", action="store_true", default=defaults["save_crop"])
    parser.add_argument("--no-save-crop", dest="save_crop", action="store_false")
    parser.add_argument("--freeze", type=int, default=defaults["freeze"])
    parser.add_argument("--close-mosaic", dest="close_mosaic", type=int, default=defaults["close_mosaic"])
    parser.add_argument("--cache", default=defaults["cache"])
    parser.add_argument("--deterministic", dest="deterministic", action="store_true", default=defaults["deterministic"])
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.add_argument("--amp", dest="amp", action="store_true", default=defaults["amp"])
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--multi-scale", dest="multi_scale", type=float, default=defaults["multi_scale"])
    parser.add_argument("--prefetch-factor", dest="prefetch_factor", type=int, default=defaults["prefetch_factor"])
    parser.add_argument("--pin-memory", dest="pin_memory", action="store_true", default=defaults["pin_memory"])
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.add_argument(
        "--persistent-workers", dest="persistent_workers", action="store_true", default=defaults["persistent_workers"]
    )
    parser.add_argument("--no-persistent-workers", dest="persistent_workers", action="store_false")
    parser.add_argument(
        "--ram-cache-max-workers", dest="ram_cache_max_workers", type=int, default=defaults["ram_cache_max_workers"]
    )
    parser.add_argument("--eval-workers", dest="eval_workers", type=int, default=defaults["eval_workers"])
    parser.add_argument(
        "--gpu-memory-fraction", dest="gpu_memory_fraction", type=float, default=defaults["gpu_memory_fraction"]
    )
    parser.add_argument("--cuda-alloc-conf", dest="cuda_alloc_conf", default=defaults["cuda_alloc_conf"])
    parser.add_argument("--fraction", type=float, default=defaults["fraction"])
    parser.add_argument("--lr0", type=float, default=defaults["lr0"])
    parser.add_argument("--lrf", type=float, default=defaults["lrf"])
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=defaults["weight_decay"])
    parser.add_argument("--warmup-epochs", dest="warmup_epochs", type=float, default=defaults["warmup_epochs"])
    parser.add_argument(
        "--progressive-unfreeze-epoch",
        dest="progressive_unfreeze_epoch",
        type=int,
        default=defaults["progressive_unfreeze_epoch"],
    )
    parser.add_argument(
        "--progressive-unfreeze-freeze",
        dest="progressive_unfreeze_freeze",
        type=int,
        default=defaults["progressive_unfreeze_freeze"],
    )
    parser.add_argument("--smart-early-stop", dest="smart_early_stop", action="store_true", default=defaults["smart_early_stop"])
    parser.add_argument("--no-smart-early-stop", dest="smart_early_stop", action="store_false")
    parser.add_argument(
        "--smart-early-stop-min-epochs",
        dest="smart_early_stop_min_epochs",
        type=int,
        default=defaults["smart_early_stop_min_epochs"],
    )
    parser.add_argument(
        "--smart-early-stop-overfit-patience",
        dest="smart_early_stop_overfit_patience",
        type=int,
        default=defaults["smart_early_stop_overfit_patience"],
    )
    parser.add_argument(
        "--smart-early-stop-metric-delta",
        dest="smart_early_stop_metric_delta",
        type=float,
        default=defaults["smart_early_stop_metric_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-val-delta",
        dest="smart_early_stop_val_delta",
        type=float,
        default=defaults["smart_early_stop_val_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-gap-ratio",
        dest="smart_early_stop_gap_ratio",
        type=float,
        default=defaults["smart_early_stop_gap_ratio"],
    )
    parser.add_argument(
        "--smart-early-stop-plateau-window",
        dest="smart_early_stop_plateau_window",
        type=int,
        default=defaults["smart_early_stop_plateau_window"],
    )
    parser.add_argument(
        "--smart-early-stop-plateau-spread",
        dest="smart_early_stop_plateau_spread",
        type=float,
        default=defaults["smart_early_stop_plateau_spread"],
    )
    parser.add_argument(
        "--smart-early-stop-post-unfreeze-grace",
        dest="smart_early_stop_post_unfreeze_grace",
        type=int,
        default=defaults["smart_early_stop_post_unfreeze_grace"],
    )
    parser.add_argument(
        "--smart-early-stop-degrade-patience",
        dest="smart_early_stop_degrade_patience",
        type=int,
        default=defaults["smart_early_stop_degrade_patience"],
    )
    parser.add_argument(
        "--smart-early-stop-metric-drop",
        dest="smart_early_stop_metric_drop",
        type=float,
        default=defaults["smart_early_stop_metric_drop"],
    )
    parser.add_argument(
        "--smart-early-stop-min-gain-after-unfreeze",
        dest="smart_early_stop_min_gain_after_unfreeze",
        type=float,
        default=defaults["smart_early_stop_min_gain_after_unfreeze"],
    )
    parser.add_argument(
        "--smart-early-stop-precision-delta",
        dest="smart_early_stop_precision_delta",
        type=float,
        default=defaults["smart_early_stop_precision_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-recall-delta",
        dest="smart_early_stop_recall_delta",
        type=float,
        default=defaults["smart_early_stop_recall_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-hard-patience",
        dest="smart_early_stop_hard_patience",
        type=int,
        default=defaults["smart_early_stop_hard_patience"],
    )
    parser.add_argument(
        "--smart-early-stop-plateau-patience",
        dest="smart_early_stop_plateau_patience",
        type=int,
        default=defaults["smart_early_stop_plateau_patience"],
    )
    parser.add_argument(
        "--smart-early-stop-loss-patience",
        dest="smart_early_stop_loss_patience",
        type=int,
        default=defaults["smart_early_stop_loss_patience"],
    )
    parser.add_argument(
        "--smart-early-stop-val-box-delta",
        dest="smart_early_stop_val_box_delta",
        type=float,
        default=defaults["smart_early_stop_val_box_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-val-cls-delta",
        dest="smart_early_stop_val_cls_delta",
        type=float,
        default=defaults["smart_early_stop_val_cls_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-val-dfl-delta",
        dest="smart_early_stop_val_dfl_delta",
        type=float,
        default=defaults["smart_early_stop_val_dfl_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-aux-cls-delta",
        dest="smart_early_stop_aux_cls_delta",
        type=float,
        default=defaults["smart_early_stop_aux_cls_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-raw-bce-delta",
        dest="smart_early_stop_raw_bce_delta",
        type=float,
        default=defaults["smart_early_stop_raw_bce_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-metric-floor",
        dest="smart_early_stop_metric_floor",
        type=float,
        default=defaults["smart_early_stop_metric_floor"],
    )
    parser.add_argument(
        "--smart-early-stop-map50-floor",
        dest="smart_early_stop_map50_floor",
        type=float,
        default=defaults["smart_early_stop_map50_floor"],
    )
    parser.add_argument(
        "--smart-early-stop-precision-floor",
        dest="smart_early_stop_precision_floor",
        type=float,
        default=defaults["smart_early_stop_precision_floor"],
    )
    parser.add_argument(
        "--smart-early-stop-recall-floor",
        dest="smart_early_stop_recall_floor",
        type=float,
        default=defaults["smart_early_stop_recall_floor"],
    )
    parser.add_argument(
        "--smart-early-stop-min-acceptable-metric",
        dest="smart_early_stop_min_acceptable_metric",
        type=float,
        default=defaults["smart_early_stop_min_acceptable_metric"],
    )
    parser.add_argument(
        "--smart-early-stop-catastrophic-epochs",
        dest="smart_early_stop_catastrophic_epochs",
        type=int,
        default=defaults["smart_early_stop_catastrophic_epochs"],
    )
    parser.add_argument(
        "--smart-early-stop-floor-patience",
        dest="smart_early_stop_floor_patience",
        type=int,
        default=defaults["smart_early_stop_floor_patience"],
    )
    parser.add_argument(
        "--smart-early-stop-map50-delta",
        dest="smart_early_stop_map50_delta",
        type=float,
        default=defaults["smart_early_stop_map50_delta"],
    )
    parser.add_argument(
        "--smart-early-stop-map50-drop",
        dest="smart_early_stop_map50_drop",
        type=float,
        default=defaults["smart_early_stop_map50_drop"],
    )
    parser.add_argument("--box", type=float, default=defaults["box"])
    parser.add_argument("--cls", type=float, default=defaults["cls"])
    parser.add_argument("--dfl", type=float, default=defaults["dfl"])
    parser.add_argument("--cls-loss-mode", dest="cls_loss_mode", default=defaults["cls_loss_mode"])
    parser.add_argument("--cls-pos-weight", dest="cls_pos_weight", type=float, default=defaults["cls_pos_weight"])
    parser.add_argument("--cls-neg-weight", dest="cls_neg_weight", type=float, default=defaults["cls_neg_weight"])
    parser.add_argument(
        "--cls-quality-min-score",
        dest="cls_quality_min_score",
        type=float,
        default=defaults["cls_quality_min_score"],
    )
    parser.add_argument(
        "--cls-quality-gamma",
        dest="cls_quality_gamma",
        type=float,
        default=defaults["cls_quality_gamma"],
    )
    parser.add_argument(
        "--cls-per-class-weights",
        dest="cls_per_class_weights",
        type=str,
        default=defaults["cls_per_class_weights"],
        help="手动指定按类加权(逗号分隔14个浮点数)，默认空字符串表示自动计算",
    )
    parser.add_argument(
        "--cls-per-class-weights-mode",
        dest="cls_per_class_weights_mode",
        type=str,
        default=defaults["cls_per_class_weights_mode"],
        choices=["", "inverse", "inverse_sqrt", "inverse_log", "balanced", "effective_num"],
        help="自动按类加权模式: inverse/inverse_sqrt/inverse_log/balanced/effective_num",
    )
    parser.add_argument(
        "--cls-loss-display-scale",
        dest="cls_loss_display_scale",
        type=float,
        default=defaults["cls_loss_display_scale"],
    )
    parser.add_argument("--multitask-cls", dest="multitask_cls", action="store_true", default=defaults["multitask_cls"])
    parser.add_argument("--no-multitask-cls", dest="multitask_cls", action="store_false")
    parser.add_argument("--multitask-cls-gain", dest="multitask_cls_gain", type=float, default=defaults["multitask_cls_gain"])
    parser.add_argument("--multitask-cls-loss", dest="multitask_cls_loss", default=defaults["multitask_cls_loss"])
    parser.add_argument(
        "--multitask-cls-pos-weight",
        dest="multitask_cls_pos_weight",
        type=float,
        default=defaults["multitask_cls_pos_weight"],
    )
    parser.add_argument(
        "--multitask-cls-neg-weight",
        dest="multitask_cls_neg_weight",
        type=float,
        default=defaults["multitask_cls_neg_weight"],
    )
    parser.add_argument(
        "--multitask-cls-focal-gamma",
        dest="multitask_cls_focal_gamma",
        type=float,
        default=defaults["multitask_cls_focal_gamma"],
    )
    parser.add_argument(
        "--multitask-cls-focal-alpha",
        dest="multitask_cls_focal_alpha",
        type=float,
        default=defaults["multitask_cls_focal_alpha"],
    )
    parser.add_argument("--multitask-cls-mode", dest="multitask_cls_mode", default=defaults["multitask_cls_mode"])
    parser.add_argument(
        "--multitask-cls-backbone", dest="multitask_cls_backbone", default=defaults["multitask_cls_backbone"]
    )
    parser.add_argument(
        "--multitask-cls-backbone-path",
        dest="multitask_cls_backbone_path",
        default=defaults["multitask_cls_backbone_path"],
    )
    parser.add_argument(
        "--multitask-cls-backbone-trainable",
        dest="multitask_cls_backbone_trainable",
        action="store_true",
        default=defaults["multitask_cls_backbone_trainable"],
    )
    parser.add_argument("--no-multitask-cls-backbone-trainable", dest="multitask_cls_backbone_trainable", action="store_false")
    parser.add_argument(
        "--multitask-cls-backbone-dropout",
        dest="multitask_cls_backbone_dropout",
        type=float,
        default=defaults["multitask_cls_backbone_dropout"],
    )
    parser.add_argument(
        "--multitask-cls-refine-det",
        dest="multitask_cls_refine_det",
        action="store_true",
        default=defaults["multitask_cls_refine_det"],
    )
    parser.add_argument("--no-multitask-cls-refine-det", dest="multitask_cls_refine_det", action="store_false")
    parser.add_argument(
        "--multitask-cls-refine-aux",
        dest="multitask_cls_refine_aux",
        action="store_true",
        default=defaults["multitask_cls_refine_aux"],
    )
    parser.add_argument("--no-multitask-cls-refine-aux", dest="multitask_cls_refine_aux", action="store_false")
    parser.add_argument("--hsv-h", dest="hsv_h", type=float, default=defaults["hsv_h"])
    parser.add_argument("--hsv-s", dest="hsv_s", type=float, default=defaults["hsv_s"])
    parser.add_argument("--hsv-v", dest="hsv_v", type=float, default=defaults["hsv_v"])
    parser.add_argument("--degrees", type=float, default=defaults["degrees"])
    parser.add_argument("--translate", type=float, default=defaults["translate"])
    parser.add_argument("--scale", type=float, default=defaults["scale"])
    parser.add_argument("--shear", type=float, default=defaults["shear"])
    parser.add_argument("--perspective", type=float, default=defaults["perspective"])
    parser.add_argument("--flipud", type=float, default=defaults["flipud"])
    parser.add_argument("--mosaic", type=float, default=defaults["mosaic"])
    parser.add_argument("--mixup", type=float, default=defaults["mixup"])
    parser.add_argument("--cutmix", type=float, default=defaults["cutmix"])
    parser.add_argument("--copy-paste", dest="copy_paste", type=float, default=defaults["copy_paste"])
    parser.add_argument("--fliplr", type=float, default=defaults["fliplr"])
    parser.add_argument("--erasing", type=float, default=defaults["erasing"])
    parser.add_argument("--auto-augment", dest="auto_augment", default=defaults["auto_augment"])
    parser.add_argument("--patch-crop", dest="patch_crop", action="store_true", default=defaults["patch_crop"])
    parser.add_argument("--no-patch-crop", dest="patch_crop", action="store_false")
    parser.add_argument("--patch-crop-prob", dest="patch_crop_prob", type=float, default=defaults["patch_crop_prob"])
    parser.add_argument(
        "--patch-crop-min-scale", dest="patch_crop_min_scale", type=float, default=defaults["patch_crop_min_scale"]
    )
    parser.add_argument(
        "--patch-crop-max-scale", dest="patch_crop_max_scale", type=float, default=defaults["patch_crop_max_scale"]
    )
    parser.add_argument("--patch-crop-jitter", dest="patch_crop_jitter", type=float, default=defaults["patch_crop_jitter"])
    parser.add_argument(
        "--dice-loss-gain", dest="dice_loss_gain", type=float, default=defaults["dice_loss_gain"]
    )
    parser.add_argument("--final-eval", dest="final_eval", action="store_true", default=defaults["final_eval"])
    parser.add_argument("--no-final-eval", dest="final_eval", action="store_false")
    parser.add_argument("--eval-tta", dest="eval_tta", action="store_true", default=defaults["eval_tta"])
    parser.add_argument("--no-eval-tta", dest="eval_tta", action="store_false")
    args = parser.parse_args()
    option_to_dest = {
        option_string: action.dest
        for action in parser._actions
        for option_string in getattr(action, "option_strings", [])
        if option_string.startswith("--")
    }
    explicitly_provided_keys = {
        option_to_dest[token.split("=", 1)[0]]
        for token in sys.argv[1:]
        if token.startswith("--") and token.split("=", 1)[0] in option_to_dest
    }
    raw_args = vars(args)
    resume_value = raw_args.get("resume")
    if isinstance(resume_value, str):
        raw_args["resume_checkpoint"] = resume_value
        raw_args["resume"] = True
    elif raw_args.get("resume_checkpoint"):
        raw_args["resume"] = True
    else:
        raw_args["resume"] = bool(resume_value)
    cli_overrides: dict[str, Any] = {}
    config_yaml_locked = bool(raw_args.get("config_yaml"))
    if config_yaml_locked:
        config_yaml_allowed_override_keys = {"resume", "resume_checkpoint", "project", "name", "device"}
        cli_overrides["config_yaml"] = raw_args["config_yaml"]
        for key in config_yaml_allowed_override_keys:
            if key in explicitly_provided_keys or (
                key in {"resume", "resume_checkpoint"} and raw_args.get(key)
            ):
                cli_overrides[key] = raw_args[key]
        ignored_keys = sorted(
            key for key in explicitly_provided_keys if key not in {"config_yaml", *config_yaml_allowed_override_keys}
        )
        if ignored_keys:
            print(
                json.dumps(
                    {
                        "stage": "cli_overrides_ignored",
                        "reason": "config_yaml_locked",
                        "ignored_keys": ignored_keys,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    for key, value in raw_args.items():
        if key in {"profile", "config_yaml"}:
            continue
        if config_yaml_locked:
            continue
        if key in explicitly_provided_keys or value != defaults[key]:
            cli_overrides[key] = value
    if not config_yaml_locked and ("profile" in explicitly_provided_keys or raw_args["profile"] != defaults["profile"]):
        cli_overrides["profile"] = raw_args["profile"]
    run_training_experiment(cli_overrides)


if __name__ == "__main__":
    main()
