from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from ultralytics import RTDETR

_ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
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
        return self._wrapped.write(clean_text)

    def flush(self) -> None:
        return self._wrapped.flush()

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._wrapped.fileno()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


def _configure_console_output(*, ascii_only: bool) -> None:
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


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"RT-DETR 配置 yaml 必须是字典结构: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_config_yaml(path_value: str | Path) -> dict[str, Any]:
    yaml_path = Path(path_value)
    if not yaml_path.exists():
        raise FileNotFoundError(f"未找到 RT-DETR 配置 yaml: {yaml_path}")
    loaded = _read_yaml(yaml_path)
    loaded["config_yaml"] = str(yaml_path.resolve())
    return loaded


def _resolve_split_source(root: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def _iter_split_images(split_source: Path) -> list[Path]:
    allowed_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".npy"}
    if split_source.is_file():
        images = []
        for raw_line in split_source.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if path.is_file() and path.suffix.lower() in allowed_suffixes:
                images.append(path)
        return images
    return sorted(path for path in split_source.iterdir() if path.is_file() and path.suffix.lower() in allowed_suffixes)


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
        if not target_path.exists():
            try:
                if link_mode == "copy":
                    shutil.copy2(source_path, target_path)
                else:
                    os.link(source_path, target_path)
            except OSError:
                shutil.copy2(source_path, target_path)
        saved_count += 1
    return saved_count


def _write_training_image_records(save_dir: Path, prepared: dict[str, Any]) -> dict[str, Any]:
    data_yaml_path = Path(str(prepared["data"]))
    dataset_payload = _read_yaml(data_yaml_path)
    dataset_root = Path(dataset_payload.get("path", data_yaml_path.parent))
    train_source = _resolve_split_source(dataset_root, str(dataset_payload["train"]))
    val_source = _resolve_split_source(dataset_root, str(dataset_payload["val"]))
    test_source = _resolve_split_source(dataset_root, str(dataset_payload["test"]))
    train_images = _iter_split_images(train_source)
    train_images_txt = save_dir / "source_train_images.txt"
    train_images_txt.write_text(
        "\n".join(str(path) for path in train_images) + ("\n" if train_images else ""),
        encoding="utf-8",
    )
    save_train_images = bool(prepared.get("save_train_images", True))
    train_image_save_mode = str(prepared.get("train_image_save_mode", "hardlink")).strip().lower() or "hardlink"
    if train_image_save_mode not in {"hardlink", "copy"}:
        train_image_save_mode = "hardlink"
    saved_train_images_dir: Path | None = None
    saved_train_images_count = 0
    if save_train_images and train_images:
        saved_train_images_dir = save_dir / "saved_train_images" / "source"
        saved_train_images_count = _materialize_saved_images(
            images=train_images,
            destination_dir=saved_train_images_dir,
            link_mode=train_image_save_mode,
        )
    manifest = {
        "stage": "training_image_records",
        "data_yaml": str(data_yaml_path),
        "train_source": str(train_source),
        "val_source": str(val_source),
        "test_source": str(test_source),
        "train_image_count": len(train_images),
        "train_images_txt": str(train_images_txt),
        "save_train_images": save_train_images,
        "train_image_save_mode": train_image_save_mode,
        "saved_train_images_dir": str(saved_train_images_dir) if saved_train_images_dir else None,
        "saved_train_images_count": saved_train_images_count,
        "class_filter": prepared.get("classes"),
        "class_filter_note": "保留全部训练图；若设置 classes，则只对这些类别保留监督标签。",
    }
    _write_json(save_dir / "training_image_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def _patch_rtdetr_cfg_custom_keys() -> None:
    """Allow custom config keys that ultralytics validator would reject."""
    import importlib
    cfg_module = importlib.import_module("ultralytics.cfg")
    current = getattr(cfg_module, "check_dict_alignment", None)
    if current is None or getattr(current, "_biyesheji_rtdetr_cfg_patch", False):
        return
    _ignored = {
        "profile", "config_yaml", "iteration_label", "parent_checkpoint", "resume_checkpoint",
        "final_eval", "final_eval_splits", "eval_conf", "eval_iou", "eval_imgsz", "eval_tta",
        "eval_batch", "eval_workers", "prefetch_factor", "pin_memory", "persistent_workers",
        "clean_console", "ascii_console", "save_train_images", "train_image_save_mode",
        "strategy_note", "framework",
    }
    def patched(base, custom):
        if isinstance(custom, dict):
            custom = {k: v for k, v in custom.items() if k not in _ignored}
        return current(base, custom)
    patched._biyesheji_rtdetr_cfg_patch = True
    cfg_module.check_dict_alignment = patched


def _patch_rtdetr_aggressive_zero_stop() -> None:
    """Aggressive early stop: ANY metric hitting 0 after positive values → stop immediately."""
    import importlib
    tu = importlib.import_module("ultralytics.utils.torch_utils")
    original_cls = tu.EarlyStopping
    if getattr(original_cls, "_biyesheji_aggressive_zero_patch", False):
        return

    class AggressiveZeroStop(original_cls):
        def __init__(self, patience=50):
            super().__init__(patience)
            self._had_positive = False
            self._stopped_by_zero = False

        def __call__(self, epoch, fitness):
            if fitness is None:
                return super().__call__(epoch, fitness)
            if fitness > 0:
                self._had_positive = True
            if self._had_positive and fitness == 0:
                self._stopped_by_zero = True
                tu.LOGGER.info(
                    f"{tu.colorstr('ZeroMetricStop: ')}"
                    f"mAP collapsed to 0 at epoch {epoch}. "
                    f"Had positive fitness previously (best={self.best_fitness:.5f} @ ep{self.best_epoch}). "
                    f"Stopping immediately — model corrupted."
                )
                return True
            return super().__call__(epoch, fitness)

    AggressiveZeroStop._biyesheji_aggressive_zero_patch = True
    tu.EarlyStopping = AggressiveZeroStop


def run_training_experiment(config: dict[str, Any]) -> Any:
    _patch_rtdetr_cfg_custom_keys()
    _patch_rtdetr_aggressive_zero_stop()
    prepared = dict(config)
    clean_console = bool(prepared.pop("clean_console", True))
    ascii_console = bool(prepared.pop("ascii_console", True))
    if clean_console:
        _configure_console_output(ascii_only=ascii_console)
    model_path = str(prepared.pop("model"))
    prepared.pop("task", None)
    prepared.pop("mode", None)
    prepared.pop("config_yaml", None)
    final_eval = bool(prepared.pop("final_eval", False))
    final_eval_splits = prepared.pop("final_eval_splits", ["val"])
    eval_imgsz = prepared.pop("eval_imgsz", prepared.get("imgsz"))
    eval_batch = prepared.pop("eval_batch", prepared.get("batch", 1))
    eval_workers = prepared.pop("eval_workers", prepared.get("workers", 0))
    eval_conf = prepared.pop("eval_conf", 0.001)
    eval_iou = prepared.pop("eval_iou", 0.6)
    save_dir = Path(str(prepared.get("project", "runs/detect"))) / str(prepared.get("name", "train"))
    save_dir.mkdir(parents=True, exist_ok=True)
    training_image_manifest = _write_training_image_records(save_dir, prepared)
    _write_json(save_dir / "config_snapshot.json", prepared)
    _write_json(
        save_dir / "experiment_manifest.json",
        {
            "mode": "rtdetr_detection_train",
            "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "model": model_path,
            "save_dir": str(save_dir),
            "train_kwargs": prepared,
            "training_image_manifest": training_image_manifest,
        },
    )
    train_kwargs = dict(prepared)
    train_kwargs.pop("save_train_images", None)
    train_kwargs.pop("train_image_save_mode", None)
    train_kwargs.pop("strategy_note", None)
    train_kwargs.pop("profile", None)
    train_kwargs.pop("persistent_workers", None)
    train_kwargs.pop("clean_console", None)
    train_kwargs.pop("ascii_console", None)
    train_kwargs.pop("pin_memory", None)
    train_kwargs.pop("save_period", None)
    print(
        json.dumps(
            {
                "stage": "launch_rtdetr_train",
                "model": model_path,
                "train_kwargs": train_kwargs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    model = RTDETR(model_path)
    if train_kwargs.get("resume") and Path(str(train_kwargs["resume"])).exists():
        model.ckpt_path = train_kwargs["resume"]
    result = model.train(**train_kwargs)
    summary: dict[str, Any] = {
        "mode": "rtdetr_detection_train",
        "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "model": model_path,
        "save_dir": str(save_dir),
        "train_kwargs": train_kwargs,
        "training_image_manifest": training_image_manifest,
        "train_result": str(result),
    }
    if final_eval:
        evaluation_summary: dict[str, Any] = {}
        splits = final_eval_splits if isinstance(final_eval_splits, list) else [final_eval_splits]
        for split in splits:
            split_name = str(split)
            metrics = model.val(
                data=prepared.get("data"),
                split=split_name,
                imgsz=eval_imgsz,
                batch=eval_batch,
                workers=eval_workers,
                device=train_kwargs.get("device"),
                conf=eval_conf,
                iou=eval_iou,
                save_json=True,
            )
            results_dict = getattr(metrics, "results_dict", {})
            metric_value = results_dict.get("metrics/mAP50-95(B)")
            evaluation_summary[split_name] = {
                "metric": metric_value,
                "results_dict": results_dict,
            }
        summary["evaluation_summary"] = evaluation_summary
    _write_json(save_dir / "experiment_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "--config-yaml", dest="config_yaml", required=True)
    args = parser.parse_args()
    run_training_experiment(_load_config_yaml(args.config_yaml))


if __name__ == "__main__":
    main()
