from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
MEMORY_PATH = PROJECT_ROOT / "记忆.md"
RUNS_ROOT = PROJECT_ROOT / "runs" / "classify" / "yolo26"
SPLIT_NAMES = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLEANUP_VERSION = 2
CLEANUP_INSPECT_WORKERS = max(4, min(16, os.cpu_count() or 4))

ImageFile.LOAD_TRUNCATED_IMAGES = False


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
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
    if requested.lower() != "auto":
        return requested
    try:
        torch = __import__("torch")
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _normalize_class_name(value: str) -> str:
    cleaned = value.strip().replace("-", "_").replace("/", "_").replace("\\", "_")
    cleaned = "_".join(part for part in cleaned.replace(",", " ").split() if part)
    normalized = cleaned.upper() or "UNKNOWN"
    aliases = {
        "COVID": "COVID19",
        "COVID_19": "COVID19",
        "NO_FINDING": "NORMAL",
        "EFFUSION": "PLEURAL_EFFUSION",
        "VIRALPNEUMONIA": "VIRAL_PNEUMONIA",
        "LUNGOPACITY": "LUNG_OPACITY",
    }
    return aliases.get(normalized, normalized)


def _is_split_dataset_root(path: Path) -> bool:
    return path.is_dir() and (path / "train").is_dir() and (path / "val").is_dir()


def _is_manifest_dataset_root(path: Path) -> bool:
    return path.is_dir() and (path / "manifest_all.csv").is_file() and (path / "images").is_dir()


def _load_label_list(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    try:
        payload = json.loads(raw_value)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    values: list[str] = []
    for item in payload:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            values.append(text)
    return values


def _extract_manifest_labels(row: dict[str, str]) -> list[str]:
    labels = _load_label_list(row.get("positive_labels_json")) or _load_label_list(row.get("all_labels_json"))
    normalized: list[str] = []
    seen: set[str] = set()
    for label in labels:
        normalized_label = _normalize_class_name(label)
        if normalized_label in seen:
            continue
        seen.add(normalized_label)
        normalized.append(normalized_label)
    return normalized


def _safe_link_or_copy(source_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        return
    try:
        os.link(source_path, target_path)
    except OSError:
        shutil.copy2(source_path, target_path)


def _resolve_resume_checkpoint(prepared: dict[str, Any]) -> Path:
    explicit_path = prepared.get("resume_checkpoint")
    if explicit_path:
        checkpoint_path = Path(str(explicit_path))
    else:
        checkpoint_path = Path(str(prepared["project"])) / str(prepared["name"]) / "weights" / "last.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"未找到可续训的分类 last.pt: {checkpoint_path}")
    return checkpoint_path


def _is_resume_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    normalized = str(value).strip().lower()
    return normalized not in {"", "0", "false", "no", "off", "none"}


def _is_resume_auto(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    return str(value).strip().lower() in {"auto", "1", "true", "yes", "on", "last"}


def _normalize_cache_value(value: Any) -> str | bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"", "false", "none", "off", "no", "0"}:
        return False
    if normalized in {"true", "on", "yes", "1", "ram"}:
        return "ram"
    if normalized == "disk":
        return "disk"
    if normalized == "auto":
        return "auto"
    raise ValueError(f"不支持的 cache 配置: {value}")


def _resolve_cache_value(prepared: dict[str, Any], data_summary: dict[str, Any]) -> str | bool:
    requested = _normalize_cache_value(prepared.get("cache", False))
    if requested != "auto":
        return requested
    if data_summary.get("mode") == "merged_all_classification_datasets":
        return False
    return False


def _is_dataloader_worker_exit_error(exc: Exception) -> bool:
    message = f"{type(exc).__name__}: {exc}"
    return "DataLoader worker" in message and "exited unexpectedly" in message


def _purge_image_cache_files(data_root: Path) -> dict[str, int]:
    removed_files = 0
    removed_bytes = 0
    skipped_files = 0
    for cache_file in data_root.rglob("*.npy"):
        try:
            removed_bytes += cache_file.stat().st_size
        except OSError:
            pass
        try:
            cache_file.unlink()
            removed_files += 1
        except (FileNotFoundError, PermissionError, OSError):
            skipped_files += 1
            continue
    return {"removed_files": removed_files, "removed_bytes": removed_bytes, "skipped_files": skipped_files}


def _sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_cupy_module() -> Any | None:
    try:
        return __import__("cupy")
    except Exception:
        return None


def _resolve_cleanup_gpu_mode(requested_mode: Any) -> tuple[bool, str, Any | None]:
    normalized = str(requested_mode or "auto").strip().lower()
    if normalized not in {"auto", "always", "never"}:
        raise ValueError(f"不支持的 cleanup_gpu 配置: {requested_mode}")
    if normalized == "never":
        return False, normalized, None
    cupy_module = _load_cupy_module()
    if cupy_module is not None:
        return True, normalized, cupy_module
    if normalized == "always":
        raise RuntimeError("cleanup_gpu=always 但当前环境未能导入 cupy，请先安装可用的 CuPy GPU 版本。")
    return False, normalized, None


def _gpu_fingerprint_raw_buffers(raw_buffers: list[bytes], cupy_module: Any) -> list[str]:
    if not raw_buffers:
        return []
    file_size = len(raw_buffers[0])
    host_batch = np.empty((len(raw_buffers), file_size), dtype=np.uint8)
    for index, raw in enumerate(raw_buffers):
        host_batch[index] = np.frombuffer(raw, dtype=np.uint8, count=file_size)
    device_batch = cupy_module.asarray(host_batch, dtype=cupy_module.uint8)
    data64 = device_batch.astype(cupy_module.uint64) + cupy_module.uint64(1)
    positions = cupy_module.arange(file_size, dtype=cupy_module.uint64)
    weights_a = (positions % cupy_module.uint64(104729)) + cupy_module.uint64(1)
    weights_b = ((positions * cupy_module.uint64(1315423911)) % cupy_module.uint64(1000003)) + cupy_module.uint64(17)
    weights_c = cupy_module.left_shift(cupy_module.uint64(1), positions % cupy_module.uint64(8)) + cupy_module.uint64(3)
    fingerprint_a = cupy_module.sum(data64 * weights_a[None, :], axis=1, dtype=cupy_module.uint64)
    fingerprint_b = cupy_module.sum(
        (data64 ^ (weights_b[None, :] & cupy_module.uint64(255)))
        * ((weights_b[None, :] % cupy_module.uint64(257)) + cupy_module.uint64(1)),
        axis=1,
        dtype=cupy_module.uint64,
    )
    fingerprint_c = cupy_module.sum(
        (data64 & cupy_module.uint64(255)) * weights_c[None, :],
        axis=1,
        dtype=cupy_module.uint64,
    )
    host_a = cupy_module.asnumpy(fingerprint_a)
    host_b = cupy_module.asnumpy(fingerprint_b)
    host_c = cupy_module.asnumpy(fingerprint_c)
    return [f"{int(a):016x}{int(b):016x}{int(c):016x}" for a, b, c in zip(host_a, host_b, host_c)]


def _group_same_size_files_by_gpu_fingerprint(
    grouped_files: list[tuple[str, Path]],
    *,
    cupy_module: Any,
    max_batch_bytes: int,
) -> dict[str, list[tuple[str, Path]]]:
    if not grouped_files:
        return {}
    try:
        file_size = grouped_files[0][1].stat().st_size
    except OSError:
        file_size = 0
    if file_size <= 0:
        return {"__all__": grouped_files}
    batch_size = max(1, min(len(grouped_files), max(1, max_batch_bytes // max(file_size, 1))))
    fingerprint_groups: dict[str, list[tuple[str, Path]]] = {}
    for offset in range(0, len(grouped_files), batch_size):
        chunk = grouped_files[offset : offset + batch_size]
        raw_buffers = [image_path.read_bytes() for _, image_path in chunk]
        signatures = _gpu_fingerprint_raw_buffers(raw_buffers, cupy_module)
        for item, signature in zip(chunk, signatures):
            fingerprint_groups.setdefault(signature, []).append(item)
    return fingerprint_groups


def _validate_image_file(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            image.load()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _safe_unlink(path: Path) -> tuple[bool, int, str | None]:
    file_size = 0
    try:
        file_size = path.stat().st_size
    except OSError:
        pass
    try:
        path.unlink()
        return True, file_size, None
    except FileNotFoundError:
        return True, file_size, None
    except OSError as exc:
        return False, file_size, str(exc)


def _inspect_dataset_image_file(task: tuple[str, str]) -> dict[str, Any]:
    split, path_text = task
    image_path = Path(path_text)
    validation_error = _validate_image_file(image_path)
    try:
        file_size = image_path.stat().st_size
    except OSError:
        file_size = -1
    return {
        "split": split,
        "path": path_text,
        "file_size": file_size,
        "validation_error": validation_error,
    }


def _append_cleanup_memory_entry(data_root: Path, cleanup_summary: dict[str, Any]) -> None:
    _ensure_memory_file()
    lines = [
        f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | yolo26_classification_dataset_cleanup",
        f"- data_root: {data_root}",
        f"- cleanup_version: {cleanup_summary.get('version')}",
        f"- scanned_files: {cleanup_summary.get('scanned_files')}",
        f"- kept_files: {cleanup_summary.get('kept_files')}",
        f"- removed_corrupt: {cleanup_summary.get('removed_corrupt')}",
        f"- removed_duplicate: {cleanup_summary.get('removed_duplicate')}",
        f"- removed_total: {cleanup_summary.get('removed_total')}",
        f"- removed_bytes: {cleanup_summary.get('removed_bytes')}",
        f"- failed_removals: {cleanup_summary.get('failed_removals')}",
        f"- duplicate_scope: {cleanup_summary.get('duplicate_scope')}",
        f"- duplicate_hash: {cleanup_summary.get('duplicate_hash')}",
        f"- cleanup_gpu_mode: {cleanup_summary.get('cleanup_gpu_mode')}",
        f"- cleanup_gpu_used: {cleanup_summary.get('cleanup_gpu_used')}",
    ]
    prefix = "" if not _read_memory_text().rstrip() else "\n"
    with MEMORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "\n".join(lines) + "\n")


def _prime_ultralytics_classification_split_cache(split_root: Path) -> dict[str, Any]:
    import torchvision
    from ultralytics.data.dataset import DATASET_CACHE_VERSION
    from ultralytics.data.utils import get_hash, load_dataset_cache_file, save_dataset_cache_file

    cache_path = split_root.with_suffix(".cache")
    try:
        dataset = torchvision.datasets.ImageFolder(root=str(split_root), allow_empty=True)
    except TypeError:
        dataset = torchvision.datasets.ImageFolder(root=str(split_root))
    samples = [(str(path), int(class_index)) for path, class_index in dataset.samples]
    sample_paths = [path for path, _ in samples]
    cache_hash = get_hash(sample_paths)
    try:
        cache = load_dataset_cache_file(cache_path)
        cache_results = cache.get("results")
        if (
            cache.get("version") == DATASET_CACHE_VERSION
            and cache.get("hash") == cache_hash
            and isinstance(cache_results, tuple)
            and len(cache_results) == 4
            and int(cache_results[0]) == len(samples)
            and int(cache_results[1]) == 0
            and int(cache_results[2]) == len(samples)
        ):
            return {
                "split": split_root.name,
                "status": "reused",
                "cache_path": str(cache_path),
                "image_count": len(samples),
                "cache_hash": cache_hash,
            }
    except Exception:
        pass
    payload = {
        "hash": cache_hash,
        "results": (len(samples), 0, len(samples), samples),
        "msgs": [],
    }
    save_dataset_cache_file("", cache_path, payload, DATASET_CACHE_VERSION)
    return {
        "split": split_root.name,
        "status": "created",
        "cache_path": str(cache_path),
        "image_count": len(samples),
        "cache_hash": cache_hash,
    }


def _prime_ultralytics_classification_caches(data_root: Path, data_summary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cleanup = data_summary.get("cleanup")
    if not isinstance(cleanup, dict) or cleanup.get("status") != "completed":
        return data_summary, {
            "status": "skipped",
            "reason": "cleanup_not_completed",
            "splits": [],
        }
    split_roots = [data_root / split for split in SPLIT_NAMES if (data_root / split).is_dir()]
    if not split_roots:
        return data_summary, {
            "status": "skipped",
            "reason": "no_split_roots",
            "splits": [],
        }
    try:
        split_summaries = [_prime_ultralytics_classification_split_cache(split_root) for split_root in split_roots]
    except Exception as exc:
        return data_summary, {
            "status": "failed",
            "reason": str(exc),
            "splits": [],
        }
    cache_summary = {
        "status": "completed",
        "generated_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "backend": "ultralytics_classification_cache",
        "splits": split_summaries,
    }
    refreshed_summary = dict(data_summary)
    refreshed_summary["prefilled_dataset_cache"] = cache_summary
    if data_summary.get("mode") == "merged_all_classification_datasets":
        _write_json(data_root / "merge_summary.json", refreshed_summary)
    print(
        json.dumps(
            {
                "stage": "prefill_classification_cache",
                "data_root": str(data_root),
                "status": cache_summary["status"],
                "splits": split_summaries,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return refreshed_summary, cache_summary


def _cleanup_classification_dataset(
    data_root: Path,
    data_summary: dict[str, Any],
    *,
    cleanup_gpu: Any = "auto",
    cleanup_gpu_batch_bytes: int = 268435456,
) -> dict[str, Any]:
    cleanup = data_summary.get("cleanup")
    if isinstance(cleanup, dict) and cleanup.get("status") == "completed":
        if cleanup.get("version") == CLEANUP_VERSION:
            return data_summary
        refreshed_summary = dict(data_summary)
        refreshed_cleanup = dict(cleanup)
        refreshed_cleanup.setdefault("cleanup_gpu_mode", "legacy_completed_cleanup")
        refreshed_cleanup.setdefault("cleanup_gpu_used", False)
        refreshed_cleanup.setdefault("gpu_prefilter_groups", 0)
        refreshed_cleanup.setdefault("gpu_prefilter_files", 0)
        refreshed_cleanup.setdefault("gpu_prefilter_fallbacks", 0)
        refreshed_summary["cleanup"] = refreshed_cleanup
        if data_summary.get("mode") == "merged_all_classification_datasets":
            _write_json(data_root / "merge_summary.json", refreshed_summary)
        return refreshed_summary
    gpu_enabled, cleanup_gpu_mode, cupy_module = _resolve_cleanup_gpu_mode(cleanup_gpu)
    split_counts = {split: {} for split in SPLIT_NAMES}
    labels = {
        class_dir.name
        for split in SPLIT_NAMES
        for split_root in [data_root / split]
        if split_root.is_dir()
        for class_dir in split_root.iterdir()
        if class_dir.is_dir()
    }
    corrupt_samples: list[dict[str, Any]] = []
    duplicate_samples: list[dict[str, Any]] = []
    failed_removals: list[dict[str, Any]] = []
    scanned_files = 0
    kept_files = 0
    removed_corrupt = 0
    removed_duplicate = 0
    removed_bytes = 0
    gpu_prefilter_groups = 0
    gpu_prefilter_files = 0
    gpu_prefilter_fallbacks = 0
    for label_index, label in enumerate(sorted(labels), start=1):
        candidates: list[tuple[str, str]] = []
        kept_by_split = {split: 0 for split in SPLIT_NAMES}
        for split in SPLIT_NAMES:
            class_dir = data_root / split / label
            if not class_dir.is_dir():
                continue
            candidates.extend(
                (split, str(image_path))
                for image_path in sorted(
                    path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                )
            )
        size_groups: dict[int, list[tuple[str, Path]]] = {}
        with ThreadPoolExecutor(max_workers=CLEANUP_INSPECT_WORKERS) as executor:
            for item in executor.map(_inspect_dataset_image_file, candidates):
                split = str(item["split"])
                image_path = Path(str(item["path"]))
                scanned_files += 1
                if scanned_files % 5000 == 0:
                    print(
                        json.dumps(
                            {
                                "stage": "dataset_cleanup_progress",
                                "label_index": label_index,
                                "label_total": len(labels),
                                "current_label": label,
                                "scanned_files": scanned_files,
                                "kept_files": kept_files,
                                "removed_corrupt": removed_corrupt,
                                "removed_duplicate": removed_duplicate,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                validation_error = item["validation_error"]
                if validation_error:
                    deleted, file_size, unlink_error = _safe_unlink(image_path)
                    if deleted:
                        removed_corrupt += 1
                        removed_bytes += file_size
                    else:
                        failed_removals.append(
                            {
                                "reason": "corrupt",
                                "path": str(image_path),
                                "error": unlink_error,
                            }
                        )
                    if len(corrupt_samples) < 20:
                        corrupt_samples.append(
                            {
                                "split": split,
                                "label": label,
                                "path": str(image_path),
                                "error": validation_error,
                                "deleted": deleted,
                            }
                        )
                    continue
                file_size = int(item["file_size"])
                size_groups.setdefault(file_size, []).append((split, image_path))
        for grouped_files in size_groups.values():
            if len(grouped_files) == 1:
                split, _ = grouped_files[0]
                kept_by_split[split] += 1
                kept_files += 1
                continue
            fingerprint_groups = {"__all__": grouped_files}
            if gpu_enabled:
                try:
                    fingerprint_groups = _group_same_size_files_by_gpu_fingerprint(
                        grouped_files,
                        cupy_module=cupy_module,
                        max_batch_bytes=int(cleanup_gpu_batch_bytes),
                    )
                    gpu_prefilter_groups += 1
                    gpu_prefilter_files += len(grouped_files)
                except Exception:
                    gpu_prefilter_fallbacks += 1
                    fingerprint_groups = {"__all__": grouped_files}
            for fingerprint_group in fingerprint_groups.values():
                if len(fingerprint_group) == 1:
                    split, _ = fingerprint_group[0]
                    kept_by_split[split] += 1
                    kept_files += 1
                    continue
                seen_hashes: dict[str, str] = {}
                for split, image_path in fingerprint_group:
                    file_hash = _sha1_file(image_path)
                    duplicate_of = seen_hashes.get(file_hash)
                    if duplicate_of is None:
                        seen_hashes[file_hash] = str(image_path)
                        kept_by_split[split] += 1
                        kept_files += 1
                        continue
                    deleted, file_size, unlink_error = _safe_unlink(image_path)
                    if deleted:
                        removed_duplicate += 1
                        removed_bytes += file_size
                    else:
                        failed_removals.append(
                            {
                                "reason": "duplicate",
                                "path": str(image_path),
                                "duplicate_of": duplicate_of,
                                "error": unlink_error,
                            }
                        )
                    if len(duplicate_samples) < 20:
                        duplicate_samples.append(
                            {
                                "split": split,
                                "label": label,
                                "path": str(image_path),
                                "duplicate_of": duplicate_of,
                                "hash": file_hash,
                                "deleted": deleted,
                            }
                        )
        for split, kept_in_class in kept_by_split.items():
            if kept_in_class > 0:
                split_counts[split][label] = kept_in_class
    cleanup_summary = {
        "version": CLEANUP_VERSION,
        "status": "completed",
        "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "scanned_files": scanned_files,
        "kept_files": kept_files,
        "removed_corrupt": removed_corrupt,
        "removed_duplicate": removed_duplicate,
        "removed_total": removed_corrupt + removed_duplicate,
        "removed_bytes": removed_bytes,
        "failed_removals": len(failed_removals),
        "duplicate_scope": "per_label_across_all_splits",
        "duplicate_hash": "gpu_fingerprint_prefilter_then_sha1_file_bytes" if gpu_enabled else "sha1_file_bytes",
        "cleanup_gpu_mode": cleanup_gpu_mode,
        "cleanup_gpu_used": gpu_enabled,
        "gpu_prefilter_groups": gpu_prefilter_groups,
        "gpu_prefilter_files": gpu_prefilter_files,
        "gpu_prefilter_fallbacks": gpu_prefilter_fallbacks,
        "corrupt_samples": corrupt_samples,
        "duplicate_samples": duplicate_samples,
        "failed_removal_samples": failed_removals[:20],
    }
    refreshed_summary = dict(data_summary)
    refreshed_summary["labels"] = sorted(labels)
    refreshed_summary["split_counts"] = split_counts
    refreshed_summary["total_files"] = kept_files
    refreshed_summary["cleanup"] = cleanup_summary
    _write_json(data_root / "merge_summary.json", refreshed_summary)
    _append_cleanup_memory_entry(data_root, cleanup_summary)
    print(
        json.dumps(
            {
                "stage": "dataset_cleanup",
                "data_root": str(data_root),
                "scanned_files": scanned_files,
                "kept_files": kept_files,
                "removed_corrupt": removed_corrupt,
                "removed_duplicate": removed_duplicate,
                "failed_removals": len(failed_removals),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if failed_removals:
        raise RuntimeError(f"分类数据清洗未能删除 {len(failed_removals)} 个文件，请先释放占用后重试。")
    return refreshed_summary


def _materialize_merged_classification_root(data_root: Path) -> tuple[Path, dict[str, Any]]:
    if _is_split_dataset_root(data_root):
        summary = {
            "mode": "single_dataset_root",
            "requested_root": str(data_root),
            "resolved_root": str(data_root),
            "source_datasets": [data_root.name],
            "skipped_datasets": [],
        }
        return data_root, summary
    candidate_roots = sorted(path for path in data_root.iterdir() if path.is_dir())
    source_roots = [path for path in candidate_roots if _is_split_dataset_root(path) or _is_manifest_dataset_root(path)]
    skipped_roots = [path.name for path in candidate_roots if path not in source_roots]
    if not source_roots:
        raise FileNotFoundError(f"未在 {data_root} 下找到可用的分类数据集目录。")
    signature = _hash_config(
        {
            "merge_mode_version": 2,
            "requested_root": str(data_root.resolve()),
            "sources": [
                {
                    "path": str(path.resolve()),
                    "mode": "split_dirs" if _is_split_dataset_root(path) else "manifest_csv",
                }
                for path in source_roots
            ],
        }
    )
    merged_root = RUNS_ROOT / "_merged_data" / f"all_cls_{signature}"
    summary_path = merged_root / "merge_summary.json"
    if summary_path.exists():
        return merged_root, json.loads(summary_path.read_text(encoding="utf-8"))
    if merged_root.exists():
        shutil.rmtree(merged_root)
    merged_root.mkdir(parents=True, exist_ok=True)
    split_counts = {split: {} for split in SPLIT_NAMES}
    source_summary: dict[str, dict[str, Any]] = {}
    labels: set[str] = set()
    total_files = 0
    for source_root in source_roots:
        dataset_key = source_root.name
        source_mode = "split_dirs" if _is_split_dataset_root(source_root) else "manifest_csv"
        dataset_summary = {
            "source_root": str(source_root),
            "source_mode": source_mode,
            "split_counts": {split: {} for split in SPLIT_NAMES},
        }
        if source_mode == "split_dirs":
            for split in SPLIT_NAMES:
                split_root = source_root / split
                if not split_root.is_dir():
                    continue
                for class_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
                    normalized_label = _normalize_class_name(class_dir.name)
                    labels.add(normalized_label)
                    target_class_dir = merged_root / split / normalized_label
                    count = 0
                    for image_path in sorted(path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES):
                        unique_token = hashlib.sha1(
                            f"{dataset_key}|{split}|{class_dir.name}|{image_path.name}".encode("utf-8")
                        ).hexdigest()[:12]
                        target_path = target_class_dir / f"{dataset_key}__{unique_token}{image_path.suffix.lower()}"
                        _safe_link_or_copy(image_path, target_path)
                        count += 1
                        total_files += 1
                    if count == 0:
                        continue
                    dataset_summary["split_counts"][split][normalized_label] = count
                    split_counts[split][normalized_label] = split_counts[split].get(normalized_label, 0) + count
        else:
            manifest_path = source_root / "manifest_all.csv"
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    split = str(row.get("split", "")).strip().lower()
                    if split not in SPLIT_NAMES:
                        continue
                    relative_image_path = str(row.get("relative_image_path", "")).strip()
                    if not relative_image_path:
                        continue
                    image_path = source_root / relative_image_path
                    if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                        continue
                    manifest_labels = _extract_manifest_labels(row)
                    if not manifest_labels:
                        continue
                    for normalized_label in manifest_labels:
                        labels.add(normalized_label)
                        target_class_dir = merged_root / split / normalized_label
                        unique_token = hashlib.sha1(
                            f"{dataset_key}|{split}|{normalized_label}|{relative_image_path}".encode("utf-8")
                        ).hexdigest()[:12]
                        target_path = target_class_dir / f"{dataset_key}__{unique_token}{image_path.suffix.lower()}"
                        _safe_link_or_copy(image_path, target_path)
                        dataset_summary["split_counts"][split][normalized_label] = (
                            dataset_summary["split_counts"][split].get(normalized_label, 0) + 1
                        )
                        split_counts[split][normalized_label] = split_counts[split].get(normalized_label, 0) + 1
                        total_files += 1
        source_summary[dataset_key] = dataset_summary
    summary = {
        "mode": "merged_all_classification_datasets",
        "requested_root": str(data_root),
        "resolved_root": str(merged_root),
        "candidate_dataset_count": len(candidate_roots),
        "source_dataset_count": len(source_roots),
        "split_directory_dataset_count": sum(1 for path in source_roots if _is_split_dataset_root(path)),
        "manifest_dataset_count": sum(1 for path in source_roots if _is_manifest_dataset_root(path)),
        "source_datasets": [path.name for path in source_roots],
        "skipped_datasets": skipped_roots,
        "labels": sorted(labels),
        "split_counts": split_counts,
        "total_files": total_files,
        "source_summary": source_summary,
    }
    _write_json(summary_path, summary)
    return merged_root, summary


def _append_memory_entry(
    *,
    config: dict[str, Any],
    stage: str,
    model_source: str,
    save_dir: Path,
    summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    _ensure_memory_file()
    lines = [
        f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | yolo26_classification_{stage}",
        f"- run_name: {config['name']}",
        f"- save_dir: {save_dir}",
        f"- iteration_label: {config['iteration_label']}",
        f"- data_root: {config['data']}",
        f"- requested_data_root: {config.get('requested_data', config['data'])}",
        f"- model_source: {model_source}",
        f"- model: {config['model']}",
        f"- epochs/imgsz/batch: {config['epochs']} / {config['imgsz']} / {config['batch']}",
        f"- lr0/dropout: {config['lr0']} / {config['dropout']}",
        f"- device: {config['device']}",
        f"- resolved_device: {config['resolved_device']}",
    ]
    if config.get("resume"):
        lines.append(f"- resume_checkpoint: {config.get('resolved_resume_checkpoint')}")
    if config.get("parent_run_name"):
        lines.append(f"- parent_run_name: {config['parent_run_name']}")
    cache_summary = config.get("prefilled_dataset_cache")
    if isinstance(cache_summary, dict):
        lines.append(f"- prefilled_dataset_cache_status: {cache_summary.get('status')}")
        split_lines = ", ".join(
            f"{item.get('split')}={item.get('status')}:{item.get('image_count')}"
            for item in cache_summary.get("splits", [])
            if isinstance(item, dict)
        )
        if split_lines:
            lines.append(f"- prefilled_dataset_cache_splits: {split_lines}")
    if summary is not None:
        lines.append(f"- val_top1: {summary.get('val_top1')}")
        lines.append(f"- test_top1: {summary.get('test_top1')}")
        lines.append(f"- best_path: {summary.get('best_path')}")
    if error:
        lines.append(f"- error: {error}")
    prefix = "" if not _read_memory_text().rstrip() else "\n"
    with MEMORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "\n".join(lines) + "\n")


def _extract_classify_metrics(results: Any) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    results_dict = dict(getattr(results, "results_dict", {}) or {})
    for key, value in results_dict.items():
        if isinstance(value, (int, float)):
            metrics[key] = float(value)
    for candidate in ("top1", "metrics/accuracy_top1", "accuracy_top1"):
        if candidate in metrics:
            metrics["top1"] = float(metrics[candidate])
            break
    for candidate in ("top5", "metrics/accuracy_top5", "accuracy_top5"):
        if candidate in metrics:
            metrics["top5"] = float(metrics[candidate])
            break
    if hasattr(results, "top1"):
        try:
            metrics["top1"] = float(results.top1)
        except Exception:
            pass
    if hasattr(results, "top5"):
        try:
            metrics["top5"] = float(results.top5)
        except Exception:
            pass
    return metrics


def _default_config() -> dict[str, Any]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return {
        "data": r"E:\biyesheji\datasets\text_classification_yolo",
        "model": r"E:\biyesheji\models\yolo26\yolo26n-cls.pt",
        "project": str(RUNS_ROOT),
        "name": f"yolo26n_cls_all_text_classification_{timestamp}",
        "iteration_label": "yolo26_cls_all_datasets_v1",
        "parent_run_name": "image_cls_triage_xiongbu_pretrained_20260403",
        "device": "auto",
        "workers": 0,
        "imgsz": 640,
        "batch": 16,
        "epochs": 50,
        "patience": 10,
        "dropout": 0.0,
        "lr0": 5.0e-04,
        "lrf": 0.01,
        "weight_decay": 5.0e-04,
        "optimizer": "AdamW",
        "seed": 42,
        "cache": "auto",
        "cleanup_gpu": "always",
        "cleanup_gpu_batch_bytes": 268435456,
        "amp": True,
        "pretrained": True,
        "save": True,
        "save_json": False,
        "plots": True,
        "exist_ok": True,
        "val": True,
        "resume": False,
        "resume_checkpoint": None,
    }


def run_training_experiment(config: dict[str, Any] | None = None) -> dict[str, Any]:
    _configure_console_output()
    prepared = _default_config()
    if config:
        prepared.update(config)
    requested_data = str(prepared["data"])
    resolved_data_root, data_summary = _materialize_merged_classification_root(Path(requested_data).expanduser())
    if data_summary.get("mode") == "merged_all_classification_datasets":
        data_summary = _cleanup_classification_dataset(
            resolved_data_root,
            data_summary,
            cleanup_gpu=prepared.get("cleanup_gpu", "auto"),
            cleanup_gpu_batch_bytes=int(prepared.get("cleanup_gpu_batch_bytes", 268435456)),
        )
        data_summary, cache_summary = _prime_ultralytics_classification_caches(resolved_data_root, data_summary)
        if cache_summary.get("status") != "completed":
            raise RuntimeError(f"分类训练前缓存预填充失败，已阻止回退到 CPU 扫描: {cache_summary}")
    else:
        cache_summary = {
            "status": "skipped",
            "reason": "non_merged_dataset_root",
            "splits": [],
        }
    prepared["requested_data"] = requested_data
    prepared["data"] = str(resolved_data_root)
    prepared["resolved_device"] = _resolve_device(prepared["device"])
    requested_resume = prepared.get("resume")
    resume_mode = _is_resume_enabled(requested_resume)
    prepared["resume"] = resume_mode
    if resume_mode:
        try:
            prepared["resolved_resume_checkpoint"] = str(_resolve_resume_checkpoint(prepared))
        except FileNotFoundError:
            if not _is_resume_auto(requested_resume):
                raise
            prepared["resume"] = False
            resume_mode = False
            prepared["resolved_resume_checkpoint"] = None
            print(
                json.dumps(
                    {
                        "stage": "resume_fallback_to_fresh_start",
                        "name": prepared["name"],
                        "reason": "resume_checkpoint_missing",
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    else:
        prepared["resolved_resume_checkpoint"] = None
    prepared["resolved_cache"] = _resolve_cache_value(prepared, data_summary)
    prepared["prefilled_dataset_cache"] = cache_summary
    cache_cleanup_summary = {"removed_files": 0, "removed_bytes": 0}
    if prepared["resolved_cache"] is False:
        cache_cleanup_summary = _purge_image_cache_files(resolved_data_root)
        if cache_cleanup_summary["removed_files"] > 0:
            print(
                json.dumps(
                    {
                        "stage": "purge_image_cache",
                        "data_root": str(resolved_data_root),
                        "removed_files": cache_cleanup_summary["removed_files"],
                        "removed_bytes": cache_cleanup_summary["removed_bytes"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    prepared["config_hash"] = _hash_config(prepared)
    _read_memory_text()

    save_dir = Path(prepared["project"]) / prepared["name"]
    save_dir.mkdir(parents=True, exist_ok=True)
    model_source = "resume_last_checkpoint" if resume_mode else "base_pretrained"
    manifest = {
        "mode": "yolo26_classification_train",
        "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": prepared["config_hash"],
        "name": prepared["name"],
        "save_dir": str(save_dir),
        "data": prepared["data"],
        "requested_data": requested_data,
        "data_resolution": data_summary,
        "model": prepared["model"],
        "model_source": model_source,
        "resume": resume_mode,
        "resume_checkpoint": prepared["resolved_resume_checkpoint"],
        "requested_cache": prepared["cache"],
        "resolved_cache": prepared["resolved_cache"],
        "cache_cleanup": cache_cleanup_summary,
        "prefilled_dataset_cache": cache_summary,
        "iteration_label": prepared["iteration_label"],
        "parent_run_name": prepared["parent_run_name"],
        "hyperparameters": {
            key: prepared[key]
            for key in (
                "epochs",
                "batch",
                "imgsz",
                "workers",
                "patience",
                "dropout",
                "lr0",
                "lrf",
                "weight_decay",
                "optimizer",
                "seed",
                "cache",
                "amp",
                "pretrained",
                "resume",
            )
        },
    }
    _write_json(save_dir / "config_snapshot.json", prepared)
    _write_json(save_dir / "experiment_manifest.json", manifest)
    _append_memory_entry(config=prepared, stage="started", model_source=model_source, save_dir=save_dir)

    try:
        model = YOLO(prepared["resolved_resume_checkpoint"] if resume_mode else prepared["model"])
        train_kwargs = {
            "data": prepared["data"],
            "project": prepared["project"],
            "name": prepared["name"],
            "imgsz": int(prepared["imgsz"]),
            "batch": int(prepared["batch"]),
            "workers": int(prepared["workers"]),
            "cache": prepared["resolved_cache"],
            "amp": bool(prepared["amp"]) and prepared["resolved_device"] != "cpu",
            "save": bool(prepared["save"]),
            "save_json": bool(prepared["save_json"]),
            "plots": bool(prepared["plots"]),
            "exist_ok": bool(prepared["exist_ok"]),
            "val": bool(prepared["val"]),
            "device": prepared["resolved_device"],
        }
        print(
            json.dumps(
                {
                    "stage": "train_launch",
                    "name": prepared["name"],
                    "resume": resume_mode,
                    "resume_checkpoint": prepared["resolved_resume_checkpoint"],
                    "requested_cache": prepared["cache"],
                    "resolved_cache": prepared["resolved_cache"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if resume_mode:
            train_kwargs["resume"] = True
        else:
            train_kwargs.update(
                {
                    "epochs": int(prepared["epochs"]),
                    "patience": int(prepared["patience"]),
                    "dropout": float(prepared["dropout"]),
                    "lr0": float(prepared["lr0"]),
                    "lrf": float(prepared["lrf"]),
                    "weight_decay": float(prepared["weight_decay"]),
                    "optimizer": str(prepared["optimizer"]),
                    "seed": int(prepared["seed"]),
                    "pretrained": bool(prepared["pretrained"]),
                }
            )
        try:
            model.train(**train_kwargs)
        except Exception as exc:
            if (not _is_dataloader_worker_exit_error(exc)) or int(prepared["workers"]) <= 0:
                raise
            prepared["workers"] = 0
            manifest["hyperparameters"]["workers"] = prepared["workers"]
            _write_json(save_dir / "config_snapshot.json", prepared)
            _write_json(save_dir / "experiment_manifest.json", manifest)
            print(
                json.dumps(
                    {
                        "stage": "train_retry_after_worker_exit",
                        "reason": str(exc),
                        "retry_workers": prepared["workers"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            model = YOLO(prepared["resolved_resume_checkpoint"] if resume_mode else prepared["model"])
            train_kwargs["workers"] = int(prepared["workers"])
            print(json.dumps({"stage": "train_restart", "train_kwargs": train_kwargs}, ensure_ascii=False), flush=True)
            model.train(**train_kwargs)

        best_path = save_dir / "weights" / "best.pt"
        last_path = save_dir / "weights" / "last.pt"
        eval_model = YOLO(str(best_path if best_path.exists() else prepared["model"]))
        val_results = eval_model.val(
            data=prepared["data"],
            split="val",
            imgsz=int(prepared["imgsz"]),
            batch=int(prepared["batch"]),
            device=prepared["resolved_device"],
            workers=int(prepared["workers"]),
            plots=False,
        )
        test_results = eval_model.val(
            data=prepared["data"],
            split="test",
            imgsz=int(prepared["imgsz"]),
            batch=int(prepared["batch"]),
            device=prepared["resolved_device"],
            workers=int(prepared["workers"]),
            plots=False,
        )
        val_metrics = _extract_classify_metrics(val_results)
        test_metrics = _extract_classify_metrics(test_results)
        summary = {
            "mode": "yolo26_classification_train",
            "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": prepared["config_hash"],
            "name": prepared["name"],
            "save_dir": str(save_dir),
            "data": prepared["data"],
            "model": prepared["model"],
            "model_source": model_source,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "val_top1": val_metrics.get("top1"),
            "test_top1": test_metrics.get("top1"),
            "best_path": str(best_path),
            "last_path": str(last_path),
        }
        _write_json(save_dir / "experiment_summary.json", summary)
        _append_memory_entry(config=prepared, stage="completed", model_source=model_source, save_dir=save_dir, summary=summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    except Exception as exc:
        _append_memory_entry(
            config=prepared,
            stage="failed",
            model_source=model_source,
            save_dir=save_dir,
            error=str(exc),
        )
        raise


def main() -> None:
    defaults = _default_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=defaults["data"])
    parser.add_argument("--model", default=defaults["model"])
    parser.add_argument("--project", default=defaults["project"])
    parser.add_argument("--name", default=defaults["name"])
    parser.add_argument("--iteration-label", dest="iteration_label", default=defaults["iteration_label"])
    parser.add_argument("--parent-run-name", dest="parent_run_name", default=defaults["parent_run_name"])
    parser.add_argument("--device", default=defaults["device"])
    parser.add_argument("--workers", type=int, default=defaults["workers"])
    parser.add_argument("--imgsz", type=int, default=defaults["imgsz"])
    parser.add_argument("--batch", type=int, default=defaults["batch"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--patience", type=int, default=defaults["patience"])
    parser.add_argument("--dropout", type=float, default=defaults["dropout"])
    parser.add_argument("--lr0", type=float, default=defaults["lr0"])
    parser.add_argument("--lrf", type=float, default=defaults["lrf"])
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=defaults["weight_decay"])
    parser.add_argument("--optimizer", default=defaults["optimizer"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--cache", default=defaults["cache"])
    parser.add_argument("--cleanup-gpu", dest="cleanup_gpu", choices=["auto", "always", "never"], default=defaults["cleanup_gpu"])
    parser.add_argument("--cleanup-gpu-batch-bytes", dest="cleanup_gpu_batch_bytes", type=int, default=defaults["cleanup_gpu_batch_bytes"])
    parser.add_argument("--amp", dest="amp", action="store_true", default=defaults["amp"])
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--pretrained", dest="pretrained", action="store_true", default=defaults["pretrained"])
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--plots", dest="plots", action="store_true", default=defaults["plots"])
    parser.add_argument("--no-plots", dest="plots", action="store_false")
    parser.add_argument("--resume", nargs="?", const="auto", default=defaults["resume"])
    parser.add_argument("--resume-checkpoint", dest="resume_checkpoint", default=defaults["resume_checkpoint"])
    args = parser.parse_args()
    config = vars(args)
    run_training_experiment(config)


if __name__ == "__main__":
    main()
