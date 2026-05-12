from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
MEMORY_PATH = PROJECT_ROOT / "记忆.md"
RUNS_ROOT = PROJECT_ROOT / "runs" / "data_prep"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = ("train", "val", "test")


def _configure_console_output() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def _read_memory_text() -> str:
    if not MEMORY_PATH.exists():
        return ""
    return MEMORY_PATH.read_text(encoding="utf-8")


def _append_memory_entry(lines: list[str]) -> None:
    existing = _read_memory_text()
    prefix = "" if not existing or existing.endswith("\n") else "\n"
    with MEMORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "\n".join(lines) + "\n")


def _infer_dataset_type(path: Path) -> str:
    names = {child.name.lower() for child in path.iterdir()}
    if {"train", "val", "test"} & names:
        split_dirs = [child for child in path.iterdir() if child.is_dir() and child.name.lower() in {"train", "val", "test"}]
        if split_dirs:
            first_split = split_dirs[0]
            subdirs = [child for child in first_split.iterdir() if child.is_dir()]
            if subdirs:
                return "classification"
    files = {child.suffix.lower() for child in path.iterdir() if child.is_file()}
    if ".csv" in files or ".dicom" in files:
        return "detection"
    if any("image" in child.name.lower() for child in path.iterdir()):
        return "image_corpus"
    return "unknown"


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for file_path in path.rglob("*"):
        if file_path.is_file():
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


def _free_bytes(path: Path) -> int:
    usage = shutil.disk_usage(path.drive + "\\")
    return usage.free


def _hash_text(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def _ratio_from_text(value: str) -> float:
    return int(_hash_text(value)[:8], 16) / 0xFFFFFFFF


def _safe_name(value: str) -> str:
    text = value.strip()
    pieces: list[str] = []
    last_was_sep = False
    for char in text:
        if char.isalnum():
            pieces.append(char.lower())
            last_was_sep = False
        else:
            if not last_was_sep:
                pieces.append("_")
                last_was_sep = True
    sanitized = "".join(pieces).strip("_")
    return sanitized or "unknown"


def _normalize_label(value: str) -> str:
    cleaned = value.strip().replace("-", "_").replace("/", "_").replace("\\", "_")
    cleaned = "_".join(part for part in cleaned.replace(",", " ").split() if part)
    return cleaned.upper() or "UNKNOWN"


def _normalize_split(value: str | None) -> str | None:
    if value is None:
        return None
    lowered = value.strip().lower()
    mapping = {
        "train": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "dev": "val",
        "test": "test",
        "testing": "test",
    }
    return mapping.get(lowered, None)


def _choose_split(stable_key: str) -> str:
    ratio = _ratio_from_text(stable_key)
    if ratio < 0.7:
        return "train"
    if ratio < 0.85:
        return "val"
    return "test"


def _ensure_all_splits(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return rows
    counts = {split: 0 for split in SPLIT_NAMES}
    for row in rows:
        counts[row["split"]] += 1
    if counts["train"] == 0:
        for row in rows:
            if row["split"] != "train":
                row["split"] = "train"
                break
    counts = {split: 0 for split in SPLIT_NAMES}
    for row in rows:
        counts[row["split"]] += 1
    if counts["val"] == 0:
        donors = [row for row in rows if row["split"] == "train"]
        if not donors:
            donors = [row for row in rows if row["split"] == "test"]
        if donors:
            donors.sort(key=lambda item: _ratio_from_text(item["stable_key"]))
            donors[0]["split"] = "val"
    counts = {split: 0 for split in SPLIT_NAMES}
    for row in rows:
        counts[row["split"]] += 1
    if counts["test"] == 0:
        donors = [row for row in rows if row["split"] == "val"]
        if not donors:
            donors = [row for row in rows if row["split"] == "train"]
        if donors:
            donors.sort(key=lambda item: _ratio_from_text(item["stable_key"]), reverse=True)
            donors[0]["split"] = "test"
    return rows


@dataclass(frozen=True)
class DatasetRecord:
    source_dataset: str
    split: str
    source_label: str
    normalized_label: str
    source_path: Path
    relative_name: str
    size_bytes: int


@dataclass(frozen=True)
class ClassificationSample:
    source_dataset: str
    source_path: Path
    source_label: str
    normalized_label: str
    split: str | None
    relative_name: str
    size_bytes: int


def _sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _collect_classification_records() -> dict[str, list[DatasetRecord]]:
    datasets = [
        {
            "name": "xiongbu_image_split",
            "root": Path(r"Z:\datasets\xiongbu_image_split"),
            "splits": ("train", "val", "test"),
        },
        {
            "name": "chest_xray",
            "root": Path(r"Z:\datasets\chest_xray"),
            "splits": ("train", "val", "test"),
        },
    ]
    task_records: dict[str, list[DatasetRecord]] = {
        "binary_normal_abnormal": [],
        "binary_normal_abnormal_xiongbu": [],
        "triage_3class": [],
        "triage_3class_xiongbu": [],
    }
    for dataset in datasets:
        for split in dataset["splits"]:
            split_dir = dataset["root"] / split
            if not split_dir.exists():
                continue
            for class_dir in sorted((path for path in split_dir.iterdir() if path.is_dir()), key=lambda path: path.name):
                label = class_dir.name.upper()
                for image_path in sorted(path for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES):
                    relative_name = image_path.relative_to(class_dir).as_posix()
                    stat = image_path.stat()
                    binary_label = "NORMAL" if label == "NORMAL" else "ABNORMAL"
                    task_records["binary_normal_abnormal"].append(
                        DatasetRecord(
                            source_dataset=dataset["name"],
                            split=split,
                            source_label=label,
                            normalized_label=binary_label,
                            source_path=image_path,
                            relative_name=relative_name,
                            size_bytes=stat.st_size,
                        )
                    )
                    if dataset["name"] == "xiongbu_image_split":
                        task_records["binary_normal_abnormal_xiongbu"].append(
                            DatasetRecord(
                                source_dataset=dataset["name"],
                                split=split,
                                source_label=label,
                                normalized_label=binary_label,
                                source_path=image_path,
                                relative_name=relative_name,
                                size_bytes=stat.st_size,
                            )
                        )
                    if label in {"NORMAL", "PNEUMONIA", "COVID19"}:
                        task_records["triage_3class"].append(
                            DatasetRecord(
                                source_dataset=dataset["name"],
                                split=split,
                                source_label=label,
                                normalized_label=label,
                                source_path=image_path,
                                relative_name=relative_name,
                                size_bytes=stat.st_size,
                            )
                        )
                        if dataset["name"] == "xiongbu_image_split":
                            task_records["triage_3class_xiongbu"].append(
                                DatasetRecord(
                                    source_dataset=dataset["name"],
                                    split=split,
                                    source_label=label,
                                    normalized_label=label,
                                    source_path=image_path,
                                    relative_name=relative_name,
                                    size_bytes=stat.st_size,
                                )
                            )
    return task_records


def _analyze_z_datasets(z_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(z_root.iterdir(), key=lambda item: item.name.lower()):
        if not path.exists():
            continue
        dataset_type = _infer_dataset_type(path) if path.is_dir() else "file"
        size_bytes = _dir_size_bytes(path) if path.is_dir() else path.stat().st_size
        rows.append(
            {
                "name": path.name,
                "path": str(path),
                "type": dataset_type,
                "size_bytes": size_bytes,
                "size_gb": round(size_bytes / (1024**3), 3),
            }
        )
    rows.sort(key=lambda item: item["size_bytes"], reverse=True)
    return rows


def _copy_records(
    *,
    records: list[DatasetRecord],
    destination_root: Path,
    workers: int,
) -> dict[str, Any]:
    destination_root.mkdir(parents=True, exist_ok=True)
    hashed: list[tuple[DatasetRecord, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for record, digest in zip(records, executor.map(lambda item: _sha1_file(item.source_path), records)):
            hashed.append((record, digest))
    seen_hashes: dict[tuple[str, str, str], str] = {}
    lock = Lock()
    copied = 0
    skipped_duplicates = 0
    bytes_written = 0
    manifest_rows: list[dict[str, Any]] = []

    def write_one(item: tuple[DatasetRecord, str]) -> dict[str, Any] | None:
        nonlocal copied, skipped_duplicates, bytes_written
        record, digest = item
        key = (record.split, record.normalized_label, digest)
        with lock:
            if key in seen_hashes:
                skipped_duplicates += 1
                return None
            seen_hashes[key] = str(record.source_path)
        target_dir = destination_root / record.split / record.normalized_label
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{record.source_dataset}__{digest[:12]}{record.source_path.suffix.lower()}"
        if not target_path.exists():
            shutil.copy2(record.source_path, target_path)
        with lock:
            copied += 1
            bytes_written += record.size_bytes
        return {
            "source_dataset": record.source_dataset,
            "split": record.split,
            "source_label": record.source_label,
            "normalized_label": record.normalized_label,
            "source_path": str(record.source_path),
            "target_path": str(target_path),
            "sha1": digest,
            "size_bytes": record.size_bytes,
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for row in executor.map(write_one, hashed):
            if row is not None:
                manifest_rows.append(row)
    split_counts: dict[str, dict[str, int]] = {}
    for row in manifest_rows:
        split_counts.setdefault(row["split"], {})
        split_counts[row["split"]].setdefault(row["normalized_label"], 0)
        split_counts[row["split"]][row["normalized_label"]] += 1
    return {
        "destination_root": str(destination_root),
        "source_count": len(records),
        "copied_count": copied,
        "skipped_duplicates": skipped_duplicates,
        "bytes_written": bytes_written,
        "split_counts": split_counts,
        "files": manifest_rows,
    }


def _snapshot_dataset_root(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for path in sorted((item for item in root.iterdir() if item.is_dir()), key=lambda item: item.name.lower()):
        file_count = 0
        size_bytes = 0
        for file_path in path.rglob("*"):
            if file_path.is_file():
                try:
                    file_count += 1
                    size_bytes += file_path.stat().st_size
                except OSError:
                    continue
        rows.append(
            {
                "name": path.name,
                "path": str(path),
                "file_count": file_count,
                "size_bytes": size_bytes,
                "size_gb": round(size_bytes / (1024**3), 3),
                "version_token": _hash_text(f"{path.name}|{file_count}|{size_bytes}")[:12],
            }
        )
    return rows


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    shutil.copytree(src, dst, dirs_exist_ok=True)


def _copy_or_move_dataset(src: Path, dst: Path, mode: str) -> dict[str, Any]:
    before_files = 0
    before_bytes = 0
    for file_path in src.rglob("*"):
        if file_path.is_file():
            before_files += 1
            before_bytes += file_path.stat().st_size
    existing_target_files = 0
    existing_target_bytes = 0
    if dst.exists():
        for file_path in dst.rglob("*"):
            if file_path.is_file():
                existing_target_files += 1
                existing_target_bytes += file_path.stat().st_size
    skipped_copy = False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if existing_target_files == before_files and existing_target_bytes == before_bytes and before_files > 0:
        skipped_copy = True
    else:
        _copy_tree(src, dst)
    after_files = 0
    after_bytes = 0
    for file_path in dst.rglob("*"):
        if file_path.is_file():
            after_files += 1
            after_bytes += file_path.stat().st_size
    deleted_source = False
    if mode == "move" and before_files == after_files and before_bytes == after_bytes:
        shutil.rmtree(src)
        deleted_source = True
    return {
        "source_path": str(src),
        "target_path": str(dst),
        "mode": mode,
        "source_file_count": before_files,
        "source_size_bytes": before_bytes,
        "target_file_count": after_files,
        "target_size_bytes": after_bytes,
        "deleted_source": deleted_source,
        "skipped_copy": skipped_copy,
    }


def _collect_from_split_dirs(dataset_name: str, root: Path) -> list[ClassificationSample]:
    samples: list[ClassificationSample] = []
    for split_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda item: item.name.lower()):
        split = _normalize_split(split_dir.name)
        if split is None:
            continue
        for class_dir in sorted((path for path in split_dir.iterdir() if path.is_dir()), key=lambda item: item.name.lower()):
            normalized_label = _normalize_label(class_dir.name)
            for image_path in sorted(path for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES):
                samples.append(
                    ClassificationSample(
                        source_dataset=dataset_name,
                        source_path=image_path,
                        source_label=class_dir.name,
                        normalized_label=normalized_label,
                        split=split,
                        relative_name=image_path.relative_to(root).as_posix(),
                        size_bytes=image_path.stat().st_size,
                    )
                )
    return samples


def _collect_from_class_dirs(dataset_name: str, root: Path) -> list[ClassificationSample]:
    samples: list[ClassificationSample] = []
    for class_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda item: item.name.lower()):
        normalized_label = _normalize_label(class_dir.name)
        for image_path in sorted(path for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES):
            samples.append(
                ClassificationSample(
                    source_dataset=dataset_name,
                    source_path=image_path,
                    source_label=class_dir.name,
                    normalized_label=normalized_label,
                    split=None,
                    relative_name=image_path.relative_to(root).as_posix(),
                    size_bytes=image_path.stat().st_size,
                )
            )
    return samples


def _archive_binary_label(row: dict[str, str], disease_columns: list[str]) -> str | None:
    no_finding = row.get("No Finding", "").strip()
    if no_finding == "1.0":
        return "NORMAL"
    for column in disease_columns:
        if row.get(column, "").strip() == "1.0":
            return "ABNORMAL"
    return None


def _collect_archive_binary(root: Path, dataset_name: str) -> list[ClassificationSample]:
    samples: list[ClassificationSample] = []
    disease_columns = [
        "Enlarged Cardiomediastinum",
        "Cardiomegaly",
        "Lung Opacity",
        "Lung Lesion",
        "Edema",
        "Consolidation",
        "Pneumonia",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
        "Pleural Other",
        "Fracture",
        "Support Devices",
    ]
    for csv_name, split_name in (("train.csv", "train"), ("valid.csv", "val")):
        csv_path = root / csv_name
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                label = _archive_binary_label(row, disease_columns)
                if label is None:
                    continue
                relative = row["Path"].replace("CheXpert-v1.0-small/", "")
                image_path = root / relative
                if not image_path.exists():
                    continue
                samples.append(
                    ClassificationSample(
                        source_dataset=dataset_name,
                        source_path=image_path,
                        source_label=label,
                        normalized_label=label,
                        split=split_name,
                        relative_name=relative.replace("\\", "/"),
                        size_bytes=image_path.stat().st_size,
                    )
                )
    return samples


def _archive_label_columns() -> list[str]:
    return [
        "No Finding",
        "Enlarged Cardiomediastinum",
        "Cardiomegaly",
        "Lung Opacity",
        "Lung Lesion",
        "Edema",
        "Consolidation",
        "Pneumonia",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
        "Pleural Other",
        "Fracture",
        "Support Devices",
    ]


def _parse_label_list(raw: str) -> list[str]:
    text = raw.strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        parsed = [text]
    if isinstance(parsed, str):
        values = [parsed]
    elif isinstance(parsed, (list, tuple, set)):
        values = [str(item) for item in parsed]
    else:
        values = [str(parsed)]
    cleaned = [value.strip() for value in values if str(value).strip()]
    return cleaned


def _padchest_binary_label(labels: list[str]) -> tuple[str | None, str]:
    lowered = {label.strip().lower() for label in labels if label.strip()}
    if not lowered:
        return None, ""
    if lowered == {"normal"}:
        return "NORMAL", "normal"
    filtered = [label for label in labels if label.strip() and label.strip().lower() not in {"normal", "exclude"}]
    if not filtered:
        return None, ""
    primary_label = filtered[0]
    return "ABNORMAL", primary_label


def _collect_padchest_binary(root: Path, dataset_name: str) -> list[ClassificationSample]:
    metadata_path = root / "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv"
    if not metadata_path.exists():
        return []
    samples: list[ClassificationSample] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_id = row.get("ImageID", "").strip()
            image_dir = row.get("ImageDir", "").strip()
            if not image_id or not image_dir:
                continue
            labels = _parse_label_list(row.get("Labels", ""))
            normalized_label, source_label = _padchest_binary_label(labels)
            if normalized_label is None:
                continue
            image_path = root / image_dir / image_id
            if not image_path.exists():
                continue
            split_key = row.get("StudyID", "").strip() or row.get("PatientID", "").strip() or f"{image_dir}/{image_id}"
            samples.append(
                ClassificationSample(
                    source_dataset=dataset_name,
                    source_path=image_path,
                    source_label=source_label,
                    normalized_label=normalized_label,
                    split=_choose_split(f"{dataset_name}|{split_key}"),
                    relative_name=f"{split_key}/{image_id}",
                    size_bytes=image_path.stat().st_size,
                )
            )
    return samples


def _scan_image_files(root: Path) -> dict[str, Path]:
    rows: dict[str, Path] = {}
    if not root.exists():
        return rows
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            rows[path.name] = path
    return rows


def _assign_group_splits(dataset_name: str, group_keys: list[str]) -> dict[str, str]:
    unique_keys = sorted({key.strip() or "UNKNOWN" for key in group_keys})
    assignments = {key: _choose_split(f"{dataset_name}|{key}") for key in unique_keys}
    counts = {split: 0 for split in SPLIT_NAMES}
    for split in assignments.values():
        counts[split] += 1
    for missing_split in SPLIT_NAMES:
        if counts[missing_split] > 0 or not unique_keys:
            continue
        donor_split = max(SPLIT_NAMES, key=lambda split: counts[split])
        for key in unique_keys:
            if assignments[key] == donor_split:
                assignments[key] = missing_split
                counts[donor_split] -= 1
                counts[missing_split] += 1
                break
    return assignments


def _legacy_archive_filename(relative_name: str, suffix: str) -> str:
    stable_hash = _hash_text(f"archive_binary_normal_abnormal|{relative_name}")[:12]
    return f"archive_binary_normal_abnormal__{stable_hash}{suffix.lower()}"


def _legacy_padchest_filename(relative_name: str, suffix: str) -> str:
    stable_hash = _hash_text(f"bimcv_padchest_binary_normal_abnormal|{relative_name}")[:12]
    return f"bimcv_padchest_binary_normal_abnormal__{stable_hash}{suffix.lower()}"


def _normalize_padchest_multilabels(labels: list[str]) -> tuple[list[str], list[str]]:
    filtered: list[str] = []
    for label in labels:
        raw = label.strip()
        lowered = raw.lower()
        if not raw or lowered in {"exclude", "nan"}:
            continue
        filtered.append(raw)
    has_non_normal = any(label.lower() != "normal" for label in filtered)
    if has_non_normal:
        filtered = [label for label in filtered if label.lower() != "normal"]
    normalized = sorted({_normalize_label(label) for label in filtered})
    return filtered, normalized


def _collect_archive_multilabel_rows(z_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for csv_name in ("train.csv", "valid.csv"):
        csv_path = z_root / csv_name
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                relative = row.get("Path", "").replace("CheXpert-v1.0-small/", "").replace("\\", "/").strip()
                if not relative:
                    continue
                source_path = z_root / relative
                parts = Path(relative).parts
                patient_id = parts[1] if len(parts) > 1 else "UNKNOWN"
                study_id = parts[2] if len(parts) > 2 else patient_id
                positive_labels: list[str] = []
                uncertain_labels: list[str] = []
                for column in _archive_label_columns():
                    value = row.get(column, "").strip()
                    normalized = _normalize_label(column)
                    if value == "1.0":
                        positive_labels.append(normalized)
                    elif value == "-1.0":
                        uncertain_labels.append(normalized)
                if not positive_labels and not uncertain_labels:
                    continue
                rows.append(
                    {
                        "dataset_name": "archive_binary_normal_abnormal",
                        "legacy_filename": _legacy_archive_filename(relative, source_path.suffix),
                        "target_filename": _legacy_archive_filename(relative, source_path.suffix),
                        "source_path": source_path,
                        "relative_source": relative,
                        "patient_id": patient_id,
                        "study_id": study_id,
                        "positive_labels": sorted(set(positive_labels)),
                        "uncertain_labels": sorted(set(uncertain_labels)),
                        "raw_labels": sorted(
                            {
                                column
                                for column in _archive_label_columns()
                                if row.get(column, "").strip() in {"1.0", "-1.0"}
                            }
                        ),
                        "metadata": {
                            "source_csv": csv_name,
                            "source_split": parts[0] if parts else "",
                            "sex": row.get("Sex", "").strip(),
                            "age": row.get("Age", "").strip(),
                            "frontal_lateral": row.get("Frontal/Lateral", "").strip(),
                            "ap_pa": row.get("AP/PA", "").strip(),
                        },
                    }
                )
    return rows


def _collect_padchest_multilabel_rows(z_root: Path) -> list[dict[str, Any]]:
    metadata_path = z_root / "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv"
    if not metadata_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_id = row.get("ImageID", "").strip()
            image_dir = row.get("ImageDir", "").strip()
            patient_id = row.get("PatientID", "").strip()
            if not image_id or not image_dir or not patient_id:
                continue
            raw_labels, normalized_labels = _normalize_padchest_multilabels(_parse_label_list(row.get("Labels", "")))
            if not normalized_labels:
                continue
            source_path = z_root / image_dir / image_id
            study_id = row.get("StudyID", "").strip() or patient_id
            legacy_relative = f"{study_id}/{image_id}"
            rows.append(
                {
                    "dataset_name": "bimcv_padchest_binary_normal_abnormal",
                    "legacy_filename": _legacy_padchest_filename(legacy_relative, source_path.suffix),
                    "target_filename": _legacy_padchest_filename(legacy_relative, source_path.suffix),
                    "source_path": source_path,
                    "relative_source": f"{image_dir}/{image_id}",
                    "patient_id": patient_id,
                    "study_id": study_id,
                    "positive_labels": normalized_labels,
                    "uncertain_labels": [],
                    "raw_labels": raw_labels,
                    "metadata": {
                        "image_id": image_id,
                        "image_dir": image_dir,
                        "projection": row.get("Projection", "").strip(),
                        "view_position_dicom": row.get("ViewPosition_DICOM", "").strip(),
                        "patient_sex_dicom": row.get("PatientSex_DICOM", "").strip(),
                        "patient_birth": row.get("PatientBirth", "").strip(),
                        "study_date_dicom": row.get("StudyDate_DICOM", "").strip(),
                        "method_label": row.get("MethodLabel", "").strip(),
                        "localizations": row.get("Localizations", "").strip(),
                        "report_id": row.get("ReportID", "").strip(),
                    },
                }
            )
    return rows


def _parse_delimited_labels(raw: str, delimiter: str = "|") -> list[str]:
    values = [part.strip() for part in raw.split(delimiter)]
    return [value for value in values if value]


def _copy_from_records(
    *,
    dataset_name: str,
    records: list[dict[str, Any]],
    destination_root: Path,
    patient_group_field: str,
) -> dict[str, Any]:
    destination_root.mkdir(parents=True, exist_ok=True)
    split_assignments = _assign_group_splits(
        dataset_name,
        [str(row["group_fields"].get(patient_group_field, "UNKNOWN")) for row in records],
    )
    manifest_rows: list[dict[str, Any]] = []
    split_label_counts: dict[str, dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    split_patient_ids: dict[str, set[str]] = {split: set() for split in SPLIT_NAMES}
    missing_files: list[str] = []
    copied_file_count = 0
    total_size_bytes = 0
    for row in records:
        patient_key = str(row["group_fields"].get(patient_group_field, "UNKNOWN")).strip() or "UNKNOWN"
        split = split_assignments[patient_key]
        source_path = Path(row["source_path"])
        if not source_path.exists():
            missing_files.append(str(row.get("relative_source") or source_path))
            continue
        target_path = destination_root / "images" / split / str(row["target_filename"])
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if not target_path.exists():
            shutil.copy2(source_path, target_path)
            copied_file_count += 1
        file_size = target_path.stat().st_size
        total_size_bytes += file_size
        labels = sorted(set([*row["positive_labels"], *row["uncertain_labels"]]))
        manifest_row = {
            "split": split,
            "file_name": target_path.name,
            "relative_image_path": target_path.relative_to(destination_root).as_posix(),
            "source_path": str(source_path),
            "relative_source": str(row.get("relative_source") or source_path.name),
            "positive_labels_json": json.dumps(row["positive_labels"], ensure_ascii=False),
            "uncertain_labels_json": json.dumps(row["uncertain_labels"], ensure_ascii=False),
            "all_labels_json": json.dumps(labels, ensure_ascii=False),
            "raw_labels_json": json.dumps(row["raw_labels"], ensure_ascii=False),
        }
        for key, value in row["group_fields"].items():
            manifest_row[key] = str(value)
        for key, value in row["metadata"].items():
            manifest_row[key] = value
        manifest_rows.append(manifest_row)
        split_patient_ids[split].add(patient_key)
        for label in labels:
            split_label_counts[split].setdefault(label, 0)
            split_label_counts[split][label] += 1
    label_vocab = sorted({label for row in records for label in [*row["positive_labels"], *row["uncertain_labels"]]})
    base_fields = [
        "split",
        "file_name",
        "relative_image_path",
        "source_path",
        "relative_source",
        "positive_labels_json",
        "uncertain_labels_json",
        "all_labels_json",
        "raw_labels_json",
    ]
    extra_fields = sorted({key for row in manifest_rows for key in row.keys() if key not in base_fields})
    fieldnames = [*base_fields, *extra_fields]
    manifest_rows.sort(key=lambda item: (item["split"], item.get(patient_group_field, ""), item["file_name"]))
    _write_csv(destination_root / "manifest_all.csv", manifest_rows, fieldnames)
    for split in SPLIT_NAMES:
        split_rows = [row for row in manifest_rows if row["split"] == split]
        _write_csv(destination_root / "splits" / f"{split}.csv", split_rows, fieldnames)
    dataset_info = {
        "dataset_name": dataset_name,
        "dataset_format": "multilabel_grouped",
        "destination_root": str(destination_root),
        "patient_group_field": patient_group_field,
        "split_strategy": f"stable_hash_by_{patient_group_field}_70_15_15",
        "sample_count": len(manifest_rows),
        "patient_count": len({patient_id for values in split_patient_ids.values() for patient_id in values}),
        "source_size_bytes": total_size_bytes,
        "source_size_gb": round(total_size_bytes / (1024**3), 3),
        "label_count": len(label_vocab),
        "labels": label_vocab,
        "split_patient_counts": {split: len(split_patient_ids[split]) for split in SPLIT_NAMES},
        "split_sample_counts": {
            split: len([row for row in manifest_rows if row["split"] == split]) for split in SPLIT_NAMES
        },
        "split_counts": split_label_counts,
        "split_label_counts": split_label_counts,
        "copied_file_count": copied_file_count,
        "missing_file_count": len(missing_files),
        "missing_files_preview": missing_files[:20],
    }
    _write_json(destination_root / "dataset_info.json", dataset_info)
    return dataset_info


def _write_from_parquet_records(
    *,
    dataset_name: str,
    destination_root: Path,
    patient_group_field: str,
    grouped_rows: list[dict[str, Any]],
    image_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    destination_root.mkdir(parents=True, exist_ok=True)
    split_assignments = _assign_group_splits(
        dataset_name,
        [str(row["group_fields"].get(patient_group_field, "UNKNOWN")) for row in grouped_rows],
    )
    split_label_counts: dict[str, dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    split_patient_ids: dict[str, set[str]] = {split: set() for split in SPLIT_NAMES}
    manifest_rows: list[dict[str, Any]] = []
    missing_files: list[str] = []
    written_file_count = 0
    total_size_bytes = 0
    for row in grouped_rows:
        patient_key = str(row["group_fields"].get(patient_group_field, "UNKNOWN")).strip() or "UNKNOWN"
        split = split_assignments[patient_key]
        image_payload = image_lookup.get(str(row["record_key"]))
        if image_payload is None:
            missing_files.append(str(row["record_key"]))
            continue
        target_path = destination_root / "images" / split / str(row["target_filename"])
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if not target_path.exists():
            target_path.write_bytes(image_payload["bytes"])
            written_file_count += 1
        file_size = target_path.stat().st_size
        total_size_bytes += file_size
        labels = sorted(set([*row["positive_labels"], *row["uncertain_labels"]]))
        manifest_row = {
            "split": split,
            "file_name": target_path.name,
            "relative_image_path": target_path.relative_to(destination_root).as_posix(),
            "source_path": str(row["record_key"]),
            "relative_source": str(row["relative_source"]),
            "positive_labels_json": json.dumps(row["positive_labels"], ensure_ascii=False),
            "uncertain_labels_json": json.dumps(row["uncertain_labels"], ensure_ascii=False),
            "all_labels_json": json.dumps(labels, ensure_ascii=False),
            "raw_labels_json": json.dumps(row["raw_labels"], ensure_ascii=False),
        }
        for key, value in row["group_fields"].items():
            manifest_row[key] = str(value)
        for key, value in row["metadata"].items():
            manifest_row[key] = value
        manifest_rows.append(manifest_row)
        split_patient_ids[split].add(patient_key)
        for label in labels:
            split_label_counts[split].setdefault(label, 0)
            split_label_counts[split][label] += 1
    label_vocab = sorted({label for row in grouped_rows for label in [*row["positive_labels"], *row["uncertain_labels"]]})
    base_fields = [
        "split",
        "file_name",
        "relative_image_path",
        "source_path",
        "relative_source",
        "positive_labels_json",
        "uncertain_labels_json",
        "all_labels_json",
        "raw_labels_json",
    ]
    extra_fields = sorted({key for row in manifest_rows for key in row.keys() if key not in base_fields})
    fieldnames = [*base_fields, *extra_fields]
    manifest_rows.sort(key=lambda item: (item["split"], item.get(patient_group_field, ""), item["file_name"]))
    _write_csv(destination_root / "manifest_all.csv", manifest_rows, fieldnames)
    for split in SPLIT_NAMES:
        split_rows = [row for row in manifest_rows if row["split"] == split]
        _write_csv(destination_root / "splits" / f"{split}.csv", split_rows, fieldnames)
    dataset_info = {
        "dataset_name": dataset_name,
        "dataset_format": "multilabel_grouped",
        "destination_root": str(destination_root),
        "patient_group_field": patient_group_field,
        "split_strategy": f"stable_hash_by_{patient_group_field}_70_15_15",
        "sample_count": len(manifest_rows),
        "patient_count": len({patient_id for values in split_patient_ids.values() for patient_id in values}),
        "source_size_bytes": total_size_bytes,
        "source_size_gb": round(total_size_bytes / (1024**3), 3),
        "label_count": len(label_vocab),
        "labels": label_vocab,
        "split_patient_counts": {split: len(split_patient_ids[split]) for split in SPLIT_NAMES},
        "split_sample_counts": {
            split: len([row for row in manifest_rows if row["split"] == split]) for split in SPLIT_NAMES
        },
        "split_counts": split_label_counts,
        "split_label_counts": split_label_counts,
        "written_file_count": written_file_count,
        "missing_file_count": len(missing_files),
        "missing_files_preview": missing_files[:20],
    }
    _write_json(destination_root / "dataset_info.json", dataset_info)
    return dataset_info


def _collect_chestxray14_multilabel_rows(root: Path) -> list[dict[str, Any]]:
    data_root = root / "data"
    images_root = data_root / "images"
    metadata_path = data_root / "Data_Entry_2017_v2020.csv"
    if not images_root.exists() or not metadata_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_name = row.get("Image Index", "").strip()
            patient_id = row.get("Patient ID", "").strip()
            if not image_name or not patient_id:
                continue
            raw_labels = _parse_delimited_labels(row.get("Finding Labels", ""))
            normalized_labels = sorted({_normalize_label(label) for label in raw_labels if label})
            if not normalized_labels:
                continue
            source_path = images_root / image_name
            rows.append(
                {
                    "record_key": image_name,
                    "target_filename": f"chestxray14__{_hash_text(image_name)[:12]}{source_path.suffix.lower()}",
                    "source_path": source_path,
                    "relative_source": image_name,
                    "positive_labels": normalized_labels,
                    "uncertain_labels": [],
                    "raw_labels": raw_labels,
                    "group_fields": {
                        "patient_id": patient_id,
                        "followup": row.get("Follow-up #", "").strip(),
                    },
                    "metadata": {
                        "patient_age": row.get("Patient Age", "").strip(),
                        "patient_gender": row.get("Patient Gender", "").strip(),
                        "view_position": row.get("View Position", "").strip(),
                    },
                }
            )
    return rows


def _collect_nlmcxr_multilabel_rows(root: Path) -> list[dict[str, Any]]:
    reports_root = root / "ecgen-radiology"
    images_root = root / "NLMCXR_png"
    if not reports_root.exists() or not images_root.exists():
        return []
    import xml.etree.ElementTree as ET

    rows: list[dict[str, Any]] = []
    for xml_path in sorted(reports_root.glob("*.xml"), key=lambda item: item.name):
        try:
            xml_root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue
        case_id = (xml_root.findtext(".//uId") or xml_path.stem).strip()
        iuxr_id = (xml_root.findtext(".//IUXRId") or case_id).strip()
        raw_labels = [
            element.text.strip()
            for element in xml_root.findall(".//MeSH//major")
            if element.text and element.text.strip()
        ]
        normalized_labels = sorted({_normalize_label(label) for label in raw_labels if label})
        if not normalized_labels:
            continue
        for parent in xml_root.findall(".//parentImage"):
            image_id = (parent.attrib.get("id") or "").strip()
            if not image_id:
                continue
            source_path = images_root / f"{image_id}.png"
            rows.append(
                {
                    "record_key": image_id,
                    "target_filename": f"nlmcxr__{_hash_text(image_id)[:12]}.png",
                    "source_path": source_path,
                    "relative_source": image_id,
                    "positive_labels": normalized_labels,
                    "uncertain_labels": [],
                    "raw_labels": raw_labels,
                    "group_fields": {
                        "patient_id": iuxr_id,
                        "case_id": case_id,
                    },
                    "metadata": {
                        "xml_path": str(xml_path),
                    },
                }
            )
    return rows


def _collect_chexpert_parquet_rows(root: Path) -> list[dict[str, Any]]:
    parquet_paths = sorted(root.glob("train-*.parquet")) + sorted(root.glob("validation-*.parquet"))
    if not parquet_paths:
        return []
    import pyarrow.parquet as pq

    label_columns = _archive_label_columns()
    rows: list[dict[str, Any]] = []
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            batch_size=256,
            columns=["Path", *label_columns],
        ):
            for row in batch.to_pylist():
                relative = str(row.get("Path") or "").replace("\\", "/").strip()
                if not relative:
                    continue
                parts = Path(relative).parts
                patient_id = parts[1] if len(parts) > 1 else "UNKNOWN"
                study_id = parts[2] if len(parts) > 2 else patient_id
                positive_labels: list[str] = []
                uncertain_labels: list[str] = []
                raw_labels: list[str] = []
                for column in label_columns:
                    value = row.get(column)
                    if value == 1:
                        positive_labels.append(_normalize_label(column))
                        raw_labels.append(column)
                    elif value == -1:
                        uncertain_labels.append(_normalize_label(column))
                        raw_labels.append(column)
                if not positive_labels and not uncertain_labels:
                    continue
                suffix = Path(relative).suffix.lower() or ".jpg"
                rows.append(
                    {
                        "record_key": relative,
                        "target_filename": f"chexpert_multilabel__{_hash_text(relative)[:12]}{suffix}",
                        "relative_source": relative,
                        "positive_labels": sorted(set(positive_labels)),
                        "uncertain_labels": sorted(set(uncertain_labels)),
                        "raw_labels": raw_labels,
                        "group_fields": {
                            "patient_id": patient_id,
                            "study_id": study_id,
                        },
                        "metadata": {
                            "parquet_source": parquet_path.name,
                        },
                    }
                )
    return rows


def _collect_pneumonia_multimodal_rows(root: Path) -> list[dict[str, Any]]:
    parquet_paths = sorted(root.glob("*.parquet"))
    if not parquet_paths:
        return []
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        row_number = 0
        for batch in parquet_file.iter_batches(batch_size=256, columns=["age", "sexo", "label"]):
            for row in batch.to_pylist():
                label_value = row.get("label")
                normalized_label = "PNEUMONIA" if label_value == 1 else "NORMAL"
                relative = f"{parquet_path.stem}_{row_number:07d}"
                rows.append(
                    {
                        "record_key": relative,
                        "target_filename": f"pneumonia_multimodal__{_hash_text(relative)[:12]}.png",
                        "relative_source": relative,
                        "positive_labels": [normalized_label],
                        "uncertain_labels": [],
                        "raw_labels": [str(label_value)],
                        "group_fields": {
                            "patient_id": relative,
                        },
                        "metadata": {
                            "parquet_source": parquet_path.name,
                            "age": row.get("age"),
                            "sexo": row.get("sexo"),
                        },
                    }
                )
                row_number += 1
    return rows


def _materialize_chexpert_parquet_dataset(
    *,
    dataset_name: str,
    source_root: Path,
    destination_root: Path,
) -> dict[str, Any]:
    rows = _collect_chexpert_parquet_rows(source_root)
    if not rows:
        return {}
    import pyarrow.parquet as pq

    destination_root.mkdir(parents=True, exist_ok=True)
    split_assignments = _assign_group_splits(
        dataset_name,
        [str(row["group_fields"].get("patient_id", "UNKNOWN")) for row in rows],
    )
    row_lookup = {str(row["record_key"]): row for row in rows}
    split_label_counts: dict[str, dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    split_patient_ids: dict[str, set[str]] = {split: set() for split in SPLIT_NAMES}
    manifest_rows: list[dict[str, Any]] = []
    missing_files: list[str] = []
    written_file_count = 0
    total_size_bytes = 0
    parquet_paths = sorted(source_root.glob("train-*.parquet")) + sorted(source_root.glob("validation-*.parquet"))
    for parquet_path in parquet_paths:
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(batch_size=256, columns=["Path", "image"]):
            for payload in batch.to_pylist():
                relative = str(payload.get("Path") or "").replace("\\", "/").strip()
                row = row_lookup.get(relative)
                if row is None:
                    continue
                patient_key = str(row["group_fields"].get("patient_id", "UNKNOWN")).strip() or "UNKNOWN"
                split = split_assignments[patient_key]
                image_payload = payload.get("image") or {}
                image_bytes = image_payload.get("bytes")
                if image_bytes is None:
                    missing_files.append(relative)
                    continue
                target_path = destination_root / "images" / split / str(row["target_filename"])
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if not target_path.exists():
                    target_path.write_bytes(bytes(image_bytes))
                    written_file_count += 1
                file_size = target_path.stat().st_size
                total_size_bytes += file_size
                labels = sorted(set([*row["positive_labels"], *row["uncertain_labels"]]))
                manifest_row = {
                    "split": split,
                    "file_name": target_path.name,
                    "relative_image_path": target_path.relative_to(destination_root).as_posix(),
                    "source_path": relative,
                    "relative_source": str(row["relative_source"]),
                    "positive_labels_json": json.dumps(row["positive_labels"], ensure_ascii=False),
                    "uncertain_labels_json": json.dumps(row["uncertain_labels"], ensure_ascii=False),
                    "all_labels_json": json.dumps(labels, ensure_ascii=False),
                    "raw_labels_json": json.dumps(row["raw_labels"], ensure_ascii=False),
                }
                for key, value in row["group_fields"].items():
                    manifest_row[key] = str(value)
                for key, value in row["metadata"].items():
                    manifest_row[key] = value
                manifest_rows.append(manifest_row)
                split_patient_ids[split].add(patient_key)
                for label in labels:
                    split_label_counts[split].setdefault(label, 0)
                    split_label_counts[split][label] += 1
    label_vocab = sorted({label for row in rows for label in [*row["positive_labels"], *row["uncertain_labels"]]})
    base_fields = [
        "split",
        "file_name",
        "relative_image_path",
        "source_path",
        "relative_source",
        "positive_labels_json",
        "uncertain_labels_json",
        "all_labels_json",
        "raw_labels_json",
    ]
    extra_fields = sorted({key for row in manifest_rows for key in row.keys() if key not in base_fields})
    fieldnames = [*base_fields, *extra_fields]
    manifest_rows.sort(key=lambda item: (item["split"], item.get("patient_id", ""), item["file_name"]))
    _write_csv(destination_root / "manifest_all.csv", manifest_rows, fieldnames)
    for split in SPLIT_NAMES:
        split_rows = [row for row in manifest_rows if row["split"] == split]
        _write_csv(destination_root / "splits" / f"{split}.csv", split_rows, fieldnames)
    dataset_info = {
        "dataset_name": dataset_name,
        "dataset_format": "multilabel_grouped",
        "destination_root": str(destination_root),
        "patient_group_field": "patient_id",
        "split_strategy": "stable_hash_by_patient_id_70_15_15",
        "sample_count": len(manifest_rows),
        "patient_count": len({patient_id for values in split_patient_ids.values() for patient_id in values}),
        "source_size_bytes": total_size_bytes,
        "source_size_gb": round(total_size_bytes / (1024**3), 3),
        "label_count": len(label_vocab),
        "labels": label_vocab,
        "split_patient_counts": {split: len(split_patient_ids[split]) for split in SPLIT_NAMES},
        "split_sample_counts": {
            split: len([row for row in manifest_rows if row["split"] == split]) for split in SPLIT_NAMES
        },
        "split_counts": split_label_counts,
        "split_label_counts": split_label_counts,
        "written_file_count": written_file_count,
        "missing_file_count": len(missing_files),
        "missing_files_preview": missing_files[:20],
    }
    _write_json(destination_root / "dataset_info.json", dataset_info)
    return dataset_info


def _materialize_pneumonia_multimodal_dataset(
    *,
    dataset_name: str,
    source_root: Path,
    destination_root: Path,
) -> dict[str, Any]:
    rows = _collect_pneumonia_multimodal_rows(source_root)
    if not rows:
        return {}
    import pyarrow.parquet as pq

    destination_root.mkdir(parents=True, exist_ok=True)
    split_assignments = _assign_group_splits(
        dataset_name,
        [str(row["group_fields"].get("patient_id", "UNKNOWN")) for row in rows],
    )
    row_lookup = {str(row["record_key"]): row for row in rows}
    split_label_counts: dict[str, dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    split_patient_ids: dict[str, set[str]] = {split: set() for split in SPLIT_NAMES}
    manifest_rows: list[dict[str, Any]] = []
    missing_files: list[str] = []
    written_file_count = 0
    total_size_bytes = 0
    for parquet_path in sorted(source_root.glob("*.parquet")):
        parquet_file = pq.ParquetFile(parquet_path)
        row_number = 0
        for batch in parquet_file.iter_batches(batch_size=256, columns=["image"]):
            for payload in batch.to_pylist():
                record_key = f"{parquet_path.stem}_{row_number:07d}"
                row = row_lookup.get(record_key)
                row_number += 1
                if row is None:
                    continue
                patient_key = str(row["group_fields"].get("patient_id", "UNKNOWN")).strip() or "UNKNOWN"
                split = split_assignments[patient_key]
                image_payload = payload.get("image") or {}
                image_bytes = image_payload.get("bytes")
                if image_bytes is None:
                    missing_files.append(record_key)
                    continue
                target_path = destination_root / "images" / split / str(row["target_filename"])
                target_path.parent.mkdir(parents=True, exist_ok=True)
                if not target_path.exists():
                    target_path.write_bytes(bytes(image_bytes))
                    written_file_count += 1
                file_size = target_path.stat().st_size
                total_size_bytes += file_size
                labels = sorted(set([*row["positive_labels"], *row["uncertain_labels"]]))
                manifest_row = {
                    "split": split,
                    "file_name": target_path.name,
                    "relative_image_path": target_path.relative_to(destination_root).as_posix(),
                    "source_path": record_key,
                    "relative_source": str(row["relative_source"]),
                    "positive_labels_json": json.dumps(row["positive_labels"], ensure_ascii=False),
                    "uncertain_labels_json": json.dumps(row["uncertain_labels"], ensure_ascii=False),
                    "all_labels_json": json.dumps(labels, ensure_ascii=False),
                    "raw_labels_json": json.dumps(row["raw_labels"], ensure_ascii=False),
                }
                for key, value in row["group_fields"].items():
                    manifest_row[key] = str(value)
                for key, value in row["metadata"].items():
                    manifest_row[key] = value
                manifest_rows.append(manifest_row)
                split_patient_ids[split].add(patient_key)
                for label in labels:
                    split_label_counts[split].setdefault(label, 0)
                    split_label_counts[split][label] += 1
    label_vocab = sorted({label for row in rows for label in [*row["positive_labels"], *row["uncertain_labels"]]})
    base_fields = [
        "split",
        "file_name",
        "relative_image_path",
        "source_path",
        "relative_source",
        "positive_labels_json",
        "uncertain_labels_json",
        "all_labels_json",
        "raw_labels_json",
    ]
    extra_fields = sorted({key for row in manifest_rows for key in row.keys() if key not in base_fields})
    fieldnames = [*base_fields, *extra_fields]
    manifest_rows.sort(key=lambda item: (item["split"], item.get("patient_id", ""), item["file_name"]))
    _write_csv(destination_root / "manifest_all.csv", manifest_rows, fieldnames)
    for split in SPLIT_NAMES:
        split_rows = [row for row in manifest_rows if row["split"] == split]
        _write_csv(destination_root / "splits" / f"{split}.csv", split_rows, fieldnames)
    dataset_info = {
        "dataset_name": dataset_name,
        "dataset_format": "multilabel_grouped",
        "destination_root": str(destination_root),
        "patient_group_field": "patient_id",
        "split_strategy": "stable_hash_by_patient_id_70_15_15",
        "sample_count": len(manifest_rows),
        "patient_count": len({patient_id for values in split_patient_ids.values() for patient_id in values}),
        "source_size_bytes": total_size_bytes,
        "source_size_gb": round(total_size_bytes / (1024**3), 3),
        "label_count": len(label_vocab),
        "labels": label_vocab,
        "split_patient_counts": {split: len(split_patient_ids[split]) for split in SPLIT_NAMES},
        "split_sample_counts": {
            split: len([row for row in manifest_rows if row["split"] == split]) for split in SPLIT_NAMES
        },
        "split_counts": split_label_counts,
        "split_label_counts": split_label_counts,
        "written_file_count": written_file_count,
        "missing_file_count": len(missing_files),
        "missing_files_preview": missing_files[:20],
    }
    _write_json(destination_root / "dataset_info.json", dataset_info)
    return dataset_info


def _materialize_multilabel_dataset_in_place(
    *,
    dataset_name: str,
    records: list[dict[str, Any]],
    destination_root: Path,
) -> dict[str, Any]:
    destination_root.mkdir(parents=True, exist_ok=True)
    existing_files = _scan_image_files(destination_root)
    split_assignments = _assign_group_splits(dataset_name, [str(row["patient_id"]) for row in records])
    manifest_rows: list[dict[str, Any]] = []
    split_label_counts: dict[str, dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    split_patient_ids: dict[str, set[str]] = {split: set() for split in SPLIT_NAMES}
    missing_files: list[str] = []
    moved_file_count = 0
    total_size_bytes = 0
    for row in records:
        patient_id = str(row["patient_id"]).strip() or "UNKNOWN"
        split = split_assignments[patient_id]
        current_path = existing_files.get(str(row["legacy_filename"]))
        if current_path is None:
            source_path = Path(row["source_path"])
            if source_path.exists():
                current_path = source_path
        if current_path is None:
            missing_files.append(str(row["relative_source"]))
            continue
        target_path = destination_root / "images" / split / str(row["target_filename"])
        target_path.parent.mkdir(parents=True, exist_ok=True)
        current_text = str(current_path.resolve()) if current_path.exists() else str(current_path)
        target_text = str(target_path.resolve()) if target_path.exists() else str(target_path)
        if current_text != target_text:
            if not target_path.exists():
                shutil.move(str(current_path), str(target_path))
                moved_file_count += 1
            current_path = target_path
        labels = sorted(set([*row["positive_labels"], *row["uncertain_labels"]]))
        relative_image_path = current_path.relative_to(destination_root).as_posix()
        total_size_bytes += current_path.stat().st_size
        manifest_row = {
            "split": split,
            "file_name": current_path.name,
            "relative_image_path": relative_image_path,
            "patient_id": patient_id,
            "study_id": str(row["study_id"]),
            "source_path": str(row["source_path"]),
            "relative_source": str(row["relative_source"]),
            "positive_labels_json": json.dumps(row["positive_labels"], ensure_ascii=False),
            "uncertain_labels_json": json.dumps(row["uncertain_labels"], ensure_ascii=False),
            "all_labels_json": json.dumps(labels, ensure_ascii=False),
            "raw_labels_json": json.dumps(row["raw_labels"], ensure_ascii=False),
        }
        for key, value in dict(row["metadata"]).items():
            manifest_row[key] = value
        manifest_rows.append(manifest_row)
        split_patient_ids[split].add(patient_id)
        for label in labels:
            split_label_counts[split].setdefault(label, 0)
            split_label_counts[split][label] += 1
    for stale_name in ("train", "val", "test"):
        stale_dir = destination_root / stale_name
        if stale_dir.exists():
            shutil.rmtree(stale_dir)
    label_vocab = sorted({label for row in records for label in [*row["positive_labels"], *row["uncertain_labels"]]})
    base_fields = [
        "split",
        "file_name",
        "relative_image_path",
        "patient_id",
        "study_id",
        "source_path",
        "relative_source",
        "positive_labels_json",
        "uncertain_labels_json",
        "all_labels_json",
        "raw_labels_json",
    ]
    extra_fields = sorted({key for row in manifest_rows for key in row.keys() if key not in base_fields})
    fieldnames = [*base_fields, *extra_fields]
    manifest_rows.sort(key=lambda item: (item["split"], item["patient_id"], item["file_name"]))
    _write_csv(destination_root / "manifest_all.csv", manifest_rows, fieldnames)
    for split in SPLIT_NAMES:
        split_rows = [row for row in manifest_rows if row["split"] == split]
        _write_csv(destination_root / "splits" / f"{split}.csv", split_rows, fieldnames)
    dataset_info = {
        "dataset_name": dataset_name,
        "dataset_format": "multilabel_patient_grouped",
        "destination_root": str(destination_root),
        "patient_group_field": "patient_id",
        "split_strategy": "stable_hash_by_patient_id_70_15_15",
        "sample_count": len(manifest_rows),
        "patient_count": len({patient_id for values in split_patient_ids.values() for patient_id in values}),
        "source_size_bytes": total_size_bytes,
        "source_size_gb": round(total_size_bytes / (1024**3), 3),
        "label_count": len(label_vocab),
        "labels": label_vocab,
        "split_patient_counts": {split: len(split_patient_ids[split]) for split in SPLIT_NAMES},
        "split_sample_counts": {
            split: len([row for row in manifest_rows if row["split"] == split]) for split in SPLIT_NAMES
        },
        "split_counts": split_label_counts,
        "split_label_counts": split_label_counts,
        "moved_file_count": moved_file_count,
        "missing_file_count": len(missing_files),
        "missing_files_preview": missing_files[:20],
    }
    _write_json(destination_root / "dataset_info.json", dataset_info)
    return dataset_info


def _covid_metadata_label(raw: str) -> str | None:
    text = raw.upper()
    if "COVID" in text:
        return "COVID19"
    if "SARS" in text:
        return "SARS"
    if "ARDS" in text:
        return "ARDS"
    if "PNEUMONIA" in text:
        return "PNEUMONIA"
    if "NO FINDING" in text or "NORMAL" in text:
        return "NORMAL"
    return None


def _collect_covid_metadata(root: Path, dataset_name: str) -> list[ClassificationSample]:
    metadata_path = root / "metadata.csv"
    image_root = root / "images"
    if not metadata_path.exists() or not image_root.exists():
        return []
    samples: list[ClassificationSample] = []
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("modality", "").strip().lower() != "x-ray":
                continue
            label = _covid_metadata_label(row.get("finding", ""))
            if label is None:
                continue
            folder = row.get("folder", "images").strip() or "images"
            filename = row.get("filename", "").strip()
            if not filename:
                continue
            image_path = root / folder / filename
            if not image_path.exists():
                image_path = image_root / filename
            if not image_path.exists():
                continue
            samples.append(
                ClassificationSample(
                    source_dataset=dataset_name,
                    source_path=image_path,
                    source_label=row.get("finding", label),
                    normalized_label=label,
                    split=None,
                    relative_name=image_path.relative_to(root).as_posix(),
                    size_bytes=image_path.stat().st_size,
                )
            )
    return samples


def _materialize_classification_dataset(
    *,
    dataset_name: str,
    samples: list[ClassificationSample],
    destination_root: Path,
    workers: int,
) -> dict[str, Any]:
    destination_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for sample in samples:
        split = _normalize_split(sample.split)
        if split is None:
            split = _choose_split(f"{dataset_name}|{sample.relative_name}")
        rows.append(
            {
                "sample": sample,
                "split": split,
                "stable_key": f"{dataset_name}|{sample.relative_name}",
            }
        )
    rows = _ensure_all_splits(rows)
    split_counts: dict[str, dict[str, int]] = {split: {} for split in SPLIT_NAMES}
    manifest_rows: list[dict[str, Any]] = []
    lock = Lock()

    def copy_one(row: dict[str, Any]) -> dict[str, Any]:
        sample = row["sample"]
        split = row["split"]
        label = sample.normalized_label
        stable_hash = _hash_text(f"{sample.source_dataset}|{sample.relative_name}")[:12]
        target_dir = destination_root / split / label
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{sample.source_dataset}__{stable_hash}{sample.source_path.suffix.lower()}"
        if not target_path.exists():
            shutil.copy2(sample.source_path, target_path)
        with lock:
            split_counts.setdefault(split, {})
            split_counts[split].setdefault(label, 0)
            split_counts[split][label] += 1
        return {
            "source_dataset": sample.source_dataset,
            "source_path": str(sample.source_path),
            "source_label": sample.source_label,
            "normalized_label": label,
            "split": split,
            "target_path": str(target_path),
            "size_bytes": sample.size_bytes,
        }

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for row in executor.map(copy_one, rows):
            manifest_rows.append(row)
    labels = sorted({row["normalized_label"] for row in manifest_rows})
    total_size_bytes = sum(row["size_bytes"] for row in manifest_rows)
    return {
        "dataset_name": dataset_name,
        "destination_root": str(destination_root),
        "sample_count": len(manifest_rows),
        "source_size_bytes": total_size_bytes,
        "source_size_gb": round(total_size_bytes / (1024**3), 3),
        "labels": labels,
        "split_counts": split_counts,
        "files": manifest_rows,
    }


def _default_text_sources(z_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    supported = [
        {
            "dataset_name": "archive_binary_normal_abnormal",
            "source_root": z_root / "archive",
            "kind": "archive_multilabel",
        },
        {
            "dataset_name": "bimcv_padchest_binary_normal_abnormal",
            "source_root": z_root / "BIMCV-PadChest-FULL",
            "kind": "padchest_multilabel",
        },
        {
            "dataset_name": "chest_xray",
            "source_root": z_root / "chest_xray",
            "kind": "split_dirs",
        },
        {
            "dataset_name": "xiongbu_image",
            "source_root": z_root / "xiongbu_image",
            "kind": "split_dirs",
        },
        {
            "dataset_name": "xiongbu_image_split",
            "source_root": z_root / "xiongbu_image_split",
            "kind": "split_dirs",
        },
        {
            "dataset_name": "chest_xray_covid_pneumonia_data",
            "source_root": z_root / "Chest X-ray (Covid-19 & Pneumonia)" / "Data",
            "kind": "split_dirs",
        },
        {
            "dataset_name": "x_ray_images_chest_xray",
            "source_root": z_root / "x-ray-images" / "data" / "chest_xray",
            "kind": "split_dirs",
        },
        {
            "dataset_name": "covid_pneumonia_normal_xray",
            "source_root": z_root / "Covid19-Pneumonia-Normal Chest X-Ray Images Dataset",
            "kind": "class_dirs",
        },
        {
            "dataset_name": "covid19_radiography_dataset",
            "source_root": z_root / "多种肺炎胸片数据集" / "COVID-19_Radiography_Dataset",
            "kind": "class_dirs",
        },
        {
            "dataset_name": "pneumonia_balanced_ct",
            "source_root": z_root / "肺炎CT扫描图像数据集" / "Pneumonia Balanced CT",
            "kind": "class_dirs",
        },
        {
            "dataset_name": "covid19_image_data_collection",
            "source_root": z_root / "COVID-19_Image_Data_Collection" / "data" / "covid-chestxray-dataset-master",
            "kind": "covid_metadata",
        },
        {
            "dataset_name": "chestxray14_multilabel",
            "source_root": z_root / "ChestX-ray14",
            "kind": "chestxray14_multilabel",
        },
        {
            "dataset_name": "nlmcxr_multilabel",
            "source_root": z_root / "NLMCXR",
            "kind": "nlmcxr_multilabel",
        },
        {
            "dataset_name": "chexpert_multilabel",
            "source_root": z_root / "chexpert",
            "kind": "chexpert_multilabel",
        },
        {
            "dataset_name": "pneumonia_multimodal",
            "source_root": z_root / "PneumoniaClassificationMultimodal",
            "kind": "pneumonia_multimodal",
        },
    ]
    unsupported = [
        {
            "dataset_name": "public_dataset_v3",
            "source_root": z_root / "public_dataset_v3",
            "reason": "当前为音频为主，不纳入本轮胸部图像分类集",
        },
    ]
    return supported, unsupported


def run_multilabel_upgrade(config: dict[str, Any]) -> dict[str, Any]:
    _configure_console_output()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = config["name"] or f"dataset_multilabel_upgrade_{timestamp}"
    run_dir = RUNS_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    z_root = Path(config["z_root"])
    text_output_root = Path(config["project_datasets_root"]) / str(config["text_output_dirname"])
    archive_root = text_output_root / "archive_binary_normal_abnormal"
    padchest_root = text_output_root / "bimcv_padchest_binary_normal_abnormal"
    print(
        json.dumps(
            {
                "stage": "multilabel_upgrade_started",
                "run_name": run_name,
                "archive_root": str(archive_root),
                "padchest_root": str(padchest_root),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    archive_rows = _collect_archive_multilabel_rows(z_root / "archive")
    print(
        json.dumps(
            {
                "stage": "archive_multilabel_rows_collected",
                "run_name": run_name,
                "sample_count": len(archive_rows),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    archive_summary = _materialize_multilabel_dataset_in_place(
        dataset_name="archive_multilabel_full",
        records=archive_rows,
        destination_root=archive_root,
    )
    print(
        json.dumps(
            {
                "stage": "archive_multilabel_rebuilt",
                "run_name": run_name,
                "sample_count": archive_summary["sample_count"],
                "label_count": archive_summary["label_count"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    padchest_rows = _collect_padchest_multilabel_rows(z_root / "BIMCV-PadChest-FULL")
    print(
        json.dumps(
            {
                "stage": "padchest_multilabel_rows_collected",
                "run_name": run_name,
                "sample_count": len(padchest_rows),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    padchest_summary = _materialize_multilabel_dataset_in_place(
        dataset_name="padchest_multilabel_full",
        records=padchest_rows,
        destination_root=padchest_root,
    )
    print(
        json.dumps(
            {
                "stage": "padchest_multilabel_rebuilt",
                "run_name": run_name,
                "sample_count": padchest_summary["sample_count"],
                "label_count": padchest_summary["label_count"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    summary = {
        "run_name": run_name,
        "archive": archive_summary,
        "padchest": padchest_summary,
        "policy": {
            "future_classification_strategy": "优先保留数据集原生多标签信息；若存在 PatientID/病例号，按患者分组切分，避免数据泄露",
        },
    }
    _write_json(run_dir / "multilabel_upgrade_summary.json", summary)
    _append_memory_entry(
        [
            f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | multilabel_upgrade_completed",
            f"- run_name: {run_name}",
            f"- archive_root: {archive_root}",
            f"- archive_sample_count: {archive_summary['sample_count']}",
            f"- archive_label_count: {archive_summary['label_count']}",
            f"- padchest_root: {padchest_root}",
            f"- padchest_sample_count: {padchest_summary['sample_count']}",
            f"- padchest_label_count: {padchest_summary['label_count']}",
            "- future_policy: 后续分类数据集优先保留原生多标签；若存在 PatientID/病例号，按患者分组切分，避免数据泄露",
        ]
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def _collect_text_samples(spec: dict[str, Any]) -> list[ClassificationSample]:
    source_root = Path(spec["source_root"])
    if not source_root.exists():
        return []
    kind = spec["kind"]
    dataset_name = str(spec["dataset_name"])
    if kind == "split_dirs":
        return _collect_from_split_dirs(dataset_name, source_root)
    if kind == "class_dirs":
        return _collect_from_class_dirs(dataset_name, source_root)
    if kind == "archive_binary":
        return _collect_archive_binary(source_root, dataset_name)
    if kind == "padchest_binary":
        return _collect_padchest_binary(source_root, dataset_name)
    if kind == "covid_metadata":
        return _collect_covid_metadata(source_root, dataset_name)
    raise ValueError(f"未知 text source kind: {kind}")


def run_preparation(config: dict[str, Any]) -> dict[str, Any]:
    _configure_console_output()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    z_root = Path(config["z_root"])
    preferred_root = Path(config["preferred_root"])
    overflow_root = Path(config["overflow_root"])
    run_name = config["name"] or f"medical_dataset_line_v1_{timestamp}"
    run_dir = RUNS_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    inventory = _analyze_z_datasets(z_root)
    selection_records = _collect_classification_records()
    estimated_classification_bytes = sum(record.size_bytes for records in selection_records.values() for record in records)
    preferred_free = _free_bytes(preferred_root)
    target_root = preferred_root if estimated_classification_bytes < int(preferred_free * 0.85) else overflow_root
    layout_root = target_root / "medical_dataset_line_v1"
    classification_root = layout_root / "classification"
    detection_root = layout_root / "detection"
    analysis_root = layout_root / "analysis"
    analysis_root.mkdir(parents=True, exist_ok=True)
    detection_root.mkdir(parents=True, exist_ok=True)

    binary_summary = _copy_records(
        records=selection_records["binary_normal_abnormal"],
        destination_root=classification_root / "binary_normal_abnormal",
        workers=int(config["workers"]),
    )
    binary_xiongbu_summary = _copy_records(
        records=selection_records["binary_normal_abnormal_xiongbu"],
        destination_root=classification_root / "binary_normal_abnormal_xiongbu",
        workers=int(config["workers"]),
    )
    triage_summary = _copy_records(
        records=selection_records["triage_3class"],
        destination_root=classification_root / "triage_3class",
        workers=int(config["workers"]),
    )
    triage_xiongbu_summary = _copy_records(
        records=selection_records["triage_3class_xiongbu"],
        destination_root=classification_root / "triage_3class_xiongbu",
        workers=int(config["workers"]),
    )

    detection_registry = [
        row
        for row in inventory
        if row["type"] in {"detection", "image_corpus", "unknown"}
        or "vinbig" in row["name"].lower()
        or "rsna" in row["name"].lower()
        or "padchest" in row["name"].lower()
    ]
    selection_manifest = {
        "classification_selected_sources": [
            {"name": "xiongbu_image_split", "path": r"Z:\datasets\xiongbu_image_split"},
            {"name": "chest_xray", "path": r"Z:\datasets\chest_xray"},
        ],
        "classification_targets": {
            "binary_normal_abnormal": {
                "labels": ["NORMAL", "ABNORMAL"],
                "target_root": binary_summary["destination_root"],
            },
            "binary_normal_abnormal_xiongbu": {
                "labels": ["NORMAL", "ABNORMAL"],
                "target_root": binary_xiongbu_summary["destination_root"],
            },
            "triage_3class": {
                "labels": ["COVID19", "NORMAL", "PNEUMONIA"],
                "target_root": triage_summary["destination_root"],
            },
            "triage_3class_xiongbu": {
                "labels": ["COVID19", "NORMAL", "PNEUMONIA"],
                "target_root": triage_xiongbu_summary["destination_root"],
            },
        },
        "detection_registry_path": str(detection_root / "dataset_registry.json"),
    }
    layout_manifest = {
        "run_name": run_name,
        "layout_root": str(layout_root),
        "analysis_root": str(analysis_root),
        "classification_root": str(classification_root),
        "detection_root": str(detection_root),
        "preferred_root_free_gb": round(preferred_free / (1024**3), 3),
        "selected_target_drive": target_root.drive,
    }
    analysis_summary = {
        "run_name": run_name,
        "z_root": str(z_root),
        "inventory_count": len(inventory),
        "largest_datasets": inventory[:10],
        "classification_prepared": {
            "binary_normal_abnormal": {
                "copied_count": binary_summary["copied_count"],
                "skipped_duplicates": binary_summary["skipped_duplicates"],
                "split_counts": binary_summary["split_counts"],
            },
            "binary_normal_abnormal_xiongbu": {
                "copied_count": binary_xiongbu_summary["copied_count"],
                "skipped_duplicates": binary_xiongbu_summary["skipped_duplicates"],
                "split_counts": binary_xiongbu_summary["split_counts"],
            },
            "triage_3class": {
                "copied_count": triage_summary["copied_count"],
                "skipped_duplicates": triage_summary["skipped_duplicates"],
                "split_counts": triage_summary["split_counts"],
            },
            "triage_3class_xiongbu": {
                "copied_count": triage_xiongbu_summary["copied_count"],
                "skipped_duplicates": triage_xiongbu_summary["skipped_duplicates"],
                "split_counts": triage_xiongbu_summary["split_counts"],
            },
        },
    }

    _write_json(run_dir / "dataset_inventory.json", inventory)
    _write_json(run_dir / "selection_manifest.json", selection_manifest)
    _write_json(run_dir / "layout_manifest.json", layout_manifest)
    _write_json(run_dir / "analysis_summary.json", analysis_summary)
    _write_json(analysis_root / "dataset_inventory.json", inventory)
    _write_json(classification_root / "binary_normal_abnormal_manifest.json", binary_summary)
    _write_json(classification_root / "binary_normal_abnormal_xiongbu_manifest.json", binary_xiongbu_summary)
    _write_json(classification_root / "triage_3class_manifest.json", triage_summary)
    _write_json(classification_root / "triage_3class_xiongbu_manifest.json", triage_xiongbu_summary)
    _write_json(detection_root / "dataset_registry.json", detection_registry)

    _append_memory_entry(
        [
            f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | dataset_line_prepared",
            f"- run_name: {run_name}",
            f"- layout_root: {layout_root}",
            f"- selected_target_drive: {target_root.drive}",
            f"- binary_root: {binary_summary['destination_root']}",
            f"- binary_xiongbu_root: {binary_xiongbu_summary['destination_root']}",
            f"- triage_root: {triage_summary['destination_root']}",
            f"- triage_xiongbu_root: {triage_xiongbu_summary['destination_root']}",
            f"- binary_copied: {binary_summary['copied_count']}",
            f"- binary_xiongbu_copied: {binary_xiongbu_summary['copied_count']}",
            f"- triage_copied: {triage_summary['copied_count']}",
            f"- triage_xiongbu_copied: {triage_xiongbu_summary['copied_count']}",
        ]
    )

    summary = {
        "run_name": run_name,
        "layout_root": str(layout_root),
        "run_dir": str(run_dir),
        "binary_root": binary_summary["destination_root"],
        "binary_xiongbu_root": binary_xiongbu_summary["destination_root"],
        "triage_root": triage_summary["destination_root"],
        "triage_xiongbu_root": triage_xiongbu_summary["destination_root"],
        "selected_target_drive": target_root.drive,
        "binary_counts": binary_summary["split_counts"],
        "binary_xiongbu_counts": binary_xiongbu_summary["split_counts"],
        "triage_counts": triage_summary["split_counts"],
        "triage_xiongbu_counts": triage_xiongbu_summary["split_counts"],
        "top_datasets": inventory[:10],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def run_workspace_sync(config: dict[str, Any]) -> dict[str, Any]:
    _configure_console_output()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = config["name"] or f"dataset_workspace_sync_{timestamp}"
    run_dir = RUNS_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    z_root = Path(config["z_root"])
    project_datasets_root = Path(config["project_datasets_root"])
    backup_root = Path(config["backup_root"])
    text_output_root = project_datasets_root / str(config["text_output_dirname"])
    workers = int(config["workers"])
    active_dataset_name = str(config["active_dataset_name"])
    backup_root.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "stage": "workspace_sync_started",
                "run_name": run_name,
                "project_datasets_root": str(project_datasets_root),
                "backup_root": str(backup_root),
                "text_output_root": str(text_output_root),
                "active_training_dataset": active_dataset_name,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    z_inventory = _analyze_z_datasets(z_root)
    print(
        json.dumps(
            {
                "stage": "z_inventory_collected",
                "run_name": run_name,
                "inventory_count": len(z_inventory),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    before_snapshot = [
        row
        for row in _snapshot_dataset_root(project_datasets_root)
        if row["name"] != str(config["text_output_dirname"])
    ]
    print(
        json.dumps(
            {
                "stage": "project_snapshot_collected",
                "run_name": run_name,
                "dataset_count": len(before_snapshot),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    migration_plan: list[dict[str, Any]] = []
    migration_results: list[dict[str, Any]] = []
    for row in before_snapshot:
        source_path = project_datasets_root / row["name"]
        target_path = backup_root / row["name"]
        mode = "copy" if row["name"] == active_dataset_name else "move"
        print(
            json.dumps(
                {
                    "stage": "dataset_migration_started",
                    "dataset_name": row["name"],
                    "mode": mode,
                    "source_path": str(source_path),
                    "target_path": str(target_path),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        migration_plan.append(
            {
                "dataset_name": row["name"],
                "source_path": str(source_path),
                "target_path": str(target_path),
                "mode": mode,
                "version_token": row["version_token"],
                "size_gb": row["size_gb"],
                "file_count": row["file_count"],
            }
        )
        result = _copy_or_move_dataset(source_path, target_path, mode)
        migration_results.append(result)
        print(
            json.dumps(
                {
                    "stage": "dataset_migration_completed",
                    "dataset_name": row["name"],
                    "mode": mode,
                    "source_file_count": result["source_file_count"],
                    "target_file_count": result["target_file_count"],
                    "deleted_source": result["deleted_source"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    supported_specs, unsupported_specs = _default_text_sources(z_root)
    prepared_datasets: list[dict[str, Any]] = []
    selected_sources: list[dict[str, Any]] = []
    unsupported_sources: list[dict[str, Any]] = []
    for spec in supported_specs:
        source_root = Path(spec["source_root"])
        print(
            json.dumps(
                {
                    "stage": "text_source_scanning",
                    "dataset_name": spec["dataset_name"],
                    "source_root": str(source_root),
                    "kind": spec["kind"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if not source_root.exists():
            unsupported_sources.append(
                {
                    "dataset_name": spec["dataset_name"],
                    "source_root": str(source_root),
                    "reason": "源目录不存在",
                }
            )
            continue
        destination_root = text_output_root / spec["dataset_name"]
        if spec["kind"] == "archive_multilabel":
            records = _collect_archive_multilabel_rows(source_root)
            if not records:
                unsupported_sources.append(
                    {
                        "dataset_name": spec["dataset_name"],
                        "source_root": str(source_root),
                        "reason": "未采集到可用样本",
                    }
                )
                continue
            summary = _materialize_multilabel_dataset_in_place(
                dataset_name="archive_multilabel_full",
                records=records,
                destination_root=destination_root,
            )
        elif spec["kind"] == "padchest_multilabel":
            records = _collect_padchest_multilabel_rows(source_root)
            if not records:
                unsupported_sources.append(
                    {
                        "dataset_name": spec["dataset_name"],
                        "source_root": str(source_root),
                        "reason": "未采集到可用样本",
                    }
                )
                continue
            summary = _materialize_multilabel_dataset_in_place(
                dataset_name="padchest_multilabel_full",
                records=records,
                destination_root=destination_root,
            )
        elif spec["kind"] == "chestxray14_multilabel":
            records = _collect_chestxray14_multilabel_rows(source_root)
            if not records:
                unsupported_sources.append(
                    {
                        "dataset_name": spec["dataset_name"],
                        "source_root": str(source_root),
                        "reason": "未采集到可用样本",
                    }
                )
                continue
            summary = _copy_from_records(
                dataset_name=str(spec["dataset_name"]),
                records=records,
                destination_root=destination_root,
                patient_group_field="patient_id",
            )
        elif spec["kind"] == "nlmcxr_multilabel":
            records = _collect_nlmcxr_multilabel_rows(source_root)
            if not records:
                unsupported_sources.append(
                    {
                        "dataset_name": spec["dataset_name"],
                        "source_root": str(source_root),
                        "reason": "未采集到可用样本",
                    }
                )
                continue
            summary = _copy_from_records(
                dataset_name=str(spec["dataset_name"]),
                records=records,
                destination_root=destination_root,
                patient_group_field="patient_id",
            )
        elif spec["kind"] == "chexpert_multilabel":
            summary = _materialize_chexpert_parquet_dataset(
                dataset_name=str(spec["dataset_name"]),
                source_root=source_root,
                destination_root=destination_root,
            )
            if not summary:
                unsupported_sources.append(
                    {
                        "dataset_name": spec["dataset_name"],
                        "source_root": str(source_root),
                        "reason": "未采集到可用样本",
                    }
                )
                continue
        elif spec["kind"] == "pneumonia_multimodal":
            summary = _materialize_pneumonia_multimodal_dataset(
                dataset_name=str(spec["dataset_name"]),
                source_root=source_root,
                destination_root=destination_root,
            )
            if not summary:
                unsupported_sources.append(
                    {
                        "dataset_name": spec["dataset_name"],
                        "source_root": str(source_root),
                        "reason": "未采集到可用样本",
                    }
                )
                continue
        else:
            samples = _collect_text_samples(spec)
            if not samples:
                unsupported_sources.append(
                    {
                        "dataset_name": spec["dataset_name"],
                        "source_root": str(source_root),
                        "reason": "未采集到可用样本",
                    }
                )
                continue
            summary = _materialize_classification_dataset(
                dataset_name=str(spec["dataset_name"]),
                samples=samples,
                destination_root=destination_root,
                workers=workers,
            )
        prepared_datasets.append(summary)
        print(
            json.dumps(
                {
                    "stage": "text_dataset_prepared",
                    "dataset_name": spec["dataset_name"],
                    "destination_root": str(destination_root),
                    "sample_count": summary["sample_count"],
                    "source_size_gb": summary["source_size_gb"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        selected_sources.append(
            {
                "dataset_name": spec["dataset_name"],
                "source_root": str(source_root),
                "kind": spec["kind"],
                "destination_root": str(destination_root),
                "sample_count": summary["sample_count"],
                "source_size_gb": summary["source_size_gb"],
                "labels": summary["labels"],
            }
        )
    for spec in unsupported_specs:
        unsupported_sources.append(
            {
                "dataset_name": spec["dataset_name"],
                "source_root": str(spec["source_root"]),
                "reason": spec["reason"],
            }
        )

    after_snapshot = _snapshot_dataset_root(project_datasets_root)
    layout_manifest = {
        "run_name": run_name,
        "project_datasets_root": str(project_datasets_root),
        "backup_root": str(backup_root),
        "text_output_root": str(text_output_root),
        "active_training_dataset": active_dataset_name,
        "active_training_dataset_project_path": str(project_datasets_root / active_dataset_name),
        "active_training_dataset_backup_path": str(backup_root / active_dataset_name),
    }
    selection_manifest = {
        "active_training_dataset": active_dataset_name,
        "migration_plan": migration_plan,
        "text_classification_selected_sources": selected_sources,
        "unsupported_sources": unsupported_sources,
    }
    dataset_inventory = {
        "project_datasets_before": before_snapshot,
        "project_datasets_after": after_snapshot,
        "z_datasets": z_inventory,
    }
    analysis_summary = {
        "run_name": run_name,
        "migration_results": migration_results,
        "prepared_dataset_count": len(prepared_datasets),
        "prepared_datasets": [
            {
                "dataset_name": row["dataset_name"],
                "destination_root": row["destination_root"],
                "sample_count": row["sample_count"],
                "source_size_gb": row["source_size_gb"],
                "labels": row["labels"],
                "split_counts": row["split_counts"],
            }
            for row in prepared_datasets
        ],
        "unsupported_count": len(unsupported_sources),
    }
    _write_json(run_dir / "dataset_inventory.json", dataset_inventory)
    _write_json(run_dir / "selection_manifest.json", selection_manifest)
    _write_json(run_dir / "layout_manifest.json", layout_manifest)
    _write_json(run_dir / "analysis_summary.json", analysis_summary)

    _append_memory_entry(
        [
            f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | dataset_workspace_sync_completed",
            f"- run_name: {run_name}",
            f"- active_training_dataset: {active_dataset_name}",
            f"- backup_root: {backup_root}",
            f"- text_output_root: {text_output_root}",
            f"- migrated_dataset_count: {len(migration_results)}",
            f"- prepared_text_dataset_count: {len(prepared_datasets)}",
            f"- unsupported_text_dataset_count: {len(unsupported_sources)}",
        ]
    )

    summary = {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "backup_root": str(backup_root),
        "text_output_root": str(text_output_root),
        "active_training_dataset": active_dataset_name,
        "prepared_dataset_count": len(prepared_datasets),
        "prepared_datasets": [
            {
                "dataset_name": row["dataset_name"],
                "sample_count": row["sample_count"],
                "source_size_gb": row["source_size_gb"],
                "labels": row["labels"],
            }
            for row in prepared_datasets
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("legacy", "workspace_sync", "multilabel_upgrade"), default="legacy")
    parser.add_argument("--z-root", default=r"Z:\datasets")
    parser.add_argument("--preferred-root", default=r"F:\\")
    parser.add_argument("--overflow-root", default=r"E:\\")
    parser.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) // 2))
    parser.add_argument("--name", default=None)
    parser.add_argument("--project-datasets-root", default=str(PROJECT_ROOT / "datasets"))
    parser.add_argument("--backup-root", default=r"F:\biyesheji_datasets_backup")
    parser.add_argument("--active-dataset-name", default="yolo_detection_dataset_v1")
    parser.add_argument("--text-output-dirname", default="text_classification_yolo")
    args = parser.parse_args()
    config = {
        "z_root": args.z_root,
        "preferred_root": args.preferred_root,
        "overflow_root": args.overflow_root,
        "workers": args.workers,
        "name": args.name,
        "project_datasets_root": args.project_datasets_root,
        "backup_root": args.backup_root,
        "active_dataset_name": args.active_dataset_name,
        "text_output_dirname": args.text_output_dirname,
    }
    if args.mode == "workspace_sync":
        run_workspace_sync(config)
    elif args.mode == "multilabel_upgrade":
        run_multilabel_upgrade(config)
    else:
        run_preparation(config)


if __name__ == "__main__":
    main()
