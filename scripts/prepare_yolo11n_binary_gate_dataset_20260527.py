from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = PROJECT_ROOT / "datasets" / "text_classification_yolo"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "yolo11n_binary_gate_20260527"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

NORMAL_LABELS = {
    "NORMAL",
    "NO_FINDING",
    "NO FINDING",
    "NO-FINDING",
    "HEALTHY",
    "NEGATIVE",
}

SKIP_DATASETS_BY_DEFAULT = {
    # CT images should not dominate a chest X-ray gate unless multimodal training is intentional.
    "pneumonia_balanced_ct",
}


def _load_json_array(value: str) -> list[str]:
    value = (value or "").strip()
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except Exception:
        return [value]
    if isinstance(parsed, list):
        return [str(item) for item in parsed if str(item).strip()]
    return [str(parsed)] if str(parsed).strip() else []


def _canonical_label(label: str) -> str:
    return label.strip().upper().replace("-", "_").replace(" ", "_")


def _is_normal_label(label: str) -> bool:
    canonical = _canonical_label(label)
    return canonical in {item.replace(" ", "_").replace("-", "_") for item in NORMAL_LABELS}


def _row_to_binary(row: dict[str, str], include_uncertain: bool) -> str | None:
    positives = _load_json_array(row.get("positive_labels_json", ""))
    uncertain = _load_json_array(row.get("uncertain_labels_json", ""))
    all_labels = _load_json_array(row.get("all_labels_json", ""))
    labels = positives or all_labels
    if include_uncertain and uncertain:
        labels = labels + uncertain
    if not labels:
        return None
    normal_count = sum(1 for label in labels if _is_normal_label(label))
    abnormal_count = sum(1 for label in labels if not _is_normal_label(label))
    if abnormal_count > 0:
        return "abnormal"
    if normal_count > 0:
        return "normal"
    return None


def _stable_name(source_name: str, split: str, label: str, image_path: Path) -> str:
    digest = hashlib.sha1(str(image_path).encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{source_name}__{split}__{label}__{digest}{image_path.suffix.lower()}"


def _iter_direct_imagefolder(source_dir: Path, include_ct: bool) -> list[dict[str, Any]]:
    if source_dir.name in SKIP_DATASETS_BY_DEFAULT and not include_ct:
        return []
    records: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        split_dir = source_dir / split
        if not split_dir.exists():
            continue
        class_dirs = [item for item in split_dir.iterdir() if item.is_dir()]
        for class_dir in class_dirs:
            binary_label = "normal" if _is_normal_label(class_dir.name) else "abnormal"
            for image_path in class_dir.rglob("*"):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                    records.append(
                        {
                            "source": source_dir.name,
                            "split": split,
                            "label": binary_label,
                            "image_path": image_path,
                            "source_label": class_dir.name,
                            "format": "direct_imagefolder",
                        }
                    )
    return records


def _iter_manifest_dataset(source_dir: Path, include_ct: bool, include_uncertain: bool) -> list[dict[str, Any]]:
    if source_dir.name in SKIP_DATASETS_BY_DEFAULT and not include_ct:
        return []
    manifest_path = source_dir / "manifest_all.csv"
    if not manifest_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = (row.get("split") or "").strip().lower()
            if split not in {"train", "val", "test"}:
                continue
            rel_image = (row.get("relative_image_path") or "").strip()
            if not rel_image:
                continue
            image_path = source_dir / rel_image
            if not image_path.exists() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            binary_label = _row_to_binary(row, include_uncertain=include_uncertain)
            if binary_label is None:
                continue
            records.append(
                {
                    "source": source_dir.name,
                    "split": split,
                    "label": binary_label,
                    "image_path": image_path,
                    "source_label": row.get("all_labels_json") or row.get("positive_labels_json") or "",
                    "format": "manifest_multilabel",
                }
            )
    return records


def _balanced_limit(
    records: list[dict[str, Any]],
    max_train_per_source_class: int,
    max_eval_per_source_class: int,
    seed: int,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (str(record["source"]), str(record["split"]), str(record["label"]))
        buckets.setdefault(key, []).append(record)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for key, bucket in sorted(buckets.items()):
        source, split, label = key
        cap = max_train_per_source_class if split == "train" else max_eval_per_source_class
        rng.shuffle(bucket)
        if cap > 0:
            bucket = bucket[:cap]
        selected.extend(bucket)
    return selected


def _link_or_copy(src: Path, dst: Path, mode: str) -> str:
    if dst.exists():
        return "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(src, dst)
        return "hardlink"
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    raise ValueError(f"Unsupported link mode: {mode}")


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()) and not args.allow_existing:
        raise FileExistsError(f"Output already exists and is not empty: {output_root}. Use --allow-existing.")
    source_dirs = sorted([item for item in source_root.iterdir() if item.is_dir()], key=lambda path: path.name.lower())

    records: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, int]] = {}
    for source_dir in source_dirs:
        source_records = []
        source_records.extend(_iter_direct_imagefolder(source_dir, include_ct=args.include_ct))
        source_records.extend(
            _iter_manifest_dataset(
                source_dir,
                include_ct=args.include_ct,
                include_uncertain=args.include_uncertain,
            )
        )
        records.extend(source_records)
        stats = {"total": len(source_records)}
        for record in source_records:
            key = f"{record['split']}/{record['label']}"
            stats[key] = stats.get(key, 0) + 1
        source_stats[source_dir.name] = stats

    records = _balanced_limit(
        records,
        max_train_per_source_class=args.max_train_per_source_class,
        max_eval_per_source_class=args.max_eval_per_source_class,
        seed=args.seed,
    )

    summary: dict[str, Any] = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "created_with": Path(__file__).name,
        "link_mode": args.link_mode,
        "include_ct": args.include_ct,
        "include_uncertain": args.include_uncertain,
        "max_train_per_source_class": args.max_train_per_source_class,
        "max_eval_per_source_class": args.max_eval_per_source_class,
        "source_stats_before_cap": source_stats,
        "counts": {},
        "written": {"hardlink": 0, "copy": 0, "exists": 0},
    }

    for record in records:
        split = record["split"]
        label = record["label"]
        summary["counts"].setdefault(split, {}).setdefault(label, 0)
        summary["counts"][split][label] += 1
        if args.dry_run:
            continue
        dst = output_root / split / label / _stable_name(record["source"], split, label, Path(record["image_path"]))
        action = _link_or_copy(Path(record["image_path"]), dst, args.link_mode)
        summary["written"][action] = summary["written"].get(action, 0) + 1

    if not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "classes.json").write_text(
            json.dumps({"names": ["normal", "abnormal"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output_root / "dataset_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a unified normal/abnormal ImageFolder dataset for YOLO11n-cls gate training.")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--include-ct", action="store_true")
    parser.add_argument("--include-uncertain", action="store_true")
    parser.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    parser.add_argument("--max-train-per-source-class", type=int, default=30000)
    parser.add_argument("--max-eval-per-source-class", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = prepare(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
