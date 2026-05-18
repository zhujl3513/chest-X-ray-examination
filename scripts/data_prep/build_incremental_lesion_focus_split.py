from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"YAML must be a mapping: {path}")
    return payload


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing list file: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_path(dataset_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return dataset_root / path


def _resolve_train_rows(dataset_root: Path, train_value: str) -> list[str]:
    train_path = _resolve_path(dataset_root, train_value)
    if train_path.is_file():
        return _read_lines(train_path)
    if train_path.is_dir():
        rows = [str(p) for p in train_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        if not rows:
            raise RuntimeError(f"No images found under train directory: {train_path}")
        return sorted(rows)
    raise FileNotFoundError(f"Cannot resolve train path: {train_value} -> {train_path}")


def _label_path(dataset_root: Path, image_row: str) -> Path:
    image_path = Path(image_row)
    split_name = image_path.parent.name
    return dataset_root / "labels" / split_name / f"{image_path.stem}.txt"


def _labels_for(dataset_root: Path, image_row: str) -> list[int]:
    label_path = _label_path(dataset_root, image_row)
    if not label_path.exists():
        return []
    labels: list[int] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        try:
            labels.append(int(float(parts[0])))
        except ValueError:
            continue
    return labels


def _unique_in_order(rows: list[str]) -> list[str]:
    return list(dict.fromkeys(rows))


def _safe_stem_set(rows: list[str]) -> set[str]:
    return {Path(row).stem for row in rows if row}


def _slug(text: str) -> str:
    return (
        text.lower()
        .replace("/", "_")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("__", "_")
    )


def _load_names(payload: dict[str, Any]) -> list[str]:
    names = payload.get("names")
    if isinstance(names, dict):
        return [str(names[i]) for i in sorted(names)]
    if isinstance(names, list):
        return [str(item) for item in names]
    raise ValueError("source data yaml must contain names as list or dict")


def build_focus_split(
    *,
    source_yaml: Path,
    base_unique_train: Path,
    focus_class: str,
    focus_stage: int,
    extra_focus_repeats: int,
    output_prefix: str,
) -> dict[str, Any]:
    payload = _read_yaml(source_yaml)
    dataset_root = _resolve_path(source_yaml.parent, str(payload.get("path", ".")))
    names = _load_names(payload)
    if focus_class not in names:
        raise ValueError(f"Unknown focus class {focus_class!r}; available={names}")
    focus_id = names.index(focus_class)

    source_rows = _resolve_train_rows(dataset_root, str(payload["train"]))
    base_unique_rows = _read_lines(base_unique_train)
    val_rows = _read_lines(_resolve_path(dataset_root, str(payload["val"])))
    test_rows = _read_lines(_resolve_path(dataset_root, str(payload["test"])))
    holdout_stems = _safe_stem_set(val_rows) | _safe_stem_set(test_rows)

    focus_rows: list[str] = []
    for row in _unique_in_order(base_unique_rows):
        if Path(row).stem in holdout_stems:
            continue
        if focus_id in _labels_for(dataset_root, row):
            focus_rows.append(row)

    output_train = source_yaml.parent / f"{output_prefix}_train.txt"
    output_yaml = source_yaml.parent / f"data_{output_prefix}.yaml"
    output_summary = source_yaml.parent / f"{output_prefix}_summary.json"

    output_rows = list(source_rows)
    for _ in range(max(0, extra_focus_repeats)):
        output_rows.extend(focus_rows)
    _write_lines(output_train, output_rows)

    data_payload = {key: payload[key] for key in ("path", "val", "test", "roi_crop", "roi_crop_prob", "roi_crop_margin", "roi_min_area_ratio", "nc", "names") if key in payload}
    data_payload["train"] = str(output_train)
    data_payload["incremental_focus"] = {
        "source_yaml": str(source_yaml),
        "base_unique_train": str(base_unique_train),
        "focus_stage": focus_stage,
        "focus_class": focus_class,
        "focus_class_id": focus_id,
        "base_rows": len(source_rows),
        "base_unique_images": len(_unique_in_order(base_unique_rows)),
        "extra_focus_repeats": extra_focus_repeats,
        "added_focus_rows": len(focus_rows) * max(0, extra_focus_repeats),
        "focus_unique_images": len(focus_rows),
        "output_rows": len(output_rows),
        "output_unique_images": len(_unique_in_order(output_rows)),
        "strategy": (
            "full cross-dataset u7k weaksmall_light2 base plus adaptive real-positive "
            f"replay for {focus_class}; keep 14-class labels/head unchanged"
        ),
        "note": "Class-by-class incremental focus; real images only; validation/test are unchanged.",
    }
    output_yaml.write_text(yaml.safe_dump(data_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")

    summary = {
        "source_yaml": str(source_yaml),
        "output_yaml": str(output_yaml),
        "source_train": str(payload["train"]),
        "base_unique_train": str(base_unique_train),
        "output_train": str(output_train),
        "focus_stage": focus_stage,
        "focus_class": focus_class,
        "focus_class_id": focus_id,
        "base_rows": len(source_rows),
        "base_unique_images": len(_unique_in_order(base_unique_rows)),
        "extra_focus_repeats": extra_focus_repeats,
        "focus_unique_images": len(focus_rows),
        "added_focus_rows": len(focus_rows) * max(0, extra_focus_repeats),
        "output_rows": len(output_rows),
        "output_unique_images": len(_unique_in_order(output_rows)),
        "repeat_policy": data_payload["incremental_focus"]["strategy"],
        "val_unchanged": str(payload["val"]),
        "test_unchanged": str(payload["test"]),
    }
    output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-data-yaml", required=True)
    parser.add_argument("--base-unique-train", required=True)
    parser.add_argument("--focus-class", required=True)
    parser.add_argument("--focus-stage", type=int, required=True)
    parser.add_argument("--extra-focus-repeats", type=int, required=True)
    parser.add_argument("--output-prefix", default=None)
    args = parser.parse_args()

    source_yaml = Path(args.source_data_yaml).resolve()
    focus_slug = _slug(args.focus_class)
    output_prefix = args.output_prefix or f"patientfix_20260502_fullu7k_inc{args.focus_stage:02d}_{focus_slug}_adapt"
    summary = build_focus_split(
        source_yaml=source_yaml,
        base_unique_train=Path(args.base_unique_train).resolve(),
        focus_class=args.focus_class,
        focus_stage=args.focus_stage,
        extra_focus_repeats=args.extra_focus_repeats,
        output_prefix=output_prefix,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
