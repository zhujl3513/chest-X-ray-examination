import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

try:
    import torch
except Exception:
    torch = None


SPLITS = ("train", "val", "test")
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha1_bytes(data: bytes, use_gpu: bool = False) -> str:
    if use_gpu and torch is not None and torch.cuda.is_available():
        tensor = torch.tensor(list(data), dtype=torch.uint8, device="cuda")
        # GPU is used only as a byte staging path; final hash remains SHA1 for determinism.
        data = bytes(tensor.cpu().tolist())
    return hashlib.sha1(data).hexdigest()


def stable_bucket(key: str) -> float:
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def load_yaml(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML must be mapping: {path}")
    return payload


def image_to_label(dataset_root: Path, split: str, image_path: Path) -> Path:
    return dataset_root / "labels" / split / f"{image_path.stem}.txt"


def read_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    rows = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        rows.append((int(float(parts[0])), *map(float, parts[1:])))
    return rows


def build_unique_train_list(dataset_root: Path, txt_path: Path, out_path: Path, use_gpu_hash: bool) -> dict:
    entries = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = {}
    kept = []
    dropped = []
    for item in entries:
        image_path = Path(item)
        digest = sha1_bytes(str(image_path).encode("utf-8"), use_gpu=use_gpu_hash)
        if digest in seen:
            dropped.append(item)
            continue
        seen[digest] = item
        kept.append(item)
    out_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return {
        "source_entries": len(entries),
        "unique_entries": len(kept),
        "removed_duplicates": len(dropped),
        "max_repeat_after_dedup": 1 if kept else 0,
        "output_txt": str(out_path),
        "dropped_examples": dropped[:30],
    }


def filter_txt_by_allowed_images(txt_path: Path, allowed_images: set[str], out_path: Path, use_gpu_hash: bool) -> dict:
    entries = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = []
    seen = {}
    filtered_out = []
    for item in entries:
        image_str = str(Path(item))
        if Path(item).stem.startswith("chestx_") and image_str not in allowed_images:
            filtered_out.append(item)
            continue
        digest = sha1_bytes(image_str.encode("utf-8"), use_gpu=use_gpu_hash)
        if digest in seen:
            filtered_out.append(item)
            continue
        seen[digest] = image_str
        kept.append(image_str)
    out_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return {
        "source_entries": len(entries),
        "kept_entries": len(kept),
        "filtered_or_deduped": len(filtered_out),
        "output_txt": str(out_path),
        "removed_examples": filtered_out[:30],
    }


def collect_non_chestx_by_split(dataset_root: Path) -> dict[str, list[str]]:
    result = {}
    for split in SPLITS:
        items = []
        for path in sorted((dataset_root / "images" / split).iterdir()):
            if path.suffix.lower() not in IMG_SUFFIXES:
                continue
            if path.stem.startswith("chestx_"):
                continue
            items.append(str(path))
        result[split] = items
    return result


def collect_chestx_records(dataset_root: Path) -> list[dict]:
    rows = []
    for split in SPLITS:
        for image_path in sorted((dataset_root / "images" / split).iterdir()):
            if image_path.suffix.lower() not in IMG_SUFFIXES or not image_path.stem.startswith("chestx_"):
                continue
            parts = image_path.stem.split("_")
            patient_id = "_".join(parts[:2]) if len(parts) >= 2 else image_path.stem
            label_path = image_to_label(dataset_root, split, image_path)
            boxes = read_boxes(label_path)
            classes = sorted({box[0] for box in boxes})
            rows.append(
                {
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                    "file_name": image_path.name,
                    "stem": image_path.stem,
                    "old_split": split,
                    "patient_id": patient_id,
                    "classes": classes,
                    "box_count": len(boxes),
                    "is_background": len(boxes) == 0,
                }
            )
    return rows


def assign_patient_splits(records: list[dict]) -> dict[str, str]:
    patient_to_rows = defaultdict(list)
    for row in records:
        patient_to_rows[row["patient_id"]].append(row)
    assignments = {}
    for patient_id in sorted(patient_to_rows):
        bucket = stable_bucket(patient_id)
        if bucket < 0.70:
            split = "train"
        elif bucket < 0.85:
            split = "val"
        else:
            split = "test"
        assignments[patient_id] = split
    return assignments


def write_chestx_split_outputs(
    dataset_root: Path,
    chestx_records: list[dict],
    assignments: dict[str, str],
    out_prefix: str,
) -> dict:
    out_dir = dataset_root
    split_paths = {
        split: out_dir / f"{out_prefix}_{split}.txt"
        for split in SPLITS
    }
    manifest_path = out_dir / f"{out_prefix}_manifest.json"
    split_items = {split: [] for split in SPLITS}
    manifest_rows = []
    for row in chestx_records:
        split = assignments[row["patient_id"]]
        split_items[split].append(row["image_path"])
        manifest_rows.append({**row, "new_split": split})
    for split in SPLITS:
        split_paths[split].write_text("\n".join(sorted(split_items[split])) + "\n", encoding="utf-8")
    manifest = {
        "name": out_prefix,
        "dataset_root": str(dataset_root),
        "sample_count": len(chestx_records),
        "patient_count": len(assignments),
        "split_counts": {split: len(split_items[split]) for split in SPLITS},
        "manifest_rows": manifest_rows,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest": str(manifest_path),
        "split_txts": {split: str(path) for split, path in split_paths.items()},
        "split_counts": {split: len(split_items[split]) for split in SPLITS},
    }


def write_combined_sampling_lists(
    dataset_root: Path,
    base_non_chestx: dict[str, list[str]],
    chestx_outputs: dict,
    out_prefix: str,
) -> dict:
    outputs = {}
    for split in SPLITS:
        chestx_txt = Path(chestx_outputs["split_txts"][split])
        chestx_items = [line.strip() for line in chestx_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        combined = sorted(base_non_chestx[split] + chestx_items)
        out_path = dataset_root / f"{out_prefix}_{split}.txt"
        out_path.write_text("\n".join(combined) + "\n", encoding="utf-8")
        outputs[split] = {"path": str(out_path), "count": len(combined), "chestx_count": len(chestx_items)}
    return outputs


def write_dataset_yaml(dataset_root: Path, template_yaml: dict, train_path: Path, val_path: Path, test_path: Path, out_path: Path) -> None:
    payload = dict(template_yaml)
    payload["train"] = str(train_path)
    payload["val"] = str(val_path)
    payload["test"] = str(test_path)
    payload["path"] = str(dataset_root)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--data-yaml", required=True)
    parser.add_argument("--dedup-train-txt", required=True)
    parser.add_argument("--clscover-train-txt", default=None)
    parser.add_argument("--out-prefix", default="patientfix_20260423")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--use-gpu-hash", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    data_yaml_path = Path(args.data_yaml)
    source_train_txt = Path(args.dedup_train_txt)
    out_prefix = args.out_prefix
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    template_yaml = load_yaml(data_yaml_path)

    dedup_train_txt = out_dir / f"{out_prefix}_train_dedup.txt"
    dedup_summary = build_unique_train_list(dataset_root, source_train_txt, dedup_train_txt, use_gpu_hash=args.use_gpu_hash)

    chestx_records = collect_chestx_records(dataset_root)
    assignments = assign_patient_splits(chestx_records)
    chestx_outputs = write_chestx_split_outputs(out_dir, chestx_records, assignments, f"{out_prefix}_chestx")

    base_non_chestx = collect_non_chestx_by_split(dataset_root)
    combined_outputs = write_combined_sampling_lists(out_dir, base_non_chestx, chestx_outputs, f"{out_prefix}_combined")

    clscover_summary = None
    clscover_yaml = None
    if args.clscover_train_txt:
        clscover_source = Path(args.clscover_train_txt)
        allowed_chestx_train = {
            line.strip()
            for line in Path(chestx_outputs["split_txts"]["train"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        clscover_out = out_dir / f"{out_prefix}_clscover_train_dedup.txt"
        clscover_summary = filter_txt_by_allowed_images(
            clscover_source,
            allowed_images=allowed_chestx_train,
            out_path=clscover_out,
            use_gpu_hash=args.use_gpu_hash,
        )
        clscover_yaml = out_dir / f"data_{out_prefix}_clscover.yaml"
        write_dataset_yaml(
            dataset_root,
            template_yaml,
            clscover_out,
            Path(combined_outputs["val"]["path"]),
            Path(combined_outputs["test"]["path"]),
            clscover_yaml,
        )

    patientfix_yaml = out_dir / f"data_{out_prefix}_patientfix.yaml"
    write_dataset_yaml(
        dataset_root,
        template_yaml,
        Path(combined_outputs["train"]["path"]),
        Path(combined_outputs["val"]["path"]),
        Path(combined_outputs["test"]["path"]),
        patientfix_yaml,
    )

    dedup_yaml = out_dir / f"data_{out_prefix}_dedup_train.yaml"
    write_dataset_yaml(
        dataset_root,
        template_yaml,
        dedup_train_txt,
        Path(template_yaml["val"]) if str(template_yaml["val"]).lower().endswith(".txt") else dataset_root / str(template_yaml["val"]),
        Path(template_yaml["test"]) if str(template_yaml["test"]).lower().endswith(".txt") else dataset_root / str(template_yaml["test"]),
        dedup_yaml,
    )

    summary = {
        "dataset_root": str(dataset_root),
        "source_yaml": str(data_yaml_path),
        "use_gpu_hash": bool(args.use_gpu_hash and torch is not None and torch.cuda.is_available()),
        "dedup_summary": dedup_summary,
        "chestx_patientfix": chestx_outputs,
        "combined_outputs": combined_outputs,
        "generated_yaml": {
            "dedup_train_only": str(dedup_yaml),
            "patientfix_combined": str(patientfix_yaml),
        },
    }
    if clscover_summary is not None and clscover_yaml is not None:
        summary["clscover_summary"] = clscover_summary
        summary["generated_yaml"]["patientfix_clscover"] = str(clscover_yaml)
    summary_path = out_dir / f"{out_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
