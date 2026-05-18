from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None


WEAK3_CLASSES = [
    "Other lesion",
    "Atelectasis",
    "Pleural thickening",
]


COMBO_REPEAT_POLICY = {
    ("Atelectasis",): 7,
    ("Atelectasis", "Other lesion"): 6,
    ("Atelectasis", "Pleural thickening"): 6,
    ("Atelectasis", "Other lesion", "Pleural thickening"): 6,
    ("Other lesion",): 3,
    ("Other lesion", "Pleural thickening"): 2,
    ("Pleural thickening",): 1,
}


CROP_REPEAT_BY_CLASS = {
    "Atelectasis": 6,
    "Other lesion": 3,
    "Pleural thickening": 2,
}


def read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid YAML: {path}")
    return payload


def read_list(path: Path) -> list[Path]:
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index, part in enumerate(parts):
        if part.lower() == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Cannot infer label path from image path: {image_path}")


def parse_label(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    rows: list[tuple[int, float, float, float, float]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        try:
            rows.append((int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return rows


def combo_for_rows(rows: list[tuple[int, float, float, float, float]], original_id_to_name: dict[int, str]) -> tuple[str, ...]:
    names = sorted({original_id_to_name[row[0]] for row in rows if row[0] in original_id_to_name})
    return tuple(names)


def link_or_copy(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    if mode == "copy":
        shutil.copy2(source, target)
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def read_image(path: Path) -> tuple[Any, int, int]:
    if cv2 is not None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read image: {path}")
        height, width = image.shape[:2]
        return image, width, height
    if Image is None:
        raise RuntimeError("Neither cv2 nor PIL is available.")
    image = Image.open(path).convert("RGB")
    width, height = image.size
    return image, width, height


def save_image(image: Any, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if cv2 is not None:
        cv2.imwrite(str(path), image)
        return
    if Image is None:
        raise RuntimeError("PIL is not available.")
    image.save(path, quality=quality)


def crop_image(image: Any, crop: tuple[int, int, int, int]) -> Any:
    x1, y1, x2, y2 = crop
    if cv2 is not None:
        return image[y1:y2, x1:x2]
    return image.crop((x1, y1, x2, y2))


def yolo_to_xyxy(row: tuple[int, float, float, float, float], width: int, height: int) -> tuple[int, float, float, float, float]:
    class_id, cx, cy, bw, bh = row
    abs_cx = cx * width
    abs_cy = cy * height
    abs_w = bw * width
    abs_h = bh * height
    return class_id, abs_cx - abs_w * 0.5, abs_cy - abs_h * 0.5, abs_cx + abs_w * 0.5, abs_cy + abs_h * 0.5


def make_crop_for_box(
    box: tuple[int, float, float, float, float],
    *,
    width: int,
    height: int,
    margin: float,
    min_area_ratio: float,
) -> tuple[int, int, int, int]:
    _, bx1, by1, bx2, by2 = box
    box_w = max(1.0, bx2 - bx1)
    box_h = max(1.0, by2 - by1)
    pad_x = box_w * margin
    pad_y = box_h * margin
    x1 = max(0, int(round(bx1 - pad_x)))
    y1 = max(0, int(round(by1 - pad_y)))
    x2 = min(width, int(round(bx2 + pad_x)))
    y2 = min(height, int(round(by2 + pad_y)))
    if x2 <= x1 or y2 <= y1:
        return 0, 0, width, height

    crop_area = max(1, (x2 - x1) * (y2 - y1))
    target_area = max(crop_area, int(width * height * min_area_ratio))
    target_side = target_area**0.5
    target_w = max(x2 - x1, int(round(target_side)))
    target_h = max(y2 - y1, int(round(target_side)))
    cx = int(round((x1 + x2) * 0.5))
    cy = int(round((y1 + y2) * 0.5))
    x1 = max(0, cx - target_w // 2)
    y1 = max(0, cy - target_h // 2)
    x2 = min(width, x1 + target_w)
    y2 = min(height, y1 + target_h)
    x1 = max(0, x2 - target_w)
    y1 = max(0, y2 - target_h)
    return int(x1), int(y1), int(x2), int(y2)


def transform_rows_to_crop(
    rows: list[tuple[int, float, float, float, float]],
    *,
    width: int,
    height: int,
    crop: tuple[int, int, int, int],
    original_to_new_id: dict[int, int],
    min_keep_ratio: float,
    min_box_size_px: float,
) -> list[str]:
    x1, y1, x2, y2 = crop
    crop_w = max(1.0, float(x2 - x1))
    crop_h = max(1.0, float(y2 - y1))
    lines: list[str] = []
    for row in rows:
        original_id, bx1, by1, bx2, by2 = yolo_to_xyxy(row, width, height)
        if original_id not in original_to_new_id:
            continue
        clipped_x1 = max(bx1, x1)
        clipped_y1 = max(by1, y1)
        clipped_x2 = min(bx2, x2)
        clipped_y2 = min(by2, y2)
        clipped_w = clipped_x2 - clipped_x1
        clipped_h = clipped_y2 - clipped_y1
        original_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        kept_area = max(0.0, clipped_w) * max(0.0, clipped_h)
        if clipped_w < min_box_size_px or clipped_h < min_box_size_px:
            continue
        if kept_area / original_area < min_keep_ratio:
            continue
        new_cx = ((clipped_x1 + clipped_x2) * 0.5 - x1) / crop_w
        new_cy = ((clipped_y1 + clipped_y2) * 0.5 - y1) / crop_h
        new_bw = clipped_w / crop_w
        new_bh = clipped_h / crop_h
        values = [
            str(original_to_new_id[original_id]),
            f"{min(1.0, max(0.0, new_cx)):.6f}",
            f"{min(1.0, max(0.0, new_cy)):.6f}",
            f"{min(1.0, max(0.0, new_bw)):.6f}",
            f"{min(1.0, max(0.0, new_bh)):.6f}",
        ]
        lines.append(" ".join(values))
    return lines


def remap_full_rows(rows: list[tuple[int, float, float, float, float]], original_to_new_id: dict[int, int]) -> list[str]:
    lines: list[str] = []
    for class_id, cx, cy, bw, bh in rows:
        if class_id not in original_to_new_id:
            continue
        lines.append(f"{original_to_new_id[class_id]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def build_repeated_train_images(
    images: list[Path],
    *,
    original_id_to_name: dict[int, str],
    negative_count: int,
    seed: int,
) -> tuple[list[Path], dict[str, Any]]:
    rng = random.Random(seed)
    positive_by_combo: dict[tuple[str, ...], list[Path]] = defaultdict(list)
    negatives: list[Path] = []
    for image_path in images:
        combo = combo_for_rows(parse_label(label_path_for_image(image_path)), original_id_to_name)
        if combo:
            positive_by_combo[combo].append(image_path)
        else:
            negatives.append(image_path)
    for bucket in positive_by_combo.values():
        rng.shuffle(bucket)
    rng.shuffle(negatives)

    repeated: list[Path] = []
    repeat_summary: dict[str, Any] = {}
    for combo, bucket in sorted(positive_by_combo.items(), key=lambda item: (len(item[0]), item[0])):
        repeat_factor = int(COMBO_REPEAT_POLICY.get(combo, 1))
        for image_path in bucket:
            repeated.extend([image_path] * repeat_factor)
        repeat_summary[str(combo)] = {
            "unique_images": len(bucket),
            "repeat_factor": repeat_factor,
            "materialized_images": len(bucket) * repeat_factor,
        }
    sampled_negatives = negatives[: max(0, int(negative_count))]
    repeated.extend(sampled_negatives)
    rng.shuffle(repeated)
    return repeated, {
        "positive_unique_images": sum(len(bucket) for bucket in positive_by_combo.values()),
        "negative_unique_images_available": len(negatives),
        "negative_images_sampled": len(sampled_negatives),
        "repeat_summary": repeat_summary,
        "materialized_train_full_images": len(repeated),
    }


def materialize_split(
    *,
    split_name: str,
    images: list[Path],
    output_root: Path,
    original_to_new_id: dict[int, int],
    original_id_to_name: dict[int, str],
    link_mode: str,
    train_crop_repeats: bool,
    crop_margin: float,
    crop_min_area_ratio: float,
    crop_min_keep_ratio: float,
    min_box_size_px: float,
    jpeg_quality: int,
    max_train_crop_images: int,
) -> dict[str, Any]:
    image_output_dir = output_root / "images" / split_name
    label_output_dir = output_root / "labels" / split_name
    list_path = output_root / f"{split_name}.txt"
    class_counter: Counter[int] = Counter()
    image_presence_counter: Counter[int] = Counter()
    positive_images = 0
    empty_images = 0
    crop_images = 0
    full_images = 0
    written_images: list[str] = []
    crop_seen_sources: set[str] = set()

    for index, image_path in enumerate(images, start=1):
        if not image_path.exists():
            continue
        rows = parse_label(label_path_for_image(image_path))
        full_lines = remap_full_rows(rows, original_to_new_id)
        target_name = f"{index:06d}_full_{image_path.stem}{image_path.suffix}"
        target_image = image_output_dir / target_name
        target_label = label_output_dir / f"{Path(target_name).stem}.txt"
        link_or_copy(image_path, target_image, link_mode)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        target_label.write_text("\n".join(full_lines) + ("\n" if full_lines else ""), encoding="utf-8")
        written_images.append(str(target_image.resolve()))
        full_images += 1
        if full_lines:
            positive_images += 1
        else:
            empty_images += 1
        present_new_ids = {int(line.split()[0]) for line in full_lines}
        for new_id in present_new_ids:
            image_presence_counter[new_id] += 1
        for line in full_lines:
            class_counter[int(line.split()[0])] += 1

        source_key = str(image_path.resolve())
        crop_budget_available = max_train_crop_images <= 0 or crop_images < max_train_crop_images
        if train_crop_repeats and full_lines and crop_budget_available and source_key not in crop_seen_sources:
            crop_seen_sources.add(source_key)
            image, width, height = read_image(image_path)
            weak_boxes = [yolo_to_xyxy(row, width, height) for row in rows if row[0] in original_to_new_id]
            for box_index, box in enumerate(weak_boxes, start=1):
                class_name = original_id_to_name[int(box[0])]
                repeat_count = int(CROP_REPEAT_BY_CLASS.get(class_name, 1))
                crop = make_crop_for_box(
                    box,
                    width=width,
                    height=height,
                    margin=crop_margin,
                    min_area_ratio=crop_min_area_ratio,
                )
                crop_lines = transform_rows_to_crop(
                    rows,
                    width=width,
                    height=height,
                    crop=crop,
                    original_to_new_id=original_to_new_id,
                    min_keep_ratio=crop_min_keep_ratio,
                    min_box_size_px=min_box_size_px,
                )
                if not crop_lines:
                    continue
                cropped = crop_image(image, crop)
                for repeat_index in range(repeat_count):
                    if max_train_crop_images > 0 and crop_images >= max_train_crop_images:
                        break
                    crop_name = (
                        f"{index:06d}_crop{box_index:02d}_rep{repeat_index:02d}_"
                        f"{class_name.replace('/', '_').replace(' ', '')}_{image_path.stem}.jpg"
                    )
                    crop_image_path = image_output_dir / crop_name
                    crop_label_path = label_output_dir / f"{Path(crop_name).stem}.txt"
                    save_image(cropped, crop_image_path, jpeg_quality)
                    crop_label_path.parent.mkdir(parents=True, exist_ok=True)
                    crop_label_path.write_text("\n".join(crop_lines) + "\n", encoding="utf-8")
                    written_images.append(str(crop_image_path.resolve()))
                    crop_images += 1
                    positive_images += 1
                    crop_present_ids = {int(line.split()[0]) for line in crop_lines}
                    for new_id in crop_present_ids:
                        image_presence_counter[new_id] += 1
                    for line in crop_lines:
                        class_counter[int(line.split()[0])] += 1

        if index % 250 == 0:
            print(
                json.dumps(
                    {
                        "stage": "weak3_anatomy_roi_materialize_progress",
                        "split": split_name,
                        "processed_source": index,
                        "written_images": len(written_images),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    list_path.write_text("\n".join(written_images) + ("\n" if written_images else ""), encoding="utf-8")
    return {
        "split": split_name,
        "list": str(list_path.resolve()),
        "images": len(written_images),
        "full_images": full_images,
        "crop_images": crop_images,
        "positive_images": positive_images,
        "empty_images": empty_images,
        "boxes_by_new_class_id": {str(key): value for key, value in sorted(class_counter.items())},
        "image_presence_by_new_class_id": {str(key): value for key, value in sorted(image_presence_counter.items())},
    }


def build_subset(args: argparse.Namespace) -> dict[str, Any]:
    source_yaml = Path(args.source_yaml)
    source = read_yaml(source_yaml)
    source_names = [str(item) for item in source["names"]]
    missing = [name for name in args.classes if name not in source_names]
    if missing:
        raise ValueError(f"Missing classes in source YAML: {missing}")
    original_ids = [source_names.index(name) for name in args.classes]
    original_to_new_id = {original_id: new_id for new_id, original_id in enumerate(original_ids)}
    original_id_to_name = {original_id: source_names[original_id] for original_id in original_ids}

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    train_images = read_list(Path(source["train"]))
    val_images = read_list(Path(source["val"]))
    test_images = read_list(Path(source["test"]))
    repeated_train_images, sampling_summary = build_repeated_train_images(
        train_images,
        original_id_to_name=original_id_to_name,
        negative_count=int(args.negative_count),
        seed=int(args.seed),
    )
    print(json.dumps({"stage": "weak3_anatomy_roi_sampling_done", **sampling_summary}, ensure_ascii=False), flush=True)

    common = {
        "output_root": output_root,
        "original_to_new_id": original_to_new_id,
        "original_id_to_name": original_id_to_name,
        "link_mode": args.link_mode,
        "crop_margin": float(args.crop_margin),
        "crop_min_area_ratio": float(args.crop_min_area_ratio),
        "crop_min_keep_ratio": float(args.crop_min_keep_ratio),
        "min_box_size_px": float(args.min_box_size_px),
        "jpeg_quality": int(args.jpeg_quality),
        "max_train_crop_images": int(args.max_train_crop_images),
    }
    split_summaries = {
        "train": materialize_split(
            split_name="train",
            images=repeated_train_images,
            train_crop_repeats=True,
            **common,
        ),
        "val": materialize_split(
            split_name="val",
            images=val_images,
            train_crop_repeats=False,
            **common,
        ),
        "test": materialize_split(
            split_name="test",
            images=test_images,
            train_crop_repeats=False,
            **common,
        ),
    }
    data_yaml = {
        "path": str(output_root.resolve()),
        "train": str((output_root / "train.txt").resolve()),
        "val": str((output_root / "val.txt").resolve()),
        "test": str((output_root / "test.txt").resolve()),
        "nc": len(args.classes),
        "names": list(args.classes),
        "weak3_anatomy_roi_remap": {
            "source_yaml": str(source_yaml.resolve()),
            "source_names": source_names,
            "original_to_new_id": {str(key): value for key, value in original_to_new_id.items()},
            "classes": list(args.classes),
            "negative_count": int(args.negative_count),
            "seed": int(args.seed),
            "link_mode": args.link_mode,
            "combo_repeat_policy": {str(key): value for key, value in COMBO_REPEAT_POLICY.items()},
            "crop_repeat_by_class": CROP_REPEAT_BY_CLASS,
            "crop_margin": float(args.crop_margin),
            "crop_min_area_ratio": float(args.crop_min_area_ratio),
            "crop_min_keep_ratio": float(args.crop_min_keep_ratio),
            "max_train_crop_images": int(args.max_train_crop_images),
            "note": "Real images only. Train split adds lesion-neighborhood crops from real labeled weak3 boxes; val/test remain full images.",
        },
    }
    output_yaml = Path(args.output_yaml)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = {
        "data_yaml": str(output_yaml.resolve()),
        "output_root": str(output_root.resolve()),
        "source_yaml": str(source_yaml.resolve()),
        "classes": list(args.classes),
        "original_ids": original_ids,
        "original_to_new_id": {str(key): value for key, value in original_to_new_id.items()},
        "sampling_summary": sampling_summary,
        "splits": split_summaries,
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a real weak3 anatomy/lesion ROI detection subset.")
    parser.add_argument("--source-yaml", default=r"E:\biyesheji\configs\data_splits\data_patientfix_20260423_patientfix.yaml")
    parser.add_argument("--output-root", default=r"C:\Users\46523\Desktop\datasets\yolo_weak3_anatomy_roi_20260503")
    parser.add_argument("--output-yaml", default=r"E:\biyesheji\configs\data_splits\data_patientfix_20260503_weak3_anatomy_roi.yaml")
    parser.add_argument("--summary-json", default=r"E:\biyesheji\configs\data_splits\patientfix_20260503_weak3_anatomy_roi_summary.json")
    parser.add_argument("--classes", nargs="+", default=WEAK3_CLASSES)
    parser.add_argument("--negative-count", type=int, default=450)
    parser.add_argument("--seed", type=int, default=53032)
    parser.add_argument("--link-mode", choices=["hardlink", "copy"], default="hardlink")
    parser.add_argument("--crop-margin", type=float, default=3.2)
    parser.add_argument("--crop-min-area-ratio", type=float, default=0.18)
    parser.add_argument("--crop-min-keep-ratio", type=float, default=0.82)
    parser.add_argument("--min-box-size-px", type=float, default=3.0)
    parser.add_argument("--jpeg-quality", type=int, default=96)
    parser.add_argument("--max-train-crop-images", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    summary = build_subset(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
