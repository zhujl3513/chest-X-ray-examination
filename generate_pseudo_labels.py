from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from ultralytics import YOLO

import yaml

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate YOLO pseudo labels from one or more detection models.")
    parser.add_argument("--weights", nargs="+", required=True, help="One or more YOLO weight files.")
    parser.add_argument("--source-dir", required=True, help="Directory containing unlabeled images.")
    parser.add_argument("--output-root", required=True, help="Output root for pseudo dataset.")
    parser.add_argument("--data-yaml", default=None, help="Optional base dataset yaml to emit a merged train yaml.")
    parser.add_argument("--device", default="0", help="CUDA device, for example 0 or 1.")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.55, help="IoU threshold used during fusion.")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--min-model-votes", type=int, default=1, help="Minimum matched models to keep a box.")
    parser.add_argument("--copy-mode", choices=("copy", "hardlink"), default="hardlink")
    parser.add_argument("--save-vis", action="store_true")
    return parser.parse_args()


def list_images(source_dir: Path) -> list[Path]:
    return sorted(path for path in source_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def xyxy_iou(box1: list[float], box2: list[float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    denom = area1 + area2 - inter
    return inter / denom if denom > 0 else 0.0


def fuse_predictions(predictions: list[list[dict[str, Any]]], iou_thr: float, min_votes: int) -> list[dict[str, Any]]:
    fused: list[dict[str, Any]] = []
    all_boxes = [box for model_boxes in predictions for box in model_boxes]
    all_boxes.sort(key=lambda item: item["confidence"], reverse=True)
    for candidate in all_boxes:
        matched_group = None
        for group in fused:
            if group["class_id"] != candidate["class_id"]:
                continue
            if xyxy_iou(group["xyxy"], candidate["xyxy"]) >= iou_thr:
                matched_group = group
                break
        if matched_group is None:
            fused.append(
                {
                    "class_id": candidate["class_id"],
                    "xyxy": candidate["xyxy"][:],
                    "confidence": candidate["confidence"],
                    "weight_sum": candidate["confidence"],
                    "votes": {candidate["model_index"]},
                }
            )
            continue
        total_weight = matched_group["weight_sum"] + candidate["confidence"]
        matched_group["xyxy"] = [
            (matched_group["xyxy"][idx] * matched_group["weight_sum"] + candidate["xyxy"][idx] * candidate["confidence"])
            / total_weight
            for idx in range(4)
        ]
        matched_group["weight_sum"] = total_weight
        matched_group["confidence"] = max(matched_group["confidence"], candidate["confidence"])
        matched_group["votes"].add(candidate["model_index"])
    kept = []
    for group in fused:
        if len(group["votes"]) < min_votes:
            continue
        group["votes"] = len(group["votes"])
        kept.append(group)
    return kept


def boxes_to_yolo_lines(boxes: list[dict[str, Any]], image_width: int, image_height: int) -> list[str]:
    lines: list[str] = []
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        x_center = ((x1 + x2) * 0.5) / image_width
        y_center = ((y1 + y2) * 0.5) / image_height
        width = (x2 - x1) / image_width
        height = (y2 - y1) / image_height
        if width <= 0 or height <= 0:
            continue
        lines.append(f'{int(box["class_id"])} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}')
    return lines


def draw_boxes(image_path: Path, boxes: list[dict[str, Any]], target_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        label = f'{box["class_id"]}:{box["confidence"]:.2f}'
        draw.rectangle((x1, y1, x2, y2), outline="lime", width=3)
        draw.text((x1 + 2, max(0.0, y1 - 14)), label, fill="lime")
    image.save(target_path)


def resolve_data_path(data_yaml_path: Path, value: Any) -> Any:
    if isinstance(value, list):
        return [resolve_data_path(data_yaml_path, item) for item in value]
    if not isinstance(value, str) or not value:
        return value
    candidate = Path(value)
    if candidate.is_absolute():
        return str(candidate)
    root = data_yaml_path.parent
    yaml_path_root = Path(str(root / value))
    return str(yaml_path_root.resolve())


def copy_or_link(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    if mode == "hardlink":
        os.link(source, target)
    else:
        shutil.copy2(source, target)


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir).resolve()
    output_root = Path(args.output_root).resolve()
    images_out = output_root / "images" / "train"
    labels_out = output_root / "labels" / "train"
    visuals_out = output_root / "visuals"
    images = list_images(source_dir)
    if not images:
        raise FileNotFoundError(f"未在 {source_dir} 找到可用图片。")

    models = [YOLO(str(Path(weight).resolve())) for weight in args.weights]
    manifest: dict[str, Any] = {
        "weights": [str(Path(weight).resolve()) for weight in args.weights],
        "source_dir": str(source_dir),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "min_model_votes": args.min_model_votes,
        "images": [],
    }

    for image_path in images:
        per_model_boxes: list[list[dict[str, Any]]] = []
        for model_index, model in enumerate(models):
            result = model.predict(
                source=str(image_path),
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                max_det=args.max_det,
                device=args.device,
                verbose=False,
            )[0]
            boxes = []
            names = result.names if hasattr(result, "names") else {}
            for cls_id, conf, xyxy in zip(
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
            ):
                boxes.append(
                    {
                        "class_id": int(cls_id),
                        "class_name": names.get(int(cls_id), str(int(cls_id))),
                        "confidence": float(conf),
                        "xyxy": [float(v) for v in xyxy],
                        "model_index": model_index,
                    }
                )
            per_model_boxes.append(boxes)

        fused = fuse_predictions(per_model_boxes, iou_thr=args.iou, min_votes=args.min_model_votes)
        image = Image.open(image_path)
        width, height = image.size
        relative_name = image_path.relative_to(source_dir)
        target_image = images_out / relative_name
        target_label = labels_out / relative_name.with_suffix(".txt")
        copy_or_link(image_path, target_image, args.copy_mode)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        target_label.write_text("\n".join(boxes_to_yolo_lines(fused, width, height)), encoding="utf-8")
        if args.save_vis:
            vis_target = visuals_out / relative_name
            vis_target.parent.mkdir(parents=True, exist_ok=True)
            draw_boxes(image_path, fused, vis_target)
        manifest["images"].append(
            {
                "image": str(target_image),
                "label": str(target_label),
                "box_count": len(fused),
                "boxes": fused,
            }
        )

    manifest_path = output_root / "pseudo_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.data_yaml:
        data_yaml_path = Path(args.data_yaml).resolve()
        base_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
        merged_cfg = dict(base_cfg)
        base_train = resolve_data_path(data_yaml_path, base_cfg.get("train"))
        merged_cfg["train"] = [base_train, str(images_out)]
        if "val" in base_cfg:
            merged_cfg["val"] = resolve_data_path(data_yaml_path, base_cfg.get("val"))
        if "test" in base_cfg:
            merged_cfg["test"] = resolve_data_path(data_yaml_path, base_cfg.get("test"))
        merged_cfg["path"] = str(output_root)
        merged_cfg["pseudo_root"] = str(output_root)
        merged_cfg_path = output_root / "data_with_pseudo.yaml"
        merged_cfg_path.write_text(yaml.safe_dump(merged_cfg, allow_unicode=False, sort_keys=False), encoding="utf-8")

    print(json.dumps({"status": "ok", "images": len(images), "output_root": str(output_root)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
