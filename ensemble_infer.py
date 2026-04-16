from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from ultralytics import YOLO

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble multiple YOLO detectors with confidence-weighted box fusion.")
    parser.add_argument("--weights", nargs="+", required=True, help="One or more YOLO weight files.")
    parser.add_argument("--source", required=True, help="Image file or directory to run inference on.")
    parser.add_argument("--output-dir", required=True, help="Directory for merged outputs.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.55, help="IoU threshold used during fusion.")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--min-model-votes", type=int, default=1)
    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--save-vis", action="store_true")
    return parser.parse_args()


def gather_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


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
                    "class_name": candidate["class_name"],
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


def to_yolo_lines(boxes: list[dict[str, Any]], width: int, height: int) -> list[str]:
    lines = []
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        xc = ((x1 + x2) * 0.5) / width
        yc = ((y1 + y2) * 0.5) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f'{int(box["class_id"])} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {box["confidence"]:.6f}')
    return lines


def render_boxes(image_path: Path, boxes: list[dict[str, Any]], target_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        text = f'{box["class_name"]} {box["confidence"]:.2f}'
        draw.rectangle((x1, y1, x2, y2), outline="cyan", width=3)
        draw.text((x1 + 2, max(0.0, y1 - 14)), text, fill="cyan")
    image.save(target_path)


def main() -> None:
    args = parse_args()
    source = Path(args.source).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    models = [YOLO(str(Path(weight).resolve())) for weight in args.weights]
    images = gather_images(source)
    if not images:
        raise FileNotFoundError(f"未在 {source} 找到可推理图片。")

    summary: dict[str, Any] = {
        "weights": [str(Path(weight).resolve()) for weight in args.weights],
        "source": str(source),
        "results": [],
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
            names = result.names if hasattr(result, "names") else {}
            model_boxes = []
            for cls_id, conf, xyxy in zip(
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
            ):
                cls_id = int(cls_id)
                model_boxes.append(
                    {
                        "class_id": cls_id,
                        "class_name": names.get(cls_id, str(cls_id)),
                        "confidence": float(conf),
                        "xyxy": [float(v) for v in xyxy],
                        "model_index": model_index,
                    }
                )
            per_model_boxes.append(model_boxes)

        fused = fuse_predictions(per_model_boxes, iou_thr=args.iou, min_votes=args.min_model_votes)
        relative = image_path.name if source.is_file() else str(image_path.relative_to(source))
        target_stem = output_dir / Path(relative)
        target_stem.parent.mkdir(parents=True, exist_ok=True)
        width, height = Image.open(image_path).size

        if args.save_txt:
            (target_stem.with_suffix(".txt")).write_text(
                "\n".join(to_yolo_lines(fused, width, height)),
                encoding="utf-8",
            )
        if args.save_json:
            (target_stem.with_suffix(".json")).write_text(json.dumps(fused, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.save_vis:
            render_boxes(image_path, fused, target_stem.with_suffix(".jpg"))

        summary["results"].append({"image": str(image_path), "prediction_count": len(fused), "boxes": fused})

    (output_dir / "ensemble_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "images": len(images), "output_dir": str(output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
