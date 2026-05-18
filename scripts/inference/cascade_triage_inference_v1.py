from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO


DEFAULT_DETECTOR_NAMES = [
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Consolidation",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
    "Pleural effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
]


def _resolve_device(device: Any) -> str:
    requested = str(device)
    if requested.lower() != "auto":
        return requested
    try:
        torch = __import__("torch")
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _to_uint8_image(array: np.ndarray) -> np.ndarray:
    image = np.asarray(array)
    if image.ndim == 3 and image.shape[0] in {1, 3} and image.shape[-1] not in {1, 3}:
        image = np.moveaxis(image, 0, -1)
    image = np.squeeze(image)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"不支持的图像形状: {tuple(image.shape)}")
    image = image.astype(np.float32)
    finite_mask = np.isfinite(image)
    if not finite_mask.any():
        return np.zeros_like(image, dtype=np.uint8)
    valid_values = image[finite_mask]
    min_value = float(valid_values.min())
    max_value = float(valid_values.max())
    if max_value <= min_value:
        return np.zeros_like(image, dtype=np.uint8)
    if min_value >= 0.0 and max_value <= 255.0:
        return np.clip(image, 0, 255).astype(np.uint8)
    return ((image - min_value) / (max_value - min_value) * 255.0).clip(0, 255).astype(np.uint8)


def _load_image(image_path: Path) -> Image.Image:
    if image_path.suffix.lower() == ".npy":
        return Image.fromarray(_to_uint8_image(np.load(image_path)))
    return Image.open(image_path).convert("RGB")


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, list):
        return value
    return list(value)


def _load_detector_class() -> type[Any]:
    try:
        module = importlib.import_module("rfdetr")
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境缺少 rfdetr 包，无法执行级联检测。") from exc
    for class_name in ("RFDETRBase", "RFDETRLarge", "RFDETRMedium", "RFDETRSmall", "RFDETRNano"):
        model_class = getattr(module, class_name, None)
        if model_class is not None:
            return model_class
    raise AttributeError("rfdetr 包中未找到可用的 RF-DETR 模型类。")


def _extract_classifier_result(result: Any, names: dict[int, str] | list[str]) -> tuple[str, float, list[dict[str, Any]]]:
    probs = getattr(result, "probs", None)
    if probs is None:
        raise RuntimeError("分类结果缺少 probs 字段。")
    top1_index = int(getattr(probs, "top1"))
    top1_confidence = float(getattr(probs, "top1conf"))
    label = names[top1_index] if isinstance(names, list) else names.get(top1_index, str(top1_index))
    raw_scores = _as_list(getattr(probs, "data", None))
    ranking = []
    for class_index, score in enumerate(raw_scores):
        class_name = names[class_index] if isinstance(names, list) else names.get(class_index, str(class_index))
        ranking.append({"class_id": class_index, "label": class_name, "confidence": float(score)})
    ranking.sort(key=lambda item: item["confidence"], reverse=True)
    return label, top1_confidence, ranking


def _extract_detector_boxes(detections: Any, class_names: list[str], confidence_threshold: float) -> list[dict[str, Any]]:
    xyxy = getattr(detections, "xyxy", None)
    confidence = getattr(detections, "confidence", None)
    class_id = getattr(detections, "class_id", None)
    if xyxy is None and hasattr(detections, "data") and isinstance(detections.data, dict):
        xyxy = detections.data.get("xyxy")
        confidence = detections.data.get("confidence", confidence)
        class_id = detections.data.get("class_id", class_id)
    boxes_raw = _as_list(xyxy)
    confidence_raw = _as_list(confidence)
    class_ids_raw = _as_list(class_id)
    output = []
    for index, coords in enumerate(boxes_raw):
        score = float(confidence_raw[index]) if index < len(confidence_raw) else 0.0
        if score < confidence_threshold:
            continue
        current_class_id = int(class_ids_raw[index]) if index < len(class_ids_raw) else 0
        label = class_names[current_class_id] if 0 <= current_class_id < len(class_names) else str(current_class_id)
        output.append(
            {
                "class_id": current_class_id,
                "label": label,
                "confidence": score,
                "xyxy": [float(value) for value in coords],
            }
        )
    return output


def _draw_boxes(image: Image.Image, boxes: list[dict[str, Any]]) -> Image.Image:
    annotated = image.copy()
    drawer = ImageDraw.Draw(annotated)
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        text = f"{box['label']} {box['confidence']:.3f}"
        drawer.rectangle((x1, y1, x2, y2), outline="red", width=3)
        drawer.text((x1 + 2, max(0.0, y1 - 18)), text, fill="red")
    return annotated


def _load_detector_class_names(path: str | None) -> list[str]:
    if not path:
        return DEFAULT_DETECTOR_NAMES
    yaml_module = importlib.import_module("yaml")
    payload = yaml_module.safe_load(Path(path).read_text(encoding="utf-8"))
    names = payload.get("names", [])
    return list(names) if isinstance(names, list) else DEFAULT_DETECTOR_NAMES


def run_inference(config: dict[str, Any]) -> dict[str, Any]:
    source_path = Path(config["source"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = _resolve_device(config["device"])

    classifier = YOLO(config["classifier_weights"])
    image = _load_image(source_path).convert("RGB")
    classify_results = classifier.predict(source=np.asarray(image), device=resolved_device, imgsz=int(config["imgsz"]), verbose=False)
    classify_result = classify_results[0]
    classifier_names = getattr(classify_result, "names", getattr(classifier, "names", {}))
    predicted_label, predicted_confidence, ranking = _extract_classifier_result(classify_result, classifier_names)

    positive_labels = {label.strip().upper() for label in str(config["positive_labels"]).split(",") if label.strip()}
    trigger_detection = predicted_label.upper() in positive_labels and predicted_confidence >= float(config["cls_trigger_threshold"])
    detector_class_names = _load_detector_class_names(config.get("detector_names_yaml"))
    boxes: list[dict[str, Any]] = []
    detector_used = False

    if trigger_detection:
        detector_weights = config.get("detector_weights")
        if not detector_weights:
            raise RuntimeError("分类结果触发检测，但未提供 detector_weights。")
        detector_class = _load_detector_class()
        detector = detector_class(pretrain_weights=detector_weights)
        detections = detector.predict(np.asarray(image))
        boxes = _extract_detector_boxes(detections, detector_class_names, float(config["detector_conf_threshold"]))
        detector_used = True

    annotated = _draw_boxes(image, boxes) if boxes else image
    output_image_path = output_dir / f"{source_path.stem}_cascade_result.png"
    annotated.save(output_image_path)
    summary = {
        "source": str(source_path),
        "output_image": str(output_image_path),
        "classifier_weights": config["classifier_weights"],
        "detector_weights": config.get("detector_weights"),
        "device": config["device"],
        "resolved_device": resolved_device,
        "cls_trigger_threshold": float(config["cls_trigger_threshold"]),
        "detector_conf_threshold": float(config["detector_conf_threshold"]),
        "predicted_label": predicted_label,
        "predicted_confidence": predicted_confidence,
        "trigger_detection": trigger_detection,
        "detector_used": detector_used,
        "classification_ranking": ranking,
        "detections": boxes,
    }
    summary_path = output_dir / f"{source_path.stem}_cascade_result.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--classifier-weights", dest="classifier_weights", required=True)
    parser.add_argument("--detector-weights", dest="detector_weights", default=None)
    parser.add_argument("--output-dir", dest="output_dir", default=r"E:\biyesheji\runs\cascade_infer")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--positive-labels", dest="positive_labels", default="PNEUMONIA,COVID19,ABNORMAL")
    parser.add_argument("--cls-trigger-threshold", dest="cls_trigger_threshold", type=float, default=0.5)
    parser.add_argument("--detector-conf-threshold", dest="detector_conf_threshold", type=float, default=0.1)
    parser.add_argument("--detector-names-yaml", dest="detector_names_yaml", default=r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml")
    args = parser.parse_args()
    run_inference(vars(args))


if __name__ == "__main__":
    main()
