from __future__ import annotations

import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ultralytics"))

from generate_chest_xray_zh_report import normalize_detections  # noqa: E402
from train_yolo_detection_v1 import (  # noqa: E402
    _patch_ultralytics_custom_modules,
    _patch_ultralytics_detection_loss,
    _patch_ultralytics_multitask_detection,
)
from ultralytics import YOLO  # noqa: E402


IMAGE_PATHS = [
    Path(r"C:\Users\46523\Desktop\6.png"),
    Path(r"C:\Users\46523\Desktop\7.jpg"),
    Path(r"C:\Users\46523\Desktop\8.jpg"),
    Path(r"C:\Users\46523\Desktop\9.jpg"),
]
YOLO_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "bcecls_seq10h_stage3_recallcal_20260427_gpuany_from_stage2_b14w10_r12" / "weights" / "best.pt"
DESKTOP_YOLO_ROOT = Path(r"C:\Users\46523\Desktop\yolo")


def _jsonable_error(exc: BaseException) -> dict[str, str]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    }


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _run_predict_with_fallback(model: YOLO, image_path: Path, conf: float, iou: float, imgsz: int, max_det: int) -> tuple[Any, str, list[dict[str, str]]]:
    errors: list[dict[str, str]] = []
    for device in ("cpu", 0, 1):
        try:
            result = model.predict(
                source=str(image_path),
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                max_det=max_det,
                device=device,
                verbose=False,
                save=False,
            )[0]
            return result, str(device), errors
        except Exception as exc:
            errors.append({"device": str(device), **_jsonable_error(exc)})
    raise RuntimeError(f"YOLO prediction failed on all devices for {image_path}")


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = DESKTOP_YOLO_ROOT / f"batch_{timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "yolo_weights": str(YOLO_WEIGHTS),
        "output_root": str(batch_dir),
        "settings": {
            "conf": 0.10,
            "iou": 0.60,
            "imgsz": 960,
            "max_det": 20,
            "predict_device_order": ["cpu", "0", "1"],
        },
        "cases": [],
    }

    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"YOLO weights not found: {YOLO_WEIGHTS}")
    for image_path in IMAGE_PATHS:
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

    _patch_ultralytics_custom_modules(enable_custom_arch=True)
    _patch_ultralytics_detection_loss()
    _patch_ultralytics_multitask_detection()
    model = YOLO(str(YOLO_WEIGHTS))
    names = getattr(model, "names", {})

    for index, image_path in enumerate(IMAGE_PATHS, start=1):
        case_name = f"{index:02d}_{image_path.stem}"
        case_dir = batch_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        original_copy = case_dir / image_path.name
        shutil.copy2(image_path, original_copy)

        started = time.perf_counter()
        result, predict_device, predict_errors = _run_predict_with_fallback(
            model,
            image_path,
            conf=float(manifest["settings"]["conf"]),
            iou=float(manifest["settings"]["iou"]),
            imgsz=int(manifest["settings"]["imgsz"]),
            max_det=int(manifest["settings"]["max_det"]),
        )
        elapsed = round(time.perf_counter() - started, 3)

        raw_detections: list[dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confs = boxes.conf.detach().cpu().tolist()
            clss = boxes.cls.detach().cpu().tolist()
            for bbox, score, cls_idx in zip(xyxy, confs, clss):
                class_id = int(cls_idx)
                raw_detections.append(
                    {
                        "class_id": class_id,
                        "class_name": _class_name(names, class_id),
                        "confidence": round(float(score), 6),
                        "bbox": [round(float(value), 3) for value in bbox[:4]],
                    }
                )

        with Image.open(image_path) as image_handle:
            width, height = image_handle.size
        detections = normalize_detections(raw_detections, (width, height))

        annotated_path = case_dir / "yolo_annotated.png"
        annotated_bgr = result.plot()
        Image.fromarray(annotated_bgr[..., ::-1]).save(annotated_path)

        detections_json = case_dir / "detections.json"
        detection_payload = {
            "image_path": str(image_path),
            "original_copy": str(original_copy),
            "annotated_image": str(annotated_path),
            "yolo_weights": str(YOLO_WEIGHTS),
            "predict_device": predict_device,
            "predict_errors_before_success": predict_errors,
            "elapsed_sec": elapsed,
            "image_size": {"width": width, "height": height},
            "raw_detections": raw_detections,
            "detections": detections,
        }
        detections_json.write_text(json.dumps(detection_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        manifest["cases"].append(
            {
                "case_name": case_name,
                "input_image": str(image_path),
                "case_dir": str(case_dir),
                "original_copy": str(original_copy),
                "annotated_image": str(annotated_path),
                "detections_json": str(detections_json),
                "detection_count": len(detections),
                "top_confidence": max([float(item.get("confidence", 0.0) or 0.0) for item in detections] or [0.0]),
                "predict_device": predict_device,
                "elapsed_sec": elapsed,
            }
        )

    manifest_path = batch_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_lines = [
        "# YOLO + VLM batch manifest",
        f"- Output root: {batch_dir}",
        f"- YOLO weights: {YOLO_WEIGHTS}",
        "",
        "| Case | Detections | Top confidence | Annotated image |",
        "|---|---:|---:|---|",
    ]
    for case in manifest["cases"]:
        summary_lines.append(
            f"| {case['case_name']} | {case['detection_count']} | {case['top_confidence']:.4f} | {case['annotated_image']} |"
        )
    (batch_dir / "run_manifest.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "output_root": str(batch_dir), "cases": manifest["cases"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
