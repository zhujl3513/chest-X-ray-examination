from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "rf_detr_full14_recallclean_u7k_large2026_20260428" / "train"
MODEL_PATH = ROOT / "runs" / "detect" / "pipeline_s3_14class_transfer_896_20260522_r12" / "weights" / "best.pt"
OUT_DIR = ROOT / "yolo检测测试"

SAMPLE_SIZE = 100
RANDOM_SEED = 20260527

# Match Streamlit frontend defaults.
DETAILED_CONF = 0.45
DETAILED_IOU = 0.60
DETAILED_IMGSZ = 896
CASCADE_ENABLED = True
GATE_CONF = 0.05
GATE_IOU = 0.60
GATE_IMGSZ = 448
GATE_PASS_CONF = 0.15

CLASS_CN = {
    0: "主动脉增宽",
    1: "肺不张",
    2: "钙化",
    3: "心脏增大",
    4: "肺实变",
    5: "间质性肺病",
    6: "浸润",
    7: "肺阴影",
    8: "结节/肿块",
    9: "其他病变",
    10: "胸腔积液",
    11: "胸膜增厚",
    12: "气胸",
    13: "肺纤维化",
}


def collect_images() -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in DATA_DIR.rglob("*") if p.suffix.lower() in exts)


def load_image_for_detect(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    arr = np.array(image)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def box_dict_from_result(result) -> list[dict]:
    boxes = []
    if result.boxes is None:
        return boxes
    for b in result.boxes:
        cls_id = int(b.cls[0].item())
        conf = float(b.conf[0].item())
        xyxy = [float(x) for x in b.xyxy[0].tolist()]
        boxes.append(
            {
                "class_id": cls_id,
                "class_name": result.names.get(cls_id, str(cls_id)) if hasattr(result, "names") else str(cls_id),
                "class_cn": CLASS_CN.get(cls_id, str(cls_id)),
                "confidence": conf,
                "bbox_xyxy": xyxy,
            }
        )
    return boxes


def draw_boxes(image_path: Path, detections: list[dict], out_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    colors = [
        (255, 0, 0),
        (0, 180, 0),
        (0, 80, 255),
        (255, 140, 0),
        (180, 0, 255),
        (0, 180, 180),
        (255, 0, 180),
    ]
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox_xyxy"]
        color = colors[i % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{det['class_cn']} {det['confidence']:.2f}"
        try:
            bbox = draw.textbbox((x1, y1), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            tw, th = len(label) * 8, 16
        y_text = max(0, y1 - th - 4)
        draw.rectangle([x1, y_text, x1 + tw + 6, y_text + th + 4], fill=color)
        draw.text((x1 + 3, y_text + 2), label, fill=(255, 255, 255), font=font)
    image.save(out_path, quality=95)


def run() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    images = collect_images()
    if len(images) < SAMPLE_SIZE:
        raise RuntimeError(f"Not enough images: {len(images)} < {SAMPLE_SIZE}")

    random.seed(RANDOM_SEED)
    sample = random.sample(images, SAMPLE_SIZE)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUT_DIR / f"frontend_yolo_random100_{timestamp}"
    ann_dir = run_dir / "annotated"
    raw_json_dir = run_dir / "json_per_image"
    ann_dir.mkdir(parents=True, exist_ok=True)
    raw_json_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    rows = []
    all_records = []
    class_counter = Counter()
    gate_counter = Counter()
    no_box_reasons = Counter()

    for idx, img_path in enumerate(sample, 1):
        img_bgr = load_image_for_detect(img_path)

        gate_passed = True
        max_gate_conf = None
        gate_num_hints = None
        gate_dets = []
        if CASCADE_ENABLED:
            gate_results = model(img_bgr, conf=GATE_CONF, iou=GATE_IOU, imgsz=GATE_IMGSZ, verbose=False)
            for gr in gate_results:
                gate_dets.extend(box_dict_from_result(gr))
            max_gate_conf = max([d["confidence"] for d in gate_dets], default=0.0)
            gate_num_hints = len(gate_dets)
            gate_passed = max_gate_conf >= GATE_PASS_CONF
        gate_counter["passed" if gate_passed else "skipped"] += 1

        detections = []
        if gate_passed:
            results = model(img_bgr, conf=DETAILED_CONF, iou=DETAILED_IOU, imgsz=DETAILED_IMGSZ, verbose=False)
            for r in results:
                detections.extend(box_dict_from_result(r))

        for det in detections:
            class_counter[det["class_cn"]] += 1

        if not gate_passed:
            no_box_reason = "cascade_gate_skipped"
        elif not detections:
            no_box_reason = "detailed_conf_no_boxes"
        else:
            no_box_reason = ""
        if no_box_reason:
            no_box_reasons[no_box_reason] += 1

        ann_path = ann_dir / f"{idx:03d}_{img_path.stem}_pred.jpg"
        draw_boxes(img_path, detections, ann_path)

        record = {
            "index": idx,
            "image_path": str(img_path),
            "annotated_path": str(ann_path),
            "has_detection": bool(detections),
            "num_detections": len(detections),
            "cascade_enabled": CASCADE_ENABLED,
            "gate_passed": gate_passed,
            "gate_max_confidence": max_gate_conf,
            "gate_num_hints": gate_num_hints,
            "no_box_reason": no_box_reason,
            "detections": detections,
            "gate_detections": gate_dets,
        }
        all_records.append(record)
        (raw_json_dir / f"{idx:03d}_{img_path.stem}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rows.append(
            {
                "index": idx,
                "image_path": str(img_path),
                "annotated_path": str(ann_path),
                "has_detection": int(bool(detections)),
                "num_detections": len(detections),
                "gate_passed": int(gate_passed),
                "gate_max_confidence": "" if max_gate_conf is None else f"{max_gate_conf:.6f}",
                "gate_num_hints": "" if gate_num_hints is None else gate_num_hints,
                "no_box_reason": no_box_reason,
                "classes": ";".join([d["class_cn"] for d in detections]),
                "confidences": ";".join([f"{d['confidence']:.4f}" for d in detections]),
            }
        )
        print(f"[{idx:03d}/{SAMPLE_SIZE}] boxes={len(detections)} gate={gate_passed} {img_path.name}")

    detected_images = sum(1 for r in all_records if r["has_detection"])
    total_boxes = sum(r["num_detections"] for r in all_records)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_dir": str(DATA_DIR),
        "model_path": str(MODEL_PATH),
        "run_dir": str(run_dir),
        "sample_size": SAMPLE_SIZE,
        "random_seed": RANDOM_SEED,
        "thresholds": {
            "cascade_enabled": CASCADE_ENABLED,
            "gate_conf": GATE_CONF,
            "gate_iou": GATE_IOU,
            "gate_imgsz": GATE_IMGSZ,
            "gate_pass_conf": GATE_PASS_CONF,
            "detailed_conf": DETAILED_CONF,
            "detailed_iou": DETAILED_IOU,
            "detailed_imgsz": DETAILED_IMGSZ,
        },
        "detected_images": detected_images,
        "no_detection_images": SAMPLE_SIZE - detected_images,
        "detection_image_rate": detected_images / SAMPLE_SIZE,
        "total_boxes": total_boxes,
        "avg_boxes_per_image": total_boxes / SAMPLE_SIZE,
        "avg_boxes_per_detected_image": total_boxes / detected_images if detected_images else 0,
        "gate_counter": dict(gate_counter),
        "no_box_reasons": dict(no_box_reasons),
        "class_box_counts": dict(class_counter),
    }

    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "all_records.json").write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "YOLO网站同款模型随机100张训练图检测测试汇总",
        "=" * 60,
        f"测试时间: {summary['created_at']}",
        f"数据目录: {DATA_DIR}",
        f"模型权重: {MODEL_PATH}",
        f"输出目录: {run_dir}",
        "",
        "阈值配置（按Streamlit前端默认设置）:",
        f"- 级联模式: {CASCADE_ENABLED}",
        f"- Gate: conf={GATE_CONF}, iou={GATE_IOU}, imgsz={GATE_IMGSZ}, pass_conf={GATE_PASS_CONF}",
        f"- 详细检测: conf={DETAILED_CONF}, iou={DETAILED_IOU}, imgsz={DETAILED_IMGSZ}",
        "",
        "总体结果:",
        f"- 随机样本数: {SAMPLE_SIZE}",
        f"- 至少检测到1个框的图片数: {detected_images}",
        f"- 未检测到框的图片数: {SAMPLE_SIZE - detected_images}",
        f"- 图片级出框率: {detected_images / SAMPLE_SIZE:.2%}",
        f"- 总检测框数: {total_boxes}",
        f"- 平均每张图片框数: {total_boxes / SAMPLE_SIZE:.2f}",
        f"- 平均每张有框图片框数: {summary['avg_boxes_per_detected_image']:.2f}",
        "",
        "无框原因统计:",
    ]
    for k, v in no_box_reasons.items():
        lines.append(f"- {k}: {v}")
    lines += ["", "类别框数统计:"]
    for k, v in class_counter.most_common():
        lines.append(f"- {k}: {v}")
    lines += [
        "",
        "文件说明:",
        "- results.csv: 每张图的检测统计，可用Excel打开",
        "- all_records.json: 全量检测框和gate记录",
        "- json_per_image/: 每张图单独JSON",
        "- annotated/: 每张图的标注结果图；无框图片也会保存原图副本，便于快速查看",
    ]
    (run_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
