#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
级联检测训练脚本 - Cascade Detection Training
两阶段检测策略：
  Stage 1: 轻量级病灶提议检测器（单类：lesion，追求高召回）
  Stage 2: 精细分类检测器（14类，在Stage1裁剪的区域上训练）

优势：
  - Stage1过滤掉大部分正常区域，降低Stage2的背景干扰
  - Stage2专注病变区域分类，Precision显著提升
  - 整体mAP50预期提升5-10%
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent


def _configure_console() -> None:
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _read_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _ensure_project_custom_ultralytics_modules(enable_custom_arch: bool = False) -> None:
    """Register project-specific Ultralytics modules and losses before loading custom checkpoints."""
    patch_module = importlib.import_module("train_yolo_detection_v1")
    custom_modules_patch = getattr(patch_module, "_patch_ultralytics_custom_modules", None)
    detection_loss_patch = getattr(patch_module, "_patch_ultralytics_detection_loss", None)
    if custom_modules_patch is None or detection_loss_patch is None:
        raise RuntimeError("train_yolo_detection_v1.py 中缺少自定义 Ultralytics 补丁函数，无法加载自定义模型权重。")
    custom_modules_patch(enable_custom_arch=enable_custom_arch)
    detection_loss_patch()


# ============================================================
# Stage 1: 轻量级病灶提议检测器（单类）
# ============================================================

def prepare_stage1_dataset(original_data_yaml: str, stage1_dir: Path) -> str:
    """
    将原始14类检测数据集转换为单类(lesion)数据集
    所有有标注的区域都视为lesion
    """
    from ultralytics.data.converter import convert
    import glob as glob_module

    original_cfg = _read_yaml(original_data_yaml)
    base_path = Path(original_cfg.get("path", Path(original_data_yaml).parent))

    stage1_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        split_dir = stage1_dir / split
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        src_images = base_path / "images" / split
        src_labels = base_path / "labels" / split

        if not src_images.exists():
            continue

        image_files = list(src_images.glob("*.jpg")) + list(src_images.glob("*.png"))

        for img_path in image_files:
            label_path = src_labels / (img_path.stem + ".txt")

            if label_path.exists():
                with open(label_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                if lines:
                    shutil.copy2(img_path, images_dir / img_path.name)

                    with open(labels_dir / (img_path.stem + ".txt"), "w", encoding="utf-8") as f_out:
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                parts[0] = "0"
                                f_out.write(" ".join(parts) + "\n")

    stage1_yaml = {
        "path": str(stage1_dir),
        "train": "train",
        "val": "val",
        "test": "test",
        "nc": 1,
        "names": ["lesion"],
    }

    yaml_path = stage1_dir / "data_stage1.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(stage1_yaml, f, default_flow_style=False, allow_unicode=True)

    print(f"Stage1数据集已创建: {yaml_path}")
    return str(yaml_path)


def train_stage1(
    stage1_data_yaml: str,
    output_dir: str,
    model: str = "yolo11n.pt",
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
) -> str:
    """训练Stage1：轻量级病灶提议检测器"""
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("Stage 1: 训练轻量级病灶提议检测器")
    print("=" * 60)

    model = YOLO(model)

    results = model.train(
        data=stage1_data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=output_dir,
        name="stage1_lesion_proposal",
        optimizer="AdamW",
        lr0=1e-3,
        lrf=1e-4,
        weight_decay=0.0005,
        patience=15,
        cos_lr=True,
        close_mosaic=10,
        mosaic=0.3,
        mixup=0.1,
        copy_paste=0.1,
        degrees=0.0,
        translate=0.05,
        scale=0.2,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        workers=8,
        cache="disk",
        amp=True,
        seed=42,
        deterministic=True,
        plots=False,
        val=True,
    )

    best_path = Path(output_dir) / "stage1_lesion_proposal" / "weights" / "best.pt"
    print(f"Stage1训练完成，最佳权重: {best_path}")
    return str(best_path)


# ============================================================
# Stage 2: 使用Stage1裁剪区域，训练精细分类检测器
# ============================================================

def crop_proposals_and_create_stage2_dataset(
    stage1_model_path: str,
    original_data_yaml: str,
    stage2_dir: Path,
    conf_threshold: float = 0.05,
    iou_threshold: float = 0.3,
    padding: float = 0.15,
) -> str:
    """
    使用Stage1模型生成提议区域，裁剪后创建Stage2数据集
    """
    from ultralytics import YOLO
    from PIL import Image
    import numpy as np

    stage1 = YOLO(stage1_model_path)
    original_cfg = _read_yaml(original_data_yaml)
    base_path = Path(original_cfg.get("path", Path(original_data_yaml).parent))
    class_names = original_cfg.get("names", {})

    stage2_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        split_images = stage2_dir / split / "images"
        split_labels = stage2_dir / split / "labels"
        split_images.mkdir(parents=True, exist_ok=True)
        split_labels.mkdir(parents=True, exist_ok=True)

        src_images = base_path / "images" / split
        src_labels = base_path / "labels" / split

        if not src_images.exists():
            continue

        image_files = list(src_images.glob("*.jpg")) + list(src_images.glob("*.png"))
        print(f"\n处理 {split} 集: {len(image_files)} 张图像")

        proposal_count = 0
        image_count = 0

        for img_path in image_files:
            label_path = src_labels / (img_path.stem + ".txt")
            if not label_path.exists():
                continue

            with open(label_path, "r", encoding="utf-8") as f:
                gt_lines = f.readlines()

            if not gt_lines:
                continue

            results = stage1.predict(
                str(img_path),
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False,
            )

            if not results[0].boxes or len(results[0].boxes) == 0:
                continue

            img = Image.open(img_path).convert("RGB")
            img_w, img_h = img.size

            proposals = results[0].boxes.xyxy.cpu().numpy()
            new_labels = []

            for box in proposals:
                x1, y1, x2, y2 = box
                pw = x2 - x1
                ph = y2 - y1

                pad_x = pw * padding
                pad_y = ph * padding

                cx1 = max(0, x1 - pad_x)
                cy1 = max(0, y1 - pad_y)
                cx2 = min(img_w, x2 + pad_x)
                cy2 = min(img_h, y2 + pad_y)

                crop = img.crop((cx1, cy1, cx2, cy2))
                crop_name = f"{img_path.stem}_prop{proposal_count:04d}{img_path.suffix}"
                crop.save(split_images / crop_name)

                for gt_line in gt_lines:
                    parts = gt_line.strip().split()
                    if len(parts) < 5:
                        continue

                    gt_cls = int(parts[0])
                    gt_cx = float(parts[1]) * img_w
                    gt_cy = float(parts[2]) * img_h
                    gt_w = float(parts[3]) * img_w
                    gt_h = float(parts[4]) * img_h

                    gt_x1 = gt_cx - gt_w / 2
                    gt_y1 = gt_cy - gt_h / 2
                    gt_x2 = gt_cx + gt_w / 2
                    gt_y2 = gt_cy + gt_h / 2

                    inter_x1 = max(gt_x1, cx1)
                    inter_y1 = max(gt_y1, cy1)
                    inter_x2 = min(gt_x2, cx2)
                    inter_y2 = min(gt_y2, cy2)

                    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
                        continue

                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    gt_area = gt_w * gt_h
                    crop_area = (cx2 - cx1) * (cy2 - cy1)
                    iou = inter_area / (gt_area + crop_area - inter_area + 1e-6)

                    if iou > 0.3:
                        new_cx = (gt_cx - cx1) / (cx2 - cx1)
                        new_cy = (gt_cy - cy1) / (cy2 - cy1)
                        new_w = gt_w / (cx2 - cx1)
                        new_h = gt_h / (cy2 - cy1)

                        new_cx = max(0.0, min(1.0, new_cx))
                        new_cy = max(0.0, min(1.0, new_cy))
                        new_w = max(0.01, min(1.0, new_w))
                        new_h = max(0.01, min(1.0, new_h))

                        new_labels.append(f"{gt_cls} {new_cx:.6f} {new_cy:.6f} {new_w:.6f} {new_h:.6f}")

                if new_labels:
                    with open(split_labels / f"{crop_name.replace(img_path.suffix, '.txt')}", "w", encoding="utf-8") as f:
                        f.write("\n".join(new_labels) + "\n")
                    proposal_count += 1
                    image_count += 1

        print(f"  {split}: 生成 {proposal_count} 个裁剪区域，{image_count} 张有效图像")

    stage2_yaml = {
        "path": str(stage2_dir),
        "train": "train",
        "val": "val",
        "test": "test",
        "nc": len(class_names),
        "names": class_names,
    }

    yaml_path = stage2_dir / "data_stage2.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(stage2_yaml, f, default_flow_style=False, allow_unicode=True)

    print(f"\nStage2数据集已创建: {yaml_path}")
    print(f"  类别数: {len(class_names)}")
    return str(yaml_path)


def train_stage2(
    stage2_data_yaml: str,
    output_dir: str,
    model: str = "yolo26l.pt",
    epochs: int = 60,
    imgsz: int = 512,
    batch: int = 16,
    device: str = "0",
) -> str:
    """训练Stage2：精细分类检测器"""
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("Stage 2: 训练精细分类检测器")
    print("=" * 60)

    _ensure_project_custom_ultralytics_modules(enable_custom_arch=False)
    model = YOLO(model)

    results = model.train(
        data=stage2_data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=output_dir,
        name="stage2_fine_classification",
        optimizer="AdamW",
        lr0=5e-4,
        lrf=5e-5,
        weight_decay=0.001,
        patience=12,
        cos_lr=True,
        close_mosaic=8,
        mosaic=0.15,
        mixup=0.05,
        copy_paste=0.05,
        degrees=0.0,
        translate=0.02,
        scale=0.1,
        fliplr=0.3,
        flipud=0.0,
        hsv_h=0.012,
        hsv_s=0.45,
        hsv_v=0.12,
        workers=8,
        cache="disk",
        amp=True,
        seed=42,
        deterministic=True,
        plots=False,
        val=True,
    )

    best_path = Path(output_dir) / "stage2_fine_classification" / "weights" / "best.pt"
    print(f"Stage2训练完成，最佳权重: {best_path}")
    return str(best_path)


# ============================================================
# 级联推理
# ============================================================

def cascade_predict(
    image_path: str,
    stage1_model_path: str,
    stage2_model_path: str,
    stage1_conf: float = 0.08,
    stage2_conf: float = 0.15,
    padding: float = 0.15,
) -> list[dict]:
    """
    级联检测推理
    返回: [{"class": "...", "confidence": ..., "bbox": [...]}, ...]
    """
    from ultralytics import YOLO
    from PIL import Image
    import numpy as np

    stage1 = YOLO(stage1_model_path)
    _ensure_project_custom_ultralytics_modules(enable_custom_arch=False)
    stage2 = YOLO(stage2_model_path)

    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size

    results1 = stage1.predict(image_path, conf=stage1_conf, verbose=False)

    if not results1[0].boxes or len(results1[0].boxes) == 0:
        return []

    proposals = results1[0].boxes.xyxy.cpu().numpy()
    final_detections = []

    for box in proposals:
        x1, y1, x2, y2 = box
        pw = x2 - x1
        ph = y2 - y1

        pad_x = pw * padding
        pad_y = ph * padding

        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(img_w, x2 + pad_x)
        cy2 = min(img_h, y2 + pad_y)

        crop = img.crop((cx1, cy1, cx2, cy2))

        results2 = stage2.predict(crop, conf=stage2_conf, verbose=False)

        if not results2[0].boxes or len(results2[0].boxes) == 0:
            continue

        for det in results2[0].boxes:
            cls_id = int(det.cls[0])
            conf = float(det.conf[0])
            cls_name = stage2.names.get(cls_id, f"class_{cls_id}")

            final_detections.append({
                "class": cls_name,
                "class_id": cls_id,
                "confidence": conf,
                "bbox": [float(cx1), float(cy1), float(cx2), float(cy2)],
            })

    return final_detections


# ============================================================
# 完整级联训练流程
# ============================================================

def run_cascade_training(
    original_data_yaml: str,
    output_dir: str,
    stage1_model: str = "yolo11n.pt",
    stage2_model: str = "yolo26l.pt",
    existing_stage2_data_yaml: str | None = None,
    stage1_epochs: int = 80,
    stage2_epochs: int = 60,
    stage1_imgsz: int = 640,
    stage2_imgsz: int = 512,
    stage1_batch: int = 16,
    stage2_batch: int = 16,
    proposal_conf_threshold: float = 0.05,
    proposal_iou_threshold: float = 0.3,
    proposal_padding: float = 0.15,
    device: str = "0",
    skip_stage1: bool = False,
    skip_stage2: bool = False,
) -> dict:
    """运行完整的级联训练流程"""
    _configure_console()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"cascade_detection_{timestamp}"
    run_dir = output_path / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "mode": "cascade_detection_training",
        "created_at": timestamp,
        "original_data_yaml": original_data_yaml,
        "stage1_model": stage1_model,
        "stage2_model": stage2_model,
        "existing_stage2_data_yaml": existing_stage2_data_yaml,
        "stage1_epochs": stage1_epochs,
        "stage2_epochs": stage2_epochs,
        "stage1_imgsz": stage1_imgsz,
        "stage2_imgsz": stage2_imgsz,
        "stage1_batch": stage1_batch,
        "stage2_batch": stage2_batch,
        "proposal_conf_threshold": proposal_conf_threshold,
        "proposal_iou_threshold": proposal_iou_threshold,
        "proposal_padding": proposal_padding,
        "device": device,
    }

    _write_json(run_dir / "manifest.json", manifest)

    stage1_dir = run_dir / "stage1_dataset"
    stage2_dir = run_dir / "stage2_dataset"

    stage1_weights = None
    stage2_weights = None

    if not skip_stage1:
        print("\n" + "=" * 60)
        print("准备 Stage 1 数据集")
        print("=" * 60)
        stage1_data_yaml = prepare_stage1_dataset(original_data_yaml, stage1_dir)

        print("\n" + "=" * 60)
        print("训练 Stage 1")
        print("=" * 60)
        stage1_weights = train_stage1(
            stage1_data_yaml=stage1_data_yaml,
            output_dir=str(run_dir),
            model=stage1_model,
            epochs=stage1_epochs,
            imgsz=stage1_imgsz,
            batch=stage1_batch,
            device=device,
        )
    else:
        stage1_weights = stage1_model
        print(f"跳过Stage1训练，使用已有模型: {stage1_weights}")

    if not skip_stage2:
        if existing_stage2_data_yaml:
            stage2_data_yaml = existing_stage2_data_yaml
            print(f"复用已有 Stage2 数据集: {stage2_data_yaml}")
        else:
            print("\n" + "=" * 60)
            print("准备 Stage 2 数据集（裁剪提议区域）")
            print("=" * 60)
            stage2_data_yaml = crop_proposals_and_create_stage2_dataset(
                stage1_model_path=stage1_weights,
                original_data_yaml=original_data_yaml,
                stage2_dir=stage2_dir,
                conf_threshold=proposal_conf_threshold,
                iou_threshold=proposal_iou_threshold,
                padding=proposal_padding,
            )

        print("\n" + "=" * 60)
        print("训练 Stage 2")
        print("=" * 60)
        stage2_weights = train_stage2(
            stage2_data_yaml=stage2_data_yaml,
            output_dir=str(run_dir),
            model=stage2_model,
            epochs=stage2_epochs,
            imgsz=stage2_imgsz,
            batch=stage2_batch,
            device=device,
        )
    else:
        stage2_weights = stage2_model
        print(f"跳过Stage2训练，使用已有模型: {stage2_weights}")

    result = {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "stage1_weights": stage1_weights,
        "stage2_weights": stage2_weights,
        "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
    }

    _write_json(run_dir / "result.json", result)

    print("\n" + "=" * 60)
    print("级联训练完成!")
    print(f"  Stage1 权重: {stage1_weights}")
    print(f"  Stage2 权重: {stage2_weights}")
    print(f"  运行目录: {run_dir}")
    print("=" * 60)

    return result


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="级联检测训练脚本")
    parser.add_argument(
        "--data",
        type=str,
        default=r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
        help="原始检测数据集yaml路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=r"E:\biyesheji\runs\cascade",
        help="输出目录",
    )
    parser.add_argument(
        "--stage1-model",
        type=str,
        default="yolo11n.pt",
        help="Stage1基座模型",
    )
    parser.add_argument(
        "--stage2-model",
        type=str,
        default=r"E:\biyesheji\models\yolo26\yolo26l.pt",
        help="Stage2基座模型",
    )
    parser.add_argument(
        "--existing-stage2-data",
        type=str,
        default=None,
        help="已存在的Stage2数据集yaml路径，提供后可跳过裁剪生成",
    )
    parser.add_argument("--stage1-epochs", type=int, default=80, help="Stage1训练轮数")
    parser.add_argument("--stage2-epochs", type=int, default=60, help="Stage2训练轮数")
    parser.add_argument("--stage1-imgsz", type=int, default=640, help="Stage1训练图像尺寸")
    parser.add_argument("--stage2-imgsz", type=int, default=512, help="Stage2训练图像尺寸")
    parser.add_argument("--stage1-batch", type=int, default=16, help="Stage1训练批量")
    parser.add_argument("--stage2-batch", type=int, default=16, help="Stage2训练批量")
    parser.add_argument(
        "--proposal-conf-threshold",
        type=float,
        default=0.05,
        help="Stage1生成Stage2裁剪框时的置信度阈值",
    )
    parser.add_argument(
        "--proposal-iou-threshold",
        type=float,
        default=0.3,
        help="Stage1生成Stage2裁剪框时的NMS IoU阈值",
    )
    parser.add_argument(
        "--proposal-padding",
        type=float,
        default=0.15,
        help="Stage1生成Stage2裁剪框时的额外边缘扩展比例",
    )
    parser.add_argument("--device", type=str, default="0", help="GPU设备")
    parser.add_argument("--skip-stage1", action="store_true", help="跳过Stage1训练")
    parser.add_argument("--skip-stage2", action="store_true", help="跳过Stage2训练")

    args = parser.parse_args()

    run_cascade_training(
        original_data_yaml=args.data,
        output_dir=args.output,
        stage1_model=args.stage1_model,
        stage2_model=args.stage2_model,
        existing_stage2_data_yaml=args.existing_stage2_data,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        stage1_imgsz=args.stage1_imgsz,
        stage2_imgsz=args.stage2_imgsz,
        stage1_batch=args.stage1_batch,
        stage2_batch=args.stage2_batch,
        proposal_conf_threshold=args.proposal_conf_threshold,
        proposal_iou_threshold=args.proposal_iou_threshold,
        proposal_padding=args.proposal_padding,
        device=args.device,
        skip_stage1=args.skip_stage1,
        skip_stage2=args.skip_stage2,
    )


if __name__ == "__main__":
    main()
