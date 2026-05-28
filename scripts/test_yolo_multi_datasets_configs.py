# -*- coding: utf-8 -*-
"""YOLO multi-dataset detection coverage test.

The first configuration mirrors the Streamlit inference path:
conf=0.45, iou=0.60, imgsz=896, cascade gate enabled, body mask enabled.
All outputs are written under ``E:/biyesheji/yolo检测测试`` by default.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ULTRALYTICS_SRC = _PROJECT_ROOT / "ultralytics"
if str(_ULTRALYTICS_SRC) not in sys.path:
    sys.path.insert(0, str(_ULTRALYTICS_SRC))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("STREAMLIT_LOG_LEVEL", "error")
warnings.filterwarnings("ignore", message=".*missing ScriptRunContext.*")
logging.getLogger("streamlit").setLevel(logging.ERROR)

from ultralytics import YOLO
from scripts.utils.app_streamlit import (  # noqa: E402
    DISEASE_CN,
    _S3_R12_MODEL,
    _YOLO_MODEL_PATH,
    _filter_detections_outside_body,
    _lung_segmentation_mask,
    _patch_ultralytics_custom_modules,
    convert_to_8bit_rgb,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "yolo检测测试"


DATASET_CANDIDATES = [
    ("E_rf_full14_train", Path(r"E:\biyesheji\datasets\rf_detr_full14_recallclean_u7k_large2026_20260428\train")),
    ("E_rf_full14_all", Path(r"E:\biyesheji\datasets\rf_detr_full14_recallclean_u7k_large2026_20260428")),
    ("E_yolo_detection_v1", Path(r"E:\biyesheji\datasets\yolo_detection_dataset_v1")),
    ("E_yolo_anomaly_v1", Path(r"E:\biyesheji\datasets\yolo_anomaly_dataset_v1")),
    ("E_pneumonia_candidate", Path(r"E:\biyesheji\datasets\rf_detr_pneumonia_candidate_20260428")),
    ("E_pneumonia_weaksmall", Path(r"E:\biyesheji\datasets\rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15")),
    ("E_CXR8", Path(r"E:\biyesheji\datasets\CXR8")),
    ("E_text_classification_yolo", Path(r"E:\biyesheji\datasets\text_classification_yolo")),
    ("Z_vinbig", Path(r"Z:\datasets\vinbigdata-chest-xray-abnormalities-detection")),
    ("Z_rsna", Path(r"Z:\datasets\rsna-pneumonia-detection-challenge")),
    ("Z_chestxray14", Path(r"Z:\datasets\ChestX-ray14")),
    ("Z_chest_xray", Path(r"Z:\datasets\chest_xray")),
    ("Z_covid_pneumonia_normal", Path(r"Z:\datasets\Covid19-Pneumonia-Normal Chest X-Ray Images Dataset")),
    ("Z_xiongbu_split", Path(r"Z:\datasets\xiongbu_image_split")),
]


CONFIGS = [
    {
        "id": "site_same_gate_mask_896_c045_i060",
        "imgsz": 896,
        "conf": 0.45,
        "iou": 0.60,
        "gate": True,
        "mask": True,
        "augment": False,
        "description": "same as Streamlit frontend",
    },
    {"id": "no_gate_mask_896_c045_i060", "imgsz": 896, "conf": 0.45, "iou": 0.60, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_896_c045_i060", "imgsz": 896, "conf": 0.45, "iou": 0.60, "gate": False, "mask": False, "augment": False},
    {"id": "site_gate_nomask_896_c045_i060", "imgsz": 896, "conf": 0.45, "iou": 0.60, "gate": True, "mask": False, "augment": False},
    {"id": "no_gate_mask_1024_c045_i060", "imgsz": 1024, "conf": 0.45, "iou": 0.60, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_1024_c045_i060", "imgsz": 1024, "conf": 0.45, "iou": 0.60, "gate": False, "mask": False, "augment": False},
    {"id": "no_gate_mask_1280_c045_i060", "imgsz": 1280, "conf": 0.45, "iou": 0.60, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_1280_c045_i060", "imgsz": 1280, "conf": 0.45, "iou": 0.60, "gate": False, "mask": False, "augment": False},
    {"id": "no_gate_mask_1024_c045_i085", "imgsz": 1024, "conf": 0.45, "iou": 0.85, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_1024_c045_i085", "imgsz": 1024, "conf": 0.45, "iou": 0.85, "gate": False, "mask": False, "augment": False},
    {"id": "no_gate_mask_896_c055_i060", "imgsz": 896, "conf": 0.55, "iou": 0.60, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_896_c055_i060", "imgsz": 896, "conf": 0.55, "iou": 0.60, "gate": False, "mask": False, "augment": False},
    {"id": "no_gate_mask_1024_c055_i085", "imgsz": 1024, "conf": 0.55, "iou": 0.85, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_1024_c055_i085", "imgsz": 1024, "conf": 0.55, "iou": 0.85, "gate": False, "mask": False, "augment": False},
    {"id": "no_gate_mask_896_c045_i045", "imgsz": 896, "conf": 0.45, "iou": 0.45, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_896_c045_i045", "imgsz": 896, "conf": 0.45, "iou": 0.45, "gate": False, "mask": False, "augment": False},
    {"id": "no_gate_mask_1024_c045_i045", "imgsz": 1024, "conf": 0.45, "iou": 0.45, "gate": False, "mask": True, "augment": False},
    {"id": "no_gate_nomask_1024_c045_i045", "imgsz": 1024, "conf": 0.45, "iou": 0.45, "gate": False, "mask": False, "augment": False},
    {"id": "no_gate_mask_1024_c045_i060_tta", "imgsz": 1024, "conf": 0.45, "iou": 0.60, "gate": False, "mask": True, "augment": True},
    {"id": "no_gate_nomask_1024_c045_i060_tta", "imgsz": 1024, "conf": 0.45, "iou": 0.60, "gate": False, "mask": False, "augment": True},
]


def _safe_name(value: str, max_len: int = 80) -> str:
    import re

    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return (safe or "item")[:max_len]


def _iter_images(root: Path, limit_scan: int | None = None) -> list[Path]:
    if not root.exists():
        return []
    images: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
            if limit_scan and len(images) >= limit_scan:
                break
    return images


def discover_datasets(min_images: int, limit_scan: int | None) -> list[dict[str, Any]]:
    found = []
    seen_roots = set()
    for name, root in DATASET_CANDIDATES:
        if not root.exists():
            continue
        real = str(root.resolve()).lower()
        if real in seen_roots:
            continue
        seen_roots.add(real)
        images = _iter_images(root, limit_scan=limit_scan)
        if len(images) >= min_images:
            found.append({"name": name, "path": root, "images": images})
    return found


def load_image_for_site_path(path: Path, use_mask: bool) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(path)
    img_rgb = convert_to_8bit_rgb(image)
    img_rgb_np = np.array(img_rgb)
    img_bgr = cv2.cvtColor(img_rgb_np, cv2.COLOR_RGB2BGR)
    if not use_mask:
        return img_bgr, img_bgr
    body_mask = _lung_segmentation_mask(img_bgr)
    img_masked = img_bgr.copy()
    img_masked[body_mask == 0] = 0
    mask_nonzero = np.count_nonzero(img_masked) / max(img_masked.size, 1)
    if mask_nonzero < 0.05:
        return img_bgr, img_bgr
    return img_bgr, img_masked


def boxes_to_records(result) -> list[dict[str, Any]]:
    records = []
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return records
    data = boxes.data.cpu().numpy() if hasattr(boxes.data, "cpu") else boxes.data
    names = getattr(result, "names", {}) or {}
    for idx, row in enumerate(data):
        x1, y1, x2, y2, conf, cls_id = row[:6]
        cls_id_int = int(cls_id)
        cls_name = names.get(cls_id_int, str(cls_id_int)) if isinstance(names, dict) else str(cls_id_int)
        records.append(
            {
                "id": idx + 1,
                "class_id": cls_id_int,
                "class": cls_name,
                "class_cn": DISEASE_CN.get(cls_name, cls_name),
                "confidence": round(float(conf), 6),
                "bbox": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
            }
        )
    return records


def apply_body_filter(records: list[dict[str, Any]], original_bgr: np.ndarray, enabled: bool) -> tuple[list[dict[str, Any]], int]:
    if not enabled or not records:
        return records, 0
    try:
        body_mask = _lung_segmentation_mask(original_bgr)
        return _filter_detections_outside_body(records, body_mask)
    except Exception:
        return records, 0


def run_one_image(model, device: str, image_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    original_bgr, detect_bgr = load_image_for_site_path(image_path, bool(cfg.get("mask")))
    gate_passed = True
    gate_max_conf = None
    gate_count = None
    if cfg.get("gate"):
        gate_results = model(detect_bgr, conf=0.12, iou=0.60, imgsz=448, max_det=50, verbose=False, device=device)
        gate_records = boxes_to_records(gate_results[0])
        gate_count = len(gate_records)
        gate_max_conf = max((r["confidence"] for r in gate_records), default=0.0)
        gate_passed = gate_max_conf >= 0.15

    records: list[dict[str, Any]] = []
    removed = 0
    if gate_passed:
        results = model(
            detect_bgr,
            imgsz=int(cfg["imgsz"]),
            conf=float(cfg["conf"]),
            iou=float(cfg["iou"]),
            verbose=False,
            device=device,
            max_det=100,
            augment=bool(cfg.get("augment", False)),
        )
        records = boxes_to_records(results[0])
        records, removed = apply_body_filter(records, original_bgr, bool(cfg.get("mask")))

    return {
        "image": image_path.name,
        "path": str(image_path),
        "boxes": len(records),
        "gate_passed": gate_passed,
        "gate_max_conf": gate_max_conf,
        "gate_count": gate_count,
        "removed_outside_body": removed,
        "detections": records,
        "seconds": round(time.time() - t0, 4),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], headers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO coverage tests on multiple datasets/configs.")
    parser.add_argument("--model", default=os.environ.get("YOLO_MODEL_PATH", _YOLO_MODEL_PATH or str(_S3_R12_MODEL)))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260528)
    parser.add_argument("--device", default=os.environ.get("YOLO_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--min-images", type=int, default=20)
    parser.add_argument("--limit-scan", type=int, default=0, help="0 means no scan limit.")
    parser.add_argument("--quick", action="store_true", help="Run a tiny smoke test.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        args.sample_size = min(args.sample_size, 8)
        args.runs = min(args.runs, 4)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = _PROJECT_ROOT / output_dir
    if output_dir.name != "yolo检测测试" and str(args.output_dir) == str(DEFAULT_OUTPUT_DIR):
        output_dir = DEFAULT_OUTPUT_DIR
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_dir / f"run_{timestamp}"
    details_dir = run_dir / "details"
    run_dir.mkdir(parents=True, exist_ok=True)
    details_dir.mkdir(parents=True, exist_ok=True)

    datasets = discover_datasets(min_images=args.min_images, limit_scan=args.limit_scan or None)
    if not datasets:
        print("No datasets with enough images were found.")
        return 1

    configs = CONFIGS[:]
    pairs = []
    for ds in datasets:
        for cfg in configs:
            pairs.append((ds, cfg))
    if not pairs:
        print("No dataset/config pairs.")
        return 1

    random.seed(args.seed)
    if args.runs < len(pairs):
        fixed_site = next(((ds, cfg) for ds, cfg in pairs if ds["name"] == "E_rf_full14_train" and cfg["id"].startswith("site_same")), None)
        rest = [p for p in pairs if p != fixed_site]
        random.shuffle(rest)
        selected_pairs = ([fixed_site] if fixed_site else []) + rest[: max(args.runs - (1 if fixed_site else 0), 0)]
    else:
        selected_pairs = pairs[:]
        while len(selected_pairs) < args.runs:
            selected_pairs.extend(pairs)
        selected_pairs = selected_pairs[: args.runs]

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 2

    print(f"Model: {model_path}")
    print(f"Output: {run_dir}")
    print(f"Datasets: {len(datasets)}, selected runs: {len(selected_pairs)}")
    _patch_ultralytics_custom_modules(enable_custom_arch=False)
    model = YOLO(str(model_path))
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model.to(device)
    if device != "cpu":
        dummy = torch.zeros(1, 3, 448, 448, device=device)
        _ = model(dummy, verbose=False, device=device)
        del dummy
        torch.cuda.empty_cache()

    summary_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    missed_rows: list[dict[str, Any]] = []
    class_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    manifest = {
        "created_at": timestamp,
        "model": str(model_path),
        "device": device,
        "sample_size": args.sample_size,
        "runs": len(selected_pairs),
        "seed": args.seed,
        "datasets": [{"name": d["name"], "path": str(d["path"]), "images": len(d["images"])} for d in datasets],
        "configs": configs,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    for run_id, (ds, cfg) in enumerate(selected_pairs, start=1):
        sample_size = min(args.sample_size, len(ds["images"]))
        rng = random.Random(args.seed + run_id * 9973)
        sample_paths = rng.sample(ds["images"], sample_size)
        print(f"\nRun {run_id:02d}/{len(selected_pairs)} | {ds['name']} | {cfg['id']} | n={sample_size}")

        run_details = {
            "run_id": run_id,
            "dataset": ds["name"],
            "dataset_path": str(ds["path"]),
            "config": cfg,
            "sample_paths": [str(p) for p in sample_paths],
            "results": [],
        }
        t0 = time.time()
        errors = 0
        images_with_boxes = 0
        total_boxes = 0
        gate_skipped = 0
        removed_total = 0

        for image_path in tqdm(sample_paths, desc=f"run {run_id:02d}", leave=False, ncols=90):
            try:
                result = run_one_image(model, device, image_path, cfg)
            except Exception as exc:
                errors += 1
                result = {"image": image_path.name, "path": str(image_path), "boxes": 0, "error": str(exc), "detections": []}

            box_count = int(result.get("boxes", 0) or 0)
            total_boxes += box_count
            if box_count > 0:
                images_with_boxes += 1
            else:
                missed_rows.append(
                    {
                        "run_id": run_id,
                        "dataset": ds["name"],
                        "config_id": cfg["id"],
                        "image": image_path.name,
                        "path": str(image_path),
                        "gate_passed": result.get("gate_passed"),
                        "gate_max_conf": result.get("gate_max_conf"),
                        "error": result.get("error", ""),
                    }
                )
            if result.get("gate_passed") is False:
                gate_skipped += 1
            removed_total += int(result.get("removed_outside_body", 0) or 0)
            for det in result.get("detections", []):
                key = (run_id, det.get("class", ""), det.get("class_cn", ""))
                row = class_rows.setdefault(
                    key,
                    {"run_id": run_id, "dataset": ds["name"], "config_id": cfg["id"], "class": det.get("class", ""), "class_cn": det.get("class_cn", ""), "boxes": 0},
                )
                row["boxes"] += 1

            run_details["results"].append(result)
            image_rows.append(
                {
                    "run_id": run_id,
                    "dataset": ds["name"],
                    "config_id": cfg["id"],
                    "image": image_path.name,
                    "path": str(image_path),
                    "boxes": box_count,
                    "top_class": result.get("detections", [{}])[0].get("class_cn", "") if result.get("detections") else "",
                    "top_conf": result.get("detections", [{}])[0].get("confidence", "") if result.get("detections") else "",
                    "gate_passed": result.get("gate_passed"),
                    "gate_max_conf": result.get("gate_max_conf"),
                    "seconds": result.get("seconds", ""),
                    "error": result.get("error", ""),
                }
            )

        elapsed = time.time() - t0
        coverage = images_with_boxes / sample_size if sample_size else 0.0
        avg_boxes = total_boxes / sample_size if sample_size else 0.0
        fps = sample_size / elapsed if elapsed > 0 else 0.0
        summary = {
            "run_id": run_id,
            "dataset": ds["name"],
            "dataset_path": str(ds["path"]),
            "dataset_total_images": len(ds["images"]),
            "config_id": cfg["id"],
            "imgsz": cfg["imgsz"],
            "conf": cfg["conf"],
            "iou": cfg["iou"],
            "gate": cfg["gate"],
            "mask": cfg["mask"],
            "augment": cfg["augment"],
            "sample_size": sample_size,
            "images_with_boxes": images_with_boxes,
            "coverage_percent": round(coverage * 100, 2),
            "missed_images": sample_size - images_with_boxes,
            "total_boxes": total_boxes,
            "avg_boxes_per_image": round(avg_boxes, 4),
            "gate_skipped": gate_skipped,
            "removed_outside_body": removed_total,
            "errors": errors,
            "seconds": round(elapsed, 3),
            "fps": round(fps, 3),
        }
        summary_rows.append(summary)
        run_details["summary"] = summary

        detail_path = details_dir / f"run_{run_id:02d}_{_safe_name(ds['name'])}_{_safe_name(cfg['id'])}.json"
        detail_path.write_text(json.dumps(run_details, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  coverage={summary['coverage_percent']:.2f}% "
            f"({images_with_boxes}/{sample_size}), boxes={total_boxes}, "
            f"avg={avg_boxes:.2f}, gate_skipped={gate_skipped}, fps={fps:.2f}"
        )

    write_csv(
        run_dir / "summary_50_runs.csv",
        summary_rows,
        [
            "run_id",
            "dataset",
            "dataset_path",
            "dataset_total_images",
            "config_id",
            "imgsz",
            "conf",
            "iou",
            "gate",
            "mask",
            "augment",
            "sample_size",
            "images_with_boxes",
            "coverage_percent",
            "missed_images",
            "total_boxes",
            "avg_boxes_per_image",
            "gate_skipped",
            "removed_outside_body",
            "errors",
            "seconds",
            "fps",
        ],
    )
    write_csv(
        run_dir / "image_level_results.csv",
        image_rows,
        ["run_id", "dataset", "config_id", "image", "path", "boxes", "top_class", "top_conf", "gate_passed", "gate_max_conf", "seconds", "error"],
    )
    write_csv(
        run_dir / "missed_images.csv",
        missed_rows,
        ["run_id", "dataset", "config_id", "image", "path", "gate_passed", "gate_max_conf", "error"],
    )
    write_csv(
        run_dir / "class_box_counts.csv",
        list(class_rows.values()),
        ["run_id", "dataset", "config_id", "class", "class_cn", "boxes"],
    )

    best = sorted(summary_rows, key=lambda r: (float(r["coverage_percent"]), float(r["avg_boxes_per_image"])), reverse=True)
    lines = [
        "# YOLO detection coverage test",
        "",
        f"- created_at: {timestamp}",
        f"- model: {model_path}",
        f"- device: {device}",
        f"- output_dir: {run_dir}",
        "",
        "## Top configs/runs",
        "",
    ]
    for row in best[:20]:
        lines.append(
            f"- Run {row['run_id']:02d} | {row['dataset']} | {row['config_id']} | "
            f"coverage={row['coverage_percent']}% | boxes={row['total_boxes']} | "
            f"avg={row['avg_boxes_per_image']} | gate_skipped={row['gate_skipped']}"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- coverage_percent only means the model produced at least one box on an image.",
            "- It is not mAP/recall, because many cross-dataset image folders do not have aligned YOLO labels.",
            "- If site_same_gate_mask is much lower than no_gate_* configs, the cascade gate is skipping abnormal images.",
            "- If mask configs are lower than nomask configs, body-mask preprocessing is suppressing lesions or shifting image appearance.",
            "- If 1024/1280 improves coverage, small or thin lesions need higher inference resolution.",
        ]
    )
    (run_dir / "README_summary.md").write_text("\n".join(lines), encoding="utf-8")

    latest_file = output_dir / "latest_run.txt"
    latest_file.write_text(str(run_dir), encoding="utf-8")
    print("\nDone.")
    print(f"Run dir: {run_dir}")
    print(f"Summary: {run_dir / 'summary_50_runs.csv'}")
    print(f"Missed images: {run_dir / 'missed_images.csv'}")
    print(f"Image details: {run_dir / 'image_level_results.csv'}")
    print(f"Latest pointer: {latest_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
