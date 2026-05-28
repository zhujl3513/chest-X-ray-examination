import os
import sys
from pathlib import Path
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ULTRALYTICS_SRC = str(_PROJECT_ROOT / "ultralytics")
if _ULTRALYTICS_SRC not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_SRC)

import torch
from ultralytics import YOLO

# 测试图片
TEST_IMAGE = r"E:\biyesheji\datasets\rf_detr_full14_recallclean_u7k_large2026_20260428\train\vinbig_018b348fd699821cdbc5bdc0b329982c.jpg"
MODEL_PATH = str(_PROJECT_ROOT / "runs/detect/pipeline_s3_14class_transfer_896_20260522_r12/weights/best.pt")

if not Path(TEST_IMAGE).exists():
    print(f"File not found: {TEST_IMAGE}")
    sys.exit(1)

print("Loading model...")
model = YOLO(MODEL_PATH)

print("Inferring at conf=0.15...")
res_15 = model(TEST_IMAGE, conf=0.15, imgsz=896, max_det=100, device="cuda:0", verbose=False)
boxes_15 = res_15[0].boxes

print("Inferring at conf=0.05...")
res_05 = model(TEST_IMAGE, conf=0.05, imgsz=896, max_det=100, device="cuda:0", verbose=False)
boxes_05 = res_05[0].boxes

print(f"Results for {Path(TEST_IMAGE).name}:")
print(f"  conf=0.15 -> found {len(boxes_15) if boxes_15 else 0} boxes")
print(f"  conf=0.05 -> found {len(boxes_05) if boxes_05 else 0} boxes")

if boxes_15 is not None and len(boxes_15) > 0:
    for box in boxes_15.data:
        print(f"  Box: {box.tolist()}")
