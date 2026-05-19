"""Quick per-class AP evaluation - avoid multiprocessing issues."""
import sys
sys.path.insert(0, r'E:\biyesheji\ultralytics')
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONPATH"] = r'E:\biyesheji\ultralytics'

import torch
torch.set_num_threads(1)

from ultralytics import YOLO

MODEL_PATH = r'E:\biyesheji\runs\detect\yolo11l_weak_class_refine_v1_896_20260517_r12\weights\best.pt'
DATA_YAML = r'C:\Users\46523\Desktop\datasets\yolo_seven_class_v1\data.yaml'

print("Loading model...")
model = YOLO(MODEL_PATH)
print(f"Loaded {MODEL_PATH}")

# Evaluate on test split with workers=0 to avoid multiprocessing issues
print("Evaluating on TEST split...")
results = model.val(data=DATA_YAML, split='test', imgsz=896, batch=4, conf=0.001,
                    iou=0.6, verbose=False, workers=0)

box = getattr(results, 'box', None)
names = {0: "Pneumothorax", 1: "Atelectasis", 2: "Nodule/Mass",
         3: "Consolidation", 4: "Pleural effusion", 5: "Pleural thickening",
         6: "Cardiomegaly"}

print("\n" + "=" * 70)
print("PER-CLASS mAP50-95 (TEST)")
print("=" * 70)

if box is not None:
    maps = getattr(box, 'maps', None)
    map50 = getattr(box, 'map50', None)
    map_all = getattr(box, 'map', None)

    if maps is not None:
        below = []
        for i, m in enumerate(maps):
            name = names.get(i, f"cls_{i}")
            ok = "✓" if m >= 0.3 else f"✗ (距0.3差{0.3-m:.3f})"
            print(f"  [{i}] {name:25s}: mAP50-95={m:.4f}  {ok}")
            if m < 0.3:
                below.append((i, name, m))

        if below:
            print(f"\n>>> {len(below)}个不达标类: {[n for _,n,_ in below]}")
        else:
            print("\n全部达标!")

# Also do a quick val eval
print("\n--- VAL ---")
results2 = model.val(data=DATA_YAML, split='val', imgsz=896, batch=4, conf=0.001,
                     iou=0.6, verbose=False, workers=0)
box2 = getattr(results2, 'box', None)
if box2 is not None and getattr(box2, 'maps', None) is not None:
    for i, m in enumerate(box2.maps):
        name = names.get(i, f"cls_{i}")
        ok = "✓" if m >= 0.3 else f"✗"
        print(f"  [{i}] {name:25s}: mAP50-95={m:.4f}  {ok}")

print("\nDone!")