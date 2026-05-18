import sys
from pathlib import Path
from collections import defaultdict

COMBINED = Path(r"C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1")

CLASS_NAMES_14 = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis"
]

# 7-class mapping: 14-class ID → 7-class ID (or None)
# 7-class: Pneumothorax(0), Atelectasis(1), Nodule/Mass(2), Cardiomegaly(3), Consolidation(4), Pleural effusion(5), Pleural thickening(6)
MAP_14_TO_7 = {
    12: 0,  # Pneumothorax
    1: 1,   # Atelectasis
    8: 2,   # Nodule/Mass
    3: 3,   # Cardiomegaly
    4: 4,   # Consolidation
    10: 5,  # Pleural effusion
    11: 6,  # Pleural thickening
}

for split in ["train", "val", "test"]:
    labels_dir = COMBINED / "labels" / split
    if not labels_dir.exists():
        continue
    
    class_box_counts = defaultdict(int)
    class_image_counts = defaultdict(set)
    total_images = 0
    
    for lbl in sorted(labels_dir.glob("*.txt")):
        total_images += 1
        boxes = []
        with open(lbl) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cid = int(parts[0])
                    class_box_counts[cid] += 1
                    boxes.append(cid)
        for cid in set(boxes):
            class_image_counts[cid].add(lbl.stem)
    
    print(f"\n{'='*60}")
    print(f"{split.upper()}: {total_images} 张图像")
    print(f"{'='*60}")
    
    for cid_14 in [12, 1, 8, 3, 4, 10, 11]:
        cid_7 = MAP_14_TO_7[cid_14]
        name_14 = CLASS_NAMES_14[cid_14]
        name_7 = ["Pneumothorax","Atelectasis","Nodule/Mass","Cardiomegaly","Consolidation","Pleural effusion","Pleural thickening"][cid_7]
        boxes = class_box_counts[cid_14]
        images = len(class_image_counts[cid_14])
        print(f"  c14={cid_14:2d}→c7={cid_7} | {name_14:20s} | {images:5d} 图 | {boxes:6d} 框")

    print(f"\n  TOTAL 14-class boxes: {sum(class_box_counts.values())}")

print(f"\n7类数据集对比:")
print(f"  现有7类train: 7724图")
print(f"  14类数据集中对应7类train: 需进一步筛选")