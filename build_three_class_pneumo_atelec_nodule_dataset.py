import os, shutil, yaml
from pathlib import Path
from collections import defaultdict

SRC_14CLASS = Path(r"C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1")
DST = Path(r"C:\Users\46523\Desktop\datasets\yolo_three_class_pneumo_atelec_nodule_v1")

CLASS_NAMES = ["Pneumothorax", "Atelectasis", "Nodule/Mass"]
SRC_CLASS_IDS = {12: 0, 1: 1, 8: 2}  # 14class-id -> 3class-id

print("="*60)
print("Build 3-class dataset: Pneumothorax + Atelectasis + Nodule/Mass")
print("="*60)

for split in ["train", "val", "test"]:
    src_img_dir = SRC_14CLASS / "images" / split
    src_lbl_dir = SRC_14CLASS / "labels" / split
    dst_img_dir = DST / "images" / split
    dst_lbl_dir = DST / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    count_per_class = defaultdict(int)
    total_images = 0
    total_has_any = 0

    for lbl_file in sorted(src_lbl_dir.glob("*.txt")):
        has_target = False
        new_lines = []
        with open(lbl_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls_id = int(parts[0])
                if cls_id in SRC_CLASS_IDS:
                    new_cls = SRC_CLASS_IDS[cls_id]
                    new_lines.append(f"{new_cls} {' '.join(parts[1:])}")
                    has_target = True
                    count_per_class[CLASS_NAMES[new_cls]] += 1

        if has_target:
            img_stem = lbl_file.stem
            for ext in [".jpg", ".png", ".jpeg", ".JPG", ".PNG"]:
                src_img = src_img_dir / (img_stem + ext)
                if src_img.exists():
                    break
            
            if src_img.exists():
                dst_img = dst_img_dir / src_img.name
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
                
                with open(dst_lbl_dir / (img_stem + ".txt"), 'w') as f:
                    f.write('\n'.join(new_lines) + '\n' if new_lines else '')
                
                total_images += 1
                total_has_any += 1

    print(f"\n{split}: {total_images} images")
    for cls_name in CLASS_NAMES:
        print(f"  {cls_name}: {count_per_class[cls_name]} boxes")
    print(f"  Total boxes: {sum(count_per_class.values())}")

data_yaml = {
    "path": str(DST),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": 3,
    "names": {i: name for i, name in enumerate(CLASS_NAMES)}
}

with open(DST / "data.yaml", 'w') as f:
    yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)

print(f"\nDone. Output: {DST}")
print(f"data.yaml: {DST / 'data.yaml'}")
