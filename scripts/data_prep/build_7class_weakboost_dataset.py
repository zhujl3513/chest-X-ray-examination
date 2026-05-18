import os
import random
import shutil
from pathlib import Path
from collections import defaultdict

SOURCE = r"C:\Users\46523\Desktop\datasets\yolo_seven_class_v1"
OUTPUT = r"C:\Users\46523\Desktop\datasets\yolo_seven_class_weakboost_v1"

WEAK_CLASS_IDS = [2, 4, 5, 6]
CLASS_NAMES = ["Pneumothorax", "Atelectasis", "Nodule/Mass", "Cardiomegaly",
               "Consolidation", "Pleural effusion", "Pleural thickening"]

OVER_REPEAT = {
    2: 2,
    4: 3,
    5: 2,
    6: 2,
}

random.seed(42)

def load_labels(lbl_path):
    boxes = []
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                boxes.append(int(parts[0]))
    return boxes

def main():
    print("=" * 60)
    print("7类弱类数据重采样（针对4个未达标类）")
    print(f"源: {SOURCE}")
    print(f"输出: {OUTPUT}")
    for cid, repeat in OVER_REPEAT.items():
        print(f"  {CLASS_NAMES[cid]}: {repeat}x重复")
    print("=" * 60)

    src = Path(SOURCE)
    dst = Path(OUTPUT)

    for split in ["val", "test"]:
        for sub in ["images", "labels"]:
            s = src / sub / split
            d = dst / sub / split
            if s.exists():
                d.mkdir(parents=True, exist_ok=True)
                for f in s.iterdir():
                    shutil.copy2(f, d / f.name)

    train_img_src = src / "images" / "train"
    train_lbl_src = src / "labels" / "train"
    train_img_dst = dst / "images" / "train"
    train_lbl_dst = dst / "labels" / "train"
    train_img_dst.mkdir(parents=True, exist_ok=True)
    train_lbl_dst.mkdir(parents=True, exist_ok=True)

    lbl_files = sorted(train_lbl_src.glob("*.txt"))
    print(f"\n训练集原有: {len(lbl_files)} 张")

    weak_image_groups = defaultdict(list)
    other_images = []

    for lbl_f in lbl_files:
        boxes = load_labels(lbl_f)
        weak_in_image = set(boxes) & set(WEAK_CLASS_IDS)
        stem = lbl_f.stem

        if weak_in_image:
            max_repeat = max(OVER_REPEAT.get(cid, 1) for cid in weak_in_image)
            weak_image_groups[max_repeat].append(stem)
        else:
            other_images.append(stem)

    for stem in other_images:
        for ext in [".png", ".jpg"]:
            img = train_img_src / (stem + ext)
            if img.exists():
                shutil.copy2(img, train_img_dst / img.name)
                shutil.copy2(train_lbl_src / f"{stem}.txt", train_lbl_dst / f"{stem}.txt")
                break

    for repeat, stems in sorted(weak_image_groups.items()):
        print(f"\n弱类重复{repeat}x: {len(stems)} 张图像")
        for stem in stems:
            for copy_idx in range(repeat):
                suffix = f"_wb{repeat}c{copy_idx+1}" if copy_idx > 0 else ""
                for ext in [".png", ".jpg"]:
                    img = train_img_src / (stem + ext)
                    if img.exists():
                        new_name = f"{stem}{suffix}{ext}"
                        shutil.copy2(img, train_img_dst / new_name)
                        lbl_src = train_lbl_src / f"{stem}.txt"
                        lbl_dst_name = f"{stem}{suffix}.txt"
                        shutil.copy2(lbl_src, train_lbl_dst / lbl_dst_name)
                        break

    n_final = len(list(train_img_dst.glob("*.png"))) + len(list(train_img_dst.glob("*.jpg")))
    print(f"\n最终训练集: {n_final} 张")

    class_counts = [0] * 7
    for lbl_f in sorted(train_lbl_dst.glob("*.txt")):
        boxes = load_labels(lbl_f)
        for cid in boxes:
            if 0 <= cid < 7:
                class_counts[cid] += 1

    print("\n训练集各类标注数:")
    for i in range(7):
        marker = " <== 弱类" if i in WEAK_CLASS_IDS else ""
        print(f"  {CLASS_NAMES[i]:20s}: {class_counts[i]:6d}{marker}")
    print(f"  {'TOTAL':20s}: {sum(class_counts):6d}")

    data_yaml = f"""names:
  0: Pneumothorax
  1: Atelectasis
  2: Nodule/Mass
  3: Cardiomegaly
  4: Consolidation
  5: Pleural effusion
  6: Pleural thickening
nc: 7
path: {OUTPUT}
test: images/test
train: images/train
val: images/val
"""
    (dst / "data.yaml").write_text(data_yaml, encoding="utf-8")
    print(f"\ndata.yaml: {dst / 'data.yaml'}")
    print(f"\n完成!")

if __name__ == "__main__":
    main()