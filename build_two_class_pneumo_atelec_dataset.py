import os
import random
import shutil
from pathlib import Path

PNEUMOTHORAX_DATASET = r'C:\Users\46523\Desktop\datasets\yolo_pneumothorax_single_class_v1'
ATELECTASIS_DATASET = r'C:\Users\46523\Desktop\datasets\yolo_atelectasis_single_class_v1'
OUTPUT_DATASET = r'C:\Users\46523\Desktop\datasets\yolo_two_class_pneumo_atelec_v1'

PNEUMOTHORAX_CLASS_ID = 0
ATELECTASIS_CLASS_ID = 1

MAX_TRAIN_IMAGES = 5500

random.seed(42)


def load_yolo_labels(label_path):
    labels = []
    if not os.path.exists(label_path):
        return labels
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                labels.append((cls_id, x, y, w, h))
    return labels


def save_yolo_labels(label_path, labels):
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, 'w') as f:
        for cls_id, x, y, w, h in labels:
            f.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def process_split(pneumo_split, atelec_split, out_split):
    pneumo_img_dir = os.path.join(PNEUMOTHORAX_DATASET, 'images', pneumo_split)
    pneumo_lbl_dir = os.path.join(PNEUMOTHORAX_DATASET, 'labels', pneumo_split)
    atelec_img_dir = os.path.join(ATELECTASIS_DATASET, 'images', atelec_split)
    atelec_lbl_dir = os.path.join(ATELECTASIS_DATASET, 'labels', atelec_split)

    out_img_dir = os.path.join(OUTPUT_DATASET, 'images', out_split)
    out_lbl_dir = os.path.join(OUTPUT_DATASET, 'labels', out_split)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    # Collect image names from both datasets
    all_images = set()
    pneumo_images = set()
    atelec_images = set()

    if os.path.exists(pneumo_img_dir):
        for f in os.listdir(pneumo_img_dir):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                name = os.path.splitext(f)[0]
                all_images.add(name)
                pneumo_images.add(name)

    if os.path.exists(atelec_img_dir):
        for f in os.listdir(atelec_img_dir):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                name = os.path.splitext(f)[0]
                all_images.add(name)
                atelec_images.add(name)

    merged_count = 0
    pneumo_only_count = 0
    atelec_only_count = 0
    both_count = 0

    for name in sorted(all_images):
        merged_labels = []
        has_pneumo = False
        has_atelec = False

        # Load pneumothorax labels (class 0 in single-cls dataset = class 0 in output)
        if name in pneumo_images:
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']:
                src_img = os.path.join(pneumo_img_dir, name + ext)
                if os.path.exists(src_img):
                    break
            else:
                continue
            lbl_path = os.path.join(pneumo_lbl_dir, name + '.txt')
            labels = load_yolo_labels(lbl_path)
            if labels:
                has_pneumo = True
                for cls_id, x, y, w, h in labels:
                    merged_labels.append((PNEUMOTHORAX_CLASS_ID, x, y, w, h))

        # Load atelectasis labels (class 0 in single-cls dataset -> remap to class 1)
        if name in atelec_images:
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']:
                src_img = os.path.join(atelec_img_dir, name + ext)
                if os.path.exists(src_img):
                    break
            else:
                src_img = os.path.join(pneumo_img_dir, name + ext) if name in pneumo_images else None
            lbl_path = os.path.join(atelec_lbl_dir, name + '.txt')
            labels = load_yolo_labels(lbl_path)
            if labels:
                has_atelec = True
                for cls_id, x, y, w, h in labels:
                    merged_labels.append((ATELECTASIS_CLASS_ID, x, y, w, h))

        # Copy image (prefer pneumo source, then atelec)
        if name in pneumo_images:
            src_img = os.path.join(pneumo_img_dir, name + '.jpg')
            if not os.path.exists(src_img):
                src_img = os.path.join(pneumo_img_dir, name + '.png')
            if not os.path.exists(src_img):
                src_img = os.path.join(pneumo_img_dir, name + '.jpeg')
        else:
            src_img = os.path.join(atelec_img_dir, name + '.jpg')
            if not os.path.exists(src_img):
                src_img = os.path.join(atelec_img_dir, name + '.png')
            if not os.path.exists(src_img):
                src_img = os.path.join(atelec_img_dir, name + '.jpeg')

        if os.path.exists(src_img):
            dst_img = os.path.join(out_img_dir, os.path.basename(src_img))
            if not os.path.exists(dst_img):
                shutil.copy2(src_img, dst_img)
            merged_count += 1
            if has_pneumo and has_atelec:
                both_count += 1
            elif has_pneumo:
                pneumo_only_count += 1
            elif has_atelec:
                atelec_only_count += 1

        save_yolo_labels(os.path.join(out_lbl_dir, name + '.txt'), merged_labels)

    return merged_count, pneumo_only_count, atelec_only_count, both_count


def main():
    print("=== Building 2-class Pneumothorax+Atelectasis dataset ===\n")

    for split_name, pneumo_split, atelec_split in [
        ('train', 'train', 'train'),
        ('val', 'val', 'val'),
        ('test', 'test', 'test'),
    ]:
        total, p_only, a_only, both = process_split(pneumo_split, atelec_split, split_name)
        print(f"  {split_name}: {total} images ({p_only} Pneumo-only, {a_only} Atelect-only, {both} both)")

    # Write data.yaml
    yaml_content = f"""path: {OUTPUT_DATASET}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: Pneumothorax
  1: Atelectasis
"""
    with open(os.path.join(OUTPUT_DATASET, 'data.yaml'), 'w') as f:
        f.write(yaml_content)

    print(f"\nDataset saved to: {OUTPUT_DATASET}")
    print("data.yaml written with nc=2")


if __name__ == '__main__':
    main()