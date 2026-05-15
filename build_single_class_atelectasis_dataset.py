"""Extract Atelectasis single-class detection dataset from full dataset.

Output format:
- Only Atelectasis (class_id=1) annotations preserved
- Negative samples (no atelectasis) kept as background
- Images saved to C:/Users/46523/Desktop/datasets
"""

import os
import random
import shutil
from pathlib import Path

SOURCE_DATASET = r'C:\Users\46523\Desktop\datasets\yolo_copy_paste_weak_aug_v1'
OUTPUT_DATASET = r'C:\Users\46523\Desktop\datasets\yolo_atelectasis_single_class_v1'

ATELECTASIS_CLASS_ID = 1

KEEP_ALL_ATELECTASIS_POSITIVE = True
NEGATIVE_SAMPLE_RATIO = 4.0
MAX_TRAIN_IMAGES = 4000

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


def has_atelectasis(labels):
    return any(lbl[0] == ATELECTASIS_CLASS_ID for lbl in labels)


def filter_atelectasis_only(labels):
    return [(ATELECTASIS_CLASS_ID, x, y, w, h) for cls_id, x, y, w, h in labels if cls_id == ATELECTASIS_CLASS_ID]


def save_yolo_labels(label_path, labels):
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, 'w') as f:
        for cls_id, x, y, w, h in labels:
            f.write(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def build_single_class_dataset():
    print("=" * 60)
    print(f"Atelectasis(肺不张) 单类检测数据集构建")
    print(f"源数据集: {SOURCE_DATASET}")
    print(f"输出数据集: {OUTPUT_DATASET}")
    print(f"正类ID: {ATELECTASIS_CLASS_ID} (输出时映射为0)")
    print("=" * 60)

    for split in ['val', 'test']:
        src_img_dir = os.path.join(SOURCE_DATASET, "images", split)
        src_lbl_dir = os.path.join(SOURCE_DATASET, "labels", split)
        dst_img_dir = os.path.join(OUTPUT_DATASET, "images", split)
        dst_lbl_dir = os.path.join(OUTPUT_DATASET, "labels", split)
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lbl_dir, exist_ok=True)

        if os.path.exists(src_lbl_dir):
            lbl_files = [f for f in os.listdir(src_lbl_dir) if f.endswith('.txt')]
            for lbl_file in lbl_files:
                lbl_path = os.path.join(src_lbl_dir, lbl_file)
                labels = load_yolo_labels(lbl_path)
                atel_labels = filter_atelectasis_only(labels)

                for ext in ['.png', '.jpg']:
                    img_name = lbl_file.replace('.txt', ext)
                    img_path = os.path.join(src_img_dir, img_name)
                    if os.path.exists(img_path):
                        shutil.copy2(img_path, os.path.join(dst_img_dir, img_name))
                        if atel_labels:
                            save_yolo_labels(os.path.join(dst_lbl_dir, lbl_file), atel_labels)
                        break

    src_train_img = os.path.join(SOURCE_DATASET, "images", "train")
    src_train_lbl = os.path.join(SOURCE_DATASET, "labels", "train")
    dst_train_img = os.path.join(OUTPUT_DATASET, "images", "train")
    dst_train_lbl = os.path.join(OUTPUT_DATASET, "labels", "train")
    os.makedirs(dst_train_img, exist_ok=True)
    os.makedirs(dst_train_lbl, exist_ok=True)

    lbl_files = [f for f in os.listdir(src_train_lbl) if f.endswith('.txt')]

    positive_files = []
    negative_files = []

    for lbl_file in lbl_files:
        labels = load_yolo_labels(os.path.join(src_train_lbl, lbl_file))
        if has_atelectasis(labels):
            positive_files.append((lbl_file, labels))
        else:
            negative_files.append((lbl_file, labels))

    print(f"\n肺不张正样本: {len(positive_files)} 张")
    print(f"无肺不张负样本: {len(negative_files)} 张")

    selected = []
    for lbl_file, labels in positive_files:
        atel_labels = filter_atelectasis_only(labels)
        selected.append((lbl_file, atel_labels))

    n_positive = len(positive_files)
    n_negative_sample = min(int(n_positive * NEGATIVE_SAMPLE_RATIO), len(negative_files))
    neg_sample = random.sample(negative_files, n_negative_sample)
    for lbl_file, _ in neg_sample:
        selected.append((lbl_file, []))

    if len(selected) > MAX_TRAIN_IMAGES:
        random.shuffle(selected)
        selected = selected[:MAX_TRAIN_IMAGES]

    print(f"最终训练集: {len(selected)} 张 (正:{n_positive}, 负:{n_negative_sample})")

    write_count = 0
    for lbl_file, atel_labels in selected:
        src_lbl_path = os.path.join(src_train_lbl, lbl_file)
        for ext in ['.png', '.jpg']:
            img_name = lbl_file.replace('.txt', ext)
            img_path = os.path.join(src_train_img, img_name)
            if os.path.exists(img_path):
                shutil.copy2(img_path, os.path.join(dst_train_img, img_name))
                if atel_labels:
                    save_yolo_labels(os.path.join(dst_train_lbl, lbl_file), atel_labels)
                write_count += 1
                break

    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(OUTPUT_DATASET, "images", split)
        lbl_dir = os.path.join(OUTPUT_DATASET, "labels", split)
        n_img = len([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg'))]) if os.path.exists(img_dir) else 0
        n_lbl = len([f for f in os.listdir(lbl_dir) if f.endswith('.txt')]) if os.path.exists(lbl_dir) else 0
        print(f"  {split}: {n_img} images, {n_lbl} labels")

    yaml_path = os.path.join(OUTPUT_DATASET, "data.yaml")
    yaml_content = f"""names:
- Atelectasis
nc: 1
path: {OUTPUT_DATASET}
test: images/test
train: images/train
val: images/val
"""
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"\ndata.yaml: {yaml_path}")

    total_pos = 0
    for split in ['train', 'val', 'test']:
        lbl_dir = os.path.join(OUTPUT_DATASET, "labels", split)
        if os.path.exists(lbl_dir):
            for lbl_file in os.listdir(lbl_dir):
                if lbl_file.endswith('.txt'):
                    labels = load_yolo_labels(os.path.join(lbl_dir, lbl_file))
                    total_pos += len(labels)
    print(f"肺不张总标注框数: {total_pos}")
    print(f"\n完成! 位于: {OUTPUT_DATASET}")
    print(f"data.yaml: {os.path.join(OUTPUT_DATASET, 'data.yaml')}")


if __name__ == "__main__":
    build_single_class_dataset()