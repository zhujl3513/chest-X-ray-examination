"""Rebuild Pneumothorax single-class dataset with PROPER label handling.
Fix: Write empty .txt label files for all negative images so YOLO treats them as explicit background.
Balance: val/test get ~25% positive ratio to prevent "predict nothing" collapse.
"""

import os
import random
import shutil
from pathlib import Path

# ============ 配置 ============
SOURCE_DATASET = r'C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1'
OUTPUT_DATASET = r'C:\Users\46523\Desktop\datasets\yolo_pneumothorax_single_class_v2'

PNEUMO_CLASS_ID = 12
OUTPUT_CLASS_ID = 0

TRAIN_NEG_RATIO = 3.0       # 训练集 负:正 比例
VAL_POSITIVE_COUNT = 200    # 验证集正样本数
TEST_POSITIVE_COUNT = 200   # 测试集正样本数
VAL_NEG_RATIO = 3.0         # 验证集 负:正 比例
TEST_NEG_RATIO = 3.0        # 测试集 负:正 比例

random.seed(42)


def load_yolo_labels(path):
    """Load YOLO format labels."""
    if not os.path.exists(path):
        return []
    labels = []
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                labels.append([float(x) for x in parts])
    return labels


def save_yolo_labels(path, labels):
    """Save YOLO format labels. Empty labels = empty file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for lbl in labels:
            f.write(' '.join(str(x) for x in lbl) + '\n')


def has_class(labels, class_id):
    for lbl in labels:
        if int(lbl[0]) == class_id:
            return True
    return False


def filter_to_class(labels, class_id, remap_to):
    result = []
    for lbl in labels:
        if int(lbl[0]) == class_id:
            result.append([remap_to] + lbl[1:])
    return result


def copy_image(src_img_dir, dst_img_dir, lbl_file):
    for ext in ['.png', '.jpg', '.jpeg']:
        img_name = lbl_file.replace('.txt', ext)
        src = os.path.join(src_img_dir, img_name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_img_dir, img_name))
            return True
    return False


def build():
    print("=" * 60)
    print("Pneumothorax 单类检测数据集 v2 重建")
    print(f"源: {SOURCE_DATASET}")
    print(f"输出: {OUTPUT_DATASET}")
    print("=" * 60)

    src_train_img = os.path.join(SOURCE_DATASET, "images", "train")
    src_train_lbl = os.path.join(SOURCE_DATASET, "labels", "train")
    src_val_img = os.path.join(SOURCE_DATASET, "images", "val")
    src_val_lbl = os.path.join(SOURCE_DATASET, "labels", "val")
    src_test_img = os.path.join(SOURCE_DATASET, "images", "test")
    src_test_lbl = os.path.join(SOURCE_DATASET, "labels", "test")

    # --- Collect all positive/negative files from train ---
    train_lbl_files = [f for f in os.listdir(src_train_lbl) if f.endswith('.txt')]
    train_positive = []
    train_negative = []

    for lbl_file in train_lbl_files:
        labels = load_yolo_labels(os.path.join(src_train_lbl, lbl_file))
        if has_class(labels, PNEUMO_CLASS_ID):
            train_positive.append(lbl_file)
        else:
            train_negative.append(lbl_file)

    random.shuffle(train_positive)
    random.shuffle(train_negative)

    n_train_pos_avail = len(train_positive)
    n_train_neg_avail = len(train_negative)
    print(f"\n源训练集: 气胸={n_train_pos_avail}, 无气胸={n_train_neg_avail}")

    # --- Split positives into train/val/test ---
    # Reserve some positives for val and test
    val_pos_count = min(VAL_POSITIVE_COUNT, n_train_pos_avail // 6)
    test_pos_count = min(TEST_POSITIVE_COUNT, n_train_pos_avail // 6)
    train_pos_count = n_train_pos_avail - val_pos_count - test_pos_count

    val_positive = train_positive[:val_pos_count]
    test_positive = train_positive[val_pos_count:val_pos_count + test_pos_count]
    train_positive = train_positive[val_pos_count + test_pos_count:]

    # --- Sample negatives for each split ---
    train_neg_count = min(int(train_pos_count * TRAIN_NEG_RATIO), n_train_neg_avail)
    val_neg_count = min(int(val_pos_count * VAL_NEG_RATIO), n_train_neg_avail - train_neg_count)
    test_neg_count = min(int(test_pos_count * TEST_NEG_RATIO), n_train_neg_avail - train_neg_count - val_neg_count)

    train_negative_sel = train_negative[:train_neg_count]
    val_negative = train_negative[train_neg_count:train_neg_count + val_neg_count]
    test_negative = train_negative[train_neg_count + val_neg_count:train_neg_count + val_neg_count + test_neg_count]

    print(f"训练集: 正={len(train_positive)}, 负={len(train_negative_sel)} (比例 1:{TRAIN_NEG_RATIO})")
    print(f"验证集: 正={len(val_positive)}, 负={len(val_negative)} (比例 1:{VAL_NEG_RATIO})")
    print(f"测试集: 正={len(test_positive)}, 负={len(test_negative)} (比例 1:{TEST_NEG_RATIO})")

    # --- Write splits ---
    splits = {
        'train': (train_positive, train_negative_sel, src_train_img, src_train_lbl),
        'val': (val_positive, val_negative, src_train_img, src_train_lbl),
        'test': (test_positive, test_negative, src_train_img, src_train_lbl),
    }

    for split_name, (positives, negatives, src_img_dir, src_lbl_dir) in splits.items():
        dst_img = os.path.join(OUTPUT_DATASET, "images", split_name)
        dst_lbl = os.path.join(OUTPUT_DATASET, "labels", split_name)
        os.makedirs(dst_img, exist_ok=True)
        os.makedirs(dst_lbl, exist_ok=True)

        count = 0
        # Positive: image + filtered labels
        for lbl_file in positives:
            labels = load_yolo_labels(os.path.join(src_lbl_dir, lbl_file))
            pneumo = filter_to_class(labels, PNEUMO_CLASS_ID, OUTPUT_CLASS_ID)
            if copy_image(src_img_dir, dst_img, lbl_file):
                save_yolo_labels(os.path.join(dst_lbl, lbl_file), pneumo)
                count += 1

        # Negative: image + EMPTY label file
        for lbl_file in negatives:
            if copy_image(src_img_dir, dst_img, lbl_file):
                save_yolo_labels(os.path.join(dst_lbl, lbl_file), [])
                count += 1

        n_img = len(os.listdir(dst_img))
        n_lbl = len(os.listdir(dst_lbl))
        print(f"  {split_name}: {n_img} images, {n_lbl} labels")

    # --- data.yaml ---
    yaml_path = os.path.join(OUTPUT_DATASET, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(f"names:\n- Pneumothorax\nnc: 1\npath: {OUTPUT_DATASET}\ntest: images/test\ntrain: images/train\nval: images/val\n")
    print(f"\ndata.yaml: {yaml_path}")

    # --- Summary ---
    total_boxes = 0
    for split in ['train', 'val', 'test']:
        lbl_dir = os.path.join(OUTPUT_DATASET, "labels", split)
        for f in os.listdir(lbl_dir):
            labels = load_yolo_labels(os.path.join(lbl_dir, f))
            total_boxes += len(labels)
    print(f"总气胸标注框: {total_boxes}")
    print(f"\n完成! {OUTPUT_DATASET}")


if __name__ == "__main__":
    build()
