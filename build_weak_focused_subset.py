import os
import random
import shutil
from pathlib import Path
from tqdm import tqdm

# ============ 配置 ============
SOURCE_DATASET = r"C:\Users\46523\Desktop\datasets\yolo_copy_paste_weak_aug_v1"
OUTPUT_DATASET = r"C:\Users\46523\Desktop\datasets\yolo_weak_focused_v1"

# 弱6类（按照真正稀缺程度）
WEAK_CLASS_IDS = [12, 1, 4, 5, 2, 6]
# Pneumothorax(12), Atelectasis(1), Consolidation(4), ILD(5), Calcification(2), Infiltration(6)

# 强类作为上下文（大病灶、常见病）
STRONG_CLASS_IDS = [3, 7, 8, 10, 11]
# Cardiomegaly(3), Lung Opacity(7), Nodule/Mass(8), Pleural effusion(10), Pleural thickening(11)

# 保留配置
KEEP_ALL_WEAK_IMAGES = True
STRONG_IMAGE_RATIO = 0.25  # 保留25%的强类图片
MAX_TRAIN_IMAGES = 8000   # 训练集上限（原始~11500张)
random.seed(42)

CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis"
]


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


def classify_image(labels):
    """判断图像属于弱类、强类、或中等类"""
    cls_set = set(lbl[0] for lbl in labels)
    has_weak = bool(cls_set & set(WEAK_CLASS_IDS))
    has_strong = bool(cls_set & set(STRONG_CLASS_IDS))
    if has_weak:
        return "weak"
    elif has_strong:
        return "strong"
    else:
        return "medium"


def build_weak_focused_subset():
    print("=" * 60)
    print("弱类聚焦训练子集构建")
    print(f"源数据集: {SOURCE_DATASET}")
    print(f"输出数据集: {OUTPUT_DATASET}")
    print(f"弱类(全保留): {[CLASS_NAMES[c] for c in WEAK_CLASS_IDS]}")
    print(f"强类(采样{STRONG_IMAGE_RATIO*100:.0f}%): {[CLASS_NAMES[c] for c in STRONG_CLASS_IDS]}")
    print("=" * 60)

    # 复制val和test（不做任何改变）
    for split in ['val', 'test']:
        src_img = os.path.join(SOURCE_DATASET, "images", split)
        dst_img = os.path.join(OUTPUT_DATASET, "images", split)
        src_lbl = os.path.join(SOURCE_DATASET, "labels", split)
        dst_lbl = os.path.join(OUTPUT_DATASET, "labels", split)
        if os.path.exists(src_img):
            print(f"\n复制 {split} 集...")
            shutil.copytree(src_img, dst_img, dirs_exist_ok=True)
        if os.path.exists(src_lbl):
            shutil.copytree(src_lbl, dst_lbl, dirs_exist_ok=True)

    train_img_dir = os.path.join(SOURCE_DATASET, "images", "train")
    train_lbl_dir = os.path.join(SOURCE_DATASET, "labels", "train")
    out_img_dir = os.path.join(OUTPUT_DATASET, "images", "train")
    out_lbl_dir = os.path.join(OUTPUT_DATASET, "labels", "train")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    lbl_files = [f for f in os.listdir(train_lbl_dir) if f.endswith('.txt')]
    print(f"\n扫描训练集 {len(lbl_files)} 个标注文件...")

    weak_files = []
    strong_files = []
    medium_files = []

    for lbl_file in tqdm(lbl_files, desc="分类图像"):
        labels = load_yolo_labels(os.path.join(train_lbl_dir, lbl_file))
        cat = classify_image(labels)
        if cat == "weak":
            weak_files.append(lbl_file)
        elif cat == "strong":
            strong_files.append(lbl_file)
        else:
            medium_files.append(lbl_file)

    print(f"\n图像分类统计:")
    print(f"  弱类图像(含{len(WEAK_CLASS_IDS)}个弱类之一): {len(weak_files)} 张")
    print(f"  强类图像(仅含大病灶): {len(strong_files)} 张")
    print(f"  中等类图像(其他): {len(medium_files)} 张")

    # 采样策略
    selected = list(weak_files)  # 全部保留弱类

    n_strong_sample = int(len(strong_files) * STRONG_IMAGE_RATIO)
    selected += random.sample(strong_files, n_strong_sample)

    n_medium_sample = int(len(medium_files) * STRONG_IMAGE_RATIO)
    selected += random.sample(medium_files, n_medium_sample)

    # 如果超过上限，随机丢弃
    if len(selected) > MAX_TRAIN_IMAGES:
        selected = random.sample(selected, MAX_TRAIN_IMAGES)

    print(f"\n最终选择: {len(selected)} 张训练图像")
    print(f"  - 弱类: {len(weak_files)} 张 (100%保留)")
    print(f"  - 强类采样: {n_strong_sample} 张 (从{len(strong_files)}中)")
    print(f"  - 中等类采样: {n_medium_sample} 张 (从{len(medium_files)}中)")

    # 复制文件
    print(f"\n复制文件...")
    for lbl_file in tqdm(selected, desc="复制"):
        lbl_path = os.path.join(train_lbl_dir, lbl_file)
        for ext in ['.png', '.jpg']:
            img_name = lbl_file.replace('.txt', ext)
            img_path = os.path.join(train_img_dir, img_name)
            if os.path.exists(img_path):
                shutil.copy2(img_path, os.path.join(out_img_dir, img_name))
                shutil.copy2(lbl_path, os.path.join(out_lbl_dir, lbl_file))
                break

    # 统计最终标注分布
    class_counts = {c: 0 for c in range(14)}
    for lbl_file in os.listdir(out_lbl_dir):
        if lbl_file.endswith('.txt'):
            labels = load_yolo_labels(os.path.join(out_lbl_dir, lbl_file))
            for cls_id, _, _, _, _ in labels:
                class_counts[cls_id] = class_counts.get(cls_id, 0) + 1

    print("\n训练集各类标注数:")
    for cls_id in range(14):
        marker = " <== WEAK" if cls_id in WEAK_CLASS_IDS else ""
        print(f"  类别{cls_id:2d} {CLASS_NAMES[cls_id]:25s}: {class_counts[cls_id]:6d}{marker}")

    # 创建 data.yaml
    yaml_path = os.path.join(OUTPUT_DATASET, "data.yaml")
    yaml_content = f"""names:
- Aortic enlargement
- Atelectasis
- Calcification
- Cardiomegaly
- Consolidation
- ILD
- Infiltration
- Lung Opacity
- Nodule/Mass
- Other lesion
- Pleural effusion
- Pleural thickening
- Pneumothorax
- Pulmonary fibrosis
nc: 14
path: {OUTPUT_DATASET}
test: images/test
train: images/train
val: images/val
"""
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"\ndata.yaml: {yaml_path}")

    # 统计文件数
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(OUTPUT_DATASET, "images", split)
        if os.path.exists(img_dir):
            n_imgs = len([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg'))])
            print(f"  {split}: {n_imgs} images")

    print(f"\n完成! 位于: {OUTPUT_DATASET}")


if __name__ == "__main__":
    build_weak_focused_subset()