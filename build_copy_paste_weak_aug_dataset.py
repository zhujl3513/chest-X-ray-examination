import os
import cv2
import numpy as np
import random
import shutil
from pathlib import Path
from tqdm import tqdm

# ============ 配置 ============
SOURCE_DATASET = r"C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1"
OUTPUT_DATASET = r"C:\Users\46523\Desktop\datasets\yolo_copy_paste_weak_aug_v1"

# 真正的弱6类（按class_counts从低到高排列）:
# class_id -> 类别名 -> 样本占比
# 12: Pneumothorax (0.60%)
# 1 : Atelectasis (0.89%)  
# 4 : Consolidation (1.22%)
# 5 : ILD (2.19%)
# 2 : Calcification (2.31%)
# 6 : Infiltration (2.90%)
WEAK_CLASS_IDS = [12, 1, 4, 5, 2, 6]

# 每个弱类需要生成的合成样本数（根据其原始样本数来设定）
TARGET_AUG_COUNT_MAP = {
    12: 800,   # Pneumothorax: 原始~1553张，扩充到800个paste实例
    1: 400,    # Atelectasis: 原始~2323张
    4: 300,    # Consolidation: 原始~3171张
    5: 250,    # ILD: 原始~5678张
    2: 200,    # Calcification: 原始~5989张
    6: 200,    # Infiltration: 原始~7538张
}

# paste参数
MAX_PASTES_PER_IMAGE = 3
PASTE_ALPHA_RANGE = (0.55, 0.85)
PASTE_SCALE_RANGE = (0.7, 1.3)
BLUR_KERNEL_EDGE = 5
LUNG_BORDER_MARGIN = 0.08

# 类别名映射（用于输出信息）
CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis"
]

random.seed(42)
np.random.seed(42)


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


def extract_roi(image, x, y, w, h, img_h, img_w):
    x1 = int((x - w/2) * img_w)
    y1 = int((y - h/2) * img_h)
    x2 = int((x + w/2) * img_w)
    y2 = int((y + h/2) * img_h)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)
    if x2 <= x1 or y2 <= y1:
        return None, None, None, None
    roi = image[y1:y2, x1:x2].copy()
    return roi, x1, y1, x2, y2


def blend_paste(target_img, roi, px, py, pw, ph, alpha):
    roi_resized = cv2.resize(roi, (pw, ph), interpolation=cv2.INTER_LINEAR)
    roi_float = roi_resized.astype(np.float32)
    target_float = target_img[py:py+ph, px:px+pw].astype(np.float32)
    blended = alpha * roi_float + (1 - alpha) * target_float
    # 边缘羽化
    mask = np.ones((ph, pw), dtype=np.float32)
    edge = BLUR_KERNEL_EDGE
    mask[:edge, :] = np.linspace(0, 1, edge)[:, np.newaxis]
    mask[-edge:, :] = np.linspace(1, 0, edge)[:, np.newaxis]
    mask[:, :edge] *= np.linspace(0, 1, edge)[np.newaxis, :]
    mask[:, -edge:] *= np.linspace(1, 0, edge)[np.newaxis, :]
    mask_3c = np.stack([mask]*3, axis=-1)
    blended = mask_3c * blended + (1 - mask_3c) * target_float
    target_img[py:py+ph, px:px+pw] = blended.astype(np.uint8)


def collect_weak_class_rois():
    train_img_dir = os.path.join(SOURCE_DATASET, "images", "train")
    train_lbl_dir = os.path.join(SOURCE_DATASET, "labels", "train")

    roi_bank = {cls_id: [] for cls_id in WEAK_CLASS_IDS}
    roi_images = {cls_id: [] for cls_id in WEAK_CLASS_IDS}

    label_files = [f for f in os.listdir(train_lbl_dir) if f.endswith('.txt')]
    print(f"[1/5] 扫描训练集 {len(label_files)} 个标注文件，收集弱类ROI...")

    for lbl_file in tqdm(label_files, desc="收集ROI"):
        lbl_path = os.path.join(train_lbl_dir, lbl_file)
        labels = load_yolo_labels(lbl_path)
        img_name = lbl_file.replace('.txt', '.png')
        img_path = os.path.join(train_img_dir, img_name)
        if not os.path.exists(img_path):
            img_name_jpg = lbl_file.replace('.txt', '.jpg')
            img_path = os.path.join(train_img_dir, img_name_jpg)
        if not os.path.exists(img_path):
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue
        img_h, img_w = image.shape[:2]

        for cls_id, x, y, w, h in labels:
            if cls_id in WEAK_CLASS_IDS:
                roi, x1, y1, x2, y2 = extract_roi(image, x, y, w, h, img_h, img_w)
                if roi is not None and roi.size > 0:
                    roi_bank[cls_id].append(roi)
                    roi_images[cls_id].append(img_name)

    print("\n弱类ROI收集统计:")
    for cls_id in WEAK_CLASS_IDS:
        print(f"  类别{cls_id} {CLASS_NAMES[cls_id]}: {len(roi_bank[cls_id])} 个ROI实例")

    return roi_bank, roi_images


def copy_paste_augmentation(roi_bank):
    train_img_dir = os.path.join(SOURCE_DATASET, "images", "train")
    train_lbl_dir = os.path.join(SOURCE_DATASET, "labels", "train")
    out_img_dir = os.path.join(OUTPUT_DATASET, "images", "train")
    out_lbl_dir = os.path.join(OUTPUT_DATASET, "labels", "train")

    # 同时复制val和test
    for split in ['val', 'test']:
        src_img = os.path.join(SOURCE_DATASET, "images", split)
        dst_img = os.path.join(OUTPUT_DATASET, "images", split)
        src_lbl = os.path.join(SOURCE_DATASET, "labels", split)
        dst_lbl = os.path.join(OUTPUT_DATASET, "labels", split)
        if os.path.exists(src_img):
            shutil.copytree(src_img, dst_img, dirs_exist_ok=True)
        if os.path.exists(src_lbl):
            shutil.copytree(src_lbl, dst_lbl, dirs_exist_ok=True)

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    print(f"\n[2/5] 准备paste源...")
    paste_sources = {}
    for cls_id in WEAK_CLASS_IDS:
        rois = roi_bank[cls_id]
        if not rois:
            print(f"  类别{cls_id} {CLASS_NAMES[cls_id]}: 无ROI可用，跳过")
            continue
        n_sources = min(len(rois), 200)
        sample_rois = random.sample(rois, min(n_sources, len(rois)))
        paste_sources[cls_id] = []
        for roi in sample_rois:
            h, w = roi.shape[:2]
            if w > 4 and h > 4:
                paste_sources[cls_id].append(roi)

    print(f"\n[3/5] 复制原始训练集并生成Copy-Paste增强样本...")
    label_files = [f for f in os.listdir(train_lbl_dir) if f.endswith('.txt')]

    # 先复制所有原始训练数据
    for lbl_file in tqdm(label_files, desc="复制原始"):
        lbl_path = os.path.join(train_lbl_dir, lbl_file)
        img_name_png = lbl_file.replace('.txt', '.png')
        img_name_jpg = lbl_file.replace('.txt', '.jpg')
        src_img = os.path.join(train_img_dir, img_name_png)
        if not os.path.exists(src_img):
            src_img = os.path.join(train_img_dir, img_name_jpg)
        if os.path.exists(src_img):
            shutil.copy2(src_img, os.path.join(out_img_dir, os.path.basename(src_img)))
            shutil.copy2(lbl_path, os.path.join(out_lbl_dir, lbl_file))

    # 统计各类需要生成的paste次数
    total_pastes = sum(TARGET_AUG_COUNT_MAP.get(c, 0) for c in WEAK_CLASS_IDS)
    pbar = tqdm(total=total_pastes, desc="Copy-Paste生成")

    gen_count = 0
    for cls_id in WEAK_CLASS_IDS:
        if cls_id not in paste_sources or not paste_sources[cls_id]:
            continue
        sources = paste_sources[cls_id]
        target_count = TARGET_AUG_COUNT_MAP.get(cls_id, 0)
        if target_count <= 0:
            continue

        for _ in range(target_count):
            # 随机选择目标图像
            lbl_file = random.choice(label_files)
            lbl_path = os.path.join(train_lbl_dir, lbl_file)
            img_name = lbl_file.replace('.txt', '.png')
            img_path = os.path.join(train_img_dir, img_name)
            if not os.path.exists(img_path):
                img_name = lbl_file.replace('.txt', '.jpg')
                img_path = os.path.join(train_img_dir, img_name)
            if not os.path.exists(img_path):
                continue

            target_img = cv2.imread(img_path)
            if target_img is None:
                continue
            img_h, img_w = target_img.shape[:2]
            target_labels = load_yolo_labels(lbl_path)

            # 随机选择paste源
            src_roi = random.choice(sources)
            src_h, src_w = src_roi.shape[:2]

            # 随机缩放
            scale = random.uniform(*PASTE_SCALE_RANGE)
            new_w = int(src_w * scale)
            new_h = int(src_h * scale)

            # 随机旋转小幅(±15度)
            angle = random.uniform(-15, 15)
            rot_mat = cv2.getRotationMatrix2D((new_w/2, new_h/2), angle, 1.0)
            src_roi_scaled = cv2.resize(src_roi, (new_w, new_h))
            src_roi_rotated = cv2.warpAffine(
                src_roi_scaled, rot_mat, (new_w, new_h),
                borderMode=cv2.BORDER_REPLICATE
            )

            # 在肺部区域随机选择粘贴位置(避开边缘)
            margin = int(LUNG_BORDER_MARGIN * min(img_w, img_h))
            paste_w = min(new_w, img_w - 2*margin)
            paste_h = min(new_h, img_h - 2*margin)
            if paste_w < 4 or paste_h < 4:
                continue

            px = random.randint(margin, img_w - paste_w - margin)
            py = random.randint(margin, img_h - paste_h - margin)
            paste_w = min(paste_w, img_w - px)
            paste_h = min(paste_h, img_h - py)

            # 粘贴ROI
            alpha = random.uniform(*PASTE_ALPHA_RANGE)
            blend_paste(target_img, src_roi_rotated, px, py, paste_w, paste_h, alpha)

            # 生成新标注
            cx = (px + paste_w/2) / img_w
            cy = (py + paste_h/2) / img_h
            bw = paste_w / img_w
            bh = paste_h / img_h
            target_labels.append((cls_id, cx, cy, bw, bh))

            # 保存增强后的图像和标注
            base_name = f"copypaste_{cls_id:02d}_{gen_count:06d}"
            out_img_path = os.path.join(out_img_dir, f"{base_name}.png")
            out_lbl_path = os.path.join(out_lbl_dir, f"{base_name}.txt")
            cv2.imwrite(out_img_path, target_img)
            save_yolo_labels(out_lbl_path, target_labels)

            gen_count += 1
            pbar.update(1)

    pbar.close()
    print(f"\n  生成 {gen_count} 个Copy-Paste增强样本")


def create_data_yaml():
    print(f"\n[4/5] 创建 data.yaml...")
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
    yaml_path = os.path.join(OUTPUT_DATASET, "data.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"  已保存: {yaml_path}")


def print_stats():
    print(f"\n[5/5] 最终数据集统计:")
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(OUTPUT_DATASET, "images", split)
        lbl_dir = os.path.join(OUTPUT_DATASET, "labels", split)
        if os.path.exists(img_dir):
            imgs = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg'))]
            labels = [f for f in os.listdir(lbl_dir) if f.endswith('.txt')] if os.path.exists(lbl_dir) else []
            print(f"  {split}: {len(imgs)} images, {len(labels)} labels")

    # 统计弱类标注数
    train_lbl_dir = os.path.join(OUTPUT_DATASET, "labels", "train")
    class_counts = {c: 0 for c in range(14)}
    if os.path.exists(train_lbl_dir):
        for lbl_file in os.listdir(train_lbl_dir):
            if lbl_file.endswith('.txt'):
                labels = load_yolo_labels(os.path.join(train_lbl_dir, lbl_file))
                for cls_id, _, _, _, _ in labels:
                    class_counts[cls_id] = class_counts.get(cls_id, 0) + 1

    print("\n训练集各类标注数:")
    for cls_id in range(14):
        marker = " <== WEAK" if cls_id in WEAK_CLASS_IDS else ""
        print(f"  类别{cls_id:2d} {CLASS_NAMES[cls_id]:25s}: {class_counts[cls_id]:6d}{marker}")


if __name__ == "__main__":
    print("=" * 60)
    print("Copy-Paste 弱类数据增强系统")
    print(f"源数据集: {SOURCE_DATASET}")
    print(f"输出数据集: {OUTPUT_DATASET}")
    print(f"弱类ID: {WEAK_CLASS_IDS}")
    print(f"目标paste数: {TARGET_AUG_COUNT_MAP}")
    print("=" * 60)

    roi_bank, roi_images = collect_weak_class_rois()

    usable = {c: r for c, r in roi_bank.items() if r}
    if not usable:
        print("错误: 未找到任何弱类ROI!")
        exit(1)

    copy_paste_augmentation(roi_bank)
    create_data_yaml()
    print_stats()

    print(f"\n完成! 增强数据集位于: {OUTPUT_DATASET}")
    print(f"data.yaml: {os.path.join(OUTPUT_DATASET, 'data.yaml')}")