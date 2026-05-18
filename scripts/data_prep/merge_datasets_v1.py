r"""合并原始数据集与外部数据集到统一目录
使用硬链接（不占用额外磁盘空间）

输入:
  C:\Users\46523\Desktop\datasets\yolo_detection_dataset_v1\  (原始16,625张)
  C:\Users\46523\Desktop\datasets\yolo_external_dataset_v1\  (外部10,918张)

输出:
  C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1\
    images\train\  (原始train + 全部外部数据)
    images\val\    (原始val不变)
    images\test\   (原始test不变)
    labels\train\  (对应labels)
    labels\val\
    labels\test\
    data.yaml
"""

import os
import sys
import shutil
import argparse
import time
from pathlib import Path
from collections import Counter

try:
    import yaml
except ImportError:
    import ruamel.yaml as yaml

BASE = Path(r'C:\Users\46523\Desktop\datasets')
ORIGINAL = BASE / 'yolo_detection_dataset_v1'
EXTERNAL = BASE / 'yolo_external_dataset_v1'
DEFAULT_OUTPUT = BASE / 'yolo_combined_dataset_v1'

TARGET_CLASSES = [
    'Aortic enlargement', 'Atelectasis', 'Calcification', 'Cardiomegaly',
    'Consolidation', 'ILD', 'Infiltration', 'Lung Opacity',
    'Nodule/Mass', 'Other lesion', 'Pleural effusion', 'Pleural thickening',
    'Pneumothorax', 'Pulmonary fibrosis',
]


def link_or_copy(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(str(src), str(dst))
    return True


def merge_split(src_images: Path, src_labels: Path, dst_images: Path, dst_labels: Path,
                split_name: str, prefix: str = ""):
    """合并一个split的数据"""
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    img_count = 0
    lbl_count = 0
    skipped = 0

    for img_file in sorted(src_images.glob('*.jpg')) + sorted(src_images.glob('*.png')):
        name = img_file.stem
        dst_name = f'{prefix}{name}' if prefix else name
        dst_img = dst_images / f'{dst_name}{img_file.suffix}'

        lbl_file = src_labels / f'{name}.txt'
        if not lbl_file.exists():
            lbl_file = src_labels / 'train' / f'{name}.txt'

        dst_lbl = dst_labels / f'{dst_name}.txt'

        if link_or_copy(img_file, dst_img):
            img_count += 1

        if lbl_file.exists():
            if link_or_copy(lbl_file, dst_lbl):
                lbl_count += 1
        else:
            skipped += 1

    print(f"  {split_name}: {img_count} images, {lbl_count} labels, {skipped} missing labels")
    return img_count, lbl_count


def merge_external_data(dst_images: Path, dst_labels: Path):
    """合并外部数据集（全部加入训练集）"""
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    img_count = 0
    lbl_count = 0
    missing = 0

    for img_file in sorted(EXTERNAL.glob('images/*.png')):
        name = img_file.stem
        dst_img = dst_images / f'{name}.png'
        lbl_file = EXTERNAL / 'labels' / f'{name}.txt'

        if link_or_copy(img_file, dst_img):
            img_count += 1

        if lbl_file.exists():
            dst_lbl = dst_labels / f'{name}.txt'
            if link_or_copy(lbl_file, dst_lbl):
                lbl_count += 1
        else:
            missing += 1

    print(f"  External: {img_count} images, {lbl_count} labels, {missing} missing labels")
    return img_count, lbl_count


def generate_combined_yaml(output_dir: Path):
    """生成最终data.yaml"""
    data = {
        'path': str(output_dir),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': len(TARGET_CLASSES),
        'names': TARGET_CLASSES,
    }
    yaml_path = output_dir / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    return yaml_path


def compute_class_stats(labels_dir: Path):
    """统计类别分布"""
    stats = Counter()
    total_boxes = 0
    for lbl in sorted(labels_dir.glob('*.txt')):
        content = lbl.read_text(encoding='utf-8').strip()
        if not content:
            continue
        for line in content.split('\n'):
            parts = line.strip().split()
            if not parts:
                continue
            try:
                cid = int(parts[0])
                stats[cid] += 1
                total_boxes += 1
            except (ValueError, IndexError):
                pass
    return stats, total_boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument('--use-copy', action='store_true', help='使用复制而非硬链接')
    args = parser.parse_args()

    output_dir = Path(args.output)

    if args.use_copy:
        global link_or_copy

        def link_or_copy_copy(src, dst):
            if dst.exists():
                return False
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src), str(dst))
            return True
        link_or_copy = link_or_copy_copy

    print("=" * 70)
    print("数据集合并 v1")
    print(f"原始数据集: {ORIGINAL}")
    print(f"外部数据集: {EXTERNAL}")
    print(f"输出目录:   {output_dir}")
    print(f"模式:       {'复制' if args.use_copy else '硬链接（不占额外空间）'}")
    print("=" * 70)

    t0 = time.time()

    # 1. 合并原始train
    print("\n[1/4] 合并原始训练集...")
    merge_split(
        ORIGINAL / 'images' / 'train',
        ORIGINAL / 'labels' / 'train',
        output_dir / 'images' / 'train',
        output_dir / 'labels' / 'train',
        'Original Train'
    )

    # 2. 合并原始val
    print("\n[2/4] 合并原始验证集...")
    merge_split(
        ORIGINAL / 'images' / 'val',
        ORIGINAL / 'labels' / 'val',
        output_dir / 'images' / 'val',
        output_dir / 'labels' / 'val',
        'Original Val'
    )

    # 3. 合并原始test
    print("\n[3/4] 合并原始测试集...")
    merge_split(
        ORIGINAL / 'images' / 'test',
        ORIGINAL / 'labels' / 'test',
        output_dir / 'images' / 'test',
        output_dir / 'labels' / 'test',
        'Original Test'
    )

    # 4. 合并外部数据到train
    print("\n[4/4] 合并外部数据到训练集...")
    merge_external_data(
        output_dir / 'images' / 'train',
        output_dir / 'labels' / 'train',
    )

    # 5. 生成data.yaml
    yaml_path = generate_combined_yaml(output_dir)

    # 6. 统计
    print("\n" + "=" * 70)
    print("合并完成统计")
    print("=" * 70)

    for split in ['train', 'val', 'test']:
        img_dir = output_dir / 'images' / split
        lbl_dir = output_dir / 'labels' / split
        img_count = len(list(img_dir.glob('*.*'))) if img_dir.exists() else 0
        lbl_count = len(list(lbl_dir.glob('*.txt'))) if lbl_dir.exists() else 0
        stats, boxes = compute_class_stats(lbl_dir)
        print(f"  {split}: {img_count} images, {lbl_count} labels, {boxes} boxes")

    elapsed = time.time() - t0
    print(f"\n  耗时: {elapsed:.1f}s")
    print(f"  配置文件: {yaml_path}")

    print("\n" + "=" * 70)
    print("数据整合完成！后续训练使用：")
    print(f"  {yaml_path}")
    print("=" * 70)


if __name__ == '__main__':
    main()