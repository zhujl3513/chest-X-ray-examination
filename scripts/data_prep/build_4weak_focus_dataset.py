import sys
import os
import shutil
from pathlib import Path

sys.path.insert(0, r'E:\biyesheji\ultralytics')

DATASET_ROOT = Path(r'C:\Users\46523\Desktop\datasets\yolo_seven_class_v1')
OUTPUT_ROOT = Path(r'C:\Users\46523\Desktop\datasets\yolo_seven_class_4weak_focus_v1')

WEAK_CLASS_IDS = {2, 4, 5, 6}  # Nodule/Mass, Consolidation, Pleural effusion, Pleural thickening
WEAK_NAMES = ['Nodule/Mass', 'Consolidation', 'Pleural effusion', 'Pleural thickening']

print('=' * 60)
print('Building 4-weak-class focused training subset')
print(f'  Weak classes: {WEAK_NAMES}')
print(f'  Source: {DATASET_ROOT}')
print(f'  Output: {OUTPUT_ROOT}')
print('=' * 60)

labels_train = DATASET_ROOT / 'labels' / 'train'
labels_val = DATASET_ROOT / 'labels' / 'val'
labels_test = DATASET_ROOT / 'labels' / 'test'
images_train = DATASET_ROOT / 'images' / 'train'
images_val = DATASET_ROOT / 'images' / 'val'
images_test = DATASET_ROOT / 'images' / 'test'

if OUTPUT_ROOT.exists():
    shutil.rmtree(OUTPUT_ROOT)

(OUTPUT_ROOT / 'images' / 'train').mkdir(parents=True)
(OUTPUT_ROOT / 'labels' / 'train').mkdir(parents=True)
(OUTPUT_ROOT / 'images' / 'val').mkdir(parents=True)
(OUTPUT_ROOT / 'labels' / 'val').mkdir(parents=True)
(OUTPUT_ROOT / 'images' / 'test').mkdir(parents=True)
(OUTPUT_ROOT / 'labels' / 'test').mkdir(parents=True)

stats = {'train': {'total': 0, 'weak': 0, 'images': 0, 'instances': 0},
         'val': {'total': 0, 'weak': 0, 'images': 0, 'instances': 0},
         'test': {'total': 0, 'weak': 0, 'images': 0, 'instances': 0}}

for split in ['train', 'val', 'test']:
    label_dir = DATASET_ROOT / 'labels' / split
    image_dir = DATASET_ROOT / 'images' / split
    out_label_dir = OUTPUT_ROOT / 'labels' / split
    out_image_dir = OUTPUT_ROOT / 'images' / split

    print(f'\n--- Split: {split} ---')
    label_files = sorted(list(label_dir.glob('*.txt')))
    included = 0
    total_w_labels = 0

    for lf in label_files:
        with open(lf, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]

        if not lines:
            continue

        total_w_labels += 1
        stats[split]['total'] += 1
        stats[split]['instances'] += len(lines)

        has_weak = any(int(line.split()[0]) in WEAK_CLASS_IDS for line in lines if line)

        if has_weak:
            included += 1
            stats[split]['weak'] += 1
            stem = lf.stem
            shutil.copy(lf, out_label_dir / f'{stem}.txt')
            img_exts = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG']
            img_copied = False
            for ext in img_exts:
                src_img = image_dir / f'{stem}{ext}'
                if src_img.exists():
                    shutil.copy(src_img, out_image_dir / f'{stem}{ext}')
                    img_copied = True
                    break
            if not img_copied:
                raise FileNotFoundError(f'Image not found for {stem} in {split}')

    stats[split]['images'] = included
    print(f'  Total labels: {total_w_labels}, With >=1 weak class: {included}')

print('\n' + '=' * 60)
print('SUMMARY')
total_train = stats['train']['images']
total_val = stats['val']['images']
total_test = stats['test']['images']
total_all = total_train + total_val + total_test
print(f'  Train: {total_train} images (from {stats["train"]["total"]} total, {stats["train"]["weak"]} with weak)')
print(f'  Val:   {total_val} images (from {stats["val"]["total"]} total, {stats["val"]["weak"]} with weak)')
print(f'  Test:  {total_test} images (from {stats["test"]["total"]} total, {stats["test"]["weak"]} with weak)')
print(f'  Total: {total_all} images')
print('=' * 60)

data_yaml = f"""path: {OUTPUT_ROOT}
train: images/train
val: images/val
test: images/test
nc: 7
names:
  0: Pneumothorax
  1: Atelectasis
  2: Nodule/Mass
  3: Cardiomegaly
  4: Consolidation
  5: Pleural effusion
  6: Pleural thickening
"""

with open(OUTPUT_ROOT / 'data.yaml', 'w') as f:
    f.write(data_yaml)

print(f'data.yaml written to {OUTPUT_ROOT / "data.yaml"}')
print('\n=== VALIDATION ===')
for split in ['train', 'val', 'test']:
    l_dir = OUTPUT_ROOT / 'labels' / split
    i_dir = OUTPUT_ROOT / 'images' / split
    l_files = list(l_dir.glob('*.txt'))
    i_files = list(i_dir.glob('*'))
    label_stems = {f.stem for f in l_files}
    img_stems = {f.stem for f in i_files}
    orphan_imgs = img_stems - label_stems
    orphan_labels = label_stems - img_stems
    print(f'  {split}: {len(l_files)} labels, {len(i_files)} images, orphan_imgs={len(orphan_imgs)}, orphan_labels={len(orphan_labels)}')
    if orphan_imgs:
        print(f'    WARNING: orphan images: {list(orphan_imgs)[:5]}...')
    if orphan_labels:
        print(f'    WARNING: orphan labels: {list(orphan_labels)[:5]}...')

# Verify all labels contain at least one weak class
print('\n=== VERIFICATION: all train labels have >=1 weak class ===')
errors = 0
for lf in sorted((OUTPUT_ROOT / 'labels' / 'train').glob('*.txt')):
    with open(lf) as f:
        classes = [int(l.split()[0]) for l in f if l.strip()]
    has_weak = any(c in WEAK_CLASS_IDS for c in classes)
    if not has_weak:
        print(f'  ERROR: {lf.name} has NO weak class! classes={classes}')
        errors += 1
if errors == 0:
    print('  ALL PASSED: Every training label has >=1 weak class')
else:
    print(f'  FAILED: {errors} errors found')

print('\nAll done!')