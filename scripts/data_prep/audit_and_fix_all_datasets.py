"""
Comprehensive dataset audit and fix script.
Checks ALL YOLO datasets, reports issues, and rebuilds broken ones.
"""

import os
import random
import shutil
from pathlib import Path
from collections import defaultdict

random.seed(42)

COMBINED = r'C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1'
DATASETS_DIR = r'C:\Users\46523\Desktop\datasets'

CLASS_NAMES_14 = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis"
]


def load_labels(path):
    if not os.path.exists(path):
        return []
    labels = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                labels.append([float(x) for x in parts])
    return labels


def save_labels(path, labels):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for lbl in labels:
            f.write(' '.join(str(x) for x in lbl) + '\n')


def read_yaml(path):
    """Simple YAML reader for data.yaml files."""
    result = {}
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        content = f.read()
    # Very simple parser
    current_key = None
    current_list = None
    for line in content.split('\n'):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if stripped.startswith('- '):
            if current_list is not None:
                current_list.append(stripped[2:].strip().strip("'").strip('"'))
            continue
        if ':' in stripped:
            if current_list is not None and current_key:
                result[current_key] = current_list
                current_list = None
            key, _, val = stripped.partition(':')
            key = key.strip()
            val = val.strip().strip("'").strip('"')
            if val == '' or val == '[]':
                current_list = []
                current_key = key
            else:
                result[key] = val
    if current_list is not None and current_key:
        result[current_key] = current_list
    return result


def analyze_dataset(name, root_dir):
    """Full analysis of a YOLO dataset."""
    data_yaml = os.path.join(root_dir, "data.yaml")
    yaml_info = read_yaml(data_yaml)
    if yaml_info is None:
        return {"name": name, "error": "no data.yaml"}

    nc = int(yaml_info.get("nc", 0))
    names = yaml_info.get("names", [])

    report = {
        "name": name,
        "nc": nc,
        "names": names,
        "splits": {}
    }

    for split in ["train", "val", "test"]:
        img_dir = os.path.join(root_dir, "images", split)
        lbl_dir = os.path.join(root_dir, "labels", split)
        if not os.path.exists(img_dir):
            continue

        imgs = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png','.jpg','.jpeg'))])
        lbls = sorted([f for f in os.listdir(lbl_dir) if f.endswith('.txt')]) if os.path.exists(lbl_dir) else []

        # Match images to labels
        img_stems = {os.path.splitext(f)[0] for f in imgs}
        lbl_stems = {os.path.splitext(f)[0] for f in lbls}

        orphans_img = img_stems - lbl_stems  # images without labels
        orphans_lbl = lbl_stems - img_stems  # labels without images

        class_boxes = defaultdict(int)
        empty_count = 0
        total_boxes = 0
        has_boxes_count = 0

        for lbl_file in lbls:
            labels = load_labels(os.path.join(lbl_dir, lbl_file))
            if len(labels) == 0:
                empty_count += 1
            else:
                has_boxes_count += 1
            for lbl in labels:
                cls = int(lbl[0])
                class_boxes[cls] += 1
                total_boxes += 1

        split_report = {
            "images": len(imgs),
            "labels": len(lbls),
            "orphan_images": len(orphans_img),
            "orphan_labels": len(orphans_lbl),
            "empty_labels": empty_count,
            "has_boxes_labels": has_boxes_count,
            "total_boxes": total_boxes,
            "class_boxes": dict(class_boxes),
        }
        report["splits"][split] = split_report

    return report


def print_report(report):
    """Pretty print a dataset report."""
    if "error" in report:
        print(f"  ERROR: {report['error']}")
        return

    print(f"  Classes: {report['nc']} => {report['names']}")
    for split, s in report.get("splits", {}).items():
        issues = []
        if s["orphan_images"] > 0:
            issues.append(f"ORPHAN_IMAGES={s['orphan_images']}")
        if s["orphan_labels"] > 0:
            issues.append(f"ORPHAN_LABELS={s['orphan_labels']}")
        issue_str = f"  !!!{', '.join(issues)}" if issues else ""
        pct_empty = s["empty_labels"] / max(s["labels"], 1) * 100
        print(f"  {split:5s}: {s['images']:5d}img {s['labels']:5d}lbl "
              f"(empty={s['empty_labels']} [{pct_empty:.0f}%], boxes={s['total_boxes']}){issue_str}")


def check_dataset_consistency(name, root_dir):
    """Check if all images referenced from labels exist and vice versa."""
    issues = []
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(root_dir, "images", split)
        lbl_dir = os.path.join(root_dir, "labels", split)
        if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
            continue
        imgs = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(('.png','.jpg','.jpeg'))}
        lbls = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith('.txt')}
        for stem in imgs - lbls:
            issues.append(f"{name}/{split}: MISSING_LABEL {stem}")
        for stem in lbls - imgs:
            issues.append(f"{name}/{split}: MISSING_IMAGE {stem}")
    return issues


# ========== MAIN ==========
print("=" * 70)
print("STEP 1: Comprehensive audit of ALL YOLO datasets")
print("=" * 70)

all_problems = []

# Find all datasets with data.yaml
all_datasets = []
for d in os.listdir(DATASETS_DIR):
    dp = os.path.join(DATASETS_DIR, d)
    if not os.path.isdir(dp):
        continue
    if os.path.exists(os.path.join(dp, "data.yaml")):
        all_datasets.append((d, dp))

all_datasets.sort()
print(f"\nFound {len(all_datasets)} datasets with data.yaml\n")

good = []
bad = []

for name, path in all_datasets:
    print(f"\n{'='*50}")
    print(f"Dataset: {name}")
    print(f"{'='*50}")
    report = analyze_dataset(name, path)
    print_report(report)

    issues = check_dataset_consistency(name, path)
    if issues:
        for iss in issues[:5]:
            print(f"  ISSUE: {iss}")
        if len(issues) > 5:
            print(f"  ... and {len(issues)-5} more issues")
        all_problems.extend(issues)

    # Classify
    has_orphans = any(s.get("orphan_images", 0) > 0 for s in report.get("splits", {}).values())
    has_empty = any(s.get("empty_labels", 0) > s.get("labels", 0) * 0.5 for s in report.get("splits", {}).values())

    if has_orphans:
        bad.append((name, report, "has orphan images"))
    elif has_empty:
        bad.append((name, report, "too many empty labels"))
    else:
        good.append((name, report))

print("\n" + "=" * 70)
print("STEP 2: Summary")
print("=" * 70)
print(f"\nGOOD datasets ({len(good)}): {[g[0] for g in good]}")
print(f"PROBLEMATIC datasets ({len(bad)}):")
for b_name, b_report, b_reason in bad:
    print(f"  - {b_name}: {b_reason}")

print(f"\nTotal consistency issues: {len(all_problems)}")
for p in all_problems[:20]:
    print(f"  {p}")
if len(all_problems) > 20:
    print(f"  ... and {len(all_problems)-20} more")

# ========== STEP 3: Rebuild broken incremental datasets from combined source ==========
print("\n" + "=" * 70)
print("STEP 3: Rebuild incremental datasets from combined source")
print("=" * 70)

# Class ordering for incremental stages:
# 12=Pneumothorax, 1=Atelectasis, 8=Nodule/Mass, 4=Consolidation,
# 10=Pleural effusion, 11=Pleural thickening, 3=Cardiomegaly
# (using 7 class IDs from prior analysis: Pneumo=12, Atelec=1, Nodule=8,
#  Consol=4, Effusion=10, Thickening=11, Cardio=3)

INCREMENTAL_CLASS_ORDER = [12, 1, 8, 4, 10, 11, 3]
INCREMENTAL_CLASS_NAMES = [
    "Pneumothorax", "Atelectasis", "Nodule/Mass", "Consolidation",
    "Pleural effusion", "Pleural thickening", "Cardiomegaly"
]

print(f"Incremental class order: {INCREMENTAL_CLASS_ORDER}")
print(f"Class names: {INCREMENTAL_CLASS_NAMES}")


def has_any_class(labels, class_ids):
    for lbl in labels:
        if int(lbl[0]) in class_ids:
            return True
    return False


def filter_labels_to_classes(labels, class_ids):
    """Filter labels to given class_ids, remapping sequentially."""
    result = []
    for lbl in labels:
        cls = int(lbl[0])
        if cls in class_ids:
            new_cls = class_ids.index(cls)
            result.append([new_cls] + lbl[1:])
    return result


def build_incremental_dataset(stage_num, class_ids, class_names, output_dir):
    """
    Build an incremental YOLO dataset from the combined source.
    stage_num: 1-7
    class_ids: list of original class IDs to include
    class_names: corresponding names (for data.yaml)
    output_dir: where to save
    """
    nc = len(class_ids)
    print(f"\n--- Building {nc}-class dataset (stage {stage_num}) ---")
    print(f"  Classes: {class_names}")
    print(f"  Output: {output_dir}")

    # Load combined dataset's train/val/test images and labels
    # We use ALL images from combined, keeping the same val/test split
    # but only for images that have any of the target classes

    for split in ["train", "val", "test"]:
        src_img = os.path.join(COMBINED, "images", split)
        src_lbl = os.path.join(COMBINED, "labels", split)
        dst_img = os.path.join(output_dir, "images", split)
        dst_lbl = os.path.join(output_dir, "labels", split)
        os.makedirs(dst_img, exist_ok=True)
        os.makedirs(dst_lbl, exist_ok=True)

        all_lbl_files = sorted([f for f in os.listdir(src_lbl) if f.endswith('.txt')])

        positives = []  # images that have target class boxes
        negatives = []  # images without target class boxes

        for lbl_file in all_lbl_files:
            labels = load_labels(os.path.join(src_lbl, lbl_file))
            if has_any_class(labels, class_ids):
                positives.append(lbl_file)
            else:
                negatives.append(lbl_file)

        # For val/test: keep ALL images (with filtered labels or empty)
        # For train: keep positives + sampled negatives (1:2 ratio)
        if split == "train":
            neg_ratio = 2.0
            neg_count = min(int(len(positives) * neg_ratio), len(negatives))
            random.shuffle(negatives)
            selected = positives + negatives[:neg_count]
        else:
            # For val/test, keep positive images + sample negatives at 1:1
            neg_count = min(len(positives), len(negatives))
            random.shuffle(negatives)
            selected = positives + negatives[:neg_count]

        pos_count = 0
        neg_count_written = 0
        total_boxes = 0

        for lbl_file in selected:
            labels = load_labels(os.path.join(src_lbl, lbl_file))
            filtered = filter_labels_to_classes(labels, class_ids)
            is_positive = len(filtered) > 0

            for ext in ['.png', '.jpg', '.jpeg']:
                img_name = lbl_file.replace('.txt', ext)
                src_img_path = os.path.join(src_img, img_name)
                if os.path.exists(src_img_path):
                    shutil.copy2(src_img_path, os.path.join(dst_img, img_name))
                    save_labels(os.path.join(dst_lbl, lbl_file), filtered)
                    if is_positive:
                        pos_count += 1
                        total_boxes += len(filtered)
                    else:
                        neg_count_written += 1
                    break

        print(f"  {split:5s}: {pos_count + neg_count_written} images "
              f"(pos={pos_count}, neg={neg_count_written}, boxes={total_boxes})")

    # Write data.yaml
    yaml_path = os.path.join(output_dir, "data.yaml")
    names_str = '\n'.join(f'- {n}' for n in class_names)
    with open(yaml_path, 'w') as f:
        f.write(f"names:\n{names_str}\nnc: {nc}\npath: {output_dir}\n"
                f"test: images/test\ntrain: images/train\nval: images/val\n")


# Build all 7 stages
for stage in range(1, 8):
    class_ids = INCREMENTAL_CLASS_ORDER[:stage]
    class_names = INCREMENTAL_CLASS_NAMES[:stage]
    suffix = f"{stage}class_incremental_v2"
    output_dir = os.path.join(DATASETS_DIR, f"yolo_{suffix}")
    build_incremental_dataset(stage, class_ids, class_names, output_dir)

# ========== STEP 4: Final validation ==========
print("\n" + "=" * 70)
print("STEP 4: Final validation of rebuilt datasets")
print("=" * 70)

for stage in range(1, 8):
    suffix = f"{stage}class_incremental_v2"
    output_dir = os.path.join(DATASETS_DIR, f"yolo_{suffix}")
    report = analyze_dataset(f"yolo_{suffix}", output_dir)
    has_orphans = any(s.get("orphan_images", 0) > 0 for s in report.get("splits", {}).values())
    issues = check_dataset_consistency(f"yolo_{suffix}", output_dir)

    status = "OK" if not has_orphans and not issues else "!!!ISSUES!!!"
    print(f"  yolo_{suffix}: {status}")
    if has_orphans or issues:
        for iss in issues:
            print(f"    {iss}")

print("\nDone!")
