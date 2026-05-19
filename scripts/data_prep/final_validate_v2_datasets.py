"""Final validation of all rebuilt incremental v2 datasets."""
import os
from collections import defaultdict

DATASETS_DIR = r'C:\Users\46523\Desktop\datasets'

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

print("=" * 60)
print("FINAL VALIDATION: All v2 incremental datasets")
print("=" * 60)

all_ok = True

for stage in range(1, 8):
    name = f"yolo_{stage}class_incremental_v2"
    root = os.path.join(DATASETS_DIR, name)

    # Read data.yaml
    yaml_path = os.path.join(root, "data.yaml")
    with open(yaml_path, 'r') as f:
        yaml_content = f.read()

    issues = []

    for split in ["train", "val", "test"]:
        img_dir = os.path.join(root, "images", split)
        lbl_dir = os.path.join(root, "labels", split)
        if not os.path.exists(img_dir):
            issues.append(f"{split}: MISSING image dir")
            continue
        if not os.path.exists(lbl_dir):
            issues.append(f"{split}: MISSING label dir")
            continue

        imgs = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(('.png','.jpg','.jpeg'))}
        lbls = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith('.txt')}

        # Check 1: No orphan images
        orphans = imgs - lbls
        if orphans:
            issues.append(f"{split}: {len(orphans)} MISSING_LABEL images")
            all_ok = False

        # Check 2: No orphan labels
        extra = lbls - imgs
        if extra:
            issues.append(f"{split}: {len(extra)} MISSING_IMAGE labels")
            all_ok = False

        # Check 3: Check label validity and class distribution
        class_boxes = defaultdict(int)
        empty_count = 0
        total_boxes = 0
        invalid_cls = set()

        for lbl_file in lbls:
            labels = load_labels(os.path.join(lbl_dir, lbl_file))
            if len(labels) == 0:
                empty_count += 1
            for lbl in labels:
                cls = int(lbl[0])
                if cls >= stage:
                    invalid_cls.add(cls)
                class_boxes[cls] += 1
                total_boxes += 1

        if invalid_cls:
            issues.append(f"{split}: INVALID class IDs: {invalid_cls} (max should be {stage-1})")
            all_ok = False

    if not issues:
        # Print summary
        print(f"\n[OK] {name} (stage={stage}, nc={stage})")
        for split in ["train", "val", "test"]:
            img_dir = os.path.join(root, "images", split)
            lbl_dir = os.path.join(root, "labels", split)
            n_img = len(os.listdir(img_dir))
            n_lbl = len(os.listdir(lbl_dir))
            # Count boxes and empties
            class_boxes = defaultdict(int)
            empty = 0
            total_b = 0
            for f in os.listdir(lbl_dir):
                labels = load_labels(os.path.join(lbl_dir, f))
                if not labels:
                    empty += 1
                for lbl in labels:
                    class_boxes[int(lbl[0])] += 1
                    total_b += 1
            print(f"  {split:5s}: {n_img:5d}img {n_lbl:5d}lbl (empty={empty}, boxes={total_b}) "
                  f"classes={dict(sorted(class_boxes.items()))}")
    else:
        print(f"\n[FAIL] {name}:")
        for iss in issues:
            print(f"  - {iss}")

print("\n" + "=" * 60)
print(f"RESULT: {'ALL OK' if all_ok else 'SOME ISSUES FOUND'}")
print("=" * 60)

# Also verify weakboost dataset
print("\n--- yolo_seven_class_weakboost_v1 ---")
wb = os.path.join(DATASETS_DIR, "yolo_seven_class_weakboost_v1")
for split in ["train", "val", "test"]:
    img_dir = os.path.join(wb, "images", split)
    lbl_dir = os.path.join(wb, "labels", split)
    n_img = len(os.listdir(img_dir))
    n_lbl = len(os.listdir(lbl_dir))
    class_boxes = defaultdict(int)
    empty = 0
    for f in os.listdir(lbl_dir):
        labels = load_labels(os.path.join(lbl_dir, f))
        if not labels:
            empty += 1
        for lbl in labels:
            class_boxes[int(lbl[0])] += 1
    print(f"  {split:5s}: {n_img:5d}img {n_lbl:5d}lbl (empty={empty}) "
          f"boxes_per_class={dict(sorted(class_boxes.items()))}")
