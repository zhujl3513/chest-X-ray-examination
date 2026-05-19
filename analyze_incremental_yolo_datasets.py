import os
import sys
import yaml
from collections import defaultdict, Counter
from pathlib import Path

BASE_DIR = Path(r"C:\Users\46523\Desktop\datasets")

DATASET_DIRS = [
    "yolo_two_class_pneumo_atelec_v1",
    "yolo_three_class_pneumo_atelec_nodule_v1",
    "yolo_four_class_pneumo_atelec_nodule_consol_v1",
    "yolo_five_class_pneumo_atelec_nodule_cardio_consol_v1",
    "yolo_six_class_pneumo_atelec_nodule_cardio_consol_effusion_v1",
    "yolo_seven_class_v1",
    "yolo_seven_class_weakboost_v1",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_data_yaml(dataset_path):
    yaml_path = dataset_path / "data.yaml"
    if not yaml_path.exists():
        return None, f"MISSING data.yaml"
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data, None
    except Exception as e:
        return None, f"ERROR reading data.yaml: {e}"


def analyze_dataset(dataset_path, data):
    results = {}
    issues = []

    nc = data.get("nc", 0)
    names = data.get("names", {})
    if isinstance(names, list):
        name_list = names
        names = {i: n for i, n in enumerate(names)}
    elif isinstance(names, dict):
        name_list = [names.get(i, f"class_{i}") for i in range(nc)]
    else:
        name_list = [f"class_{i}" for i in range(nc)]
        names = {i: f"class_{i}" for i in range(nc)}

    results["nc"] = nc
    results["names"] = names
    results["name_list"] = name_list

    splits_to_check = ["train", "val", "test"]

    for split in splits_to_check:
        split_key = data.get(split, None)
        if split_key is None:
            continue

        img_dir = dataset_path / split_key
        label_dir = dataset_path / "labels" / split

        img_files = set()
        if img_dir.exists():
            for f in img_dir.iterdir():
                if f.suffix.lower() in IMAGE_EXTS:
                    img_files.add(f.stem)

        label_files = set()
        if label_dir.exists():
            for f in label_dir.iterdir():
                if f.suffix.lower() == ".txt":
                    label_files.add(f.stem)

        results[split] = {
            "image_count": len(img_files),
            "label_count": len(label_files),
            "images_without_labels": sorted(img_files - label_files),
            "labels_without_images": sorted(label_files - img_files),
            "empty_labels": [],
            "bbox_count": 0,
            "bbox_per_class": defaultdict(int),
            "images_with_bbox": 0,
            "images_no_bbox": 0,
        }

        for stem in sorted(label_files & img_files):
            label_path = label_dir / f"{stem}.txt"
            try:
                file_size = label_path.stat().st_size
                if file_size == 0:
                    results[split]["empty_labels"].append(stem)
                    results[split]["images_no_bbox"] += 1
                    continue

                with open(label_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                has_valid_bbox = False
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        cls_id = int(parts[0])
                        x = float(parts[1])
                        y = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                    except (ValueError, IndexError):
                        continue

                    if 0 <= cls_id < nc and w > 0 and h > 0:
                        results[split]["bbox_count"] += 1
                        results[split]["bbox_per_class"][cls_id] += 1
                        has_valid_bbox = True

                if has_valid_bbox:
                    results[split]["images_with_bbox"] += 1
                else:
                    results[split]["images_no_bbox"] += 1
                    results[split]["empty_labels"].append(stem)

            except Exception as e:
                issues.append(f"[{split}] Error reading {label_path}: {e}")

        orphan_imgs = len(results[split]["images_without_labels"])
        orphan_labels = len(results[split]["labels_without_images"])
        empty_cnt = len(results[split]["empty_labels"])

        if orphan_imgs > 0:
            issues.append(
                f"[{split}] {orphan_imgs} images have NO corresponding label file"
            )
        if orphan_labels > 0:
            issues.append(
                f"[{split}] {orphan_labels} label files have NO corresponding image"
            )
        if empty_cnt > 0:
            issues.append(
                f"[{split}] {empty_cnt} label files are EMPTY or contain no valid bbox"
            )

    results["issues"] = issues
    return results


def print_report(name, data, results):
    nc = results["nc"]
    names = results["names"]
    issues = results["issues"]

    header = f" DATASET: {name} "
    print("=" * 80)
    print(f"{header:=^80}")
    print("=" * 80)
    print()

    print("  Data YAML Summary:")
    print(f"    nc (number of classes): {nc}")
    print(f"    Classes:")
    for i in range(nc):
        print(f"      {i}: {names.get(i, f'class_{i}')}")
    print()

    splits = ["train", "val", "test"]
    summary_rows = []

    for split in splits:
        if split not in results:
            continue
        r = results[split]
        orphan_imgs = len(r["images_without_labels"])
        orphan_labels = len(r["labels_without_images"])
        empty_cnt = len(r["empty_labels"])

        print(f"  --- {split.upper()} ---")
        print(f"    Images:                  {r['image_count']}")
        print(f"    Label files:             {r['label_count']}")
        print(f"    Images WITH bboxes:      {r['images_with_bbox']}")
        print(f"    Images WITHOUT bboxes:   {r['images_no_bbox']}")
        print(f"    Empty label files:       {empty_cnt}")
        print(f"    Orphan images:           {orphan_imgs}")
        print(f"    Orphan labels:           {orphan_labels}")
        print(f"    Total bbox count:        {r['bbox_count']}")

        if r["bbox_per_class"]:
            print(f"    Bbox per class:")
            for cls_id in sorted(r["bbox_per_class"].keys()):
                cls_name = names.get(cls_id, f"class_{cls_id}")
                count = r["bbox_per_class"][cls_id]
                print(f"      {cls_id} ({cls_name}): {count}")

        if r["images_without_labels"] and len(r["images_without_labels"]) <= 20:
            print(f"    Orphan image list: {r['images_without_labels']}")
        elif r["images_without_labels"]:
            print(
                f"    Orphan image list (first 20): {r['images_without_labels'][:20]}"
            )

        print()

        summary_rows.append(
            {
                "split": split,
                "images": r["image_count"],
                "labels": r["label_count"],
                "with_bbox": r["images_with_bbox"],
                "without_bbox": r["images_no_bbox"],
                "empty": empty_cnt,
                "orphan_img": orphan_imgs,
                "orphan_lbl": orphan_labels,
                "total_bbox": r["bbox_count"],
            }
        )

    total_images = sum(r["images"] for r in summary_rows)
    total_labels = sum(r["labels"] for r in summary_rows)
    total_bbox = sum(r["total_bbox"] for r in summary_rows)
    total_with = sum(r["with_bbox"] for r in summary_rows)
    total_without = sum(r["without_bbox"] for r in summary_rows)

    print(f"  --- OVERALL ---")
    print(f"    Total images:            {total_images}")
    print(f"    Total label files:       {total_labels}")
    print(f"    Total images with bbox:  {total_with}")
    print(f"    Total images no bbox:    {total_without}")
    print(f"    Total bbox count:        {total_bbox}")
    print()

    if issues:
        print(f"  ISSUES FOUND ({len(issues)}):")
        for i, issue in enumerate(issues, 1):
            print(f"    [{i}] {issue}")
    else:
        print(f"  ISSUES FOUND: NONE - dataset looks clean!")
    print()


def main():
    results_all = {}
    for ds_name in DATASET_DIRS:
        ds_path = BASE_DIR / ds_name
        if not ds_path.exists():
            print(f"[SKIP] Directory not found: {ds_path}")
            continue

        data, err = read_data_yaml(ds_path)
        if err:
            print(f"[ERROR] {ds_name}: {err}")
            continue

        results = analyze_dataset(ds_path, data)
        results_all[ds_name] = results
        print_report(ds_name, data, results)

    print("=" * 80)
    print(" COMPARISON TABLE ")
    print("=" * 80)
    print()
    print(
        f"{'Dataset':<55} {'nc':>3} {'train':>6} {'val':>6} {'test':>6} {'total':>6} {'bbox':>7}"
    )
    print("-" * 95)
    for ds_name in DATASET_DIRS:
        if ds_name not in results_all:
            continue
        r = results_all[ds_name]
        nc = r["nc"]
        train_n = r.get("train", {}).get("image_count", 0)
        val_n = r.get("val", {}).get("image_count", 0)
        test_n = r.get("test", {}).get("image_count", 0)
        total_n = train_n + val_n + test_n
        train_b = r.get("train", {}).get("bbox_count", 0)
        val_b = r.get("val", {}).get("bbox_count", 0)
        test_b = r.get("test", {}).get("bbox_count", 0)
        total_b = train_b + val_b + test_b
        print(
            f"{ds_name:<55} {nc:>3} {train_n:>6} {val_n:>6} {test_n:>6} {total_n:>6} {total_b:>7}"
        )

    print()
    print("=" * 80)
    print(" CROSS-DATASET IMAGE OVERLAP CHECK ")
    print("=" * 80)
    print()

    dataset_stems = {}
    for ds_name in DATASET_DIRS:
        if ds_name not in results_all:
            continue
        ds_path = BASE_DIR / ds_name
        all_stems = set()
        for split in ["train", "val", "test"]:
            img_dir = ds_path / "images" / split
            if img_dir.exists():
                for f in img_dir.iterdir():
                    if f.suffix.lower() in IMAGE_EXTS:
                        all_stems.add(f.stem)
        dataset_stems[ds_name] = all_stems

    ds_names_list = [d for d in DATASET_DIRS if d in dataset_stems]
    for i in range(len(ds_names_list)):
        for j in range(i + 1, len(ds_names_list)):
            a = ds_names_list[i]
            b = ds_names_list[j]
            overlap = dataset_stems[a] & dataset_stems[b]
            if overlap:
                overlap_pct_a = len(overlap) / len(dataset_stems[a]) * 100
                overlap_pct_b = len(overlap) / len(dataset_stems[b]) * 100
                print(
                    f"  {a} <-> {b}: {len(overlap)} shared images "
                    f"({overlap_pct_a:.1f}% / {overlap_pct_b:.1f}%)"
                )
    print()

    print("=" * 80)
    print(" CLASS DISTRIBUTION COMPARISON (bbox counts) ")
    print("=" * 80)
    print()

    all_class_names = set()
    for ds_name in DATASET_DIRS:
        if ds_name not in results_all:
            continue
        for n in results_all[ds_name]["name_list"]:
            all_class_names.add(n)

    sorted_class_names = sorted(all_class_names)

    header_cols = ["Dataset"] + sorted_class_names + ["TOTAL"]
    col_widths = [55] + [max(10, len(n)) for n in sorted_class_names] + [7]
    header_fmt = "  {:<" + str(col_widths[0]) + "}"
    for w in col_widths[1:]:
        header_fmt += "  {:<" + str(w) + "}"

    print(header_fmt.format(*header_cols))
    print("  " + "-" * (sum(col_widths) + 2 * len(col_widths)))

    for ds_name in DATASET_DIRS:
        if ds_name not in results_all:
            continue
        r = results_all[ds_name]
        name_map = {v: k for k, v in r["names"].items()}
        row = [ds_name]
        total = 0
        for cn in sorted_class_names:
            cls_id = name_map.get(cn, -1)
            count = 0
            for split in ["train", "val", "test"]:
                count += r.get(split, {}).get("bbox_per_class", {}).get(cls_id, 0)
            row.append(str(count))
            total += count
        row.append(str(total))
        print(header_fmt.format(*row))

    print()
    print("=" * 80)
    print(" ANALYSIS COMPLETE ")
    print("=" * 80)

    return results_all


if __name__ == "__main__":
    main()