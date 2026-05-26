"""将多类别标签合并为 anomaly/normal 二分类检测数据集.

输入:
  - yolo_combined_dataset_v1 (14类检测数据, 所有标注→anomaly)
  - text_classification_yolo 中各二分类数据集 (normal类→normal标签)
  - Z:\datasets 中 vinbigdata/rsna 等 (有标注的→anomaly)

输出: yolo_anomaly_dataset_v1
  - 1个类别: anomaly (id=0)
  - normal图像无标注(空txt)
"""
import os, sys, shutil, json, random
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(r"E:\biyesheji")
OUTPUT = PROJECT_ROOT / "datasets/yolo_anomaly_dataset_v1"

COMBINED_14CLASS = Path(r"C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1")
TEXT_CLS_DIR = PROJECT_ROOT / "datasets/text_classification_yolo"
Z_DATASETS = Path(r"Z:\datasets")
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

RANDOM_SEED = 42

NORMAL_KEYWORDS = ["normal", "Normal", "No Finding", "no_finding",
                   "健康", "正常", "未见异常", "阴性"]

def scan_classification_normals():
    """扫描text_classification_yolo中标记为normal的图像"""
    normal_images = set()
    for dataset_dir in [d for d in TEXT_CLS_DIR.iterdir() if d.is_dir()]:
        manifest = dataset_dir / "manifest_all.csv"
        if not manifest.exists():
            continue
        print(f"  扫描: {dataset_dir.name}...")
        with open(manifest, "r", encoding="utf-8") as f:
            header = f.readline().strip()
            cols = header.split(",")
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 2:
                    continue
                img_path = parts[0]
                label_str = parts[1] if len(parts) > 1 else ""
                is_normal = any(kw in label_str or kw == label_str for kw in NORMAL_KEYWORDS)
                if is_normal and img_path:
                    full_path = dataset_dir / img_path
                    if full_path.exists():
                        normal_images.add(str(full_path))
    return list(normal_images)


def scan_z_datasets():
    """扫描Z:\datasets中有标注的数据"""
    anomaly_samples = []
    for ds_name in ["vinbigdata-chest-xray-abnormalities-detection",
                     "rsna-pneumonia-detection-challenge",
                     "ChestX-ray14"]:
        ds_dir = Z_DATASETS / ds_name
        if not ds_dir.exists():
            continue
        print(f"  扫描Z盘: {ds_name}...")
        images_dir = ds_dir / "images" if (ds_dir / "images").exists() else ds_dir
        jpgs = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        for jpg in jpgs[:5000]:
            anomaly_samples.append(str(jpg))
    return anomaly_samples


def convert_14class_to_anomaly():
    """将14类标签全部转为anomaly(id=0)"""
    splits = {}
    for split_name in ["train", "val", "test"]:
        labels_dir = COMBINED_14CLASS / "labels" / split_name
        images_dir = COMBINED_14CLASS / "images" / split_name
        if not labels_dir.exists():
            continue
        samples = []
        txt_files = list(labels_dir.glob("*.txt"))
        for txt_f in tqdm(txt_files, desc=f"转换14类→anomaly [{split_name}]"):
            stem = txt_f.stem
            img_f = None
            for ext in [".jpg", ".png", ".jpeg"]:
                candidate = images_dir / f"{stem}{ext}"
                if candidate.exists():
                    img_f = str(candidate)
                    break
            if img_f is None:
                continue
            new_lines = []
            with open(txt_f, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        parts[0] = "0"
                        new_lines.append(" ".join(parts))
            if new_lines:
                samples.append((img_f, "\n".join(new_lines)))
        splits[split_name] = samples
        print(f"  {split_name}: {len(samples)} 样本(有标注)")
    return splits


def build_dataset():
    random.seed(RANDOM_SEED)
    print("=" * 60)
    print("构建 anomaly/normal 检测数据集")
    print("=" * 60)

    if OUTPUT.exists():
        print(f"输出目录已存在: {OUTPUT}")
        ans = input("覆盖? (y/n): ")
        if ans.lower() != 'y':
            return
        shutil.rmtree(OUTPUT)

    for d in [OUTPUT / "images/train", OUTPUT / "images/val", OUTPUT / "images/test",
              OUTPUT / "labels/train", OUTPUT / "labels/val", OUTPUT / "labels/test"]:
        d.mkdir(parents=True, exist_ok=True)

    print("\n[1/3] 转换14类检测数据 → anomaly...")
    splits_14class = convert_14class_to_anomaly()
    anomaly_train = splits_14class.get("train", [])
    anomaly_val = splits_14class.get("val", [])
    anomaly_test = splits_14class.get("test", [])

    print("\n[2/3] 收集normal图像...")
    normal_images = scan_classification_normals()
    print(f"  normal图像: {len(normal_images)} 张")
    random.shuffle(normal_images)

    normal_train_n = int(len(normal_images) * TRAIN_RATIO)
    normal_val_n = int(len(normal_images) * VAL_RATIO)
    normal_train = normal_images[:normal_train_n]
    normal_val = normal_images[normal_train_n:normal_train_n + normal_val_n]
    normal_test = normal_images[normal_train_n + normal_val_n:]

    print(f"  normal train/val/test: {len(normal_train)}/{len(normal_val)}/{len(normal_test)}")

    print("\n[3/3] 写入数据集...")
    def copy_samples(samples, split_name):
        img_dst = OUTPUT / "images" / split_name
        lbl_dst = OUTPUT / "labels" / split_name
        count = 0
        for src_img, label_text in tqdm(samples, desc=f"写入{split_name}"):
            src = Path(src_img)
            dst_img = img_dst / src.name
            if not dst_img.exists():
                shutil.copy2(src, dst_img)
            lbl_file = lbl_dst / f"{src.stem}.txt"
            with open(lbl_file, "w") as f:
                f.write(label_text)
            count += 1
        return count

    def copy_normals(normal_list, split_name):
        img_dst = OUTPUT / "images" / split_name
        lbl_dst = OUTPUT / "labels" / split_name
        count = 0
        for src_img in tqdm(normal_list, desc=f"写入{split_name}(normal)"):
            src = Path(src_img)
            dst_img = img_dst / src.name
            if not dst_img.exists():
                shutil.copy2(src, dst_img)
            lbl_file = lbl_dst / f"{src.stem}.txt"
            lbl_file.touch()
            count += 1
        return count

    t_anom = copy_samples(anomaly_train, "train")
    t_norm = copy_normals(normal_train, "train")
    v_anom = copy_samples(anomaly_val, "val")
    v_norm = copy_normals(normal_val, "val")
    te_anom = copy_samples(anomaly_test, "test")
    te_norm = copy_normals(normal_test, "test")

    data_yaml = {
        "path": str(OUTPUT),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["anomaly"]
    }
    with open(OUTPUT / "data.yaml", "w") as f:
        import yaml
        yaml.dump(data_yaml, f, allow_unicode=True, default_flow_style=False)

    print("\n" + "=" * 60)
    print(f"数据集构建完成: {OUTPUT}")
    print(f"  train: {t_anom} anomaly + {t_norm} normal")
    print(f"  val:   {v_anom} anomaly + {v_norm} normal")
    print(f"  test:  {te_anom} anomaly + {te_norm} normal")
    print(f"  类别: 1 (anomaly)")
    print("=" * 60)


if __name__ == "__main__":
    build_dataset()
