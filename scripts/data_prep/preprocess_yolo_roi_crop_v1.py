from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None
try:
    from PIL import Image, ImageFilter  # type: ignore
except Exception:
    Image = None
    ImageFilter = None


@dataclass
class CropStats:
    total_images: int = 0
    used_mask_roi: int = 0
    used_auto_roi: int = 0
    total_boxes_in: int = 0
    total_boxes_out: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="预裁剪 YOLO 检测数据集图像，并同步更新标签到新坐标系。"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"E:\biyesheji\datasets\yolo_detection_dataset_v1"),
        help="原始数据集根目录，包含 images/ 与 labels/。",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="要处理的数据划分，例如 train val。",
    )
    parser.add_argument(
        "--out-images-dirname",
        type=str,
        default="images_cropped",
        help="输出图像目录名（位于 dataset-root 下）。",
    )
    parser.add_argument(
        "--out-labels-dirname",
        type=str,
        default="labels_cropped",
        help="输出标签目录名（位于 dataset-root 下）。",
    )
    parser.add_argument(
        "--roi-mask-dirs",
        nargs="*",
        default=[],
        help="可选：ROI 掩码目录列表，支持 .npy/.png/.jpg，按文件 stem 匹配。",
    )
    parser.add_argument("--margin", type=float, default=0.08, help="ROI 外扩比例。")
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.35,
        help="最小裁剪面积占原图面积比例，过小会自动扩展。",
    )
    parser.add_argument(
        "--min-box-size-px",
        type=float,
        default=2.0,
        help="裁剪后目标框最小边长（像素）。小于该值的框会被丢弃。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已存在的输出文件。",
    )
    parser.add_argument(
        "--max-images-per-split",
        type=int,
        default=0,
        help="调试用：每个 split 最多处理多少张。0 表示全部。",
    )
    return parser.parse_args()


def resolve_mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    if mask.ndim == 3:
        mask = np.max(mask, axis=2)
    if mask.ndim != 2:
        return None
    positive = np.argwhere(mask > 0)
    if positive.size == 0:
        return None
    y_min, x_min = positive.min(axis=0)
    y_max, x_max = positive.max(axis=0)
    return int(x_min), int(y_min), int(x_max + 1), int(y_max + 1)


def find_mask_bbox(mask_dirs: Iterable[Path], stem: str) -> tuple[int, int, int, int] | None:
    exts = (".npy", ".png", ".jpg", ".jpeg")
    for mask_dir in mask_dirs:
        for ext in exts:
            candidate = mask_dir / f"{stem}{ext}"
            if not candidate.exists():
                continue
            if ext == ".npy":
                mask = np.load(candidate, allow_pickle=False)
            else:
                if cv2 is not None:
                    mask = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
                    if mask is None:
                        continue
                else:
                    try:
                        mask = np.array(Image.open(candidate).convert("L"))
                    except Exception:
                        continue
            bbox = resolve_mask_bbox(mask)
            if bbox is not None:
                return bbox
    return None


def auto_roi_bbox(image: np.ndarray, margin: float, min_area_ratio: float) -> tuple[int, int, int, int]:
    h, w = image.shape[:2]
    if cv2 is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)
        if coords is None or len(coords) == 0:
            return 0, 0, w, h
        x, y, bw, bh = cv2.boundingRect(coords)
    else:
        if Image is None or ImageFilter is None:
            return 0, 0, w, h
        gray = (
            (0.299 * image[..., 2] + 0.587 * image[..., 1] + 0.114 * image[..., 0]).astype(np.uint8)
            if image.ndim == 3
            else image.astype(np.uint8)
        )
        blurred = np.array(Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius=2.0)))
        threshold = float(np.mean(blurred))
        binary = blurred > threshold
        positive = np.argwhere(binary)
        if positive.size == 0:
            return 0, 0, w, h
        y_min, x_min = positive.min(axis=0)
        y_max, x_max = positive.max(axis=0)
        x, y = int(x_min), int(y_min)
        bw, bh = int(x_max - x_min + 1), int(y_max - y_min + 1)

    if bw <= 0 or bh <= 0:
        return 0, 0, w, h
    x1, y1, x2, y2 = int(x), int(y), int(x + bw), int(y + bh)
    margin_x = int((x2 - x1) * margin)
    margin_y = int((y2 - y1) * margin)
    x1 = max(0, x1 - margin_x)
    y1 = max(0, y1 - margin_y)
    x2 = min(w, x2 + margin_x)
    y2 = min(h, y2 + margin_y)

    area = max(1, (x2 - x1) * (y2 - y1))
    if area < h * w * min_area_ratio:
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        target_w = max(int(w * (min_area_ratio**0.5)), x2 - x1)
        target_h = max(int(h * (min_area_ratio**0.5)), y2 - y1)
        x1 = max(0, center_x - target_w // 2)
        y1 = max(0, center_y - target_h // 2)
        x2 = min(w, x1 + target_w)
        y2 = min(h, y1 + target_h)
    return x1, y1, x2, y2


def expand_and_clip_bbox(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    margin: float,
    min_area_ratio: float,
) -> tuple[int, int, int, int]:
    h, w = image_shape
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))

    margin_x = int((x2 - x1) * margin)
    margin_y = int((y2 - y1) * margin)
    x1 = max(0, x1 - margin_x)
    y1 = max(0, y1 - margin_y)
    x2 = min(w, x2 + margin_x)
    y2 = min(h, y2 + margin_y)

    area = max(1, (x2 - x1) * (y2 - y1))
    if area < h * w * min_area_ratio:
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        target_w = max(int(w * (min_area_ratio**0.5)), x2 - x1)
        target_h = max(int(h * (min_area_ratio**0.5)), y2 - y1)
        x1 = max(0, center_x - target_w // 2)
        y1 = max(0, center_y - target_h // 2)
        x2 = min(w, x1 + target_w)
        y2 = min(h, y1 + target_h)
    return x1, y1, x2, y2


def read_yolo_labels(label_path: Path) -> list[tuple[str, float, float, float, float]]:
    if not label_path.exists():
        return []
    records: list[tuple[str, float, float, float, float]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = parts[0]
        cx, cy, bw, bh = map(float, parts[1:5])
        records.append((cls, cx, cy, bw, bh))
    return records


def transform_labels(
    labels: list[tuple[str, float, float, float, float]],
    image_w: int,
    image_h: int,
    crop: tuple[int, int, int, int],
    min_box_size_px: float,
) -> list[tuple[str, float, float, float, float]]:
    x1, y1, x2, y2 = crop
    crop_w = float(max(1, x2 - x1))
    crop_h = float(max(1, y2 - y1))
    out: list[tuple[str, float, float, float, float]] = []
    for cls, cx, cy, bw, bh in labels:
        abs_cx = cx * image_w
        abs_cy = cy * image_h
        abs_w = bw * image_w
        abs_h = bh * image_h

        bx1 = abs_cx - abs_w * 0.5
        by1 = abs_cy - abs_h * 0.5
        bx2 = abs_cx + abs_w * 0.5
        by2 = abs_cy + abs_h * 0.5

        ix1 = max(bx1, x1)
        iy1 = max(by1, y1)
        ix2 = min(bx2, x2)
        iy2 = min(by2, y2)
        iw = ix2 - ix1
        ih = iy2 - iy1
        if iw <= 1e-6 or ih <= 1e-6:
            continue
        if iw < min_box_size_px or ih < min_box_size_px:
            continue

        ncx = ((ix1 + ix2) * 0.5 - x1) / crop_w
        ncy = ((iy1 + iy2) * 0.5 - y1) / crop_h
        nbw = iw / crop_w
        nbh = ih / crop_h

        ncx = min(1.0, max(0.0, ncx))
        ncy = min(1.0, max(0.0, ncy))
        nbw = min(1.0, max(0.0, nbw))
        nbh = min(1.0, max(0.0, nbh))
        out.append((cls, ncx, ncy, nbw, nbh))
    return out


def write_yolo_labels(label_path: Path, labels: list[tuple[str, float, float, float, float]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls, cx, cy, bw, bh in labels]
    label_path.write_text("\n".join(lines), encoding="utf-8")


def process_split(
    dataset_root: Path,
    split: str,
    out_images_dirname: str,
    out_labels_dirname: str,
    mask_dirs: list[Path],
    margin: float,
    min_area_ratio: float,
    min_box_size_px: float,
    overwrite: bool,
    max_images: int,
) -> CropStats:
    stats = CropStats()
    src_img_dir = dataset_root / "images" / split
    src_lbl_dir = dataset_root / "labels" / split
    dst_img_dir = dataset_root / out_images_dirname / split
    dst_lbl_dir = dataset_root / out_labels_dirname / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(src_img_dir.glob("*.jpg"))
    if max_images > 0:
        image_paths = image_paths[:max_images]

    for idx, image_path in enumerate(image_paths, start=1):
        if cv2 is not None:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"[WARN] 读取失败，跳过: {image_path}")
                continue
        else:
            if Image is None:
                raise RuntimeError("当前环境既没有 cv2 也没有 PIL，无法读取图像。请安装 opencv-python 或 Pillow。")
            try:
                rgb = np.array(Image.open(image_path).convert("RGB"))
                image = rgb[:, :, ::-1].copy()
            except Exception:
                print(f"[WARN] 读取失败，跳过: {image_path}")
                continue
        h, w = image.shape[:2]
        stem = image_path.stem
        label_path = src_lbl_dir / f"{stem}.txt"
        labels = read_yolo_labels(label_path)

        mask_bbox = find_mask_bbox(mask_dirs, stem) if mask_dirs else None
        if mask_bbox is not None:
            crop = expand_and_clip_bbox(mask_bbox, (h, w), margin, min_area_ratio)
            stats.used_mask_roi += 1
        else:
            crop = auto_roi_bbox(image, margin, min_area_ratio)
            stats.used_auto_roi += 1

        x1, y1, x2, y2 = crop
        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            cropped = image
            crop = (0, 0, w, h)

        new_labels = transform_labels(labels, w, h, crop, min_box_size_px)

        out_image_path = dst_img_dir / image_path.name
        out_label_path = dst_lbl_dir / f"{stem}.txt"
        if out_image_path.exists() and not overwrite:
            print(f"[WARN] 已存在且未启用 --overwrite，跳过: {out_image_path}")
            continue

        if cv2 is not None:
            cv2.imwrite(str(out_image_path), cropped)
        else:
            if Image is None:
                raise RuntimeError("当前环境既没有 cv2 也没有 PIL，无法写入图像。请安装 opencv-python 或 Pillow。")
            rgb = cropped[:, :, ::-1]
            Image.fromarray(rgb).save(out_image_path, format="JPEG", quality=95)
        write_yolo_labels(out_label_path, new_labels)

        stats.total_images += 1
        stats.total_boxes_in += len(labels)
        stats.total_boxes_out += len(new_labels)

        if idx % 500 == 0:
            print(
                f"[{split}] 已处理 {idx}/{len(image_paths)} | "
                f"框: {stats.total_boxes_in}->{stats.total_boxes_out}"
            )
    return stats


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    mask_dirs = [Path(p).resolve() for p in args.roi_mask_dirs]

    print("=== ROI 预裁剪开始 ===")
    print(f"dataset_root: {dataset_root}")
    print(f"splits: {args.splits}")
    if mask_dirs:
        print(f"roi_mask_dirs: {[str(p) for p in mask_dirs]}")
    else:
        print("roi_mask_dirs: [] (使用自动 ROI)")

    all_stats: dict[str, CropStats] = {}
    for split in args.splits:
        stats = process_split(
            dataset_root=dataset_root,
            split=split,
            out_images_dirname=args.out_images_dirname,
            out_labels_dirname=args.out_labels_dirname,
            mask_dirs=mask_dirs,
            margin=args.margin,
            min_area_ratio=args.min_area_ratio,
            min_box_size_px=args.min_box_size_px,
            overwrite=args.overwrite,
            max_images=args.max_images_per_split,
        )
        all_stats[split] = stats

    print("=== ROI 预裁剪完成 ===")
    for split, s in all_stats.items():
        print(
            f"[{split}] images={s.total_images}, "
            f"mask_roi={s.used_mask_roi}, auto_roi={s.used_auto_roi}, "
            f"boxes={s.total_boxes_in}->{s.total_boxes_out}"
        )


if __name__ == "__main__":
    main()
