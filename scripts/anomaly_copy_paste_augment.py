"""Copy-Paste病灶合成增强: 从已有标注中抠出病灶贴到正常组织上.

产生无限多样的"前所未见"异常组合, 打破模型对病灶背景的依赖.
"""
import os, sys, random, cv2, numpy as np
from pathlib import Path
from tqdm import tqdm


def load_bboxes(label_path):
    """从YOLO格式标签读取所有bbox."""
    bboxes = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                bboxes.append({"cls": cls_id, "x": x, "y": y, "w": w, "h": h})
    return bboxes


def extract_lesion(img, bbox_norm, margin=0.05):
    """从图像中抠出病灶区域(归一化坐标)."""
    h, w = img.shape[:2]
    x, y, bw, bh = bbox_norm["x"], bbox_norm["y"], bbox_norm["w"], bbox_norm["h"]
    x1 = int(max(0, (x - bw/2 - margin)) * w)
    y1 = int(max(0, (y - bh/2 - margin)) * h)
    x2 = int(min(1, (x + bw/2 + margin)) * w)
    y2 = int(min(1, (y + bh/2 + margin)) * h)
    if x2 <= x1 or y2 <= y1:
        return None, None
    lesion = img[y1:y2, x1:x2].copy()
    mask = np.ones((lesion.shape[0], lesion.shape[1]), dtype=np.float32) * 0.85
    center_x = (x1 + x2) / 2 / w
    center_y = (y1 + y2) / 2 / h
    return lesion, mask, center_x, center_y, x2-x1, y2-y1


def random_augment_lesion(lesion):
    """对病灶小图做随机形变增强."""
    h, w = lesion.shape[:2]
    # 随机旋转
    if random.random() < 0.6:
        angle = random.uniform(-30, 30)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        lesion = cv2.warpAffine(lesion, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    # 随机缩放
    if random.random() < 0.7:
        scale = random.uniform(0.75, 1.35)
        new_w, new_h = int(w * scale), int(h * scale)
        lesion = cv2.resize(lesion, (max(1, new_w), max(1, new_h)))
    # 随机亮度/对比度
    if random.random() < 0.5:
        alpha = random.uniform(0.7, 1.3)
        beta = random.randint(-20, 20)
        lesion = cv2.convertScaleAbs(lesion, alpha=alpha, beta=beta)
    # 随机透明度
    alpha = random.uniform(0.6, 0.95)
    return lesion, alpha


def paste_lesion(bg_img, lesion, alpha, center_x, center_y):
    """将病灶贴到背景图像上."""
    bh, bw = bg_img.shape[:2]
    lh, lw = lesion.shape[:2]
    cx = int(center_x * bw)
    cy = int(center_y * bh)
    x1 = max(0, cx - lw // 2)
    y1 = max(0, cy - lh // 2)
    x2 = min(bw, x1 + lw)
    y2 = min(bh, y1 + lh)
    lx1 = max(0, -(cx - lw // 2))
    ly1 = max(0, -(cy - lh // 2))
    lx2 = lx1 + (x2 - x1)
    ly2 = ly1 + (y2 - y1)
    if lx2 <= lx1 or ly2 <= ly1 or x2 <= x1 or y2 <= y1:
        return None
    roi = bg_img[y1:y2, x1:x2].astype(np.float32)
    patch = lesion[ly1:ly2, lx1:lx2].astype(np.float32)
    blended = roi * (1 - alpha) + patch * alpha
    bg_img[y1:y2, x1:x2] = blended.astype(np.uint8)
    return (x1 / bw, y1 / bh, (x2 - x1) / bw, (y2 - y1) / bh)


def generate_copy_paste_samples(images_dir, labels_dir, normal_dir, output_dir, n_per_normal=3):
    """为每张normal图像随机贴1-3个病灶.
    
    Args:
        images_dir: 有标注的图像目录
        labels_dir: YOLO格式标签目录  
        normal_dir: 正常图像目录
        output_dir: 输出目录
        n_per_normal: 每张normal最多贴几个病灶
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    normal_dir = Path(normal_dir)
    output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(exist_ok=True)
    (output_dir / "labels").mkdir(exist_ok=True)
    
    # 收集所有病灶
    print("收集病灶库...")
    lesion_bank = []
    for lbl_f in tqdm(list(labels_dir.glob("*.txt"))):
        stem = lbl_f.stem
        img_f = None
        for ext in [".jpg", ".png", ".jpeg"]:
            if (images_dir / f"{stem}{ext}").exists():
                img_f = str(images_dir / f"{stem}{ext}")
                break
        if img_f is None:
            continue
        img = cv2.imread(img_f)
        if img is None:
            continue
        bboxes = load_bboxes(lbl_f)
        for bb in bboxes:
            result = extract_lesion(img, bb)
            if result is None or result[0] is None:
                continue
            lesion, mask, cx, cy, pw, ph = result
            if lesion.shape[0] < 5 or lesion.shape[1] < 5:
                continue
            lesion_bank.append({"lesion": lesion, "mask": mask})
    
    print(f"病灶库: {len(lesion_bank)} 个病灶")
    
    if not lesion_bank:
        print("ERROR: 没找到病灶!")
        return
    
    # 贴到normal图像上
    normal_images = list(normal_dir.glob("*.jpg")) + list(normal_dir.glob("*.png"))
    print(f"处理 {len(normal_images)} 张normal图像...")
    
    generated = 0
    for img_f in tqdm(normal_images):
        bg = cv2.imread(str(img_f))
        if bg is None:
            continue
        
        n_lesions = random.randint(1, n_per_normal)
        new_labels = []
        
        for _ in range(n_lesions):
            lesion_data = random.choice(lesion_bank)
            lesion = lesion_data["lesion"].copy()
            lesion, alpha = random_augment_lesion(lesion)
            
            # 随机位置(优先上肺)
            if random.random() < 0.4:
                cy = random.uniform(0.1, 0.45)
            else:
                cy = random.uniform(0.1, 0.85)
            cx = random.uniform(0.15, 0.85)
            
            bbox = paste_lesion(bg, lesion, alpha, cx, cy)
            if bbox is not None:
                xc, yc, bw, bh = bbox
                xc += bw / 2  # 转换为YOLO中心格式
                yc += bh / 2
                new_labels.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        
        if new_labels:
            out_name = f"synth_{img_f.stem}"
            cv2.imwrite(str(output_dir / "images" / f"{out_name}.jpg"), bg)
            with open(output_dir / "labels" / f"{out_name}.txt", "w") as f:
                f.write("\n".join(new_labels))
            generated += 1
    
    print(f"生成: {generated} 张合成图像")


if __name__ == "__main__":
    COMBINED = Path(r"C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1")
    NORMAL_DIR = Path(r"E:\biyesheji\datasets\yolo_anomaly_dataset_v1\images\train")
    OUTPUT = Path(r"E:\biyesheji\datasets\yolo_anomaly_synthetic")

    if len(sys.argv) >= 4:
        generate_copy_paste_samples(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print("用法: python anomaly_copy_paste.py <images_dir> <labels_dir> <normal_dir> <output_dir>")
        print(f"示例数据路径已配置好, 运行: python {__file__} 自动使用默认路径")
