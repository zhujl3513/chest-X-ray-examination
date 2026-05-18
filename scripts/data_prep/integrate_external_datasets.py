"""DICOM批量转换+外部数据集整合工具

将Z:/datasets下的所有可用检测数据集(RSNA/VinDr/ChestX-ray14)
转换为YOLO格式，合并入训练管线。

支持:
- DICOM → PNG/JPG 转换 (肺部窗宽窗位优化)
- 标注格式统一为YOLO txt
- 数据分布分析+类别映射+去重
"""

import os
import sys
import json
import argparse
import csv
from pathlib import Path
import traceback
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False
    
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


DATASETS_CONFIG = {
    'rsna': {
        'path': r'Z:\datasets\rsna-pneumonia-detection-challenge',
        'type': 'detection',
        'format': 'dicom',
        'classes': {
            'Pneumonia': 0,
        },
        'class_ids': {'Pneumonia': 0},
        'annotations': [
            'stage_2_train_labels.csv',
        ],
    },
    'vindr': {
        'path': r'Z:\datasets\vinbigdata-chest-xray-abnormalities-detection',
        'type': 'detection',
        'format': 'dicom',
        'classes': {
            'Aortic enlargement': 0,
            'Atelectasis': 1,
            'Calcification': 2,
            'Cardiomegaly': 3,
            'Consolidation': 4,
            'ILD': 5,
            'Infiltration': 6,
            'Lung Opacity': 7,
            'Nodule/Mass': 8,
            'Other lesion': 9,
            'Pleural effusion': 10,
            'Pleural thickening': 11,
            'Pneumothorax': 12,
            'Pulmonary fibrosis': 13,
            'No finding': 14,
        },
        'annotations': [
            'train.csv',
        ],
    },
    'chestxray14': {
        'path': r'Z:\datasets\ChestX-ray14',
        'type': 'detection',
        'format': 'png',
        'classes': {
            'Atelectasis': 0,
            'Cardiomegaly': 1,
            'Effusion': 2,
            'Infiltration': 3,
            'Mass': 4,
            'Nodule': 5,
            'Pneumonia': 6,
            'Pneumothorax': 7,
        },
        'annotations': [
            'BBox_List_2017.csv',
        ],
    },
}


CLASS_MAPPING = {
    'Atelectasis': 'Atelectasis',
    'Cardiomegaly': 'Cardiomegaly',
    'Consolidation': 'Consolidation',
    'Effusion': 'Pleural effusion',
    'Infiltration': 'Infiltration',
    'Mass': 'Nodule_Mass',
    'Nodule': 'Nodule_Mass',
    'Nodule/Mass': 'Nodule_Mass',
    'Pneumonia': 'Pneumonia',
    'Pneumothorax': 'Pneumothorax',
    'Pleural effusion': 'Pleural effusion',
    'Pleural thickening': 'Pleural thickening',
    'Other lesion': 'Other lesion',
    'Aortic enlargement': 'Aortic enlargement',
    'Calcification': 'Calcification',
    'ILD': 'ILD',
    'Lung Opacity': 'Lung Opacity',
    'Pulmonary fibrosis': 'Pulmonary fibrosis',
}

TARGET_CLASSES = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Pleural effusion',
    'Infiltration', 'Nodule_Mass', 'Pneumonia', 'Pneumothorax',
    'Pleural thickening', 'Other lesion', 'Aortic enlargement',
    'Calcification', 'ILD', 'Lung Opacity', 'Pulmonary fibrosis',
]

CLASS_ID_MAP = {cls: i for i, cls in enumerate(TARGET_CLASSES)}


class ExternalDatasetIntegrator:
    """外部数据集整合器"""
    
    def __init__(self, output_dir: str, img_size: int = 896):
        self.output_dir = Path(output_dir)
        self.img_size = img_size
        self.stats = {}
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'images').mkdir(exist_ok=True)
        (self.output_dir / 'labels').mkdir(exist_ok=True)
    
    def dicom_to_png(self, dcm_path: str) -> Optional[np.ndarray]:
        """DICOM转PNG (优化的肺部窗宽窗位)"""
        if not HAS_PYDICOM or not HAS_CV2:
            return None
        
        try:
            ds = pydicom.dcmread(dcm_path)
            img = ds.pixel_array.astype(np.float32)
            
            if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
                wc = float(ds.WindowCenter) if not isinstance(ds.WindowCenter, pydicom.multival.MultiValue) else float(ds.WindowCenter[0])
                ww = float(ds.WindowWidth) if not isinstance(ds.WindowWidth, pydicom.multival.MultiValue) else float(ds.WindowWidth[0])
            else:
                wc, ww = -600.0, 1500.0
            
            img_min = wc - ww / 2
            img_max = wc + ww / 2
            img = np.clip(img, img_min, img_max)
            
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img = ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
            else:
                img = np.zeros_like(img, dtype=np.uint8)
            
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            h, w = img.shape[:2]
            
            if h > w:
                new_h = self.img_size
                new_w = int(w * self.img_size / h)
            else:
                new_w = self.img_size
                new_h = int(h * self.img_size / w)
            
            img = cv2.resize(img, (new_w, new_h))
            
            canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            y_offset = (self.img_size - new_h) // 2
            x_offset = (self.img_size - new_w) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img
            
            pad_left = x_offset / self.img_size
            pad_top = y_offset / self.img_size
            scale_x = new_w / self.img_size
            scale_y = new_h / self.img_size
            
            return canvas, (pad_left, pad_top, scale_x, scale_y)
        
        except Exception as e:
            print(f"  [WARN] DICOM conversion failed: {dcm_path} - {e}")
            return None
    
    def bbox_to_yolo(self, bbox: Tuple[float, ...], img_w: int, img_h: int,
                     pad_info: Tuple[float, float, float, float]) -> Optional[Tuple[float, ...]]:
        """将边界框转为YOLO格式 (x_center, y_center, width, height) 归一化"""
        x1, y1, x2, y2 = bbox
        
        pad_left, pad_top, scale_x, scale_y = pad_info
        
        x1_new = x1 * scale_x + pad_left
        y1_new = y1 * scale_y + pad_top
        x2_new = x2 * scale_x + pad_left
        y2_new = y2 * scale_y + pad_top
        
        x_center = (x1_new + x2_new) / 2
        y_center = (y1_new + y2_new) / 2
        width = x2_new - x1_new
        height = y2_new - y1_new
        
        if width <= 0.001 or height <= 0.001:
            return None
        
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = min(1.0, width)
        height = min(1.0, height)
        
        return (x_center, y_center, width, height)
    
    def integrate_rsna(self) -> dict:
        """整合RSNA肺炎检测数据集"""
        cfg = DATASETS_CONFIG['rsna']
        base = Path(cfg['path'])
        stats = {'total_images': 0, 'valid_boxes': 0, 'converted': 0}
        
        print(f"\n[RSNA] Integrating from: {base}")
        
        labels_file = base / 'stage_2_train_labels.csv'
        if not labels_file.exists():
            print(f"  Labels file not found: {labels_file}")
            return stats
        
        boxes_by_image = {}
        with open(labels_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = row['patientId']
                if row['Target'] == '1':
                    x = float(row['x'])
                    y = float(row['y'])
                    w = float(row['width'])
                    h = float(row['height'])
                    x2 = x + w
                    y2 = y + h
                    if img_id not in boxes_by_image:
                        boxes_by_image[img_id] = []
                    boxes_by_image[img_id].append((0, x, y, x2, y2))
        
        train_dir = base / 'stage_2_train_images'
        if not train_dir.exists():
            train_dir = base / 'stage_2_train_images'
        
        print(f"  Found {len(boxes_by_image)} labeled images")
        
        processed = 0
        for img_id, boxes in boxes_by_image.items():
            dcm_path = train_dir / f"{img_id}.dcm"
            if not dcm_path.exists():
                continue
            
            result = self.dicom_to_png(str(dcm_path))
            if result is None:
                continue
            
            canvas, pad_info = result
            
            out_name = f"rsna_{img_id}"
            img_out = str(self.output_dir / 'images' / f"{out_name}.png")
            cv2.imwrite(img_out, canvas)
            
            yolo_boxes = []
            for cls_id, x1, y1, x2, y2 in boxes:
                orig_h, orig_w = canvas.shape[:2]
                yolo_box = self.bbox_to_yolo((x1, y1, x2, y2), orig_w, orig_h, pad_info)
                if yolo_box is not None:
                    mapped_cls = CLASS_ID_MAP.get('Pneumonia', 0)
                    yolo_boxes.append(f"{mapped_cls} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}")
                    stats['valid_boxes'] += 1
            
            label_out = self.output_dir / 'labels' / f"{out_name}.txt"
            with open(label_out, 'w') as f:
                f.write('\n'.join(yolo_boxes))
            
            stats['converted'] += 1
            processed += 1
            
            if processed % 500 == 0:
                print(f"  Progress: {processed}/{len(boxes_by_image)}")
        
        print(f"  RSNA done: {stats['converted']} images, {stats['valid_boxes']} boxes")
        return stats
    
    def integrate_vindr(self) -> dict:
        """整合VinDr胸部异常检测数据集"""
        cfg = DATASETS_CONFIG['vindr']
        base = Path(cfg['path'])
        stats = {'total_images': 0, 'valid_boxes': 0, 'converted': 0}
        
        print(f"\n[VinDr] Integrating from: {base}")
        
        labels_file = base / 'train.csv'
        if not labels_file.exists():
            print(f"  Labels file not found: {labels_file}")
            return stats
        
        boxes_by_image = {}
        with open(labels_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = row['image_id']
                cls_name = row['class_name']
                
                if cls_name == 'No finding':
                    continue
                
                mapped = CLASS_MAPPING.get(cls_name)
                if mapped is None:
                    continue
                
                cls_id = CLASS_ID_MAP.get(mapped)
                if cls_id is None:
                    continue
                
                x_min = float(row['x_min'])
                y_min = float(row['y_min'])
                x_max = float(row['x_max'])
                y_max = float(row['y_max'])
                
                if img_id not in boxes_by_image:
                    boxes_by_image[img_id] = []
                boxes_by_image[img_id].append((cls_id, x_min, y_min, x_max, y_max))
        
        train_dir = base / 'train'
        
        print(f"  Found {len(boxes_by_image)} labeled images")
        
        processed = 0
        for img_id, boxes in boxes_by_image.items():
            dcm_path = train_dir / f"{img_id}.dicom"
            if not dcm_path.exists():
                continue
            
            result = self.dicom_to_png(str(dcm_path))
            if result is None:
                continue
            
            canvas, pad_info = result
            
            out_name = f"vindr_{img_id.replace('.dicom', '')}"
            img_out = str(self.output_dir / 'images' / f"{out_name}.png")
            cv2.imwrite(img_out, canvas)
            
            yolo_boxes = []
            for cls_id, x1, y1, x2, y2 in boxes:
                orig_h, orig_w = canvas.shape[:2]
                yolo_box = self.bbox_to_yolo((x1, y1, x2, y2), orig_w, orig_h, pad_info)
                if yolo_box is not None:
                    yolo_boxes.append(f"{cls_id} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}")
                    stats['valid_boxes'] += 1
            
            label_out = self.output_dir / 'labels' / f"{out_name}.txt"
            with open(label_out, 'w') as f:
                f.write('\n'.join(yolo_boxes))
            
            stats['converted'] += 1
            processed += 1
            
            if processed % 1000 == 0:
                print(f"  Progress: {processed}/{len(boxes_by_image)}")
        
        print(f"  VinDr done: {stats['converted']} images, {stats['valid_boxes']} boxes")
        return stats
    
    def integrate_chestxray14(self) -> dict:
        """整合ChestX-ray14检测标注"""
        cfg = DATASETS_CONFIG['chestxray14']
        base = Path(cfg['path'])
        stats = {'total_images': 0, 'valid_boxes': 0, 'converted': 0}
        
        print(f"\n[ChestX-ray14] Integrating from: {base}")
        
        bbox_file = base / 'BBox_List_2017.csv'
        if not bbox_file.exists():
            print(f"  BBox file not found: {bbox_file}")
            return stats
        
        boxes_by_image = {}
        with open(bbox_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_name = row['Image Index']
                cls_name = row['Finding Label']
                
                mapped = CLASS_MAPPING.get(cls_name)
                if mapped is None:
                    continue
                
                cls_id = CLASS_ID_MAP.get(mapped)
                if cls_id is None:
                    continue
                
                x = float(row['Bbox [x'])
                y = float(row['y'])
                w = float(row['w'])
                h = float(row['h]'])
                x2 = x + w
                y2 = y + h
                
                if img_name not in boxes_by_image:
                    boxes_by_image[img_name] = []
                boxes_by_image[img_name].append((cls_id, x, y, x2, y2))
        
        img_dir = base / 'data' / 'images'
        
        print(f"  Found {len(boxes_by_image)} labeled images")
        
        processed = 0
        for img_name, boxes in boxes_by_image.items():
            img_paths = list(img_dir.glob(f"**/{img_name}"))
            if not img_paths:
                subdirs = [f'{i:03d}' for i in range(1, 13)]
                for sd in subdirs:
                    p = img_dir / sd / 'images' / img_name
                    if p.exists():
                        img_paths = [p]
                        break
            
            if not img_paths:
                continue
            
            img = cv2.imread(str(img_paths[0]))
            if img is None:
                continue
            
            orig_h, orig_w = img.shape[:2]
            
            if orig_h > orig_w:
                new_h = self.img_size
                new_w = int(orig_w * self.img_size / orig_h)
            else:
                new_w = self.img_size
                new_h = int(orig_h * self.img_size / orig_w)
            
            img_resized = cv2.resize(img, (new_w, new_h))
            canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            y_offset = (self.img_size - new_h) // 2
            x_offset = (self.img_size - new_w) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img_resized
            
            pad_left = x_offset / self.img_size
            pad_top = y_offset / self.img_size
            scale_x = new_w / self.img_size
            scale_y = new_h / self.img_size
            pad_info = (pad_left, pad_top, scale_x, scale_y)
            
            out_name = f"cxr14_{Path(img_name).stem}"
            img_out = str(self.output_dir / 'images' / f"{out_name}.png")
            cv2.imwrite(img_out, canvas)
            
            yolo_boxes = []
            for cls_id, x1, y1, x2, y2 in boxes:
                yolo_box = self.bbox_to_yolo((x1, y1, x2, y2), orig_w, orig_h, pad_info)
                if yolo_box is not None:
                    yolo_boxes.append(f"{cls_id} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}")
                    stats['valid_boxes'] += 1
            
            label_out = self.output_dir / 'labels' / f"{out_name}.txt"
            with open(label_out, 'w') as f:
                f.write('\n'.join(yolo_boxes))
            
            stats['converted'] += 1
            processed += 1
            
            if processed % 1000 == 0:
                print(f"  Progress: {processed}/{len(boxes_by_image)}")
        
        print(f"  ChestX-ray14 done: {stats['converted']} images, {stats['valid_boxes']} boxes")
        return stats
    
    def generate_data_yaml(self):
        """生成YOLO数据配置文件"""
        data_yaml = {
            'path': str(self.output_dir),
            'train': str(self.output_dir / 'images'),
            'val': str(self.output_dir / 'images'),
            'test': str(self.output_dir / 'images'),
            'nc': len(TARGET_CLASSES),
            'names': TARGET_CLASSES,
        }
        
        yaml_path = self.output_dir / 'data_external_combined.yaml'
        import yaml
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False)
        
        print(f"\nData YAML written to: {yaml_path}")
        return str(yaml_path)
    
    def run_all(self):
        """运行全部整合"""
        print("=" * 60)
        print("External Dataset Integration Tool")
        print(f"Output: {self.output_dir}")
        print(f"Target classes: {len(TARGET_CLASSES)}")
        print("=" * 60)
        
        check_status = {
            'pydicom': HAS_PYDICOM,
            'opencv': HAS_CV2,
        }
        print(f"Dependencies: {check_status}")
        
        all_stats = {}
        
        try:
            all_stats['rsna'] = self.integrate_rsna()
        except Exception as e:
            print(f"RSNA integration failed: {e}")
            traceback.print_exc()
        
        try:
            all_stats['vindr'] = self.integrate_vindr()
        except Exception as e:
            print(f"VinDr integration failed: {e}")
            traceback.print_exc()
        
        try:
            all_stats['chestxray14'] = self.integrate_chestxray14()
        except Exception as e:
            print(f"ChestX-ray14 integration failed: {e}")
            traceback.print_exc()
        
        yaml_path = self.generate_data_yaml()
        
        print("\n" + "=" * 60)
        print("INTEGRATION SUMMARY")
        for ds, stats in all_stats.items():
            print(f"  {ds:15s}: {stats['converted']} images, {stats['valid_boxes']} boxes")
        
        total_img = sum(s['converted'] for s in all_stats.values())
        total_box = sum(s['valid_boxes'] for s in all_stats.values())
        print(f"  {'TOTAL':15s}: {total_img} images, {total_box} boxes")
        print("=" * 60)
        
        return all_stats, yaml_path


def main():
    parser = argparse.ArgumentParser(description='External Dataset Integration')
    parser.add_argument('--output-dir', type=str,
                        default=r'E:\biyesheji\datasets\yolo_external_combined',
                        help='Output directory')
    parser.add_argument('--img-size', type=int, default=896)
    
    args = parser.parse_args()
    
    integrator = ExternalDatasetIntegrator(args.output_dir, args.img_size)
    integrator.run_all()


if __name__ == '__main__':
    main()