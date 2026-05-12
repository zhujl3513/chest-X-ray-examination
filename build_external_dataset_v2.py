r"""外部数据集批量整合v2 — 统一输出到C:\Users\46523\Desktop\datasets

整合策略:
  RSNA: 肺炎→Lung Opacity(7), 仅阳性样本(9555张DICOM)
  VinDr: 14类直接映射, 跳过"No finding"(15000张DICOM)
  ChestX-ray14: 8类映射→14类, 880张PNG直接复用

输出结构:
  C:\Users\46523\Desktop\datasets\yolo_external_dataset_v1/
    images/   (外部训练图)
    labels/   (YOLO txt标注)
    data.yaml (14类配置)
"""

import os
import sys
import csv
import time
import argparse
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

os.environ.setdefault('ULTRALYTICS_NPY_CACHE_DIR', '')
os.environ.setdefault('ULTRALYTICS_DISABLE_NPY_CACHE', '1')

CACHE_DIR = Path(r'C:\Users\46523\Desktop\datasets\yolo_external_dataset_v1\_conversion_cache')

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False
    print("[FATAL] pydicom not installed. Run: pip install pydicom")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("[FATAL] opencv not installed. Run: pip install opencv-python")

TARGET_CLASSES = [
    'Aortic enlargement',
    'Atelectasis',
    'Calcification',
    'Cardiomegaly',
    'Consolidation',
    'ILD',
    'Infiltration',
    'Lung Opacity',
    'Nodule/Mass',
    'Other lesion',
    'Pleural effusion',
    'Pleural thickening',
    'Pneumothorax',
    'Pulmonary fibrosis',
]

CLASS_ID_MAP = {cls: i for i, cls in enumerate(TARGET_CLASSES)}

VINDR_MAPPING = {
    'Aortic enlargement': 'Aortic enlargement',
    'Atelectasis': 'Atelectasis',
    'Calcification': 'Calcification',
    'Cardiomegaly': 'Cardiomegaly',
    'Consolidation': 'Consolidation',
    'ILD': 'ILD',
    'Infiltration': 'Infiltration',
    'Lung Opacity': 'Lung Opacity',
    'Nodule/Mass': 'Nodule/Mass',
    'Other lesion': 'Other lesion',
    'Pleural effusion': 'Pleural effusion',
    'Pleural thickening': 'Pleural thickening',
    'Pneumothorax': 'Pneumothorax',
    'Pulmonary fibrosis': 'Pulmonary fibrosis',
    'No finding': None,
}

CXR14_MAPPING = {
    'Atelectasis': 'Atelectasis',
    'Cardiomegaly': 'Cardiomegaly',
    'Effusion': 'Pleural effusion',
    'Infiltrate': 'Infiltration',
    'Mass': 'Nodule/Mass',
    'Nodule': 'Nodule/Mass',
    'Pneumonia': 'Lung Opacity',
    'Pneumothorax': 'Pneumothorax',
}

RSNA_CLASS = 'Lung Opacity'


class ExternalDatasetBuilder:
    """外部数据集构建器 v2"""

    def __init__(self, output_dir: str, img_size: int = 896):
        self.output = Path(output_dir)
        self.img_size = img_size

        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / 'images').mkdir(exist_ok=True)
        (self.output / 'labels').mkdir(exist_ok=True)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._cache = {}
        self.stats = {}

    def _dcm_read_cached(self, dcm_path):
        rel = str(Path(dcm_path).relative_to(r'Z:\datasets'))
        cache_file = CACHE_DIR / rel.replace('\\', '_') / 'meta.txt'
        if cache_file.exists():
            return eval(cache_file.read_text())
        
        ds = pydicom.dcmread(dcm_path)
        wc = float(getattr(ds, 'WindowCenter', -600))
        ww = float(getattr(ds, 'WindowWidth', 1500))
        if hasattr(wc, '__iter__'):
            wc = float(wc[0]) if hasattr(wc, '__getitem__') else -600
        if hasattr(ww, '__iter__'):
            ww = float(ww[0]) if hasattr(ww, '__getitem__') else 1500
        rows = int(ds.Rows)
        cols = int(ds.Columns)
        
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(repr((wc, ww, rows, cols)))
        return wc, ww, rows, cols

    def convert_dicom(self, dcm_path: str, out_name: str,
                       wc: Optional[float] = None,
                       ww: Optional[float] = None) -> Optional[Tuple[str, Tuple]]:
        """DICOM→PNG，返回 (输出路径, pad_info)"""
        
        png_path = self.output / 'images' / f'{out_name}.png'
        if png_path.exists():
            return str(png_path), (0.0, 0.0, 1.0, 1.0)
        
        try:
            ds = pydicom.dcmread(dcm_path)
            img = ds.pixel_array.astype(np.float32)
            
            if wc is None or ww is None:
                if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
                    _wc = ds.WindowCenter
                    _ww = ds.WindowWidth
                    wc = float(_wc[0] if hasattr(_wc, '__getitem__') else _wc)
                    ww = float(_ww[0] if hasattr(_ww, '__getitem__') else _ww)
                else:
                    wc, ww = -600.0, 1500.0
            
            lo = wc - ww / 2
            hi = wc + ww / 2
            img = np.clip(img, lo, hi)
            
            mn, mx = img.min(), img.max()
            if mx > mn:
                img = ((img - mn) / (mx - mn) * 255.0).astype(np.uint8)
            else:
                img = np.zeros_like(img, dtype=np.uint8)
            
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            h, w = img.shape[:2]
            if h > w:
                nh = self.img_size
                nw = max(1, int(w * self.img_size / h))
            else:
                nw = self.img_size
                nh = max(1, int(h * self.img_size / w))
            
            img = cv2.resize(img, (nw, nh))
            
            canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            yo = (self.img_size - nh) // 2
            xo = (self.img_size - nw) // 2
            canvas[yo:yo + nh, xo:xo + nw] = img
            
            cv2.imwrite(str(png_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            pad_left = xo / self.img_size
            pad_top = yo / self.img_size
            scale_x = nw / self.img_size
            scale_y = nh / self.img_size
            
            return str(png_path), (pad_left, pad_top, scale_x, scale_y)
            
        except Exception as e:
            return None

    def bbox_to_yolo(self, x1, y1, x2, y2, orig_w, orig_h,
                      pad_info: Tuple) -> Optional[Tuple]:
        pl, pt, sx, sy = pad_info
        
        nx1 = x1 / orig_w * sx + pl
        ny1 = y1 / orig_h * sy + pt
        nx2 = x2 / orig_w * sx + pl
        ny2 = y2 / orig_h * sy + pt
        
        xc = (nx1 + nx2) / 2
        yc = (ny1 + ny2) / 2
        bw = nx2 - nx1
        bh = ny2 - ny1
        
        if bw <= 0.002 or bh <= 0.002:
            return None
        
        return (max(0.0, min(1.0, xc)), max(0.0, min(1.0, yc)),
                min(1.0, bw), min(1.0, bh))

    def build_rsna(self, max_workers: int = 8) -> dict:
        """RSNA肺炎检测数据集整合"""
        print("\n" + "=" * 60)
        print("[1/3] RSNA Pneumonia Detection")
        print("=" * 60)
        
        anno = Path(r'Z:\datasets\rsna-pneumonia-detection-challenge\stage_2_train_labels.csv')
        img_dir = Path(r'Z:\datasets\rsna-pneumonia-detection-challenge\stage_2_train_images')
        cls_id = CLASS_ID_MAP[RSNA_CLASS]
        
        if not anno.exists():
            print(f"  Annotation missing: {anno}")
            return {'images': 0, 'boxes': 0, 'skipped': 0}
        
        boxes_by_id = {}
        with open(anno) as f:
            for row in csv.DictReader(f):
                pid = row['patientId']
                if row['Target'] != '1':
                    continue
                x = float(row['x'])
                y = float(row['y'])
                w = float(row['width'])
                h = float(row['height'])
                boxes_by_id.setdefault(pid, []).append((cls_id, x, y, x + w, y + h))
        
        print(f"  Annotations: {sum(len(v) for v in boxes_by_id.values())} boxes in {len(boxes_by_id)} images")
        
        pids = sorted(boxes_by_id.keys())
        stats = {'images': 0, 'boxes': 0, 'skipped': 0}
        t0 = time.time()
        
        def convert_one(pid):
            dcm = img_dir / f'{pid}.dcm'
            if not dcm.exists():
                return None, []
            
            result = self.convert_dicom(str(dcm), f'rsna_{pid}')
            if result is None:
                return None, []
            
            png_path, pad_info = result
            return png_path, boxes_by_id[pid], pad_info
        
        label_dir = self.output / 'labels'
        
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(convert_one, pid): pid for pid in pids}
            completed = 0
            for fut in as_completed(futures):
                completed += 1
                png_path, boxes, *rest = fut.result()
                pad_info = rest[0] if rest else (0, 0, 1, 1)
                
                if png_path is None:
                    stats['skipped'] += 1
                else:
                    stats['images'] += 1
                    pid = futures[fut]
                    out_name = f'rsna_{pid}'
                    
                    lines = []
                    for cls_id, x1, y1, x2, y2 in boxes:
                        img = cv2.imread(png_path)
                        h, w = img.shape[:2]
                        yb = self.bbox_to_yolo(x1, y1, x2, y2, 1024, 1024, pad_info)
                        if yb:
                            lines.append(f'{cls_id} {yb[0]:.6f} {yb[1]:.6f} {yb[2]:.6f} {yb[3]:.6f}')
                            stats['boxes'] += 1
                    
                    (label_dir / f'{out_name}.txt').write_text('\n'.join(lines))
                
                if completed % 500 == 0 or completed == len(pids):
                    elapsed = time.time() - t0
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (len(pids) - completed) / rate if rate > 0 else 0
                    print(f"  [{completed}/{len(pids)}] {stats['images']} done, "
                          f"{stats['boxes']} boxes, {rate:.1f}/s, ETA {eta:.0f}s")
        
        print(f"  RSNA DONE: {stats['images']} images, {stats['boxes']} boxes, "
              f"{stats['skipped']} skipped ({time.time()-t0:.0f}s)")
        return stats

    def build_vindr(self, max_workers: int = 8) -> dict:
        """VinDr胸部异常检测数据集整合"""
        print("\n" + "=" * 60)
        print("[2/3] VinDr Chest Abnormalities Detection")
        print("=" * 60)
        
        anno = Path(r'Z:\datasets\vinbigdata-chest-xray-abnormalities-detection\train.csv')
        img_dir = Path(r'Z:\datasets\vinbigdata-chest-xray-abnormalities-detection\train')
        
        if not anno.exists():
            print(f"  Annotation missing: {anno}")
            return {'images': 0, 'boxes': 0, 'skipped': 0}
        
        boxes_by_img = {}
        skipped_cls = 0
        with open(anno) as f:
            for row in csv.DictReader(f):
                cls_raw = row['class_name']
                mapped = VINDR_MAPPING.get(cls_raw)
                if mapped is None:
                    skipped_cls += 1
                    continue
                cls_id = CLASS_ID_MAP[mapped]
                x1 = float(row['x_min'])
                y1 = float(row['y_min'])
                x2 = float(row['x_max'])
                y2 = float(row['y_max'])
                
                iid = row['image_id']
                boxes_by_img.setdefault(iid, []).append((cls_id, x1, y1, x2, y2))
        
        print(f"  Annotations: {sum(len(v) for v in boxes_by_img.values())} boxes in "
              f"{len(boxes_by_img)} images (skipped {skipped_cls} 'No finding')")
        
        iids = sorted(boxes_by_img.keys())
        stats = {'images': 0, 'boxes': 0, 'skipped': 0}
        t0 = time.time()
        label_dir = self.output / 'labels'

        def convert_vindr(iid):
            dcm = img_dir / f'{iid}.dicom'
            if not dcm.exists():
                return None, None, None
            result = self.convert_dicom(str(dcm), f'vindr_{iid.replace(".dicom", "")}')
            if result is None:
                return None, None, None
            return result[0], boxes_by_img[iid], result[1]

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(convert_vindr, iid): iid for iid in iids}
            completed = 0
            for fut in as_completed(futures):
                completed += 1
                png_path, boxes, pad_info = fut.result()
                
                if png_path is None:
                    stats['skipped'] += 1
                else:
                    stats['images'] += 1
                    iid = futures[fut]
                    oname = f'vindr_{iid.replace(".dicom", "")}'
                    
                    lines = []
                    img = cv2.imread(png_path)
                    h, w = img.shape[:2] if img is not None else (896, 896)
                    for cls_id, x1, y1, x2, y2 in boxes:
                        yb = self.bbox_to_yolo(x1, y1, x2, y2, 1024, 1024, pad_info)
                        if yb:
                            lines.append(f'{cls_id} {yb[0]:.6f} {yb[1]:.6f} {yb[2]:.6f} {yb[3]:.6f}')
                            stats['boxes'] += 1
                    
                    (label_dir / f'{oname}.txt').write_text('\n'.join(lines))
                
                if completed % 1000 == 0 or completed == len(iids):
                    elapsed = time.time() - t0
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (len(iids) - completed) / rate if rate > 0 else 0
                    print(f"  [{completed}/{len(iids)}] {stats['images']} done, "
                          f"{stats['boxes']} boxes, {rate:.1f}/s, ETA {eta:.0f}s")
        
        print(f"  VinDr DONE: {stats['images']} images, {stats['boxes']} boxes, "
              f"{stats['skipped']} skipped ({time.time()-t0:.0f}s)")
        return stats

    def build_cxr14(self) -> dict:
        """ChestX-ray14检测标注整合"""
        print("\n" + "=" * 60)
        print("[3/3] ChestX-ray14 Detection Boxes")
        print("=" * 60)
        
        bbox_file = Path(r'Z:\datasets\ChestX-ray14\data\BBox_List_2017.csv')
        img_base = Path(r'Z:\datasets\ChestX-ray14\data\images')
        
        if not bbox_file.exists():
            print(f"  Annotation missing: {bbox_file}")
            return {'images': 0, 'boxes': 0}
        
        boxes_by_img = {}
        skipped = 0
        with open(bbox_file) as f:
            for row in csv.DictReader(f):
                cls_raw = row['Finding Label']
                mapped = CXR14_MAPPING.get(cls_raw)
                if mapped is None:
                    skipped += 1
                    continue
                cls_id = CLASS_ID_MAP[mapped]
                x = float(row['Bbox [x'])
                y = float(row['y'])
                w = float(row['w'])
                h = float(row['h]'])
                
                img_name = row['Image Index']
                boxes_by_img.setdefault(img_name, []).append((cls_id, x, y, x + w, y + h))
        
        print(f"  Annotations: {sum(len(v) for v in boxes_by_img.values())} boxes in "
              f"{len(boxes_by_img)} images (skipped {skipped})")
        
        stats = {'images': 0, 'boxes': 0, 'skipped': 0}
        
        for img_name, boxes in sorted(boxes_by_img.items()):
            found = list(img_base.glob(f'**/{img_name}'))
            if not found:
                for d in [img_base / f'{i:03d}' / 'images' / img_name for i in range(1, 13)]:
                    if d.exists():
                        found = [d]
                        break
            if not found:
                stats['skipped'] += 1
                continue
            
            img = cv2.imread(str(found[0]))
            if img is None:
                stats['skipped'] += 1
                continue
            
            h, w = img.shape[:2]
            orig_w, orig_h = w, h
            
            if h > w:
                nh = self.img_size
                nw = max(1, int(w * self.img_size / h))
            else:
                nw = self.img_size
                nh = max(1, int(h * self.img_size / w))
            
            img_r = cv2.resize(img, (nw, nh))
            canvas = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            yo = (self.img_size - nh) // 2
            xo = (self.img_size - nw) // 2
            canvas[yo:yo + nh, xo:xo + nw] = img_r
            
            out_name = f'cxr14_{Path(img_name).stem}'
            png_path = self.output / 'images' / f'{out_name}.png'
            cv2.imwrite(str(png_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            pl = xo / self.img_size
            pt = yo / self.img_size
            sx = nw / self.img_size
            sy = nh / self.img_size
            pad_info = (pl, pt, sx, sy)
            
            lines = []
            for cls_id, x1, y1, x2, y2 in boxes:
                yb = self.bbox_to_yolo(x1, y1, x2, y2, orig_w, orig_h, pad_info)
                if yb:
                    lines.append(f'{cls_id} {yb[0]:.6f} {yb[1]:.6f} {yb[2]:.6f} {yb[3]:.6f}')
                    stats['boxes'] += 1
            
            (self.output / 'labels' / f'{out_name}.txt').write_text('\n'.join(lines))
            stats['images'] += 1
        
        print(f"  CXR14 DONE: {stats['images']} images, {stats['boxes']} boxes")
        return stats

    def generate_data_yaml(self) -> str:
        """生成YOLO数据配置"""
        import yaml
        
        data_yaml = {
            'path': str(self.output),
            'train': str(self.output / 'images'),
            'val': str(self.output / 'images'),
            'test': str(self.output / 'images'),
            'nc': len(TARGET_CLASSES),
            'names': TARGET_CLASSES,
        }
        
        yaml_path = self.output / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)
        
        return str(yaml_path)

    def run(self, max_workers: int = 8):
        print("=" * 60)
        print("External Dataset Builder v2")
        print(f"Output: {self.output}")
        print(f"Target: {len(TARGET_CLASSES)} classes, {self.img_size}x{self.img_size}")
        print(f"Dependencies: pydicom={HAS_PYDICOM}, opencv={HAS_CV2}")
        print("=" * 60)
        
        self.stats['rsna'] = self.build_rsna(max_workers)
        self.stats['vindr'] = self.build_vindr(max_workers)
        self.stats['cxr14'] = self.build_cxr14()
        
        yaml_path = self.generate_data_yaml()
        
        total_img = sum(s['images'] for s in self.stats.values())
        total_box = sum(s['boxes'] for s in self.stats.values())
        
        print("\n" + "=" * 60)
        print("BUILD COMPLETE")
        for ds, s in self.stats.items():
            print(f"  {ds:8s}: {s['images']:5d} images, {s['boxes']:6d} boxes")
        print(f"  {'TOTAL':8s}: {total_img:5d} images, {total_box:6d} boxes")
        print(f"  Data YAML: {yaml_path}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=str,
                        default=r'C:\Users\46523\Desktop\datasets\yolo_external_dataset_v1')
    parser.add_argument('--img-size', type=int, default=896)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--skip-rsna', action='store_true')
    parser.add_argument('--skip-vindr', action='store_true')
    parser.add_argument('--skip-cxr14', action='store_true')
    parser.add_argument('--rsna-only', action='store_true')
    parser.add_argument('--vindr-only', action='store_true')
    parser.add_argument('--cxr14-only', action='store_true')
    args = parser.parse_args()
    
    builder = ExternalDatasetBuilder(args.output_dir, args.img_size)
    
    if args.rsna_only:
        builder.stats['rsna'] = builder.build_rsna(args.workers)
    elif args.vindr_only:
        builder.stats['vindr'] = builder.build_vindr(args.workers)
    elif args.cxr14_only:
        builder.stats['cxr14'] = builder.build_cxr14()
    else:
        if not args.skip_rsna:
            builder.stats['rsna'] = builder.build_rsna(args.workers)
        if not args.skip_vindr:
            builder.stats['vindr'] = builder.build_vindr(args.workers)
        if not args.skip_cxr14:
            builder.stats['cxr14'] = builder.build_cxr14()
    
    builder.generate_data_yaml()


if __name__ == '__main__':
    main()