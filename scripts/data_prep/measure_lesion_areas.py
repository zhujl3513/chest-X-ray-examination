"""病灶面积实时测量推理工具

在模型检测完成后自动计算每个病灶的面积(像素/物理/相对),
生成可视化标注+JSON面积报告。

用法:
  python measure_lesion_areas.py --model best.pt --image chest.jpg --output results/

也支持批量处理整个文件夹
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import numpy as np

try:
    from medical_mamba_modules import LesionAreaCalculator
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False
    
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class LesionAreaMeasurer:
    """病灶面积测量器
    
    集成YOLO检测+面积计算+可视化标注一体化流程。
    """
    
    def __init__(self, model_path: str, device: str = 'cuda',
                 conf_threshold: float = 0.25, iou_threshold: float = 0.45):
        self.model_path = model_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        self.model = None
        self.calculator = LesionAreaCalculator(mode='pixel')
        
    def load_model(self):
        from ultralytics import YOLO
        self.model = YOLO(self.model_path)
        self.class_names = self.model.names
        return self
    
    def process_image(self, image_path: str, output_dir: Optional[str] = None,
                       save_visualize: bool = True,
                       save_json: bool = True,
                       pixel_spacing_mm: Optional[Tuple[float, float]] = None) -> dict:
        """处理单张图像: 检测+面积计算+标注保存
        
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录 (同目录默认)
            save_visualize: 是否保存标注图
            save_json: 是否保存JSON报告
            pixel_spacing_mm: DICOM物理像素间距 (spacing_x, spacing_y)
        Returns:
            面积报告 dict
        """
        if self.model is None:
            self.load_model()
        
        if output_dir is None:
            output_dir = os.path.dirname(image_path) or '.'
        os.makedirs(output_dir, exist_ok=True)
        
        if pixel_spacing_mm and HAS_MAMBA:
            self.calculator.pixel_spacing = pixel_spacing_mm
        
        results = self.model(image_path, conf=self.conf_threshold,
                             iou=self.iou_threshold, device=self.device)
        result = results[0]
        
        boxes = []
        class_ids = []
        confidences = []
        
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                boxes.append([x1, y1, x2, y2])
                class_ids.append(cls_id)
                confidences.append(conf)
        
        area_results = self.calculator.calculate_all_areas(
            boxes=boxes,
            class_ids=class_ids,
            class_names=self.class_names,
            confidences=confidences,
            image_path=image_path,
        )
        
        area_results['image_path'] = image_path
        area_results['model_path'] = self.model_path
        area_results['conf_threshold'] = self.conf_threshold
        
        base_name = Path(image_path).stem
        
        if save_json and boxes:
            json_path = os.path.join(output_dir, f"{base_name}_areas.json")
            self.calculator.save_area_report(area_results, json_path)
            area_results['saved_json'] = json_path
        
        if save_visualize and boxes:
            vis_path = os.path.join(output_dir, f"{base_name}_measured.jpg")
            self.calculator.visualize_areas(
                image_path, boxes, class_ids, self.class_names,
                area_results, vis_path, confidences,
            )
            area_results['saved_visualization'] = vis_path
        
        summary = {
            'image': image_path,
            'detections': len(boxes),
            'per_class': {},
            'total_area_px': area_results['total_lesion_area_px'],
        }
        
        for cls_name, cls_info in area_results['per_class'].items():
            summary['per_class'][cls_name] = {
                'count': cls_info['count'],
                'total_area': cls_info['total_pixel_area'],
                'mean_area': cls_info['mean_pixel_area'],
            }
        
        return summary
    
    def process_directory(self, input_dir: str, output_dir: str,
                           extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff'),
                           max_images: int = 0,
                           pixel_spacing_mm: Optional[Tuple[float, float]] = None) -> dict:
        """批量处理目录中所有图像"""
        if self.model is None:
            self.load_model()
        
        if pixel_spacing_mm and HAS_MAMBA:
            self.calculator.pixel_spacing = pixel_spacing_mm
        
        image_files = []
        for ext in extensions:
            image_files.extend(Path(input_dir).glob(f'*{ext}'))
            image_files.extend(Path(input_dir).glob(f'*{ext.upper()}'))
        
        image_files = sorted(set(image_files))
        
        if max_images > 0:
            image_files = image_files[:max_images]
        
        print(f"Processing {len(image_files)} images from {input_dir}")
        
        all_results = []
        class_totals = {}
        total_boxes = 0
        
        for i, img_path in enumerate(image_files):
            try:
                result = self.process_image(
                    str(img_path), output_dir,
                    save_visualize=True, save_json=True,
                )
                all_results.append(result)
                total_boxes += result['detections']
                
                for cls_name, info in result['per_class'].items():
                    if cls_name not in class_totals:
                        class_totals[cls_name] = {'count': 0, 'total_area': 0.0}
                    class_totals[cls_name]['count'] += info['count']
                    class_totals[cls_name]['total_area'] += info['total_area']
                
                if (i + 1) % 50 == 0:
                    print(f"  [{i+1}/{len(image_files)}] {img_path.name}")
                    
            except Exception as e:
                print(f"  [ERROR] {img_path.name}: {e}")
        
        summary = {
            'total_images': len(image_files),
            'images_with_findings': len([r for r in all_results if r['detections'] > 0]),
            'total_detections': total_boxes,
            'per_class_summary': {
                cls: {
                    'count': info['count'],
                    'total_area_px': info['total_area'],
                    'mean_area_px': info['total_area'] / max(info['count'], 1),
                }
                for cls, info in class_totals.items()
            },
            'all_image_results': all_results,
        }
        
        summary_path = os.path.join(output_dir, 'batch_areas_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"\nSummary saved to: {summary_path}")
        print(f"Total images: {summary['total_images']}")
        print(f"Images with findings: {summary['images_with_findings']}")
        print(f"Total detections: {summary['total_detections']}")
        
        return summary


def main():
    parser = argparse.ArgumentParser(
        description='Lesion Area Measurement Tool - 病灶面积实时测量'
    )
    parser.add_argument('--model', type=str, required=True,
                        help='YOLO model path (best.pt)')
    parser.add_argument('--image', type=str,
                        help='Single image path')
    parser.add_argument('--input-dir', type=str,
                        help='Input directory for batch processing')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: same as input)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold (default: 0.25)')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='IoU threshold (default: 0.45)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda/cpu)')
    parser.add_argument('--pixel-spacing', type=float, nargs=2, default=None,
                        help='DICOM pixel spacing (spacing_x spacing_y) in mm')
    parser.add_argument('--max-images', type=int, default=0,
                        help='Max images for batch (0=all)')
    
    args = parser.parse_args()
    
    measurer = LesionAreaMeasurer(
        model_path=args.model,
        device=args.device,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
    )
    measurer.load_model()
    
    pixel_spacing = tuple(args.pixel_spacing) if args.pixel_spacing else None
    
    if args.image:
        output = args.output_dir or os.path.dirname(args.image)
        result = measurer.process_image(args.image, output, pixel_spacing_mm=pixel_spacing)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    
    elif args.input_dir:
        output = args.output_dir or os.path.join(args.input_dir, 'measured')
        measurer.process_directory(
            args.input_dir, output,
            max_images=args.max_images,
            pixel_spacing_mm=pixel_spacing,
        )
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()