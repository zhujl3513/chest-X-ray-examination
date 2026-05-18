"""图像识别后端服务器模块"""
from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class RecognitionResult:
    """识别结果"""
    success: bool
    category: str
    confidence: float
    detections: list[dict[str, Any]]
    processing_time: float
    error_message: str | None = None


class ImageRecognitionServer:
    """图像识别服务器"""

    def __init__(self, model_path: str = "", device: str = "cuda"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.class_names = [
            "Aortic Enlargement",
            "Atelectasis",
            "Calcification",
            "Cardiomegaly",
            "Consolidation",
            "ILD",
            "Infiltration",
            "Lung Opacity",
            "Nodule/Mass",
            "Other Lesion",
            "Pleural Effusion",
            "Pleural Thickening",
            "Pneumonia",
            "Pneumothorax",
            "Normal",
        ]
        self._load_model()

    def _load_model(self) -> None:
        """加载模型"""
        try:
            from ultralytics import YOLO

            if os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
                print(f"[ImageRecognitionServer] 模型加载成功: {self.model_path}")
            else:
                print(f"[ImageRecognitionServer] 模型文件不存在: {self.model_path}")
                self.model = None

        except ImportError:
            print("[ImageRecognitionServer] ultralytics 未安装")
            self.model = None
        except Exception as e:
            print(f"[ImageRecognitionServer] 模型加载失败: {e}")
            self.model = None

    def preprocess_image(self, image_data: bytes) -> Image.Image | None:
        """预处理图像"""
        try:
            image = Image.open(io.BytesIO(image_data))
            if image.mode != "RGB":
                image = image.convert("RGB")
            return image
        except Exception as e:
            print(f"[ImageRecognitionServer] 图像预处理失败: {e}")
            return None

    def recognize(self, image_data: bytes, conf_threshold: float = 0.25) -> RecognitionResult:
        """识别图像"""
        start_time = time.time()

        if self.model is None:
            return RecognitionResult(
                success=False,
                category="ERROR",
                confidence=0.0,
                detections=[],
                processing_time=time.time() - start_time,
                error_message="模型未加载",
            )

        image = self.preprocess_image(image_data)
        if image is None:
            return RecognitionResult(
                success=False,
                category="ERROR",
                confidence=0.0,
                detections=[],
                processing_time=time.time() - start_time,
                error_message="图像预处理失败",
            )

        try:
            results = self.model(image, conf=conf_threshold, verbose=False)

            detections = []
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy()

                    for box, conf, cls in zip(boxes, confs, classes):
                        cls_int = int(cls)
                        class_name = self.class_names[cls_int] if cls_int < len(self.class_names) else "Unknown"

                        detections.append({
                            "bbox": box.tolist(),
                            "confidence": float(conf),
                            "class": class_name,
                            "class_id": cls_int,
                        })

            if detections:
                max_conf_det = max(detections, key=lambda x: x["confidence"])
                category = max_conf_det["class"]
                confidence = max_conf_det["confidence"]
            else:
                category = "Normal"
                confidence = 0.99

            return RecognitionResult(
                success=True,
                category=category,
                confidence=confidence,
                detections=detections,
                processing_time=time.time() - start_time,
            )

        except Exception as e:
            return RecognitionResult(
                success=False,
                category="ERROR",
                confidence=0.0,
                detections=[],
                processing_time=time.time() - start_time,
                error_message=str(e),
            )

    def recognize_batch(self, image_datas: list[bytes], conf_threshold: float = 0.25) -> list[RecognitionResult]:
        """批量识别"""
        results = []
        for image_data in image_datas:
            result = self.recognize(image_data, conf_threshold)
            results.append(result)
        return results


def create_server(model_path: str = "", device: str = "cuda") -> ImageRecognitionServer:
    """创建图像识别服务器"""
    return ImageRecognitionServer(model_path=model_path, device=device)


def recognize_image(server: ImageRecognitionServer, image_path: str, conf_threshold: float = 0.25) -> RecognitionResult:
    """识别单张图像"""
    with open(image_path, "rb") as f:
        image_data = f.read()
    return server.recognize(image_data, conf_threshold)


def recognize_images_in_directory(server: ImageRecognitionServer, directory: str, conf_threshold: float = 0.25) -> dict[str, RecognitionResult]:
    """识别目录中的所有图像"""
    results = {}
    supported_formats = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    for filename in os.listdir(directory):
        ext = os.path.splitext(filename)[1].lower()
        if ext in supported_formats:
            filepath = os.path.join(directory, filename)
            results[filename] = recognize_image(server, filepath, conf_threshold)

    return results


def save_detection_visualization(result: RecognitionResult, image: Image.Image, output_path: str) -> bool:
    """保存检测可视化结果"""
    try:
        import cv2

        img_array = np.array(image)
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        for det in result.detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            conf = det["confidence"]
            class_name = det["class"]

            cv2.rectangle(img_array, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"{class_name}: {conf:.2f}"
            cv2.putText(img_array, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        result_image = Image.fromarray(img_array)
        result_image.save(output_path)

        return True

    except Exception as e:
        print(f"[ImageRecognitionServer] 可视化保存失败: {e}")
        return False
