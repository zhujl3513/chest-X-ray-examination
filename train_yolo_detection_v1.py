from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from ultralytics import YOLO

yaml: Any = importlib.import_module("yaml")
PROJECT_ROOT = Path(__file__).resolve().parent
MEMORY_PATH = PROJECT_ROOT / "记忆.md"


def _configure_console_output() -> None:
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    try:
        from ultralytics.utils import LOGGER

        for handler in LOGGER.handlers:
            if hasattr(handler, "setStream"):
                try:
                    handler.setStream(sys.stdout)
                except Exception:
                    pass
    except Exception:
        pass
    try:
        from ultralytics.utils.tqdm import TQDM
    except Exception:
        return
    if getattr(TQDM, "_ascii_console_patch", False):
        return

    def _generate_ascii_bar(self: Any, width: int = 12) -> str:
        if self.total is None:
            return "=" * width if self.closed else "-" * width
        frac = min(1.0, self.n / self.total)
        filled = int(frac * width)
        bar = "#" * filled + "-" * (width - filled)
        if filled < width and frac * width - filled > 0.5:
            bar = f"{bar[:filled]}>{bar[filled + 1:]}"
        return bar

    TQDM._generate_bar = _generate_ascii_bar
    TQDM._ascii_console_patch = True


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _extract_metric(results: Any) -> float:
    if hasattr(results, "results_dict"):
        metrics = getattr(results, "results_dict", {})
        if isinstance(metrics, dict):
            for key in ("metrics/mAP50-95(B)", "metrics/mAP50(B)"):
                if key in metrics:
                    return float(metrics[key])
    box_obj = getattr(results, "box", None)
    if box_obj is not None and hasattr(box_obj, "map"):
        return float(box_obj.map)
    return 0.0


def _patch_ultralytics_csv_write_retry() -> None:
    trainer_module = importlib.import_module("ultralytics.engine.trainer")
    base_trainer = trainer_module.BaseTrainer
    current = getattr(base_trainer, "save_metrics", None)
    if current is None or getattr(current, "_csv_retry_patch", False):
        return

    def save_metrics(self: Any, metrics: dict[str, Any]) -> None:
        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 2
        t = time.time() - self.train_time_start
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        header = "" if self.csv.exists() else ("%s," * n % ("epoch", "time", *keys)).rstrip(",") + "\n"
        row = header + ("%.6g," * n % (self.epoch + 1, t, *vals)).rstrip(",") + "\n"
        last_error: PermissionError | None = None
        for _ in range(30):
            try:
                with open(self.csv, "a", encoding="utf-8") as file:
                    file.write(row)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(1.0)
        if last_error is not None:
            raise last_error

    save_metrics._csv_retry_patch = True
    base_trainer.save_metrics = save_metrics


def _patch_ultralytics_albumentations() -> None:
    augment_module = importlib.import_module("ultralytics.data.augment")
    albumentations_cls = augment_module.Albumentations
    current = getattr(albumentations_cls, "__init__", None)
    if current is None or getattr(current, "_biyesheji_albumentations_patch", False):
        return

    original_init = current

    def patched_init(self: Any, p: float = 1.0, transforms: list | None = None) -> None:
        if transforms is not None:
            original_init(self, p=p, transforms=transforms)
            return
        try:
            import albumentations as A
        except Exception:
            original_init(self, p=p, transforms=transforms)
            return

        def _env_float(name: str, default: float) -> float:
            raw = os.environ.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            return float(raw)

        def _env_bool(name: str, default: bool = False) -> bool:
            raw = os.environ.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

        custom_transforms = []
        if _env_bool("BIYESHEJI_ROI_CROP", False) and _env_float("BIYESHEJI_ROI_CROP_P", 0.0) > 0:
            import numpy as np

            class LungROIAutoCrop(A.DualTransform):
                def __init__(self, margin: float = 0.08, min_area_ratio: float = 0.35, p: float = 1.0) -> None:
                    super().__init__(p=p)
                    self.margin = float(margin)
                    self.min_area_ratio = float(min_area_ratio)

                @property
                def targets_as_params(self) -> list[str]:
                    return ["image"]

                def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
                    image = data["image"]
                    return {"crop_coords": self._resolve_crop(image), "image_shape": image.shape[:2]}

                def apply(
                    self,
                    img: Any,
                    crop_coords: tuple[int, int, int, int] = (),
                    image_shape: tuple[int, int] = (),
                    **params: Any,
                ) -> Any:
                    x1, y1, x2, y2 = crop_coords
                    cropped = img[y1:y2, x1:x2]
                    if not image_shape:
                        return cropped
                    target_h, target_w = image_shape
                    if cropped.shape[0] == target_h and cropped.shape[1] == target_w:
                        return cropped
                    try:
                        import cv2

                        return cv2.resize(cropped, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)
                    except Exception:
                        return cropped

                def apply_to_bboxes(
                    self,
                    bboxes: Any,
                    crop_coords: tuple[int, int, int, int] = (),
                    image_shape: tuple[int, int] = (),
                    **params: Any,
                ) -> Any:
                    if len(bboxes) == 0:
                        return bboxes
                    boxes = np.array(bboxes, dtype=np.float32, copy=True)
                    if boxes.ndim != 2 or boxes.shape[1] < 4:
                        return bboxes
                    x1, y1, x2, y2 = crop_coords
                    image_h, image_w = image_shape
                    crop_w = max(x2 - x1, 1)
                    crop_h = max(y2 - y1, 1)
                    centers_x = boxes[:, 0] * image_w
                    centers_y = boxes[:, 1] * image_h
                    widths = boxes[:, 2] * image_w
                    heights = boxes[:, 3] * image_h
                    boxes_x1 = centers_x - widths * 0.5
                    boxes_y1 = centers_y - heights * 0.5
                    boxes_x2 = centers_x + widths * 0.5
                    boxes_y2 = centers_y + heights * 0.5
                    boxes_x1 = np.clip(boxes_x1, x1, x2)
                    boxes_y1 = np.clip(boxes_y1, y1, y2)
                    boxes_x2 = np.clip(boxes_x2, x1, x2)
                    boxes_y2 = np.clip(boxes_y2, y1, y2)
                    valid = (boxes_x2 > boxes_x1 + 1e-3) & (boxes_y2 > boxes_y1 + 1e-3)
                    if not valid.any():
                        return boxes[:0]
                    boxes_x1 = boxes_x1[valid]
                    boxes_y1 = boxes_y1[valid]
                    boxes_x2 = boxes_x2[valid]
                    boxes_y2 = boxes_y2[valid]
                    transformed = np.stack(
                        (
                            ((boxes_x1 + boxes_x2) * 0.5 - x1) / crop_w,
                            ((boxes_y1 + boxes_y2) * 0.5 - y1) / crop_h,
                            (boxes_x2 - boxes_x1) / crop_w,
                            (boxes_y2 - boxes_y1) / crop_h,
                        ),
                        axis=1,
                    )
                    if boxes.shape[1] > 4:
                        transformed = np.concatenate((transformed, boxes[valid, 4:]), axis=1)
                    return transformed.astype(np.float32, copy=False)

                def get_transform_init_args_names(self) -> tuple[str, ...]:
                    return ("margin", "min_area_ratio")

                def _resolve_crop(self, image: Any) -> tuple[int, int, int, int]:
                    try:
                        import cv2
                    except Exception:
                        h, w = image.shape[:2]
                        return (0, 0, w, h)
                    h, w = image.shape[:2]
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
                    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    ys, xs = np.where(binary > 0)
                    if len(xs) == 0 or len(ys) == 0:
                        return (0, 0, w, h)
                    x1 = int(xs.min())
                    y1 = int(ys.min())
                    x2 = int(xs.max()) + 1
                    y2 = int(ys.max()) + 1
                    margin_x = int((x2 - x1) * self.margin)
                    margin_y = int((y2 - y1) * self.margin)
                    x1 = max(0, x1 - margin_x)
                    y1 = max(0, y1 - margin_y)
                    x2 = min(w, x2 + margin_x)
                    y2 = min(h, y2 + margin_y)
                    if (x2 - x1) * (y2 - y1) < h * w * self.min_area_ratio:
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        target_w = max(int(w * self.min_area_ratio**0.5), x2 - x1)
                        target_h = max(int(h * self.min_area_ratio**0.5), y2 - y1)
                        x1 = max(0, center_x - target_w // 2)
                        y1 = max(0, center_y - target_h // 2)
                        x2 = min(w, x1 + target_w)
                        y2 = min(h, y1 + target_h)
                    return (x1, y1, x2, y2)

            custom_transforms.append(
                LungROIAutoCrop(
                    margin=_env_float("BIYESHEJI_ROI_CROP_MARGIN", 0.08),
                    min_area_ratio=_env_float("BIYESHEJI_ROI_MIN_AREA_RATIO", 0.35),
                    p=_env_float("BIYESHEJI_ROI_CROP_P", 1.0),
                )
            )
        custom_transforms.extend(
            [
            A.Blur(p=0.01),
            A.MedianBlur(p=0.01),
            A.ToGray(p=_env_float("BIYESHEJI_TO_GRAY_P", 0.01)),
            A.CLAHE(p=_env_float("BIYESHEJI_CLAHE_P", 0.01)),
            A.RandomBrightnessContrast(p=_env_float("BIYESHEJI_BRIGHTNESS_CONTRAST_P", 0.0)),
            A.RandomGamma(p=_env_float("BIYESHEJI_GAMMA_P", 0.0)),
            A.GaussNoise(p=_env_float("BIYESHEJI_GAUSS_NOISE_P", 0.0)),
            A.ImageCompression(quality_range=(80, 100), p=_env_float("BIYESHEJI_IMAGE_COMPRESSION_P", 0.0)),
            ]
        )
        original_init(self, p=p, transforms=custom_transforms)

    patched_init._biyesheji_albumentations_patch = True
    albumentations_cls.__init__ = patched_init


def _patch_ultralytics_detection_loss() -> None:
    loss_module = importlib.import_module("ultralytics.utils.loss")
    detection_loss_cls = loss_module.v8DetectionLoss
    current = getattr(detection_loss_cls, "__init__", None)
    if current is None or getattr(current, "_biyesheji_loss_patch", False):
        return

    original_init = current

    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return float(raw)

    class MedicalBboxLoss(loss_module.BboxLoss):
        def __init__(self, reg_max: int = 16) -> None:
            super().__init__(reg_max)
            self.top_weight = _env_float("BIYESHEJI_CIOU_TOP_WEIGHT", 1.0)
            self.bottom_weight = _env_float("BIYESHEJI_CIOU_BOTTOM_WEIGHT", 1.0)
            self.left_weight = _env_float("BIYESHEJI_CIOU_LEFT_WEIGHT", 1.0)
            self.right_weight = _env_float("BIYESHEJI_CIOU_RIGHT_WEIGHT", 1.0)

        def forward(
            self,
            pred_dist: torch.Tensor,
            pred_bboxes: torch.Tensor,
            anchor_points: torch.Tensor,
            target_bboxes: torch.Tensor,
            target_scores: torch.Tensor,
            target_scores_sum: torch.Tensor,
            fg_mask: torch.Tensor,
            imgsz: torch.Tensor,
            stride: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            if weight.numel() == 0:
                zero = pred_dist.sum() * 0.0
                return zero, zero
            scale = torch.as_tensor(imgsz, device=target_bboxes.device, dtype=target_bboxes.dtype).flatten()
            image_h = float(scale[0].item()) if scale.numel() > 0 else 1.0
            image_w = float(scale[1].item()) if scale.numel() > 1 else image_h
            fg_target_bboxes = target_bboxes[fg_mask]
            center_x = (((fg_target_bboxes[:, 0] + fg_target_bboxes[:, 2]) * 0.5) / max(image_w, 1.0)).clamp(0.0, 1.0)
            center_y = (((fg_target_bboxes[:, 1] + fg_target_bboxes[:, 3]) * 0.5) / max(image_h, 1.0)).clamp(0.0, 1.0)
            horizontal_weight = (1.0 - center_x) * self.left_weight + center_x * self.right_weight
            vertical_weight = (1.0 - center_y) * self.top_weight + center_y * self.bottom_weight
            direction_weight = ((horizontal_weight + vertical_weight) * 0.5).unsqueeze(-1)
            safe_target_scores_sum = torch.as_tensor(
                target_scores_sum,
                device=pred_dist.device,
                dtype=pred_dist.dtype,
            ).clamp_min(1e-6)
            iou = loss_module.bbox_iou(pred_bboxes[fg_mask], fg_target_bboxes, xywh=False, CIoU=True)
            iou = torch.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)
            loss_iou = ((1.0 - iou) * weight * direction_weight).sum() / safe_target_scores_sum
            if self.dfl_loss:
                target_ltrb = loss_module.bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
                loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
                loss_dfl = torch.nan_to_num(loss_dfl, nan=0.0, posinf=0.0, neginf=0.0)
                loss_dfl = loss_dfl.sum() / safe_target_scores_sum
            else:
                target_ltrb = loss_module.bbox2dist(anchor_points, target_bboxes)
                target_ltrb = target_ltrb * stride
                target_ltrb[..., 0::2] /= imgsz[1]
                target_ltrb[..., 1::2] /= imgsz[0]
                pred_dist = pred_dist * stride
                pred_dist[..., 0::2] /= imgsz[1]
                pred_dist[..., 1::2] /= imgsz[0]
                loss_dfl = (
                    torch.nn.functional.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(
                        -1, keepdim=True
                    )
                    * weight
                )
                loss_dfl = torch.nan_to_num(loss_dfl, nan=0.0, posinf=0.0, neginf=0.0)
                loss_dfl = loss_dfl.sum() / safe_target_scores_sum
            return loss_iou, loss_dfl

    MedicalBboxLoss.__module__ = loss_module.__name__
    MedicalBboxLoss.__qualname__ = MedicalBboxLoss.__name__
    setattr(loss_module, "MedicalBboxLoss", MedicalBboxLoss)
    globals()["MedicalBboxLoss"] = MedicalBboxLoss

    def patched_init(self: Any, model: Any, tal_topk: int = 10, tal_topk2: int | None = None) -> None:
        original_init(self, model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        gamma = _env_float("BIYESHEJI_FOCAL_GAMMA", 0.0)
        alpha = _env_float("BIYESHEJI_FOCAL_ALPHA", 0.25)
        if gamma > 0:
            self.bce = loss_module.FocalLoss(gamma=gamma, alpha=alpha)
        ciou_weights = (
            _env_float("BIYESHEJI_CIOU_TOP_WEIGHT", 1.0),
            _env_float("BIYESHEJI_CIOU_BOTTOM_WEIGHT", 1.0),
            _env_float("BIYESHEJI_CIOU_LEFT_WEIGHT", 1.0),
            _env_float("BIYESHEJI_CIOU_RIGHT_WEIGHT", 1.0),
        )
        if any(abs(value - 1.0) > 1e-6 for value in ciou_weights):
            self.bbox_loss = MedicalBboxLoss(self.reg_max)

    patched_init._biyesheji_loss_patch = True
    detection_loss_cls.__init__ = patched_init


def _patch_ultralytics_custom_modules() -> None:
    tasks_module = importlib.import_module("ultralytics.nn.tasks")
    if getattr(tasks_module, "_biyesheji_custom_modules_patch", False):
        return
    modules_module = importlib.import_module("ultralytics.nn.modules")
    block_module = importlib.import_module("ultralytics.nn.modules.block")
    cbam_cls = modules_module.CBAM
    head_module = importlib.import_module("ultralytics.nn.modules.head")
    conv_cls = modules_module.Conv
    dwconv_cls = modules_module.DWConv
    original_detect_cls = head_module.Detect
    original_c3k2_cls = block_module.C3k2

    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name)
        if raw is None or str(raw).strip() == "":
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}

    class MedicalSimAM(nn.Module):
        def __init__(self, e_lambda: float = 1e-4) -> None:
            super().__init__()
            self.e_lambda = float(e_lambda)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[2:]
            n = max(h * w - 1, 1)
            mean = x.mean(dim=(2, 3), keepdim=True)
            centered_square = (x - mean).pow(2)
            variance = centered_square.sum(dim=(2, 3), keepdim=True) / n
            attention = centered_square / (4 * (variance + self.e_lambda)) + 0.5
            return x * torch.sigmoid(attention)

    class MedicalCBAM(nn.Module):
        def __init__(self, kernel_size: int = 7) -> None:
            super().__init__()
            self.kernel_size = int(kernel_size)
            self.block: nn.Module | None = None

        def forward(self, x: Any) -> Any:
            if self.block is None:
                self.block = cbam_cls(int(x.shape[1]), kernel_size=self.kernel_size).to(device=x.device, dtype=x.dtype)
            return self.block(x)

    class MedicalDeformConv(nn.Module):
        def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, p: int | None = None, g: int = 1) -> None:
            super().__init__()
            padding = k // 2 if p is None else p
            self.offset = nn.Conv2d(c1, 2 * k * k * g, k, s, padding)
            self.use_dcn = False
            allow_dcn = _env_bool("BIYESHEJI_ENABLE_DCNV2", False) and os.name != "nt"
            try:
                from torchvision.ops import DeformConv2d

                if allow_dcn:
                    self.conv = DeformConv2d(c1, c2, k, s, padding, groups=g, bias=False)
                    self.use_dcn = True
                else:
                    self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=g, bias=False)
            except Exception:
                self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=g, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_dcn:
                x = self.conv(x, self.offset(x))
            else:
                x = self.conv(x)
            return self.act(self.bn(x))

    class MedicalDCNBottleneck(nn.Module):
        def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 1.0) -> None:
            super().__init__()
            hidden = max(int(c2 * e), 1)
            self.cv1 = conv_cls(c1, hidden, 1, 1)
            self.cv2 = MedicalDeformConv(hidden, c2, 3, 1, g=g)
            self.cv3 = MedicalDeformConv(c2, c2, 3, 1, g=g)
            self.add = shortcut and c1 == c2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.cv3(self.cv2(self.cv1(x)))
            return x + y if self.add else y

    class MedicalC3k2DCN(original_c3k2_cls):
        def __init__(
            self,
            c1: int,
            c2: int,
            n: int = 1,
            c3k: bool = False,
            e: float = 0.5,
            attn: bool = False,
            g: int = 1,
            shortcut: bool = True,
        ) -> None:
            super().__init__(c1=c1, c2=c2, n=n, c3k=c3k, e=e, attn=attn, g=g, shortcut=shortcut)
            self.m = nn.ModuleList(MedicalDCNBottleneck(self.c, self.c, shortcut=shortcut, g=g, e=1.0) for _ in range(n))

    class MedicalDetect(original_detect_cls):
        def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()) -> None:
            super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
            hidden_channels = [max(int(channel), max(int(channel) // 2, 32)) for channel in ch]
            self.box_refine = nn.ModuleList(
                nn.Sequential(conv_cls(channel, hidden, 1), MedicalSimAM(), conv_cls(hidden, channel, 1))
                for channel, hidden in zip(ch, hidden_channels)
            )
            self.cls_refine = nn.ModuleList(
                nn.Sequential(dwconv_cls(channel, channel, 3), MedicalSimAM(), conv_cls(channel, channel, 1))
                for channel in ch
            )

        def forward_head(
            self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
        ) -> dict[str, torch.Tensor]:
            if box_head is None or cls_head is None:
                return dict()
            bs = x[0].shape[0]
            box_feats = [self.box_refine[i](x[i]) for i in range(self.nl)]
            cls_feats = [self.cls_refine[i](x[i]) for i in range(self.nl)]
            boxes = torch.cat([box_head[i](box_feats[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([cls_head[i](cls_feats[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
            return dict(boxes=boxes, scores=scores, feats=x)

    for custom_cls in (MedicalSimAM, MedicalCBAM, MedicalDeformConv, MedicalDCNBottleneck, MedicalC3k2DCN, MedicalDetect):
        custom_cls.__module__ = "ultralytics.nn.tasks"
        custom_cls.__qualname__ = custom_cls.__name__
        globals()[custom_cls.__name__] = custom_cls

    head_module.Detect = MedicalDetect
    head_module.MedicalDetect = MedicalDetect
    block_module.C3k2 = MedicalC3k2DCN
    modules_module.C3k2 = MedicalC3k2DCN
    modules_module.MedicalSimAM = MedicalSimAM
    modules_module.MedicalCBAM = MedicalCBAM
    modules_module.MedicalDeformConv = MedicalDeformConv
    modules_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    modules_module.MedicalC3k2DCN = MedicalC3k2DCN
    tasks_module.Detect = MedicalDetect
    tasks_module.C3k2 = MedicalC3k2DCN
    tasks_module.MedicalDetect = MedicalDetect
    tasks_module.MedicalSimAM = MedicalSimAM
    tasks_module.MedicalCBAM = MedicalCBAM
    tasks_module.MedicalDeformConv = MedicalDeformConv
    tasks_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    tasks_module.MedicalC3k2DCN = MedicalC3k2DCN
    tasks_module._biyesheji_custom_modules_patch = True


def _set_runtime_env_var(name: str, value: Any) -> None:
    if value is None:
        os.environ.pop(name, None)
        return
    os.environ[name] = str(value)


def _configure_runtime_feature_flags(prepared: dict[str, Any], dataset_meta: dict[str, Any]) -> None:
    _set_runtime_env_var("BIYESHEJI_TO_GRAY_P", prepared.get("to_gray_prob"))
    _set_runtime_env_var("BIYESHEJI_CLAHE_P", prepared.get("clahe_prob"))
    _set_runtime_env_var("BIYESHEJI_BRIGHTNESS_CONTRAST_P", prepared.get("brightness_contrast_prob"))
    _set_runtime_env_var("BIYESHEJI_GAMMA_P", prepared.get("gamma_prob"))
    _set_runtime_env_var("BIYESHEJI_GAUSS_NOISE_P", prepared.get("gauss_noise_prob"))
    _set_runtime_env_var("BIYESHEJI_IMAGE_COMPRESSION_P", prepared.get("image_compression_prob"))
    _set_runtime_env_var("BIYESHEJI_FOCAL_GAMMA", prepared.get("focal_gamma"))
    _set_runtime_env_var("BIYESHEJI_FOCAL_ALPHA", prepared.get("focal_alpha"))
    _set_runtime_env_var("BIYESHEJI_ROI_CROP", prepared.get("roi_crop") or dataset_meta.get("roi_crop"))
    _set_runtime_env_var("BIYESHEJI_ROI_CROP_P", prepared.get("roi_crop_prob") or dataset_meta.get("roi_crop_prob"))
    _set_runtime_env_var("BIYESHEJI_ROI_CROP_MARGIN", prepared.get("roi_crop_margin") or dataset_meta.get("roi_crop_margin"))
    _set_runtime_env_var(
        "BIYESHEJI_ROI_MIN_AREA_RATIO", prepared.get("roi_min_area_ratio") or dataset_meta.get("roi_min_area_ratio")
    )
    _set_runtime_env_var("BIYESHEJI_CIOU_TOP_WEIGHT", prepared.get("ciou_top_weight"))
    _set_runtime_env_var("BIYESHEJI_CIOU_BOTTOM_WEIGHT", prepared.get("ciou_bottom_weight"))
    _set_runtime_env_var("BIYESHEJI_CIOU_LEFT_WEIGHT", prepared.get("ciou_left_weight"))
    _set_runtime_env_var("BIYESHEJI_CIOU_RIGHT_WEIGHT", prepared.get("ciou_right_weight"))
    _set_runtime_env_var("BIYESHEJI_ENABLE_DCNV2", prepared.get("enable_dcnv2"))
    _patch_ultralytics_custom_modules()
    _patch_ultralytics_albumentations()
    _patch_ultralytics_detection_loss()


def _hash_config(config: dict[str, Any]) -> str:
    raw = json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _memory_template() -> str:
    return """# 训练记忆

## 使用约定
- 每次运行训练前，先读取本文件，再开始新的实验。
- 每次训练开始和结束后，都要把关键信息写回这里。
- 每次训练记录同步保存到本地 git 仓库，只跟踪文本记录，不跟踪大体积权重文件。

## 当前状态
- 项目目录：E:\\biyesheji
- 数据集：E:\\biyesheji\\datasets\\yolo_detection_dataset_v1\\data.yaml
- 当前基座模型：E:\\biyesheji\\models\\yolo26\\yolo26l.pt
- 历史 runs 已丢失，当前改为从预训练基座重新训练并保留可追溯记录。

## 已完成工作
- 重建 train_yolo_detection_v1.py
- 修复控制台 UTF-8 与 ASCII 进度条
- 加入训练 manifest 与 summary 记录
- 重新建立 E:\\biyesheji\\runs 目录

## 训练记录
"""


def _ensure_memory_file() -> None:
    if not MEMORY_PATH.exists():
        _write_text(MEMORY_PATH, _memory_template())


def _read_memory_text() -> str:
    _ensure_memory_file()
    text = MEMORY_PATH.read_text(encoding="utf-8")
    print(
        json.dumps(
            {
                "stage": "load_memory",
                "memory_file": str(MEMORY_PATH),
                "memory_chars": len(text),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return text


def _append_memory_entry(
    *,
    prepared: dict[str, Any],
    stage: str,
    model_source: str,
    save_dir: Path,
    summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    _ensure_memory_file()
    lines = [
        f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {stage}",
        f"- run_name: {prepared['name']}",
        f"- save_dir: {save_dir}",
        f"- iteration_label: {prepared['iteration_label']}",
        f"- profile: {prepared['profile']}",
        f"- resolved_model_source: {model_source}",
        f"- data: {prepared['data']}",
        f"- epochs/imgsz/batch: {prepared['epochs']} / {prepared['imgsz']} / {prepared['batch']}",
        f"- lr0/lrf/weight_decay: {prepared['lr0']} / {prepared['lrf']} / {prepared['weight_decay']}",
        f"- box/cls/dfl: {prepared['box']} / {prepared['cls']} / {prepared['dfl']}",
    ]
    if prepared.get("parent_run_name"):
        lines.append(f"- parent_run_name: {prepared['parent_run_name']}")
    if prepared.get("parent_checkpoint"):
        lines.append(f"- parent_checkpoint: {prepared['parent_checkpoint']}")
    if summary is not None:
        lines.append(f"- metric: {summary.get('metric')}")
        lines.append(f"- best_path: {summary.get('best_path')}")
    if error:
        lines.append(f"- error: {error}")
    with MEMORY_PATH.open("a", encoding="utf-8") as file:
        file.write("\n" + "\n".join(lines) + "\n")


def _run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"git {' '.join(args)} failed")
    return result


def _ensure_local_git_repo(project_root: Path) -> None:
    if not (project_root / ".git").exists():
        _run_git(["init"], cwd=project_root)
    _run_git(["config", "user.name", "biyesheji-local"], cwd=project_root)
    _run_git(["config", "user.email", "local@biyesheji.local"], cwd=project_root)


def _git_commit_training_record(
    *,
    prepared: dict[str, Any],
    save_dir: Path,
    stage: str,
) -> None:
    try:
        _ensure_local_git_repo(PROJECT_ROOT)
        tracked_paths = [
            PROJECT_ROOT / ".gitignore",
            PROJECT_ROOT / "train_yolo_detection_v1.py",
            MEMORY_PATH,
            save_dir / "args.yaml",
            save_dir / "results.csv",
            save_dir / "experiment_manifest.json",
            save_dir / "evaluation_summary.json",
            save_dir / "experiment_summary.json",
        ]
        if prepared.get("model_cfg"):
            tracked_paths.append(Path(str(prepared["model_cfg"])))
        existing_paths = [path for path in tracked_paths if path.exists()]
        if not existing_paths:
            return
        rel_paths = [str(path.relative_to(PROJECT_ROOT)) for path in existing_paths]
        _run_git(["add", "-f", "--", *rel_paths], cwd=PROJECT_ROOT)
        status = _run_git(["status", "--short", "--", *rel_paths], cwd=PROJECT_ROOT, check=False)
        if not status.stdout.strip():
            return
        _run_git(
            ["commit", "-m", f"train-record: {prepared['name']} {stage}"],
            cwd=PROJECT_ROOT,
        )
    except RuntimeError as exc:
        print(
            json.dumps(
                {
                    "stage": "git_commit_skipped",
                    "name": prepared["name"],
                    "reason": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return


def _resolve_model_path(prepared: dict[str, Any]) -> tuple[str, str]:
    candidates = [
        str(prepared["model"]),
        str(prepared["fallback_model"]),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            source = "resume_weights" if candidate == str(prepared["model"]) else "base_pretrained"
            return candidate, source
        candidate_text = str(candidate).strip()
        if candidate_text and "\\" not in candidate_text and "/" not in candidate_text and ":" not in candidate_text:
            source = "named_pretrained" if candidate == str(prepared["model"]) else "named_fallback"
            return candidate_text, source
    raise FileNotFoundError(f"未找到可用模型权重: {candidates}")


def _resolve_resume_checkpoint(prepared: dict[str, Any]) -> Path:
    explicit_path = prepared.get("resume_checkpoint")
    if explicit_path:
        checkpoint_path = Path(str(explicit_path))
    else:
        checkpoint_path = Path(str(prepared["project"])) / str(prepared["name"]) / "weights" / "last.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"未找到可续训的 last.pt: {checkpoint_path}")
    return checkpoint_path


def _read_dataset_meta(data_yaml: str) -> dict[str, Any]:
    data_yaml_path = Path(data_yaml)
    with data_yaml_path.open("r", encoding="utf-8") as file:
        data_cfg = yaml.safe_load(file) or {}
    return {
        "data_yaml": str(data_yaml_path),
        "path": str(data_cfg.get("path", data_yaml_path.parent)),
        "train": data_cfg.get("train"),
        "val": data_cfg.get("val"),
        "test": data_cfg.get("test"),
        "nc": data_cfg.get("nc"),
        "names": data_cfg.get("names"),
        "roi_crop": data_cfg.get("roi_crop", False),
        "roi_crop_prob": data_cfg.get("roi_crop_prob", 0.0),
        "roi_crop_margin": data_cfg.get("roi_crop_margin", 0.08),
        "roi_min_area_ratio": data_cfg.get("roi_min_area_ratio", 0.35),
    }


def _profile_overrides() -> dict[str, dict[str, Any]]:
    return {
        "legacy_default": {},
        "medical_strong_baseline": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "imgsz": 896,
            "batch": 8,
            "epochs": 60,
            "patience": 20,
            "plots": False,
            "save_json": False,
            "lr0": 1.0e-04,
            "lrf": 0.08,
            "weight_decay": 0.001,
            "warmup_epochs": 1.5,
            "box": 6.8,
            "cls": 1.2,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.12,
            "mosaic": 0.2,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.03,
            "close_mosaic": 12,
        },
        "medical_strong_baseline_v2": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
            "imgsz": 1024,
            "batch": 7,
            "epochs": 72,
            "patience": 20,
            "plots": False,
            "save_json": False,
            "lr0": 5.0e-04,
            "lrf": 0.12,
            "weight_decay": 0.001,
            "warmup_epochs": 2.0,
            "box": 6.8,
            "cls": 1.15,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.12,
            "mosaic": 0.15,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.03,
            "close_mosaic": 10,
        },
        "medical_v1_best_refine": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
            "imgsz": 1024,
            "batch": 7,
            "epochs": 24,
            "patience": 10,
            "plots": False,
            "save_json": False,
            "lr0": 1.5e-04,
            "lrf": 0.2,
            "weight_decay": 0.001,
            "warmup_epochs": 1.0,
            "box": 6.8,
            "cls": 1.05,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.05,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.02,
            "close_mosaic": 3,
        },
        "medical_full_data_refine": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
            "imgsz": 1024,
            "batch": 6,
            "epochs": 24,
            "patience": 12,
            "plots": False,
            "save_json": False,
            "lr0": 6.0e-05,
            "lrf": 0.06,
            "weight_decay": 0.001,
            "warmup_epochs": 1.0,
            "box": 6.8,
            "cls": 1.2,
            "dfl": 2.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.1,
            "mosaic": 0.1,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.02,
            "close_mosaic": 6,
        },
        "medical_speed_baseline": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "imgsz": 768,
            "batch": 10,
            "epochs": 48,
            "patience": 16,
            "plots": False,
            "save_json": False,
            "lr0": 1.2e-04,
            "lrf": 0.1,
            "weight_decay": 0.0008,
            "warmup_epochs": 1.0,
            "box": 6.4,
            "cls": 1.15,
            "dfl": 1.9,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.1,
            "mosaic": 0.15,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.02,
            "close_mosaic": 10,
        },
        "medical_yolo11s_hybrid_subset": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": "yolo11s.pt",
            "fallback_model": "yolo11s.pt",
            "imgsz": 640,
            "batch": 8,
            "epochs": 36,
            "patience": 12,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 10,
            "multi_scale": 0.0,
            "lr0": 2.0e-04,
            "lrf": 0.12,
            "weight_decay": 0.0008,
            "warmup_epochs": 1.0,
            "box": 7.2,
            "cls": 1.0,
            "dfl": 2.3,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.1,
            "mosaic": 0.1,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.02,
            "close_mosaic": 6,
            "iteration_label": "yolo11s_medical_hybrid_subset",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_hybrid_strategy": "yolo11s_backbone_plus_transformer_attention_like_blocks",
                "parameter_efficient_tuning": "freeze_10_layers_instead_of_lora",
                "dcm_pipeline_status": "reuse_existing_jpg_detection_dataset",
            },
        },
        "medical_yolo11s_xray_safe_subset": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": "yolo11s.pt",
            "fallback_model": "yolo11s.pt",
            "imgsz": 768,
            "batch": 6,
            "epochs": 40,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 8,
            "multi_scale": 0.25,
            "lr0": 1.5e-04,
            "lrf": 0.08,
            "weight_decay": 0.0005,
            "warmup_epochs": 1.0,
            "box": 7.0,
            "cls": 0.9,
            "dfl": 2.4,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.05,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "iteration_label": "yolo11s_xray_safe_subset",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_hybrid_strategy": "xray_safe_augmentation_plus_yolo11s_pretrained",
                "parameter_efficient_tuning": "freeze_8_layers_bce_recovery",
                "color_augmentation": "disabled_for_grayscale_xray",
            },
        },
        "medical_yolo11s_hybrid_refine_896": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_medical_hybrid_subset_20260406_r1\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "imgsz": 896,
            "batch": 4,
            "epochs": 20,
            "patience": 6,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": None,
            "multi_scale": 0.0,
            "lr0": 6.0e-05,
            "lrf": 0.02,
            "weight_decay": 0.0005,
            "warmup_epochs": 0.5,
            "box": 7.6,
            "cls": 0.85,
            "dfl": 2.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.0,
            "scale": 0.05,
            "mosaic": 0.0,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "rect": True,
            "iteration_label": "yolo11s_hybrid_refine_896",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_hybrid_strategy": "two_stage_refine_from_best_checkpoint",
                "parameter_efficient_tuning": "full_finetune_low_lr",
                "augmentation_policy": "high_res_low_augmentation_refine",
            },
        },
        "medical_yolo11s_preproc_clahe_subset": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": "yolo11s.pt",
            "fallback_model": "yolo11s.pt",
            "imgsz": 768,
            "batch": 3,
            "epochs": 42,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 8,
            "multi_scale": 0.3,
            "lr0": 1.5e-04,
            "lrf": 0.08,
            "weight_decay": 0.0005,
            "warmup_epochs": 1.0,
            "box": 7.1,
            "cls": 0.95,
            "dfl": 2.4,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.12,
            "mosaic": 0.18,
            "mixup": 0.08,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "to_gray_prob": 0.0,
            "clahe_prob": 0.2,
            "brightness_contrast_prob": 0.25,
            "gamma_prob": 0.1,
            "gauss_noise_prob": 0.12,
            "image_compression_prob": 0.02,
            "iteration_label": "yolo11s_preproc_clahe_subset",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_preprocess_strategy": "clahe_plus_brightness_contrast_noise",
                "dcm_pipeline_status": "raw_dcm_not_found_reuse_existing_jpg_dataset",
                "aspect_ratio_policy": "native_letterbox_padding_with_multiscale",
            },
        },
        "medical_yolo11s_cbam_c3k2_subset": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": "yolo11s.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_cbam_medical.yaml",
            "pretrained_weights": "yolo11s.pt",
            "imgsz": 640,
            "batch": 2,
            "epochs": 44,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 6,
            "multi_scale": 0.2,
            "lr0": 1.3e-04,
            "lrf": 0.08,
            "weight_decay": 0.0006,
            "warmup_epochs": 1.0,
            "box": 7.2,
            "cls": 0.95,
            "dfl": 2.4,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.1,
            "mosaic": 0.12,
            "mixup": 0.04,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "to_gray_prob": 0.0,
            "clahe_prob": 0.08,
            "brightness_contrast_prob": 0.12,
            "gamma_prob": 0.05,
            "gauss_noise_prob": 0.06,
            "image_compression_prob": 0.02,
            "iteration_label": "yolo11s_cbam_c3k2_subset",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_hybrid_strategy": "custom_yolo11s_c3k2_cbam_c2psa",
                "deformable_conv_status": "dcnv2_not_available_use_cbam_attention_fallback",
                "pretrained_bootstrap": "partial_weight_transfer_from_yolo11s",
            },
        },
        "medical_yolo11s_focal_peft_subset": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_medical_hybrid_subset_20260406_r1\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "imgsz": 768,
            "batch": 3,
            "epochs": 36,
            "patience": 8,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 12,
            "multi_scale": 0.2,
            "lr0": 1.5e-04,
            "lrf": 0.08,
            "weight_decay": 0.0004,
            "warmup_epochs": 1.0,
            "box": 7.4,
            "cls": 1.0,
            "dfl": 2.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.08,
            "mixup": 0.02,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "to_gray_prob": 0.0,
            "clahe_prob": 0.06,
            "brightness_contrast_prob": 0.1,
            "gamma_prob": 0.05,
            "gauss_noise_prob": 0.04,
            "image_compression_prob": 0.01,
            "focal_gamma": 1.5,
            "focal_alpha": 0.25,
            "parent_run_name": "yolo11s_medical_hybrid_subset_20260406_r1",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_medical_hybrid_subset_20260406_r1\weights\best.pt",
            "iteration_label": "yolo11s_focal_peft_subset",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "loss_strategy": "focal_cls_plus_dfl_ciou",
                "parameter_efficient_tuning": "freeze_12_layers_as_lora_approximation",
                "scheduler_strategy": "cosine_with_warmup_and_early_stop",
            },
        },
        "medical_yolo11s_xray_safe_decoupled_simam": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_simam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "imgsz": 768,
            "batch": 8,
            "epochs": 12,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 8,
            "amp": False,
            "multi_scale": 0.0,
            "lr0": 5.0e-05,
            "lrf": 0.01,
            "weight_decay": 0.0005,
            "warmup_epochs": 2.0,
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.0,
            "box": 7.5,
            "cls": 0.6,
            "dfl": 1.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.05,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "clahe_prob": 0.25,
            "focal_gamma": 0.0,
            "focal_alpha": 0.25,
            "roi_crop": True,
            "roi_crop_prob": 1.0,
            "roi_crop_margin": 0.08,
            "roi_min_area_ratio": 0.35,
            "ciou_top_weight": 1.2,
            "ciou_bottom_weight": 0.95,
            "ciou_left_weight": 1.05,
            "ciou_right_weight": 1.05,
            "enable_dcnv2": True,
            "parent_run_name": "yolo11s_xray_safe_subset_20260406_r2",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "iteration_label": "yolo11s_xray_safe_decoupled_simam",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_attention_strategy": "simam_backbone_plus_decoupled_medical_detect_head",
                "loss_strategy": "focal_cls_plus_dfl_ciou",
                "parameter_efficient_tuning": "freeze_8_layers",
            },
        },
        "medical_yolo11s_xray_safe_decoupled_simam_fixed": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_simam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "imgsz": 768,
            "batch": 6,
            "epochs": 12,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 6,
            "amp": False,
            "multi_scale": 0.0,
            "lr0": 8.0e-05,
            "lrf": 0.01,
            "weight_decay": 0.0005,
            "warmup_epochs": 3.0,
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.0,
            "box": 7.5,
            "cls": 0.65,
            "dfl": 1.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.05,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "clahe_prob": 0.25,
            "focal_gamma": 0.0,
            "focal_alpha": 0.25,
            "roi_crop": True,
            "roi_crop_prob": 1.0,
            "roi_crop_margin": 0.08,
            "roi_min_area_ratio": 0.35,
            "ciou_top_weight": 1.2,
            "ciou_bottom_weight": 0.95,
            "ciou_left_weight": 1.05,
            "ciou_right_weight": 1.05,
            "enable_dcnv2": True,
            "parent_run_name": "yolo11s_xray_safe_subset_20260406_r2",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "iteration_label": "yolo11s_xray_safe_decoupled_simam_fixed",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_attention_strategy": "simam_backbone_plus_decoupled_medical_detect_head",
                "loss_strategy": "bce_cls_plus_dfl_ciou",
                "parameter_efficient_tuning": "freeze_6_layers_from_xray_safe_best",
                "pretrained_bootstrap": "partial_weight_transfer_from_xray_safe_best",
            },
        },
        "medical_yolo11s_xray_safe_decoupled_simam_fixed_r2": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_simam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "imgsz": 768,
            "batch": 6,
            "epochs": 12,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 4,
            "amp": False,
            "multi_scale": 0.0,
            "lr0": 1.2e-04,
            "lrf": 0.01,
            "weight_decay": 0.0005,
            "warmup_epochs": 3.0,
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.1,
            "box": 7.5,
            "cls": 0.75,
            "dfl": 1.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.05,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "clahe_prob": 0.25,
            "focal_gamma": 0.0,
            "focal_alpha": 0.25,
            "roi_crop": True,
            "roi_crop_prob": 1.0,
            "roi_crop_margin": 0.08,
            "roi_min_area_ratio": 0.35,
            "ciou_top_weight": 1.2,
            "ciou_bottom_weight": 0.95,
            "ciou_left_weight": 1.05,
            "ciou_right_weight": 1.05,
            "enable_dcnv2": True,
            "parent_run_name": "yolo11s_xray_safe_subset_20260406_r2",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "iteration_label": "yolo11s_xray_safe_decoupled_simam_fixed_r2",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_attention_strategy": "simam_backbone_plus_decoupled_medical_detect_head",
                "loss_strategy": "bce_cls_plus_dfl_ciou",
                "parameter_efficient_tuning": "freeze_4_layers_from_xray_safe_best",
                "pretrained_bootstrap": "partial_weight_transfer_from_xray_safe_best",
            },
        },
        "medical_yolo11s_xray_safe_decoupled_simam_fixed_r3": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_simam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "imgsz": 768,
            "batch": 6,
            "epochs": 30,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 6,
            "amp": True,
            "multi_scale": 0.0,
            "lr0": 0.0001,
            "lrf": 0.01,
            "weight_decay": 0.0005,
            "warmup_epochs": 3.0,
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.0,
            "box": 7.5,
            "cls": 0.65,
            "dfl": 1.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.05,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "clahe_prob": 0.25,
            "focal_gamma": 0.0,
            "focal_alpha": 0.25,
            "roi_crop": True,
            "roi_crop_prob": 1.0,
            "roi_crop_margin": 0.08,
            "roi_min_area_ratio": 0.35,
            "ciou_top_weight": 1.2,
            "ciou_bottom_weight": 0.95,
            "ciou_left_weight": 1.05,
            "ciou_right_weight": 1.05,
            "enable_dcnv2": True,
            "parent_run_name": "yolo11s_xray_safe_subset_20260406_r2",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "resume_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "iteration_label": "yolo11s_xray_safe_decoupled_simam_fixed_r3",
            "resume": True,
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_attention_strategy": "simam_backbone_plus_decoupled_medical_detect_head",
                "loss_strategy": "bce_cls_plus_dfl_ciou",
                "parameter_efficient_tuning": "freeze_6_layers_from_xray_safe_best",
                "pretrained_bootstrap": "partial_weight_transfer_from_xray_safe_best",
            },
        },
        "medical_yolo11s_hybrid_refine_896_decoupled_simam": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_hybrid_refine_896_20260406_r1\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_simam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_hybrid_refine_896_20260406_r1\weights\best.pt",
            "imgsz": 896,
            "batch": 6,
            "epochs": 20,
            "patience": 6,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": None,
            "multi_scale": 0.0,
            "lr0": 4.0e-05,
            "lrf": 0.02,
            "weight_decay": 0.0005,
            "warmup_epochs": 0.5,
            "box": 7.6,
            "cls": 0.85,
            "dfl": 2.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.0,
            "scale": 0.05,
            "mosaic": 0.0,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "rect": True,
            "focal_gamma": 2.0,
            "focal_alpha": 0.25,
            "parent_run_name": "yolo11s_hybrid_refine_896_20260406_r1",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_hybrid_refine_896_20260406_r1\weights\best.pt",
            "iteration_label": "yolo11s_hybrid_refine_896_decoupled_simam",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_attention_strategy": "simam_backbone_plus_decoupled_medical_detect_head",
                "loss_strategy": "focal_cls_plus_dfl_ciou",
                "augmentation_policy": "high_res_low_augmentation_refine",
            },
        },
        "medical_yolo11s_preproc_clahe_decoupled_simam": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_preproc_clahe_subset_20260406_r1\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_simam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_preproc_clahe_subset_20260406_r1\weights\best.pt",
            "imgsz": 768,
            "batch": 5,
            "epochs": 42,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 8,
            "multi_scale": 0.3,
            "lr0": 1.5e-04,
            "lrf": 0.08,
            "weight_decay": 0.0005,
            "warmup_epochs": 1.0,
            "box": 7.1,
            "cls": 0.95,
            "dfl": 2.4,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.12,
            "mosaic": 0.18,
            "mixup": 0.08,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "to_gray_prob": 0.0,
            "clahe_prob": 0.25,
            "brightness_contrast_prob": 0.3,
            "gamma_prob": 0.1,
            "gauss_noise_prob": 0.12,
            "image_compression_prob": 0.02,
            "focal_gamma": 2.0,
            "focal_alpha": 0.25,
            "parent_run_name": "yolo11s_preproc_clahe_subset_20260406_r1",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_preproc_clahe_subset_20260406_r1\weights\best.pt",
            "iteration_label": "yolo11s_preproc_clahe_decoupled_simam",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_attention_strategy": "simam_backbone_plus_decoupled_medical_detect_head",
                "medical_preprocess_strategy": "clahe_plus_brightness_contrast_noise",
                "loss_strategy": "focal_cls_plus_dfl_ciou",
            },
        },
        "medical_yolo11s_focal_peft_decoupled_simam": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_simam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "imgsz": 768,
            "batch": 5,
            "epochs": 36,
            "patience": 8,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 14,
            "multi_scale": 0.2,
            "lr0": 1.5e-04,
            "lrf": 0.08,
            "weight_decay": 0.0004,
            "warmup_epochs": 1.0,
            "box": 7.4,
            "cls": 1.0,
            "dfl": 2.5,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.005,
            "scale": 0.08,
            "mosaic": 0.08,
            "mixup": 0.02,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "to_gray_prob": 0.0,
            "clahe_prob": 0.06,
            "brightness_contrast_prob": 0.1,
            "gamma_prob": 0.05,
            "gauss_noise_prob": 0.04,
            "image_compression_prob": 0.01,
            "focal_gamma": 2.0,
            "focal_alpha": 0.25,
            "parent_run_name": "yolo11s_xray_safe_subset_20260406_r2",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "iteration_label": "yolo11s_focal_peft_decoupled_simam",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_attention_strategy": "simam_backbone_plus_decoupled_medical_detect_head",
                "loss_strategy": "focal_cls_plus_dfl_ciou",
                "parameter_efficient_tuning": "freeze_14_layers_from_xray_safe_best",
                "scheduler_strategy": "cosine_with_warmup_and_early_stop",
            },
        },
        "medical_yolo11s_cbam_c3k2_decoupled_head": {
            "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml",
            "model": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "fallback_model": "yolo11s.pt",
            "model_cfg": r"E:\biyesheji\yolo11s_cbam_medical.yaml",
            "pretrained_weights": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "imgsz": 640,
            "batch": 2,
            "epochs": 44,
            "patience": 10,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "fraction": 1.0,
            "freeze": 6,
            "multi_scale": 0.2,
            "lr0": 1.3e-04,
            "lrf": 0.08,
            "weight_decay": 0.0006,
            "warmup_epochs": 1.0,
            "box": 7.2,
            "cls": 0.95,
            "dfl": 2.4,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.01,
            "scale": 0.1,
            "mosaic": 0.12,
            "mixup": 0.04,
            "copy_paste": 0.0,
            "fliplr": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "to_gray_prob": 0.0,
            "clahe_prob": 0.08,
            "brightness_contrast_prob": 0.12,
            "gamma_prob": 0.05,
            "gauss_noise_prob": 0.06,
            "image_compression_prob": 0.02,
            "focal_gamma": 2.0,
            "focal_alpha": 0.25,
            "parent_run_name": "yolo11s_xray_safe_subset_20260406_r2",
            "parent_checkpoint": r"E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2\weights\best.pt",
            "iteration_label": "yolo11s_cbam_c3k2_decoupled_head",
            "advanced_flags": {
                "utf8_console": True,
                "ascii_progress_bar": True,
                "csv_retry_patch": True,
                "automatic_weight_fallback": True,
                "full_manifest_logging": True,
                "medical_hybrid_strategy": "custom_yolo11s_c3k2_cbam_c2psa_with_decoupled_medical_detect_head",
                "loss_strategy": "focal_cls_plus_dfl_ciou",
                "pretrained_bootstrap": "partial_weight_transfer_from_xray_safe_best",
            },
        },
    }


def _apply_profile_overrides(prepared: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    profiles = _profile_overrides()
    profile = str(prepared.get("profile", "legacy_default"))
    if profile not in profiles:
        raise ValueError(f"未知 profile: {profile}，可选值: {sorted(profiles)}")
    merged = dict(prepared)
    merged.update(profiles[profile])
    if overrides:
        merged.update(overrides)
    return merged


def _coerce_cache_value(value: Any) -> bool | str:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"", "0", "false", "none", "null", "off", "no"}:
        return False
    if text in {"1", "true", "on", "yes"}:
        return True
    return str(value)


def _run_post_training_evaluations(best_path: Path, prepared: dict[str, Any]) -> dict[str, Any]:
    if not prepared["final_eval"]:
        return {}
    evaluation_summary: dict[str, Any] = {}
    model = YOLO(str(best_path))
    for split in prepared["final_eval_splits"]:
        results = model.val(
            data=str(prepared["data"]),
            split=str(split),
            imgsz=int(prepared["imgsz"]),
            batch=int(prepared["batch"]),
            device=str(prepared["device"]),
            workers=int(prepared["workers"]),
            conf=float(prepared["eval_conf"]),
            iou=float(prepared["eval_iou"]),
            save_json=True,
            plots=False,
            rect=True,
            verbose=True,
        )
        evaluation_summary[str(split)] = {
            "metric": _extract_metric(results),
            "results_dict": dict(getattr(results, "results_dict", {}) or {}),
        }
    return evaluation_summary


def _default_train_config() -> dict[str, Any]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return {
        "data": r"E:\biyesheji\datasets\yolo_detection_dataset_v1\data.yaml",
        "model": r"E:\biyesheji\runs\detect\train_v1_gp_opt_20260329_111056_final_continue52\weights\best.pt",
        "fallback_model": r"E:\biyesheji\models\yolo26\yolo26l.pt",
        "project": r"E:\biyesheji\runs\detect",
        "name": f"train_v1_from_scratch_currentparams_{timestamp}",
        "profile": "legacy_default",
        "iteration_label": "baseline",
        "parent_run_name": None,
        "parent_checkpoint": None,
        "device": "0",
        "workers": 8,
        "imgsz": 1024,
        "batch": 7,
        "seed": 42,
        "patience": 18,
        "cache": "disk",
        "plots": True,
        "epochs": 36,
        "fraction": 1.0,
        "optimizer": "AdamW",
        "cos_lr": True,
        "close_mosaic": 8,
        "freeze": None,
        "amp": True,
        "multi_scale": 0.0,
        "save_json": True,
        "exist_ok": True,
        "deterministic": True,
        "lr0": 7.5e-05,
        "lrf": 0.12,
        "weight_decay": 0.0015,
        "warmup_epochs": 0.5,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "box": 6.3,
        "cls": 1.05,
        "dfl": 2.15,
        "hsv_h": 0.012,
        "hsv_s": 0.45,
        "hsv_v": 0.12,
        "degrees": 0.2,
        "translate": 0.02,
        "scale": 0.18,
        "mosaic": 0.35,
        "mixup": 0.04,
        "copy_paste": 0.02,
        "fliplr": 0.08,
        "erasing": 0.0,
        "auto_augment": "randaugment",
        "to_gray_prob": 0.01,
        "clahe_prob": 0.01,
        "brightness_contrast_prob": 0.0,
        "gamma_prob": 0.0,
        "gauss_noise_prob": 0.0,
        "image_compression_prob": 0.0,
        "focal_gamma": 0.0,
        "focal_alpha": 0.25,
        "roi_crop": False,
        "roi_crop_prob": 0.0,
        "roi_crop_margin": 0.08,
        "roi_min_area_ratio": 0.35,
        "ciou_top_weight": 1.0,
        "ciou_bottom_weight": 1.0,
        "ciou_left_weight": 1.0,
        "ciou_right_weight": 1.0,
        "enable_dcnv2": False,
        "model_cfg": None,
        "pretrained_weights": None,
        "single_cls": False,
        "rect": False,
        "val": True,
        "save": True,
        "resume": False,
        "resume_checkpoint": None,
        "final_eval": True,
        "final_eval_splits": ["val", "test"],
        "eval_conf": 0.001,
        "eval_iou": 0.6,
        "advanced_flags": {
            "utf8_console": True,
            "ascii_progress_bar": True,
            "csv_retry_patch": True,
            "automatic_weight_fallback": True,
            "full_manifest_logging": True,
        },
    }


def run_training_experiment(config: dict[str, Any] | None = None) -> dict[str, Any]:
    _configure_console_output()
    _patch_ultralytics_csv_write_retry()
    prepared = _default_train_config()
    if config and "profile" in config:
        prepared["profile"] = config["profile"]
    prepared = _apply_profile_overrides(prepared)
    if config:
        prepared.update(config)

    _read_memory_text()
    resume_mode = bool(prepared["resume"])
    if resume_mode:
        resume_checkpoint = _resolve_resume_checkpoint(prepared)
        model_path = str(resume_checkpoint)
        model_source = "resume_last_checkpoint"
    else:
        model_path, model_source = _resolve_model_path(prepared)
    save_dir = Path(str(prepared["project"])) / str(prepared["name"])
    save_dir.mkdir(parents=True, exist_ok=True)

    dataset_meta = _read_dataset_meta(str(prepared["data"]))
    manifest = {
        "mode": "detection_train",
        "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": _hash_config(prepared),
        "model_source": model_source,
        "resolved_model": model_path,
        "requested_model": prepared["model"],
        "fallback_model": prepared["fallback_model"],
        "resume": resume_mode,
        "resume_checkpoint": model_path if resume_mode else None,
        "iteration_label": prepared["iteration_label"],
        "parent_run_name": prepared["parent_run_name"],
        "parent_checkpoint": prepared["parent_checkpoint"],
        "profile": prepared["profile"],
        "project": prepared["project"],
        "name": prepared["name"],
        "dataset": dataset_meta,
        "hyperparameters": {
            key: prepared[key]
            for key in (
                "epochs",
                "fraction",
                "imgsz",
                "batch",
                "workers",
                "patience",
                "cache",
                "optimizer",
                "cos_lr",
                "close_mosaic",
                "freeze",
                "amp",
                "multi_scale",
                "lr0",
                "lrf",
                "weight_decay",
                "warmup_epochs",
                "warmup_momentum",
                "warmup_bias_lr",
                "box",
                "cls",
                "dfl",
                "hsv_h",
                "hsv_s",
                "hsv_v",
                "degrees",
                "translate",
                "scale",
                "mosaic",
                "mixup",
                "copy_paste",
                "fliplr",
                "erasing",
                "auto_augment",
                "to_gray_prob",
                "clahe_prob",
                "brightness_contrast_prob",
                "gamma_prob",
                "gauss_noise_prob",
                "image_compression_prob",
                "focal_gamma",
                "focal_alpha",
                "roi_crop",
                "roi_crop_prob",
                "roi_crop_margin",
                "roi_min_area_ratio",
                "ciou_top_weight",
                "ciou_bottom_weight",
                "ciou_left_weight",
                "ciou_right_weight",
                "enable_dcnv2",
                "model_cfg",
                "pretrained_weights",
                "resume",
                "final_eval",
                "final_eval_splits",
                "eval_conf",
                "eval_iou",
            )
        },
        "advanced_flags": prepared["advanced_flags"],
    }
    _write_json(save_dir / "experiment_manifest.json", manifest)
    _append_memory_entry(
        prepared=prepared,
        stage="training_started",
        model_source=model_source,
        save_dir=save_dir,
    )
    _git_commit_training_record(
        prepared=prepared,
        save_dir=save_dir,
        stage="started",
    )
    print(json.dumps({"stage": "launch_train", "name": prepared["name"], "model_source": model_source, "model": model_path}, ensure_ascii=False), flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)

    _configure_runtime_feature_flags(prepared, dataset_meta)
    if prepared.get("model_cfg") and not resume_mode:
        model = YOLO(str(prepared["model_cfg"]))
        bootstrap_weights = str(prepared.get("pretrained_weights") or model_path)
        model.load(bootstrap_weights)
        model_path = bootstrap_weights
        model_source = f"{model_source}_with_custom_cfg"
    else:
        model = YOLO(model_path)
    train_kwargs = {
        "data": str(prepared["data"]),
        "epochs": int(prepared["epochs"]),
        "imgsz": int(prepared["imgsz"]),
        "batch": int(prepared["batch"]),
        "device": str(prepared["device"]),
        "workers": int(prepared["workers"]),
        "project": str(prepared["project"]),
        "name": str(prepared["name"]),
        "optimizer": str(prepared["optimizer"]),
        "cos_lr": bool(prepared["cos_lr"]),
        "patience": int(prepared["patience"]),
        "seed": int(prepared["seed"]),
        "deterministic": bool(prepared["deterministic"]),
        "pretrained": bool(prepared.get("pretrained_weights") or not prepared.get("model_cfg")),
        "exist_ok": bool(prepared["exist_ok"]),
        "amp": bool(prepared["amp"]),
        "cache": _coerce_cache_value(prepared["cache"]),
        "close_mosaic": int(prepared["close_mosaic"]),
        "plots": bool(prepared["plots"]),
        "save": bool(prepared["save"]),
        "save_json": bool(prepared["save_json"]),
        "val": bool(prepared["val"]),
        "multi_scale": float(prepared["multi_scale"]),
        "fraction": float(prepared["fraction"]),
        "erasing": float(prepared["erasing"]),
        "auto_augment": prepared["auto_augment"],
        "single_cls": bool(prepared["single_cls"]),
        "rect": bool(prepared["rect"]),
        "lr0": float(prepared["lr0"]),
        "lrf": float(prepared["lrf"]),
        "weight_decay": float(prepared["weight_decay"]),
        "warmup_epochs": float(prepared["warmup_epochs"]),
        "warmup_momentum": float(prepared["warmup_momentum"]),
        "warmup_bias_lr": float(prepared["warmup_bias_lr"]),
        "box": float(prepared["box"]),
        "cls": float(prepared["cls"]),
        "dfl": float(prepared["dfl"]),
        "hsv_h": float(prepared["hsv_h"]),
        "hsv_s": float(prepared["hsv_s"]),
        "hsv_v": float(prepared["hsv_v"]),
        "degrees": float(prepared["degrees"]),
        "translate": float(prepared["translate"]),
        "scale": float(prepared["scale"]),
        "mosaic": float(prepared["mosaic"]),
        "mixup": float(prepared["mixup"]),
        "copy_paste": float(prepared["copy_paste"]),
        "fliplr": float(prepared["fliplr"]),
    }
    if prepared["freeze"] is not None:
        train_kwargs["freeze"] = int(prepared["freeze"])
    if resume_mode:
        # Only pass resume=True to Ultralytics if we are literally resuming the same run name
        # If we are starting a NEW run (e.g. _r3) from an old run's best.pt, we MUST pass resume=False
        # so Ultralytics doesn't forcefully overwrite the old run's directory and ignore new hyperparameters.
        if str(prepared["name"]) == Path(model_path).parent.parent.name:
            train_kwargs["resume"] = True
        else:
            # We are doing a "pseudo-resume" (fine-tuning from weights but new name/hyperparams)
            train_kwargs["resume"] = False

    try:
        results = model.train(**train_kwargs)
        metric = _extract_metric(results)
        best_path = save_dir / "weights" / "best.pt"
        evaluation_summary = _run_post_training_evaluations(best_path, prepared)
        _write_json(save_dir / "evaluation_summary.json", evaluation_summary)
        summary = {
            "mode": "detection_train",
            "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": manifest["config_hash"],
            "run_name": prepared["name"],
            "save_dir": str(save_dir),
            "iteration_label": prepared["iteration_label"],
            "parent_run_name": prepared["parent_run_name"],
            "parent_checkpoint": prepared["parent_checkpoint"],
            "profile": prepared["profile"],
            "model_source": model_source,
            "resolved_model": model_path,
            "data": prepared["data"],
            "metric": metric,
            "evaluation_summary": evaluation_summary,
            "best_path": str(best_path),
            "last_path": str(save_dir / "weights" / "last.pt"),
        }
        _write_json(save_dir / "experiment_summary.json", summary)
        _append_memory_entry(
            prepared=prepared,
            stage="training_completed",
            model_source=model_source,
            save_dir=save_dir,
            summary=summary,
        )
        _git_commit_training_record(
            prepared=prepared,
            save_dir=save_dir,
            stage="completed",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    except Exception as exc:
        failure_summary = {
            "mode": "detection_train",
            "failed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "config_hash": manifest["config_hash"],
            "run_name": prepared["name"],
            "save_dir": str(save_dir),
            "iteration_label": prepared["iteration_label"],
            "parent_run_name": prepared["parent_run_name"],
            "parent_checkpoint": prepared["parent_checkpoint"],
            "model_source": model_source,
            "resolved_model": model_path,
            "data": prepared["data"],
            "error": str(exc),
        }
        _write_json(save_dir / "experiment_summary.json", failure_summary)
        _append_memory_entry(
            prepared=prepared,
            stage="training_failed",
            model_source=model_source,
            save_dir=save_dir,
            error=str(exc),
        )
        _git_commit_training_record(
            prepared=prepared,
            save_dir=save_dir,
            stage="failed",
        )
        raise


def main() -> None:
    defaults = _default_train_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=defaults["profile"])
    parser.add_argument("--resume", action="store_true", default=defaults["resume"])
    parser.add_argument("--resume-checkpoint", dest="resume_checkpoint", default=defaults["resume_checkpoint"])
    parser.add_argument("--data", default=defaults["data"])
    parser.add_argument("--model", default=defaults["model"])
    parser.add_argument("--fallback-model", dest="fallback_model", default=defaults["fallback_model"])
    parser.add_argument("--project", default=defaults["project"])
    parser.add_argument("--name", default=defaults["name"])
    parser.add_argument("--iteration-label", dest="iteration_label", default=defaults["iteration_label"])
    parser.add_argument("--parent-run-name", dest="parent_run_name", default=defaults["parent_run_name"])
    parser.add_argument("--parent-checkpoint", dest="parent_checkpoint", default=defaults["parent_checkpoint"])
    parser.add_argument("--device", default=defaults["device"])
    parser.add_argument("--workers", type=int, default=defaults["workers"])
    parser.add_argument("--imgsz", type=int, default=defaults["imgsz"])
    parser.add_argument("--batch", type=int, default=defaults["batch"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--patience", type=int, default=defaults["patience"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--close-mosaic", dest="close_mosaic", type=int, default=defaults["close_mosaic"])
    parser.add_argument("--cache", default=defaults["cache"])
    parser.add_argument("--amp", dest="amp", action="store_true", default=defaults["amp"])
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--multi-scale", dest="multi_scale", type=float, default=defaults["multi_scale"])
    parser.add_argument("--fraction", type=float, default=defaults["fraction"])
    parser.add_argument("--lr0", type=float, default=defaults["lr0"])
    parser.add_argument("--lrf", type=float, default=defaults["lrf"])
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=defaults["weight_decay"])
    parser.add_argument("--warmup-epochs", dest="warmup_epochs", type=float, default=defaults["warmup_epochs"])
    parser.add_argument("--box", type=float, default=defaults["box"])
    parser.add_argument("--cls", type=float, default=defaults["cls"])
    parser.add_argument("--dfl", type=float, default=defaults["dfl"])
    parser.add_argument("--hsv-h", dest="hsv_h", type=float, default=defaults["hsv_h"])
    parser.add_argument("--hsv-s", dest="hsv_s", type=float, default=defaults["hsv_s"])
    parser.add_argument("--hsv-v", dest="hsv_v", type=float, default=defaults["hsv_v"])
    parser.add_argument("--degrees", type=float, default=defaults["degrees"])
    parser.add_argument("--translate", type=float, default=defaults["translate"])
    parser.add_argument("--scale", type=float, default=defaults["scale"])
    parser.add_argument("--mosaic", type=float, default=defaults["mosaic"])
    parser.add_argument("--mixup", type=float, default=defaults["mixup"])
    parser.add_argument("--copy-paste", dest="copy_paste", type=float, default=defaults["copy_paste"])
    parser.add_argument("--fliplr", type=float, default=defaults["fliplr"])
    parser.add_argument("--erasing", type=float, default=defaults["erasing"])
    parser.add_argument("--auto-augment", dest="auto_augment", default=defaults["auto_augment"])
    parser.add_argument("--final-eval", dest="final_eval", action="store_true", default=defaults["final_eval"])
    parser.add_argument("--no-final-eval", dest="final_eval", action="store_false")
    args = parser.parse_args()
    raw_args = vars(args)
    cli_overrides = {"profile": raw_args["profile"]}
    for key, value in raw_args.items():
        if key == "profile":
            continue
        if value != defaults[key]:
            cli_overrides[key] = value
    run_training_experiment(cli_overrides)


if __name__ == "__main__":
    main()
