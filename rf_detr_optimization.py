from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEAK3_CLASS_INDICES = [1, 9, 11]
WEAK3_CLASS_NAMES = ["Atelectasis", "Other lesion", "Pleural thickening"]


class GHMClassificationLoss(nn.Module):

    def __init__(
        self,
        bins: int = 10,
        momentum: float = 0.75,
        loss_weight: float = 1.0,
    ):
        super().__init__()
        self.bins = bins
        self.momentum = momentum
        self.loss_weight = loss_weight
        edges = torch.arange(bins + 1).float() / bins
        edges[-1] += 1e-6
        self.register_buffer("edges", edges)
        if momentum > 0:
            acc_sum = torch.zeros(bins)
            self.register_buffer("acc_sum", acc_sum)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        edges = self.edges
        mmt = self.momentum
        weights = torch.zeros_like(pred)

        g = torch.abs(pred.sigmoid().detach() - target)
        valid = target >= 0
        tot = max(valid.float().sum().item(), 1)
        n = 0
        n_valid_bins = 0
        for i in range(self.bins):
            inds = (g >= edges[i]) & (g < edges[i + 1]) & valid
            num_in_bin = inds.sum().item()
            if num_in_bin > 0:
                n_valid_bins += 1
                if mmt > 0:
                    self.acc_sum[i] = mmt * self.acc_sum[i] + (1 - mmt) * num_in_bin
                    weights[inds] = tot / self.acc_sum[i]
                else:
                    weights[inds] = tot / num_in_bin
                n += 1

        if n_valid_bins > 0:
            weights = weights / n_valid_bins

        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        loss = loss * weights.detach()
        return self.loss_weight * loss


class DynamicClassWeightScheduler:

    def __init__(
        self,
        base_weights: List[float],
        weak3_boost_start: float = 3.0,
        weak3_boost_end: float = 1.2,
        total_epochs: int = 30,
        warmup_epochs: int = 3,
        decay_type: str = "cosine",
    ):
        self.base_weights = np.array(base_weights, dtype=np.float32)
        self.boost_start = weak3_boost_start
        self.boost_end = weak3_boost_end
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.decay_type = decay_type

    def get_class_weights(self, current_epoch: float) -> np.ndarray:
        weights = self.base_weights.copy()

        if current_epoch < self.warmup_epochs:
            boost = self.boost_start
        elif current_epoch >= self.total_epochs:
            boost = self.boost_end
        else:
            progress = (current_epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            if self.decay_type == "cosine":
                boost = self.boost_end + 0.5 * (self.boost_start - self.boost_end) * (
                    1 + math.cos(math.pi * progress)
                )
            elif self.decay_type == "linear":
                boost = self.boost_start + (self.boost_end - self.boost_start) * progress
            elif self.decay_type == "exponential":
                boost = self.boost_end + (self.boost_start - self.boost_end) * (
                    math.exp(-3.0 * progress)
                )
            else:
                boost = self.boost_start

        for cls_idx in WEAK3_CLASS_INDICES:
            if cls_idx < len(weights):
                weights[cls_idx] = weights[cls_idx] * boost

        return weights


class Weak3LaplaceWeighting(nn.Module):

    def __init__(
        self,
        num_classes: int = 14,
        laplace_smoothing: float = 1.0,
        momentum: float = 0.9,
    ):
        super().__init__()
        self.laplace_smoothing = laplace_smoothing
        self.momentum = momentum
        self.register_buffer("class_counts", torch.ones(num_classes) * laplace_smoothing)

    def update(self, target_labels: torch.Tensor) -> None:
        if not self.training:
            return
        with torch.no_grad():
            batch_counts = torch.bincount(
                target_labels.long(), minlength=len(self.class_counts)
            ).float()
            self.class_counts = (
                self.momentum * self.class_counts
                + (1 - self.momentum) * batch_counts
            )

    def get_weights(self) -> torch.Tensor:
        total = self.class_counts.sum()
        class_freq = self.class_counts / total.clamp(min=1)
        effective_num = 1.0 - torch.exp(-class_freq * total)
        weights = (1.0 - effective_num) / effective_num.clamp(min=1e-6)
        weights = weights / weights.max().clamp(min=1e-6)
        return weights.detach()


class MedicalFeatureEnhancement(nn.Module):

    def __init__(
        self,
        in_channels: int,
        reduction: int = 4,
        kernel_size: int = 7,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid(),
        )
        self.simam_scale = nn.Parameter(torch.ones(1, in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.channel_attention(x)
        x = x * ca

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(sa_input)
        x = x * sa

        n = x.shape[2] * x.shape[3] - 1
        if n > 0:
            mu = x.mean(dim=[2, 3], keepdim=True)
            x_centered = x - mu
            var = x_centered.pow(2).mean(dim=[2, 3], keepdim=True) + 1e-6
            energy = -0.5 * (x_centered.pow(2) / var + math.log(2 * math.pi))
            energy = 1.0 / (1.0 + torch.exp(-energy))
            x = x * self.simam_scale * energy

        return x


class Weak3AugmentationPipeline:

    CLAHE_CLIP_LIMIT = 2.5
    CLAHE_TILE_SIZE = 8

    @staticmethod
    def apply_clahe(
        image: np.ndarray, clip_limit: float = 2.5, tile_size: int = 8
    ) -> np.ndarray:
        import cv2

        if image.ndim == 3 and image.shape[2] == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            clahe = cv2.createCLAHE(
                clipLimit=clip_limit, tileGridSize=(tile_size, tile_size)
            )
            l_clahe = clahe.apply(l_channel)
            lab_clahe = cv2.merge([l_clahe, a_channel, b_channel])
            return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(
                clipLimit=clip_limit, tileGridSize=(tile_size, tile_size)
            )
            return clahe.apply(image)

    @staticmethod
    def apply_gamma_correction(
        image: np.ndarray, gamma: float = 1.2
    ) -> np.ndarray:
        inv_gamma = 1.0 / gamma
        table = np.array(
            [(i / 255.0) ** inv_gamma * 255 for i in range(256)]
        ).astype(np.uint8)
        if image.ndim == 3 and image.shape[2] == 3:
            result = cv2.LUT(image, table)
        else:
            result = cv2.LUT(image, table)
        return result

    @staticmethod
    def apply_roi_enhance(
        image: np.ndarray,
        target_boxes: List[List[float]],
        enhance_factor: float = 1.3,
        padding_ratio: float = 0.2,
    ) -> np.ndarray:
        import cv2

        h, w = image.shape[:2]
        result = image.copy().astype(np.float32)

        for box in target_boxes:
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            pad_w, pad_h = bw * padding_ratio, bh * padding_ratio
            x1 = max(0, int(x1 - pad_w))
            y1 = max(0, int(y1 - pad_h))
            x2 = min(w, int(x2 + pad_w))
            y2 = min(h, int(y2 + pad_h))
            if x2 <= x1 or y2 <= y1:
                continue
            roi = image[y1:y2, x1:x2].astype(np.float32)
            roi_enhanced = roi * enhance_factor
            roi_enhanced = np.clip(roi_enhanced, 0, 255)
            result[y1:y2, x1:x2] = (
                roi_enhanced * 0.7 + roi * 0.3
            )
        return np.clip(result, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_weak3_augment(
        image: np.ndarray,
        labels: Optional[List[int]],
        boxes: Optional[List[List[float]]] = None,
        clahe_prob: float = 0.4,
        gamma_prob: float = 0.3,
        roi_enhance_prob: float = 0.35,
    ) -> Tuple[np.ndarray, bool]:
        import cv2

        has_weak3 = False
        if labels is not None:
            has_weak3 = any(cls_idx in WEAK3_CLASS_INDICES for cls_idx in labels)

        augmented = False

        if has_weak3:
            if random.random() < clahe_prob:
                image = Weak3AugmentationPipeline.apply_clahe(image)
                augmented = True

            if random.random() < gamma_prob:
                gamma_val = random.uniform(0.85, 1.25)
                image = Weak3AugmentationPipeline.apply_gamma_correction(
                    image, gamma=gamma_val
                )
                augmented = True

        if has_weak3 and boxes is not None and random.random() < roi_enhance_prob:
            weak3_boxes = [
                boxes[i]
                for i, cls_idx in enumerate(labels or [])
                if cls_idx in WEAK3_CLASS_INDICES
            ]
            if weak3_boxes:
                image = Weak3AugmentationPipeline.apply_roi_enhance(
                    image, weak3_boxes
                )
                augmented = True

        return image, augmented


class RFDETROptimizationConfig:
    """Master configuration for all weak3 optimization modules."""

    def __init__(self, config: Dict[str, Any]):
        self.ghm_enabled = bool(config.get("ghm_enabled", False))
        self.ghm_bins = int(config.get("ghm_bins", 10))
        self.ghm_momentum = float(config.get("ghm_momentum", 0.75))
        self.ghm_loss_weight = float(config.get("ghm_loss_weight", 0.5))

        self.dynamic_weight_enabled = bool(config.get("dynamic_weight_enabled", False))
        self.dynamic_weight_start = float(config.get("dynamic_weight_boost_start", 3.0))
        self.dynamic_weight_end = float(config.get("dynamic_weight_boost_end", 1.2))
        self.dynamic_weight_decay = str(config.get("dynamic_weight_decay", "cosine"))

        self.laplace_weight_enabled = bool(config.get("laplace_weight_enabled", False))
        self.laplace_smoothing = float(config.get("laplace_smoothing", 1.0))
        self.laplace_momentum = float(config.get("laplace_momentum", 0.9))

        self.medical_feature_enabled = bool(
            config.get("medical_feature_enabled", False)
        )
        self.medical_feature_channels = int(
            config.get("medical_feature_channels", 256)
        )
        self.medical_feature_reduction = int(
            config.get("medical_feature_reduction", 4)
        )

        self.weak3_aug_enabled = bool(config.get("weak3_aug_enabled", False))
        self.weak3_aug_clahe_prob = float(config.get("weak3_aug_clahe_prob", 0.4))
        self.weak3_aug_gamma_prob = float(config.get("weak3_aug_gamma_prob", 0.3))
        self.weak3_aug_roi_prob = float(config.get("weak3_aug_roi_prob", 0.35))

        self.hard_example_mining = bool(config.get("hard_example_mining", False))
        self.hard_example_topk_ratio = float(config.get("hard_example_topk_ratio", 0.3))
        self.hard_example_weak3_multiplier = float(
            config.get("hard_example_weak3_multiplier", 2.0)
        )

        self.iou_aware_loss = bool(config.get("iou_aware_loss", False))
        self.iou_aware_weight = float(config.get("iou_aware_weight", 0.5))

    def summary(self) -> str:
        lines = ["[RFDETROptimization] Active optimizations:"]
        if self.ghm_enabled:
            lines.append(
                f"  GHM Loss: bins={self.ghm_bins}, momentum={self.ghm_momentum}, "
                f"weight={self.ghm_loss_weight}"
            )
        if self.dynamic_weight_enabled:
            lines.append(
                f"  Dynamic Weight: start={self.dynamic_weight_start}, "
                f"end={self.dynamic_weight_end}, decay={self.dynamic_weight_decay}"
            )
        if self.laplace_weight_enabled:
            lines.append(f"  Laplace Weighting: smooth={self.laplace_smoothing}")
        if self.medical_feature_enabled:
            lines.append(
                f"  Medical Feature Enhancement: ch={self.medical_feature_channels}"
            )
        if self.weak3_aug_enabled:
            lines.append(
                f"  Weak3 Augmentation: CLAHE={self.weak3_aug_clahe_prob}, "
                f"gamma={self.weak3_aug_gamma_prob}, ROI={self.weak3_aug_roi_prob}"
            )
        if self.hard_example_mining:
            lines.append(
                f"  Hard Example Mining: topk={self.hard_example_topk_ratio}, "
                f"weak3_mult={self.hard_example_weak3_multiplier}"
            )
        if self.iou_aware_loss:
            lines.append(f"  IoU-Aware Loss: weight={self.iou_aware_weight}")
        if not lines[1:]:
            lines.append("  (none)")
        return "\n".join(lines)


def create_optimization_modules(
    opt_config: RFDETROptimizationConfig,
    num_classes: int = 14,
    total_epochs: int = 30,
    warmup_epochs: int = 3,
    base_class_weights: Optional[List[float]] = None,
) -> Dict[str, Any]:
    modules: Dict[str, Any] = {}

    if opt_config.ghm_enabled:
        modules["ghm_loss"] = GHMClassificationLoss(
            bins=opt_config.ghm_bins,
            momentum=opt_config.ghm_momentum,
            loss_weight=opt_config.ghm_loss_weight,
        )

    if opt_config.dynamic_weight_enabled:
        base_weights = (
            base_class_weights
            if base_class_weights is not None
            else [1.0] * num_classes
        )
        modules["dynamic_weight_scheduler"] = DynamicClassWeightScheduler(
            base_weights=base_weights,
            weak3_boost_start=opt_config.dynamic_weight_start,
            weak3_boost_end=opt_config.dynamic_weight_end,
            total_epochs=total_epochs,
            warmup_epochs=warmup_epochs,
            decay_type=opt_config.dynamic_weight_decay,
        )

    if opt_config.laplace_weight_enabled:
        modules["laplace_weighting"] = Weak3LaplaceWeighting(
            num_classes=num_classes,
            laplace_smoothing=opt_config.laplace_smoothing,
            momentum=opt_config.laplace_momentum,
        )

    if opt_config.medical_feature_enabled:
        modules["medical_feature_enhancement"] = MedicalFeatureEnhancement(
            in_channels=opt_config.medical_feature_channels,
            reduction=opt_config.medical_feature_reduction,
        )

    modules["opt_config"] = opt_config
    return modules


def compute_optimized_classification_loss(
    src_logits: torch.Tensor,
    target_labels: torch.Tensor,
    num_boxes: int,
    opt_modules: Dict[str, Any],
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    use_varifocal: bool = False,
) -> torch.Tensor:
    opt_config = opt_modules.get("opt_config")
    target_one_hot = torch.zeros_like(src_logits)
    target_one_hot.scatter_(1, target_labels.unsqueeze(-1).long(), 1)

    base_loss = F.binary_cross_entropy_with_logits(
        src_logits, target_one_hot, reduction="none"
    )

    if use_varifocal:
        prob = src_logits.sigmoid()
        focal_weight = target_one_hot * (target_one_hot > 0.0).float() + (
            1 - focal_alpha
        ) * (prob - target_one_hot).abs().pow(focal_gamma) * (
            target_one_hot <= 0.0
        ).float()
    else:
        prob = src_logits.sigmoid()
        p_t = prob * target_one_hot + (1 - prob) * (1 - target_one_hot)
        focal_weight = (1 - p_t) ** focal_gamma
        if focal_alpha >= 0:
            alpha_t = focal_alpha * target_one_hot + (1 - focal_alpha) * (
                1 - target_one_hot
            )
            focal_weight = focal_weight * alpha_t

    loss = base_loss * focal_weight

    if (
        opt_config is not None
        and opt_config.hard_example_mining
        and target_labels.numel() > 0
    ):
        with torch.no_grad():
            per_sample_loss = loss.sum(dim=1)
            num_samples = per_sample_loss.numel()
            topk = max(1, int(num_samples * opt_config.hard_example_topk_ratio))
            _, topk_indices = torch.topk(per_sample_loss, topk)

            for cls_idx in WEAK3_CLASS_INDICES:
                weak3_mask = target_labels == cls_idx
                if weak3_mask.any():
                    weak3_indices = weak3_mask.nonzero(as_tuple=True)[0]
                    loss[weak3_indices] = (
                        loss[weak3_indices] * opt_config.hard_example_weak3_multiplier
                    )

    if opt_config is not None and opt_config.ghm_enabled and "ghm_loss" in opt_modules:
        ghm_loss = opt_modules["ghm_loss"]
        loss = (
            1 - opt_config.ghm_loss_weight
        ) * loss + opt_config.ghm_loss_weight * ghm_loss(
            src_logits, target_one_hot
        )

    loss = loss.sum() / max(num_boxes, 1)
    return loss


def apply_weak3_augmentation(
    image: np.ndarray,
    labels: Optional[List[int]],
    boxes: Optional[List[List[float]]],
    opt_config: Optional[RFDETROptimizationConfig] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    aug_info: Dict[str, Any] = {"applied": False, "methods": []}

    if opt_config is None or not opt_config.weak3_aug_enabled:
        return image, aug_info

    import cv2

    has_weak3 = (
        labels is not None
        and any(cls_idx in WEAK3_CLASS_INDICES for cls_idx in labels)
    )

    if not has_weak3:
        return image, aug_info

    if random.random() < opt_config.weak3_aug_clahe_prob:
        image = Weak3AugmentationPipeline.apply_clahe(
            image,
            clip_limit=Weak3AugmentationPipeline.CLAHE_CLIP_LIMIT,
        )
        aug_info["methods"].append("CLAHE")
        aug_info["applied"] = True

    if random.random() < opt_config.weak3_aug_gamma_prob:
        gamma_val = random.uniform(0.85, 1.25)
        image = Weak3AugmentationPipeline.apply_gamma_correction(
            image, gamma=gamma_val
        )
        aug_info["methods"].append(f"gamma={gamma_val:.2f}")
        aug_info["applied"] = True

    if (
        boxes is not None
        and random.random() < opt_config.weak3_aug_roi_prob
    ):
        weak3_boxes = [
            boxes[i]
            for i, cls_idx in enumerate(labels or [])
            if cls_idx in WEAK3_CLASS_INDICES
        ]
        if weak3_boxes:
            image = Weak3AugmentationPipeline.apply_roi_enhance(
                image, weak3_boxes
            )
            aug_info["methods"].append("ROI_enhance")
            aug_info["applied"] = True

    return image, aug_info


def inject_medical_feature_enhancement(
    model: nn.Module,
    opt_modules: Dict[str, Any],
) -> nn.Module:
    opt_config = opt_modules.get("opt_config")
    if (
        opt_config is None
        or not opt_config.medical_feature_enabled
        or "medical_feature_enhancement" not in opt_modules
    ):
        return model

    enhancement = opt_modules["medical_feature_enhancement"]

    try:
        original_forward = model.forward

        def enhanced_forward(*args: Any, **kwargs: Any) -> Any:
            if hasattr(model, "backbone") and hasattr(model.backbone, "forward"):
                orig_backbone_forward = model.backbone.forward

                def backbone_with_enhance(x: torch.Tensor) -> Any:
                    features = orig_backbone_forward(x)
                    if isinstance(features, (torch.Tensor, list)):
                        feat_tensor = (
                            features
                            if isinstance(features, torch.Tensor)
                            else features[-1]
                        )
                        if feat_tensor.dim() == 3:
                            b, n, c = feat_tensor.shape
                            h = w = int(math.sqrt(n))
                            if h * w == n:
                                feat_2d = feat_tensor.transpose(1, 2).reshape(
                                    b, c, h, w
                                )
                                feat_2d = enhancement(feat_2d)
                                feat_flat = (
                                    feat_2d.flatten(2).transpose(1, 2).contiguous()
                                )
                                if isinstance(features, torch.Tensor):
                                    features = feat_flat
                                elif isinstance(features, list):
                                    features[-1] = feat_flat
                    return features

                model.backbone.forward = backbone_with_enhance

            return original_forward(*args, **kwargs)

        model.forward = enhanced_forward
    except Exception:
        pass

    return model


def apply_optimized_ciou_loss(
    src_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    target_classes: torch.Tensor,
    iou_aware_weight: float = 0.5,
) -> torch.Tensor:
    from rfdetr.utilities import box_ops

    giou, _ = box_ops.generalized_box_iou(
        box_ops.box_cxcywh_to_xyxy(src_boxes),
        box_ops.box_cxcywh_to_xyxy(target_boxes),
    )
    giou_loss = 1 - torch.diag(giou)

    l1_loss = F.l1_loss(src_boxes, target_boxes, reduction="none").sum(dim=-1)

    if target_classes.numel() > 0:
        with torch.no_grad():
            ious = 1 - giou_loss
            weak3_mask = torch.zeros_like(target_classes, dtype=torch.bool)
            for cls_idx in WEAK3_CLASS_INDICES:
                weak3_mask = weak3_mask | (target_classes == cls_idx)

        iou_scale = 1.0 + iou_aware_weight * (1 - ious)
        if weak3_mask.any():
            iou_scale[weak3_mask] = (
                iou_scale[weak3_mask] * 1.3
            )

        giou_loss = giou_loss * iou_scale.detach()
        l1_loss = l1_loss * iou_scale.detach().unsqueeze(-1)

    return (giou_loss.sum() + l1_loss.sum()) / max(giou_loss.numel(), 1)