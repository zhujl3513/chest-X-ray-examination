"""RF-DETR 优化模块 v1 - 集成Mamba/Transformer医学特征增强

包含:
  - GHM (Gradient Harmonizing Mechanism) 梯度均衡损失
  - MedicalMambaFeatureExtractor 基于SS2D的医学特征提取
  - DynamicWeight 动态损失权重
  - LaplaceWeight 拉普拉斯平滑权重
  - HardExampleMining 难例挖掘
  - IoUAwareLoss IoU感知损失
  - RFDETROptimizationConfig 配置聚合类
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Any

from medical_mamba_modules import (
    CrossScaleMambaFusion,
    AnatomicalPriorModule,
    MambaDecoderEnhancement,
    ChannelSpatialMambaBlock,
    MambaFeaturePyramidNetwork,
    ContentAwareMambaQueryGenerator,
    MambaGuidedCrossAttention,
    AdaptiveMambaRefinementHead,
    RareClassMambaFeatureBank,
    AllClassAdaptiveBalancer,
)


# ============================================================================
# 配置类
# ============================================================================

@dataclass
class RFDETROptimizationConfig:
    ghm_enabled: bool = False
    ghm_bins: int = 16
    ghm_momentum: float = 0.75
    ghm_cls_weight: float = 1.0
    ghm_reg_weight: float = 0.3
    ghm_loss_weight: float = 0.5

    dynamic_weight_enabled: bool = False
    dynamic_weight_alpha: float = 0.25
    dynamic_weight_gamma: float = 2.0
    dynamic_weight_momentum: float = 0.9

    laplace_weight_enabled: bool = False
    laplace_beta: float = 0.5
    laplace_min_weight: float = 0.05

    medical_feature_enabled: bool = False
    mamba_d_state: int = 24
    mamba_d_inner: int = 96
    mamba_num_layers: int = 2
    medical_feature_dim: int = 256

    weak3_aug_enabled: bool = False
    weak3_focal_gamma: float = 1.8
    weak3_focal_alpha: float = 0.40
    weak3_class_boost: list[int] = field(default_factory=lambda: [0, 1, 3, 8, 12])

    hard_example_mining: bool = False
    hem_topk_ratio: float = 0.30
    hem_focal_gamma: float = 2.0
    hard_example_weak3_multiplier: float = 2.0

    iou_aware_loss: bool = False
    iou_loss_weight: float = 0.4

    # New architectural modules
    cross_scale_mamba_enabled: bool = False
    cross_scale_mamba_d_state: int = 16
    cross_scale_mamba_channels: list[int] | None = None

    anatomical_prior_enabled: bool = False
    anatomical_prior_hidden_dim: int = 96

    decoder_mamba_enabled: bool = False
    decoder_mamba_d_state: int = 16
    decoder_mamba_num_heads: int = 8

    channel_spatial_mamba_enabled: bool = False
    channel_spatial_mamba_d_state: int = 16

    # M²-DETR 创新架构模块
    mfpn_enabled: bool = False
    mfpn_channels: list[int] = field(default_factory=lambda: [256, 512, 1024, 1024])
    mfpn_d_state: int = 20
    mfpn_d_conv: int = 3
    mfpn_expand: int = 2

    content_aware_query_enabled: bool = False
    content_aware_query_d_state: int = 20
    content_aware_query_n_queries: int = 300

    mamba_guided_cross_attn_enabled: bool = False
    mamba_guided_cross_attn_d_state: int = 20
    mamba_guided_cross_attn_n_heads: int = 8
    mamba_guided_cross_attn_n_levels: int = 4

    adaptive_refinement_enabled: bool = False
    adaptive_refinement_d_state: int = 20
    adaptive_refinement_num_classes: int = 14

    rare_class_mamba_bank_enabled: bool = False
    rare_class_bank_d_state: int = 16
    rare_class_bank_max_queue: int = 256
    rare_class_bank_momentum: float = 0.9
    rare_class_bank_threshold_ratio: float = 0.4
    rare_class_bank_class_counts: list[int] = field(default_factory=lambda: [])

    all_class_balancer_enabled: bool = False
    all_class_balancer_min_weight: float = 0.3
    all_class_balancer_max_weight: float = 4.0
    all_class_balancer_metric_momentum: float = 0.9
    all_class_balancer_class_counts: list[int] = field(default_factory=lambda: [])

    def __init__(self, raw_config: dict[str, Any] | None = None):
        # Ensure dataclass defaults are always set
        self.ghm_enabled = False
        self.ghm_bins = 16
        self.ghm_momentum = 0.75
        self.ghm_cls_weight = 1.0
        self.ghm_reg_weight = 0.3
        self.ghm_loss_weight = 0.5

        self.dynamic_weight_enabled = False
        self.dynamic_weight_alpha = 0.25
        self.dynamic_weight_gamma = 2.0
        self.dynamic_weight_momentum = 0.9

        self.laplace_weight_enabled = False
        self.laplace_beta = 0.5
        self.laplace_min_weight = 0.05

        self.medical_feature_enabled = False
        self.mamba_d_state = 24
        self.mamba_d_inner = 96
        self.mamba_num_layers = 2
        self.medical_feature_dim = 256

        self.weak3_aug_enabled = False
        self.weak3_focal_gamma = 1.8
        self.weak3_focal_alpha = 0.40
        self.weak3_class_boost = [0, 1, 3, 8, 12]

        self.hard_example_mining = False
        self.hem_topk_ratio = 0.30
        self.hem_focal_gamma = 2.0
        self.hard_example_weak3_multiplier = 2.0

        self.iou_aware_loss = False
        self.iou_loss_weight = 0.4

        self.cross_scale_mamba_enabled = False
        self.cross_scale_mamba_d_state = 16
        self.cross_scale_mamba_channels = None

        self.anatomical_prior_enabled = False
        self.anatomical_prior_hidden_dim = 96

        self.decoder_mamba_enabled = False
        self.decoder_mamba_d_state = 16
        self.decoder_mamba_num_heads = 8

        self.channel_spatial_mamba_enabled = False
        self.channel_spatial_mamba_d_state = 16

        self.mfpn_enabled = False
        self.mfpn_channels = [256, 512, 1024, 1024]
        self.mfpn_d_state = 20
        self.mfpn_d_conv = 3
        self.mfpn_expand = 2

        self.content_aware_query_enabled = False
        self.content_aware_query_d_state = 20
        self.content_aware_query_n_queries = 300

        self.mamba_guided_cross_attn_enabled = False
        self.mamba_guided_cross_attn_d_state = 20
        self.mamba_guided_cross_attn_n_heads = 8
        self.mamba_guided_cross_attn_n_levels = 4

        self.adaptive_refinement_enabled = False
        self.adaptive_refinement_d_state = 20
        self.adaptive_refinement_num_classes = 14

        self.rare_class_mamba_bank_enabled = False
        self.rare_class_bank_d_state = 16
        self.rare_class_bank_max_queue = 256
        self.rare_class_bank_momentum = 0.9
        self.rare_class_bank_threshold_ratio = 0.4
        self.rare_class_bank_class_counts = []

        self.all_class_balancer_enabled = False
        self.all_class_balancer_min_weight = 0.3
        self.all_class_balancer_max_weight = 4.0
        self.all_class_balancer_metric_momentum = 0.9
        self.all_class_balancer_class_counts = []

        if raw_config is None:
            return
        self.ghm_enabled = _parse(raw_config, "ghm_enabled", False)
        self.ghm_bins = int(raw_config.get("ghm_bins", 16) or 16)
        self.ghm_momentum = float(raw_config.get("ghm_momentum", 0.75) or 0.75)
        self.ghm_cls_weight = float(raw_config.get("ghm_cls_weight", 1.0) or 1.0)
        self.ghm_reg_weight = float(raw_config.get("ghm_reg_weight", 0.3) or 0.3)
        self.ghm_loss_weight = float(raw_config.get("ghm_loss_weight", 0.5) or 0.5)

        self.dynamic_weight_enabled = _parse(raw_config, "dynamic_weight_enabled", False)
        self.dynamic_weight_alpha = float(raw_config.get("dynamic_weight_alpha", 0.25) or 0.25)
        self.dynamic_weight_gamma = float(raw_config.get("dynamic_weight_gamma", 2.0) or 2.0)
        self.dynamic_weight_momentum = float(raw_config.get("dynamic_weight_momentum", 0.9) or 0.9)

        self.laplace_weight_enabled = _parse(raw_config, "laplace_weight_enabled", False)
        self.laplace_beta = float(raw_config.get("laplace_beta", 0.5) or 0.5)
        self.laplace_min_weight = float(raw_config.get("laplace_min_weight", 0.05) or 0.05)

        self.medical_feature_enabled = _parse(raw_config, "medical_feature_enabled", False)
        self.mamba_d_state = int(raw_config.get("mamba_d_state", 24) or 24)
        self.mamba_d_inner = int(raw_config.get("mamba_d_inner", 96) or 96)
        self.mamba_num_layers = int(raw_config.get("mamba_num_layers", 2) or 2)
        self.medical_feature_dim = int(raw_config.get("medical_feature_dim", 256) or 256)

        self.weak3_aug_enabled = _parse(raw_config, "weak3_aug_enabled", False)
        self.weak3_focal_gamma = float(raw_config.get("weak3_focal_gamma", 1.8) or 1.8)
        self.weak3_focal_alpha = float(raw_config.get("weak3_focal_alpha", 0.40) or 0.40)
        self.weak3_class_boost = _parse_int_list(raw_config.get("weak3_class_boost", "0,1,3,8,12"))

        self.hard_example_mining = _parse(raw_config, "hard_example_mining", False)
        self.hem_topk_ratio = float(raw_config.get("hem_topk_ratio", raw_config.get("hard_example_topk_ratio", 0.30)) or 0.30)
        self.hem_focal_gamma = float(raw_config.get("hem_focal_gamma", raw_config.get("hard_example_focal_gamma", 2.0)) or 2.0)
        self.hard_example_weak3_multiplier = float(raw_config.get("hard_example_weak3_multiplier", raw_config.get("hem_weak3_multiplier", 2.0)) or 2.0)

        self.iou_aware_loss = _parse(raw_config, "iou_aware_loss", False)
        self.iou_loss_weight = float(raw_config.get("iou_loss_weight", 0.4) or 0.4)

        self.cross_scale_mamba_enabled = _parse(raw_config, "cross_scale_mamba_enabled", False)
        self.cross_scale_mamba_d_state = int(raw_config.get("cross_scale_mamba_d_state", 16) or 16)
        self.cross_scale_mamba_channels = _parse_int_list(raw_config.get("cross_scale_mamba_channels", ""))

        self.anatomical_prior_enabled = _parse(raw_config, "anatomical_prior_enabled", False)
        self.anatomical_prior_hidden_dim = int(raw_config.get("anatomical_prior_hidden_dim", 96) or 96)

        self.decoder_mamba_enabled = _parse(raw_config, "decoder_mamba_enabled", False)
        self.decoder_mamba_d_state = int(raw_config.get("decoder_mamba_d_state", 16) or 16)
        self.decoder_mamba_num_heads = int(raw_config.get("decoder_mamba_num_heads", 8) or 8)

        self.channel_spatial_mamba_enabled = _parse(raw_config, "channel_spatial_mamba_enabled", False)
        self.channel_spatial_mamba_d_state = int(raw_config.get("channel_spatial_mamba_d_state", 16) or 16)

        self.mfpn_enabled = _parse(raw_config, "mfpn_enabled", False)
        self.mfpn_channels = _parse_int_list(raw_config.get("mfpn_channels", "256,512,1024,1024")) or [256, 512, 1024, 1024]
        self.mfpn_d_state = int(raw_config.get("mfpn_d_state", 20) or 20)
        self.mfpn_d_conv = int(raw_config.get("mfpn_d_conv", 3) or 3)
        self.mfpn_expand = int(raw_config.get("mfpn_expand", 2) or 2)

        self.content_aware_query_enabled = _parse(raw_config, "content_aware_query_enabled", False)
        self.content_aware_query_d_state = int(raw_config.get("content_aware_query_d_state", 20) or 20)
        self.content_aware_query_n_queries = int(raw_config.get("content_aware_query_n_queries", 300) or 300)

        self.mamba_guided_cross_attn_enabled = _parse(raw_config, "mamba_guided_cross_attn_enabled", False)
        self.mamba_guided_cross_attn_d_state = int(raw_config.get("mamba_guided_cross_attn_d_state", 20) or 20)
        self.mamba_guided_cross_attn_n_heads = int(raw_config.get("mamba_guided_cross_attn_n_heads", 8) or 8)
        self.mamba_guided_cross_attn_n_levels = int(raw_config.get("mamba_guided_cross_attn_n_levels", 4) or 4)

        self.adaptive_refinement_enabled = _parse(raw_config, "adaptive_refinement_enabled", False)
        self.adaptive_refinement_d_state = int(raw_config.get("adaptive_refinement_d_state", 20) or 20)
        self.adaptive_refinement_num_classes = int(raw_config.get("adaptive_refinement_num_classes", 14) or 14)

        self.rare_class_mamba_bank_enabled = _parse(raw_config, "rare_class_mamba_bank_enabled", False)
        self.rare_class_bank_d_state = int(raw_config.get("rare_class_bank_d_state", 16) or 16)
        self.rare_class_bank_max_queue = int(raw_config.get("rare_class_bank_max_queue", 256) or 256)
        self.rare_class_bank_momentum = float(raw_config.get("rare_class_bank_momentum", 0.9) or 0.9)
        self.rare_class_bank_threshold_ratio = float(raw_config.get("rare_class_bank_threshold_ratio", 0.4) or 0.4)
        self.rare_class_bank_class_counts = _parse_int_list(raw_config.get("rare_class_bank_class_counts", "35388,2323,5989,26095,3171,5678,7538,67779,16661,13693,15028,30940,1553,27720"))

        self.all_class_balancer_enabled = _parse(raw_config, "all_class_balancer_enabled", False)
        self.all_class_balancer_min_weight = float(raw_config.get("all_class_balancer_min_weight", 0.3) or 0.3)
        self.all_class_balancer_max_weight = float(raw_config.get("all_class_balancer_max_weight", 4.0) or 4.0)
        self.all_class_balancer_metric_momentum = float(raw_config.get("all_class_balancer_metric_momentum", 0.9) or 0.9)
        self.all_class_balancer_class_counts = _parse_int_list(raw_config.get("all_class_balancer_class_counts", "35388,2323,5989,26095,3171,5678,7538,67779,16661,13693,15028,30940,1553,27720"))

    def summary(self) -> str:
        lines = ["[RF-DETR Optimization Modules]"]
        lines.append(f"  GHM: {'ON' if self.ghm_enabled else 'OFF'} (bins={self.ghm_bins}, cls_w={self.ghm_cls_weight}, reg_w={self.ghm_reg_weight}, mix={self.ghm_loss_weight})")
        lines.append(f"  MedicalMamba: {'ON' if self.medical_feature_enabled else 'OFF'} (d_state={self.mamba_d_state}, d_inner={self.mamba_d_inner}, layers={self.mamba_num_layers})")
        lines.append(f"  DynamicWeight: {'ON' if self.dynamic_weight_enabled else 'OFF'} (alpha={self.dynamic_weight_alpha}, gamma={self.dynamic_weight_gamma})")
        lines.append(f"  HardExampleMining: {'ON' if self.hard_example_mining else 'OFF'} (topk={self.hem_topk_ratio}, focal={self.hem_focal_gamma})")
        lines.append(f"  IoUAwareLoss: {'ON' if self.iou_aware_loss else 'OFF'} (weight={self.iou_loss_weight})")
        lines.append(f"  Weak3Aug: {'ON' if self.weak3_aug_enabled else 'OFF'} (gamma={self.weak3_focal_gamma}, classes={getattr(self, 'weak3_class_boost', [])})")
        lines.append(f"  LaplaceWeight: {'ON' if self.laplace_weight_enabled else 'OFF'} (beta={self.laplace_beta})")
        lines.append(f"  MFPN: {'ON' if self.mfpn_enabled else 'OFF'} (d_state={self.mfpn_d_state}, channels={self.mfpn_channels})")
        lines.append(f"  ContentAwareQuery: {'ON' if self.content_aware_query_enabled else 'OFF'} (n_queries={self.content_aware_query_n_queries})")
        lines.append(f"  MambaGuidedCrossAttn: {'ON' if self.mamba_guided_cross_attn_enabled else 'OFF'} (n_heads={self.mamba_guided_cross_attn_n_heads})")
        lines.append(f"  AdaptiveRefinement: {'ON' if self.adaptive_refinement_enabled else 'OFF'} (num_classes={self.adaptive_refinement_num_classes})")
        lines.append(f"  RareClassBank: {'ON' if self.rare_class_mamba_bank_enabled else 'OFF'} (n_classes={len(self.rare_class_bank_class_counts) if self.rare_class_bank_class_counts else 14})")
        lines.append(f"  AllClassBalancer: {'ON' if self.all_class_balancer_enabled else 'OFF'} (min/max={self.all_class_balancer_min_weight}/{self.all_class_balancer_max_weight})")
        return "\n".join(lines)


def _parse(cfg: dict, key: str, default: bool) -> bool:
    val = cfg.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(val)


def _parse_int_list(val: Any) -> list[int]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [int(v) for v in val]
    if isinstance(val, str):
        parts = val.replace(" ", "").split(",")
        return [int(p) for p in parts if p.strip().lstrip("-").isdigit()]
    return []


# ============================================================================
# GHM - 梯度均衡机制
# ============================================================================

class GHMClassificationLoss(nn.Module):
    def __init__(self, bins: int = 16, momentum: float = 0.75):
        super().__init__()
        self.bins = bins
        self.momentum = momentum
        self.edges = torch.linspace(0, 1, bins + 1)[:-1]
        self.register_buffer("_acc", torch.zeros(bins))

    def _gradient_norm(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        grad = torch.abs(probs - targets.float())
        return grad.detach()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
        grad_norm = self._gradient_norm(logits, targets)
        bin_idx = torch.clamp(
            torch.searchsorted(self.edges.to(grad_norm.device), grad_norm.flatten()) - 1,
            0, self.bins - 1,
        )
        num_per_bin = torch.bincount(bin_idx, minlength=self.bins).float().clamp(min=1)
        if self.training:
            self._acc = self.momentum * self._acc + (1 - self.momentum) * num_per_bin.to(self._acc.device)
        else:
            pass

        gd = self._acc.to(grad_norm.device)[bin_idx].reshape_as(grad_norm)
        beta = num_per_bin.to(grad_norm.device)[bin_idx].reshape_as(grad_norm) / gd.clamp(min=1e-6)
        beta = beta.clamp(max=5.0)

        bce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
        return (bce * beta.detach()).mean() * weight


class GHMLoss(nn.Module):
    def __init__(self, bins: int = 16, momentum: float = 0.75,
                 cls_weight: float = 1.0, reg_weight: float = 0.3):
        super().__init__()
        self.cls_ghm = GHMClassificationLoss(bins, momentum)
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight

    def forward(self, cls_logits: torch.Tensor, cls_targets: torch.Tensor,
                reg_preds: torch.Tensor | None = None, reg_targets: torch.Tensor | None = None):
        cls_loss = self.cls_ghm(cls_logits, cls_targets, self.cls_weight)
        reg_loss = torch.tensor(0.0, device=cls_logits.device)
        if reg_preds is not None and reg_targets is not None:
            reg_loss = F.l1_loss(reg_preds, reg_targets) * self.reg_weight
        return cls_loss + reg_loss


# ============================================================================
# MedicalMambaFeatureExtractor - 基于SS2D的医学特征增强
# ============================================================================

class SS2DBlock(nn.Module):
    def __init__(self, dim: int, d_state: int = 24, d_inner: int = 96):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.d_inner = d_inner
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, d_inner * 2)
        self.x_proj = nn.Linear(d_inner, d_inner + d_state * 2)
        self.dt_proj = nn.Linear(d_inner, d_inner)
        self.out_proj = nn.Linear(d_inner, dim)
        self.dropout = nn.Dropout(0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        shortcut = x
        x_flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        x_norm = self.norm(x_flat)
        u_a = self.in_proj(x_norm)
        u, a = u_a.chunk(2, dim=-1)
        a = torch.sigmoid(a)
        u = u * a

        x_proj_out = self.x_proj(u)
        B_prime, A, C_mid = x_proj_out[..., :self.d_inner], x_proj_out[..., self.d_inner:self.d_inner + self.d_state], x_proj_out[..., self.d_inner + self.d_state:self.d_inner + self.d_state * 2]

        B_scan = B_prime.reshape(B, H, W, self.d_inner).permute(0, 3, 1, 2).contiguous()
        C_scan = C_mid.reshape(B, H, W, self.d_inner).permute(0, 3, 1, 2).contiguous()

        directions = [
            (B_scan, C_scan),
            (B_scan.flip(-1), C_scan.flip(-1)),
            (B_scan.flip(-2).transpose(-2, -1), C_scan.flip(-2).transpose(-2, -1)),
            (B_scan.flip(-1).flip(-2).transpose(-2, -1), C_scan.flip(-1).flip(-2).transpose(-2, -1)),
        ]

        scans: list[torch.Tensor] = []
        for b_scan, c_scan in directions:
            b_f = b_scan.flatten(2).transpose(1, 2)
            c_f = c_scan.flatten(2).transpose(1, 2)
            h = c_f * b_f
            h_r = h.reshape(B, H * W, self.d_inner)
            scans.append(h_r)

        fused = sum(scans) / 4.0
        dt = F.softplus(self.dt_proj(fused))
        out = fused * dt
        out = self.dropout(self.out_proj(out))
        out = shortcut.permute(0, 2, 3, 1).reshape(B, H * W, C) + out
        return out.reshape(B, H, W, C).permute(0, 3, 1, 2)


class MedicalMambaFeatureExtractor(nn.Module):
    def __init__(self, in_channels: int = 256, d_state: int = 24, d_inner: int = 96,
                 num_layers: int = 2, feature_dim: int = 256):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_channels, feature_dim, 1, bias=False),
            nn.BatchNorm2d(feature_dim),
        )
        self.ss2d_layers = nn.ModuleList([
            SS2DBlock(feature_dim, d_state, d_inner)
            for _ in range(num_layers)
        ])
        self.cbam = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv1d(1, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        ) if False else nn.Identity()

        self.simam = SimAMBlock()
        self.fusion = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        feat = self.in_conv(x)
        for layer in self.ss2d_layers:
            feat = layer(feat)
        feat = self.simam(feat)
        if feat.shape[1] == shortcut.shape[1] and feat.shape[2:] == shortcut.shape[2:]:
            feat = self.fusion(torch.cat([feat, shortcut], dim=1))
        return feat + F.interpolate(shortcut, size=feat.shape[2:], mode="bilinear", align_corners=False)


class SimAMBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[2] * x.shape[3] - 1
        mean = x.mean(dim=[2, 3], keepdim=True)
        var = ((x - mean) ** 2).mean(dim=[2, 3], keepdim=True) + 1e-4
        t = (x - mean) / torch.sqrt(var)
        energy = -0.5 * (1.0 + math.log(2 * math.pi)) - 0.5 * t ** 2
        attention = self.sigmoid(1.0 / (torch.abs(energy) + 1e-5))
        return x * attention


# ============================================================================
# DynamicWeight - 动态损失权重
# ============================================================================

class DynamicWeightCalculator(nn.Module):
    def __init__(self, num_classes: int, alpha: float = 0.25, gamma: float = 2.0,
                 momentum: float = 0.9):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.momentum = momentum
        self.register_buffer("_ema_ap", torch.ones(num_classes) * 0.3)
        self.register_buffer("_step", torch.zeros(1))

    def update(self, per_class_ap: torch.Tensor):
        if self.training:
            self._ema_ap = self.momentum * self._ema_ap + (1 - self.momentum) * per_class_ap.to(self._ema_ap.device)
            self._step += 1

    def get_weights(self) -> torch.Tensor:
        ap = self._ema_ap.clamp(min=0.005, max=0.95)
        weight = (1.0 - ap) ** self.gamma + self.alpha
        return weight / weight.sum() * self.num_classes


# ============================================================================
# HardExampleMining - 难例挖掘
# ============================================================================

class HardExampleMining(nn.Module):
    def __init__(self, topk_ratio: float = 0.30, focal_gamma: float = 2.0):
        super().__init__()
        self.topk_ratio = topk_ratio
        self.focal_gamma = focal_gamma

    def compute_mask(self, cls_logits: torch.Tensor, cls_targets: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            probs = torch.sigmoid(cls_logits)
            targets_f = cls_targets.float()
            pt = torch.where(targets_f > 0.5, probs, 1.0 - probs)
            focal_weight = (1.0 - pt) ** self.focal_gamma

            num_positive = max(1, (targets_f > 0.5).sum().item())
            k = max(1, int(num_positive * self.topk_ratio))

            if cls_targets.dim() > 1:
                weight_sum = focal_weight.sum(dim=1)
                _, topk_idx = torch.topk(weight_sum, min(k, weight_sum.size(0)))
                mask = torch.zeros_like(weight_sum)
                mask[topk_idx] = 1.0
            else:
                mask = (focal_weight > focal_weight.mean()).float()

        return mask


# ============================================================================
# IoUAwareLoss - IoU感知损失
# ============================================================================

class IoUAwareLoss(nn.Module):
    def __init__(self, weight: float = 0.4):
        super().__init__()
        self.weight = weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, cls_logits: torch.Tensor, cls_targets: torch.Tensor,
                iou_scores: torch.Tensor | None = None) -> torch.Tensor:
        loss = self.bce(cls_logits, cls_targets.float())
        if iou_scores is not None and iou_scores.numel() == loss.numel():
            weight = iou_scores.detach().clamp(0.1, 1.0)
            return (loss * weight).mean()
        return loss.mean()


# ============================================================================
# 创建函数
# ============================================================================

class OptimizationModules:
    def __init__(self, config: RFDETROptimizationConfig, num_classes: int,
                 total_epochs: int, warmup_epochs: int,
                 base_class_weights: torch.Tensor | None = None):
        self.config = config
        self.num_classes = num_classes
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.base_class_weights = base_class_weights if base_class_weights is not None else torch.ones(num_classes)

        self.ghm_loss: GHMLoss | None = None
        self.mamba_extractor: MedicalMambaFeatureExtractor | None = None
        self.dynamic_weight: DynamicWeightCalculator | None = None
        self.hard_mining: HardExampleMining | None = None
        self.iou_loss: IoUAwareLoss | None = None
        self.weak3_gamma: float = 0.0
        self.weak3_alpha: float = 0.0
        self.weak3_targets: list[int] = []

        self.cross_scale_mamba: CrossScaleMambaFusion | None = None
        self.anatomical_prior: AnatomicalPriorModule | None = None
        self.decoder_mamba: MambaDecoderEnhancement | None = None
        self.channel_spatial_mamba: ChannelSpatialMambaBlock | None = None

        # M²-DETR 创新模块
        self.mfpn: MambaFeaturePyramidNetwork | None = None
        self.content_aware_query: ContentAwareMambaQueryGenerator | None = None
        self.mamba_guided_cross_attn: MambaGuidedCrossAttention | None = None
        self.adaptive_refinement: AdaptiveMambaRefinementHead | None = None
        self.rare_class_bank: RareClassMambaFeatureBank | None = None
        self.all_class_balancer: AllClassAdaptiveBalancer | None = None

        if config.ghm_enabled:
            self.ghm_loss = GHMLoss(
                bins=config.ghm_bins, momentum=config.ghm_momentum,
                cls_weight=config.ghm_cls_weight, reg_weight=config.ghm_reg_weight,
            )

        if config.medical_feature_enabled:
            self.mamba_extractor = MedicalMambaFeatureExtractor(
                in_channels=256, d_state=config.mamba_d_state,
                d_inner=config.mamba_d_inner, num_layers=config.mamba_num_layers,
                feature_dim=config.medical_feature_dim,
            )

        if config.dynamic_weight_enabled:
            self.dynamic_weight = DynamicWeightCalculator(
                num_classes=num_classes, alpha=config.dynamic_weight_alpha,
                gamma=config.dynamic_weight_gamma, momentum=config.dynamic_weight_momentum,
            )

        if config.hard_example_mining:
            self.hard_mining = HardExampleMining(
                topk_ratio=config.hem_topk_ratio, focal_gamma=config.hem_focal_gamma,
            )

        if config.iou_aware_loss:
            self.iou_loss = IoUAwareLoss(weight=config.iou_loss_weight)

        if config.weak3_aug_enabled:
            self.weak3_gamma = config.weak3_focal_gamma
            self.weak3_alpha = config.weak3_focal_alpha
            self.weak3_targets = config.weak3_class_boost

        if config.cross_scale_mamba_enabled:
            channels = config.cross_scale_mamba_channels
            if not channels:
                channels = [256, 512, 1024, 1024]
            self.cross_scale_mamba = CrossScaleMambaFusion(
                channels=channels,
                d_state=config.cross_scale_mamba_d_state,
            )

        if config.anatomical_prior_enabled:
            self.anatomical_prior = AnatomicalPriorModule(
                in_channels=256,
                hidden_dim=config.anatomical_prior_hidden_dim,
            )

        if config.decoder_mamba_enabled:
            self.decoder_mamba = MambaDecoderEnhancement(
                d_model=256,
                num_heads=config.decoder_mamba_num_heads,
                d_state=config.decoder_mamba_d_state,
            )

        if config.channel_spatial_mamba_enabled:
            self.channel_spatial_mamba = ChannelSpatialMambaBlock(
                dim=256,
                d_state=config.channel_spatial_mamba_d_state,
            )

        if config.mfpn_enabled:
            self.mfpn = MambaFeaturePyramidNetwork(
                channels=list(config.mfpn_channels),
                d_state=config.mfpn_d_state,
                d_conv=config.mfpn_d_conv,
                expand=config.mfpn_expand,
            )

        if config.content_aware_query_enabled:
            self.content_aware_query = ContentAwareMambaQueryGenerator(
                feature_dim=256,
                num_queries=config.content_aware_query_n_queries,
                d_state=config.content_aware_query_d_state,
            )

        if config.mamba_guided_cross_attn_enabled:
            self.mamba_guided_cross_attn = MambaGuidedCrossAttention(
                d_model=256,
                n_levels=config.mamba_guided_cross_attn_n_levels,
                n_heads=config.mamba_guided_cross_attn_n_heads,
                d_state=config.mamba_guided_cross_attn_d_state,
            )

        if config.adaptive_refinement_enabled:
            self.adaptive_refinement = AdaptiveMambaRefinementHead(
                d_model=256,
                num_classes=config.adaptive_refinement_num_classes,
                d_state=config.adaptive_refinement_d_state,
            )

        if config.rare_class_mamba_bank_enabled:
            class_counts = config.rare_class_bank_class_counts if config.rare_class_bank_class_counts else [35388, 2323, 5989, 26095, 3171, 5678, 7538, 67779, 16661, 13693, 15028, 30940, 1553, 27720]
            self.rare_class_bank = RareClassMambaFeatureBank(
                feature_dim=256,
                num_classes=num_classes,
                max_queue_size=config.rare_class_bank_max_queue,
                d_state=config.rare_class_bank_d_state,
                momentum=config.rare_class_bank_momentum,
                weak_class_threshold_ratio=config.rare_class_bank_threshold_ratio,
            )
            if class_counts:
                self.rare_class_bank.set_class_frequencies(class_counts)

        if config.all_class_balancer_enabled:
            class_counts = config.all_class_balancer_class_counts if config.all_class_balancer_class_counts else [35388, 2323, 5989, 26095, 3171, 5678, 7538, 67779, 16661, 13693, 15028, 30940, 1553, 27720]
            self.all_class_balancer = AllClassAdaptiveBalancer(
                num_classes=num_classes,
                feature_dim=256,
                min_weight=config.all_class_balancer_min_weight,
                max_weight=config.all_class_balancer_max_weight,
                metric_momentum=config.all_class_balancer_metric_momentum,
            )
            if class_counts:
                self.all_class_balancer.set_class_frequencies(class_counts)

    def to(self, device: torch.device):
        if self.ghm_loss is not None:
            self.ghm_loss = self.ghm_loss.to(device)
        if self.mamba_extractor is not None:
            self.mamba_extractor = self.mamba_extractor.to(device)
        if self.dynamic_weight is not None:
            self.dynamic_weight = self.dynamic_weight.to(device)
        if self.hard_mining is not None:
            self.hard_mining = self.hard_mining.to(device)
        if self.iou_loss is not None:
            self.iou_loss = self.iou_loss.to(device)
        if self.cross_scale_mamba is not None:
            self.cross_scale_mamba = self.cross_scale_mamba.to(device)
        if self.anatomical_prior is not None:
            self.anatomical_prior = self.anatomical_prior.to(device)
        if self.decoder_mamba is not None:
            self.decoder_mamba = self.decoder_mamba.to(device)
        if self.channel_spatial_mamba is not None:
            self.channel_spatial_mamba = self.channel_spatial_mamba.to(device)
        if self.mfpn is not None:
            self.mfpn = self.mfpn.to(device)
        if self.content_aware_query is not None:
            self.content_aware_query = self.content_aware_query.to(device)
        if self.mamba_guided_cross_attn is not None:
            self.mamba_guided_cross_attn = self.mamba_guided_cross_attn.to(device)
        if self.adaptive_refinement is not None:
            self.adaptive_refinement = self.adaptive_refinement.to(device)
        if self.rare_class_bank is not None:
            self.rare_class_bank = self.rare_class_bank.to(device)
        if self.all_class_balancer is not None:
            self.all_class_balancer = self.all_class_balancer.to(device)
        return self

    def __getitem__(self, key: str):
        attr = getattr(self, key, None)
        if attr is None:
            raise KeyError(key)
        return attr

    def __contains__(self, key: str) -> bool:
        attr = getattr(self, key, None)
        return attr is not None


def create_optimization_modules(config: RFDETROptimizationConfig,
                                 num_classes: int, total_epochs: int,
                                 warmup_epochs: int,
                                 base_class_weights: torch.Tensor | None = None,
                                 ) -> OptimizationModules:
    return OptimizationModules(
        config=config, num_classes=num_classes, total_epochs=total_epochs,
        warmup_epochs=warmup_epochs, base_class_weights=base_class_weights,
    )