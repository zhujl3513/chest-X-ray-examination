"""Mamba+Transformer深度融合架构模块 - 自主设计的医学影像检测改进方案

核心创新点:
1. SS2D (Selective State Space 2D) - 纯PyTorch实现的2D选择性扫描, 无需编译mamba_ssm
2. MambaVisionBlock - Mamba+Transformer交替混合块
3. CrossScanMamba - 四方向交叉扫描Mamba(VMamba风格)
4. MedicalMambaFusion - 医学特征融合模块(Mamba+SimAM+CBAM)
5. HybridMambaTransformerBackbone - 混合骨干网络
6. DICOM格式转换器 - 支持.dcm等医学格式
7. LesionAreaCalculator - 病灶面积实时计算
8. StrictEarlyStoppingV3 - 三层严格早停机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple, List
import os
import json


try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False


# ======================== SS2D核心实现 ========================

class SS2D(nn.Module):
    """Selective State Space 2D - 四方向交叉扫描Mamba核心
    
    实现VMamba风格的2D选择性状态空间模型。
    将2D特征图沿4个方向展开为1D序列，
    在每个序列上独立应用选择性扫描(SSM)，
    最后折叠合并4个方向的输出。
    
    参考: VMamba (Liu et al., 2024), Mamba (Gu & Dao, 2023)
    """
    
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dropout: float = 0.0, dt_min: float = 0.001, dt_max: float = 0.1):
        super(SS2D, self).__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = d_model * expand
        
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        
        self.x_proj = nn.Linear(self.d_inner, self.d_inner + d_state * 2, bias=False)
        
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        
        A_low = -2.0
        A_high = 1.0
        A = torch.linspace(A_low, A_high, self.d_inner * d_state)
        A = A.view(self.d_inner, d_state)
        self.A_log = nn.Parameter(torch.log(-A))
        
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        self.ssm_out_proj = nn.Linear(self.d_inner * 4, self.d_inner, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        self.dt_min = dt_min
        self.dt_max = dt_max
    
    def _cross_scan(self, x: torch.Tensor) -> List[torch.Tensor]:
        """四方向交叉扫描:
        方向0: 左上→右下 (行优先)
        方向1: 右下→左上 (反转行优先)
        方向2: 右上→左下 (列反转后行优先)
        方向3: 左下→右上 (列反转后行优先反转)
        """
        B, C, H, W = x.shape
        scans = []
        
        scans.append(x.reshape(B, C, -1).transpose(1, 2))
        
        scans.append(x.flip([2, 3]).reshape(B, C, -1).transpose(1, 2))
        
        x_t = x.transpose(2, 3)
        scans.append(x_t.reshape(B, C, -1).transpose(1, 2))
        
        scans.append(x_t.flip([2, 3]).reshape(B, C, -1).transpose(1, 2))
        
        return scans
    
    def _cross_merge(self, scans: List[torch.Tensor], H: int, W: int) -> torch.Tensor:
        """将4个方向的扫描结果合并回2D"""
        B = scans[0].shape[0]
        C = scans[0].shape[-1]
        
        out0 = scans[0].transpose(1, 2).reshape(B, C, H, W)
        out1 = scans[1].transpose(1, 2).reshape(B, C, H, W).flip([2, 3])
        out2 = scans[2].transpose(1, 2).reshape(B, C, W, H).transpose(2, 3)
        out3 = scans[3].transpose(1, 2).reshape(B, C, W, H).flip([2, 3]).transpose(2, 3)
        
        return torch.cat([out0, out1, out2, out3], dim=1)
    
    def _selective_scan(self, u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor,
                         B: torch.Tensor, C: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        """选择性扫描(离散化SSM) - 纯PyTorch高效实现"""
        B_batch, L, d_inner = u.shape
        d_state = A.shape[1]
        
        delta = delta.clamp(min=self.dt_min, max=self.dt_max)
        
        deltaA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        deltaB_u = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)
        
        x = torch.zeros(B_batch, d_inner, d_state, device=u.device, dtype=u.dtype)
        ys = []
        
        for i in range(L):
            x = deltaA[:, i] * x + deltaB_u[:, i]
            y = (x * C[:, i].unsqueeze(1)).sum(dim=-1)
            ys.append(y)
        
        y = torch.stack(ys, dim=1)
        
        y = y + u * D.unsqueeze(0).unsqueeze(0)
        
        return y
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        L = H * W
        
        x_flat = x.permute(0, 2, 3, 1).reshape(B, L, C)
        
        xz = self.in_proj(x_flat)
        x_proj, z = xz.chunk(2, dim=-1)
        
        x_proj = x_proj.transpose(1, 2)
        x_proj = self.conv1d(x_proj)[:, :, :L]
        x_proj = x_proj.transpose(1, 2)
        
        x_proj_act = F.silu(x_proj)
        
        x_dbl = self.x_proj(x_proj_act)
        delta_raw, B_raw, C_raw = x_dbl.split(
            [self.d_inner, self.d_state, self.d_state], dim=-1
        )
        
        delta = F.softplus(self.dt_proj(delta_raw))
        
        scans = self._cross_scan(
            x_proj_act.reshape(B, H, W, self.d_inner).permute(0, 3, 1, 2)
        )
        
        scanned_outputs = []
        for i, scan in enumerate(scans):
            delta_scan = self._get_scan(delta, H, W, i)
            B_scan = self._get_scan(B_raw, H, W, i)
            C_scan = self._get_scan(C_raw, H, W, i)
            
            A = -torch.exp(self.A_log.float())
            
            out_scan = self._selective_scan(
                F.silu(scan), delta_scan, A, B_scan, C_scan, self.D
            )
            scanned_outputs.append(out_scan)
        
        merged = self._cross_merge(scanned_outputs, H, W)
        merged = merged.permute(0, 2, 3, 1).reshape(B, L, -1)
        
        merged = self.ssm_out_proj(merged)
        z_act = F.silu(z)
        out = self.out_proj(merged * z_act)
        out = self.dropout(out)
        
        out = out.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        return out
    
    def _get_scan(self, x: torch.Tensor, H: int, W: int, direction: int) -> torch.Tensor:
        B, L, D = x.shape
        x_2d = x.reshape(B, H, W, D)
        if direction == 0:
            return x
        elif direction == 1:
            return x_2d.flip([1, 2]).reshape(B, L, D)
        elif direction == 2:
            return x_2d.transpose(1, 2).reshape(B, L, D)
        else:
            return x_2d.transpose(1, 2).flip([1, 2]).reshape(B, L, D)


class EfficientSS2D(SS2D):
    """高效版SS2D - 使用扫描归并优化, 适用于更大分辨率"""
    
    def __init__(self, d_model: int, d_state: int = 8, d_conv: int = 2, expand: int = 2):
        super(EfficientSS2D, self).__init__(d_model, d_state, d_conv, expand)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        L = H * W
        
        if L > 4096:
            stride_h = max(1, H // 64)
            stride_w = max(1, W // 64)
            if stride_h > 1 or stride_w > 1:
                x_down = F.avg_pool2d(x, kernel_size=(stride_h, stride_w))
                x_up = F.interpolate(x_down, size=(H, W), mode='bilinear', align_corners=False)
                x = x * 0.5 + x_up * 0.5
        
        return super().forward(x)


# ======================== Mamba-Transformer混合模块 ========================

class MambaTransformerFusionBlock(nn.Module):
    """Mamba-Transformer深度融合块
    
    交替使用Mamba(全局高效建模)+Transformer(细粒度注意力),
    通过可学习的门控机制融合两个分支的输出。
    """
    
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0,
                 d_state: int = 16, drop: float = 0.0, attn_drop: float = 0.0,
                 use_mamba_first: bool = True):
        super(MambaTransformerFusionBlock, self).__init__()
        self.use_mamba_first = use_mamba_first
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        
        self.mamba_branch = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            SS2D(dim, d_state=d_state, expand=2),
        )
        
        self.attn_branch = nn.MultiheadAttention(
            dim, num_heads, dropout=attn_drop, batch_first=True
        )
        
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )
        
        self.fusion_gate = nn.Parameter(torch.ones(1, 1, 1, 1) * 0.5)
        self.mamba_scale = nn.Parameter(torch.ones(1, 1, dim))
        self.attn_scale = nn.Parameter(torch.ones(1, 1, dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        shortcut = x
        
        normed = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        mamba_out = self.mamba_branch(normed)
        
        flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        flat_normed = self.norm2(flat)
        attn_out, _ = self.attn_branch(flat_normed, flat_normed, flat_normed)
        attn_out = attn_out.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        gate = torch.sigmoid(self.fusion_gate)
        fused = gate * (mamba_out * self.mamba_scale.view(1, C, 1, 1)) + \
                (1 - gate) * (attn_out * self.attn_scale.view(1, C, 1, 1))
        
        fused_normed = self.norm3(
            (shortcut + fused).permute(0, 2, 3, 1)
        )
        mlp_out = self.mlp(fused_normed)
        mlp_out = mlp_out.permute(0, 3, 1, 2)
        
        return shortcut + fused + mlp_out


class MedicalMambaAttention(nn.Module):
    """医学Mamba注意力模块 - Mamba通道注意+SimAM空间注意"""
    
    def __init__(self, channels: int, d_state: int = 8, reduction: int = 8):
        super(MedicalMambaAttention, self).__init__()
        
        self.channel_mamba = SS2D(channels, d_state=d_state, expand=2)
        
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 3, padding=1),
            nn.BatchNorm2d(channels // reduction),
            nn.GELU(),
            nn.Conv2d(channels // reduction, 1, 1),
            nn.Sigmoid(),
        )
        
        self.gamma = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        
        mamba_out = self.channel_mamba(x)
        
        spatial_weight = self.spatial_attn(mamba_out)
        
        out = x * spatial_weight + self.gamma * mamba_out + self.beta
        
        return out


class MedicalMambaFusion(nn.Module):
    """医学Mamba特征融合器 - 多层特征对齐+跨尺度Mamba融合"""
    
    def __init__(self, channels_list: List[int], d_state: int = 8):
        super(MedicalMambaFusion, self).__init__()
        self.channels_list = channels_list
        
        self.align_convs = nn.ModuleList([
            nn.Conv2d(c, channels_list[0], 1) if c != channels_list[0] else nn.Identity()
            for c in channels_list
        ])
        
        fusion_dim = channels_list[0]
        self.mamba_fusion = SS2D(fusion_dim, d_state=d_state, expand=2)
        
        self.output_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fusion_dim, c, 3, padding=1),
                nn.BatchNorm2d(c),
                nn.GELU(),
            ) if c != fusion_dim else nn.Identity()
            for c in channels_list
        ])
    
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        target_size = features[0].shape[2:]
        
        aligned = []
        for feat, conv in zip(features, self.align_convs):
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            aligned.append(conv(feat))
        
        fused = torch.stack(aligned, dim=0).mean(dim=0)
        
        fused = self.mamba_fusion(fused)
        
        outputs = []
        for feat, conv in zip(features, self.output_convs):
            fused_resized = F.interpolate(fused, size=feat.shape[2:], mode='bilinear', align_corners=False)
            outputs.append(conv(fused_resized) + feat)
        
        return outputs


# ======================== 现有增强模块 ========================

class SimAM(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.e_lambda = e_lambda
    
    def forward(self, x):
        b, c, h, w = x.size()
        n = h * w
        d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        v = d.sum(dim=[2, 3], keepdim=True) / (n - 1)
        E_inv = d / (4 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(E_inv)


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super(CBAM, self).__init__()
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2),
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        ca = torch.sigmoid(self.channel_gate(x))
        x = x * ca
        
        avg_out = x.mean(dim=1, keepdim=True)
        max_out, _ = x.max(dim=1, keepdim=True)
        sa = self.spatial_gate(torch.cat([avg_out, max_out], dim=1))
        x = x * sa
        return x


class MedicalCBAM(nn.Module):
    """医学增强CBAM - CBAM + 残差 + 可学习融合"""
    def __init__(self, channels: int, kernel_size: int = 7):
        super(MedicalCBAM, self).__init__()
        self.cbam = CBAM(channels, kernel_size=kernel_size)
        self.alpha = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, x):
        return x * self.alpha + self.cbam(x) * (1 - self.alpha)


# ======================== DICOM格式转换 ========================

class MedicalImageConverter:
    """医学图像格式转换器 - 支持DICOM/NIfTI等格式转标准图像"""
    
    SUPPORTED_MEDICAL_FORMATS = {'.dcm', '.dicom', '.nii', '.nii.gz', '.mha', '.mhd'}
    SUPPORTED_OUTPUT_FORMATS = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp'}
    
    @staticmethod
    def is_dicom(filepath: str) -> bool:
        ext = os.path.splitext(filepath)[1].lower()
        return ext in {'.dcm', '.dicom'}
    
    @staticmethod
    def is_medical_format(filepath: str) -> bool:
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.gz':
            stem_ext = os.path.splitext(os.path.splitext(filepath)[0])[1].lower()
            return f'.{stem_ext}.gz' in MedicalImageConverter.SUPPORTED_MEDICAL_FORMATS
        return ext in MedicalImageConverter.SUPPORTED_MEDICAL_FORMATS
    
    @classmethod
    def convert_dicom_to_image(cls, dcm_path: str, output_dir: str,
                                output_format: str = '.png',
                                window_center: Optional[float] = None,
                                window_width: Optional[float] = None,
                                normalize: bool = True) -> Optional[str]:
        """DICOM转标准图像 (PNG/JPG)"""
        if not PYDICOM_AVAILABLE:
            raise ImportError("pydicom not installed. Run: pip install pydicom")
        if not CV2_AVAILABLE:
            raise ImportError("opencv not installed. Run: pip install opencv-python")
        
        try:
            ds = pydicom.dcmread(dcm_path)
            
            img = ds.pixel_array.astype(np.float32)
            
            if window_center is not None and window_width is not None:
                img_min = window_center - window_width / 2
                img_max = window_center + window_width / 2
                img = np.clip(img, img_min, img_max)
            
            if normalize:
                img_min, img_max = img.min(), img.max()
                if img_max > img_min:
                    img = (img - img_min) / (img_max - img_min) * 255.0
                img = img.astype(np.uint8)
            
            os.makedirs(output_dir, exist_ok=True)
            
            base_name = os.path.splitext(os.path.basename(dcm_path))[0]
            output_path = os.path.join(output_dir, f"{base_name}{output_format}")
            
            cv2.imwrite(output_path, img)
            
            return output_path
            
        except Exception as e:
            print(f"DICOM conversion failed for {dcm_path}: {e}")
            return None
    
    @classmethod
    def batch_convert_dicom_dir(cls, input_dir: str, output_dir: str,
                                 output_format: str = '.png',
                                 max_workers: int = 4) -> Tuple[int, List[str]]:
        """批量DICOM目录转换"""
        if not PYDICOM_AVAILABLE:
            raise ImportError("pydicom not installed")
        
        import concurrent.futures
        
        dcm_files = []
        for root, dirs, files in os.walk(input_dir):
            for f in files:
                if cls.is_dicom(f):
                    dcm_files.append(os.path.join(root, f))
        
        success_count = 0
        failed_files = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(cls.convert_dicom_to_image, f, output_dir, output_format): f
                for f in dcm_files
            }
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                if result is not None:
                    success_count += 1
                else:
                    failed_files.append(futures[future])
        
        return success_count, failed_files


# ======================== 病灶面积实时计算 ========================

class LesionAreaCalculator:
    """病灶面积实时计算器 - 检测后自动测量病灶面积
    
    支持模式:
    1. 像素面积 (默认)
    2. 物理面积 (需要DICOM PixelSpacing)
    3. 相对面积 (占图像百分比)
    """
    
    def __init__(self, mode: str = 'pixel', pixel_spacing_mm: Optional[Tuple[float, float]] = None):
        """
        Args:
            mode: 'pixel' | 'physical' | 'relative'
            pixel_spacing_mm: (spacing_x, spacing_y) from DICOM PixelSpacing tag
        """
        self.mode = mode
        self.pixel_spacing = pixel_spacing_mm
    
    def calculate_bbox_area(self, bbox: Tuple[float, float, float, float],
                             image_size: Optional[Tuple[int, int]] = None) -> dict:
        """计算单个边界框的面积
        
        Args:
            bbox: (x1, y1, x2, y2) 或 (cx, cy, w, h)
            image_size: (width, height)
        Returns:
            dict with various area measurements
        """
        if len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            w_px = abs(x2 - x1)
            h_px = abs(y2 - y1)
        else:
            raise ValueError(f"Expected bbox with 4 values, got {len(bbox)}")
        
        pixel_area = w_px * h_px
        
        result = {
            'pixel_area': float(pixel_area),
            'width_px': float(w_px),
            'height_px': float(h_px),
            'aspect_ratio': float(w_px / max(h_px, 1e-6)),
        }
        
        if self.pixel_spacing is not None:
            spacing_x, spacing_y = self.pixel_spacing
            result['physical_area_mm2'] = float(pixel_area * spacing_x * spacing_y)
            result['physical_width_mm'] = float(w_px * spacing_x)
            result['physical_height_mm'] = float(h_px * spacing_y)
        
        if image_size is not None:
            img_w, img_h = image_size
            total_px = img_w * img_h
            result['relative_area'] = float(pixel_area / max(total_px, 1))
            result['relative_area_percent'] = result['relative_area'] * 100.0
        
        return result
    
    def calculate_all_areas(self, boxes: List[List[float]], class_ids: List[int],
                             class_names: List[str], confidences: Optional[List[float]] = None,
                             image_path: Optional[str] = None) -> dict:
        """批量计算所有检测框的面积
        
        Returns:
            dict with per-class area statistics and individual box details
        """
        results = {
            'image_path': image_path,
            'total_boxes': len(boxes),
            'per_class': {},
            'all_boxes': [],
            'total_lesion_area_px': 0.0,
            'total_lesion_area_relative': 0.0,
        }
        
        image_size = None
        if CV2_AVAILABLE and image_path is not None and os.path.exists(image_path):
            img = cv2.imread(image_path)
            if img is not None:
                image_size = (img.shape[1], img.shape[0])
        
        for i, (box, cls_id) in enumerate(zip(boxes, class_ids)):
            area_info = self.calculate_bbox_area(tuple(box), image_size)
            
            cls_name = class_names[cls_id] if cls_id < len(class_names) else f'class_{cls_id}'
            conf = confidences[i] if confidences is not None else 1.0
            
            box_record = {
                'box_id': i,
                'class_name': cls_name,
                'class_id': int(cls_id),
                'confidence': float(conf),
                'bbox': [float(v) for v in box],
                **area_info,
            }
            results['all_boxes'].append(box_record)
            
            if cls_name not in results['per_class']:
                results['per_class'][cls_name] = {
                    'count': 0,
                    'total_pixel_area': 0.0,
                    'boxes': [],
                }
            
            cls_stats = results['per_class'][cls_name]
            cls_stats['count'] += 1
            cls_stats['total_pixel_area'] += area_info['pixel_area']
            cls_stats['boxes'].append(box_record)
            
            results['total_lesion_area_px'] += area_info['pixel_area']
            if 'relative_area' in area_info:
                results['total_lesion_area_relative'] += area_info['relative_area']
        
        for cls_name, stats in results['per_class'].items():
            stats['mean_pixel_area'] = stats['total_pixel_area'] / max(stats['count'], 1)
        
        return results
    
    def save_area_report(self, results: dict, output_path: str):
        """保存面积报告为JSON"""
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        summary = {
            'image_path': results.get('image_path'),
            'total_boxes': results['total_boxes'],
            'total_lesion_area_px': results['total_lesion_area_px'],
            'total_lesion_area_relative_pct': results['total_lesion_area_relative'] * 100.0,
            'per_class_summary': {
                k: {
                    'count': v['count'],
                    'total_pixel_area': v['total_pixel_area'],
                    'mean_pixel_area': v['mean_pixel_area'],
                }
                for k, v in results['per_class'].items()
            },
            'individual_boxes': results['all_boxes'],
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    
    def visualize_areas(self, image_path: str, boxes: List[List[float]],
                         class_ids: List[int], class_names: List[str],
                         area_results: dict, output_path: str,
                         confidences: Optional[List[float]] = None):
        """可视化检测框+面积标注"""
        if not CV2_AVAILABLE:
            raise ImportError("opencv not installed")
        
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        
        colors = [
            (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 128), (128, 128, 0),
            (0, 128, 128), (128, 0, 0), (0, 128, 0), (0, 0, 128),
            (255, 128, 0), (128, 255, 0),
        ]
        
        for i, (box, cls_id) in enumerate(zip(boxes, class_ids)):
            x1, y1, x2, y2 = [int(v) for v in box]
            color = colors[cls_id % len(colors)]
            cls_name = class_names[cls_id] if cls_id < len(class_names) else f'cls_{cls_id}'
            conf = confidences[i] if confidences is not None else 1.0
            
            area_px = abs(x2 - x1) * abs(y2 - y1)
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            label = f"{cls_name} {conf:.2f}"
            if area_px > 0:
                if self.pixel_spacing is not None:
                    sx, sy = self.pixel_spacing
                    area_mm2 = area_px * sx * sy
                    label += f" | {area_mm2:.1f}mm2"
                else:
                    label += f" | {area_px:.0f}px"
            
            font_scale = 0.45
            thickness = 1
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            
            label_y = max(y1 - text_h - 4, text_h + 4)
            cv2.rectangle(img, (x1, label_y - text_h - 4), (x1 + text_w + 4, label_y), color, -1)
            cv2.putText(img, label, (x1 + 2, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), thickness)
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        cv2.imwrite(output_path, img)
        return output_path


# ======================== V3严格早停机制 ========================

class StrictEarlyStoppingV3:
    """V3三层严格早停机制
    
    层1: 基础早停 - mAP50-95 & loss 综合判断
    层2: 解冻感知 - progressive unfreeze前后行为监控
    层3: 高级保护 - 平台期检测、回撤容忍、弱类AP保护
    """
    
    def __init__(self,
                 patience: int = 10,
                 min_epochs: int = 15,
                 min_delta: float = 0.0003,
                 plateau_window: int = 6,
                 plateau_max_std: float = 0.00025,
                 post_unfreeze_grace: int = 6,
                 degrade_patience: int = 5,
                 max_degrade_ratio: float = 0.012,
                 weak_class_ids: Optional[List[int]] = None,
                 weak_class_min_ap: float = 0.02,
                 loss_divergence_ratio: float = 1.25):
        self.patience = patience
        self.min_epochs = min_epochs
        self.min_delta = min_delta
        self.plateau_window = plateau_window
        self.plateau_max_std = plateau_max_std
        self.post_unfreeze_grace = post_unfreeze_grace
        self.degrade_patience = degrade_patience
        self.max_degrade_ratio = max_degrade_ratio
        self.weak_class_ids = weak_class_ids or []
        self.weak_class_min_ap = weak_class_min_ap
        self.loss_divergence_ratio = loss_divergence_ratio
        
        self.best_metric = -float('inf')
        self.best_epoch = -1
        self.counter = 0
        self.degrade_counter = 0
        self.history = []
        self.train_loss_history = []
        self.val_loss_history = []
        self.unfreeze_epoch = None
        self.post_unfreeze_best = -float('inf')
        self.weak_class_ap_history = {}
    
    def update_unfreeze_epoch(self, epoch: int):
        self.unfreeze_epoch = epoch
        self.post_unfreeze_best = -float('inf')
    
    def __call__(self, metric: float, epoch: int,
                 train_loss: Optional[float] = None,
                 val_loss: Optional[float] = None,
                 per_class_ap: Optional[dict] = None) -> Tuple[bool, dict]:
        """返回 (should_stop, info_dict)"""
        
        info = {
            'epoch': epoch,
            'metric': metric,
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'counter': self.counter,
            'stop_reason': None,
        }
        
        self.history.append(metric)
        if train_loss is not None:
            self.train_loss_history.append(train_loss)
        if val_loss is not None:
            self.val_loss_history.append(val_loss)
        
        improved = (metric - self.best_metric) > self.min_delta
        
        if not improved and self.degrade_counter > 0:
            best_val = max(self.history[:self.best_epoch + 1]) if self.history else 0
            if best_val > 0 and (best_val - metric) / best_val > self.max_degrade_ratio:
                self.degrade_counter += 1
            else:
                self.degrade_counter = max(0, self.degrade_counter - 1)
        
        if improved:
            self.best_metric = metric
            self.best_epoch = epoch
            self.counter = 0
            self.degrade_counter = 0
            if self.unfreeze_epoch is not None and epoch >= self.unfreeze_epoch:
                self.post_unfreeze_best = max(self.post_unfreeze_best, metric)
        else:
            self.counter += 1
            if metric < self.best_metric:
                self.degrade_counter += 1
        
        if epoch < self.min_epochs:
            return False, info
        
        if self._check_plateau():
            info['stop_reason'] = 'plateau'
            return True, info
        
        if self._check_loss_divergence():
            info['stop_reason'] = 'loss_divergence'
            return True, info
        
        if self.counter >= self.patience:
            info['stop_reason'] = 'patience_exhausted'
            return True, info
        
        if self.degrade_counter >= self.degrade_patience:
            info['stop_reason'] = 'continuous_degrade'
            return True, info
        
        if self._check_post_unfreeze_stall(epoch):
            info['stop_reason'] = 'post_unfreeze_stall'
            return True, info
        
        if self._check_weak_class_collapse(per_class_ap):
            info['stop_reason'] = 'weak_class_collapse'
            return True, info
        
        return False, info
    
    def _check_plateau(self) -> bool:
        if len(self.history) < self.plateau_window:
            return False
        recent = self.history[-self.plateau_window:]
        std = np.std(recent)
        return std < self.plateau_max_std and self.best_epoch <= len(self.history) - self.plateau_window
    
    def _check_loss_divergence(self) -> bool:
        if len(self.train_loss_history) < 5 or len(self.val_loss_history) < 5:
            return False
        train_trend = self.train_loss_history[-1] - self.train_loss_history[-5]
        val_trend = self.val_loss_history[-1] - self.val_loss_history[-5]
        if train_trend < -0.01 and val_trend > 0.005:
            gap = abs(self.train_loss_history[-1] - self.val_loss_history[-1])
            early_gap = abs(self.train_loss_history[-5] - self.val_loss_history[-5])
            if early_gap > 0 and gap / early_gap > self.loss_divergence_ratio:
                return True
        return False
    
    def _check_post_unfreeze_stall(self, epoch: int) -> bool:
        if self.unfreeze_epoch is None:
            return False
        if epoch < self.unfreeze_epoch + self.post_unfreeze_grace:
            return False
        recent_best = max(self.history[self.unfreeze_epoch:])
        if recent_best <= self.best_metric + self.min_delta * 2:
            return True
        return False
    
    def _check_weak_class_collapse(self, per_class_ap: Optional[dict]) -> bool:
        if per_class_ap is None or not self.weak_class_ids:
            return False
        for cls_id in self.weak_class_ids:
            cls_name = str(cls_id)
            if cls_name in per_class_ap and per_class_ap[cls_name] < self.weak_class_min_ap:
                return True
        return False
    
    def get_state(self) -> dict:
        return {
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'counter': self.counter,
            'degrade_counter': self.degrade_counter,
            'history': self.history,
            'train_loss_history': self.train_loss_history,
            'val_loss_history': self.val_loss_history,
            'unfreeze_epoch': self.unfreeze_epoch,
        }
    
    def load_state(self, state: dict):
        self.best_metric = state['best_metric']
        self.best_epoch = state['best_epoch']
        self.counter = state['counter']
        self.degrade_counter = state['degrade_counter']
        self.history = state['history']
        self.train_loss_history = state['train_loss_history']
        self.val_loss_history = state['val_loss_history']
        self.unfreeze_epoch = state['unfreeze_epoch']


# ======================== MambaCrossScaleFeatureFusion ========================
# 跨尺度Mamba特征融合网络
# 创新点：利用SS2D的四方向选择性扫描，在特征金字塔各层之间建立
# 双向信息流，替代传统FPN的简单上采样+加和

class CrossScaleMambaFusion(nn.Module):
    """Mamba-based cross-scale feature fusion for detection feature pyramids.

    Processes multi-scale features (P3-P6) through bidirectional SS2D
    scanning, enabling long-range inter-scale dependency modeling that
    traditional FPN cannot capture. Particularly useful for medical
    images where lesions span multiple scales and need cross-scale context.
    """
    def __init__(self, channels: list[int], d_state: int = 16, dropout: float = 0.0):
        super().__init__()
        self.num_scales = len(channels)
        assert self.num_scales == 4, "Expected P3-P6 (4 scales)"

        # Intra-scale SS2D enhancement for each level
        self.intra_mamba = nn.ModuleList([
            SS2D(
                d_model=c,
                d_state=d_state,
                d_conv=3,
                expand=2,
                dropout=dropout,
            )
            for c in channels
        ])

        # Cross-scale: align all to a common dimension
        common_dim = channels[0]  # Use P3 channel count as common
        self.scale_proj = nn.ModuleList([
            nn.Conv2d(c, common_dim, 1) if c != common_dim else nn.Identity()
            for c in channels
        ])

        # Cross-scale Mamba: treat concatenated features as sequence
        cross_mamba_dim = common_dim * 4
        self.cross_mamba = SS2D(
            d_model=cross_mamba_dim,
            d_state=d_state * 2,
            d_conv=3,
            expand=2,
            dropout=dropout,
        )

        # Output projections back to original channels
        self.output_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(common_dim * 2, c, 1),
                nn.BatchNorm2d(c),
                nn.SiLU(inplace=True),
            )
            for c in channels
        ])

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        # features: [P3, P4, P5, P6] with decreasing spatial sizes
        # Step 1: Intra-scale SS2D enhancement
        enhanced = []
        for feat, mamba in zip(features, self.intra_mamba):
            enhanced.append(mamba(feat))

        # Step 2: Project to common dimension
        proj = [proj_fn(f) for proj_fn, f in zip(self.scale_proj, enhanced)]

        # Step 3: Cross-scale Mamba fusion
        # Resize all to P4 size for balanced fusion
        target_hw = proj[1].shape[2:]  # P4 spatial size
        aligned = []
        for i, f in enumerate(proj):
            if i < 1:  # P3: downsample to P4
                f = nn.functional.adaptive_avg_pool2d(f, target_hw)
            elif i > 1:  # P5, P6: upsample to P4
                f = nn.functional.interpolate(f, size=target_hw, mode='bilinear', align_corners=False)
            aligned.append(f)

        # Concatenate along channel and apply cross-scale SS2D
        concat = torch.cat(aligned, dim=1)  # B, C*4, H, W
        cross_fused = self.cross_mamba(concat)  # B, C*4, H, W

        # Step 4: Unpack and project back to original scales
        out_features = []
        for i, f_enh in enumerate(enhanced):
            # Extract corresponding slice from cross-fused
            c_start = i * proj[0].shape[1]
            c_end = c_start + proj[0].shape[1]
            cross_slice = cross_fused[:, c_start:c_end, :, :]

            # Resize cross_slice back to this scale's spatial size
            target_size = f_enh.shape[2:]
            if cross_slice.shape[2:] != target_size:
                cross_slice = nn.functional.interpolate(
                    cross_slice, size=target_size, mode='bilinear', align_corners=False
                )

            # Concat enhanced + cross-fused, project
            combined = torch.cat([f_enh, cross_slice], dim=1)
            out = self.output_proj[i](combined)
            out_features.append(out)

        return out_features


# ======================== AnatomicalPriorModule ========================
# 解剖先验引导的注意力增强模块
# 创新点：利用轻量级分支预测肺部区域的粗糙分割，生成空间注意力图
# 来抑制非肺区背景，引导检测头聚焦于真正有病灶的解剖区域

class AnatomicalPriorModule(nn.Module):
    """Lightweight anatomical attention module for chest X-ray detection.

    Predicts a coarse lung-field attention map from backbone features
    and uses it to suppress background regions outside the lungs.
    This guides the detector to focus on anatomically relevant areas,
    reducing false positives on non-anatomical image regions.
    """
    def __init__(self, in_channels: int, hidden_dim: int = 96):
        super().__init__()
        self.attention_net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, 1),
            nn.Sigmoid(),
        )

        # Learnable temperature for attention sharpness
        self.temperature = nn.Parameter(torch.tensor(3.0))

    def forward(self, features: list[torch.Tensor], decoder_queries: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Apply anatomical attention to multi-scale features.

        Args:
            features: List of feature maps [P3, P4, P5, P6]
            decoder_queries: Optional decoder queries for query-level modulation

        Returns:
            Attention-modulated feature maps
        """
        out_features = []

        # Generate anatomical attention from the highest-resolution feature (P3)
        base_feat = features[0]  # P3: highest resolution, best spatial detail
        attn_map = self.attention_net(base_feat)  # B, 1, H, W

        # Apply temperature to sharpen attention
        attn_map = torch.pow(attn_map, self.temperature.abs())

        # Apply attention to each scale
        for feat in features:
            # Resize attention to match feature resolution
            if feat.shape[2:] != attn_map.shape[2:]:
                scaled_attn = nn.functional.interpolate(
                    attn_map, size=feat.shape[2:], mode='bilinear', align_corners=False
                )
            else:
                scaled_attn = attn_map

            # Modulate features: enhance foreground, suppress background
            # Using residual connection to preserve original features
            modulated = feat * (0.3 + 0.7 * scaled_attn)
            out_features.append(modulated)

        return out_features


# ======================== MambaDecoderQueryEnhancement ========================
# Mamba增强解码器查询
# 创新点：在Decoder的Self-Attention之外增加并行Mamba分支，利用SS2D的
# 线性复杂度和长程建模能力来捕捉查询之间的顺序依赖关系

class MambaDecoderEnhancement(nn.Module):
    """Mamba-based query enhancement for DETR-style decoders.

    Operates parallel to standard self-attention in decoder layers.
    Applies 4-direction SS2D scanning to model long-range dependencies
    between object queries, compensating for the quadratic complexity
    limitation of standard multi-head attention.

    The Mamba output is gated-fused with the standard attention output
    via a learnable gate parameter, allowing the model to dynamically
    balance between local attention patterns and global Mamba context.
    """
    def __init__(self, d_model: int, num_heads: int = 8, d_state: int = 16, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        # Mamba branch: reshape queries to 2D for SS2D
        self.query_reshape_dim = int(d_model ** 0.5)
        self.mamba_norm = nn.LayerNorm(d_model)

        # Small conv to reshape to 2D spatial format for SS2D
        self.to_2d = nn.Sequential(
            nn.Linear(d_model, self.query_reshape_dim ** 2),
        )

        # SS2D for 2D query modeling
        self.ss2d = SS2D(
            d_model=self.query_reshape_dim,
            d_state=d_state,
            d_conv=3,
            expand=2,
            dropout=dropout,
        )

        self.from_2d = nn.Sequential(
            nn.Conv2d(self.query_reshape_dim, self.query_reshape_dim, 1),
            nn.Flatten(2),
            nn.Linear(self.query_reshape_dim ** 2, d_model),
        )

        # Learnable gate: controls Mamba vs Attention contribution
        self.gate = nn.Parameter(torch.tensor(0.3))

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, query_pos: torch.Tensor | None = None) -> torch.Tensor:
        """Enhance detector queries with Mamba context.

        Args:
            queries: (B, N, C) detector queries
            query_pos: (B, N, C) optional positional encoding

        Returns:
            Enhanced queries: (B, N, C)
        """
        B, N, C = queries.shape

        # Normalize
        normed = self.mamba_norm(queries)

        # Determine 2D reshape size
        h = w = int(N ** 0.5)
        if h * w != N:
            # Pad to nearest square
            target = int(math.ceil(N ** 0.5)) ** 2
            h = w = int(target ** 0.5)
            pad_len = target - N
            normed = torch.cat([normed, torch.zeros(B, pad_len, C, device=normed.device, dtype=normed.dtype)], dim=1)

        # Reshape to 2D: B, N, C → B, C', H, W
        mamba_feat = normed.reshape(B, h, w, C).permute(0, 3, 1, 2)  # B, C, H, W

        # Apply SS2D
        mamba_out = self.ss2d(mamba_feat)  # B, C, H, W

        # Back to sequence: B, C, H, W → B, N, C
        mamba_seq = mamba_out.permute(0, 2, 3, 1).reshape(B, h * w, C)

        if h * w > N:
            mamba_seq = mamba_seq[:, :N, :]

        mamba_seq = self.out_proj(mamba_seq)
        mamba_seq = self.dropout(mamba_seq)

        # Gated residual: queries are enhanced in-place
        gate_val = torch.sigmoid(self.gate)
        enhanced = queries + gate_val * mamba_seq

        return enhanced


# ======================== ChannelSpatialMambaBlock ========================
# 通道-空间双路径Mamba块
# 创新点：同时进行通道维度和空间维度的SS2D扫描，形成双路径信息流
# 通过可学习的融合权重动态组合两条路径的输出

class ChannelSpatialMambaBlock(nn.Module):
    """Dual-path Mamba block operating on both channel and spatial dimensions.

    Unlike standard SS2D which only scans spatially, this block applies:
    1. Spatial path: standard 4-direction SS2D on 2D feature maps
    2. Channel path: SS2D on transposed features (channels as spatial dim)
    3. Learned fusion of both paths via gate mechanism

    This dual-path design captures both spatial dependencies (where are
    lesions located?) and channel dependencies (which feature combinations
    indicate disease?), making it particularly effective for medical
    image analysis where subtle channel-wise patterns matter.
    """
    def __init__(self, dim: int, d_state: int = 16, dropout: float = 0.0):
        super().__init__()
        # Spatial path
        self.spatial_ss2d = SS2D(d_model=dim, d_state=d_state, d_conv=3, expand=2, dropout=dropout)
        self.spatial_norm = nn.LayerNorm(dim)

        # Channel path: treat channels as spatial dimension
        self.channel_dim = max(16, int(dim ** 0.5))
        self.ch_proj_in = nn.Conv2d(dim, self.channel_dim, 1)
        self.channel_ss2d = SS2D(d_model=self.channel_dim, d_state=d_state, d_conv=3, expand=2, dropout=dropout)
        self.ch_proj_out = nn.Conv2d(self.channel_dim, dim, 1)
        self.channel_norm = nn.LayerNorm(dim)

        # Fusion gate
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # Spatial path
        spatial_out = self.spatial_ss2d(x)
        spatial_out = spatial_out.permute(0, 2, 3, 1)
        spatial_out = self.spatial_norm(spatial_out)
        spatial_out = spatial_out.permute(0, 3, 1, 2)

        # Channel path: reshape C dimension as pseudo-spatial
        ch_feat = self.ch_proj_in(x)  # B, C_ch, H, W
        ch_out = self.channel_ss2d(ch_feat)  # B, C_ch, H, W
        ch_out = self.ch_proj_out(ch_out)  # B, C, H, W
        ch_out = ch_out.permute(0, 2, 3, 1)
        ch_out = self.channel_norm(ch_out)
        ch_out = ch_out.permute(0, 3, 1, 2)

        # Gated fusion
        gate_val = torch.sigmoid(self.gate)
        out = x + gate_val * spatial_out + (1 - gate_val) * ch_out

        return out


# ======================== M²-DETR 创新架构模块 ========================


class MambaFeaturePyramidNetwork(nn.Module):
    """Mamba-based Feature Pyramid Network (MFPN) for detection.

    A complete Mamba-driven feature pyramid that replaces traditional FPN
    with SS2D-based multi-scale feature fusion.  Combines:
    - Intra-scale Mamba enhancement at each pyramid level
    - Top-down semantic propagation via Mamba
    - Bottom-up detail propagation via Mamba
    - Global cross-scale Mamba context aggregation
    - Learnable fusion gates for adaptive feature combination

    Designed for 14-class chest X-ray pathology detection where lesions
    vary dramatically in scale (from tiny nodules to large effusions).

    Args:
        channels: List of channel counts for each pyramid level [P3, P4, P5, P6]
        d_state: SS2D state dimension
        d_conv: SS2D convolution kernel size
        expand: SS2D expansion ratio
        dropout: Dropout rate for Mamba blocks
    """

    def __init__(
        self,
        channels: list[int],
        d_state: int = 16,
        d_conv: int = 3,
        expand: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_scales = len(channels)
        assert self.num_scales >= 2, "MFPN requires at least 2 scales"

        # ── Intra-scale Mamba blocks ──
        self.intra_mamba = nn.ModuleList([
            SS2D(d_model=c, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)
            for c in channels
        ])

        # ── Top-down path: deeper → shallower ──
        self.top_down_mamba = nn.ModuleList([
            ChannelSpatialMambaBlock(dim=channels[i], d_state=d_state, dropout=dropout)
            for i in range(self.num_scales - 1)
        ])
        self.top_down_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels[i + 1], channels[i], 1),
                nn.BatchNorm2d(channels[i]),
                nn.SiLU(inplace=True),
            )
            for i in range(self.num_scales - 1)
        ])

        # ── Bottom-up path: shallower → deeper ──
        self.bottom_up_mamba = nn.ModuleList([
            ChannelSpatialMambaBlock(dim=channels[i + 1], d_state=d_state, dropout=dropout)
            for i in range(self.num_scales - 1)
        ])
        self.bottom_up_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1),
                nn.BatchNorm2d(channels[i + 1]),
                nn.SiLU(inplace=True),
            )
            for i in range(self.num_scales - 1)
        ])

        # ── Global cross-scale Mamba context ──
        common_dim = channels[0]
        self.scale_to_common = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, common_dim, 1),
                nn.BatchNorm2d(common_dim),
                nn.SiLU(inplace=True),
            )
            for c in channels
        ])
        self.global_mamba = SS2D(
            d_model=common_dim * self.num_scales,
            d_state=d_state * 2,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
        )
        self.common_to_scale = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(common_dim, c, 1),
                nn.BatchNorm2d(c),
                nn.SiLU(inplace=True),
            )
            for c in channels
        ])

        # ── Learnable fusion gates ──
        self.intra_gates = nn.ParameterList([
            nn.Parameter(torch.tensor(0.6)) for _ in range(self.num_scales)
        ])
        self.global_gates = nn.ParameterList([
            nn.Parameter(torch.tensor(0.3)) for _ in range(self.num_scales)
        ])

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.kernel_size != (1, 1):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        assert len(features) == self.num_scales, (
            f"MFPN expects {self.num_scales} scales, got {len(features)}"
        )

        # Step 1: Intra-scale Mamba enhancement
        intra_enhanced = []
        for i, feat in enumerate(features):
            out = self.intra_mamba[i](feat)
            gate = torch.sigmoid(self.intra_gates[i])
            intra_enhanced.append(feat + gate * out)

        # Step 2: Top-down path
        td_features = [intra_enhanced[-1]]
        for i in range(self.num_scales - 2, -1, -1):
            deeper = td_features[-1]
            proj = F.interpolate(
                self.top_down_proj[i](deeper),
                size=intra_enhanced[i].shape[2:],
                mode='bilinear',
                align_corners=False,
            )
            fused = intra_enhanced[i] + proj
            td_out = self.top_down_mamba[i](fused)
            td_features.insert(0, td_out)

        # Step 3: Bottom-up path
        bu_features = [td_features[0]]
        for i in range(self.num_scales - 1):
            shallower = bu_features[-1]
            proj = self.bottom_up_proj[i](shallower)
            fused = td_features[i + 1] + proj
            bu_out = self.bottom_up_mamba[i](fused)
            bu_features.append(bu_out)

        # Step 4: Global cross-scale Mamba context
        common_feats = []
        target_h, target_w = bu_features[0].shape[2:]
        for i, feat in enumerate(bu_features):
            if feat.shape[2:] != (target_h, target_w):
                feat = F.interpolate(feat, size=(target_h, target_w), mode='bilinear', align_corners=False)
            common_feats.append(self.scale_to_common[i](feat))

        common_cat = torch.cat(common_feats, dim=1)
        global_ctx = self.global_mamba(common_cat)
        global_splits = torch.chunk(global_ctx, self.num_scales, dim=1)

        outputs = []
        for i, feat in enumerate(bu_features):
            g_ctx = self.common_to_scale[i](global_splits[i])
            if g_ctx.shape[2:] != feat.shape[2:]:
                g_ctx = F.interpolate(g_ctx, size=feat.shape[2:], mode='bilinear', align_corners=False)
            gate = torch.sigmoid(self.global_gates[i])
            outputs.append(feat + gate * g_ctx)

        return outputs


class ContentAwareMambaQueryGenerator(nn.Module):
    """Content-aware query generator using Mamba processing.

    Instead of random or grid-based query initialization in DETR detectors,
    this module generates initial decoder queries by analyzing encoder
    features with Mamba scanning.  This produces content-adaptive queries
    that focus on regions with high activation (potential lesions), leading
    to faster convergence and better recall for small/atypical findings.

    The module:
    1. Processes multi-scale encoder features through Mamba
    2. Computes per-location saliency scores
    3. Selects top-K candidate positions
    4. Generates query embeddings from selected positions
    5. Adds learnable content embedding and position encoding

    Args:
        feature_dim: Encoder output feature dimension (typically 256)
        num_queries: Number of queries to generate
        d_state: SS2D state dimension
        num_scales: Number of feature pyramid levels to use
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_queries: int = 300,
        d_state: int = 16,
        num_scales: int = 4,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_queries = num_queries
        self.num_scales = num_scales

        # Mamba feature processor
        self.mamba_processor = nn.Sequential(
            SS2D(d_model=feature_dim, d_state=d_state, d_conv=3, expand=2),
            nn.Conv2d(feature_dim, feature_dim, 3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.SiLU(inplace=True),
        )

        # Saliency scorer: predict per-location importance
        self.saliency_conv = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 4, 3, padding=1),
            nn.BatchNorm2d(feature_dim // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(feature_dim // 4, 1, 1),
            nn.Sigmoid(),
        )

        # Query embedding generator: feature → query embedding
        self.query_embed_mlp = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.LayerNorm(feature_dim * 2),
            nn.GELU(),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
        )

        # Learnable global query bias
        self.global_query = nn.Parameter(torch.randn(1, feature_dim))
        self.query_pos_encoder = nn.Parameter(torch.randn(1, num_queries, feature_dim))

        nn.init.trunc_normal_(self.global_query, std=0.02)
        nn.init.trunc_normal_(self.query_pos_encoder, std=0.02)

    def forward(
        self, features: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Returns:
            query_embed: (1, num_queries, feature_dim) initial query embeddings
            roi_features: list of feature tensors per scale (for later refinement)
        """
        B = features[0].shape[0]

        processed = []
        for feat in features:
            # Process with Mamba
            feat_proc = self.mamba_processor(feat)
            processed.append(feat_proc)

        # Use the highest-resolution feature (P3) for saliency
        high_res_feat = processed[0]
        saliency = self.saliency_conv(high_res_feat).squeeze(1)  # (B, H, W)

        # Top-K selection based on saliency
        queries_list = []
        for b in range(B):
            s_map = saliency[b].flatten()  # (H*W,)
            f_map = high_res_feat[b].permute(1, 2, 0).reshape(-1, self.feature_dim)  # (H*W, C)

            # Select top-K positions
            if s_map.numel() >= self.num_queries:
                _, topk_idx = torch.topk(s_map, self.num_queries)
            else:
                # Pad with random selection if feature map is too small
                topk_idx_all = torch.topk(s_map, s_map.numel())[1]
                extra = torch.randint(0, s_map.numel(), (self.num_queries - s_map.numel(),), device=s_map.device)
                topk_idx = torch.cat([topk_idx_all, extra])

            selected_features = f_map[topk_idx]  # (num_queries, C)
            query_embed = self.query_embed_mlp(selected_features)  # (num_queries, C)
            queries_list.append(query_embed)

        queries = torch.stack(queries_list, dim=0)  # (B, num_queries, C)

        # Add learnable global query bias and position encoding
        queries = queries + self.query_pos_encoder

        return queries, processed


class MambaGuidedCrossAttention(nn.Module):
    """Mamba-guided cross-attention enhancement for DETR decoders.

    Enhances the standard DETR cross-attention by:
    1. Pre-processing encoder features with Mamba for global context
    2. Computing Mamba-based attention modulation
    3. Channel-wise feature gating for selective information flow

    This module is designed to be integrated into each decoder layer,
    working as a parallel enhancement to the existing cross-attention.

    Args:
        d_model: Feature dimension
        n_levels: Number of feature pyramid levels
        n_heads: Number of attention heads
        d_state: SS2D state dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        d_model: int = 256,
        n_levels: int = 4,
        n_heads: int = 8,
        d_state: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads

        # Mamba feature preprocessor
        self.mamba_preprocess = SS2D(
            d_model=d_model, d_state=d_state, d_conv=3, expand=2, dropout=dropout
        )

        # Attention modulation via Mamba
        self.attn_modulation = nn.Sequential(
            nn.Conv2d(d_model, d_model // 4, 1),
            nn.SiLU(inplace=True),
            ChannelSpatialMambaBlock(dim=d_model // 4, d_state=d_state // 2, dropout=dropout),
            nn.Conv2d(d_model // 4, n_heads * n_levels, 1),
            nn.Sigmoid(),
        )

        # Feature gate for channel-wise modulation
        self.feature_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(d_model, d_model // 8, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(d_model // 8, d_model, 1),
            nn.Sigmoid(),
        )

        # Layer norm
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, memory: torch.Tensor, memory_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            memory: Encoder output features (B*L, C, H, W) flattened
            memory_mask: Optional mask

        Returns:
            enhanced_memory: Mamba-enhanced features
            attn_weights: Attention modulation weights (None if not applicable)
        """
        B_flat, HW, C = memory.shape
        H = W = int(HW ** 0.5)
        x = memory.reshape(B_flat, H, W, C).permute(0, 3, 1, 2)  # (B*L, C, H, W)

        # Mamba preprocessing
        x_mamba = self.mamba_preprocess(x)  # (B*L, C, H, W)

        # Feature gating
        gate = self.feature_gate(x_mamba)
        x_gated = x + gate * x_mamba

        # Attention modulation weights
        attn_mod = self.attn_modulation(x_gated)  # (B*L, n_heads*n_levels, H, W)
        attn_mod = attn_mod.reshape(B_flat, self.n_heads * self.n_levels, HW)
        attn_mod = attn_mod.permute(0, 2, 1)  # (B*L, HW, n_heads*n_levels)

        # Reshape enhanced features back
        enhanced = x_gated.permute(0, 2, 3, 1).reshape(B_flat, HW, C)  # (B*L, HW, C)
        enhanced = self.norm(enhanced)

        return enhanced, attn_mod


class AdaptiveMambaRefinementHead(nn.Module):
    """Adaptive Mamba-based detection head for box refinement.

    Post-decoder refinement that uses Mamba to process all predicted
    boxes together, capturing global context and inter-object relationships.
    This helps suppress false positives and refine localization for
    difficult cases like overlapping lesions or subtle opacities.

    Key features:
    - Mamba processes all query outputs as a sequence for global context
    - Dual-path refinement: classification and regression
    - Uncertainty-aware confidence recalibration
    - Learnable residual connection for stability

    Args:
        d_model: Feature/query dimension
        num_classes: Number of detection classes
        d_state: SS2D state dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        d_model: int = 256,
        num_classes: int = 14,
        d_state: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes

        # Query context Mamba
        self.context_mamba = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
        )

        # Bounding box refinement
        self.bbox_refine = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),
        )

        # Classification refinement with uncertainty
        self.cls_refine = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_classes),
        )

        # Uncertainty estimation branch
        self.uncertainty = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

        # Learnable refinement strength
        self.bbox_strength = nn.Parameter(torch.tensor(0.15))
        self.cls_strength = nn.Parameter(torch.tensor(0.12))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.zeros_(self.bbox_refine[-1].weight)
        nn.init.zeros_(self.bbox_refine[-1].bias)
        nn.init.zeros_(self.cls_refine[-1].weight)
        nn.init.zeros_(self.cls_refine[-1].bias)

    def forward(
        self, queries: torch.Tensor, boxes: torch.Tensor, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            queries: Decoder output queries (B, N, d_model)
            boxes: Predicted boxes (B, N, 4)
            logits: Predicted class logits (B, N, num_classes)

        Returns:
            refined_boxes: Refined box predictions
            refined_logits: Refined class logits
            uncertainties: Per-box uncertainty estimates
        """
        B, N, _ = queries.shape

        # Global context via Mamba (process queries as sequence)
        queries_flat = queries.reshape(B * N, self.d_model)
        ctx = self.context_mamba(queries_flat)
        queries_ctx = ctx.reshape(B, N, self.d_model // 2)

        # Pad context back to d_model
        queries_ctx_padded = F.pad(queries_ctx, (0, self.d_model - self.d_model // 2))

        # Bounding box refinement
        bbox_delta = self.bbox_refine(queries)  # (B, N, 4)
        refined_boxes = boxes + torch.tanh(self.bbox_strength) * bbox_delta

        # Classification refinement
        cls_delta = self.cls_refine(queries)  # (B, N, num_classes)
        refined_logits = logits + torch.tanh(self.cls_strength) * cls_delta

        # Uncertainty estimation
        uncertainties = self.uncertainty(queries).squeeze(-1)  # (B, N)

        return refined_boxes, refined_logits, uncertainties


# ======================== 全弱类强化模块 ========================


class RareClassMambaFeatureBank(nn.Module):
    """Mamba-based feature memory bank for rare class enhancement.

    Maintains per-class feature prototypes and uses Mamba to compute
    inter-class relationships.  Generates class-aware attention biases
    that help the decoder focus on under-represented (rare) classes
    by injecting prototype information into query processing.

    Core mechanism:
    1. Per-class feature queues (FIFO, configurable max size)
    2. Running mean/variance for each class prototype
    3. Mamba-based inter-class relationship modeling
    4. Prototype-aware attention bias generation
    5. Query augmentation with rare-class feature hints

    This directly addresses the severe class imbalance in chest X-ray
    detection where Pneumothorax (0.60%), Atelectasis (0.89%),
    Consolidation (1.22%), ILD (2.19%), Calcification (2.31%), and
    Infiltration (2.90%) are dramatically under-represented compared
    to Lung Opacity (26.11%).

    Args:
        feature_dim: Encoder feature dimension (256)
        num_classes: Number of detection classes (14)
        max_queue_size: Max features stored per class
        d_state: SS2D state dimension
        momentum: EMA momentum for prototype update
        weak_class_threshold_ratio: Classes below this ratio of mean
            frequency are considered "rare" and get extra attention
    """

    def __init__(
        self,
        feature_dim: int = 256,
        num_classes: int = 14,
        max_queue_size: int = 256,
        d_state: int = 16,
        momentum: float = 0.9,
        weak_class_threshold_ratio: float = 0.3,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.max_queue_size = max_queue_size
        self.momentum = momentum
        self.weak_class_threshold_ratio = weak_class_threshold_ratio

        # Per-class feature queues (not registered as buffer - dynamic)
        self.register_buffer(
            'class_prototypes',
            torch.zeros(num_classes, feature_dim)
        )
        self.register_buffer(
            'class_counts',
            torch.zeros(num_classes, dtype=torch.long)
        )
        self.register_buffer(
            'class_variances',
            torch.ones(num_classes, feature_dim)
        )
        self.register_buffer(
            'weak_class_mask',
            torch.zeros(num_classes, dtype=torch.bool)
        )

        # Mamba for inter-class relationship modeling
        self.inter_class_mamba = SS2D(
            d_model=feature_dim,
            d_state=d_state,
            d_conv=3,
            expand=2,
            dropout=0.0,
        )

        # Prototype projector: maps prototype to attention bias
        self.prototype_to_attn = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid(),
        )

        # Rare class boost coefficient (learnable)
        self.rare_boost_scale = nn.Parameter(torch.tensor(1.5))

        self._initialized_prototypes = False

    def set_class_frequencies(self, class_frequencies: list[int]) -> None:
        """Set class frequencies and auto-detect weak classes."""
        freqs = torch.tensor(class_frequencies, dtype=torch.float32)
        mean_freq = freqs.mean()
        threshold = mean_freq * self.weak_class_threshold_ratio
        self.weak_class_mask.copy_((freqs < threshold))
        weak_names = [
            f'class_{i}' for i in range(self.num_classes)
            if self.weak_class_mask[i].item()
        ]
        self._initialized_prototypes = True

    def update(
        self,
        features: torch.Tensor,
        class_ids: torch.Tensor,
    ) -> None:
        """Update feature bank with new features from training batch.

        Args:
            features: (N, feature_dim) encoder features
            class_ids: (N,) class IDs for each feature
        """
        if features.numel() == 0:
            return

        for cls_idx in range(self.num_classes):
            mask = (class_ids == cls_idx)
            if not mask.any():
                continue
            cls_feats = features[mask]
            n_new = cls_feats.shape[0]

            if self.class_counts[cls_idx] == 0:
                self.class_prototypes[cls_idx] = cls_feats.mean(dim=0)
                self.class_variances[cls_idx] = cls_feats.var(dim=0, unbiased=False).clamp(min=1e-6)
            else:
                new_mean = cls_feats.mean(dim=0)
                new_var = cls_feats.var(dim=0, unbiased=False).clamp(min=1e-6)
                self.class_prototypes[cls_idx] = (
                    self.momentum * self.class_prototypes[cls_idx] + (1 - self.momentum) * new_mean
                )
                self.class_variances[cls_idx] = (
                    self.momentum * self.class_variances[cls_idx] + (1 - self.momentum) * new_var
                )

            self.class_counts[cls_idx] += n_new

    def get_rare_class_attention_bias(
        self, queries: torch.Tensor
    ) -> torch.Tensor | None:
        """Generate attention bias for rare class enhancement.

        Args:
            queries: (B, N, feature_dim) decoder queries

        Returns:
            attention_bias: (B, N, feature_dim) or None if no rare classes
        """
        if not self._initialized_prototypes:
            return None

        if not self.weak_class_mask.any():
            return None

        # Get rare class prototypes
        rare_indices = self.weak_class_mask.nonzero(as_tuple=False).squeeze(-1)
        rare_protos = self.class_prototypes[rare_indices]  # (K, C)
        rare_vars = self.class_variances[rare_indices]  # (K, C)

        if rare_protos.numel() == 0:
            return None

        # Use Mamba to model inter-class relationships
        proto_seq = rare_protos.unsqueeze(0)  # (1, K, C)
        proto_seq = proto_seq + rare_vars.unsqueeze(0) * 0.1

        # Apply Mamba along class dimension
        proto_enhanced = torch.zeros_like(proto_seq)
        for k in range(proto_seq.shape[1]):
            p = proto_seq[:, k:k+1, :]  # (1, 1, C)
            h, w = int(p.shape[-1] ** 0.5), int(p.shape[-1] ** 0.5)
            if h * w != p.shape[-1]:
                h = 16
                w = 16
            p_2d = p.reshape(-1, h, w).unsqueeze(0)
            p_out = self.inter_class_mamba(p_2d.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            proto_enhanced[:, k] = p_out.reshape(1, 1, -1)

        # Compute attention bias for each query
        B, N, C = queries.shape
        bias = torch.zeros(B, N, C, device=queries.device, dtype=queries.dtype)

        for k_idx, proto in enumerate(proto_enhanced[0]):
            proto_expanded = proto.unsqueeze(0).unsqueeze(0)  # (1, 1, C)
            concat = torch.cat([queries, proto_expanded.expand(B, N, C)], dim=-1)  # (B, N, 2C)
            attn = self.prototype_to_attn(concat)  # (B, N, C)
            bias = bias + attn * torch.tanh(self.rare_boost_scale)

        bias = bias / max(proto_enhanced.shape[1], 1)
        return bias

    def forward(
        self, queries: torch.Tensor
    ) -> torch.Tensor:
        """Apply rare-class attention bias to decoder queries."""
        bias = self.get_rare_class_attention_bias(queries)
        if bias is None:
            return queries
        return queries + 0.15 * bias


class AllClassAdaptiveBalancer(nn.Module):
    """All-class adaptive balancing for severe class imbalance.

    Provides a comprehensive class balancing system that:
    1. Auto-detects weak classes from data distribution
    2. Computes per-class loss weights adaptively
    3. Tracks per-class validation metrics for dynamic adjustment
    4. Applies class-specific focal loss modulation
    5. Integrates with both classification and regression losses

    The 14 chest X-ray classes have extreme imbalance:
    - Lung Opacity: 26.11%  vs  Pneumothorax: 0.60%  (43x difference)
    - 6 classes below 3% (Pneumothorax, Atelectasis, Consolidation,
      ILD, Calcification, Infiltration)

    The balancer uses three complementary strategies:
    - Frequency-based: inverse sqrt of class frequency (smooth weighting)
    - Metric-based: boost classes with low validation recall
    - Adaptive: dynamically adjust based on per-class loss trends

    Args:
        num_classes: Number of classes
        feature_dim: Feature dimension for quality estimation
        freq_smooth_alpha: Smoothing factor for frequency-based weights
        metric_momentum: EMA momentum for metric tracking
        min_weight: Minimum weight to prevent zero gradient
        max_weight: Maximum weight to prevent unstable training
    """

    def __init__(
        self,
        num_classes: int = 14,
        feature_dim: int = 256,
        freq_smooth_alpha: float = 0.5,
        metric_momentum: float = 0.9,
        min_weight: float = 0.3,
        max_weight: float = 4.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.freq_smooth_alpha = freq_smooth_alpha
        self.metric_momentum = metric_momentum
        self.min_weight = min_weight
        self.max_weight = max_weight

        # Frequency-based weights (set externally via class frequencies)
        self.register_buffer(
            'freq_weights',
            torch.ones(num_classes)
        )
        self.register_buffer(
            'metric_weights',
            torch.ones(num_classes)
        )
        self.register_buffer(
            'weak_class_mask',
            torch.zeros(num_classes, dtype=torch.bool)
        )

        # Per-class focal gamma (learnable per class)
        self.class_focal_gamma = nn.Parameter(
            torch.ones(num_classes) * 1.0
        )

        # Per-class uncertainty (learnable, for weight smoothing)
        self.class_log_uncertainty = nn.Parameter(
            torch.zeros(num_classes)
        )

        # Quality estimation network
        self.quality_estimator = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.GELU(),
            nn.Linear(feature_dim // 4, num_classes),
            nn.Sigmoid(),
        )

        self._freq_set = False
        self._total_samples: int = 0

    def set_class_frequencies(self, class_counts: list[int]) -> None:
        """Compute frequency-based weights from class instance counts.

        Uses inverse square root weighting which provides a smooth
        compromise between uniform and inverse frequency weighting:
        w_c = 1 / sqrt(freq_c / mean_freq + epsilon)
        """
        counts = torch.tensor(class_counts, dtype=torch.float32)
        total = counts.sum()
        self._total_samples = int(total)
        mean_count = counts.mean()

        # Smooth inverse sqrt weighting
        raw_weights = 1.0 / torch.sqrt(counts / mean_count + 1e-6)
        raw_weights = raw_weights / raw_weights.mean()

        # Detect weak classes (below 30% of mean)
        weak_threshold = mean_count * 0.30
        self.weak_class_mask.copy_(counts < weak_threshold)

        # Apply smooth clamping + extra boost for extreme rare classes
        clamped = torch.clamp(raw_weights, self.min_weight, self.max_weight)
        extreme_rare_mask = counts < mean_count * 0.10
        clamped[extreme_rare_mask] = clamped[extreme_rare_mask] * 1.25

        self.freq_weights.copy_(clamped)
        self._freq_set = True

    def update_metric_weights(
        self,
        per_class_recall: torch.Tensor,
        per_class_precision: torch.Tensor,
    ) -> None:
        """Update metric-based weights from validation statistics.

        Strategy:
        - Classes with recall < 0.3: significantly boost weight
        - Classes with recall < 0.5: moderately boost weight
        - Classes with high precision but low recall: boost (false negatives issue)
        - Use EMA for smooth updates
        """
        if per_class_recall.numel() != self.num_classes:
            return

        recall = per_class_recall.clamp(0.01, 1.0)
        precision = per_class_precision.clamp(0.01, 1.0)

        # Higher weight for low recall
        recall_weight = 1.0 / torch.sqrt(recall)
        recall_weight = recall_weight / recall_weight.mean()

        # Extra boost where precision >> recall (many false negatives)
        pr_ratio = precision / (recall + 1e-6)
        fn_penalty = pr_ratio / pr_ratio.mean()
        fn_penalty = fn_penalty.clamp(0.7, 1.5)

        combined = recall_weight * fn_penalty
        new_weights = torch.clamp(combined, self.min_weight, self.max_weight)

        # EMA update
        self.metric_weights.copy_(
            self.metric_momentum * self.metric_weights + (1 - self.metric_momentum) * new_weights
        )

    def get_class_weights(self) -> torch.Tensor:
        """Get combined per-class loss weights."""
        if not self._freq_set:
            return torch.ones(self.num_classes)

        combined = self.freq_weights * self.metric_weights
        combined = combined / combined.mean()
        combined = torch.clamp(combined, self.min_weight, self.max_weight)
        return combined

    def get_class_focal_gammas(self) -> torch.Tensor:
        """Get per-class focal loss gamma values.

        Weak classes get higher gamma to focus more on hard examples,
        while strong classes use lower gamma to prevent overfitting.
        """
        if not self._freq_set:
            return self.class_focal_gamma

        base_gamma = self.class_focal_gamma
        weak_boost = torch.where(
            self.weak_class_mask,
            torch.tensor(0.8, device=base_gamma.device),
            torch.tensor(0.0, device=base_gamma.device),
        )
        return (base_gamma + weak_boost).clamp(0.0, 3.0)

    def forward(
        self, features: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get current weights and quality estimates.

        Returns:
            class_weights: (num_classes,) loss weights
            quality_estimates: (num_classes,) or None
        """
        weights = self.get_class_weights()

        if features is not None and features.numel() > 0:
            quality = self.quality_estimator(features.mean(dim=0, keepdim=True)).squeeze(0)
        else:
            quality = None

        return weights, quality


# ======================== 测试 ========================

if __name__ == "__main__":
    print("=" * 60)
    print("Medical Mamba Modules - Self Test")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    x = torch.randn(2, 64, 32, 32).to(device)
    
    ss2d = SS2D(d_model=64, d_state=8, d_conv=2).to(device)
    out = ss2d(x)
    assert out.shape == x.shape, f"SS2D shape mismatch: {out.shape} vs {x.shape}"
    print(f"SS2D: {x.shape} -> {out.shape} OK")
    
    eff_ss2d = EfficientSS2D(64).to(device)
    out = eff_ss2d(x)
    print(f"EfficientSS2D: {x.shape} -> {out.shape} OK")
    
    fusion = MambaTransformerFusionBlock(64, num_heads=4, d_state=8).to(device)
    out = fusion(x)
    print(f"MambaTransformerFusionBlock: {x.shape} -> {out.shape} OK")
    
    mamba_attn = MedicalMambaAttention(64).to(device)
    out = mamba_attn(x)
    print(f"MedicalMambaAttention: {x.shape} -> {out.shape} OK")
    
    feat1 = torch.randn(2, 32, 64, 64).to(device)
    feat2 = torch.randn(2, 64, 32, 32).to(device)
    feat3 = torch.randn(2, 128, 16, 16).to(device)
    fusion_multi = MedicalMambaFusion([32, 64, 128]).to(device)
    outs = fusion_multi([feat1, feat2, feat3])
    for i, o in enumerate(outs):
        print(f"MedicalMambaFusion layer {i}: -> {o.shape} OK")
    
    calc = LesionAreaCalculator(mode='pixel')
    boxes = [[10, 20, 100, 80], [50, 50, 150, 120]]
    class_ids = [0, 1]
    class_names = ['Atelectasis', 'Cardiomegaly']
    results = calc.calculate_all_areas(boxes, class_ids, class_names)
    print(f"LesionAreaCalculator: {results['total_boxes']} boxes, "
          f"total_area={results['total_lesion_area_px']:.0f}px OK")
    
    early_stop = StrictEarlyStoppingV3(patience=5, min_epochs=3, weak_class_ids=[0, 1, 2])
    for epoch in range(20):
        metric = 0.15 + 0.02 * (1.0 - abs(epoch - 5) / 10.0) + np.random.uniform(-0.005, 0.005)
        should_stop, info = early_stop(metric, epoch)
        if should_stop:
            print(f"StrictEarlyStoppingV3: stopped at epoch {epoch}, "
                  f"reason={info['stop_reason']}, best={early_stop.best_metric:.4f}")
            break
    
    converter_info = {
        'pydicom_available': PYDICOM_AVAILABLE,
        'cv2_available': CV2_AVAILABLE,
        'supported_input': list(MedicalImageConverter.SUPPORTED_MEDICAL_FORMATS),
        'supported_output': list(MedicalImageConverter.SUPPORTED_OUTPUT_FORMATS),
    }
    print(f"MedicalImageConverter ready: {converter_info}")
    
    print("\nAll Medical Mamba Modules tested successfully!")