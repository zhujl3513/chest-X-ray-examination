"""基于YOLO深度学习与AI大模型的医学影像辅助诊断平台"""
from __future__ import annotations
import io
import os
import sys
import json
import base64
from datetime import datetime
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_SCRIPTS_DIR = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import torch

from scripts.utils.database_init import init_database as _db_init
from scripts.utils.db_operations import (
    register_user,
    login_user,
    save_analysis_record,
    get_user_records,
    get_record_detail,
    save_chat_history,
    get_chat_history
)

SKIP_VLM = os.environ.get("SKIP_VLM_LOAD", "0") == "1"
VLM_AVAILABLE = False

from scripts.report.medical_report_engine import (
    generate_full_report,
    build_structured_report,
    structured_to_markdown,
    structured_to_html,
    structured_to_json_str,
    validate_report,
)
REPORT_ENGINE_AVAILABLE = True

if not SKIP_VLM:
    try:
        from scripts.inference.vlm_reasoning import (
            vlm_enhanced_analysis, check_gpu_status, is_model_loaded, release_vlm_model,
            generate_medical_report_prompt
        )
        VLM_AVAILABLE = True
    except ImportError as e:
        pass

# 加载肺炎诊断提示词
def load_pneumonia_prompt():
    for prompt_name in ["肺炎诊断提示词1.md", "肺炎诊断提示词.md"]:
        prompt_path = _PROJECT_ROOT / "docs" / "prompts" / prompt_name
        try:
            if prompt_path.exists():
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception:
            pass
    return ""

PNEUMONIA_PROMPT = load_pneumonia_prompt()

def load_reference_reports():
    refs = {}
    for ref_name in ["优秀医疗报告1.txt", "优秀医疗报告2.txt"]:
        ref_path = _PROJECT_ROOT / "docs" / "misc" / ref_name
        try:
            if ref_path.exists():
                with open(ref_path, 'r', encoding='utf-8') as f:
                    refs[ref_name] = f.read()
        except Exception:
            pass
    return refs

REFERENCE_REPORTS = load_reference_reports()

st.set_page_config(
    page_title="🏥 智能肺炎辅助诊断系统",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #2c3e50;
    text-align: center;
    padding: 1rem 0;
    border-bottom: 3px solid #3498db;
    margin-bottom: 2rem;
}
.sub-header {
    font-size: 1.2rem;
    color: #7f8c8d;
    text-align: center;
    margin-bottom: 2rem;
}
.chat-message {
    padding: 1rem;
    border-radius: 10px;
    margin: 0.5rem 0;
}
.user-message {
    background-color: #e3f2fd;
    border-left: 4px solid #2196f3;
}
.assistant-message {
    background-color: #f1f8e9;
    border-left: 4px solid #4caf50;
}
.result-card {
    background-color: white;
    border-radius: 10px;
    padding: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


DISEASE_CLASSES = [
    "Aortic Enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "Interstitial Lung Disease", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other Lesion", "Pleural Effusion", "Pleural Thickening",
    "Pneumonia", "Pneumothorax"
]

DISEASE_CN = {
    "Aortic Enlargement": "主动脉增宽",
    "Atelectasis": "肺不张",
    "Calcification": "钙化",
    "Cardiomegaly": "心脏增大",
    "Consolidation": "实变",
    "Interstitial Lung Disease": "间质性肺病",
    "Infiltration": "浸润",
    "Lung Opacity": "肺不透明度",
    "Nodule/Mass": "结节/肿块",
    "Other Lesion": "其他病变",
    "Pleural Effusion": "胸腔积液",
    "Pleural Thickening": "胸膜增厚",
    "Pneumonia": "肺纤维化",
    "Pneumothorax": "气胸"
}


def init_app():
    db_path = _PROJECT_ROOT / "sqlite" / "pneumonia_db.sqlite"
    if not db_path.exists():
        _db_init(str(db_path))
    
    # 初始化 session state
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "user_id" not in st.session_state:
        st.session_state.user_id = None
    if "username" not in st.session_state:
        st.session_state.username = None


def load_yolo_model():
    try:
        _patch_ultralytics_custom_modules(enable_custom_arch=False)
        model_path = _PROJECT_ROOT / "runs" / "detect" / "train_v1_from_scratch_currentparams_20260419_230303" / "weights" / "epoch37.pt"
        
        if not os.path.exists(model_path):
            return None, f"模型文件不存在: {model_path}"
        
        # 加载模型
        from ultralytics import YOLO
        model = YOLO(model_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        return model, f"模型加载成功！\n路径: {model_path}\n运行设备: {device}"
        
    except Exception as e:
        import traceback
        return None, f"模型加载失败: {str(e)}\n{traceback.format_exc()}"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return float(raw)


def _patch_ultralytics_custom_modules(enable_custom_arch: bool = False):
    """注册自定义模块"""
    import importlib
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    tasks_module = importlib.import_module("ultralytics.nn.tasks")
    modules_module = importlib.import_module("ultralytics.nn.modules")
    block_module = importlib.import_module("ultralytics.nn.modules.block")
    loss_module = importlib.import_module("ultralytics.utils.loss")
    cbam_cls = modules_module.CBAM
    head_module = importlib.import_module("ultralytics.nn.modules.head")
    conv_cls = modules_module.Conv
    dwconv_cls = modules_module.DWConv
    original_detect_cls = head_module.Detect
    original_c3k2_cls = block_module.C3k2

    class MedicalSimAM(nn.Module):
        def __init__(self, e_lambda: float = 1e-4):
            super().__init__()
            self.e_lambda = float(e_lambda)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[2:]
            n = max(h * w - 1, 1)
            mean = x.mean(dim=(2,3), keepdim=True)
            centered_square = (x - mean).pow(2)
            variance = centered_square.sum(dim=(2,3), keepdim=True) / n
            attention = centered_square / (4 * (variance + self.e_lambda)) + 0.5
            return x * torch.sigmoid(attention)
    
    class MedicalCBAM(nn.Module):
        def __init__(self, kernel_size: int = 7):
            super().__init__()
            self.kernel_size = int(kernel_size)
            self.block: nn.Module | None = None
        
        def forward(self, x):
            if self.block is None:
                self.block = cbam_cls(int(x.shape[1]), kernel_size=self.kernel_size).to(x.device)
            return self.block(x)
    
    class MedicalDeformConv(nn.Module):
        def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, p: int | None = None, g: int = 1):
            super().__init__()
            padding = k // 2 if p is None else p
            self.offset = nn.Conv2d(c1, 2 * k * k * g, k, s, padding)
            self.use_dcn = False
            try:
                from torchvision.ops import DeformConv2d
                self.conv = DeformConv2d(c1, c2, k, s, padding, groups=g, bias=False)
                self.use_dcn = True
            except Exception:
                self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=g, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = nn.SiLU()
        
        def forward(self, x):
            if self.use_dcn:
                x = self.conv(x, self.offset(x))
            else:
                x = self.conv(x)
            return self.act(self.bn(x))
    
    class MedicalDCNBottleneck(nn.Module):
        def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 1.0):
            super().__init__()
            hidden = max(int(c2 * e), 1)
            self.cv1 = conv_cls(c1, hidden, 1, 1)
            self.cv2 = MedicalDeformConv(hidden, c2, 3, 1, g=g)
            self.cv3 = MedicalDeformConv(c2, c2, 3, 1, g=g)
            self.add = shortcut and c1 == c2
        
        def forward(self, x):
            y = self.cv3(self.cv2(self.cv1(x)))
            return x + y if self.add else y
    
    class MedicalC3k2DCN(original_c3k2_cls):
        def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True):
            super().__init__(c1=c1, c2=c2, n=n, c3k=c3k, e=e, attn=attn, g=g, shortcut=shortcut)
            self.m = nn.ModuleList(MedicalDCNBottleneck(self.c, self.c, shortcut=shortcut, g=g, e=1.0) for _ in range(n))
    
    class MedicalMambaBlock(nn.Module):
        def __init__(self, c, expansion=1.5, kernel_size=7, dropout=0.0):
            super().__init__()
            hidden = max(int(c * expansion), 64)
            kernel = max(int(kernel_size), 3)
            if kernel % 2 == 0:
                kernel +=1
            self.norm = nn.LayerNorm(c)
            self.in_proj = nn.Linear(c, hidden*2)
            self.dwconv = nn.Conv1d(hidden, hidden, kernel, padding=kernel//2, groups=hidden)
            self.out_proj = nn.Linear(hidden, c)
            self.dropout = nn.Dropout(float(dropout))
            self.gamma = nn.Parameter(torch.ones(c)*1e-2)
        
        def forward(self, x):
            b,c,h,w = x.shape
            tokens = x.flatten(2).transpose(1,2)
            residual = tokens
            tokens = self.norm(tokens)
            value, gate = self.in_proj(tokens).chunk(2, dim=-1)
            value = self.dwconv(value.transpose(1,2)).transpose(1,2)
            value = F.silu(value) * torch.sigmoid(gate)
            value = self.dropout(self.out_proj(value)) * self.gamma.view(1,1,-1)
            tokens = residual + value
            return tokens.transpose(1,2).reshape(b,c,h,w)
    
    class MedicalLiteTransformer(nn.Module):
        def __init__(self, c, num_heads=4, mlp_ratio=2.0, pool_size=32, dropout=0.0):
            super().__init__()
            heads = max(int(num_heads), 1)
            while heads > 1 and c % heads != 0:
                heads -= 1
            hidden = max(int(c * mlp_ratio), c)
            self.pool_size = max(int(pool_size), 8)
            self.norm1 = nn.LayerNorm(c)
            self.attn = nn.MultiheadAttention(c, heads, dropout=float(dropout), batch_first=True)
            self.norm2 = nn.LayerNorm(c)
            self.mlp = nn.Sequential(nn.Linear(c, hidden), nn.SiLU(), nn.Dropout(float(dropout)), nn.Linear(hidden, c))
            self.fuse = conv_cls(c, c, 1, 1)
            self.gamma_attn = nn.Parameter(torch.ones(c)*1e-2)
            self.gamma_mlp = nn.Parameter(torch.ones(c)*1e-2)
        
        def forward(self, x):
            b,c,h,w = x.shape
            pooled = x
            if max(h,w) > self.pool_size:
                pooled = F.adaptive_avg_pool2d(x, (min(h,self.pool_size), min(w,self.pool_size)))
            _, _, ph, pw = pooled.shape
            tokens = pooled.flatten(2).transpose(1,2)
            attn_in = self.norm1(tokens)
            attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
            tokens = tokens + attn_out * self.gamma_attn.view(1,1,-1)
            tokens = tokens + self.mlp(self.norm2(tokens)) * self.gamma_mlp.view(1,1,-1)
            features = tokens.transpose(1,2).reshape(b,c,ph,pw)
            if (ph,pw) != (h,w):
                features = F.interpolate(features, size=(h,w), mode='bilinear', align_corners=False)
            return x + self.fuse(features)
    
    class MedicalDetect(original_detect_cls):
        def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
            if not ch and isinstance(reg_max, (list, tuple)):
                ch = tuple(int(channel) for channel in reg_max)
                reg_max = 16
            if isinstance(end2end, (list, tuple)):
                if not ch:
                    ch = tuple(int(channel) for channel in end2end)
                end2end = False
            try:
                super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
            except TypeError:
                super().__init__(nc=nc, ch=ch)
                if hasattr(self, 'reg_max'):
                    self.reg_max = int(reg_max)
                if hasattr(self, 'no'):
                    self.no = self.nc + self.reg_max * 4
                if hasattr(self, 'end2end'):
                    self.end2end = bool(end2end)
            hidden_channels = [max(int(channel), max(int(channel)//2, 32)) for channel in ch]
            self.box_refine = nn.ModuleList(nn.Sequential(conv_cls(channel, hidden, 1), MedicalSimAM(), conv_cls(hidden, channel, 1)) for channel, hidden in zip(ch, hidden_channels))
            self.cls_refine = nn.ModuleList(nn.Sequential(dwconv_cls(channel, channel, 3), MedicalSimAM(), conv_cls(channel, channel, 1)) for channel in ch)
        
        def _refine_features(self, x):
            return [self.box_refine[i](x[i]) for i in range(self.nl)], [self.cls_refine[i](x[i]) for i in range(self.nl)]
        
        def forward_head(self, x, box_head=None, cls_head=None):
            if box_head is None or cls_head is None:
                return {}
            b = x[0].shape[0]
            box_feats, cls_feats = self._refine_features(x)
            boxes = torch.cat([box_head[i](box_feats[i]).view(b, 4*self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([cls_head[i](cls_feats[i]).view(b, self.nc, -1) for i in range(self.nl)], dim=-1)
            return {'boxes': boxes, 'scores': scores, 'feats': cls_feats}
    
    class MedicalEfficientNetAuxClassifier(nn.Module):
        def __init__(self, ch, model_path, dropout=0.1, trainable=False):
            super().__init__()
            channels = tuple(int(channel) for channel in ch) if ch else (128,)
            fused_channels = 96
            self.trainable = bool(trainable)
            self.projections = nn.ModuleList(conv_cls(channel, fused_channels, 1, 1) for channel in channels)
            self.fuse = nn.Sequential(conv_cls(fused_channels * len(channels), 128, 3, 1), MedicalSimAM(), nn.Conv2d(128, 3, 1, 1, bias=True))
            self.classifier = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(128, 1))
        
        def forward(self, feats):
            target_h = max(int(feat.shape[2]) for feat in feats)
            target_w = max(int(feat.shape[3]) for feat in feats)
            fused_inputs = []
            for proj, feat in zip(self.projections, feats):
                p = proj(feat)
                if p.shape[2] != target_h or p.shape[3] != target_w:
                    p = F.interpolate(p, size=(target_h, target_w), mode='bilinear', align_corners=False)
                fused_inputs.append(p)
            pseudo_rgb = self.fuse(torch.cat(fused_inputs, dim=1))
            return self.classifier(F.adaptive_avg_pool2d(pseudo_rgb, (1,1)).flatten(1))
    
    class MedicalMultiTaskDetect(MedicalDetect):
        def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
            super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
            aux_input_dim = max(sum(int(channel) for channel in ch), int(ch[-1]) if ch else 128)
            aux_hidden = max(min(aux_input_dim // 2, 512), 128)
            self.aux_pool = nn.AdaptiveAvgPool2d(1)
            self.aux_classifier = nn.Sequential(nn.Linear(aux_input_dim, aux_hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(aux_hidden, 1))
            self.last_aux_logits = None
        
        def forward_head(self, x, box_head=None, cls_head=None):
            if box_head is None or cls_head is None:
                self.last_aux_logits = None
                return {}
            b = x[0].shape[0]
            box_feats, cls_feats = self._refine_features(x)
            pooled = [self.aux_pool(cf).flatten(1) for cf in cls_feats]
            self.last_aux_logits = self.aux_classifier(torch.cat(pooled, dim=1)).view(b, 1)
            boxes = torch.cat([box_head[i](box_feats[i]).view(b, 4*self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([cls_head[i](cls_feats[i]).view(b, self.nc, -1) for i in range(self.nl)], dim=-1)
            return {'boxes': boxes, 'scores': scores, 'feats': cls_feats, 'aux_logits': self.last_aux_logits}
    
    class MedicalBboxLoss(loss_module.BboxLoss):
        def __init__(self, reg_max=16):
            super().__init__(reg_max)
            self.top_weight = _env_float('BIYESHEJI_CIOU_TOP_WEIGHT', 1.0)
            self.bottom_weight = _env_float('BIYESHEJI_CIOU_BOTTOM_WEIGHT', 1.0)
            self.left_weight = _env_float('BIYESHEJI_CIOU_LEFT_WEIGHT', 1.0)
            self.right_weight = _env_float('BIYESHEJI_CIOU_RIGHT_WEIGHT', 1.0)
            self.dice_gain = _env_float('BIYESHEJI_DICE_LOSS_GAIN', 0.0)
        
        def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz=None, stride=None):
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            if weight.numel() == 0:
                z = pred_dist.sum() * 0.0
                return z, z
            fg_t = target_bboxes[fg_mask]
            if imgsz is not None:
                scale = torch.as_tensor(imgsz, device=target_bboxes.device, dtype=target_bboxes.dtype).flatten()
                img_h = float(scale[0].item()) if scale.numel()>0 else 1.0
                img_w = float(scale[1].item()) if scale.numel()>1 else img_h
            else:
                img_w = float(fg_t[:, 2].amax().detach().item()) if fg_t.numel()>0 else 1.0
                img_h = float(fg_t[:, 3].amax().detach().item()) if fg_t.numel()>0 else 1.0
            img_w = max(img_w, 1.0)
            img_h = max(img_h, 1.0)
            cx = (((fg_t[:,0]+fg_t[:,2])*0.5)/img_w).clamp(0.0,1.0)
            cy = (((fg_t[:,1]+fg_t[:,3])*0.5)/img_h).clamp(0.0,1.0)
            horizontal_w = (1.0-cx)*self.left_weight + cx*self.right_weight
            vertical_w = (1.0-cy)*self.top_weight + cy*self.bottom_weight
            direction_w = ((horizontal_w + vertical_w)*0.5).unsqueeze(-1)
            safe_sum = torch.as_tensor(target_scores_sum, device=pred_dist.device, dtype=pred_dist.dtype).clamp_min(1e-6)
            iou = loss_module.bbox_iou(pred_bboxes[fg_mask], fg_t, xywh=False, CIoU=True)
            iou = torch.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)
            loss_iou = ((1.0 - iou)*weight*direction_w).sum()/safe_sum
            if self.dice_gain>0:
                pred_f = pred_bboxes[fg_mask]
                x1i = torch.maximum(pred_f[:,0], fg_t[:,0])
                y1i = torch.maximum(pred_f[:,1], fg_t[:,1])
                x2i = torch.minimum(pred_f[:,2], fg_t[:,2])
                y2i = torch.minimum(pred_f[:,3], fg_t[:,3])
                wi = (x2i - x1i).clamp_min(0.0)
                hi = (y2i - y1i).clamp_min(0.0)
                inter = wi * hi
                pred_a = ((pred_f[:,2]-pred_f[:,0]).clamp_min(0.0)) * ((pred_f[:,3]-pred_f[:,1]).clamp_min(0.0))
                target_a = ((fg_t[:,2]-fg_t[:,0]).clamp_min(0.0)) * ((fg_t[:,3]-fg_t[:,1]).clamp_min(0.0))
                dice = (2.0*inter +1e-6)/(pred_a + target_a +1e-6)
                dice = torch.nan_to_num(dice, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(-1)
                loss_dice = ((1.0 - dice)*weight*direction_w).sum()/safe_sum
                loss_iou = loss_iou + loss_dice * self.dice_gain
            if self.dfl_loss:
                target_l = loss_module.bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max -1)
                loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_l[fg_mask]) * weight
                loss_dfl = torch.nan_to_num(loss_dfl, nan=0.0, posinf=0.0, neginf=0.0)
                loss_dfl = loss_dfl.sum() / safe_sum
            else:
                loss_dfl = pred_dist.sum() *0.0
            return loss_iou, loss_dfl
    
    class MedicalMultiTaskDetectionLoss(loss_module.v8DetectionLoss):
        def __init__(self, model, tal_topk=10):
            super().__init__(model, tal_topk=tal_topk)
            self._head = model.model[-1]
            self.aux_gain = _env_float('BIYESHEJI_MULTITASK_CLS_GAIN', 0.35)
        
        def forward(self, preds, batch):
            feats = preds[1] if isinstance(preds, (list, tuple)) else None
            aux_logits = None
            if feats is not None and isinstance(feats, dict) and 'aux_logits' in feats:
                aux_logits = feats['aux_logits']
            loss_box, loss_cls, loss_dfl = super().forward(preds, batch)
            if aux_logits is not None and 'cls' in batch:
                cls_labels = batch['cls'].view(-1)
                b_size = int(len(cls_labels) // len(batch['img']) if batch.get('img', None) is not None else 1)
                binary_target = torch.zeros(b_size, dtype=torch.float32, device=aux_logits.device)
                if 'batch_idx' in batch:
                    unique_indices = batch['batch_idx'].unique()
                    if unique_indices.numel()>0:
                        pos_mask = cls_labels >=0
                        if pos_mask.any():
                            pos_indices = batch['batch_idx'][pos_mask].unique()
                            if pos_indices.numel()>0:
                                binary_target[pos_indices.long()] =1.0
                loss_aux = F.binary_cross_entropy_with_logits(aux_logits.view_as(binary_target), binary_target)
                loss_cls = loss_cls + loss_aux * self.aux_gain
            return loss_box, loss_cls, loss_dfl
    
    for cls in (MedicalSimAM, MedicalCBAM, MedicalDeformConv, MedicalDCNBottleneck, MedicalC3k2DCN,
                MedicalMambaBlock, MedicalLiteTransformer, MedicalDetect,
                MedicalEfficientNetAuxClassifier, MedicalMultiTaskDetect):
        cls.__module__ = 'ultralytics.nn.tasks'
        cls.__qualname__ = cls.__name__
        globals()[cls.__name__] = cls
    
    for loss_cls in (MedicalBboxLoss, MedicalMultiTaskDetectionLoss):
        loss_cls.__module__ = 'ultralytics.utils.loss'
        loss_cls.__qualname__ = loss_cls.__name__
        globals()[loss_cls.__name__] = loss_cls
        setattr(loss_module, loss_cls.__name__, loss_cls)
    
    head_module.MedicalDetect = MedicalDetect
    head_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect
    head_module.MedicalEfficientNetAuxClassifier = MedicalEfficientNetAuxClassifier
    modules_module.MedicalSimAM = MedicalSimAM
    modules_module.MedicalCBAM = MedicalCBAM
    modules_module.MedicalDeformConv = MedicalDeformConv
    modules_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    modules_module.MedicalC3k2DCN = MedicalC3k2DCN
    modules_module.MedicalMambaBlock = MedicalMambaBlock
    modules_module.MedicalLiteTransformer = MedicalLiteTransformer
    tasks_module.MedicalSimAM = MedicalSimAM
    tasks_module.MedicalCBAM = MedicalCBAM
    tasks_module.MedicalDeformConv = MedicalDeformConv
    tasks_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    tasks_module.MedicalC3k2DCN = MedicalC3k2DCN
    tasks_module.MedicalMambaBlock = MedicalMambaBlock
    tasks_module.MedicalLiteTransformer = MedicalLiteTransformer
    tasks_module.MedicalDetect = MedicalDetect
    tasks_module.MedicalEfficientNetAuxClassifier = MedicalEfficientNetAuxClassifier
    tasks_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect
    tasks_module._biyesheji_custom_modules_registered = True
    if enable_custom_arch:
        selected = MedicalMultiTaskDetect if _env_bool('BIYESHEJI_MULTITASK_CLS', False) else MedicalDetect
        head_module.Detect = selected
        block_module.C3k2 = MedicalC3k2DCN
        modules_module.C3k2 = MedicalC3k2DCN
        tasks_module.Detect = selected
        tasks_module.C3k2 = MedicalC3k2DCN
        tasks_module._biyesheji_custom_modules_arch_patch = True


def convert_to_8bit_rgb(image: Image.Image) -> Image.Image:
    """将16位或其他图像模式转换为8位RGB"""
    img_np = np.array(image)
    if img_np.dtype == np.uint16:
        img_np = (img_np / 256).astype(np.uint8)
    elif img_np.dtype in (np.int16, np.int32, np.int64, np.float16, np.float32, np.float64):
        img_np = np.clip(img_np, 0, 65535).astype(np.float32)
        img_np = (img_np / 256).astype(np.uint8)
    
    if len(img_np.shape) == 2:
        return Image.fromarray(img_np, 'L').convert('RGB')
    elif len(img_np.shape) == 3:
        if img_np.shape[2] == 4:
            return Image.fromarray(img_np).convert('RGB')
        elif img_np.shape[2] == 1:
            img_np = img_np.squeeze(2)
            return Image.fromarray(img_np, 'L').convert('RGB')
        elif img_np.shape[2] == 3:
            return Image.fromarray(img_np)
    return image.convert('RGB')


def enrich_detection_descriptions(detections: list, image_size: tuple[int, int]) -> list:
    """补充更细粒度的部位提示词，供 VLM 和页面展示复用。"""
    try:
        from scripts.report.yolo_medgemma_zh_report_pipeline import enrich_detection_records

        width, height = image_size
        return enrich_detection_records(detections, width, height)
    except Exception as e:
        print(f"细粒度部位提示词增强失败，保留原始检测结果: {e}")
        return detections


def draw_detections_on_image(image: Image.Image, results, conf_threshold: float = 0.25):
    """在图像上绘制检测结果"""
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        font_small = ImageFont.load_default()
    
    color_map = {
        "Pneumonia": "#ff0000",
        "Lung Opacity": "#ff6600",
        "Cardiomegaly": "#ff00ff",
        "Pleural Effusion": "#00ffff",
        "Consolidation": "#ff9966",
        "Nodule/Mass": "#ffff00",
        "default": "#00ff00"
    }
    
    detections = []
    
    if results and len(results) > 0:
        result = results[0]
        if hasattr(result, 'boxes') and result.boxes is not None:
            boxes = result.boxes
            for i, box in enumerate(boxes):
                conf = float(box.conf[0]) if hasattr(box, 'conf') else 0
                if conf < conf_threshold:
                    continue
                
                cls_id = int(box.cls[0]) if hasattr(box, 'cls') else 0
                class_name = DISEASE_CLASSES[cls_id] if cls_id < len(DISEASE_CLASSES) else "Unknown"
                class_cn = DISEASE_CN.get(class_name, class_name)
                
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box, 'xyxy') else box.xyxy[0]
                x1, y1, x2, y2 = map(int, xyxy)
                
                color = color_map.get(class_name, color_map["default"])
                
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                
                label = f"{class_cn} {conf:.2f}"
                text_bbox = draw.textbbox((x1, y1 - 20), label, font=font)
                draw.rectangle(text_bbox, fill=color)
                draw.text((x1 + 5, y1 - 18), label, fill="white", font=font)
                
                draw.ellipse([x1, y1, x1 + 25, y1 + 25], fill=color)
                draw.text((x1 + 8, y1 + 3), str(i+1), fill="white", font=font_small)
                
                detections.append({
                    "id": i+1,
                    "class": class_name,
                    "class_cn": class_cn,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "area": (x2-x1)*(y2-y1)
                })

    detections = enrich_detection_descriptions(detections, image.size)
    return image, detections


def generate_medical_report(detections: list, patient_info: dict, image_shape: tuple):
    """生成医学分析报告 - 基于新版报告引擎"""
    try:
        result = generate_full_report(
            detections=detections,
            patient_info=patient_info,
            image_shape=image_shape,
            model_name="YOLO11/RF-DETR胸部X线检测模型",
            output_format="all",
        )
        return result["markdown"]
    except Exception as e:
        print(f"报告引擎生成失败，使用备用方案: {e}")
        return _generate_fallback_report(detections, patient_info, image_shape)


def _generate_fallback_report(detections: list, patient_info: dict, image_shape: tuple) -> str:
    """备用报告生成（报告引擎不可用时）。"""
    img_h, img_w = image_shape[:2]
    count = len(detections)
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    report_id = datetime.now().strftime('%Y%m%d%H%M%S')

    lines = [
        "# 医学影像AI辅助分析报告",
        f"**报告编号：** {report_id}",
        f"**生成时间：** {now_str}",
        "",
        "## 患者基本信息",
        f"- 姓名: {patient_info.get('name', '未填写')}",
        f"- 年龄: {patient_info.get('age', '未填写')} 岁",
        f"- 性别: {patient_info.get('gender', '未填写')}",
        f"- 主要症状: {patient_info.get('symptoms', '未填写')}",
        "",
        "## AI影像学发现",
    ]
    if count == 0:
        lines.append("AI模型未检测到明显病理性改变。")
    else:
        lines.append(f"共检测到 {count} 处异常区域：")
        for d in detections:
            cls_name = d.get('class_cn', d.get('class', 'Unknown'))
            conf = d.get('confidence', 0.0)
            lines.append(f"- {cls_name} (置信度 {conf*100:.1f}%)")
    lines.extend([
        "",
        "## 免责声明",
        "本报告由AI辅助系统生成，仅供临床参考，不能替代专业医生的诊断。",
    ])
    return "\n".join(lines)


def display_medical_report(detections: list, patient_info: dict, image_shape: tuple, medical_report: str | None = None):
    """使用Streamlit组件美观地显示报告（v2.0增强版）。"""
    img_h, img_w = image_shape[:2]

    if medical_report:
        st.header("医学影像AI辅助分析报告")
        st.caption(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if detections:
            _show_detection_summary_table(detections)
            st.divider()
        st.markdown(medical_report)
        return

    try:
        structured = build_structured_report(
            detections=detections,
            patient_info=patient_info,
            image_shape=image_shape,
        )
        quality = score_report_quality(structured)
    except Exception as e:
        print(f"结构化报告构建失败: {e}")
        _show_legacy_display(detections, patient_info, image_shape)
        return

    # ═══ 报告头部 ═══
    st.header("医学影像AI辅助分析报告 v2.0")
    meta = structured["report_metadata"]
    col1, col2, col3 = st.columns(3)
    col1.caption(f"生成时间：{meta['generated_at']}")
    col2.caption(f"报告编号：{meta['report_id']}")
    col3.caption(f"引擎版本：{meta.get('engine_version', '2.0')}")

    # 质量评分卡片
    if quality:
        pct = quality["percentage"]
        grade = quality["grade"]
        color = "green" if pct >= 85 else "orange" if pct >= 70 else "red"
        with st.expander(f"报告质量评估：{grade} ({pct}%)", expanded=False):
            dims = quality.get("dimension_scores", {})
            dim_max = quality.get("dimension_max", {})
            for dim_name, dim_label in [
                ("completeness", "完整性"), ("professionalism", "专业性"),
                ("clinical_value", "临床价值"), ("structure", "结构规范"), ("safety", "安全性")
            ]:
                s = dims.get(dim_name, 0)
                m = dim_max.get(dim_name, 1)
                st.progress(s / m if m > 0 else 0, f"{dim_label}: {s}/{m}")

    # ═══ 第一部分：标准化AI影像报告 ═══
    st.divider()
    st.subheader("第一部分：智能医学影像分析报告")

    with st.expander("患者基本信息", expanded=True):
        patient = structured["patient_info"]
        cols = st.columns(3)
        cols[0].metric("姓名", patient["name"])
        cols[1].metric("年龄", f"{patient['age']} 岁" if patient["age"] != "未填写" else "未填写")
        cols[2].metric("性别", patient["gender"])
        st.caption(f"主要症状：{patient['chief_complaint']}")
        st.caption(f"症状持续时间：{patient['symptom_duration']}")
        st.caption(f"既往病史：{patient['medical_history']}")

    st.divider()

    findings = structured.get("findings", [])
    if not findings:
        st.info("✅ AI模型未检测到明显的病理性改变，建议结合临床症状综合判断。")
    else:
        overall = structured.get("overall_assessment", {})

        st.subheader("🔍 影像学发现")
        st.markdown(f"共检测到 **{len(findings)}** 处异常区域")
        _show_detection_summary_table(detections)

        # 主要发现
        primary = structured.get("primary_finding", {})
        if primary:
            st.subheader("主要发现")
            st.markdown(f"**主要病变：** {primary['class_name_cn']}（AI置信度 {primary['confidence_str']}）")
            st.markdown(f"**影像学特征：** {primary.get('imaging_terms', primary.get('description', ''))}")
            st.markdown(f"**位置：** {primary['location_description']}")
            st.markdown(f"**临床意义：** {primary['clinical_significance']}")

        # 逐项详析
        st.subheader("逐项详析")
        for f in findings:
            sev = f["severity"]
            sev_icon = {"critical": "🛑", "severe": "🔴", "moderate": "🟡", "mild": "🟢"}.get(sev, "⚪")
            sev_label = {"critical": "危急", "severe": "严重", "moderate": "中等", "mild": "轻度"}.get(sev, "待评估")
            with st.expander(f"{sev_icon} 发现{f['id']}：{f['class_name_cn']}（置信度 {f['confidence_str']}, {sev_label}）", expanded=(sev in ("critical", "severe"))):
                st.markdown(f"**影像学特征：** {f.get('imaging_terms', f.get('description', ''))}")
                st.markdown(f"**位置：** {f['location_description']}")
                st.markdown(f"**可能病因：** {'; '.join(f['common_causes'])}")
                if f.get("clinical_correlation"):
                    st.markdown(f"**临床关联：** {f['clinical_correlation']}")
                if f.get("red_flags"):
                    st.warning("⚠️ 警示信号：" + "；".join(f["red_flags"]))

    # ═══ 第二部分：高阶临床决策支持 ═══
    st.divider()
    st.subheader("第二部分：病情深度剖析与临床路径建议")

    if findings:
        overall = structured.get("overall_assessment", {})

        # 🩺 鉴别诊断
        st.subheader("🩺 鉴别诊断分析")
        st.markdown("**A. 多模态证据交叉验证**")
        from scripts.report.medical_report_engine import _build_textual_evidence, _build_imaging_evidence, _analyze_consistency
        textual = _build_textual_evidence(structured["patient_info"])
        imaging = _build_imaging_evidence(findings)
        consistency = _analyze_consistency(findings, structured["patient_info"])
        st.caption(f"文本证据：{textual}")
        st.caption(f"影像证据：{imaging}")
        st.markdown(f"**一致性分析：** {consistency}")

        # 鉴别诊断列表
        from scripts.report.medical_report_engine import _collect_differential_diagnoses
        all_ddx = _collect_differential_diagnoses(findings, structured["patient_info"])
        if all_ddx:
            st.markdown("**B. 鉴别诊断列表（按可能性排序）**")
            ddx_data = []
            for rank, ddx in enumerate(all_ddx[:8], 1):
                ddx_data.append({
                    "排序": rank,
                    "疾病": ddx["condition"],
                    "可能性": ddx["probability"],
                    "排除/支持依据": ddx["differentiator"],
                })
            st.dataframe(ddx_data, use_container_width=True, hide_index=True)

        # ⚠️ 风险分层
        st.subheader("⚠️ 风险分层与预警")
        cols = st.columns(3)
        cols[0].metric("综合风险等级", overall.get("risk_level", "待评估"))
        cols[1].metric("处置紧急程度", overall.get("urgency", "常规"))
        cols[2].metric("异常发现数", len(findings))
        if overall.get("emergency_signs"):
            for sign in overall["emergency_signs"]:
                st.error(f"🚨 {sign}")

        # ✅ 临床路径
        st.subheader("✅ 临床路径建议")

        from scripts.report.medical_report_engine import _collect_urgent_actions, _collect_unique_recommendations, _collect_treatment_pathways
        urgent = _collect_urgent_actions(findings)
        if urgent:
            st.markdown("**A. 紧急行动项**")
            for a in urgent[:5]:
                st.error(f"• {a}")
        else:
            st.caption("暂无需要立即执行的紧急处理措施")

        st.markdown("**B. 建议进一步检查**")
        recs = _collect_unique_recommendations(findings)
        for r in recs[:8]:
            st.markdown(f"- {r}")

        tx = _collect_treatment_pathways(findings)
        if tx:
            st.markdown("**C. 治疗路径建议**")
            for t in tx[:6]:
                st.markdown(f"- {t}")

        st.markdown("**D. 随访与预防**")
        st.caption("1. 影像随访：若有阳性发现或不确定病灶，建议1-3月内复查胸部X线或CT平扫。")
        st.caption("2. 临床随访：定期监测血压及心脏功能（如有心血管相关发现）。")
        st.caption("3. 疫苗接种：建议中老年人（>65岁）接种肺炎球菌疫苗及每年流感疫苗。")

        # 📌 总结
        st.subheader("📌 总结")
        st.markdown(overall.get("summary", ""))
        from scripts.report.medical_report_engine import _build_core_problem, _build_management_principle
        st.markdown(f"**核心问题：** {_build_core_problem(findings, overall)}")
        st.markdown(f"**处置原则：** {_build_management_principle(overall)}")

    # AI推理流程
    with st.expander("AI推理流程"):
        st.markdown("1. **图像预处理**：灰度归一化、对比度增强、尺寸标准化(896×896)")
        st.markdown("2. **深度学习特征提取**：多尺度特征提取与特征金字塔融合")
        st.markdown(f"3. **病变识别与定位**：检测到{meta['total_findings']}处异常区域，逐一精确标注")
        st.markdown("4. **医学知识增强**：结合14类胸部病变专业知识库，生成结构化诊断与临床建议")

    st.divider()
    st.warning("**免责声明**：本报告由AI辅助诊断系统自动生成，仅供临床医生参考，不能替代专业医生的最终诊断。所有临床决策应由具备执业资格的医师根据完整临床资料综合判断。如有不适，请及时就医。")


def _show_detection_summary_table(detections: list):
    """显示检测结果摘要表。"""
    rows = []
    for idx, d in enumerate(detections):
        class_name = d.get('class_cn', d.get('class', d.get('class_name_cn', 'Unknown')))
        conf = d.get('confidence', 0.0)
        bbox = d.get('bbox', [0, 0, 0, 0])
        rows.append({
            "序号": d.get('id', idx + 1),
            "病变类型": class_name,
            "置信度": f"{conf * 100:.1f}%",
            "位置": f"({bbox[0]},{bbox[1]})-({bbox[2]},{bbox[3]})"
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _show_legacy_display(detections: list, patient_info: dict, image_shape: tuple):
    """报告引擎不可用时的降级展示。"""
    img_h, img_w = image_shape[:2]
    st.header("医学影像AI辅助分析报告")
    st.caption(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.write("### 患者基本信息")
    st.table({
        "项目": ["姓名", "年龄", "性别", "主要症状"],
        "内容": [
            patient_info.get('name', '未填写'),
            f"{patient_info.get('age', '未填写')} 岁",
            patient_info.get('gender', '未填写'),
            patient_info.get('symptoms', '未填写')
        ]
    })
    if detections:
        _show_detection_summary_table(detections)
    else:
        st.info("未检测到明显异常。")
    st.warning("**免责声明**：本报告由AI系统生成，仅供临床参考。")


def generate_report_filename(patient_info: dict):
    """生成报告文件名（优先用患者姓名）"""
    name = patient_info.get('name', '未命名')
    # 清理文件名中的非法字符
    name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_'))
    name = name.strip() or "未命名"
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    return f"{name}_肺炎诊断报告_{timestamp}"


def markdown_to_text(markdown_text: str):
    """简单的Markdown转纯文本"""
    # 移除Markdown标记
    text = markdown_text
    text = text.replace('##', '').replace('#', '')
    text = text.replace('**', '').replace('*', '')
    text = text.replace('---', '\n')
    return text


def report_to_pdf(report_text: str, patient_info: dict):
    """生成PDF报告（支持中文字体）"""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.units import inch
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        
        # 查找系统中可用的中文字体
        font_paths = [
            # Windows常用中文字体
            "C:\\Windows\\Fonts\\simsun.ttc",  # 宋体
            "C:\\Windows\\Fonts\\msyh.ttc",   # 微软雅黑
            "C:\\Windows\\Fonts\\simhei.ttf",  # 黑体
            "C:\\Windows\\Fonts\\simkai.ttf",  # 楷体
        ]
        
        # 注册可用的中文字体
        chinese_font = None
        for font_path in font_paths:
            import os.path
            if os.path.exists(font_path):
                try:
                    pdfmetrics.registerFont(TTFont('ChineseFont', font_path))
                    chinese_font = 'ChineseFont'
                    break
                except:
                    continue
        
        # 如果没有找到中文字体，回退到默认字体
        if chinese_font is None:
            chinese_font = 'Helvetica'
        
        styles = getSampleStyleSheet()
        
        # 创建支持中文的样式
        title_style = ParagraphStyle(
            'ChineseTitle',
            parent=styles['Title'],
            fontName=chinese_font,
            fontSize=18,
            leading=22
        )
        
        heading2_style = ParagraphStyle(
            'ChineseHeading2',
            parent=styles['Heading2'],
            fontName=chinese_font,
            fontSize=14,
            leading=18
        )
        
        heading3_style = ParagraphStyle(
            'ChineseHeading3',
            parent=styles['Heading3'],
            fontName=chinese_font,
            fontSize=12,
            leading=16
        )
        
        body_style = ParagraphStyle(
            'ChineseBody',
            parent=styles['BodyText'],
            fontName=chinese_font,
            fontSize=10,
            leading=14
        )
        
        story = []
        
        # 添加标题
        title_text = "智能医学影像分析报告"
        story.append(Paragraph(title_text, title_style))
        story.append(Spacer(1, 0.2*inch))
        
        # 将报告转换为段落
        lines = report_text.split('\n')
        for line in lines:
            if line.strip():
                line_clean = line.strip()
                if line_clean.startswith('##'):
                    text = line_clean.replace('##', '').strip()
                    story.append(Paragraph(text, heading2_style))
                elif line_clean.startswith('###'):
                    text = line_clean.replace('###', '').strip()
                    story.append(Paragraph(text, heading3_style))
                else:
                    story.append(Paragraph(line_clean, body_style))
                story.append(Spacer(1, 0.1*inch))
        
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    except ImportError:
        return None
    except Exception as e:
        print(f"PDF生成失败: {e}")
        return None


def marked_image_to_bytes(marked_image):
    """将标记后的图像转换为JPG字节
    支持 PIL Image 对象或 numpy 数组
    """
    buffer = io.BytesIO()
    
    if isinstance(marked_image, Image.Image):
        # 已经是 PIL Image 对象，直接保存
        marked_image.save(buffer, format='JPEG', quality=95)
    else:
        # 如果是 numpy 数组，先转换为 PIL Image
        if len(marked_image.shape) == 2:  # 灰度图
            img_pil = Image.fromarray(marked_image, 'L')
        else:
            img_pil = Image.fromarray(marked_image)
        img_pil.save(buffer, format='JPEG', quality=95)
    
    buffer.seek(0)
    return buffer.getvalue()


init_app()

@st.cache_resource
def _cached_load_yolo_model():
    return load_yolo_model()

def _get_model():
    if "yolo_model" not in st.session_state:
        with st.spinner("正在加载检测模型..."):
            m, s = _cached_load_yolo_model()
            st.session_state.yolo_model = m
            st.session_state.yolo_status = s
    return st.session_state.yolo_model, st.session_state.yolo_status


def login_page():
    """登录页面"""
    st.markdown("<h2 class='main-header'>🔐 用户登录</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        username = st.text_input("用户名", placeholder="请输入用户名")
        password = st.text_input("密码", placeholder="请输入密码", type="password")
        
        login_btn = st.button("登录", use_container_width=True)
        st.divider()
        st.write("还没有账号？")
        register_btn = st.button("去注册", use_container_width=True)
        
        if login_btn:
            if username and password:
                user_id, error = login_user(username, password)
                if user_id:
                    st.session_state.logged_in = True
                    st.session_state.user_id = user_id
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.error(error)
            else:
                st.error("请输入用户名和密码")
        
        if register_btn:
            st.session_state.show_register = True
            st.rerun()


def register_page():
    """注册页面"""
    st.markdown("<h2 class='main-header'>📝 用户注册</h2>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        username = st.text_input("用户名", placeholder="请输入用户名")
        email = st.text_input("邮箱", placeholder="请输入邮箱")
        password = st.text_input("密码", placeholder="请输入密码", type="password")
        confirm = st.text_input("确认密码", placeholder="请再次输入密码", type="password")
        
        register_btn = st.button("注册", use_container_width=True)
        st.divider()
        st.write("已有账号？")
        login_btn = st.button("去登录", use_container_width=True)
        
        if register_btn:
            if not (username and email and password and confirm):
                st.error("请填写所有字段")
            elif password != confirm:
                st.error("两次输入的密码不一致")
            else:
                success, msg = register_user(username, email, password)
                if success:
                    st.success(msg)
                    st.session_state.show_register = False
                    st.rerun()
                else:
                    st.error(msg)
        
        if login_btn:
            st.session_state.show_register = False
            st.rerun()


def main_app():
    """主应用"""
    st.sidebar.title(f"👤 {st.session_state.username}")
    st.sidebar.divider()
    
    logout_btn = st.sidebar.button("退出登录", use_container_width=True)
    if logout_btn:
        st.session_state.logged_in = False
        st.session_state.user_id = None
        st.session_state.username = None
        st.rerun()
    
    st.sidebar.divider()
    
    page = st.sidebar.radio("功能导航", ["📤 影像分析", "📋 历史记录", "💬 AI咨询"])
    
    if page == "📤 影像分析":
        analysis_page()
    elif page == "📋 历史记录":
        history_page()
    else:
        chat_page()


def analysis_page():
    model, model_status = _get_model()
    st.markdown(f'<h2 class="main-header">🩺 智能肺炎辅助诊断系统</h2>', unsafe_allow_html=True)
    st.markdown(f'<p class="sub-header">{model_status}</p>', unsafe_allow_html=True)
    
    if "current_record_id" not in st.session_state:
        st.session_state.current_record_id = None
    if "original_image" not in st.session_state:
        st.session_state.original_image = None
    if "marked_image" not in st.session_state:
        st.session_state.marked_image = None
    if "detection_results" not in st.session_state:
        st.session_state.detection_results = None
    if "medical_report" not in st.session_state:
        st.session_state.medical_report = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "batch_results" not in st.session_state:
        st.session_state.batch_results = []
    if "enable_vlm_analysis" not in st.session_state:
        st.session_state.enable_vlm_analysis = False
    if "keep_vlm_model_loaded" not in st.session_state:
        st.session_state.keep_vlm_model_loaded = True
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 批量上传医学影像")
        st.markdown("支持 JPG、PNG 格式的胸部X线片，可多选上传")
        
        uploaded_files = st.file_uploader("选择图片文件", type=["jpg", "jpeg", "png"], 
                                         accept_multiple_files=True,
                                         help="请上传清晰的胸部X线正位片，支持Ctrl或Shift多选")
        
        if uploaded_files:
            num_files = len(uploaded_files)
            st.success(f"已选择 {num_files} 张图片")
            
            # 显示上传的图片缩略图
            if num_files > 0:
                st.markdown("#### 上传的图片预览：")
                cols_per_row = 3
                for i in range(0, min(num_files, 9), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j in range(cols_per_row):
                        idx = i + j
                        if idx < min(num_files, 9):
                            img = Image.open(uploaded_files[idx])
                            img_rgb = convert_to_8bit_rgb(img)
                            with cols[j]:
                                st.image(img_rgb, caption=f"图片 {idx+1}", use_container_width=True)
                if num_files > 9:
                    st.info(f"还有 {num_files-9} 张图片未显示预览")
            
            # VLM深度分析开关（在表单外面）
            if VLM_AVAILABLE:
                st.markdown("---")
                st.markdown("#### 🤖 VLM结构化报告")
                enable_vlm = st.checkbox(
                    "启用VLM结构化报告",
                    value=False,
                    help="启用后，将优先走新的结构化中文报告链路：胸片视觉模型负责看片，中文模型负责整理正式报告。注意：该功能会显著增加处理时间。"
                )
                if enable_vlm:
                    st.session_state.enable_vlm_analysis = True
                    st.info("当前默认链路：MedGemma 看片 + Qwen 中文整理。若设置环境变量，也可切换为千问3-VL-4B-Instruct 作为看片模型。")
                    # 保持模型加载选项
                    keep_loaded = st.checkbox(
                        "保持模型加载（推荐，下次分析更快）",
                        value=True,
                        help="启用后，结构化报告模型会尽量保持加载在GPU上，下次分析时不需要重新加载，但会占用显存。如果需要释放显存，可以点击下方按钮。"
                    )
                    st.session_state.keep_vlm_model_loaded = keep_loaded
                    
                    # 显示GPU状态
                    with st.expander("查看GPU状态"):
                        check_gpu_status()
                        
                    # 释放显存按钮（在表单外面，可以正常使用st.button）
                    if is_model_loaded():
                        st.warning("⚠️ VLM模型当前已加载，会占用显存")
                        if st.button("🗑️ 释放VLM显存"):
                            release_vlm_model()
                            st.success("✅ VLM模型显存已释放")
                            st.rerun()
                else:
                    st.session_state.enable_vlm_analysis = False
            else:
                st.session_state.enable_vlm_analysis = False
                st.warning("⚠️ VLM结构化报告模块不可用，无法进行分析")
            
            st.markdown("### 📝 患者信息（批量共用）")
            with st.form("patient_form"):
                name_col, age_col = st.columns(2)
                with name_col:
                    patient_name = st.text_input("姓名或前缀", placeholder="请输入患者姓名或前缀")
                with age_col:
                    patient_age = st.text_input("年龄", placeholder="请输入年龄")
                
                gender = st.radio("性别", ["男", "女"], horizontal=True, index=0)
                symptoms = st.text_area("主要症状", placeholder="如：发热、咳嗽等", height=80)
                duration = st.text_input("症状持续", placeholder="如：3天")
                history = st.text_area("既往病史", placeholder="如：糖尿病等", height=60)
                
                submit = st.form_submit_button("🔬 开始批量AI分析", width='stretch')
                
                if submit:
                    if st.session_state.get('enable_vlm_analysis', False) and not VLM_AVAILABLE:
                        st.error("VLM结构化报告模块不可用，请检查模型配置")
                        st.stop()
                    
                    with st.spinner(f"正在分析 {num_files} 张图片..."):
                        results_list = []
                        for idx, uploaded_file in enumerate(uploaded_files):
                            try:
                                image = Image.open(uploaded_file)
                                img_rgb = convert_to_8bit_rgb(image)
                                img_rgb_np = np.array(img_rgb)
                                img = cv2.cvtColor(img_rgb_np, cv2.COLOR_RGB2BGR)
                                
                                if model is not None:
                                    results = model(img, conf=0.25, iou=0.45, imgsz=896)
                                    marked_img, dets = draw_detections_on_image(img_rgb, results)
                                    
                                    # 为每个患者生成姓名（批量自动编号）
                                    if patient_name:
                                        if num_files > 1:
                                            current_patient_name = f"{patient_name}_{idx+1}"
                                        else:
                                            current_patient_name = patient_name
                                    else:
                                        current_patient_name = f"患者_{idx+1}"
                                    
                                    patient_info = {
                                        'name': current_patient_name,
                                        'age': patient_age,
                                        'gender': gender,
                                        'symptoms': symptoms,
                                        'symptom_duration': duration,
                                        'medical_history': history
                                    }
                                    
                                    # 生成医学报告（完全由VLM负责）
                                    report = ""
                                    if VLM_AVAILABLE and st.session_state.get('enable_vlm_analysis', False):
                                        try:
                                            with st.spinner(f"正在进行VLM深度推理 ({idx+1}/{num_files})..."):
                                                # 批量分析时保持模型加载，最后一张完成后释放（如果用户没有选择保持）
                                                is_last_image = (idx == num_files - 1)
                                                should_keep_loaded = st.session_state.get('keep_vlm_model_loaded', False) or not is_last_image
                                                
                                                # VLM生成完整医学报告
                                                report = vlm_enhanced_analysis(
                                                    marked_img,  # 发送YOLO标注后的影像，病灶候选来源固定为YOLO
                                                    dets,        # YOLO检测结果
                                                    patient_info,# 患者信息
                                                    img.shape,   # 图像尺寸
                                                    keep_loaded=should_keep_loaded
                                                )
                                        except Exception as e:
                                            print(f"VLM分析失败: {e}")
                                            # VLM失败时使用备用报告
                                            report = generate_medical_report(dets, patient_info, img.shape)
                                    else:
                                        # 如果VLM未启用，使用基础报告
                                        report = generate_medical_report(dets, patient_info, img.shape)
                                    
                                    image_path = f"upload_{datetime.now().strftime('%Y%m%d%H%M%S')}_{idx}.jpg"
                                    
                                    record_id = save_analysis_record(
                                        st.session_state.user_id,
                                        current_patient_name, patient_age, gender,
                                        symptoms, duration, history,
                                        image_path, dets, report
                                    )
                                    
                                    results_list.append({
                                        'idx': idx,
                                        'file_name': uploaded_file.name,
                                        'original_image': img,
                                        'marked_image': marked_img,
                                        'detection_results': dets,
                                        'medical_report': report,
                                        'vlm_deep_analysis': "",  # 不再使用，保持兼容性
                                        'patient_info': patient_info,
                                        'record_id': record_id
                                    })
                            except Exception as e:
                                print(f"分析第 {idx+1} 张图片时出错: {e}")
                                continue
                        
                        # 保存批量结果到session state
                        st.session_state.batch_results = results_list
                        
                        st.success(f"✅ 成功分析 {len(results_list)} 张图片！")
                        st.rerun()
    
    with col2:
        st.markdown("### 📊 分析结果")
        
        # 检查是显示单张还是批量结果
        if st.session_state.batch_results and len(st.session_state.batch_results) > 0:
            # 批量结果显示
            batch_results = st.session_state.batch_results
            num_results = len(batch_results)
            
            if num_results > 1:
                # 多选显示哪一个结果
                result_index = st.selectbox(
                    f"选择查看结果 (共 {num_results} 个)",
                    options=range(num_results),
                    format_func=lambda i: f"{batch_results[i]['patient_info']['name']} - {batch_results[i]['file_name']}"
                )
                current_result = batch_results[result_index]
            else:
                # 只有一个结果，直接显示
                current_result = batch_results[0]
            
            # 显示结果
            if current_result:
                if current_result['detection_results']:
                    dets = current_result['detection_results']
                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        st.metric("检测到病变", len(dets))
                    with res_col2:
                        if dets:
                            st.metric("最高置信度", f"{max(d['confidence'] for d in dets)*100:.1f}%")
                
                if current_result['marked_image']:
                    st.image(current_result['marked_image'], caption="标记后的影像", use_container_width=True)
                
                # 安全获取图像尺寸
                img_shape = (512, 512, 3)
                if current_result['original_image'] is not None:
                    if hasattr(current_result['original_image'], 'shape'):
                        img_shape = current_result['original_image'].shape
                    elif hasattr(current_result['marked_image'], 'shape'):
                        img_shape = current_result['marked_image'].shape
                
                # 使用Streamlit组件美观地显示报告
                display_medical_report(
                    current_result['detection_results'],
                    current_result['patient_info'],
                    img_shape,
                    current_result.get('medical_report')
                )
                
                # 患者信息（用于命名）
                patient_info_for_name = {
                    'name': current_result['patient_info'].get('name', '未命名')
                }
                
                st.markdown("### 📥 下载报告")
                
                # 检查是否安装了reportlab
                try:
                    import reportlab
                    has_reportlab = True
                except ImportError:
                    has_reportlab = False
                
                dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4) if has_reportlab else st.columns(3)
                
                # 下载 Markdown
                with dl_col1:
                    st.download_button(
                        "📝 Markdown",
                        data=current_result['medical_report'],
                        file_name=f"{generate_report_filename(patient_info_for_name)}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )
                
                # 下载标记后的图像
                with dl_col2:
                    if current_result['marked_image'] is not None:
                        img_bytes = marked_image_to_bytes(current_result['marked_image'])
                        st.download_button(
                            "🖼️ 标记图像 (JPG)",
                            data=img_bytes,
                            file_name=f"{generate_report_filename(patient_info_for_name)}_标记图像.jpg",
                            mime="image/jpeg",
                            use_container_width=True
                        )
                
                # 下载纯文本
                with dl_col3:
                    plain_text = markdown_to_text(current_result['medical_report'])
                    st.download_button(
                        "📄 纯文本 (TXT)",
                        data=plain_text,
                        file_name=f"{generate_report_filename(patient_info_for_name)}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                
                # 下载PDF（如果安装了reportlab）
                if has_reportlab:
                    with dl_col4:
                        pdf_data = report_to_pdf(current_result['medical_report'], patient_info_for_name)
                        if isinstance(pdf_data, bytes):
                            st.download_button(
                                "📑 PDF报告",
                                data=pdf_data,
                                file_name=f"{generate_report_filename(patient_info_for_name)}.pdf",
                                mime="application/pdf",
                                use_container_width=True
                            )
        
        elif st.session_state.marked_image and st.session_state.detection_results:
            # 单张结果（向后兼容）
            st.markdown("#### 🎯 检测结果")
            dets = st.session_state.detection_results
            if dets:
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.metric("检测到病变", len(dets))
                with res_col2:
                    st.metric("最高置信度", f"{max(d['confidence'] for d in dets)*100:.1f}%")
            
            if st.session_state.marked_image:
                st.image(st.session_state.marked_image, caption="标记后的影像", use_container_width=True)
            
            if st.session_state.medical_report:
                # 安全获取图像尺寸
                img_shape = (512, 512, 3)
                if st.session_state.original_image is not None:
                    if hasattr(st.session_state.original_image, 'shape'):
                        img_shape = st.session_state.original_image.shape
                    elif hasattr(st.session_state.marked_image, 'shape'):
                        img_shape = st.session_state.marked_image.shape
                
                # 使用Streamlit组件美观地显示报告
                display_medical_report(
                    st.session_state.detection_results,
                    {
                        'name': st.session_state.get('patient_name', '未填写'),
                        'age': st.session_state.get('patient_age', '未填写'),
                        'gender': st.session_state.get('patient_gender', '未填写'),
                        'symptoms': st.session_state.get('symptoms', '未填写'),
                        'symptom_duration': st.session_state.get('symptom_duration', '未填写'),
                        'medical_history': st.session_state.get('medical_history', '无')
                    },
                    img_shape,
                    st.session_state.medical_report
                )
                
                # 患者信息（用于命名）
                patient_info_for_name = {
                    'name': st.session_state.get('patient_name', '未命名')
                }
                
                # 检查是否安装了reportlab
                try:
                    import reportlab
                    has_reportlab = True
                except ImportError:
                    has_reportlab = False
                
                st.markdown("### 📥 下载报告")
                dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4) if has_reportlab else st.columns(3)
                
                # 下载 Markdown
                with dl_col1:
                    st.download_button(
                        "📝 Markdown",
                        data=st.session_state.medical_report,
                        file_name=f"{generate_report_filename(patient_info_for_name)}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )
                
                # 下载标记后的图像
                with dl_col2:
                    if st.session_state.marked_image is not None:
                        img_bytes = marked_image_to_bytes(st.session_state.marked_image)
                        st.download_button(
                            "🖼️ 标记图像 (JPG)",
                            data=img_bytes,
                            file_name=f"{generate_report_filename(patient_info_for_name)}_标记图像.jpg",
                            mime="image/jpeg",
                            use_container_width=True
                        )
                    else:
                        st.info("暂无标记图像")
                
                # 下载纯文本
                with dl_col3:
                    plain_text = markdown_to_text(st.session_state.medical_report)
                    st.download_button(
                        "📄 纯文本 (TXT)",
                        data=plain_text,
                        file_name=f"{generate_report_filename(patient_info_for_name)}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                
                # 下载PDF（如果安装了reportlab）
                if has_reportlab:
                    with dl_col4:
                        pdf_data = report_to_pdf(st.session_state.medical_report, patient_info_for_name)
                        if isinstance(pdf_data, bytes):
                            st.download_button(
                                "📑 PDF报告",
                                data=pdf_data,
                                file_name=f"{generate_report_filename(patient_info_for_name)}.pdf",
                                mime="application/pdf",
                                use_container_width=True
                            )
        
        else:
            # 没有结果时的提示
            st.info("请先上传图片进行分析")


def history_page():
    """历史记录页面"""
    st.markdown("<h2 class='main-header'>📋 历史记录</h2>", unsafe_allow_html=True)
    
    records = get_user_records(st.session_state.user_id, limit=100)
    
    if not records:
        st.info("暂无历史记录")
    else:
        for rec in records:
            with st.container(border=True):
                c1, c2, c3 = st.columns([2,2,1])
                with c1:
                    st.write(f"**患者：** {rec['patient_name']}")
                    st.write(f"**症状：** {rec['symptoms']}")
                with c2:
                    st.write(f"**年龄：** {rec['patient_age']}")
                    st.write(f"**日期：** {rec['created_at']}")
                with c3:
                    view = st.button(f"查看记录 {rec['id']}", key=f"view_{rec['id']}", use_container_width=True)
                    if view:
                        st.session_state.view_record_id = rec['id']
                        st.rerun()
        
        if "view_record_id" in st.session_state:
            detail = get_record_detail(st.session_state.view_record_id, st.session_state.user_id)
            if detail:
                st.divider()
                st.markdown(f"### 📄 记录 {st.session_state.view_record_id} 详情")
                with st.container(border=True):
                    st.text(detail['report'])
                
                # 添加历史记录下载
                st.divider()
                st.markdown("### 📥 下载历史记录")
                
                patient_info_for_name = {
                    'name': detail.get('patient_name', '未命名')
                }
                
                h_dl_col1, h_dl_col2 = st.columns(2)
                
                with h_dl_col1:
                    st.download_button(
                        "📝 Markdown",
                        data=detail['report'],
                        file_name=f"{generate_report_filename(patient_info_for_name)}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )
                
                with h_dl_col2:
                    plain_text = markdown_to_text(detail['report'])
                    st.download_button(
                        "📄 纯文本 (TXT)",
                        data=plain_text,
                        file_name=f"{generate_report_filename(patient_info_for_name)}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                
            if st.button("关闭详情", key="close_detail"):
                if "view_record_id" in st.session_state:
                    del st.session_state.view_record_id
                st.rerun()


def chat_page():
    """AI咨询页面"""
    st.markdown("<h2 class='main-header'>💬 AI健康咨询</h2>", unsafe_allow_html=True)
    
    st.markdown("### 会话历史")
    if "chat_history" in st.session_state and st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
                st.markdown(f"""
                    <div class='chat-message user-message'>
                        <strong>👤 你：</strong><br>
                        {msg['content']}
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='chat-message assistant-message'>
                        <strong>🤖 AI助手：</strong><br>
                        {msg['content']}
                    </div>
                """, unsafe_allow_html=True)
    
    st.divider()
    
    user_input = st.text_area("输入你的问题", placeholder="请描述你的症状或问题...")
    c1, c2 = st.columns([1,1])
    
    with c1:
        if st.button("发送问题", use_container_width=True):
            if user_input.strip():
                if "chat_history" not in st.session_state:
                    st.session_state.chat_history = []
                
                st.session_state.chat_history.append({
                    'role': 'user',
                    'content': user_input,
                    'timestamp': datetime.now().isoformat()
                })
                
                resp = "感谢你的咨询！作为AI助手，我可以回答关于健康、医学、护理方面的问题，但我的建议仅供参考，不能替代医生的专业诊断。"
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': resp,
                    'timestamp': datetime.now().isoformat()
                })
                
                if st.session_state.get('logged_in', False):
                    rid = st.session_state.get('current_record_id')
                    save_chat_history(st.session_state.user_id, rid, 'user', user_input)
                    save_chat_history(st.session_state.user_id, rid, 'assistant', resp)
                
                st.rerun()
    
    with c2:
        if st.button("清空对话", use_container_width=True):
            if "chat_history" in st.session_state:
                st.session_state.chat_history = []
            st.rerun()


def main():
    """主函数"""
    if not st.session_state.logged_in:
        if st.session_state.get('show_register'):
            register_page()
        else:
            login_page()
    else:
        main_app()


if __name__ == "__main__":
    main()
