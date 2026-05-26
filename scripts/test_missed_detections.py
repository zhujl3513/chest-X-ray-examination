"""Test TTA + Multi-scale inference on 3 missed images."""
import sys, os, importlib
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
_ultralytics_src = r"E:\biyesheji\ultralytics"
sys.path.insert(0, _ultralytics_src)
sys.path.insert(0, r"E:\biyesheji")
sys.path.insert(0, r"E:\biyesheji\scripts")

import torch
import torch.nn as nn
import torch.nn.functional as F

tasks_module = importlib.import_module("ultralytics.nn.tasks")
modules_module = importlib.import_module("ultralytics.nn.modules")
block_module = importlib.import_module("ultralytics.nn.modules.block")
head_module = importlib.import_module("ultralytics.nn.modules.head")
cbam_cls = modules_module.CBAM
conv_cls = modules_module.Conv
dwconv_cls = modules_module.DWConv
original_detect_cls = head_module.Detect
original_c3k2_cls = block_module.C3k2

class MedicalSimAM(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = float(e_lambda)
    def forward(self, x):
        h, w = x.shape[2:]
        n = max(h * w - 1, 1)
        mean = x.mean(dim=(2,3), keepdim=True)
        variance = (x - mean).pow(2).sum(dim=(2,3), keepdim=True) / n
        attention = (x - mean).pow(2) / (4 * (variance + self.e_lambda)) + 0.5
        return x * torch.sigmoid(attention)

class MedicalCBAM(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.block = None
    def forward(self, x):
        if self.block is None:
            self.block = cbam_cls(int(x.shape[1]), kernel_size=self.kernel_size).to(x.device)
        return self.block(x)

class MedicalDeformConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=None, g=1):
        super().__init__()
        padding = k // 2 if p is None else p
        self.offset = nn.Conv2d(c1, 2*k*k*g, k, s, padding)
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
        return self.act(self.bn(self.conv(x, self.offset(x)) if self.use_dcn else self.conv(x)))

class MedicalDCNBottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, e=1.0):
        super().__init__()
        hidden = max(int(c2*e), 1)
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
        hidden = max(int(c*expansion), 64)
        kernel = max(int(kernel_size), 3)
        if kernel % 2 == 0: kernel += 1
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
        return (residual + value).transpose(1,2).reshape(b,c,h,w)

class MedicalDetect(original_detect_cls):
    def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
        if not ch and isinstance(reg_max, (list, tuple)):
            ch = tuple(int(c) for c in reg_max); reg_max = 16
        if isinstance(end2end, (list, tuple)):
            if not ch: ch = tuple(int(c) for c in end2end)
            end2end = False
        try: super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        except TypeError: super().__init__(nc=nc, ch=ch)
        hidden = [max(int(c), max(int(c)//2, 32)) for c in ch]
        self.box_refine = nn.ModuleList(nn.Sequential(conv_cls(c, h, 1), MedicalSimAM(), conv_cls(h, c, 1)) for c, h in zip(ch, hidden))
        self.cls_refine = nn.ModuleList(nn.Sequential(dwconv_cls(c, c, 3), MedicalSimAM(), conv_cls(c, c, 1)) for c in ch)
    def _refine_features(self, x):
        return [self.box_refine[i](x[i]) for i in range(self.nl)], [self.cls_refine[i](x[i]) for i in range(self.nl)]
    def forward_head(self, x, box_head=None, cls_head=None):
        if box_head is None or cls_head is None: return {}
        b = x[0].shape[0]
        box_feats, cls_feats = self._refine_features(x)
        boxes = torch.cat([box_head[i](box_feats[i]).view(b, 4*self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([cls_head[i](cls_feats[i]).view(b, self.nc, -1) for i in range(self.nl)], dim=-1)
        return {'boxes': boxes, 'scores': scores, 'feats': cls_feats}

class MedicalMultiTaskDetect(MedicalDetect):
    def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        aux_input_dim = max(sum(int(c) for c in ch), int(ch[-1]) if ch else 128)
        aux_hidden = max(min(aux_input_dim//2, 512), 128)
        self.aux_pool = nn.AdaptiveAvgPool2d(1)
        self.aux_classifier = nn.Sequential(nn.Linear(aux_input_dim, aux_hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(aux_hidden, 1))
        self.last_aux_logits = None
    def forward_head(self, x, box_head=None, cls_head=None):
        if box_head is None or cls_head is None:
            self.last_aux_logits = None; return {}
        b = x[0].shape[0]
        box_feats, cls_feats = self._refine_features(x)
        pooled = [self.aux_pool(cf).flatten(1) for cf in cls_feats]
        self.last_aux_logits = self.aux_classifier(torch.cat(pooled, dim=1)).view(b, 1)
        boxes = torch.cat([box_head[i](box_feats[i]).view(b, 4*self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([cls_head[i](cls_feats[i]).view(b, self.nc, -1) for i in range(self.nl)], dim=-1)
        return {'boxes': boxes, 'scores': scores, 'feats': cls_feats, 'aux_logits': self.last_aux_logits}

for cls in (MedicalSimAM, MedicalCBAM, MedicalDeformConv, MedicalDCNBottleneck, MedicalC3k2DCN,
            MedicalMambaBlock, MedicalDetect, MedicalMultiTaskDetect):
    cls.__module__ = 'ultralytics.nn.tasks'; cls.__qualname__ = cls.__name__

head_module.MedicalDetect = MedicalDetect
head_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect
modules_module.MedicalSimAM = MedicalSimAM
modules_module.MedicalCBAM = MedicalCBAM
modules_module.MedicalDeformConv = MedicalDeformConv
modules_module.MedicalDCNBottleneck = MedicalDCNBottleneck
modules_module.MedicalC3k2DCN = MedicalC3k2DCN
modules_module.MedicalMambaBlock = MedicalMambaBlock
tasks_module.MedicalSimAM = MedicalSimAM
tasks_module.MedicalCBAM = MedicalCBAM
tasks_module.MedicalDeformConv = MedicalDeformConv
tasks_module.MedicalDCNBottleneck = MedicalDCNBottleneck
tasks_module.MedicalC3k2DCN = MedicalC3k2DCN
tasks_module.MedicalMambaBlock = MedicalMambaBlock
tasks_module.MedicalDetect = MedicalDetect
tasks_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect

from ultralytics import YOLO
from pathlib import Path
import warnings, time
warnings.filterwarnings("ignore")

model_path = r"E:\biyesheji\runs\detect\pipeline_s5_multitask_breakthrough_896_20260525_r12\weights\best.pt"
images = [
    (r"E:\biyesheji\datasets\prepared_rfdetr_combined_v1_960\test\vinbig_1589e6e4c853cfbea7520260ea458a83.jpg", "vinbig_1589"),
    (r"E:\biyesheji\datasets\prepared_rfdetr_combined_v1_960\test\vinbig_a9141690efddf683c82a9d90af347ab1.jpg", "vinbig_a914"),
    (r"E:\biyesheji\datasets\prepared_rfdetr_combined_v1_960\test\rsna_83276a98-f22a-46fd-ad83-93e37b1e8749.jpg", "rsna_8327"),
]

print("Loading pipeline_s5 model...")
model = YOLO(model_path)
model.to("cuda:0")
names = model.names
print(f"Model: 14 classes")

for img_path, label in images:
    print(f"\n{'='*60}")
    print(f"[{label}]")

    # Standard at 896
    r = model(img_path, conf=0.01, iou=0.45, imgsz=896, verbose=False)
    max_c = 0
    if r[0].boxes is not None and len(r[0].boxes) > 0:
        max_c = r[0].boxes.conf.cpu().numpy().max()
    print(f"  Standard (896, conf=0.25): {'MISS' if max_c < 0.25 else 'HIT'} (max_conf={max_c:.4f})")

    # TTA at 896 (built-in YOLO augment)
    t0 = time.time()
    r_tta = model(img_path, conf=0.01, iou=0.45, imgsz=896, augment=True, verbose=False)
    t1 = time.time()
    max_c_tta = 0
    if r_tta[0].boxes is not None and len(r_tta[0].boxes) > 0:
        max_c_tta = r_tta[0].boxes.conf.cpu().numpy().max()
    print(f"  TTA (896, augment=True): {'MISS' if max_c_tta < 0.25 else 'HIT'} (max_conf={max_c_tta:.4f}, time={t1-t0:.1f}s)")
    if r_tta[0].boxes is not None and len(r_tta[0].boxes) > 0:
        confs = r_tta[0].boxes.conf.cpu().numpy()
        clss = r_tta[0].boxes.cls.cpu().numpy().astype(int)
        high = confs >= 0.25
        if high.any():
            for ci, cc in sorted(zip(clss[high], confs[high]), key=lambda x: -x[1]):
                print(f"    TTA: {names.get(ci, ci)}: conf={cc:.3f}")

    # Multi-scale 1024
    r_1024 = model(img_path, conf=0.01, iou=0.45, imgsz=1024, verbose=False)
    max_c_1024 = 0
    if r_1024[0].boxes is not None and len(r_1024[0].boxes) > 0:
        max_c_1024 = r_1024[0].boxes.conf.cpu().numpy().max()
    print(f"  MultiScale (1024): {'MISS' if max_c_1024 < 0.25 else 'HIT'} (max_conf={max_c_1024:.4f})")

    # TTA + 1024 
    r_tta_1024 = model(img_path, conf=0.01, iou=0.45, imgsz=1024, augment=True, verbose=False)
    max_c_tta_1024 = 0
    if r_tta_1024[0].boxes is not None and len(r_tta_1024[0].boxes) > 0:
        max_c_tta_1024 = r_tta_1024[0].boxes.conf.cpu().numpy().max()
    print(f"  TTA+1024: {'MISS' if max_c_tta_1024 < 0.25 else 'HIT'} (max_conf={max_c_tta_1024:.4f})")
    if r_tta_1024[0].boxes is not None and len(r_tta_1024[0].boxes) > 0:
        confs = r_tta_1024[0].boxes.conf.cpu().numpy()
        clss = r_tta_1024[0].boxes.cls.cpu().numpy().astype(int)
        high = confs >= 0.25
        if high.any():
            for ci, cc in sorted(zip(clss[high], confs[high]), key=lambda x: -x[1]):
                print(f"    TTA+1024: {names.get(ci, ci)}: conf={cc:.3f}")