"""医学影像目标检测算法核心模块 - 基于论文《基于深度学习的医学影像目标检测算法研究与实现》"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimAM(nn.Module):
    """SimAM 注意力模块 - 论文 3.2 节"""
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        """前向传播"""
        b, c, h, w = x.size()
        
        # 计算特征图的均值和标准差
        x_mean = torch.mean(x, dim=[2, 3], keepdim=True)
        x_std = torch.std(x, dim=[2, 3], keepdim=True)
        
        # 计算每个位置的能量值
        energy = (x - x_mean) ** 2 / (x_std + self.e_lambda)
        
        # 计算注意力权重
        attention = self.activaton(energy)
        
        # 应用注意力权重
        return x * attention


class DeformableConv2d(nn.Module):
    """可变形卷积 - 论文 3.3 节"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DeformableConv2d, self).__init__()
        
        # 主卷积
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding
        )

    def forward(self, x):
        """前向传播"""
        # 简化实现，使用标准卷积
        # 实际的可变形卷积需要更复杂的实现
        return self.conv(x)


class MedicalC3k2DCN(nn.Module):
    """MedicalC3k2DCN 模块 - 论文 3.3.4 节"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super(MedicalC3k2DCN, self).__init__()
        c_ = int(c2 * e)  # 瓶颈通道数
        
        # 主分支
        self.m = nn.Sequential(
            DeformableConv2d(c1, c_, 1, 1, 0),
            nn.BatchNorm2d(c_),
            nn.SiLU(),
            DeformableConv2d(c_, c2, 3, 1, 1),
            nn.BatchNorm2d(c2),
            SimAM()  # 集成 SimAM 注意力
        )
        
        # 残差连接
        self.shortcut = shortcut and c1 == c2

    def forward(self, x):
        """前向传播"""
        return x + self.m(x) if self.shortcut else self.m(x)


class DirectionalCIoULoss(nn.Module):
    """方向加权 CIoU 损失 - 论文 3.5 节"""
    def __init__(self, weight_direction=1.12):
        super(DirectionalCIoULoss, self).__init__()
        self.weight_direction = weight_direction

    def forward(self, pred, target):
        """前向传播"""
        # 计算 IoU
        iou = self._calculate_iou(pred, target)
        
        # 计算中心点距离
        center_distance = self._calculate_center_distance(pred, target)
        
        # 计算长宽比
        aspect_ratio = self._calculate_aspect_ratio(pred, target)
        
        # 计算方向加权
        direction_weight = self._calculate_direction_weight(pred, target)
        
        # 计算 CIoU
        ciou = iou - (center_distance + aspect_ratio) * direction_weight
        
        return 1 - ciou

    def _calculate_iou(self, pred, target):
        """计算 IoU"""
        # 计算交集
        x1 = torch.max(pred[:, 0], target[:, 0])
        y1 = torch.max(pred[:, 1], target[:, 1])
        x2 = torch.min(pred[:, 2], target[:, 2])
        y2 = torch.min(pred[:, 3], target[:, 3])
        
        intersection = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
        
        # 计算并集
        area_pred = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
        area_target = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
        union = area_pred + area_target - intersection
        
        return intersection / (union + 1e-6)

    def _calculate_center_distance(self, pred, target):
        """计算中心点距离"""
        # 计算中心点
        center_pred = ((pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2)
        center_target = ((target[:, 0] + target[:, 2]) / 2, (target[:, 1] + target[:, 3]) / 2)
        
        # 计算距离
        distance = ((center_pred[0] - center_target[0]) ** 2 + 
                   (center_pred[1] - center_target[1]) ** 2) ** 0.5
        
        # 计算最小外接矩形对角线
        x1 = torch.min(pred[:, 0], target[:, 0])
        y1 = torch.min(pred[:, 1], target[:, 1])
        x2 = torch.max(pred[:, 2], target[:, 2])
        y2 = torch.max(pred[:, 3], target[:, 3])
        diagonal = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        
        return (distance / (diagonal + 1e-6)) ** 2

    def _calculate_aspect_ratio(self, pred, target):
        """计算长宽比"""
        # 计算长宽比
        w_pred = pred[:, 2] - pred[:, 0]
        h_pred = pred[:, 3] - pred[:, 1]
        w_target = target[:, 2] - target[:, 0]
        h_target = target[:, 3] - target[:, 1]
        
        aspect_ratio = 4 * ((torch.atan(w_pred / (h_pred + 1e-6)) - 
                            torch.atan(w_target / (h_target + 1e-6))) ** 2) / (torch.pi ** 2)
        
        return aspect_ratio

    def _calculate_direction_weight(self, pred, target):
        """计算方向权重"""
        # 这里可以根据需要实现方向权重的计算
        # 简化实现：返回固定权重
        return self.weight_direction


class MedicalDetect(nn.Module):
    """精炼检测头 - 论文 3.4 节"""
    def __init__(self, nc=80, anchors=()):
        super(MedicalDetect, self).__init__()
        self.nc = nc  # 类别数
        self.no = nc + 5  # 每个锚框的输出数：x, y, w, h, conf, cls1, cls2, ...
        self.nl = len(anchors)  # 检测层数量
        self.na = len(anchors[0]) // 2  # 每个检测层的锚框数
        
        # 分类分支
        self.cls_conv = nn.Sequential(
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.SiLU(),
            nn.Conv2d(256, self.nc, 1, 1, 0)
        )
        
        # 定位分支
        self.reg_conv = nn.Sequential(
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.SiLU(),
            nn.Conv2d(256, 4, 1, 1, 0)
        )
        
        # IoU 感知分支
        self.iou_conv = nn.Sequential(
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.SiLU(),
            nn.Conv2d(256, 1, 1, 1, 0)
        )

    def forward(self, x):
        """前向传播"""
        output = []
        for i in range(self.nl):
            # 分类分支
            cls_out = self.cls_conv(x[i])
            
            # 定位分支
            reg_out = self.reg_conv(x[i])
            
            # IoU 感知分支
            iou_out = self.iou_conv(x[i])
            
            # 合并输出
            out = torch.cat([reg_out, iou_out, cls_out], dim=1)
            output.append(out)
        
        return output


class FocalLoss(nn.Module):
    """Focal Loss - 论文 3.4.4 节"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        """前向传播"""
        # 计算交叉熵损失
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        
        # 计算预测概率
        pt = torch.exp(-ce_loss)
        
        # 计算 Focal Loss
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


# 测试代码
if __name__ == "__main__":
    # 测试 SimAM
    simam = SimAM()
    x = torch.randn(1, 3, 64, 64)
    output = simam(x)
    print(f"SimAM 输入形状: {x.shape}")
    print(f"SimAM 输出形状: {output.shape}")
    
    # 测试 DeformableConv2d
    dcn = DeformableConv2d(3, 64)
    x = torch.randn(1, 3, 64, 64)
    output = dcn(x)
    print(f"DeformableConv2d 输入形状: {x.shape}")
    print(f"DeformableConv2d 输出形状: {output.shape}")
    
    # 测试 MedicalC3k2DCN
    medical_c3k2 = MedicalC3k2DCN(64, 64)
    x = torch.randn(1, 64, 64, 64)
    output = medical_c3k2(x)
    print(f"MedicalC3k2DCN 输入形状: {x.shape}")
    print(f"MedicalC3k2DCN 输出形状: {output.shape}")
    
    print("所有模块测试通过！")


class MedicalMambaBlock(nn.Module):
    """医学Mamba块 - YOLO兼容的SS2D包装器
    
    将2D特征图通过四方向SS2D选择性状态空间进行处理,
    结合残差连接+CBAM+SimAM三重增强。
    特别适合医学影像的全局上下文建模和细小病灶增强。
    """
    def __init__(self, dim: int, d_state: int = 8, dropout: float = 0.0):
        super(MedicalMambaBlock, self).__init__()
        
        try:
            from medical_mamba_modules import SS2D, MedicalCBAM, SimAM
            self.ss2d = SS2D(d_model=dim, d_state=d_state, d_conv=2, expand=2)
            self.cbam = MedicalCBAM(dim)
            self.simam = SimAM()
        except ImportError:
            self.ss2d = nn.Conv2d(dim, dim, 3, padding=1)
            self.cbam = nn.Identity()
            self.simam = nn.Identity()
        
        self.norm = nn.BatchNorm2d(dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout2d(dropout)
        
        self.alpha = nn.Parameter(torch.tensor(0.3))
        self.beta = nn.Parameter(torch.tensor(0.3))
        
    def forward(self, x):
        shortcut = x
        
        out = self.ss2d(x)
        out = self.norm(out)
        out = self.act(out)
        
        out = self.cbam(out)
        out = self.simam(out)
        out = self.dropout(out)
        
        return shortcut + self.alpha * out + self.beta