"""测试医学影像目标检测算法模块"""
import torch
from medical_yolo_modules import (
    SimAM, DeformableConv2d, MedicalC3k2DCN, 
    DirectionalCIoULoss, FocalLoss, MedicalDetect
)

def test_all_modules():
    """测试所有医学模块"""
    print("=" * 60)
    print("开始测试医学影像检测算法模块")
    print("=" * 60)
    
    # 测试 SimAM 注意力模块
    print("\n1. 测试 SimAM 注意力模块")
    simam = SimAM()
    x = torch.randn(1, 3, 64, 64)
    output = simam(x)
    print("   输入形状:", x.shape)
    print("   输出形状:", output.shape)
    print("   [OK] SimAM 测试通过！")
    
    # 测试 DeformableConv2d 可变形卷积
    print("\n2. 测试 DeformableConv2d 可变形卷积")
    dcn = DeformableConv2d(3, 64)
    x = torch.randn(1, 3, 64, 64)
    output = dcn(x)
    print("   输入形状:", x.shape)
    print("   输出形状:", output.shape)
    print("   [OK] DeformableConv2d 测试通过！")
    
    # 测试 MedicalC3k2DCN 模块
    print("\n3. 测试 MedicalC3k2DCN 模块")
    medical_c3k2 = MedicalC3k2DCN(64, 64)
    x = torch.randn(1, 64, 64, 64)
    output = medical_c3k2(x)
    print("   输入形状:", x.shape)
    print("   输出形状:", output.shape)
    print("   [OK] MedicalC3k2DCN 测试通过！")
    
    # 测试 DirectionalCIoULoss 方向加权CIoU损失
    print("\n4. 测试 DirectionalCIoULoss 方向加权CIoU损失")
    ciou_loss = DirectionalCIoULoss(weight_direction=1.12)
    pred = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
    target = torch.tensor([[15, 15, 55, 55]], dtype=torch.float32)
    loss = ciou_loss(pred, target)
    print("   预测框:", pred.tolist())
    print("   真实框:", target.tolist())
    print("   损失值:", loss.item())
    print("   [OK] DirectionalCIoULoss 测试通过！")
    
    # 测试 FocalLoss
    print("\n5. 测试 FocalLoss")
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    pred = torch.randn(2, 80)  # 2个样本，80个类别
    target = torch.tensor([1, 5], dtype=torch.long)  # 两个样本的真实类别
    loss = focal_loss(pred, target)
    print("   预测形状:", pred.shape)
    print("   目标形状:", target.shape)
    print("   损失值:", loss.item())
    print("   [OK] FocalLoss 测试通过！")
    
    # 测试 MedicalDetect 精炼检测头
    print("\n6. 测试 MedicalDetect 精炼检测头")
    medical_detect = MedicalDetect(nc=80, anchors=[[10,13, 16,30, 33,23], [30,61, 62,45, 59,119], [116,90, 156,198, 373,326]])
    # 模拟三个尺度的特征图
    x1 = torch.randn(1, 256, 80, 80)  # P3
    x2 = torch.randn(1, 256, 40, 40)  # P4
    x3 = torch.randn(1, 256, 20, 20)  # P5
    outputs = medical_detect([x1, x2, x3])
    print("   P3 特征图形状:", x1.shape)
    print("   P4 特征图形状:", x2.shape)
    print("   P5 特征图形状:", x3.shape)
    print("   输出数量:", len(outputs))
    print("   第一个输出形状:", outputs[0].shape)
    print("   [OK] MedicalDetect 测试通过！")
    
    print("\n" + "=" * 60)
    print("所有模块测试通过！")
    print("=" * 60)

if __name__ == "__main__":
    test_all_modules()