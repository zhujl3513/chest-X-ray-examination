"""VLM测试脚本 - 使用 Qwen3-VL-2B-Thinking-FP8 模型"""
import sys
import os
from PIL import Image
import cv2
import numpy as np
from datetime import datetime
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

def test_vlm_analysis():
    """测试VLM分析指定图片"""
    print("=" * 60)
    print("开始VLM分析测试")
    print("=" * 60)
    
    # 图片路径
    image_path = r"E:\biyesheji\ceshi.jpg"
    
    if not os.path.exists(image_path):
        print(f"错误: 找不到图片文件 {image_path}")
        return
    
    print(f"分析图片: {image_path}")
    
    # 读取图片
    try:
        image = Image.open(image_path)
        img_rgb = image.convert('RGB')
        img_rgb_np = np.array(img_rgb)
        img = cv2.cvtColor(img_rgb_np, cv2.COLOR_RGB2BGR)
        img_h, img_w = img.shape[:2]
        print(f"图片尺寸: {img.shape}")
    except Exception as e:
        print(f"读取图片失败: {e}")
        return
    
    # 模拟患者信息
    patient_info = {
        'name': '测试患者',
        'age': '35',
        'gender': '男',
        'symptoms': '发热、咳嗽、呼吸困难',
        'symptom_duration': '3天',
        'medical_history': '无'
    }
    
    # 模拟检测结果（空结果，让VLM自己分析）
    detections = []
    
    # 构建检测结果详情
    if detections:
        detection_list = f"检测到 {len(detections)} 处异常区域：\n"
        for i, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det['bbox']
            detection_list += f"{i}. {det['class_cn']}（{det['class']}）- 置信度 {det['confidence']*100:.1f}% - 位置 ({x1},{y1})-({x2},{y2})\n"

        main_disease = max(detections, key=lambda x: x['confidence'])
        main_disease_text = f"主要病变：{main_disease['class_cn']}（置信度：{main_disease['confidence']*100:.1f}%）"
    else:
        detection_list = "AI模型未检测到明显的病理性改变，建议结合临床症状综合判断。"
        main_disease_text = ""
    
    # 完整的肺炎诊断提示词
    full_prompt = f"""你是一名集呼吸内科、重症医学与放射科专长于一身的AI首席诊断官。你的核心任务是：整合患者提供的症状文本与影像学描述，生成一份可直接用于临床决策、风险分层和治疗规划的深度结构化报告。

**患者基本信息**:
- 姓名: {patient_info.get('name', '未填写')}
- 年龄: {patient_info.get('age', '未填写')}
- 性别: {patient_info.get('gender', '未填写')}
- 主要症状: {patient_info.get('symptoms', '未填写')}
- 症状持续时间: {patient_info.get('symptom_duration', '未填写')}
- 既往病史: {patient_info.get('medical_history', '无')}

**已知的AI初步检测结果如下**:
{detection_list}

## 第一部分：智能医学影像分析报告（标准化输出）

### 1. 患者基本信息
| 项目 | 内容 |
| :--- | :--- |
| 姓名 | {patient_info.get('name', '未填写')} |
| 年龄 | {patient_info.get('age', '未填写')} 岁 |
| 性别 | {patient_info.get('gender', '未填写')} |
| 主要症状 | {patient_info.get('symptoms', '未填写')} |
| 症状持续时间 | {patient_info.get('symptom_duration', '未填写')} |
| 既往病史 | {patient_info.get('medical_history', '无')} |

### 2. 影像学检查结果
- **检查类型**: 胸部X线正位片
- **图像尺寸**: {img_w} × {img_h} 像素

### 3. AI诊断结论
- **若无异常**: "AI模型未检测到明显的病理性改变，建议结合临床症状综合判断。"
- **若有异常**:
    - **总述**: "检测到 {len(detections)} 处异常区域"
    - **详情表**:
        | 序号 | 病变类型 | 中文名称 | 置信度 | 位置 |
        | :--- | :--- | :--- | :--- | :--- |
        | ... | ... | ... | ...% | (x1,y1)-(x2,y2) |
    - **主要病变**: "主要病变：[根据图像分析的主要病变]（置信度：[置信度]%）"

### 4. AI推理分析过程
- **第一步：图像预处理**
    - 灰度归一化、对比度增强、尺寸标准化（896×896）。
- **第二步：深度学习特征提取**
    - 采用YOLO11架构（CSPDarknet骨干网 + SPPF + PANet）进行多尺度特征提取。
- **第三步：病变识别与定位**
    - [根据图像分析的详细描述]
- **第四步：综合诊断推理**
    - **核心要求**: 结合上述**患者基本信息**与**AI影像发现**，进入深度临床分析。

---

## 第二部分：病情深度剖析与临床路径建议（高阶决策支持）

### 1. 病情原因深度剖析（构建无懈可击的证据链）
- **A. 多模态证据交叉验证**
    - **文本证据**: 精确提取症状（发热时程/程度、咳嗽性质、痰液特征）、病史（基础疾病、危险因素、流行病学史）。
    - **影像证据**: 专家级解读病变特征（密度、形态）、分布模式（肺叶/区域）、并发症（积液，气胸，管路）及年龄特异性表现。
    - **一致性/矛盾点分析**: 明确阐述文本与影像的一致性或矛盾，并给出鉴别诊断方向。
- **B. 风险分层与盲区预警**
    - **量化核心风险**: 结合CURB-65/PSI等评分工具及影像表现，量化ICU入住、死亡等风险，并引用指南数据。
    - **警示易漏诊点**: 主动识别"消耗性症状"等易被忽视的线索，提出首要鉴别诊断（如结核、肿瘤）。

### 2. 极致个性化临床路径建议（拒绝模糊，只给干货）
- **A. 紧急行动项（分秒必争）**
    - **即刻（<1小时）**: 具体检查项目（如"急查PCT+血气"）、紧急处理（如"SpO2<90%时给氧"）。
    - **黄金窗口（6小时内）**: 具体药物方案（如"阿莫西林克拉维酸钾1.2g IV q8h"），并附权威指南依据。
- **B. 动态治疗调整（全周期管理）**
    - **共病管理**: 根据基础病（如CKD, COPD）调整药物剂量与选择。
    - **疗效评估节点**: 设定72小时等关键评估点，明确迭代方案（如"PCT未降80%则升级抗生素"）。
- **C. 随访与预防**
    - **影像复查**: 明确复查时间和指征（如"浸润影>4周需CT"）。
    - **疫苗接种**: 强调出院时补种肺炎球菌及流感疫苗。

---

## 绝对红线（质量生命线）
- **严禁幻觉**: 所有医学声明、数据、指南引用必须真实、可追溯。
- **严禁越界**: 仅限肺炎诊断与初始管理，不涉及手术、放化疗等。
- **严禁无效输出**: 杜绝"多喝水、注意休息"等通用话术，每条建议必须具体、可执行、有据可查。

---

## 最终输出
**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**报告编号**: {datetime.now().strftime('%Y%m%d%H%M%S')}

请直接输出完整的医学影像分析报告！
请严格按照上述框架输出，确保报告格式完整、内容专业！"""

    print(f"\n提示词长度: {len(full_prompt)} 字符")
    
    # 加载 Qwen3-VL-2B-Thinking-FP8 模型
    model_path = r"E:\qwen3-VL-2B-Thinking-FP8"
    
    print(f"\n正在加载 Qwen3-VL-2B-Thinking-FP8 模型...")
    print(f"模型路径: {model_path}")
    
    # 选择 GPU 设备（使用 GPU 1，显存更多）
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    try:
        # 加载模型 - 强制使用 bfloat16，禁用量化
        from transformers import BitsAndBytesConfig
        
        # 强制使用 bfloat16，不使用量化
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=None,  # 禁用量化
            trust_remote_code=True
        )
        
        processor = AutoProcessor.from_pretrained(model_path)
        print("模型加载成功！")
    except Exception as e:
        print(f"模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 准备消息
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": full_prompt}
            ]
        }
    ]
    
    # 处理输入
    try:
        inputs = processor(
            text=[c["content"] for c in messages],
            images=[image],
            padding=True,
            return_tensors="pt"
        ).to(device)
        print("输入处理成功！")
    except Exception as e:
        print(f"输入处理失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 推理
    print("\n正在推理...")
    try:
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=False
            )
        
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, output_ids)
        ]
        
        output_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0]
        
        print("\n" + "=" * 60)
        print("VLM分析结果")
        print("=" * 60)
        print(output_text)
        print("\n" + "=" * 60)
        print("测试完成！")
        print("=" * 60)
        
    except Exception as e:
        print(f"推理失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 释放显存
        del model
        torch.cuda.empty_cache()
        print("\n显存已释放")

if __name__ == "__main__":
    test_vlm_analysis()