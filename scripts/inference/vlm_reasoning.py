"""NV-Reason-CXR-3B VLM推理模块"""
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
import os
import subprocess
import re
import sys
import gc
from datetime import datetime
from pathlib import Path

from scripts.report.generate_chest_xray_zh_report import generate_report_result

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 设置控制台输出编码（解决Windows中文乱码问题）
if sys.platform.startswith('win'):
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    except Exception as e:
        print(f"设置输出编码失败: {e}")

MODEL_PATH = _PROJECT_ROOT / "models" / "NV-Reason-CXR-3B"
PROMPT_PATH = _PROJECT_ROOT / "docs" / "prompts" / "肺炎诊断提示词.md"
DEFAULT_MEDGEMMA_DIR = Path(os.environ.get("BIYESHEJI_MEDGEMMA_DIR", r"E:\medgemma-1.5-4b-it"))
DEFAULT_STAGE2_MODEL_CANDIDATES = os.environ.get("BIYESHEJI_STAGE2_MODEL_CANDIDATES", r"E:\Qwen3.5-4B;E:\Qwopus3.5-9B-v3.5;E:\Qwen3.5-2B")
DEFAULT_REPORT_QWEN_DIR = next(
    (Path(item) for item in DEFAULT_STAGE2_MODEL_CANDIDATES.split(";") if Path(item).exists()),
    Path(os.environ.get("BIYESHEJI_REPORT_QWEN_DIR", r"E:\Qwen2.5-0.5B-Instruct")),
)
DEFAULT_REPORT_QWEN_VL_DIR = Path(os.environ.get("BIYESHEJI_REPORT_QWEN_VL_DIR", r"E:\千问3-VL-4B-Instruct"))
DEFAULT_REPORT_OUTPUT_ROOT = Path(os.environ.get("BIYESHEJI_REPORT_OUTPUT_ROOT", str(_PROJECT_ROOT / "runs" / "vlm_reports")))

_model = None
_processor = None
_pneumonia_prompt = None
_selected_device = None
_keep_model_loaded = False  # 是否保持模型加载状态

def get_gpu_info():
    """获取所有GPU的显存信息，返回列表[(GPU编号, 剩余显存(MB), 总显存(MB))]"""
    gpu_info = []

    try:
        if os.name == 'nt':  # Windows
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,memory.free,memory.total', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                encoding='utf-8'
            )

            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    if line.strip():
                        parts = [p.strip() for p in line.split(',')]
                        if len(parts) >= 3:
                            gpu_idx = int(parts[0])
                            free_mem = int(parts[1])
                            total_mem = int(parts[2])
                            gpu_info.append((gpu_idx, free_mem, total_mem))
        else:  # Linux
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index,memory.free,memory.total', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True
            )

            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    if line.strip():
                        parts = [p.strip() for p in line.split(',')]
                        if len(parts) >= 3:
                            gpu_idx = int(parts[0])
                            free_mem = int(parts[1])
                            total_mem = int(parts[2])
                            gpu_info.append((gpu_idx, free_mem, total_mem))
    except Exception as e:
        print(f"获取GPU信息失败: {e}")

    return gpu_info

def select_best_gpu():
    """选择显存剩余最多的GPU"""
    gpu_info = get_gpu_info()

    if not gpu_info:
        print("未检测到可用GPU，将使用CPU")
        return 'cpu'

    # 按剩余显存排序，选择最多的
    best_gpu = max(gpu_info, key=lambda x: x[1])
    gpu_idx, free_mem, total_mem = best_gpu

    print(f"检测到 {len(gpu_info)} 个GPU:")
    for idx, free, total in gpu_info:
        print(f"  GPU {idx}: 剩余显存 {free}MB / 总计 {total}MB ({free*100/total:.1f}%)")

    print(f"选择 GPU {gpu_idx} (剩余显存: {free_mem}MB)")

    return f"cuda:{gpu_idx}"

def load_pneumonia_prompt():
    """加载肺炎诊断提示词"""
    global _pneumonia_prompt
    if _pneumonia_prompt is None:
        try:
            if PROMPT_PATH.exists():
                with open(PROMPT_PATH, 'r', encoding='utf-8') as f:
                    _pneumonia_prompt = f.read()
            else:
                print(f"警告: 找不到提示词文件 {PROMPT_PATH}")
                _pneumonia_prompt = ""
        except Exception as e:
            print(f"加载提示词失败: {e}")
            _pneumonia_prompt = ""
    return _pneumonia_prompt

def release_vlm_model():
    """释放VLM模型占用的显存"""
    global _model, _processor, _selected_device

    if _model is not None:
        print("正在释放VLM模型显存...")
        # 将模型移到CPU然后删除
        try:
            if hasattr(_model, 'cpu'):
                _model.cpu()
            del _model
            _model = None
        except Exception as e:
            print(f"释放模型时出错: {e}")

        # 删除processor
        try:
            del _processor
            _processor = None
        except Exception as e:
            print(f"释放processor时出错: {e}")

        # 重置设备选择
        _selected_device = None

        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # 强制垃圾回收
        gc.collect()

        print("VLM模型显存已释放")

def load_vlm_model(device: str = None, keep_loaded: bool = False):
    """加载NV-Reason-CXR-3B模型

    Args:
        device: 指定设备，如 "cuda:0", "cuda:1", "cpu"
               如果为None，则自动选择显存最多的GPU
        keep_loaded: 是否保持模型加载状态，True则不会在推理后自动释放显存
    """
    global _model, _processor, _selected_device, _keep_model_loaded

    # 设置全局保持加载标志
    _keep_model_loaded = keep_loaded

    if _model is None:
        # 自动选择最佳设备
        if device is None:
            device = select_best_gpu()

        _selected_device = device
        print(f"正在加载NV-Reason-CXR-3B模型到 {device}...")

        if device == 'cpu':
            _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL_PATH,
                torch_dtype=torch.float32,
            ).eval()
        else:
            _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL_PATH,
                torch_dtype=torch.bfloat16,
            ).to(device)
            _model.eval()

        _processor = AutoProcessor.from_pretrained(MODEL_PATH)
        print(f"NV-Reason-CXR-3B模型加载完成！设备: {device}")
    else:
        print("VLM模型已加载，复用现有模型")

    return _model, _processor

def get_selected_device():
    """获取当前选择的设备"""
    global _selected_device
    if _selected_device is None:
        _selected_device = select_best_gpu()
    return _selected_device

def is_model_loaded():
    """检查模型是否已加载"""
    global _model
    return _model is not None

def load_pneumonia_prompt():
    """加载肺炎诊断提示词文件"""
    global _pneumonia_prompt
    
    if _pneumonia_prompt is None:
        try:
            if PROMPT_PATH.exists():
                with open(PROMPT_PATH, 'r', encoding='utf-8') as f:
                    _pneumonia_prompt = f.read()
                print(f"成功加载提示词文件: {PROMPT_PATH}")
            else:
                print(f"警告: 找不到提示词文件 {PROMPT_PATH}，使用默认提示词")
                _pneumonia_prompt = ""
        except Exception as e:
            print(f"加载提示词文件失败: {e}")
            _pneumonia_prompt = ""
    
    return _pneumonia_prompt

def generate_vlm_prompt(detections: list, patient_info: dict, image_shape: tuple) -> str:
    """根据YOLO检测结果和肺炎诊断提示词生成完整Prompt"""

    img_h, img_w = image_shape[:2] if len(image_shape) >= 2 else (512, 512)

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

    # 加载提示词模板
    prompt_template = load_pneumonia_prompt()
    
    if prompt_template:
        # 使用提示词模板，替换占位符
        prompt = prompt_template
        
        # 替换患者信息
        prompt = prompt.replace("{patient_info.get('name', '未填写')}", patient_info.get('name', '未填写'))
        prompt = prompt.replace("{patient_info.get('age', '未填写')}", patient_info.get('age', '未填写'))
        prompt = prompt.replace("{patient_info.get('gender', '未填写')}", patient_info.get('gender', '未填写'))
        prompt = prompt.replace("{patient_info.get('symptoms', '未填写')}", patient_info.get('symptoms', '未填写'))
        prompt = prompt.replace("{patient_info.get('symptom_duration', '未填写')}", patient_info.get('symptom_duration', '未填写'))
        prompt = prompt.replace("{patient_info.get('medical_history', '无')}", patient_info.get('medical_history', '无'))
        
        # 替换图像尺寸
        prompt = prompt.replace("{img_w}", str(img_w))
        prompt = prompt.replace("{img_h}", str(img_h))
        
        # 替换检测结果
        if detections:
            # 替换检测数量
            prompt = prompt.replace("{len(detections)}", str(len(detections)))
            
            # 替换主要病变
            if main_disease:
                prompt = prompt.replace("{main_disease['class_cn']}", main_disease.get('class_cn', ''))
                prompt = prompt.replace("{main_disease['confidence']*100:.1f}", f"{main_disease.get('confidence', 0)*100:.1f}")
            
            # 生成检测结果表格
            table_lines = ["| 序号 | 病变类型 | 中文名称 | 置信度 | 位置 |"]
            table_lines.append(["| :--- | :--- | :--- | :--- | :--- |"])
            for i, det in enumerate(detections, 1):
                x1, y1, x2, y2 = det['bbox']
                table_lines.append(
                    f"| {i} | {det['class']} | {det['class_cn']} | {det['confidence']*100:.1f}% | ({x1},{y1})-({x2},{y2}) |"
                )
            detection_table = '\n'.join(table_lines)
            prompt = prompt.replace(
                "| 序号 | 病变类型 | 中文名称 | 置信度 | 位置 |\n| :--- | :--- | :--- | :--- | :--- |\n| ... | ... | ... | ...% | (x1,y1)-(x2,y2) |",
                detection_table
            )
        else:
            # 无检测结果时，替换为无异常提示
            prompt = prompt.replace(
                "检测到 {len(detections)} 处异常区域",
                "AI模型未检测到明显的病理性改变，建议结合临床症状综合判断。"
            )
            prompt = prompt.replace(
                "| 序号 | 病变类型 | 中文名称 | 置信度 | 位置 |\n| :--- | :--- | :--- | :--- | :--- |\n| ... | ... | ... | ...% | (x1,y1)-(x2,y2) |",
                ""
            )
            prompt = prompt.replace(
                "主要病变：{main_disease['class_cn']}（置信度：{main_disease['confidence']*100:.1f}%）",
                ""
            )
        
        # 在提示词开头添加当前检测结果和患者信息，让模型知道具体内容
        patient_info_text = f"""
**患者基本信息**:
- 姓名: {patient_info.get('name', '未填写')}
- 年龄: {patient_info.get('age', '未填写')}
- 性别: {patient_info.get('gender', '未填写')}
- 主要症状: {patient_info.get('symptoms', '未填写')}
- 症状持续时间: {patient_info.get('symptom_duration', '未填写')}
- 既往病史: {patient_info.get('medical_history', '无')}

**已知的AI初步检测结果如下**:
{detection_list}

"""
        prompt = patient_info_text + prompt
        
    else:
        # 如果加载失败，使用默认提示词
        prompt = f"""你是一名集呼吸内科、重症医学与放射科专长于一身的AI首席诊断官。请对这张胸部X光片进行深度解读，并生成一份完整的医学影像分析报告。

**患者基本信息**:
- 姓名: {patient_info.get('name', '未填写')}
- 年龄: {patient_info.get('age', '未填写')}
- 性别: {patient_info.get('gender', '未填写')}
- 主要症状: {patient_info.get('symptoms', '未填写')}
- 症状持续时间: {patient_info.get('symptom_duration', '未填写')}
- 既往病史: {patient_info.get('medical_history', '无')}

**已知的AI初步检测结果如下**:
{detection_list}

**你的任务**:
请基于上述信息和你对图像的分析，生成一份完整的医学影像分析报告。

**生成时间：** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

请开始生成完整报告。"""

    return prompt

def generate_medical_report_prompt(detections: list, patient_info: dict, image_shape: tuple) -> str:
    """生成医学分析报告的提示词（从 app_streamlit.py 迁移）"""
    img_h, img_w = image_shape[:2] if len(image_shape) >= 2 else (512, 512)
    
    report = f"""# 医学影像分析报告

**生成时间：** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 第一部分：医学影像分析报告

### 1. 患者基本信息

| 项目 | 内容 |
|------|------|
| 姓名 | {patient_info.get('name', '未填写')} |
| 年龄 | {patient_info.get('age', '未填写')} 岁 |
| 性别 | {patient_info.get('gender', '未填写')} |
| 主要症状 | {patient_info.get('symptoms', '未填写')} |
| 症状持续时间 | {patient_info.get('symptom_duration', '未填写')} |
| 既往病史 | {patient_info.get('medical_history', '无')} |

---

### 2. 影像学检查结果

- 检查类型: 胸部X线正位片
- 图像尺寸: {img_w} × {img_h} 像素

---

### 3. AI诊断结论
"""
    
    if not detections:
        report += """
AI模型未检测到明显的病理性改变，建议结合临床症状综合判断。
"""
    else:
        report += f"""
**总述：** 检测到 {len(detections)} 处异常区域

| 序号 | 病变类型 | 中文名称 | 置信度 | 位置 |
|------|----------|----------|--------|------|
"""
        for det in detections:
            x1,y1,x2,y2 = det['bbox']
            report += f"| {det['id']} | {det['class']} | {det['class_cn']} | {det['confidence']*100:.1f}% | ({x1},{y1})-({x2},{y2}) |\n"
        
        main_disease = max(detections, key=lambda x: x['confidence'])
        report += f"""

**主要病变：** {main_disease['class_cn']}（置信度：{main_disease['confidence']*100:.1f}%）
"""
    
    report += """
---

### 4. AI推理分析过程

#### 第一步：图像预处理
- 灰度归一化处理
- 对比度增强
- 图像尺寸标准化 (896×896)

#### 第二步：深度学习特征提取
采用YOLO11目标检测架构进行多尺度特征提取：
- CSPDarknet骨干网络
- SPPF模块
- PANet特征金字塔
"""
    if detections:
        report += "\n#### 第三步：病变识别与定位\n"
        for det in detections:
            report += f"- {det['class_cn']}：置信度 {det['confidence']*100:.1f}%\n"
    
    report += """

#### 第四步：综合诊断推理
结合上述患者基本信息与AI影像发现，进行深度临床分析。

---

## 第二部分：病情深度剖析与临床路径建议

### 1. 病情原因深度剖析

#### A. 多模态证据交叉验证
- 文本证据: 已提取患者症状与病史信息。
- 影像证据: AI已识别病变并标注位置与置信度。
- 一致性分析: 当前为初步分析，建议结合临床进一步评估。

#### B. 风险分层与盲区预警
- 量化核心风险: 需结合生命体征与实验室检查进一步评估CURB-65/PSI评分。
- 警示易漏诊点: 注意排查结核、肿瘤等消耗性疾病可能。

---

### 2. 临床路径建议

#### A. 紧急行动项
- 即刻 (<1小时):
  - 建立静脉通路，急查血常规+CRP+PCT、血气分析、肝肾功能、电解质、血糖、乳酸。
  - 若SpO2<90%，立即给予氧疗，目标SpO2 94-98%（COPD患者92-94%）。
- 黄金窗口 (6小时内):
  - 经验性抗生素选择：阿莫西林克拉维酸钾1.2g IV q8h + 阿奇霉素500mg IV qd。
  - 完成血培养（双套四瓶）及合格痰标本留取。

#### B. 动态治疗调整
- 基础病共管: 根据患者基础病调整药物剂量与选择。
- 疗效评估节点:
  - 72小时评估: 若体温未降至<37.8°C或PCT下降<80%，需考虑耐药菌、非典型病原体或非感染性病因，建议升级抗生素并安排支气管镜BALF检查。

#### C. 随访与预防
- 影像复查: 症状稳定后5-7天复查胸片，评估吸收情况。若浸润影持续>4周，必须行胸部CT。
- 疫苗接种: 出院时评估并补种肺炎球菌疫苗和年度流感疫苗。

---

### 3. 智能对话与信息管理
基于患者画像及当前病情，将为您提供持续的医疗咨询支持。

---

## 绝对红线
- 严禁幻觉: 所有医学声明基于现有模型检测结果，仅供参考。
- 严禁越界: 本报告仅限肺炎辅助诊断，不涉及具体治疗方案制定。
- 严禁无效输出: 本报告提供具体建议，所有建议均需专业医生确认。

---

## 免责声明
本分析由AI辅助系统生成，仅供临床参考，不能替代专业医生的诊断。如有不适，请及时就医。

**报告编号：** """ + datetime.now().strftime('%Y%m%d%H%M%S')
    return report


def generate_fallback_prompt(detections: list, patient_info: dict, image_shape: tuple) -> str:
    """生成Prompt（当提示词文件无法加载时使用）"""
    img_h, img_w = image_shape[:2] if len(image_shape) >= 2 else (512, 512)

    prompt = f"""你是一名集呼吸内科、重症医学与放射科专长于一身的AI首席诊断官。请整合患者提供的症状文本与影像学描述，生成一份可直接用于临床决策、风险分层和治疗规划的深度结构化报告。

## 第一部分：智能医学影像分析报告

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
- 检查类型: 胸部X线正位片
- 图像尺寸: {img_w} × {img_h} 像素

### 3. AI诊断结论
"""

    if detections:
        prompt += f"""检测到 {len(detections)} 处异常区域：
"""
        for i, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det['bbox']
            prompt += f"{i}. {det['class_cn']}（{det['class']}）- 置信度 {det['confidence']*100:.1f}% - 位置 ({x1},{y1})-({x2},{y2})\n"

        main_disease = max(detections, key=lambda x: x['confidence'])
        prompt += f"主要病变：{main_disease['class_cn']}（置信度：{main_disease['confidence']*100:.1f}%)\n"
    else:
        prompt += "AI模型未检测到明显的病理性改变，建议结合临床症状综合判断。\n"

    prompt += """

### 4. AI推理分析过程
- 第一步：图像预处理 - 灰度归一化、对比度增强、尺寸标准化
- 第二步：深度学习特征提取 - 采用YOLO11架构进行多尺度特征提取
- 第三步：病变识别与定位 - 列出所有检出病变及其置信度
- 第四步：综合诊断推理 - 结合患者基本信息与AI影像发现进行深度临床分析

## 第二部分：病情深度剖析与临床路径建议

### 1. 病情原因深度剖析
- 多模态证据交叉验证：结合文本证据与影像证据进行分析
- 风险分层与盲区预警：评估病情严重程度

### 2. 极致个性化临床路径建议
- 紧急行动项：分秒必争的具体建议
- 动态治疗调整：基于全周期管理的建议
- 随访与预防：复查和疫苗接种建议

### 3. 智能对话与信息管理
基于患者画像及当前病情提供持续医疗咨询支持

## 绝对红线
- 严禁幻觉：所有医学声明必须真实可追溯
- 严禁越界：仅限肺炎诊断与初始管理
- 严禁无效输出：每条建议必须具体可执行

请严格按照上述格式生成完整报告。"""

    return prompt

def run_vlm_inference(image, prompt: str, device: str = None, keep_loaded: bool = False):
    """使用NV-Reason-CXR-3B进行推理

    Args:
        image: PIL Image对象或文件路径
        prompt: 输入提示词
        device: 指定设备，如 "cuda:0", "cuda:1", "cpu"
               如果为None，则使用自动选择的设备
        keep_loaded: 是否保持模型加载状态，True则不会在推理后自动释放显存
    """
    model, processor = load_vlm_model(device, keep_loaded)

    try:
        # 准备图像
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            raise ValueError("image参数必须是文件路径或PIL.Image对象")

        # 获取当前设备
        current_device = get_selected_device()

        # 构建对话消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # 数据预处理
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], padding=True, return_tensors="pt")
        inputs = inputs.to(current_device)

        # 模型生成
        print(f"NV-Reason-CXR-3B正在推理中... (设备: {current_device})")
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
            )

        # 解码输出
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        # 清理输入数据
        del inputs
        if 'img' in locals():
            del img

        # 如果不保持模型加载，则释放显存
        if not keep_loaded:
            release_vlm_model()

        return output_text

    except Exception as e:
        print(f"VLM推理错误: {e}")
        if not keep_loaded:
            release_vlm_model()
        return None


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def _resolve_device_index(device: str | None) -> int:
    if isinstance(device, str):
        if device.startswith("cuda:"):
            try:
                return int(device.split(":", 1)[1])
            except Exception:
                pass
        if device == "cuda":
            return 0
    selected = get_selected_device()
    if isinstance(selected, str) and selected.startswith("cuda:"):
        try:
            return int(selected.split(":", 1)[1])
        except Exception:
            pass
    if torch.cuda.is_available():
        return 1 if torch.cuda.device_count() > 1 else 0
    return 0


def _should_use_two_stage_medgemma() -> bool:
    if not _env_enabled("BIYESHEJI_USE_STRUCTURED_REPORT_PIPELINE", True):
        return False
    return DEFAULT_MEDGEMMA_DIR.exists()


def run_two_stage_medgemma_report(image, detections: list, patient_info: dict, device: str | None = None) -> str:
    stage1_model = os.environ.get("BIYESHEJI_REPORT_STAGE1_MODEL", "medgemma").strip().lower()
    stage2_model = os.environ.get("BIYESHEJI_REPORT_STAGE2_MODEL", "qwen").strip().lower()
    report_language = os.environ.get("BIYESHEJI_REPORT_LANGUAGE", "zh").strip().lower()
    if stage1_model not in {"medgemma", "qwen"}:
        stage1_model = "medgemma"
    if stage2_model not in {"qwen", "none"}:
        stage2_model = "qwen"
    if report_language not in {"zh", "en"}:
        report_language = "zh"
    medgemma_lora_env = os.environ.get("BIYESHEJI_MEDGEMMA_LORA_PATH", "").strip()
    result = generate_report_result(
        image,
        detections=detections,
        patient_info=patient_info,
        device_index=_resolve_device_index(device),
        medgemma_dir=Path(os.environ.get("BIYESHEJI_MEDGEMMA_DIR", str(DEFAULT_MEDGEMMA_DIR))),
        medgemma_lora_path=Path(medgemma_lora_env) if medgemma_lora_env else None,
        qwen_dir=Path(os.environ.get("BIYESHEJI_REPORT_QWEN_DIR", str(DEFAULT_REPORT_QWEN_DIR))),
        stage1_qwen_dir=Path(os.environ.get("BIYESHEJI_REPORT_STAGE1_QWEN_DIR", str(DEFAULT_REPORT_QWEN_VL_DIR))),
        stage2_qwen_dir=Path(os.environ.get("BIYESHEJI_REPORT_STAGE2_QWEN_DIR", str(DEFAULT_REPORT_QWEN_DIR))),
        stage1_model=stage1_model,
        stage2_model=stage2_model,
        report_language=report_language,
        load_mode=os.environ.get("BIYESHEJI_REPORT_LOAD_MODE", "4bit"),
        stage1_max_new_tokens=int(os.environ.get("BIYESHEJI_STAGE1_MAX_NEW_TOKENS", "512")),
        stage2_max_new_tokens=int(os.environ.get("BIYESHEJI_STAGE2_MAX_NEW_TOKENS", "0")),
        auto_max_new_tokens_cap=int(os.environ.get("BIYESHEJI_AUTO_MAX_NEW_TOKENS_CAP", "4096")),
        stage1_auto_max_new_tokens_cap=int(os.environ.get("BIYESHEJI_STAGE1_AUTO_MAX_NEW_TOKENS_CAP", "1024")),
        yolo_low_conf_threshold=float(os.environ.get("BIYESHEJI_YOLO_LOW_CONF_THRESHOLD", "0.35")),
        temperature=float(os.environ.get("BIYESHEJI_STAGE2_TEMPERATURE", "0")),
        top_p=float(os.environ.get("BIYESHEJI_STAGE2_TOP_P", "0.9")),
        output_root=Path(os.environ.get("BIYESHEJI_REPORT_OUTPUT_ROOT", str(DEFAULT_REPORT_OUTPUT_ROOT))),
        save_outputs=True,
    )
    return result["final_report"]


def vlm_enhanced_analysis(image, detections: list, patient_info: dict, image_shape: tuple = (512, 512, 3), device: str = None, keep_loaded: bool = False):
    """VLM增强分析 - 结合YOLO检测结果和肺炎诊断提示词进行深度推理

    Args:
        image: 应优先传入 YOLO 标注后的 PIL Image 或文件路径
        detections: YOLO检测结果列表
        patient_info: 患者信息字典
        image_shape: 图像尺寸
        device: 指定设备，如 "cuda:0", "cuda:1", "cpu"
               如果为None，则自动选择显存最多的GPU
        keep_loaded: 是否保持模型加载状态，True则不会在推理后自动释放显存
               设置为True可以避免下次推理时重新加载模型，节省时间
    """

    if _should_use_two_stage_medgemma():
        try:
            print("=" * 50)
            print("开始结构化中文胸片报告生成...")
            print(f"检测框数量: {len(detections)}")
            print("=" * 50)
            report = run_two_stage_medgemma_report(image, detections, patient_info, device=device)
            if report:
                print("结构化中文报告生成完成！")
                print("=" * 50)
                return report
        except Exception as e:
            print(f"结构化中文报告生成失败，回退到 NV-Reason-CXR-3B: {e}")

    # 1. 生成智能Prompt
    prompt = generate_vlm_prompt(detections, patient_info, image_shape)

    # 2. 调用VLM进行推理
    print("=" * 50)
    print("开始VLM深度推理...")
    print(f"提示词长度: {len(prompt)} 字符")
    print(f"模型保持加载: {keep_loaded}")
    print("=" * 50)

    vlm_result = run_vlm_inference(image, prompt, device, keep_loaded)

    if vlm_result:
        print("VLM推理完成！")
        print("=" * 50)
        return vlm_result
    else:
        print("VLM推理失败，返回空结果")
        return "VLM模型推理失败，请稍后重试。"

def check_gpu_status():
    """检查当前GPU状态"""
    print("\n" + "=" * 50)
    print("GPU状态检查")
    print("=" * 50)

    if not torch.cuda.is_available():
        print("CUDA不可用，将使用CPU")
        return None

    print(f"CUDA可用，版本: {torch.version.cuda}")
    print(f"GPU数量: {torch.cuda.device_count()}")

    gpu_info = get_gpu_info()
    if gpu_info:
        print("\n各GPU显存状态:")
        for idx, free, total in gpu_info:
            print(f"  GPU {idx}: {free}MB / {total}MB (剩余 {free*100/total:.1f}%)")

    current_device = get_selected_device()
    print(f"\n当前VLM使用设备: {current_device}")
    print(f"VLM模型加载状态: {'已加载' if is_model_loaded() else '未加载'}")
    print("=" * 50 + "\n")

    return current_device
