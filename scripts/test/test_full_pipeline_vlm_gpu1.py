"""全流程端到端测试 v3: RF-DETR检测 + MedGemma 1.5 4B VLM + LoRA 生成医学报告
纯本地模型，不使用任何规则引擎代码
模型: RFDETRLarge Weak3 Varifocal MS960 (检测) + MedGemma 1.5 4B + LoRA (报告生成)
图片: C:/Users/46523/Desktop/7.jpg
输出: C:/Users/46523/Desktop/yolo/
"""
from __future__ import annotations

import gc
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import torch

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

CHECKPOINT_PATH = r"E:\biyesheji\runs\detect_rf_detr\gpu0_rfdetr_large_weak3_varifocal_ms960_20260510_r1\checkpoint_best_total.pth"
MEDGEMMA_PATH = r"E:\medgemma-1.5-4b-it"
LORA_PATH = r"E:\biyesheji\knowledge\medgemma_report_lora_output_gpu1_16g_r1\final"
IMAGE_PATH = r"C:\Users\46523\Desktop\7.jpg"
OUTPUT_DIR = Path(r"C:\Users\46523\Desktop\yolo")
CONF_THRESHOLD = 0.15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("  全流程端到端测试 v3: RF-DETR + MedGemma VLM + LoRA")
print("=" * 70)
print(f"  开始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  检测模型: RFDETRLarge Weak3 Varifocal MS960")
print(f"  报告模型: MedGemma 1.5 4B VLM + LoRA (3873 steps)")
print(f"  GPU: GPU1 (CUDA_VISIBLE_DEVICES=1)")
print(f"  不依赖任何规则引擎代码")
print("=" * 70)

# ===================================================================
# Step 1: RF-DETR 检测
# ===================================================================
print("\n[Step 1/4] RF-DETR 检测推理...")

from PIL import Image
from rfdetr import RFDETRLarge

img = Image.open(IMAGE_PATH)
img_rgb = img.convert("RGB") if img.mode != "RGB" else img
orig_w, orig_h = img.size
print(f"  图片: {orig_w}x{orig_h}, 模式: {img_rgb.mode}")

model = RFDETRLarge(
    pretrain_weights=CHECKPOINT_PATH,
    num_classes=3, resolution=960,
    positional_encoding_size=960 // 16,
)
print(f"  检测模型加载完成, 类别: {model.class_names}")

raw = model.predict(img_rgb, threshold=CONF_THRESHOLD)
detections = []
try:
    if hasattr(raw, "xyxy") and hasattr(raw, "confidence"):
        for i in range(len(raw.xyxy)):
            cls_id = int(raw.class_id[i])
            conf = float(raw.confidence[i])
            bbox = raw.xyxy[i].tolist()
            cls_name = model.class_names[cls_id]
            detections.append({
                "class_index": cls_id, "confidence": round(conf, 4),
                "bbox": [round(float(x), 1) for x in bbox], "class": cls_name,
            })
            print(f"  [{len(detections)}] {cls_name}: conf={conf:.4f}, bbox={[round(float(x),1) for x in bbox]}")
except Exception as e:
    print(f"  检测解析异常: {e}")

print(f"  有效检测数: {len(detections)}")

# 释放RF-DETR显存
del model, raw
gc.collect()
torch.cuda.empty_cache()
print("  RF-DETR显存已释放")

# ===================================================================
# Step 2: 构建专业提示词（基于肺炎诊断提示词1.md + 检测结果）
# ===================================================================
print("\n[Step 2/4] 构建专业提示词...")

patient_info = {
    "name": "张建国", "age": "62", "gender": "男",
    "symptoms": "持续咳嗽2周，咳黄痰，伴发热38.2度，胸闷气促，乏力",
    "symptom_duration": "2周",
    "medical_history": "高血压10年，2型糖尿病5年，吸烟史30年(20支/天)",
}

# 构建检测结果文本
if detections:
    det_lines = [f"检测到 {len(detections)} 处异常区域:"]
    for i, d in enumerate(detections):
        det_lines.append(
            f"  发现{i+1}: {d['class']} (置信度 {d['confidence']*100:.1f}%), "
            f"位置: ({d['bbox'][0]:.0f},{d['bbox'][1]:.0f})-({d['bbox'][2]:.0f},{d['bbox'][3]:.0f})"
        )
    det_text = "\n".join(det_lines)
else:
    det_text = "AI模型未检测到明显的病理性改变。"

PROMPT = f"""你是一名集呼吸内科、重症医学与放射科专长于一身的AI首席诊断官。

请仔细查看这张胸部X光片，并结合以下AI检测结果，生成一份专业、详细、可用于临床决策的中文医学报告。

【患者信息】
姓名: {patient_info['name']}
年龄: {patient_info['age']} 岁
性别: {patient_info['gender']}
主要症状: {patient_info['symptoms']}
症状持续时间: {patient_info['symptom_duration']}
既往病史: {patient_info['medical_history']}
检查类型: 胸部X线正位片
图像尺寸: {orig_w} x {orig_h} 像素

【AI辅助检测结果（仅供参考）】
{det_text}

【报告要求】
请按以下结构生成完整报告，必须使用中文，内容真实准确，不编造：

第一部分：智能医学影像分析报告
1. 影像学发现 - 详细描述你在X光片中观察到的所有异常（密度变化、形态特征、分布模式），使用专业放射科术语（如：斑片状浸润影、磨玻璃样改变、空气支气管征、肋膈角变钝/消失等）
2. AI诊断结论 - 基于影像表现给出综合诊断意见
3. 主要病变分析 - 对最重要的发现做深度解析

第二部分：病情深度剖析与临床路径建议
4. 鉴别诊断分析 - 列出可能的鉴别诊断，按概率排序，给出排除/支持依据
5. 风险分层与预警 - 评估风险等级，标注紧急情况
6. 临床路径建议 - 建议的进一步检查和治疗方向
7. 总结

注意：
- 你看到的是原始X光片，请基于你的视觉分析，不要完全依赖AI检测结果
- 使用专业术语但保持可读性
- 如果AI检测结果与你的观察不一致，以你的观察为准
- 报告中不要出现"AI检测到"这样的表述，要用"影像学表现为"等专业表述"""

print(f"  提示词长度: {len(PROMPT)} 字符")

# ===================================================================
# Step 3: MedGemma 1.5 4B VLM + LoRA 加载并生成报告
# ===================================================================
print("\n[Step 3/4] 加载 MedGemma 1.5 4B VLM + LoRA...")

from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from peft import PeftModel

import_base = Gemma3ForConditionalGeneration.from_pretrained(
    MEDGEMMA_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

if not hasattr(import_base, "_medgemma_lora_loaded"):
    import_base = PeftModel.from_pretrained(import_base, LORA_PATH)
    import_base = import_base.merge_and_unload()
    import_base._medgemma_lora_loaded = True

processor = AutoProcessor.from_pretrained(MEDGEMMA_PATH, trust_remote_code=True)

print(f"  MedGemma设备: {import_base.device}")
print(f"  dtype: {import_base.dtype}")
torch_mem = torch.cuda.memory_allocated() / 1024**3
print(f"  GPU显存占用: {torch_mem:.1f} GB")

# 构建Chat消息
messages = [
    {"role": "user", "content": [
        {"type": "image", "image": img_rgb},
        {"type": "text", "text": PROMPT},
    ]}
]

inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt"
).to(import_base.device)

input_len = inputs["input_ids"].shape[1]
print(f"  输入token数: {input_len}")
print(f"  开始生成报告 (max_new_tokens=2048)...")

with torch.inference_mode():
    outputs = import_base.generate(
        **inputs,
        max_new_tokens=2048,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.05,
    )

report = processor.batch_decode(
    outputs[:, input_len:],
    skip_special_tokens=True
)[0]

print(f"  报告生成完成, 长度: {len(report)} 字符")

# 释放MedGemma显存
del import_base, processor
gc.collect()
torch.cuda.empty_cache()

# ===================================================================
# Step 4: 保存所有输出
# ===================================================================
print("\n[Step 4/4] 保存输出文件...")

# 主报告
report_path = OUTPUT_DIR / "vlm_report_md.md"
report_path.write_text(report, encoding="utf-8")

# 包装成HTML
html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>医学影像VLM分析报告</title>
<style>
body {{ font-family: 'Microsoft YaHei','SimHei',sans-serif; max-width:900px; margin:0 auto; padding:20px; line-height:1.9; color:#333; }}
h1 {{ color:#1a5276; border-bottom:3px solid #2980b9; padding-bottom:10px; }}
h2 {{ color:#2471a3; border-bottom:2px solid #85c1e9; padding-bottom:6px; }}
h3 {{ color:#2e86c1; }}
strong {{ color:#2c3e50; }}
.disclaimer {{ color:#7f8c8d; font-size:14px; border-top:1px solid #ddd; padding-top:15px; margin-top:30px; }}
</style></head>
<body>
<h1>医学影像VLM分析报告 (MedGemma 1.5 4B + LoRA)</h1>
<p><strong>患者:</strong> {patient_info['name']}, {patient_info['age']}岁, {patient_info['gender']}</p>
<p><strong>主诉:</strong> {patient_info['symptoms']}</p>
<p><strong>生成模型:</strong> MedGemma 1.5 4B VLM + LoRA (3873 steps, 本地部署)</p>
<p><strong>检测模型:</strong> RFDETRLarge Weak3 Varifocal MS960 (检测到{len(detections)}处异常)</p>
<p><strong>生成时间:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<hr>
<pre style="white-space:pre-wrap; font-family:inherit; line-height:1.9;">{report}</pre>
<hr>
<p class="disclaimer">本报告由本地部署的MedGemma 1.5 4B视觉语言模型(VLM)直接分析X光片生成，结合RF-DETR检测结果作为辅助参考。仅供临床医生参考，不能替代专业医生的最终诊断。</p>
</body></html>"""
html_path = OUTPUT_DIR / "vlm_report.html"
html_path.write_text(html_content, encoding="utf-8")

# 完整信息JSON
info = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "pipeline": "RF-DETR + MedGemma 1.5 4B VLM + LoRA",
    "detection_model": "RFDETRLarge Weak3 Varifocal MS960",
    "report_model": "MedGemma 1.5 4B + LoRA (3873 steps, expert_style)",
    "patient": patient_info,
    "image_size": [orig_w, orig_h],
    "detections": detections,
    "report_length": len(report),
    "report": report,
}
json_path = OUTPUT_DIR / "vlm_report_full.json"
json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

# 日志
log_path = OUTPUT_DIR / "vlm_pipeline_log.txt"
log_path.write_text(
    f"全流程测试 v3 (纯本地VLM) 日志\n"
    f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    f"检测模型: {CHECKPOINT_PATH}\n"
    f"VLM模型: MedGemma 1.5 4B + LoRA ({LORA_PATH})\n"
    f"图片: {IMAGE_PATH}\n"
    f"检测数: {len(detections)}\n"
    f"报告长度: {len(report)} 字符\n"
    f"输出目录: {OUTPUT_DIR}\n",
    encoding="utf-8",
)

# 标注图片
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(img.convert("RGB"))
    colors = ["red", "blue", "green"]
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = colors[d["class_index"] % len(colors)]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, f"{d['class']} ({d['confidence']:.2f})",
                color=color, fontsize=10, bbox=dict(facecolor="white", alpha=0.8))
    ax.set_title(f"RF-DETR + MedGemma VLM: {len(detections)} objects")
    ax.axis("off")
    fig.savefig(OUTPUT_DIR / "vlm_annotated.jpg", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  标注图片已保存")
except Exception as e:
    print(f"  标注图片跳过: {e}")

# ===================================================================
# 完成
# ===================================================================
print()
print("=" * 70)
print("  全流程端到端测试 v3 完成!")
print("=" * 70)
for f in sorted(OUTPUT_DIR.glob("vlm_*")):
    size_kb = f.stat().st_size / 1024
    print(f"  {size_kb:>8.1f} KB  {f.name}")
print(f"\n  输出目录: {OUTPUT_DIR}")
print(f"  报告摘要(前300字):")
print(report[:300])
print("...")
print(f"  完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)