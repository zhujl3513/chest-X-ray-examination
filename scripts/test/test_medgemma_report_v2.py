"""测试 MedGemma VLM 报告生成 - 优化版本"""
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from peft import PeftModel
import torch
import gc

MEDGEMMA_PATH = r"E:\medgemma-1.5-4b-it"
LORA_PATH = r"E:\biyesheji\knowledge\medgemma_report_lora_output_gpu1_16g_r1\final"
IMAGE_PATH = r"C:\Users\46523\Desktop\7.jpg"

print("加载模型...")
base = Gemma3ForConditionalGeneration.from_pretrained(
    MEDGEMMA_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
base = PeftModel.from_pretrained(base, LORA_PATH)
base = base.merge_and_unload()
processor = AutoProcessor.from_pretrained(MEDGEMMA_PATH, trust_remote_code=True)

img = Image.open(IMAGE_PATH).convert("RGB")

# 改进的prompt - 不放结构化格式，让模型自由生成
prompt_template = """你是一位拥有30年经验的放射科主任医师，现在需要为一位患者出具正式的胸部X线诊断报告。

患者信息：
- 姓名：张建国
- 年龄：62岁
- 性别：男
- 主要症状：持续咳嗽2周，咳黄痰，伴发热38.2度，胸闷气促
- 既往病史：高血压10年，2型糖尿病5年，吸烟30年（20支/天）

AI辅助检测到右肺野外带下部有一处肺不张区域（置信度31.35%）。

请你结合原始X光片的直接观察，写一份完整详细的影像诊断报告。报告应包含以下内容，用自然段落书写，不要使用编号列表：

首先是影像学发现部分，用专业术语详细描述你在片中看到的所有异常表现，包括病变的密度、形态、边界、分布范围和位置。要使用放射科的标准描述术语。

然后给出你的诊断意见，综合分析影像表现和临床信息。

接着进行鉴别诊断，列出可能的疾病并按可能性排序，说明支持和不支持每种诊断的影像学和临床依据。

最后是建议，包括需要进一步做的检查和临床处理建议。

请用中文生成一份完整的报告，字数不少于800字。"""

messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt_template}]}]

inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt").to(base.device)
input_len = inputs["input_ids"].shape[1]

with torch.inference_mode():
    outputs = base.generate(**inputs, max_new_tokens=2048, do_sample=True, temperature=0.8, top_p=0.95,
                            repetition_penalty=1.1, no_repeat_ngram_size=3)

report = processor.batch_decode(outputs[:, input_len:], skip_special_tokens=True)[0]

print("=" * 70)
print(f"报告长度: {len(report)} 字符")
print("=" * 70)
print(report)
print("=" * 70)

# 清理
del base, processor
gc.collect()
torch.cuda.empty_cache()