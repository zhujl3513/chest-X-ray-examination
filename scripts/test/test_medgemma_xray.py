"""测试 MedGemma 1.5 4B 直接对X光片生成医学报告"""
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
import torch

model_path = r"E:\medgemma-1.5-4b-it"
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model = Gemma3ForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)

img = Image.open(r"C:\Users\46523\Desktop\7.jpg").convert("RGB")
print(f"Image size: {img.size}")

prompt = """You are a professional radiologist. Please analyze this chest X-ray image.

Describe what you see in detail, including:
1. Any abnormalities (consolidation, infiltration, nodules, pleural effusion, cardiomegaly, etc.)
2. The location and severity of findings
3. Possible differential diagnoses

Answer in Chinese."""

messages = [
    {"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": prompt}
    ]}
]

inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt"
).to(model.device)

print(f"Input shape: {inputs['input_ids'].shape}")

with torch.inference_mode():
    outputs = model.generate(
        **inputs, max_new_tokens=1024, do_sample=True,
        temperature=0.7, top_p=0.9
    )

response = processor.batch_decode(
    outputs[:, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)[0]

print("=" * 60)
print("MedGemma 1.5 4B 医学报告:")
print("=" * 60)
print(response)
print("=" * 60)