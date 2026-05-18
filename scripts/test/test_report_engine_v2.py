"""v2.0报告引擎功能测试脚本"""
from medical_report_engine import *
import json

detections = [
    {"class_index": 4, "confidence": 0.87, "bbox": [200, 180, 520, 500]},
    {"class_index": 6, "confidence": 0.65, "bbox": [400, 200, 680, 460]},
    {"class_index": 3, "confidence": 0.72, "bbox": [320, 100, 560, 380]},
]

patient = {
    "name": "张三", "age": "65", "gender": "男",
    "symptoms": "发热3天、咳嗽咳痰、胸闷气促",
    "symptom_duration": "3天",
    "medical_history": "高血压10年、糖尿病5年",
}

result = generate_full_report(detections, patient, (896, 896))

print("=== 报告生成成功 ===")
print(f"Markdown长度: {len(result['markdown'])} 字符")
print()

quality = json.loads(result["quality_score"])
print(f"综合质量评分: {quality['total_score']}/{quality['max_score']} ({quality['percentage']}%)")
print(f"评级: {quality['grade']}")
print()

for dim, score in quality["dimension_scores"].items():
    max_s = quality["dimension_max"][dim]
    print(f"  {dim}: {score}/{max_s}")

print()

quick = json.loads(result["quick_score"])
print(f"快速评分: {quick['total_score']}/{quick['max_score']} ({quick['percentage']}%)")
print()

print("=== 报告预览（前600字符）===")
print(result["markdown"][:600])
print("...")
print()
print("=== 测试通过 ===")

# 测试空检测
print()
print("--- 空检测测试 ---")
empty_result = generate_full_report([], patient, (896, 896))
print(f"空检测报告长度: {len(empty_result['markdown'])} 字符")

eq = json.loads(empty_result["quick_score"])
print(f"空检测快速评分: {eq['total_score']}/{eq['max_score']} ({eq['percentage']}%)")

print()
print("=== 全部测试通过 ===")