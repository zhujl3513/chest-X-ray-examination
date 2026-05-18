from PIL import Image

from generate_chest_xray_zh_report import generate_report_result


image_path = r"C:\Users\46523\Desktop\6.png"
detections = [
    {
        "id": 1,
        "class": "Lung Opacity",
        "class_cn": "肺部高密度影",
        "confidence": 0.83,
        "bbox": [164, 74, 194, 125],
        "candidate_phrase_zh": "中线附近中上肺野片状高密度影候选",
        "region_zh": "中线附近中上肺野",
        "pneumonia_related": True,
    }
]
patient_info = {
    "name": "测试患者",
    "age": "56",
    "gender": "女",
    "symptoms": "发热、咳嗽",
    "symptom_duration": "3天",
    "medical_history": "未提供",
}

result = generate_report_result(
    Image.open(image_path).convert("RGB"),
    detections=detections,
    patient_info=patient_info,
    device_index=0,
    stage1_model="medgemma",
    stage2_model="qwen",
    load_mode="4bit",
    stage2_max_new_tokens=768,
    save_outputs=True,
)
print("FINAL_REPORT_START")
print(result["final_report"])
print("FINAL_REPORT_END")
print("META_FILE", result.get("meta_file", ""))
print("REPORT_FILE", result.get("final_report_file", ""))
print("CUDA", result.get("cuda", {}))
