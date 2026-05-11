"""全流程端到端测试脚本 v2: RF-DETR检测 -> 医学报告生成 (GPU1)
模型: RFDETRLarge Weak3 Varifocal MS960
图片: C:/Users/46523/Desktop/7.jpg
输出: C:/Users/46523/Desktop/yolo/
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import numpy as np
from PIL import Image

CHECKPOINT_PATH = r"E:\biyesheji\runs\detect_rf_detr\gpu0_rfdetr_large_weak3_varifocal_ms960_20260510_r1\checkpoint_best_total.pth"
IMAGE_PATH = r"C:\Users\46523\Desktop\7.jpg"
OUTPUT_DIR = Path(r"C:\Users\46523\Desktop\yolo")
IMAGE_SIZE = 960
NUM_CLASSES = 3
WEAK3_CLASS_NAMES = {0: "Other lesion", 1: "Atelectasis", 2: "Pleural thickening"}
CONF_THRESHOLD = 0.15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("  全流程端到端测试: RF-DETR检测 -> 医学报告生成")
print("=" * 70)
print(f"  开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  模型: {CHECKPOINT_PATH}")
print(f"  图片: {IMAGE_PATH}")
print(f"  输出: {OUTPUT_DIR}")
print(f"  GPU: GPU1 (CUDA_VISIBLE_DEVICES=1)")
print(f"  类别: {NUM_CLASSES} (Weak3: Other lesion, Atelectasis, Pleural thickening)")
print("=" * 70)

# ====== Step 1: 加载图像并检查 ======
print("\n[Step 1/5] 加载图像...")
img = Image.open(IMAGE_PATH)
orig_w, orig_h = img.size
print(f"  原始尺寸: {orig_w}x{orig_h}")
print(f"  模式: {img.mode}")

img_rgb = img.convert("RGB") if img.mode != "RGB" else img
print(f"  RGB模式: {img_rgb.mode}, 尺寸: {img_rgb.size}")

# ====== Step 2: 加载RF-DETR模型 ======
print("\n[Step 2/5] 加载RF-DETR模型 (GPU1)...")

from rfdetr import RFDETRLarge

model = RFDETRLarge(
    pretrain_weights=CHECKPOINT_PATH,
    num_classes=NUM_CLASSES,
    resolution=IMAGE_SIZE,
    positional_encoding_size=IMAGE_SIZE // 16,
)

print(f"  设备: {model.model_config.device}")
print(f"  类别名称: {model.class_names}")
if torch.cuda.is_available():
    print(f"  GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ====== Step 3: 运行检测推理 ======
print("\n[Step 3/5] 运行检测推理...")

raw_results = model.predict(img_rgb, threshold=CONF_THRESHOLD)
print(f"  原始结果类型: {type(raw_results)}")

if hasattr(raw_results, "__len__"):
    print(f"  原始检测数: {len(raw_results)}")
    if len(raw_results) > 0:
        print(f"  可用字段: {list(raw_results.keys()) if hasattr(raw_results, 'keys') else 'N/A'}")
else:
    print("  无检测结果或格式异常")

# 将Supervision Detections格式转换为标准字典格式
detections = []
try:
    if hasattr(raw_results, "xyxy") and hasattr(raw_results, "confidence"):
        n = len(raw_results.xyxy) if hasattr(raw_results.xyxy, "__len__") else 0
        print(f"  检测框数量: {n}")
        for i in range(n):
            cls_id = int(raw_results.class_id[i]) if hasattr(raw_results, "class_id") else 0
            conf = float(raw_results.confidence[i]) if hasattr(raw_results, "confidence") else 0
            bbox = raw_results.xyxy[i].tolist()
            cls_name = WEAK3_CLASS_NAMES.get(cls_id, f"class_{cls_id}")
            detections.append({
                "class_index": cls_id,
                "confidence": round(conf, 4),
                "bbox": [round(float(x), 1) for x in bbox],
                "class": cls_name,
            })
            print(f"    [{i+1}] {cls_name}: conf={conf:.4f} @ bbox={[round(float(x),1) for x in bbox]}")
    else:
        print("  xyxy/confidence字段不存在, 检查原始格式...")
        if isinstance(raw_results, dict):
            print(f"  字典keys: {list(raw_results.keys())}")
        elif isinstance(raw_results, list):
            print(f"  列表长度: {len(raw_results)}")
        elif hasattr(raw_results, "keys"):
            print(f"  对象keys: {list(raw_results.keys())}")
except Exception as e:
    print(f"  解析检测结果时出错: {e}")
    import traceback
    traceback.print_exc()

print(f"\n  最终有效检测数: {len(detections)}")

# 保存检测结果JSON
det_result_path = OUTPUT_DIR / "detection_result.json"
det_result_path.write_text(json.dumps({
    "image": IMAGE_PATH,
    "image_size": [orig_w, orig_h],
    "model": "RFDETRLarge Weak3 Varifocal MS960",
    "num_detections": len(detections),
    "confidence_threshold": CONF_THRESHOLD,
    "detections": detections,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"  检测结果已保存: {det_result_path}")

# 保存标注图片
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(img, cmap="gray")
    colors = ["red", "blue", "green"]
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = colors[d["class_index"] % len(colors)]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, f"{d['class']} ({d['confidence']:.2f})", color=color, fontsize=10,
                bbox=dict(facecolor="white", alpha=0.8))
    ax.set_title(f"RF-DETR Detection: {len(detections)} objects found (Weak3 model)")
    ax.axis("off")
    annotated_path = OUTPUT_DIR / "annotated_image.jpg"
    fig.savefig(annotated_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  标注图片已保存: {annotated_path}")
except Exception as e:
    print(f"  标注图片生成跳过: {e}")

# ====== Step 4: 生成医学报告 ======
print("\n[Step 4/5] 生成医学报告...")

sys.path.insert(0, r"E:\biyesheji")
from medical_report_engine import generate_full_report

patient_info = {
    "name": "张建国",
    "age": "62",
    "gender": "男",
    "symptoms": "持续咳嗽2周, 咳黄痰, 伴发热38.2度, 胸闷气促, 乏力",
    "symptom_duration": "2周",
    "medical_history": "高血压10年, 2型糖尿病5年, 吸烟史30年(20支/天)",
}

result = generate_full_report(
    detections=detections,
    patient_info=patient_info,
    image_shape=(orig_h, orig_w),
    model_name="RF-DETR Large (Weak3 Varifocal MS960)",
    output_format="all",
)

# 保存各类报告
md_path = OUTPUT_DIR / "medical_report.md"
md_path.write_text(result["markdown"], encoding="utf-8")
print(f"  Markdown报告: {md_path} ({len(result['markdown'])} 字符)")

html_path = OUTPUT_DIR / "medical_report.html"
html_path.write_text(result["html"], encoding="utf-8")
print(f"  HTML报告: {html_path} ({len(result['html'])} 字符)")

json_path = OUTPUT_DIR / "medical_report_structured.json"
json_path.write_text(result["structured_json"], encoding="utf-8")
print(f"  结构化JSON: {json_path}")

summary_path = OUTPUT_DIR / "medical_report_summary.txt"
summary_path.write_text(result["summary_text"], encoding="utf-8")
print(f"  摘要文本: {summary_path}")

# 保存质量评分
quality = json.loads(result["quality_score"])
quality_path = OUTPUT_DIR / "report_quality_score.json"
quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")

quick = json.loads(result["quick_score"])
print(f"\n  报告质量评分:")
print(f"    结构化评分: {quality['total_score']}/{quality['max_score']} ({quality['percentage']}%) - {quality['grade']}")
print(f"    快速评分: {quick['total_score']}/100 ({quick['percentage']}%) - {quick['grade']}")

# ====== Step 5: 输出清单 ======
print("\n" + "=" * 70)
print("  [Step 5/5] 测试完成 - 输出文件清单")
print("=" * 70)
for f in sorted(OUTPUT_DIR.glob("*")):
    size_kb = f.stat().st_size / 1024
    print(f"  {size_kb:>8.1f} KB  {f.name}")

# 保存运行日志
log_path = OUTPUT_DIR / "pipeline_run_log.txt"
log_path.write_text(
    f"全流程端到端测试日志\n"
    f"模型: {CHECKPOINT_PATH}\n"
    f"图片: {IMAGE_PATH}\n"
    f"检测数: {len(detections)}\n"
    f"质量评分: {quality['total_score']}/{quality['max_score']} ({quality['percentage']}%)\n"
    f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    f"输出目录: {OUTPUT_DIR}\n",
    encoding="utf-8",
)

print(f"\n  输出目录: {OUTPUT_DIR}")
print(f"  完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)
print("\n全流程端到端测试通过!")