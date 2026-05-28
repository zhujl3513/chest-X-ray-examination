"""直接测试 app_streamlit.py 的完整分析管道"""
import os, sys, time, glob, random, cv2

PROJECT_ROOT = r"E:\biyesheji"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT + r"\scripts")
sys.path.insert(0, PROJECT_ROOT + r"\ultralytics")

os.environ.setdefault("ULTRALYTICS_SRC", PROJECT_ROOT + r"\ultralytics")
os.environ.setdefault("PYTHONPATH", PROJECT_ROOT + r"\ultralytics")

print("=== 导入 app_streamlit 模块 ===")
t0 = time.time()
from scripts.utils.app_streamlit import (
    _load_yolo_model_cached, _build_full_prompt, _generate_llm_report,
    _check_lm_studio, _PROJECT_ROOT, _S3_R12_MODEL, _YOLO_MODEL_PATH
)
print(f"导入成功 ({time.time()-t0:.1f}s)")

print(f"\n=== 1. 检查LM Studio ===")
_check_lm_studio()

print(f"\n=== 2. 加载YOLO模型 ===")
print(f"   YOLO路径: {_YOLO_MODEL_PATH}")
t0 = time.time()
model, err = _load_yolo_model_cached()
if model is None:
    print(f"❌ YOLO加载失败: {err}")
    sys.exit(1)
print(f"✅ YOLO加载成功 ({time.time()-t0:.1f}s), device={model.device}")

print(f"\n=== 3. YOLO推理 ===")
test_dir = r"E:\biyesheji\datasets\rf_detr_full14_recallclean_u7k_large2026_20260428\test"
imgs = glob.glob(test_dir + "/*.jpg") + glob.glob(test_dir + "/*.png")
if not imgs:
    print("❌ 无测试图片")
    sys.exit(1)
img_path = random.choice(imgs)
print(f"   图片: {os.path.basename(img_path)}")
img = cv2.imread(img_path)
t0 = time.time()
results = model(img, conf=0.25, iou=0.45, imgsz=896)
dets_raw = results[0]
n_dets = len(dets_raw.boxes) if dets_raw.boxes is not None else 0
print(f"✅ YOLO推理完成 ({time.time()-t0:.1f}s), 检测到{n_dets}个目标")

dets_list = []
if dets_raw.boxes is not None:
    for box in dets_raw.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()
        dets_list.append({
            "class": f"class_{cls_id}",
            "class_cn": f"病变{cls_id}",
            "confidence": conf,
            "bbox": xyxy
        })

print(f"\n=== 4. 构建Prompt/RAG检索 ===")
patient = {"name": "测试患者", "age": "45", "gender": "男", "symptoms": "咳嗽", "symptom_duration": "3天", "medical_history": "无"}
img_shape = img.shape
print(f"   患者: {patient['name']}, 图像: {img_shape}")

t0 = time.time()
try:
    prompt, sorted_dets, rag_docs = _build_full_prompt(dets_list, patient, img_shape)
    print(f"✅ Prompt构建完成 ({time.time()-t0:.1f}s)")
    print(f"   Prompt长度: {len(prompt)}字符")
    print(f"   RAG检索文档数: {len(rag_docs)}")
except Exception as e:
    print(f"❌ Prompt构建失败 ({time.time()-t0:.1f}s): {e}")
    import traceback
    traceback.print_exc()

print(f"\n=== 5. LLM报告生成 ===")
print("   (Qwen3.6-35B-A3B-APEX, 最多等待600s)")
t0 = time.time()
try:
    report, _, _, thinking, max_tok = _generate_llm_report(dets_list, patient, img_shape)
    elapsed = time.time() - t0
    print(f"✅ 报告生成完成 ({elapsed:.0f}s)")
    print(f"   报告长度: {len(report)}字符")
    print(f"   思考过程: {len(thinking)}字符")
    print(f"\n=== 报告前1000字 ===")
    print(report[:1000])
except Exception as e:
    print(f"❌ 报告生成失败 ({time.time()-t0:.1f}s): {e}")
    import traceback
    traceback.print_exc()

print("\n=== 完成 ===")