"""后端组件诊断：逐项测试YOLO/Embedding/Reranker/LLM"""
import os, sys, time
sys.path.insert(0, r"E:\biyesheji")
sys.path.insert(0, r"E:\biyesheji\scripts")

# 1. YOLO模型加载测试
print("=== 1. YOLO模型加载 ===")
t0 = time.time()
try:
    from ultralytics import YOLO
    model_path = r"E:\biyesheji\runs\detect\pipeline_s3_14class_transfer_896_20260522_r12\weights\best.pt"
    model = YOLO(model_path)
    import torch
    model.to("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"✅ YOLO模型加载成功 ({time.time()-t0:.1f}s)")
    print(f"   路径: {model_path}")
    print(f"   设备: {model.device}")
except Exception as e:
    print(f"❌ YOLO加载失败 ({time.time()-t0:.1f}s): {e}")
    import traceback
    traceback.print_exc()

# 2. LM Studio Embedding测试
print("\n=== 2. LM Studio Embedding ===")
t0 = time.time()
try:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:1234/v1", api_key="sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY", timeout=30)
    resp = client.embeddings.create(
        model="text-embedding-qwen3-embedding-8b",
        input=["胸部X线诊断测试句子"],
    )
    emb = resp.data[0].embedding
    print(f"✅ Embedding成功 ({time.time()-t0:.1f}s), 维度={len(emb)}")
except Exception as e:
    print(f"❌ Embedding失败 ({time.time()-t0:.1f}s): {e}")

# 3. LM Studio Reranker测试
print("\n=== 3. LM Studio Reranker ===")
t0 = time.time()
try:
    resp = client.post("/v1/rerank", json={
        "model": "qwen3-reranker-8b",
        "query": "胸部X线气胸诊断",
        "documents": ["气胸是肺组织压缩", "骨折需要石膏固定", "胸膜线可见提示气胸"]
    })
    results = resp.json().get("results", [])
    scores = [r.get("relevance_score", 0) for r in results]
    print(f"✅ Reranker成功 ({time.time()-t0:.1f}s), scores={scores}")
except Exception as e:
    print(f"❌ Reranker失败 ({time.time()-t0:.1f}s): {e}")

# 4. LM Studio LLM Chat测试(短文本)
print("\n=== 4. LM Studio LLM Chat ===")
t0 = time.time()
try:
    resp = client.chat.completions.create(
        model="qwen3.6-35b-a3b-apex",
        messages=[{"role": "user", "content": "请简单回答：什么是气胸？用一句话。不要超过50字。"}],
        max_tokens=200,
        temperature=0.5,
        extra_body={"expert_count": 8}
    )
    content = resp.choices[0].message.content
    tokens = resp.usage.completion_tokens if resp.usage else 0
    print(f"✅ LLM Chat成功 ({time.time()-t0:.1f}s), tokens={tokens}")
    print(f"   回答: {content[:200]}")
except Exception as e:
    print(f"❌ LLM失败 ({time.time()-t0:.1f}s): {e}")

# 5. YOLO推理测试
print("\n=== 5. YOLO推理测试 ===")
t0 = time.time()
try:
    import glob, cv2, random
    test_dir = r"E:\biyesheji\datasets\rf_detr_full14_recallclean_u7k_large2026_20260428\test"
    imgs = glob.glob(test_dir + "/*.jpg") + glob.glob(test_dir + "/*.png")
    if imgs:
        img_path = random.choice(imgs)
        img = cv2.imread(img_path)
        results = model(img, conf=0.25, iou=0.45, imgsz=896)
        dets = results[0].boxes
        n_det = len(dets) if dets is not None else 0
        print(f"✅ YOLO推理成功 ({time.time()-t0:.1f}s), 检测到{n_det}个目标")
        print(f"   图片: {os.path.basename(img_path)}")
        if dets is not None and len(dets) > 0:
            for box in dets[:3]:
                cls_id = int(box.cls[0]) if hasattr(box, 'cls') else 0
                conf = float(box.conf[0]) if hasattr(box, 'conf') else 0
                print(f"   cls={cls_id}, conf={conf:.3f}")
    else:
        print(f"⚠️ 测试目录无图片")
except Exception as e:
    print(f"❌ YOLO推理失败 ({time.time()-t0:.1f}s): {e}")
    import traceback
    traceback.print_exc()

print("\n=== 诊断完成 ===")