"""快速诊断脚本：测试YOLO检测速度（GPU/CPU）和LM Studio Reranker连通性"""
import os, sys, time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ULTRALYTICS_SRC = str(_PROJECT_ROOT / "ultralytics")
if _ULTRALYTICS_SRC not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_SRC)
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import numpy as np
from PIL import Image

# ===== 配置 =====
TEST_IMAGE = r"E:\biyesheji\datasets\rf_detr_full14_recallclean_u7k_large2026_20260428\train\vinbig_018b348fd699821cdbc5bdc0b329982c.jpg"
MODEL_PATH = str(_PROJECT_ROOT / "runs/detect/pipeline_s3_14class_transfer_896_20260522_r12/weights/best.pt")
LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_API_KEY = "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY"
RERANKER_MODEL = "qwen3-reranker-8b"

print("=" * 70)
print("  YOLO 检测速度 & LM Studio Reranker 诊断测试")
print("=" * 70)

# ===== 1. CUDA 环境 =====
print("\n[1/5] CUDA 环境检查")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        total = torch.cuda.get_device_properties(i).total_mem / 1e9
        alloc = torch.cuda.memory_allocated(i) / 1e9
        print(f"  GPU{i}: {name} ({total:.1f}GB total, {alloc:.2f}GB allocated)")
else:
    print("  ⚠️ CUDA 不可用！")

# ===== 2. 注册自定义模块 =====
print("\n[2/5] 注册自定义模块...")
sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))
try:
    from scripts.utils.app_streamlit import _patch_ultralytics_custom_modules
    _patch_ultralytics_custom_modules(enable_custom_arch=False)
    print("  ✅ 自定义模块注册成功")
except Exception as e:
    print(f"  ⚠️ 自定义模块注册失败: {e}")

# ===== 3. YOLO 模型加载 + GPU Warmup =====
print(f"\n[3/5] YOLO 模型加载: {Path(MODEL_PATH).name}")
from ultralytics import YOLO

if not Path(MODEL_PATH).exists():
    print(f"  ❌ 模型文件不存在: {MODEL_PATH}")
    sys.exit(1)

model = YOLO(MODEL_PATH)

# GPU 加载
if torch.cuda.is_available():
    device = "cuda:0"
    model.to(device)
    # Warmup
    t0 = time.time()
    dummy = torch.zeros(1, 3, 448, 448, device=device)
    _ = model(dummy, verbose=False, device=device)
    del dummy
    torch.cuda.empty_cache()
    warmup_vram = torch.cuda.memory_allocated(0) / 1e9
    print(f"  ✅ GPU warmup 完成: {time.time()-t0:.2f}s, VRAM={warmup_vram:.2f}GB")
else:
    device = "cpu"
    print(f"  ⚠️ 使用 CPU")

# ===== 4. YOLO 检测速度测试 =====
print(f"\n[4/5] YOLO 检测速度测试 (device={device})")
if not Path(TEST_IMAGE).exists():
    print(f"  ❌ 测试图片不存在: {TEST_IMAGE}")
    # Try a fallback
    fallback_imgs = list((_PROJECT_ROOT / "datasets").rglob("*.jpg"))
    if fallback_imgs:
        TEST_IMAGE = str(fallback_imgs[0])
        print(f"  → 使用备用图片: {TEST_IMAGE}")
    else:
        print(f"  ❌ 无可用测试图片")
        sys.exit(1)

img = np.array(Image.open(TEST_IMAGE).convert("RGB"))
print(f"  图片尺寸: {img.shape}")

# 多次运行取平均
timings = {"gate_448": [], "detect_896": []}
for run in range(5):
    # Stage 1: 门控扫描 (448)
    t0 = time.time()
    r1 = model(img, conf=0.20, iou=0.6, imgsz=448, max_det=30, verbose=False, device=device)
    t_gate = time.time() - t0
    timings["gate_448"].append(t_gate)
    
    # Stage 2: 详细检测 (896)
    t0 = time.time()
    r2 = model(img, conf=0.45, iou=0.6, imgsz=896, max_det=100, verbose=False, device=device)
    t_det = time.time() - t0
    timings["detect_896"].append(t_det)

    # 检测结果统计
    n_gate = sum(len(r.boxes) for r in r1 if r.boxes is not None)
    n_det = sum(len(r.boxes) for r in r2 if r.boxes is not None)
    
    if run == 0:
        print(f"  Run {run+1}: gate={t_gate*1000:.0f}ms ({n_gate}框), detect={t_det*1000:.0f}ms ({n_det}框)")
    else:
        print(f"  Run {run+1}: gate={t_gate*1000:.0f}ms, detect={t_det*1000:.0f}ms")

avg_gate = sum(timings["gate_448"]) / len(timings["gate_448"]) * 1000
avg_det = sum(timings["detect_896"]) / len(timings["detect_896"]) * 1000
print(f"\n  📊 平均耗时 (5次):")
print(f"     门控扫描 (448px): {avg_gate:.0f}ms")
print(f"     详细检测 (896px): {avg_det:.0f}ms")
print(f"     总计 (级联):      {avg_gate + avg_det:.0f}ms")

if avg_det > 2000:
    print(f"  ⚠️ 检测耗时 >2s，可能仍在CPU上运行！")
elif avg_det > 500:
    print(f"  ⚠️ 检测耗时偏高，请检查GPU利用率")
else:
    print(f"  ✅ 检测速度正常 (GPU)")

# ===== 5. LM Studio Reranker 连通性测试 =====
print(f"\n[5/5] LM Studio Reranker 连通性测试 (model={RERANKER_MODEL})")
try:
    from openai import OpenAI
    client = OpenAI(base_url=LM_STUDIO_BASE_URL, api_key=LM_STUDIO_API_KEY, timeout=30)
    
    # 列出可用模型
    models = client.models.list()
    model_ids = [m.id for m in models.data]
    print(f"  LM Studio 已加载模型: {model_ids}")
    
    # 检查 reranker 是否在列表中
    reranker_loaded = any(RERANKER_MODEL.lower() in m.lower() for m in model_ids)
    if reranker_loaded:
        print(f"  ✅ Reranker 模型已加载: {RERANKER_MODEL}")
    else:
        print(f"  ⚠️ Reranker 模型未在已加载列表中找到")
        print(f"     可用模型: {model_ids}")
    
    # 测试 chat completions 方式的 rerank
    test_query = "胸部X线 心脏增大 cardiomegaly diagnosis"
    test_docs = [
        "心影增大是心力衰竭的常见影像学表现，心胸比大于0.5提示心脏增大",
        "肺纤维化表现为网格状、蜂窝状改变，晚期出现牵拉性支气管扩张",
        "正常胸部X线肺野透亮度正常，心影大小正常，肋膈角锐利",
    ]
    
    print(f"\n  测试 Reranker 评分 (chat completions 方式)...")
    t0 = time.time()
    scores = []
    for doc in test_docs:
        try:
            resp = client.chat.completions.create(
                model=RERANKER_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个文档相关性评分器。给定一个查询和一个文档片段，请只输出一个0到1之间的小数，表示文档与查询的相关程度。1表示完全相关，0表示完全不相关。只输出数字，不要其他文字。"},
                    {"role": "user", "content": f"查询：{test_query}\n\n文档：{doc}"}
                ],
                max_tokens=16,
                temperature=0.0,
            )
            raw = resp.choices[0].message.content.strip()
            import re
            nums = re.findall(r'[\d.]+', raw)
            score = float(nums[0]) if nums else 0.0
            score = min(max(score, 0.0), 1.0)
            scores.append(score)
            print(f"    文档: \"{doc[:40]}...\" → 得分={score:.3f} (原始输出: \"{raw}\")")
        except Exception as e:
            scores.append(0.0)
            print(f"    文档: \"{doc[:40]}...\" → ❌ 错误: {e}")
    
    rerank_time = time.time() - t0
    print(f"\n  Reranker 总耗时: {rerank_time:.1f}s ({len(test_docs)}篇文档)")
    if all(s > 0 for s in scores):
        print(f"  ✅ Reranker 工作正常")
    elif any(s > 0 for s in scores):
        print(f"  ⚠️ Reranker 部分工作")
    else:
        print(f"  ❌ Reranker 未返回有效分数")

except Exception as e:
    print(f"  ❌ LM Studio 连接失败: {e}")

print("\n" + "=" * 70)
print("  诊断完成")
print("=" * 70)
