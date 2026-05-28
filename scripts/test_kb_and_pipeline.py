"""深度检查: FAISS知识库内容质量 + 模型真实指标 + 全流程测试"""
import sys, os, time, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "E:/biyesheji/scripts/utils")

PROJECT_ROOT = Path("E:/biyesheji")
_KB_PATH = PROJECT_ROOT / "knowledge/lmstudio_pdf_kb_qwen3_8b_20260526_0722"

# ===== 1. 知识库内容质量检查 =====
print("=" * 70)
print("1. 知识库内容质量采样检查")
print("=" * 70)

import faiss
idx = faiss.read_index(str(_KB_PATH / "index.faiss"))
chunks = pickle.load(open(str(_KB_PATH / "chunks.pkl"), 'rb'))

# 统计来源分布
from collections import Counter
sources = Counter()
cn_count = 0
en_count = 0
medical_kw = ["胸", "肺", "心", "病", "诊断", "影像", "X线", "CT", "临床", "呼吸", "感染", "结核",
              "pneumonia", "lung", "chest", "xray", "radiology", "diagnosis", "clinical", "disease",
              "tuberculosis", "pulmonary", "respiratory", "pleural", "thoracic"]

for c in chunks:
    if isinstance(c, dict):
        src = c.get("source", "?")
        sources[src] += 1
        txt = c.get("text", "")
        cn = sum(1 for ch in txt if '\u4e00' <= ch <= '\u9fff')
        if cn > 50:
            cn_count += 1
        else:
            en_count += 1

print(f"\n文档来源Top-10:")
for src, cnt in sources.most_common(10):
    print(f"  {cnt:6d} | {src[:80]}")
print(f"\n中文文档: {cn_count}, 英文文档: {en_count}")
print(f"中文占比: {cn_count/len(chunks)*100:.1f}%")

# 找医学相关chunks
medical_chunks = []
for i, c in enumerate(chunks):
    if isinstance(c, dict):
        txt = c.get("text", "").lower()
        hits = sum(1 for kw in medical_kw if kw.lower() in txt)
        if hits >= 2:
            medical_chunks.append((i, c))
            if len(medical_chunks) >= 5:
                break

print(f"\n医学相关chunks采样 (从{len(chunks)}个中):")
if medical_chunks:
    for idx, (i, c) in enumerate(medical_chunks):
        txt = c.get("text", "")[:200]
        src = c.get("source", "?")
        print(f"\n  [{idx+1}] 索引#{i} | {src}")
        print(f"  {txt}...")
else:
    print("  ❌ 未找到医学相关chunks！知识库可能全是非医学内容！")

# ===== 2. 模型真实指标 =====
print("\n" + "=" * 70)
print("2. 模型真实指标扫描")
print("=" * 70)

runs_detect = PROJECT_ROOT / "runs" / "detect"
key_runs = {
    "S3_14class": "pipeline_s3_14class_transfer_896_20260522_r12",
    "S5_multitask": "pipeline_s5_multitask_breakthrough_896_20260525_r12",
    "S4_14class": "pipeline_s4_14class_antiblack_bg_896_20260524_r13",
}

for label, run_name in key_runs.items():
    run_dir = runs_detect / run_name
    if not run_dir.exists():
        print(f"\n{label}: 目录不存在")
        continue
    
    # Try evaluation_summary.json
    eval_f = run_dir / "evaluation_summary.json"
    best_pt = run_dir / "weights" / "best.pt"
    
    test_metric = "?"
    val_metric = "?"
    
    if eval_f.exists():
        try:
            data = json.load(open(eval_f))
            if isinstance(data, dict):
                tm = data.get("test_metric", data.get("test", {}).get("metrics/mAP50-95(B)", None))
                vm = data.get("metric", data.get("val_metric", data.get("val", {}).get("metrics/mAP50-95(B)", None)))
                if tm is not None:
                    test_metric = f"{tm:.4f}" if isinstance(tm, (int, float)) else str(tm)[:8]
                if vm is not None:
                    val_metric = f"{vm:.4f}" if isinstance(vm, (int, float)) else str(vm)[:8]
        except:
            pass
    
    # Check experiment_summary.json  
    exp_f = run_dir / "experiment_summary.json"
    if exp_f.exists():
        try:
            data = json.load(open(exp_f))
            if isinstance(data, dict):
                if val_metric == "?":
                    vm = data.get("metric", data.get("best_metric"))
                    if vm is not None:
                        val_metric = f"{vm:.4f}" if isinstance(vm, (int, float)) else str(vm)[:8]
        except:
            pass
    
    best_exists = best_pt.exists()
    print(f"\n{label}:")
    print(f"  best.pt存在: {best_exists}")
    print(f"  val metric: {val_metric}")
    print(f"  test metric: {test_metric}")
    if best_exists:
        print(f"  best.pt路径: {best_pt}")

# ===== 3. 全流程测试 =====
print("\n" + "=" * 70)
print("3. 全流程测试 (检测+报告+RAG)")
print("=" * 70)

# 检查LM Studio
try:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio", timeout=10)
    models = client.models.list()
    print(f"\n✅ LM Studio 连接成功")
    model_names = [m.id for m in models.data] if hasattr(models, 'data') else [str(m) for m in models]
    print(f"  可用模型: {model_names[:5]}")
except Exception as e:
    print(f"\n⚠️ LM Studio 连接失败: {e}")

# 测试Embedding
print("\n--- Embedding API测试 ---")
try:
    client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio", timeout=30)
    resp = client.embeddings.create(
        model="text-embedding-qwen3-embedding-8b",
        input=["胸部X线 肺炎 诊断 影像学特征"]
    )
    emb = np.array([r.embedding for r in resp.data])
    print(f"  ✅ Embedding成功, 维度={emb.shape[1]}")
    
    # 用真实embedding检索FAISS
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    D, I = idx.search(emb.astype("float32"), k=5)
    print(f"\n  用真实Embedding检索FAISS (肺炎):")
    for rank, (di, ii) in enumerate(zip(D[0], I[0])):
        if 0 <= ii < len(chunks):
            c = chunks[ii]
            if isinstance(c, dict):
                txt = c.get("text", "")[:150]
                src = c.get("source", "?")
                print(f"  [{rank+1}] dist={di:.4f} | {src[:60]}")
                print(f"       {txt}...")
except Exception as e:
    print(f"  ❌ Embedding失败: {e}")

print("\n" + "=" * 70)
print("全部检查完成")
print("=" * 70)