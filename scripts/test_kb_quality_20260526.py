"""知识库质量测试: Qwen3-Embedding-4B_combined_v17"""
import sys, os, time, json, pickle, random
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

KB_PATH = _PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"
LM_STUDIO_URL = "http://localhost:1234/v1"
LM_STUDIO_KEY = "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY"

print("=" * 70)
print("知识库质量综合测试 - Qwen3-Embedding-4B_combined_v17")
print("=" * 70)

# ===== 1. FAISS索引加载测试 =====
print("\n[1/6] FAISS索引加载测试...")
t0 = time.time()
try:
    import faiss
    index = faiss.read_index(str(KB_PATH / "index.faiss"))
    t_load = time.time() - t0
    print(f"  ✅ FAISS索引加载成功 ({t_load:.1f}s)")
    print(f"     总向量数: {index.ntotal:,}")
    print(f"     维度: {index.d}")
    print(f"     索引类型: {type(index).__name__}")
    nlist = faiss.extract_index_ivf(index).nlist if hasattr(index, 'quantizer') else 'N/A'
    print(f"     nlist: {nlist}")
except Exception as e:
    print(f"  ❌ 加载失败: {e}")
    sys.exit(1)

# ===== 2. Chunks加载与内容分析 =====
print("\n[2/6] Chunks加载与内容分析...")
t0 = time.time()
with open(KB_PATH / "chunks.pkl", "rb") as f:
    chunks = pickle.load(f)
print(f"  ✅ chunks.pkl加载成功 ({time.time()-t0:.1f}s)")
print(f"     chunks数量: {len(chunks):,}")

# 内容采样分析
sample_n = min(2000, len(chunks))
random.seed(42)
sample_indices = random.sample(range(len(chunks)), sample_n)
samples = [chunks[i] for i in sample_indices]

# 来源分析
source_counts = {}
medical_keywords = [
    "肺炎", "肺结", "结核", "气胸", "胸腔", "心影", "肺实变", "肺不张", "胸膜",
    "间质", "纤维化", "钙化", "浸润", "结节", "肿块", "主动脉", "纵隔",
    "pneumonia", "tuberculosis", "pneumothorax", "lung", "pulmonary",
    "chest", "thoracic", "radiology", "radiograph", "CT扫描", "X线",
    "诊断", "治疗", "影像", "病变", "病灶", "临床表现", "鉴别",
    "Fleischner", "ACR", "RSNA", "NIH", "guideline", "diagnosis",
    "医学", "临床", "病理", "感染", "肿瘤", "呼吸困难", "咳嗽",
]
chinese_count = 0
medical_chunks = 0
arxiv_count = 0
total_len = 0

for s in samples:
    text = s.get("text", "") if isinstance(s, dict) else str(s)
    src = s.get("source", "unknown") if isinstance(s, dict) else "unknown"
    total_len += len(text)
    source_counts[src[:60]] = source_counts.get(src[:60], 0) + 1

    has_chinese = any('\u4e00' <= c <= '\u9fff' for c in text)
    if has_chinese:
        chinese_count += 1

    text_lower = text.lower()
    has_medical = any(kw.lower() in text_lower for kw in medical_keywords[:20])
    if has_medical:
        medical_chunks += 1

    if "arxiv" in src.lower() or "1701." in text or "1702." in text:
        arxiv_count += 1

print(f"     平均chunk长度: {total_len/max(sample_n,1):.0f} 字符")
print(f"     含中文chunks: {chinese_count}/{sample_n} ({100*chinese_count/sample_n:.1f}%)")
print(f"     医学相关chunks: {medical_chunks}/{sample_n} ({100*medical_chunks/sample_n:.1f}%)")
print(f"     arXiv物理/数学: {arxiv_count}/{sample_n} ({100*arxiv_count/sample_n:.1f}%)")

# Top来源
print("     Top-5来源:")
for src, cnt in sorted(source_counts.items(), key=lambda x: -x[1])[:5]:
    print(f"       [{cnt:4d}] {src}")

# 展示随机医学chunk
print("\n     【随机医学chunk示例】:")
med_samples = [s for s in samples if (isinstance(s, dict) and s.get("text","") and any('\u4e00' <= c <= '\u9fff' for c in s.get("text","")[:100]))]
if med_samples:
    med_s = random.choice(med_samples)
    text = med_s.get("text", str(med_s))
    print(f"     来源: {med_s.get('source','unknown')[:80] if isinstance(med_s,dict) else 'unknown'}")
    print(f"     内容: {text[:300]}...")

# ===== 3. LM Studio Embedding API测试 =====
print("\n[3/6] LM Studio Embedding API连接测试...")
try:
    from openai import OpenAI
    client = OpenAI(base_url=LM_STUDIO_URL, api_key=LM_STUDIO_KEY, timeout=30)
    models = client.models.list()
    embedding_models = [m.id for m in models if "embed" in m.id.lower()]
    print(f"  ✅ LM Studio连接成功")
    print(f"     Embedding模型: {embedding_models}")

    t0 = time.time()
    resp = client.embeddings.create(
        model="text-embedding-qwen3-embedding-4b",
        input=["肺炎的影像学表现"],
        encoding_format="float"
    )
    t_emb = time.time() - t0
    emb = resp.data[0].embedding
    print(f"  ✅ Embedding推理成功 ({t_emb:.2f}s)")
    print(f"     向量维度: {len(emb)} (期望2560)")
    if len(emb) != 2560:
        print(f"  ⚠️ 维度不匹配! 索引维度={index.d}, Embedding维度={len(emb)}")
except Exception as e:
    print(f"  ❌ LM Studio API错误: {e}")
    client = None

# ===== 4. 实际检索测试 =====
print("\n[4/6] 实际检索测试 (医学查询)...")
test_queries = [
    "肺炎的影像学诊断标准",
    "气胸的X线表现和治疗方法",
    "肺结节的Fleischner指南随访建议",
    "胸腔积液的鉴别诊断",
    "间质性肺病的CT表现"
]

if client:
    for query in test_queries:
        t0 = time.time()
        resp = client.embeddings.create(
            model="text-embedding-qwen3-embedding-4b",
            input=[query],
            encoding_format="float"
        )
        q_emb = resp.data[0].embedding
        import numpy as np
        q_vec = np.array([q_emb], dtype=np.float32)
        faiss.normalize_L2(q_vec)

        k = 5
        distances, indices = index.search(q_vec, k)
        t_search = time.time() - t0
        print(f"\n  查询: '{query}' ({t_search:.2f}s)")
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx < len(chunks):
                c = chunks[idx]
                text = c.get("text", str(c)) if isinstance(c, dict) else str(c)
                src = c.get("source", "unknown") if isinstance(c, dict) else "unknown"
                has_cn = any('\u4e00' <= c_ for c_ in text[:50])
                print(f"    [{rank+1}] dist={dist:.4f} | 中文={'Y' if has_cn else 'N'} | {src[:50]}")
                print(f"         {text[:120]}...")
else:
    print("  ⚠️ 跳过(LM Studio不可用)")

# ===== 5. 检索质量评估 =====
print("\n[5/6] 检索质量评估...")
if client:
    relevance_scores = []
    for query in test_queries[:3]:
        resp = client.embeddings.create(
            model="text-embedding-qwen3-embedding-4b",
            input=[query],
            encoding_format="float"
        )
        q_vec = np.array([resp.data[0].embedding], dtype=np.float32)
        faiss.normalize_L2(q_vec)
        distances, indices = index.search(q_vec, 10)

        medical_in_top5 = 0
        chinese_in_top5 = 0
        for i, idx in enumerate(indices[0][:5]):
            c = chunks[idx]
            text = c.get("text", str(c)) if isinstance(c, dict) else str(c)
            text_lower = text.lower()
            if any(kw.lower() in text_lower for kw in medical_keywords[:15]):
                medical_in_top5 += 1
            if any('\u4e00' <= cc <= '\u9fff' for cc in text[:100]):
                chinese_in_top5 += 1

        print(f"  '{query}': Top-5中医学chunks={medical_in_top5}/5, 中文chunks={chinese_in_top5}/5")

        # Reranker测试 (如果可用)
        try:
            candidates = [chunks[idx].get("text", str(chunks[idx]))[:500] for idx in indices[0][:5] if idx < len(chunks)]
            rerank_resp = client.post(
                "/rerank",
                json={
                    "model": "qwen3-reranker-8b",
                    "query": query,
                    "documents": candidates,
                    "top_n": 5
                }
            )
            if rerank_resp.status_code == 200:
                print(f"    ✅ Reranker可用, top_n=5")
        except Exception:
            print(f"    ⚠️ Reranker不可用(跳过)")

# ===== 6. 内容质量综合评分 =====
print("\n[6/6] 内容质量综合评分...")
print(f"  📊 KB概览:")
print(f"     chunks总数: {len(chunks):,}")
print(f"     医学chunks(估): {int(medical_chunks/sample_n*len(chunks)):,}")
print(f"     中文chunks(估): {int(chinese_count/sample_n*len(chunks)):,}")
print(f"     arXiv物理chunks: {int(arxiv_count/sample_n*len(chunks)):,}")

quality_score = 0
if chinese_count/sample_n > 0.3:
    quality_score += 25
    print(f"  ✅ 中文占比 {100*chinese_count/sample_n:.1f}% (>30%)")
else:
    print(f"  ⚠️ 中文占比 {100*chinese_count/sample_n:.1f}% (<30%, 偏低)")

if medical_chunks/sample_n > 0.15:
    quality_score += 25
    print(f"  ✅ 医学相关占比 {100*medical_chunks/sample_n:.1f}% (>15%)")
elif medical_chunks/sample_n > 0.05:
    quality_score += 15
    print(f"  ⚠️ 医学相关占比 {100*medical_chunks/sample_n:.1f}% (5-15%, 偏少)")
else:
    print(f"  ❌ 医学相关占比 {100*medical_chunks/sample_n:.1f}% (<5%, 严重不足)")
    quality_score += 0

if client:
    quality_score += 25
    print(f"  ✅ LM Studio Embedding API可用")
else:
    print(f"  ❌ LM Studio Embedding API不可用")

if index.ntotal == len(chunks):
    quality_score += 25
    print(f"  ✅ 向量数({index.ntotal:,}) = chunks数({len(chunks):,})")
else:
    print(f"  ⚠️ 向量数({index.ntotal:,}) != chunks数({len(chunks):,})")

print(f"\n  📊 综合质量评分: {quality_score}/100")
if quality_score >= 75:
    print(f"  ✅ 知识库质量良好，可用于生产环境")
elif quality_score >= 50:
    print(f"  ⚠️ 知识库质量一般，建议补充更多医学文献")
else:
    print(f"  ❌ 知识库质量不足，需重建")

print("\n" + "=" * 70)
print("测试完成!")
print("=" * 70)