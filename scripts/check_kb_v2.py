"""Check Qwen3-Embedding-4B_combined_v17 KB quality"""
import pickle, faiss, json
from pathlib import Path
from collections import Counter

kb_path = Path("E:/biyesheji/knowledge/Qwen3-Embedding-4B_combined_v17")
idx = faiss.read_index(str(kb_path / "index.faiss"))
chunks = pickle.load(open(str(kb_path / "chunks.pkl"), 'rb'))

print(f"维度: {idx.d}, 总数: {idx.ntotal}, Chunks: {len(chunks)}")

# Source distribution
sources = Counter()
cn_count = 0
en_count = 0
medical_kw = ["胸", "肺", "心", "病", "诊断", "影像", "X线", "CT", "临床", "呼吸", "感染", "结核",
              "pneumonia", "lung", "chest", "xray", "radiology", "diagnosis", "clinical", "disease",
              "tuberculosis", "pulmonary", "respiratory", "pleural", "thoracic", "肺炎", "结核",
              "胸腔", "结节", "实变", "渗出", "阴影"]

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
    print(f"  {cnt:6d} | {src[:100]}")
print(f"\n中文文档: {cn_count}, 英文文档: {en_count}")
print(f"中文占比: {cn_count/len(chunks)*100:.1f}%")

# Find medical chunks  
medical_found = 0
for i, c in enumerate(chunks):
    if isinstance(c, dict):
        txt = c.get("text", "")
        hits = sum(1 for kw in medical_kw if kw in txt)
        if hits >= 2:
            medical_found += 1
            if medical_found <= 5:
                print(f"\n[{medical_found}] idx={i} | {c.get('source','?')[:80]}")
                print(f"    {txt[:200]}...")

print(f"\n包含医学关键词(>=2)的chunks: {medical_found}")

# Sample random chunks
print(f"\n随机采样10个chunks:")
import random
for idx in random.sample(range(len(chunks)), min(10, len(chunks))):
    c = chunks[idx]
    if isinstance(c, dict):
        txt = c.get("text", "")[:150]
        src = c.get("source", "?")
        print(f"\n  #{idx} | {src[:80]}")
        print(f"  {txt}...")