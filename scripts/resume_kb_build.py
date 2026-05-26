"""KB续训: 从chunks.pkl断点续传embedding → 构建FAISS索引.
支持中断恢复 — 每200个batch保存一次partial embeddings.
"""
import json, pickle, sys, os, time
from pathlib import Path
from datetime import datetime

import faiss
import numpy as np
import requests

KB_DIR = Path(r"E:\biyesheji\knowledge\medical_papers_kb_qwen3_8b_20260526_1739")
LM_STUDIO_URL = "http://localhost:1234/v1/embeddings"
LM_STUDIO_API_KEY = "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY"
EMBEDDING_MODEL = "text-embedding-qwen3-embedding-8b"
EMBEDDING_DIM = 4096
BATCH_SIZE = 32
SAVE_EVERY = 200
FAISS_NLIST = 300
TOPK = 5

CKPT_DIR = KB_DIR / "_checkpoints"
CKPT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("KB续训: 从chunks.pkl恢复embedding")
print(f"目录: {KB_DIR}")
print(f"模型: {EMBEDDING_MODEL}")
print("=" * 60)

# 1. 加载chunks
print("\n[1/4] 加载chunks.pkl...")
with open(KB_DIR / "chunks.pkl", "rb") as f:
    chunks = pickle.load(f)
texts = [c["text"] for c in chunks]
total = len(texts)
print(f"  已加载 {total:,} chunks")

# 2. 检查是否有partial embeddings
partial_files = sorted(CKPT_DIR.glob("embeddings_partial_*.npy"))
completed = 0
all_embeddings = []
if partial_files:
    print(f"\n[2/4] 发现 {len(partial_files)} 个partial文件, 恢复...")
    for pf in partial_files:
        arr = np.load(pf)
        all_embeddings.append(arr)
        completed += arr.shape[0]
    print(f"  已恢复 {completed:,}/{total:,} 个向量 ({100*completed/total:.1f}%)")
else:
    print(f"\n[2/4] 无缓存的partial embedding, 从头开始")

# 3. 剩余embedding
remaining = total - completed
print(f"\n[3/4] 剩余 {remaining:,} 个文本需要embedding")
if remaining <= 0:
    print("  所有向量已就绪, 跳过embedding")
else:
    est = remaining / 3.0
    print(f"  预估耗时: {est/60:.0f}分钟 ({est/3600:.1f}小时)")

    batch_start = completed // BATCH_SIZE
    t0 = time.time()

    for i in range(completed, total, BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        batch_idx = i // BATCH_SIZE

        for retry in range(3):
            try:
                headers = {"Authorization": f"Bearer {LM_STUDIO_API_KEY}", "Content-Type": "application/json"}
                payload = {"model": EMBEDDING_MODEL, "input": batch}
                resp = requests.post(LM_STUDIO_URL, json=payload, headers=headers, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                embs = np.array(
                    [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])],
                    dtype="float32"
                )
                all_embeddings.append(embs)
                break
            except Exception as e:
                if retry == 2:
                    print(f"\n  FATAL batch {batch_idx}: {e}")
                    print(f"  已保存 {len(all_embeddings)} 个batch的partial数据")
                    raise
                print(f"  batch {batch_idx} retry {retry}: {e}")
                time.sleep(5)

        if (batch_idx + 1) % SAVE_EVERY == 0:
            saved = sum(a.shape[0] for a in all_embeddings)
            all_arr = np.vstack(all_embeddings)
            ckpt_path = CKPT_DIR / f"embeddings_partial_{saved:06d}.npy"
            np.save(ckpt_path, all_arr)
            print(f"  [checkpoint] 保存 {saved:,}/{total:,} 向量到 {ckpt_path.name}")

            elapsed = time.time() - t0
            rate = (saved - completed) / elapsed if elapsed > 0 else 0
            remaining_time = (total - saved) / rate if rate > 0 else 0
            print(f"  进度: {saved}/{total} ({100*saved/total:.1f}%), {rate:.1f}条/s, 预计剩余 {remaining_time/60:.0f}分钟")

    embeddings = np.vstack(all_embeddings).astype("float32")
    elapsed = time.time() - t0
    print(f"\n  Embedding完成: {embeddings.shape[0]:,}条, {elapsed:.0f}s, {embeddings.shape[0]/elapsed:.1f}条/s")

# 4. 构建FAISS索引
print(f"\n[4/4] 构建FAISS IVFPQ索引...")
embeddings = np.vstack(all_embeddings).astype("float32")
assert embeddings.shape[0] == total, f"向量数不匹配: {embeddings.shape[0]} vs {total}"
assert embeddings.shape[1] == EMBEDDING_DIM, f"维度不匹配: {embeddings.shape[1]} vs {EMBEDDING_DIM}"

faiss.normalize_L2(embeddings)

n_train = min(total, 40000)
quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
index = faiss.IndexIVFPQ(quantizer, EMBEDDING_DIM, FAISS_NLIST, 64, 8)
index.train(embeddings[:n_train])
index.add(embeddings)

index_path = KB_DIR / "index.faiss"
faiss.write_index(index, str(index_path))
print(f"  向量数: {index.ntotal:,}, 索引大小: {os.path.getsize(index_path)/1e6:.1f}MB")

# manifest
cn_chunks = sum(1 for c in chunks if any('\u4e00' <= ch <= '\u9fff' for ch in c["text"]))
manifest = {
    "created": datetime.now().isoformat(),
    "embedding_model": EMBEDDING_MODEL,
    "embedding_dim": EMBEDDING_DIM,
    "total_chunks": total,
    "total_pdfs": len(set(c["source"] for c in chunks)),
    "source_dir": "E:\\biyesheji\\论文pdf",
    "top_k": TOPK,
    "chinese_chunks": cn_chunks,
    "nlist": FAISS_NLIST,
    "resumed": completed > 0,
}
with open(KB_DIR / "manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

# 清理checkpoints
for pf in CKPT_DIR.glob("embeddings_partial_*.npy"):
    pf.unlink()
for pf in CKPT_DIR.glob("texts_partial_*.pkl"):
    pf.unlink()
print(f"  Checkpoint缓存已清理")

print("\n" + "=" * 60)
print(f"KB构建完成! {index_path}")
print(f"  chunks: {total:,}, 维度: {EMBEDDING_DIM}")
print("=" * 60)
