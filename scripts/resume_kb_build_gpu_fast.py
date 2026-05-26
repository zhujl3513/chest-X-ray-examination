"""KB续训: GPU本地加载Qwen3-Embedding-8B (fp16) 高速并行.

比LM Studio HTTP API快50-100x:
  - API: ~3条/s → 126K条需12小时
  - GPU本地: ~200+条/s → 126K条需10分钟

中断恢复: 每500 batch保存partial checkpoint
"""
import json, pickle, sys, os, time
from pathlib import Path
from datetime import datetime
import faiss, numpy as np, torch, gc

KB_DIR = Path(r"E:\biyesheji\knowledge\medical_papers_kb_qwen3_8b_20260526_1739")
CKPT_DIR = KB_DIR / "_checkpoints"
CKPT_DIR.mkdir(exist_ok=True)

EMBEDDING_DIM = 4096
BATCH_SIZE = 256
SAVE_EVERY = 100
FAISS_NLIST = 300
GPU_ID = 0

MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
MODEL_CACHE = Path(r"E:\models\Qwen3-Embedding-8B")

print("=" * 60)
print("KB续训 GPU加速版")
print(f"模型: {MODEL_NAME}")
print(f"设备: cuda:{GPU_ID}, batch={BATCH_SIZE}")
print("=" * 60)

# 1. 下载模型
print("\n[1/5] 加载embedding模型...")
if not MODEL_CACHE.exists():
    print(f"  下载到 {MODEL_CACHE}...")
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_NAME, local_dir=str(MODEL_CACHE), local_dir_use_symlinks=False)

from sentence_transformers import SentenceTransformer
t0 = time.time()
model = SentenceTransformer(str(MODEL_CACHE), device=f"cuda:{GPU_ID}")
model.half()
print(f"  模型加载完成 ({time.time()-t0:.1f}s), dtype={next(model.parameters()).dtype}")

# 2. 加载chunks
print("\n[2/5] 加载chunks.pkl...")
with open(KB_DIR / "chunks.pkl", "rb") as f:
    chunks = pickle.load(f)
texts = [c["text"] for c in chunks]
total = len(texts)
print(f"  {total:,} chunks")

# 3. 检查partial
partial_files = sorted(CKPT_DIR.glob("embeddings_partial_*.npy"))
completed = 0
all_embeddings = []
if partial_files:
    print(f"\n[3/5] 发现 {len(partial_files)} 个partial, 恢复...")
    for pf in partial_files:
        all_embeddings.append(np.load(pf))
        completed += all_embeddings[-1].shape[0]
    print(f"  已恢复 {completed:,}/{total:,}")
else:
    print(f"\n[3/5] 无断点, 从头开始")

# 4. Embedding
remaining = total - completed
print(f"\n[4/5] Embedding {remaining:,} chunks...")
if remaining <= 0:
    print("  已全部完成")
else:
    t0 = time.time()
    for i in range(completed, total, BATCH_SIZE):
        batch_texts = texts[i:i+BATCH_SIZE]
        batch_embs = model.encode(
            batch_texts, batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        all_embeddings.append(batch_embs)

        batch_idx = i // BATCH_SIZE
        if (batch_idx + 1) % SAVE_EVERY == 0:
            saved = sum(a.shape[0] for a in all_embeddings)
            all_arr = np.vstack(all_embeddings)
            ckpt_path = CKPT_DIR / f"embeddings_partial_{saved:06d}.npy"
            np.save(ckpt_path, all_arr)
            elapsed = time.time() - t0
            rate = (saved - completed) / max(elapsed, 0.01)
            eta = (total - saved) / max(rate, 0.01)
            print(f"  {saved:,}/{total:,} ({100*saved/total:.1f}%), {rate:.0f}条/s, 预计剩余 {eta/60:.0f}分钟")

del model
gc.collect()
torch.cuda.empty_cache()

embeddings = np.vstack(all_embeddings).astype(np.float32)
assert embeddings.shape == (total, EMBEDDING_DIM), f"Shape: {embeddings.shape}"

# 5. FAISS
print(f"\n[5/5] 构建IVFPQ索引 (nlist={FAISS_NLIST})...")
t0 = time.time()
n_train = min(total, 50000)
quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
index = faiss.IndexIVFPQ(quantizer, EMBEDDING_DIM, FAISS_NLIST, 64, 8)
index.train(embeddings[:n_train])
index.add(embeddings)
idx_path = KB_DIR / "index.faiss"
faiss.write_index(index, str(idx_path))
print(f"  向量数: {index.ntotal:,}, 大小: {os.path.getsize(idx_path)/1e6:.1f}MB, 耗时: {time.time()-t0:.1f}s")

# manifest
cn = sum(1 for c in chunks if any('\u4e00' <= ch <= '\u9fff' for ch in c["text"]))
manifest = {
    "created": datetime.now().isoformat(),
    "embedding_model": str(MODEL_NAME),
    "embedding_dim": EMBEDDING_DIM,
    "total_chunks": total,
    "total_pdfs": len(set(c["source"] for c in chunks)),
    "nlist": FAISS_NLIST,
    "chinese_chunks": cn,
    "resumed": completed > 0,
}
with open(KB_DIR / "manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

for pf in CKPT_DIR.glob("embeddings_partial_*.npy"):
    pf.unlink()
for pf in CKPT_DIR.glob("texts_partial_*.pkl"):
    pf.unlink()

print(f"\nKB构建完成! {idx_path}")
print(f"  chunks: {total:,}, 维度: {EMBEDDING_DIM}")
print("=" * 60)
