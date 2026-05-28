"""KB续训: LM Studio本地GGUF模型 + 多线程并发加速.

用你的 Qwen3-Embedding-8B-Q5_K_M.gguf (LM Studio已加载),
通过HTTP API + 16线程并发, 速度提升10-20x.

中断恢复: 每50轮保存checkpoint.
"""
import json, pickle, sys, os, time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, faiss, requests

KB_DIR = Path(r"E:\biyesheji\knowledge\medical_papers_kb_qwen3_8b_20260526_1739")
CKPT_DIR = KB_DIR / "_checkpoints"
CKPT_DIR.mkdir(exist_ok=True)

LM_URL = "http://localhost:1234/v1/embeddings"
LM_KEY = "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY"
MODEL = "text-embedding-qwen3-embedding-8b"
EMBEDDING_DIM = 4096

BATCH_SIZE = 64
NUM_WORKERS = 16
SAVE_EVERY = 50
FAISS_NLIST = 300
TOPK = 5

print("=" * 60)
print("KB续训 GGUF本地模型 + 多线程并发加速")
print(f"模型: {MODEL} (E:\\lmstudio\\Qwen\\Qwen3-Embedding-8B-GGUF)")
print(f"并发: {NUM_WORKERS} workers, batch={BATCH_SIZE}")
print("=" * 60)

# 1. 加载chunks
print("\n[1/4] 加载chunks.pkl...")
with open(KB_DIR / "chunks.pkl", "rb") as f:
    chunks = pickle.load(f)
texts = [c["text"] for c in chunks]
total = len(texts)
print(f"  {total:,} chunks")

# 2. 断点恢复
partial_files = sorted(CKPT_DIR.glob("embeddings_partial_*.npy"))
completed = 0
all_embeddings = []
if partial_files:
    print(f"\n[2/4] 发现 {len(partial_files)} 个partial, 恢复...")
    for pf in partial_files:
        all_embeddings.append(np.load(pf))
        completed += all_embeddings[-1].shape[0]
    print(f"  已恢复 {completed:,}/{total:,}")
else:
    print(f"\n[2/4] 无断点, 从头开始")

# 3. 预处理: 把剩余文本切成batch
batches = []
batch_texts = []
for i in range(completed, total):
    batch_texts.append(texts[i])
    if len(batch_texts) == BATCH_SIZE or i == total - 1:
        batches.append((i // BATCH_SIZE, batch_texts))
        batch_texts = []

remaining = total - completed
print(f"\n[3/4] Embedding: {len(batches)} 个batch ({remaining:,} texts)")
print(f"  预估: ~{remaining/200/60:.0f}分钟 ({NUM_WORKERS}线程并发)")

def embed_one_batch(batch_id, texts_batch):
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {LM_KEY}", "Content-Type": "application/json"})
    for retry in range(3):
        try:
            resp = s.post(LM_URL, json={"model": MODEL, "input": texts_batch}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            embs = np.array(
                [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])],
                dtype="float32",
            )
            s.close()
            return batch_id, embs
        except Exception as e:
            if retry == 2:
                print(f"  batch {batch_id} 最终失败: {e}")
                s.close()
                raise
            time.sleep(2 * (retry + 1))
    s.close()
    return batch_id, None

t0 = time.time()
results = {}
futures = []

with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
    for batch_idx, batch_data in batches:
        fut = executor.submit(embed_one_batch, batch_idx, batch_data)
        futures.append(fut)

    checkpoint_count = 0
    done_count = 0
    for fut in as_completed(futures):
        batch_idx, embs = fut.result()
        if embs is not None:
            results[batch_idx] = embs
        done_count += 1

        if done_count % SAVE_EVERY == 0 or done_count == len(batches):
            all_arrs = list(all_embeddings)
            for idx in sorted(results.keys()):
                all_arrs.append(results[idx])
            all_arr = np.vstack(all_arrs)
            saved = all_arr.shape[0]

            ckpt_path = CKPT_DIR / f"embeddings_partial_{saved:06d}.npy"
            np.save(ckpt_path, all_arr)

            elapsed = time.time() - t0
            rate = (saved - completed) / max(elapsed, 0.1)
            eta = (total - saved) / max(rate, 0.1)
            print(f"  [{saved:,}/{total:,} {100*saved/total:.1f}%] "
                  f"rate={rate:.0f}条/s ETA={eta/60:.0f}min")

embeddings = np.vstack(list(all_embeddings) + [results[i] for i in sorted(results.keys())]).astype(np.float32)
assert embeddings.shape == (total, EMBEDDING_DIM), f"{embeddings.shape} vs ({total},{EMBEDDING_DIM})"

# 4. FAISS
print(f"\n[4/4] 构建IVFPQ索引...")
faiss.normalize_L2(embeddings)
t0 = time.time()
n_train = min(total, 40000)
quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
index = faiss.IndexIVFPQ(quantizer, EMBEDDING_DIM, FAISS_NLIST, 64, 8)
index.train(embeddings[:n_train])
index.add(embeddings)
idx_path = KB_DIR / "index.faiss"
faiss.write_index(index, str(idx_path))
print(f"  {index.ntotal:,}向量, {os.path.getsize(idx_path)/1e6:.1f}MB, {time.time()-t0:.0f}s")

cn = sum(1 for c in chunks if any('\u4e00' <= ch <= '\u9fff' for ch in c["text"]))
manifest = {
    "created": datetime.now().isoformat(),
    "embedding_model": str(MODEL),
    "embedding_dim": EMBEDDING_DIM,
    "total_chunks": total,
    "nlist": FAISS_NLIST,
    "chinese_chunks": cn,
}
with open(KB_DIR / "manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

for pf in CKPT_DIR.glob("*"):
    pf.unlink()

print(f"\nKB构建完成!")
print(f"  chunks: {total:,}, dim: {EMBEDDING_DIM}")
print(f"  index: {idx_path}")
print("=" * 60)
