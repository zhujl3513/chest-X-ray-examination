#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""知识库续建 v17b_resume2 — memmap版, 避免内存溢出

改进:
1. numpy memmap存储嵌入, 不占RAM
2. float16存储(减半内存), FAISS时转float32
3. 每batch后flush, 确保不丢数据
4. GPU1优先, batch=48 (更安全)
"""

from __future__ import annotations

import gc, json, os, pickle, sys, time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import numpy as np

_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
print(f"[KB v17b_resume2] GPU数={_NUM_GPUS}, 主GPU=GPU{_MAIN_GPU}")
torch.cuda.set_device(_MAIN_GPU)

EMBEDDING_MODEL_PATH = r"E:\Qwen3-Embedding-4B"
OUT_DIR = _PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"
CHECKPOINT_DIR = OUT_DIR / "_checkpoints"
EMBED_BATCH_SIZE = 48
EMBEDDING_DTYPE = np.float16
FAISS_DTYPE = np.float32


def main():
    chunks_temp = OUT_DIR / "chunks_list_temp.pkl"
    if not chunks_temp.exists():
        print("[错误] chunks_list_temp.pkl 不存在!")
        return

    with open(chunks_temp, "rb") as f:
        all_chunks = pickle.load(f)
    n = len(all_chunks)
    print(f"加载chunks: {n}条")

    ckpts = sorted(CHECKPOINT_DIR.glob("embeddings_partial_*.npy"),
                   key=lambda p: int(p.stem.split("_")[-1]))
    n_done = 0
    if ckpts:
        n_done = int(ckpts[-1].stem.split("_")[-1])
        print(f"检查点: {n_done}条已嵌入 (将转换格式)")
    else:
        print("无检查点, 从头嵌入")

    texts_only = [c["text"] for c in all_chunks]

    # 使用memmap存储嵌入 (float16, 在磁盘上)
    mmap_path = CHECKPOINT_DIR / "embeddings_mmap.npy"
    emb_shape = (n, 2560)
    print(f"创建memmap: {mmap_path} ({emb_shape[0]}×{emb_shape[1]}, float16, {n*2560*2/1024**2:.0f}MB)")

    embeddings = np.memmap(mmap_path, dtype=EMBEDDING_DTYPE, mode='w+', shape=emb_shape)

    # 从已有检查点加载并转换
    if n_done > 0 and n_done <= n:
        prev_emb = np.load(ckpts[-1])
        if prev_emb.dtype == np.float32:
            prev_emb = prev_emb.astype(EMBEDDING_DTYPE)
        embeddings[:n_done] = prev_emb[:n_done]
        del prev_emb
        gc.collect()
        print(f"已恢复{n_done}条到memmap")

    # 加载embedding模型
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL_PATH, device=f"cuda:{_MAIN_GPU}", trust_remote_code=True)
    dim = model.get_sentence_embedding_dimension() if hasattr(model, 'get_sentence_embedding_dimension') else 2560
    assert dim == 2560, f"维度不匹配: {dim}"
    print(f"模型加载完成, 维度={dim}")

    torch.cuda.empty_cache()
    gc.collect()

    t0 = time.time()
    last_flush = 0
    for i in range(n_done, n, EMBED_BATCH_SIZE):
        batch = texts_only[i:i + EMBED_BATCH_SIZE]
        embs_fp32 = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        embs_fp16 = embs_fp32.astype(EMBEDDING_DTYPE)
        embeddings[i:i + len(batch)] = embs_fp16

        # 定期flush和打印进度
        if i > 0 and i % (EMBED_BATCH_SIZE * 20) == 0:
            embeddings.flush()
            elapsed = time.time() - t0
            done_this = i - n_done
            remaining = n - i
            eta = elapsed / max(done_this, 1) * remaining
            print(f"  嵌入: {i}/{n} ({i/n*100:.0f}%), 本轮已用{elapsed:.0f}s, ETA{eta:.0f}s")
            last_flush = i

    # 最终flush
    if last_flush < n:
        embeddings.flush()
    total_t = time.time() - t0
    print(f"嵌入完成: {total_t:.0f}s")

    del model, texts_only
    torch.cuda.empty_cache()
    gc.collect()

    # 转float32给FAISS
    print(f"转换为float32...")
    embeddings_fp32 = np.array(embeddings, dtype=FAISS_DTYPE)
    del embeddings
    gc.collect()

    # FAISS索引
    import faiss
    nlist = min(max(int(np.sqrt(n) // 2), 16), 16384)
    if n < 1000:
        index = faiss.IndexFlatIP(dim)
    else:
        m_val = min(dim // 8, 64)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m_val, 8)
        print(f"训练IVF{nlist}/PQ{m_val}x8...")
        index.train(embeddings_fp32)
        index.nprobe = 64
    index.add(embeddings_fp32)

    faiss.write_index(index, str(OUT_DIR / "index.faiss"))
    print(f"FAISS索引保存: {os.path.getsize(OUT_DIR/'index.faiss')/1024**2:.0f}MB")

    manifest = {
        "version": "v17b_resume2",
        "embedding_model": "Qwen3-Embedding-4B",
        "embedding_dim": dim, "num_chunks": n, "nlist": nlist,
        "pq_m": m_val if n >= 1000 else 0,
    }
    json.dump(manifest, (OUT_DIR / "manifest.json").open('w', encoding='utf-8'), ensure_ascii=False, indent=2)

    chunks_data = [{"text": c["text"], "source": c["source"]} for c in all_chunks]
    with open(OUT_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"chunks保存: {os.path.getsize(OUT_DIR/'chunks.pkl')/1024**2:.0f}MB")

    del embeddings_fp32, chunks_data
    gc.collect()
    print(f"\n知识库续建完成! {n}chunks, {dim}维")


if __name__ == "__main__":
    main()