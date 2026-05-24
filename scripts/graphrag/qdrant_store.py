"""
向量化模块: GPU批量Embedding + Qdrant本地存储 (流式加载版)
调用Qwen3-Embedding-4B, 流式读取JSONL避免内存爆炸, 分批写入Qdrant
"""
import json, os, sys, hashlib, time, gc
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from tqdm import tqdm

EMBEDDING_MODEL_PATH = Path(r"E:\Qwen3-Embedding-4B")
CHUNKS_FILE = Path(r"E:\biyesheji\knowledge\graphrag_chunks\all_chunks.jsonl")
QDRANT_PATH = Path(r"E:\biyesheji\knowledge\qdrant_store")
COLLECTION_NAME = "medical_docs"
VECTOR_SIZE = 2560
EMBED_BATCH_SIZE = 32
UPLOAD_BATCH_SIZE = 200
STREAM_CHUNK_COUNT = 2000  # 每次从JSONL加载2000条, 向量化后立即写入Qdrant
GPU_DEVICE = "cuda:0"


def count_lines(file_path: Path) -> int:
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def load_chunks_stream(file_path: Path, chunk_count: int):
    """流式加载指定数量的chunk"""
    batch = []
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                batch.append(json.loads(line))
                count += 1
                if count >= chunk_count:
                    yield batch
                    batch = []
                    count = 0
    if batch:
        yield batch


def build_embedder(device: str = GPU_DEVICE) -> SentenceTransformer:
    print(f"[Embedding] 加载模型: {EMBEDDING_MODEL_PATH} -> {device}")
    model = SentenceTransformer(str(EMBEDDING_MODEL_PATH), device=device)
    model.eval()
    return model


def batch_encode(model: SentenceTransformer, texts: List[str],
                 batch_size: int = EMBED_BATCH_SIZE) -> np.ndarray:
    all_embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="GPU编码", leave=False):
        batch = texts[i:i + batch_size]
        with torch.no_grad():
            embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        all_embs.append(embs)
    return np.vstack(all_embs).astype("float32")


def init_qdrant() -> QdrantClient:
    os.makedirs(QDRANT_PATH, exist_ok=True)
    client = QdrantClient(path=str(QDRANT_PATH))
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=qmodels.VectorParams(
                size=VECTOR_SIZE, distance=qmodels.Distance.COSINE
            ),
            optimizers_config=qmodels.OptimizersConfigDiff(memmap_threshold=20000),
        )
        print(f"[Qdrant] 创建集合: {COLLECTION_NAME}")
    else:
        print(f"[Qdrant] 集合已存在: {COLLECTION_NAME}")
    return client


def build_payload(chunk: dict, idx: int) -> dict:
    return {
        "text": chunk["text"],
        "source_file": chunk["source_file"],
        "source_dir": chunk["source_dir"],
        "page_num": int(chunk.get("page_num", 0)),
        "total_pages": int(chunk.get("total_pages", 0)),
        "title_path": chunk.get("title_path", ""),
    }


def ingest_batch(client: QdrantClient, chunks: List[dict],
                 embeddings: np.ndarray, offset: int):
    points = []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        global_idx = offset + i
        digest = hashlib.md5(
            "{}|{}".format(chunk.get("source_file", "?"), global_idx).encode()
        ).hexdigest()[:16]
        point_id = int(digest, 16)
        points.append(qmodels.PointStruct(
            id=point_id,
            vector=emb.tolist(),
            payload=build_payload(chunk, global_idx),
        ))

    for i in range(0, len(points), UPLOAD_BATCH_SIZE):
        batch = points[i:i + UPLOAD_BATCH_SIZE]
        client.upsert(collection_name=COLLECTION_NAME, points=batch, wait=True)
    return len(points)


def run_embedding_pipeline():
    if not CHUNKS_FILE.exists():
        print(f"[错误] chunk文件不存在: {CHUNKS_FILE}")
        return

    total_lines = count_lines(CHUNKS_FILE)
    print(f"[流式加载] {total_lines} 条chunk, 每批 {STREAM_CHUNK_COUNT} 条")

    model = build_embedder()
    client = init_qdrant()
    total_ingested = 0
    global_offset = 0
    t0 = time.time()

    for batch_idx, chunk_batch in enumerate(
        load_chunks_stream(CHUNKS_FILE, STREAM_CHUNK_COUNT)
    ):
        texts = [c["text"] for c in chunk_batch]
        t1 = time.time()
        embeddings = batch_encode(model, texts)
        encode_time = time.time() - t1

        ingested = ingest_batch(client, chunk_batch, embeddings, global_offset)
        total_ingested += ingested
        global_offset += len(chunk_batch)

        del texts, embeddings, chunk_batch
        gc.collect()
        torch.cuda.empty_cache()

        batch_time = time.time() - t1
        elapsed = time.time() - t0
        eta = (elapsed / max(total_ingested, 1)) * (total_lines - total_ingested)
        print(
            "[批次 {}] {}条 | 编码{:.1f}s | 总{}/{} | 耗时{:.1f}m | 预估剩余{:.1f}m".format(
                batch_idx + 1, ingested, encode_time,
                total_ingested, total_lines,
                elapsed / 60, eta / 60
            )
        )

    info = client.get_collection(COLLECTION_NAME)
    elapsed_total = (time.time() - t0) / 60
    print(
        "[完成] 集合={} 向量数={} 总耗时={:.1f}m 路径={}".format(
            COLLECTION_NAME, info.vectors_count, elapsed_total, QDRANT_PATH
        )
    )


if __name__ == "__main__":
    run_embedding_pipeline()