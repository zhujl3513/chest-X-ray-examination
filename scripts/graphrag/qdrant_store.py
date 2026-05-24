"""
向量化模块: GPU批量Embedding + Qdrant本地存储 (GPU1流式版)
每批1000条chunk, 使用GPU1, 流式读取JSONL避免内存爆炸
"""
import json, os, sys, hashlib, time, gc
from pathlib import Path
from typing import List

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
EMBED_BATCH_SIZE = 16
UPLOAD_BATCH_SIZE = 200
STREAM_CHUNK_COUNT = 1000
GPU_DEVICE = "cuda:0"


def count_lines(file_path: Path) -> int:
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def load_chunks_stream(file_path: Path, chunk_count: int):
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
    print("[Embedding] 加载模型: {} -> {}".format(EMBEDDING_MODEL_PATH, device))
    model = SentenceTransformer(str(EMBEDDING_MODEL_PATH), device=device)
    model.eval()
    return model


def batch_encode(model: SentenceTransformer, texts: List[str],
                 batch_size: int = EMBED_BATCH_SIZE) -> np.ndarray:
    all_embs = []
    for i in range(0, len(texts), batch_size):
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
        print("[Qdrant] 创建集合: {}".format(COLLECTION_NAME))
    else:
        info = client.get_collection(COLLECTION_NAME)
        count = info.points_count if hasattr(info, 'points_count') else 0
        print("[Qdrant] 集合已存在, 现有向量: {}".format(count))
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
        print("[错误] chunk文件不存在: {}".format(CHUNKS_FILE))
        return

    total_lines = count_lines(CHUNKS_FILE)
    print("[流式加载] {} 条chunk, 每批 {} 条, 预计 {} 批".format(
        total_lines, STREAM_CHUNK_COUNT,
        (total_lines + STREAM_CHUNK_COUNT - 1) // STREAM_CHUNK_COUNT
    ))

    model = build_embedder()
    client = init_qdrant()

    existing = client.get_collection(COLLECTION_NAME).points_count
    SKIP_BATCHES = existing // STREAM_CHUNK_COUNT
    global_offset = SKIP_BATCHES * STREAM_CHUNK_COUNT
    total_ingested = existing

    if SKIP_BATCHES > 0:
        print("[断点续传] 跳过前 {} 批(已入库 {} 条)".format(SKIP_BATCHES, existing))

    t0 = time.time()

    for batch_idx, chunk_batch in enumerate(
        load_chunks_stream(CHUNKS_FILE, STREAM_CHUNK_COUNT)
    ):
        actual_idx = batch_idx + 1
        if actual_idx <= SKIP_BATCHES:
            continue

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

        elapsed = time.time() - t0
        rate = total_ingested / max(elapsed, 1)
        eta_sec = (total_lines - total_ingested) / max(rate, 0.001)
        print(
            "[批次 {}/{}] +{}条 | 编码{:.1f}s | 总{}/{} | {:.1f}条/s | 剩余{:.1f}m".format(
                actual_idx,
                (total_lines + STREAM_CHUNK_COUNT - 1) // STREAM_CHUNK_COUNT,
                ingested, encode_time,
                total_ingested, total_lines,
                rate,
                eta_sec / 60
            )
        )

    info = client.get_collection(COLLECTION_NAME)
    elapsed_total = (time.time() - t0) / 60
    print(
        "[完成] {} 向量={} 耗时={:.1f}m".format(
            COLLECTION_NAME, info.points_count, elapsed_total
        )
    )


if __name__ == "__main__":
    run_embedding_pipeline()