"""
向量化模块: GPU批量Embedding + Qdrant本地存储
调用Qwen3-Embedding-4B, 批量编码后写入Qdrant (本地模式, 无需server)
"""
import json, os, sys, hashlib, time
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from tqdm import tqdm

# ── 配置 ────────────────────────────────────────────
EMBEDDING_MODEL_PATH = Path(r"E:\Qwen3-Embedding-4B")
CHUNKS_FILE = Path(r"E:\biyesheji\knowledge\graphrag_chunks\all_chunks.jsonl")
QDRANT_PATH = Path(r"E:\biyesheji\knowledge\qdrant_store")
COLLECTION_NAME = "medical_docs"
VECTOR_SIZE = 2560
BATCH_SIZE = 64
GPU_DEVICE = "cuda:0"


def load_chunks(file_path: Path) -> List[dict]:
    chunks = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    print(f"[加载chunks] {len(chunks)} 条记录")
    return chunks


def build_embedder(device: str = GPU_DEVICE) -> SentenceTransformer:
    print(f"[Embedding] 加载模型: {EMBEDDING_MODEL_PATH} → {device}")
    model = SentenceTransformer(str(EMBEDDING_MODEL_PATH), device=device)
    model.eval()
    return model


def batch_encode(model: SentenceTransformer, texts: List[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
    """GPU批量编码, 返回L2归一化向量"""
    all_embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="向量化"):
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
            vectors_config=qmodels.VectorParams(size=VECTOR_SIZE, distance=qmodels.Distance.COSINE),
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


def ingest_to_qdrant(client: QdrantClient, chunks: List[dict], embeddings: np.ndarray):
    points = []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        point_id = hashlib.md5(f"{chunk['source_file']}_{i}".encode()).hexdigest()[:16]
        point_id_int = int(point_id, 16)
        points.append(qmodels.PointStruct(
            id=point_id_int,
            vector=emb.tolist(),
            payload=build_payload(chunk, i),
        ))

    for i in tqdm(range(0, len(points), BATCH_SIZE), desc="Qdrant写入"):
        batch = points[i:i + BATCH_SIZE]
        client.upsert(collection_name=COLLECTION_NAME, points=batch, wait=True)

    print(f"[Qdrant] 写入完成: {len(points)} 个向量")


def run_embedding_pipeline():
    chunks = load_chunks(CHUNKS_FILE)
    if not chunks:
        print("[错误] 没有chunk数据, 请先运行 pdf_parser.py")
        return

    model = build_embedder()
    texts = [c["text"] for c in chunks]
    embeddings = batch_encode(model, texts)
    print(f"[向量化完成] shape={embeddings.shape}")

    client = init_qdrant()
    ingest_to_qdrant(client, chunks, embeddings)

    info = client.get_collection(COLLECTION_NAME)
    print(f"[完成] 集合={COLLECTION_NAME}, 向量数={info.vectors_count}, 路径={QDRANT_PATH}")


if __name__ == "__main__":
    run_embedding_pipeline()