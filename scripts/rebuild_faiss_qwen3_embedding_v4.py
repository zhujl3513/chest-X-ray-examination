"""Rebuild FAISS index with Qwen3-Embedding-4B (2560-dim) from existing v3 KB chunks.

Reuses v3 text chunks/metadata — only re-embeds with new model.
"""

from __future__ import annotations

import argparse, os, pickle, sys, time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V3_KB = str(PROJECT_ROOT / "knowledge/unified_pneumonia_rag_v3_20260522")
DEFAULT_OUT = str(PROJECT_ROOT / "knowledge" / f"unified_pneumonia_rag_v4_{datetime.now():%Y%m%d_%H%M}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source-kb", default=DEFAULT_V3_KB, help="v3 KB directory")
    p.add_argument("--out-dir", default=DEFAULT_OUT, help="Output directory for v4 KB")
    p.add_argument("--embed-model", default=r"E:\Qwen3-Embedding-4B")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    source = Path(args.source_kb)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"REBUILD FAISS: {source.name} -> {out_dir.name}")
    print(f"Embed model: {args.embed_model}")
    print(f"Device: {args.device}")
    print("=" * 60)

    index_pkl = source / "index.pkl"
    if not index_pkl.exists():
        print(f"ERROR: {index_pkl} not found!")
        sys.exit(1)

    print(f"\nLoading chunks from {index_pkl}...")
    with open(index_pkl, "rb") as f:
        data = pickle.load(f)

    chunks = data.get("chunks", [])
    texts = data.get("texts", [])
    docs = data.get("docs", [])

    if not chunks and texts:
        chunks = texts
    if not chunks and data.get("docs"):
        chunks = [d.get("text", "") for d in data["docs"]]

    total = len(chunks)
    print(f"  Total chunks: {total:,}")

    print(f"\nLoading Qwen3-Embedding-4B...")
    t0 = time.time()
    model = SentenceTransformer(
        args.embed_model,
        trust_remote_code=True,
        device=args.device,
    )
    print(f"  Loaded in {time.time()-t0:.0f}s")
    emb_dim = model.get_sentence_embedding_dimension()
    print(f"  Embed dim: {emb_dim}")

    print(f"\nEncoding {total:,} chunks (batch={args.batch_size})...")
    t1 = time.time()
    embeddings = model.encode(
        chunks,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    encode_time = time.time() - t1
    print(f"  Done in {encode_time:.0f}s ({total/encode_time:.0f} chunks/s)")
    print(f"  Embeddings shape: {embeddings.shape}")

    print(f"\nBuilding FAISS index (dim={emb_dim}, IP)...")
    index = faiss.IndexFlatIP(emb_dim)
    index.add(embeddings.astype(np.float32))

    print(f"\nSaving to {out_dir}...")
    faiss.write_index(index, str(out_dir / "index.faiss"))
    with open(out_dir / "index.pkl", "wb") as f:
        pickle.dump({"docs": docs, "texts": chunks, "embed_dim": emb_dim, "embed_model": args.embed_model}, f)

    size_faiss = (out_dir / "index.faiss").stat().st_size / 1024**2
    size_pkl = (out_dir / "index.pkl").stat().st_size / 1024**2
    print(f"  index.faiss: {size_faiss:.1f}MB")
    print(f"  index.pkl: {size_pkl:.1f}MB")
    print(f"\n✓ KB v4 ready: {out_dir}")
    print(f"  Chunks: {total:,} | Dim: {emb_dim} | Model: Qwen3-Embedding-4B")


if __name__ == "__main__":
    main()