"""Rebuild FAISS index for Qwen3-Embedding-4B_combined_v17 using local model"""
import pickle, os, sys, time, gc
from pathlib import Path
from datetime import datetime

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(r"E:\biyesheji")
KB_DIR = PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"
MODEL_PATH = r"E:\Qwen3-Embedding-4B"
DEVICE = "cuda:0"
BATCH_SIZE = 128
EMBEDDING_DIM = 2560
NLIST = 200
PQ_M = 64

print("=" * 60)
print("Rebuild FAISS Index - Qwen3-Embedding-4B_combined_v17")
print(f"KB: {KB_DIR}")
print(f"Model: {MODEL_PATH}")
print(f"Device: {DEVICE}")
print("=" * 60)

# 1. Load chunks
print("\n[1/4] Loading chunks.pkl...")
t0 = time.time()
with open(KB_DIR / "chunks.pkl", "rb") as f:
    chunks = pickle.load(f)
print(f"  Loaded {len(chunks):,} chunks ({time.time()-t0:.1f}s)")

texts = [c.get("text", str(c)) if isinstance(c, dict) else str(c) for c in chunks]
print(f"  Text lengths: min={min(len(t) for t in texts)}, max={max(len(t) for t in texts)}, avg={sum(len(t) for t in texts)/len(texts):.0f}")

# 2. Load model
print("\n[2/4] Loading embedding model...")
t0 = time.time()
model = SentenceTransformer(MODEL_PATH, device=DEVICE, trust_remote_code=True)
print(f"  Model loaded ({time.time()-t0:.1f}s)")

# 3. Embed all texts
print(f"\n[3/4] Embedding {len(texts):,} texts (batch_size={BATCH_SIZE})...")
t0 = time.time()
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)
t_embed = time.time() - t0
print(f"  Embeddings shape: {embeddings.shape}")
print(f"  Time: {t_embed:.1f}s ({len(texts)/t_embed:.0f} texts/s)")

del model
gc.collect()
torch.cuda.empty_cache()

# Verify dimension
assert embeddings.shape[1] == EMBEDDING_DIM, f"Dim mismatch: {embeddings.shape[1]} != {EMBEDDING_DIM}"

# 4. Build FAISS IVFPQ index
print(f"\n[4/4] Building FAISS IVFPQ index (nlist={NLIST}, pq_m={PQ_M})...")
t0 = time.time()

# Train
n_train = min(len(texts), 60000)
train_vecs = embeddings[:n_train].copy().astype(np.float32)

quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
index = faiss.IndexIVFPQ(quantizer, EMBEDDING_DIM, NLIST, PQ_M, 8)
index.train(train_vecs)
print(f"  Training done ({time.time()-t0:.1f}s)")

# Add
t0 = time.time()
index.add(embeddings.astype(np.float32))
print(f"  Added {index.ntotal:,} vectors ({time.time()-t0:.1f}s)")

# Backup old index
old_index = KB_DIR / "index.faiss"
if old_index.exists():
    backup = KB_DIR / f"index.faiss.backup_{datetime.now():%Y%m%d_%H%M}"
    old_index.rename(backup)
    print(f"  Old index backed up: {backup.name}")

# Save
t0 = time.time()
faiss.write_index(index, str(old_index))
print(f"  Index saved ({time.time()-t0:.1f}s)")

# Quick test
print("\n[Verify] Quick search test...")
q = embeddings[:1].copy()
index.nprobe = 16
D, I = index.search(q, 5)
print(f"  Top-5 distances: {D[0]}")
print(f"  Top-5 indices: {I[0]}")
for i, idx in enumerate(I[0]):
    text = texts[idx][:100]
    print(f"    [{i+1}] '{text}...'")

print("\n" + "=" * 60)
print("DONE! FAISS index rebuilt successfully.")
print(f"New index: {old_index}")
print(f"Vectors: {index.ntotal:,}, Dim: {EMBEDDING_DIM}")
print("=" * 60)