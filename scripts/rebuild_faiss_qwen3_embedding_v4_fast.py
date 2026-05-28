"""Fast KB rebuild: Qwen3-Embedding-4B encoding via HF AutoModel (GPU optimized).

~10x faster than SentenceTransformer for 4B models.
"""

import argparse, os, pickle, sys, time
from datetime import datetime
from pathlib import Path
import faiss, numpy as np, torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V3 = str(PROJECT_ROOT / "knowledge/unified_pneumonia_rag_v3_20260522")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source-kb", default=DEFAULT_V3)
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "knowledge" / f"unified_pneumonia_rag_v4_{datetime.now():%Y%m%d_%H%M}"))
    p.add_argument("--embed-model", default=r"E:\Qwen3-Embedding-4B")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--subset", type=int, default=0)
    return p.parse_args()


@torch.inference_mode()
def encode_batch(model, tokenizer, texts, device, max_len=512):
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=max_len,
        return_tensors="pt"
    ).to(device)
    outputs = model(**inputs)
    # Mean pooling with attention mask
    attn = inputs["attention_mask"].unsqueeze(-1).float()
    emb = (outputs.last_hidden_state * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1e-9)
    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu().numpy().astype(np.float32)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"FAST REBUILD FAISS v4: {Path(args.source_kb).name} -> {out_dir.name}")
    print(f"Model: {args.embed_model} | Batch: {args.batch_size}")
    print("=" * 60)

    with open(os.path.join(args.source_kb, "index.pkl"), "rb") as f:
        data = pickle.load(f)

    texts = data.get("texts", [])
    docs = data.get("docs", [])
    if not texts and docs:
        texts = [d.get("text", "") for d in docs]

    if args.subset and args.subset > 0:
        texts = texts[:args.subset]
        docs = docs[:args.subset] if docs else []

    total = len(texts)
    print(f"Chunks: {total:,}")

    print("Loading model...")
    t0 = time.time()
    from transformers import AutoModel, AutoTokenizer
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.embed_model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.embed_model, trust_remote_code=True,
        torch_dtype=torch.float16, device_map=device
    )
    model.eval()
    print(f"  Loaded in {time.time()-t0:.0f}s, device={device}")

    print(f"Encoding {total:,} chunks...")
    t1 = time.time()
    all_embs = []
    for i in range(0, total, args.batch_size):
        batch = texts[i:i + args.batch_size]
        embs = encode_batch(model, tokenizer, batch, device)
        all_embs.append(embs)
        if (i // args.batch_size) % 10 == 0:
            elapsed = time.time() - t1
            speed = (i + len(batch)) / elapsed if elapsed > 0 else 0
            eta = (total - i - len(batch)) / speed if speed > 0 else 0
            print(f"  {i+len(batch):,}/{total:,} | {speed:.0f}ch/s | ETA {eta:.0f}s")

    embeddings = np.concatenate(all_embs, axis=0)
    print(f"  Done in {time.time()-t1:.0f}s ({total/(time.time()-t1):.0f} chunks/s)")

    emb_dim = embeddings.shape[1]
    print(f"Building FAISS index (dim={emb_dim})...")
    index = faiss.IndexFlatIP(emb_dim)
    index.add(embeddings)

    print(f"Saving to {out_dir}...")
    faiss.write_index(index, str(out_dir / "index.faiss"))
    with open(out_dir / "index.pkl", "wb") as f:
        pickle.dump({"docs": docs, "texts": texts, "embed_dim": emb_dim, "embed_model": args.embed_model}, f)

    print(f"✓ KB v4: {total:,} chunks, {emb_dim}D, {out_dir}")


if __name__ == "__main__":
    main()