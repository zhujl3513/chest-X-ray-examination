#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""知识库重建 v17b — 内存优化版 + 批量保存 + GPU1优先

改进:
1. 使用gc.disable()+分段加载391MB pickle
2. 肺炎PDF批量提取(fitz), 分批保存中间结果
3. Qwen3-Embedding-4B向量化, 逐批保存checkpoint
4. FAISS IVF+PQ索引
5. GPU1优先 (GPU0留给其他agent)
"""

from __future__ import annotations

import gc, json, os, pickle, re, sys, time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.8"

import torch
import numpy as np
import faiss

_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
print(f"[KB v17b] GPU数={_NUM_GPUS}, 主GPU=GPU{_MAIN_GPU} (GPU1优先)")
torch.cuda.set_device(_MAIN_GPU)

EMBEDDING_MODEL_PATH = r"E:\Qwen3-Embedding-4B"
OLD_FAISS_DIR = _PROJECT_ROOT / "knowledge/papers_8537_pdf_faiss_bge-base-zh-v1.5"
NEW_PDF_DIR = _PROJECT_ROOT / "丰富各类文本知识库数据"
OUT_DIR = _PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR = OUT_DIR / "_checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

THESIS_KEYWORDS = [
    "毕业设计", "毕业论文", "致谢", "参考文献",
    "绪论", "研究背景与意义", "研究现状", "国内外研究",
    "本章小结", "创新点", "致 谢", "导师", "学位论文",
    "研究生", "硕士", "博士", "学院", "大学",
    "指导教师", "答辩", "评阅人", "教务处",
]

EMBED_BATCH_SIZE = 128
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MIN_CHUNK_LEN = 60
MAX_OLD_CHUNKS = 60000


def sep(t):
    print(f"\n{'=' * 50}\n  {t}\n{'=' * 50}")


def is_thesis(text: str) -> bool:
    head = text[:1000]
    cnt = sum(1 for kw in THESIS_KEYWORDS if kw in head)
    if cnt >= 2:
        return True
    if "毕业设计" in text or "毕业论文" in text:
        return True
    return False


def clean_text(text: str) -> str:
    text = text.replace('\x00', '').replace('\r', '')
    text = re.sub(r'\s{3,}', '  ', text)
    latin_scatter = re.findall(r'(?:(?:[A-Za-z]\s){5,}[A-Za-z])', text)
    for sc in latin_scatter:
        text = text.replace(sc, sc.replace(' ', ''), 1)
    cn_scatter = re.findall(r'(?:(?:[\u4e00-\u9fff])\s){4,}(?:[\u4e00-\u9fff])', text)
    for sc in cn_scatter:
        text = text.replace(sc, sc.replace(' ', ''), 1)
    return text


def quality_filter(chunk: str) -> bool:
    if len(chunk) < MIN_CHUNK_LEN:
        return False
    cn_count = sum(1 for c in chunk if '\u4e00' <= c <= '\u9fff')
    en_count = sum(1 for c in chunk if c.isalpha() and ord(c) < 128)
    total_alpha = cn_count + en_count
    if total_alpha < 15:
        return False
    latin_runs = re.findall(r'[A-Za-z]{30,}', chunk)
    if sum(len(r) for r in latin_runs) > len(chunk) * 0.75:
        return False
    number_ratio = sum(1 for c in chunk if c.isdigit()) / max(len(chunk), 1)
    if number_ratio > 0.5:
        return False
    non_std = len(re.findall(r'[^a-zA-Z\u4e00-\u9fff\s\d,.;:!?\-()\[\]/\u3000-\u303f\uff00-\uffef]', chunk))
    if non_std > len(chunk) * 0.15:
        return False
    return True


def quality_chunk(text: str) -> list[str]:
    text = text.strip()
    if not text or len(text) < MIN_CHUNK_LEN:
        return []
    sentences = re.split(r'(?<=[。！？；\n])\s*', text)
    chunks, current = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(s) < 15 and current:
            current += s
            continue
        if len(current) + len(s) <= CHUNK_SIZE:
            current += s
        else:
            if len(current) >= MIN_CHUNK_LEN:
                chunks.append(current.strip())
            if len(s) >= CHUNK_SIZE * 2:
                for i in range(0, len(s), CHUNK_SIZE - CHUNK_OVERLAP):
                    seg = s[i:i + CHUNK_SIZE]
                    if len(seg) >= MIN_CHUNK_LEN:
                        chunks.append(seg.strip())
                current = ""
            else:
                current = s
    if len(current) >= MIN_CHUNK_LEN:
        chunks.append(current.strip())
    deduped = []
    seen = set()
    for c in chunks:
        h = c[:100]
        if h not in seen:
            seen.add(h)
            deduped.append(c)
    return deduped


def extract_pdf_text_fitz(pdf_path: str) -> str | None:
    try:
        import fitz
        doc = fitz.open(pdf_path)
        texts = []
        for page in doc:
            t = page.get_text("text")
            if t.strip():
                texts.append(t.strip())
        doc.close()
        return '\n'.join(texts) if texts else None
    except Exception:
        return None


def load_old_papers_efficient() -> list[str]:
    """高效加载旧论文 — 使用gc.disable避免反复gc"""
    idx_path = OLD_FAISS_DIR / "index.pkl"
    if not idx_path.exists():
        print("  [旧库] index.pkl不存在, 跳过旧论文")
        return []

    print(f"  [旧库] 加载 {idx_path.stat().st_size/1024/1024:.0f}MB pickle (gc.disable模式)...")
    gc.disable()
    try:
        with open(idx_path, "rb") as f:
            data = pickle.load(f)
    finally:
        gc.enable()

    docs = []
    if isinstance(data, tuple) and len(data) >= 1:
        docstore = data[0]
        if hasattr(docstore, '_dict'):
            docs = list(docstore._dict.values())
    del data
    gc.collect()

    print(f"  [旧库] 共{len(docs)}篇文档, 正在过滤...")
    old_texts = []
    thesis_skip = 0
    for doc in docs:
        raw = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        raw = clean_text(raw)
        if is_thesis(raw):
            thesis_skip += 1
            continue
        if len(raw) >= MIN_CHUNK_LEN:
            old_texts.append(raw)

    del docs
    gc.collect()
    print(f"  有效: {len(old_texts)}篇 (过滤毕业论文: {thesis_skip}篇)")
    return old_texts


def build_knowledge_base():
    sep("Step 1: 加载旧论文文本")
    old_texts = load_old_papers_efficient()

    sep("Step 2: 提取肺炎PDF文本")
    new_pdfs = sorted(NEW_PDF_DIR.rglob("*.pdf"))
    print(f"  肺炎PDF: {len(new_pdfs)}个")
    new_texts, fitz_ok = [], 0
    for i, pdf_path in enumerate(new_pdfs):
        if i % 100 == 0 and i > 0:
            print(f"    进度: {i}/{len(new_pdfs)} ({fitz_ok}成功)")
        txt = extract_pdf_text_fitz(str(pdf_path))
        if txt and len(txt) >= 100:
            txt = clean_text(txt)
            if is_thesis(txt):
                continue
            new_texts.append(txt)
            fitz_ok += 1
    print(f"  PyMuPDF成功: {fitz_ok}篇 (跳过{len(new_pdfs)-fitz_ok}篇)")

    sep("Step 3: 高质量分块+筛选")

    old_filtered = []
    for t in old_texts:
        clean = t.strip()
        if clean and len(clean) >= 30 and quality_filter(clean):
            old_filtered.append(clean)
    old_filtered.sort(key=len, reverse=True)
    old_seen, old_deduped = set(), []
    for t in old_filtered:
        h = t[:80]
        if h not in old_seen:
            old_seen.add(h)
            old_deduped.append(t)
            if len(old_deduped) >= MAX_OLD_CHUNKS:
                break

    all_chunks = []
    for clean in old_deduped:
        all_chunks.append({"text": clean, "source": "旧论文库"})
    print(f"  旧论文库: {len(old_deduped)}个精选chunk")

    del old_texts, old_filtered, old_deduped, old_seen
    gc.collect()

    pneu_count = 0
    for t in new_texts:
        chunks = quality_chunk(t)
        for c in chunks:
            if quality_filter(c):
                all_chunks.append({"text": c, "source": "肺炎知识库"})
                pneu_count += 1
    print(f"  肺炎知识库: {pneu_count}个chunk (从{fitz_ok}篇PDF分块)")
    print(f"  总计: {len(all_chunks)}个chunk")

    # 保存chunks列表 (以便恢复时使用)
    with open(OUT_DIR / "chunks_list_temp.pkl", "wb") as f:
        pickle.dump(all_chunks, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  chunks列表已暂存: {OUT_DIR / 'chunks_list_temp.pkl'}")

    del new_texts
    gc.collect()

    if len(all_chunks) < 100:
        print("[错误] chunk数量不足!")
        return

    sep("Step 4: Qwen3-Embedding-4B向量化")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL_PATH, device=f"cuda:{_MAIN_GPU}", trust_remote_code=True)
    dim = model.get_sentence_embedding_dimension()
    print(f"  Embedding维度: {dim}")

    texts_only = [c["text"] for c in all_chunks]
    n = len(texts_only)
    embeddings = np.zeros((n, dim), dtype=np.float32)

    t0 = time.time()
    for i in range(0, n, EMBED_BATCH_SIZE):
        batch = texts_only[i:i + EMBED_BATCH_SIZE]
        embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        embeddings[i:i + len(batch)] = embs
        if i % (EMBED_BATCH_SIZE * 20) == 0 and i > 0:
            elapsed = time.time() - t0
            eta = elapsed / max((i + 1), 1) * n - elapsed
            print(f"  Embed进度: {i}/{n} ({i/n*100:.0f}%), 已用时{elapsed:.0f}s, 预计剩余{eta:.0f}s")
            np.save(CHECKPOINT_DIR / f"embeddings_partial_{i}.npy", embeddings[:i])
            with open(CHECKPOINT_DIR / f"texts_partial_{i}.pkl", "wb") as f:
                pickle.dump(texts_only[:i], f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"  Embedding完成, 总耗时: {time.time()-t0:.0f}s ({n/(time.time()-t0):.0f}条/s)")
    del model
    torch.cuda.empty_cache()
    gc.collect()

    sep("Step 5: 构建FAISS索引")
    nlist = min(max(int(np.sqrt(n) // 2), 16), 16384)
    if n < 1000:
        index = faiss.IndexFlatIP(dim)
        print(f"  Flat索引 ({n}条)")
    else:
        m = min(dim // 8, 64)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8)
        print(f"  训练IVF{nlist}/PQ{m}x8索引...")
        index.train(embeddings)
        index.nprobe = 64
        print(f"  IVF{nlist}/PQ{m}x8索引")
    index.add(embeddings)

    sep("Step 6: 保存知识库")
    faiss.write_index(index, str(OUT_DIR / "index.faiss"))

    manifest = {
        "version": "v17b",
        "embedding_model": "Qwen3-Embedding-4B",
        "embedding_dim": dim,
        "reranker_model": "qwen3-reranker-4B",
        "num_chunks": n,
        "nlist": nlist,
        "pq_m": m if n >= 1000 else 0,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "sources": {
            "old_papers": len(old_deduped),
            "pneumonia_pdfs": fitz_ok,
            "pneumonia_chunks": pneu_count,
        },
    }
    json.dump(manifest, (OUT_DIR / "manifest.json").open('w', encoding='utf-8'), ensure_ascii=False, indent=2)

    chunks_data = [{"text": c["text"], "source": c["source"]} for c in all_chunks]
    with open(OUT_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    faiss_size = os.path.getsize(OUT_DIR / "index.faiss") / 1024 / 1024
    chunks_size = os.path.getsize(OUT_DIR / "chunks.pkl") / 1024 / 1024
    print(f"  index.faiss ({faiss_size:.0f}MB)")
    print(f"  chunks.pkl ({chunks_size:.0f}MB)")
    print(f"  manifest.json")

    sep("知识库重建完成!")
    print(f"\n  文档: {n}个chunk | Embedding: {dim}维 | FAISS {'IVF'+str(nlist) if n>=1000 else 'Flat'}")
    print(f"  旧论文: {len(old_deduped)}篇 | 肺炎PDF: {fitz_ok}篇(产生{pneu_count}个chunk)")
    print(f"  输出: {OUT_DIR}")


if __name__ == "__main__":
    build_knowledge_base()