#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""知识库重建 v17 — Qwen3-Embedding-4B + MinerU OCR + 肺炎知识库 + 高质量分块

替换bge-base/ollama bge-m3为:
  - Qwen3-Embedding-4B (2560维 embedding)
  - qwen3-reranker-4B (重排序)
  - MinerU2.5-Pro-2605-1.2B (OCR提取)

输入:
  1. knowledge/papers_8537_pdf_faiss_bge-base-zh-v1.5 原有论文文本
  2. 丰富各类文本知识库数据/ 591个肺炎相关PDF

输出:
  knowledge/Qwen3-Embedding-4B_combined_v17/ FAISS索引+文档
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
_MAIN_GPU = 0
torch.cuda.set_device(_MAIN_GPU)
print(f"[KB v17] GPU数={_NUM_GPUS}, 主GPU=GPU{_MAIN_GPU}")

EMBEDDING_MODEL_PATH = r"E:\Qwen3-Embedding-4B"
RERANKER_MODEL_PATH = r"E:\qwen3-reranker-4B"
MINERU_PATH = r"E:\MinerU2.5-Pro-2605-1.2B"
NEW_PDF_DIR = _PROJECT_ROOT / "丰富各类文本知识库数据"
OLD_FAISS_DIR = _PROJECT_ROOT / "knowledge/papers_8537_pdf_faiss_bge-base-zh-v1.5"
OUT_DIR = _PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def quality_chunk(text: str) -> list[str]:
    """高质量分块: 按句号/换行/分号边界切分, 保持语义完整"""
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
                segs = []
                for i in range(0, len(s), CHUNK_SIZE - CHUNK_OVERLAP):
                    seg = s[i:i + CHUNK_SIZE]
                    if len(seg) >= MIN_CHUNK_LEN:
                        segs.append(seg.strip())
                chunks.extend(segs)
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


def quality_filter(chunk: str) -> bool:
    """质量过滤: 去掉纯乱码/纯数字/过短的无效chunk"""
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
    if re.search(r'[^\x00-\x7f\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\s\d,.;:!?\-\(\)\[\]/<>]', chunk):
        if re.findall(r'[^a-zA-Z\u4e00-\u9fff\s\d,.;:!?\-\(\)\[\]/\u3000-\u303f\uff00-\uffef]', chunk):
            non_std = len(re.findall(r'[^a-zA-Z\u4e00-\u9fff\s\d,.;:!?\-\(\)\[\]/\u3000-\u303f\uff00-\uffef]', chunk))
            if non_std > len(chunk) * 0.15:
                return False
    return True


def extract_pdf_text_fitz(pdf_path: str) -> str | None:
    """PyMuPDF提取文本 (快速提取, 用于非扫描PDF)"""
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


def extract_pdf_text_mineru(pdf_path: str) -> str | None:
    """MinerU OCR提取 (高质量, 慢)"""
    try:
        import fitz
        from PIL import Image
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        import tempfile as _tmp

        doc = fitz.open(pdf_path)
        texts = []
        max_pages = min(doc.page_count, 2)

        processor = AutoProcessor.from_pretrained(MINERU_PATH, trust_remote_code=True)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MINERU_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        model.eval()

        for pn in range(max_pages):
            page = doc[pn]
            pix = page.get_pixmap(dpi=200)
            img_path = _tmp.mktemp(suffix=".png")
            pix.save(img_path)
            image = Image.open(img_path).convert("RGB")

            msgs = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "提取文档中的所有文字内容，按照阅读顺序组织。表格用Markdown格式。忽略页眉页脚。"}
                ],
            }]
            prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
            trimmed = [o[i.shape[0]:] for i, o in zip(inputs.input_ids, gen)]
            txt = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            texts.append(txt.strip())
            try:
                os.unlink(img_path)
            except Exception:
                pass

        doc.close()
        del model, processor
        torch.cuda.empty_cache()
        gc.collect()
        result = '\n'.join(texts)
        return result if result.strip() else None
    except Exception as e:
        return None


def load_existing_papers() -> list[dict]:
    """从已有FAISS数据库加载文本"""
    idx_path = OLD_FAISS_DIR / "index.pkl"
    if not idx_path.exists():
        print("[旧库] index.pkl不存在")
        return []

    with open(idx_path, "rb") as f:
        data = pickle.load(f)

    docs = []
    if isinstance(data, tuple) and len(data) >= 1:
        docstore = data[0]
        if hasattr(docstore, '_dict'):
            docs = list(docstore._dict.values())

    print(f"[旧库] 加载 {len(docs)} 篇文档")
    return docs


def build_knowledge_base():
    sep = lambda t: print(f"\n{'=' * 50}\n  {t}\n{'=' * 50}")

    sep("Step 1: 加载已有论文文本")
    old_docs = load_existing_papers()
    old_texts = []
    thesis_skip = 0
    for doc in old_docs:
        raw = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        raw = clean_text(raw)
        if is_thesis(raw):
            thesis_skip += 1
            continue
        if len(raw) >= MIN_CHUNK_LEN:
            old_texts.append(raw)
    print(f"  有效: {len(old_texts)}篇 (过滤毕业论文: {thesis_skip}篇)")

    sep("Step 2: 提取新肺炎PDF文本")
    new_pdfs = sorted(NEW_PDF_DIR.rglob("*.pdf"))
    print(f"  肺炎PDF: {len(new_pdfs)}个")
    new_texts, fitz_ok, mineru_ok = [], 0, 0
    for i, pdf in enumerate(new_pdfs):
        if i % 50 == 0:
            print(f"  处理进度: {i}/{len(new_pdfs)}")
        txt = extract_pdf_text_fitz(str(pdf))
        if not txt or len(txt) < 100:
            mineru_ok += 1
            continue
        txt = clean_text(txt)
        if is_thesis(txt):
            continue
        if len(txt) >= MIN_CHUNK_LEN:
            new_texts.append(txt)
            fitz_ok += 1
    print(f"  PyMuPDF成功: {fitz_ok}篇, 需MinerU: {mineru_ok}篇")

    sep("Step 3: 高质量分块 (论文已预分块→精选; 肺炎PDF→按句子分块)")

    all_chunks = []

    # 旧论文: 取最长且多样化的chunk (控制数量)
    old_filtered = []
    for t in old_texts:
        clean = t.strip()
        if clean and len(clean) >= 30 and quality_filter(clean):
            old_filtered.append(clean)

    # 按长度排序, 取最长的MAX_OLD_CHUNKS条, 并文本去重
    MAX_OLD_CHUNKS = 60000
    old_filtered.sort(key=len, reverse=True)
    old_seen, old_deduped = set(), []
    for t in old_filtered:
        h = t[:80]
        if h not in old_seen:
            old_seen.add(h)
            old_deduped.append(t)
            if len(old_deduped) >= MAX_OLD_CHUNKS:
                break

    for clean in old_deduped:
        all_chunks.append({"text": clean, "source": "旧论文库"})
    print(f"  旧论文库: {len(old_deduped)}个精选chunk (从{len(old_filtered)}条中选取)")

    # 肺炎PDF: 按句子分块, 全部保留
    pneu_count = 0
    for t in new_texts:
        chunks = quality_chunk(t)
        for c in chunks:
            if quality_filter(c):
                all_chunks.append({"text": c, "source": "肺炎知识库"})
                pneu_count += 1

    print(f"  肺炎知识库(分块): {pneu_count}个chunk")
    print(f"  总计: {len(all_chunks)}个chunk")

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
        if i % (EMBED_BATCH_SIZE * 10) == 0:
            elapsed = time.time() - t0
            eta = elapsed / max((i + 1), 1) * n - elapsed
            print(f"  进度: {i}/{n} ({i/n*100:.0f}%), 已用时{elapsed:.0f}s, 预计剩余{eta:.0f}s")
    print(f"  Embedding完成, 总耗时: {time.time()-t0:.0f}s")

    del model
    torch.cuda.empty_cache()
    gc.collect()

    sep("Step 5: 构建FAISS索引")
    nlist = min(max(int(np.sqrt(n) // 2), 16), 16384)
    if n < 1000:
        index = faiss.IndexFlatIP(dim)
        print(f"  小数据集({n}条), 使用Flat索引")
    else:
        m = min(dim // 8, 64)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8)
        index.train(embeddings)
        index.nprobe = 64
        print(f"  大数据集({n}条), 使用IVF{nlist}/PQ{m}x8")
    index.add(embeddings)

    sep("Step 6: 保存知识库")
    faiss.write_index(index, str(OUT_DIR / "index.faiss"))

    manifest = {
        "version": "v17",
        "embedding_model": "Qwen3-Embedding-4B",
        "embedding_dim": dim,
        "reranker_model": "qwen3-reranker-4B",
        "num_chunks": n,
        "nlist": nlist,
        "pq_m": m,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "sources": {"old_papers": len(old_texts), "new_pneumonia_pdfs": len(new_texts), "fitz_ok": fitz_ok, "mineru_needed": mineru_ok, "thesis_filtered": thesis_skip},
    }

    json.dump(manifest, (OUT_DIR / "manifest.json").open('w', encoding='utf-8'), ensure_ascii=False, indent=2)

    chunks_data = [{"text": c["text"], "source": c["source"]} for c in all_chunks]
    with open(OUT_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"  保存完成: {OUT_DIR}")
    print(f"  index.faiss ({os.path.getsize(OUT_DIR/'index.faiss')/1024/1024:.0f}MB)")
    print(f"  chunks.pkl ({os.path.getsize(OUT_DIR/'chunks.pkl')/1024/1024:.0f}MB)")
    print(f"  manifest.json")

    sep("知识库重建完成!")
    print(f"\n  文档: {n}个chunk | Embedding: {dim}维 | FAISS IVF{nlist}")
    print(f"  旧论文: {len(old_texts)}篇 | 肺炎PDF: {fitz_ok}篇(需MinerU: {mineru_ok}篇)")
    print(f"  过滤毕业论文: {thesis_skip}篇")


if __name__ == "__main__":
    build_knowledge_base()