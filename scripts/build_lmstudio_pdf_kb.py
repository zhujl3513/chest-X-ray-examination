"""Build FAISS knowledge base from PDFs using LM Studio Qwen3 Embedding 8B (4096-dim).

Optimized strategy:
  - Larger chunks (1500 chars) to reduce total count
  - Smart deduplication to eliminate near-duplicates
  - Per-PDF cap (max 5 chunks) to prevent noisy PDFs from dominating
  - Informativeness scoring to select best chunks per PDF
  - Target: ~25k-40k high-quality chunks (~2-3h embedding)
"""
import json, pickle, re, sys, os, time, hashlib
from pathlib import Path
from datetime import datetime

import faiss
import numpy as np
import requests

PROJECT_ROOT = Path(r"E:\biyesheji")
PDF_DIRS = [
    PROJECT_ROOT / "丰富各类文本知识库数据",
    PROJECT_ROOT / "论文pdf",
]
OUTPUT_DIR = PROJECT_ROOT / "knowledge" / f"lmstudio_pdf_kb_qwen3_8b_{datetime.now():%Y%m%d_%H%M}"

LM_STUDIO_URL = "http://localhost:1234/v1/embeddings"
LM_STUDIO_API_KEY = "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY"
EMBEDDING_MODEL = "text-embedding-qwen3-embedding-8b"
EMBEDDING_DIM = 4096

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
PDF_MAX_PAGES = 12
MIN_TEXT_LEN = 60
MIN_CN_CHARS = 0
BATCH_SIZE = 32
MAX_CHUNKS_PER_PDF = 5

TOPK = 5

MEDICAL_KEYWORDS = [
    "诊断", "治疗", "影像", "胸部", "肺部", "病灶", "结节", "阴影", "肿瘤", "感染",
    "手术", "病理", "临床", "预后", "随访", "鉴别", "放射", "CT", "MRI", "超声",
    "x线", "x光", "胸片", "肺野", "纵隔", "胸腔", "肺炎", "结核", "癌症",
    "diagnosis", "treatment", "imaging", "chest", "pulmonary", "lesion",
    "nodule", "tumor", "infection", "surgery", "pathology", "clinical",
    "prognosis", "radiology", "radiograph", "xray", "x-ray", "lung",
    "mediastinum", "pleural", "pneumonia", "tuberculosis", "cancer",
    "carcinoma", "malignant", "benign", "opacity", "consolidation",
    "atelectasis", "effusion", "cardiomegaly", "edema", "fibrosis",
]


def extract_pdf_text(pdf_path):
    try:
        import fitz
        doc = fitz.open(pdf_path)
        texts = []
        for page in doc[:PDF_MAX_PAGES]:
            t = page.get_text()
            if t:
                texts.append(t)
        doc.close()
        return "\n".join(texts)
    except Exception:
        try:
            import pdfplumber
            with pdfplumber.open(pdf_path) as pdf:
                texts = []
                for page in pdf.pages[:PDF_MAX_PAGES]:
                    try:
                        t = page.extract_text()
                        if t:
                            texts.append(t)
                    except Exception:
                        pass
                return "\n".join(texts)
        except Exception:
            try:
                from PyPDF2 import PdfReader
                reader = PdfReader(pdf_path)
                texts = []
                for page in reader.pages[:PDF_MAX_PAGES]:
                    t = page.extract_text()
                    if t:
                        texts.append(t)
                return "\n".join(texts)
            except Exception:
                return ""


def chunk_informativeness(chunk_text):
    """Score how informative a chunk is for medical knowledge base."""
    score = 0
    low = chunk_text.lower()
    for kw in MEDICAL_KEYWORDS:
        if kw.lower() in low:
            score += 1
    cn = sum(1 for c in chunk_text if '\u4e00' <= c <= '\u9fff')
    score += cn / max(len(chunk_text), 1) * 5
    if cn >= 20:
        score += 3
    numeral_count = sum(1 for c in chunk_text if c.isdigit())
    if numeral_count >= 3:
        score += 1
    return score


def chunk_text(text, source_name, source_dir_label):
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) < MIN_TEXT_LEN:
        return []
    chunks = []
    for i in range(0, max(1, len(text) - CHUNK_SIZE + CHUNK_OVERLAP), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = text[i:i + CHUNK_SIZE]
        if len(chunk) < MIN_TEXT_LEN:
            continue
        score = chunk_informativeness(chunk)
        chunks.append({
            "text": chunk, "source": source_name, "source_dir": source_dir_label,
            "char_start": i, "info_score": score
        })
    chunks.sort(key=lambda x: x["info_score"], reverse=True)
    return chunks[:MAX_CHUNKS_PER_PDF]


def chunk_signature(chunk_text):
    """Create a short signature for deduplication."""
    words = re.findall(r'[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}', chunk_text.lower())
    return hashlib.md5("|".join(sorted(set(words))[:30]).encode()).hexdigest()


def embed_batch(texts):
    headers = {"Authorization": f"Bearer {LM_STUDIO_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": EMBEDDING_MODEL, "input": texts}
    resp = requests.post(LM_STUDIO_URL, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    embeddings = [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
    return np.array(embeddings, dtype="float32")


def build_kb():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"策略: CHUNK={CHUNK_SIZE}, 每PDF最多{MAX_CHUNKS_PER_PDF}chunk, 智能去重, 医学关键词评分")

    all_chunks = []
    seen_sigs = set()
    total_processed = 0
    total_skipped_empty = 0
    total_deduped = 0

    for pdf_dir in PDF_DIRS:
        if not pdf_dir.exists():
            print(f"跳过不存在的目录: {pdf_dir}")
            continue
        dir_label = pdf_dir.name
        pdf_files = list(pdf_dir.glob("*.pdf"))
        print(f"\n[{dir_label}] 找到 {len(pdf_files)} 个PDF")
        dir_chunks_before_dedup = 0
        for i, pdf_path in enumerate(pdf_files):
            if i % 100 == 0:
                print(f"  进度: {i}/{len(pdf_files)}")
            total_processed += 1
            text = extract_pdf_text(pdf_path)
            if not text:
                total_skipped_empty += 1
                continue
            pdf_chunks = chunk_text(text, pdf_path.name, dir_label)
            dir_chunks_before_dedup += len(pdf_chunks)
            for ch in pdf_chunks:
                sig = chunk_signature(ch["text"])
                if sig in seen_sigs:
                    total_deduped += 1
                    continue
                seen_sigs.add(sig)
                all_chunks.append(ch)

    print(f"\n=== 统计 ===")
    print(f"  处理PDF: {total_processed}")
    print(f"  空文本跳过: {total_skipped_empty}")
    print(f"  去重剔除: {total_deduped}")
    print(f"  最终chunk数: {len(all_chunks)}")

    if not all_chunks:
        print("未提取到有效文本!")
        return

    embed_time_est = len(all_chunks) / 3.5
    print(f"  预估Embedding耗时: {embed_time_est/60:.0f}分钟 ({embed_time_est/3600:.1f}小时)")

    with open(OUTPUT_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)

    texts = [c["text"] for c in all_chunks]
    print(f"\n开始Embedding (LM Studio API: {EMBEDDING_MODEL}, batch={BATCH_SIZE})...")
    t0 = time.time()
    embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        for retry in range(3):
            try:
                embs = embed_batch(batch)
                embeddings.append(embs)
                break
            except Exception as e:
                print(f"  batch {i//BATCH_SIZE} 失败 (retry {retry}): {e}")
                if retry == 2:
                    raise
                time.sleep(2)
        if (i // BATCH_SIZE) % 10 == 0 and i > 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            remaining = (len(texts) - i) / rate if rate > 0 else 0
            pct = i / len(texts) * 100
            print(f"  进度: {i}/{len(texts)} ({pct:.1f}%), 速率: {rate:.1f}条/s, 预计剩余: {remaining/60:.0f}分钟")

    embeddings = np.vstack(embeddings).astype("float32")
    elapsed = time.time() - t0
    print(f"  Embedding完成: {len(texts)}条, {elapsed:.0f}s, 速率: {len(texts)/elapsed:.1f}条/s")

    print("\n构建FAISS索引 (IndexFlatIP, dim=4096)...")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    faiss.write_index(index, str(OUTPUT_DIR / "index.faiss"))
    print(f"  索引大小: {index.ntotal} 向量, 索引文件: {os.path.getsize(OUTPUT_DIR / 'index.faiss')/1e6:.1f}MB")

    manifest = {
        "created": datetime.now().isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "max_chunks_per_pdf": MAX_CHUNKS_PER_PDF,
        "total_chunks": len(all_chunks),
        "total_pdfs_processed": total_processed,
        "total_deduped": total_deduped,
        "source_dirs": [str(d) for d in PDF_DIRS],
        "top_k": TOPK,
    }
    with open(OUTPUT_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n知识库构建完成!")
    print(f"  总chunks: {len(all_chunks)}")
    print(f"  维度: {EMBEDDING_DIM}")
    print(f"  Top-K: {TOPK}")
    print(f"  输出目录: {OUTPUT_DIR}")


def test_search(query="胸部X光片显示肺部有阴影"):
    print(f"\n{'='*60}")
    print(f"检索测试 (top-{TOPK}): {query}")
    headers = {"Authorization": f"Bearer {LM_STUDIO_API_KEY}", "Content-Type": "application/json"}
    resp = requests.post(LM_STUDIO_URL, json={"model": EMBEDDING_MODEL, "input": [query]}, headers=headers, timeout=60)
    qv = np.array(resp.json()["data"][0]["embedding"], dtype="float32").reshape(1, -1)
    faiss.normalize_L2(qv)

    with open(OUTPUT_DIR / "chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    index = faiss.read_index(str(OUTPUT_DIR / "index.faiss"))
    D, I = index.search(qv, TOPK)
    for i, (idx, score) in enumerate(zip(I[0], D[0])):
        c = chunks[idx]
        print(f"  [{i+1}] score={score:.4f} source={c['source']} dir={c['source_dir']}")
        print(f"       text={c['text'][:120]}...")
    print(f"\n检索测试完成!")


if __name__ == "__main__":
    build_kb()
    test_search()