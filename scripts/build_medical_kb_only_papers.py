"""Build FAISS KB from E:\biyesheji\论文pdf using LM Studio Qwen3-Embedding-8B (4096-dim).
Only medical papers from 论文pdf directory. No other sources.
"""
import json, pickle, re, sys, os, time, hashlib
from pathlib import Path
from datetime import datetime

import faiss
import numpy as np
import requests

PROJECT_ROOT = Path(r"E:\biyesheji")
PDF_DIR = PROJECT_ROOT / "论文pdf"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")
OUTPUT_DIR = PROJECT_ROOT / "knowledge" / f"medical_papers_kb_qwen3_8b_{TIMESTAMP}"

LM_STUDIO_URL = "http://localhost:1234/v1/embeddings"
LM_STUDIO_API_KEY = "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY"
EMBEDDING_MODEL = "text-embedding-qwen3-embedding-8b"
EMBEDDING_DIM = 4096

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
PDF_MAX_PAGES = 12
MIN_TEXT_LEN = 60
BATCH_SIZE = 32
MAX_CHUNKS_PER_PDF = 15
TOPK = 5
FAISS_NLIST = 300

MEDICAL_KEYWORDS_CN = [
    "诊断", "治疗", "影像", "胸部", "肺部", "病灶", "结节", "阴影", "肿瘤", "感染",
    "手术", "病理", "临床", "预后", "随访", "鉴别", "放射", "CT扫描", "超声",
    "X线", "X光", "胸片", "肺野", "纵隔", "胸腔", "肺炎", "结核", "癌症",
    "肺实变", "肺不张", "胸膜", "气胸", "间质", "纤维化", "钙化", "浸润",
    "心脏", "主动脉", "血管", "骨折", "肋骨", "脊柱",
]
MEDICAL_KEYWORDS_EN = [
    "diagnosis", "treatment", "imaging", "chest", "pulmonary", "lesion",
    "nodule", "tumor", "infection", "surgery", "pathology", "clinical",
    "prognosis", "radiology", "radiograph", "xray", "x-ray", "lung",
    "mediastinum", "pleural", "pneumonia", "tuberculosis", "cancer",
    "carcinoma", "malignant", "benign", "opacity", "consolidation",
    "atelectasis", "effusion", "cardiomegaly", "edema", "fibrosis",
    "pneumothorax", "thoracic", "bronchial", "alveolar",
]
ALL_KW = MEDICAL_KEYWORDS_CN + MEDICAL_KEYWORDS_EN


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
    score = 0
    low = chunk_text.lower()
    for kw in ALL_KW:
        if kw.lower() in low:
            score += 1
    cn = sum(1 for c in chunk_text if '\u4e00' <= c <= '\u9fff')
    score += cn / max(len(chunk_text), 1) * 8
    if cn >= 20:
        score += 3
    return score


def chunk_text(text, source_name):
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) < MIN_TEXT_LEN:
        return []
    chunks = []
    for i in range(0, max(1, len(text) - CHUNK_SIZE + CHUNK_OVERLAP), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = text[i:i + CHUNK_SIZE]
        if len(chunk) < MIN_TEXT_LEN:
            continue
        score = chunk_informativeness(chunk)
        chunks.append({"text": chunk, "source": source_name, "char_start": i, "info_score": score})
    chunks.sort(key=lambda x: x["info_score"], reverse=True)
    return chunks[:MAX_CHUNKS_PER_PDF]


def chunk_signature(chunk_text):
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
    print("=" * 60)
    print(f"医学论文知识库构建")
    print(f"源目录: {PDF_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"Embedding: {EMBEDDING_MODEL} ({EMBEDDING_DIM}-dim)")
    print(f"策略: CHUNK={CHUNK_SIZE}, 每PDF最多{MAX_CHUNKS_PER_PDF}chunk, IVFPQ索引")
    print("=" * 60)

    if not PDF_DIR.exists():
        print(f"ERROR: {PDF_DIR} 不存在!")
        sys.exit(1)

    pdf_files = list(PDF_DIR.glob("*.pdf"))
    print(f"\n找到 {len(pdf_files)} 个PDF文件")

    all_chunks = []
    seen_sigs = set()
    total_processed = 0
    total_empty = 0
    total_deduped = 0

    for i, pdf_path in enumerate(pdf_files):
        if i % 500 == 0:
            pct = i / len(pdf_files) * 100
            print(f"  解析进度: {i}/{len(pdf_files)} ({pct:.1f}%), chunks {len(all_chunks)}, dedup {total_deduped}")

        total_processed += 1
        text = extract_pdf_text(pdf_path)
        if not text:
            total_empty += 1
            continue

        pdf_chunks = chunk_text(text, pdf_path.name)
        for ch in pdf_chunks:
            sig = chunk_signature(ch["text"])
            if sig in seen_sigs:
                total_deduped += 1
                continue
            seen_sigs.add(sig)
            all_chunks.append(ch)

    print(f"\n=== 解析统计 ===")
    print(f"  处理PDF: {total_processed}")
    print(f"  空文本: {total_empty}")
    print(f"  去重: {total_deduped}")
    print(f"  有效chunks: {len(all_chunks)}")

    if not all_chunks:
        print("ERROR: 未提取到有效文本!")
        sys.exit(1)

    # 内容质量统计
    cn_chunks = sum(1 for c in all_chunks if any('\u4e00' <= ch <= '\u9fff' for ch in c["text"]))
    med_chunks = sum(1 for c in all_chunks if any(kw.lower() in c["text"].lower() for kw in ALL_KW[:30]))
    print(f"  含中文chunks: {cn_chunks} ({100*cn_chunks/len(all_chunks):.1f}%)")
    print(f"  医学关键词: {med_chunks} ({100*med_chunks/len(all_chunks):.1f}%)")

    with open(OUTPUT_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)
    print(f"  chunks.pkl 已保存 ({os.path.getsize(OUTPUT_DIR / 'chunks.pkl')/1e6:.1f}MB)")

    texts = [c["text"] for c in all_chunks]
    est_time = len(texts) / 3.0
    print(f"\n开始Embedding (LM Studio API: {EMBEDDING_MODEL}, batch={BATCH_SIZE})")
    print(f"  预估耗时: {est_time/60:.0f}分钟 ({est_time/3600:.1f}小时)")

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
                if retry == 2:
                    print(f"  FATAL batch {i//BATCH_SIZE}: {e}")
                    raise
                print(f"  batch {i//BATCH_SIZE} retry {retry}: {e}")
                time.sleep(3)
        if (i // BATCH_SIZE) % 20 == 0 and i > 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            remaining = (len(texts) - i) / rate if rate > 0 else 0
            pct = i / len(texts) * 100
            print(f"  {i}/{len(texts)} ({pct:.1f}%), {rate:.1f}条/s, 预计剩余{remaining/60:.0f}分钟")

    embeddings = np.vstack(embeddings).astype("float32")
    elapsed = time.time() - t0
    print(f"  Embedding完成: {len(texts)}条, {elapsed:.0f}s, {len(texts)/elapsed:.1f}条/s")

    print(f"\n构建FAISS IVFPQ索引 (dim={EMBEDDING_DIM}, nlist={FAISS_NLIST})...")
    faiss.normalize_L2(embeddings)

    n_train = min(len(texts), 40000)
    quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
    index = faiss.IndexIVFPQ(quantizer, EMBEDDING_DIM, FAISS_NLIST, 64, 8)
    index.train(embeddings[:n_train])
    index.add(embeddings)

    faiss.write_index(index, str(OUTPUT_DIR / "index.faiss"))
    idx_size = os.path.getsize(OUTPUT_DIR / "index.faiss") / 1e6
    print(f"  向量数: {index.ntotal}, 索引大小: {idx_size:.1f}MB")

    nlist_actual = faiss.extract_index_ivf(index).nlist
    print(f"  nlist: {nlist_actual}")

    manifest = {
        "created": datetime.now().isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "max_chunks_per_pdf": MAX_CHUNKS_PER_PDF,
        "total_chunks": len(all_chunks),
        "total_pdfs": total_processed,
        "total_deduped": total_deduped,
        "source_dir": str(PDF_DIR),
        "top_k": TOPK,
        "nlist": nlist_actual,
        "chinese_chunks": cn_chunks,
        "medical_chunks": med_chunks,
    }
    with open(OUTPUT_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n知识库构建完成!")
    print(f"  KB路径: {OUTPUT_DIR}")
    print(f"  chunks: {len(all_chunks)}")
    print(f"  维度: {EMBEDDING_DIM}")
    print("=" * 60)


def test_search():
    queries = [
        "肺炎的影像学诊断标准",
        "气胸的X线表现",
        "肺结节的Fleischner指南随访建议",
        "胸腔积液的鉴别诊断",
    ]
    print(f"\n{'='*60}")
    print("检索测试")
    headers = {"Authorization": f"Bearer {LM_STUDIO_API_KEY}", "Content-Type": "application/json"}

    with open(OUTPUT_DIR / "chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    index = faiss.read_index(str(OUTPUT_DIR / "index.faiss"))
    index.nprobe = 16

    for query in queries:
        resp = requests.post(LM_STUDIO_URL, json={"model": EMBEDDING_MODEL, "input": [query]}, headers=headers, timeout=60)
        qv = np.array(resp.json()["data"][0]["embedding"], dtype="float32").reshape(1, -1)
        faiss.normalize_L2(qv)
        D, I = index.search(qv, TOPK)
        print(f"\n查询: '{query}'")
        for i, (idx, score) in enumerate(zip(I[0], D[0])):
            c = chunks[idx]
            has_cn = any('\u4e00' <= ch <= '\u9fff' for ch in c["text"][:70])
            print(f"  [{i+1}] score={score:.4f} CN={'Y' if has_cn else 'N'} src={c['source'][:50]}")
            print(f"       {c['text'][:150]}...")

    print(f"\n检索测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    build_kb()
    test_search()
