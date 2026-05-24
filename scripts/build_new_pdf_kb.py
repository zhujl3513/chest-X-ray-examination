"""Build knowledge base from PDF files in 丰富各类文本知识库数据 directory."""
import json, pickle, re, sys, os, time
from pathlib import Path
import faiss, numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(r"E:\biyesheji")
PDF_DIR = PROJECT_ROOT / "丰富各类文本知识库数据"
OUTPUT_DIR = PROJECT_ROOT / "knowledge" / "丰富各类文本知识库数据_v1"
EMBEDDING_MODEL_PATH = r"E:\Qwen3-Embedding-4B"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
PDF_MAX_PAGES = 10
MIN_TEXT_LEN = 40
MIN_CN_CHARS = 2

def extract_pdf_text(pdf_path):
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            texts = []
            for page in pdf.pages[:PDF_MAX_PAGES]:
                t = page.extract_text()
                if t: texts.append(t)
            return "\n".join(texts)
    except Exception:
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(pdf_path)
            texts = []
            for page in reader.pages[:PDF_MAX_PAGES]:
                t = page.extract_text()
                if t: texts.append(t)
            return "\n".join(texts)
        except Exception:
            return ""

def chunk_text(text, source_name, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) < MIN_TEXT_LEN: return []
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i + chunk_size]
        cn = sum(1 for c in chunk if '\u4e00' <= c <= '\u9fff')
        if len(chunk) >= MIN_TEXT_LEN and cn >= MIN_CN_CHARS:
            chunks.append({"text": chunk, "source": source_name, "char_start": i})
    return chunks

def _auto_detect_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            nc = torch.cuda.device_count()
            for i in range(nc):
                mem_free = torch.cuda.get_device_properties(i).total_mem - torch.cuda.memory_allocated(i)
                mem_free_gb = mem_free / (1024**3)
                if mem_free_gb > 2.0:
                    return f"cuda:{i}"
            return "cuda:0"
    except Exception:
        pass
    return "cpu"

def build_kb():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pdf_files = list(PDF_DIR.glob("*.pdf"))
    print(f"找到 {len(pdf_files)} 个PDF文件")

    all_chunks = []
    for i, pdf_path in enumerate(pdf_files):
        if i % 50 == 0: print(f"  进度: {i}/{len(pdf_files)}")
        text = extract_pdf_text(pdf_path)
        if not text: continue
        chunks = chunk_text(text, pdf_path.name)
        all_chunks.extend(chunks)

    print(f"有效chunk数: {len(all_chunks)}")
    if not all_chunks:
        print("警告: 没有提取到有效文本!")
        return

    with open(OUTPUT_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)

    print("加载Embedding模型...")
    device = _auto_detect_gpu()
    print(f"  使用设备: {device}")
    model = SentenceTransformer(str(EMBEDDING_MODEL_PATH), device=device)

    texts = [c["text"] for c in all_chunks]
    batch_size = 32
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        embeddings.append(embs)
    embeddings = np.vstack(embeddings).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(OUTPUT_DIR / "index.faiss"))

    print(f"知识库构建完成! Chunks: {len(all_chunks)}, 维度: {dim}")
    print(f"输出目录: {OUTPUT_DIR}")

if __name__ == "__main__":
    build_kb()