"""Build final unified pneumonia/X-ray RAG knowledge base using local BGE model."""

import json, pickle, sys, time
from datetime import datetime, timezone
from pathlib import Path

import faiss, numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

PROJECT_ROOT = Path(r"E:\biyesheji")
MODEL_PATH = r"E:\bge-base-zh-v1.5"
KB_SOURCES = [
    PROJECT_ROOT / "knowledge" / "pneumonia_literature_kb_1200_20260502",
    PROJECT_ROOT / "knowledge" / "pneumonia_literature_kb_multisource_expanded_20260502",
]
PDF_DIR = PROJECT_ROOT / "论文pdf"
CURATED_DIR = PROJECT_ROOT / "knowledge" / "论文"

# ── Pneumonia/X-ray relevance keywords ────────────────────────────────

PNEU_KW = [
    "pneumonia", "pulmonary", "lung", "pleural", "consolidation",
    "atelectasis", "pneumothorax", "effusion", "edema", "nodule", "mass",
    "infiltrate", "infiltration", "opacity", "tuberculosis", "covid",
    "肺炎", "肺", "胸", "结节", "实变", "渗出", "积液", "水肿",
]

XRAY_KW = [
    "chest x-ray", "chest xray", "chest radiograph", "radiograph", "cxr",
    "x-ray", "xray", "computed tomography", "chest ct", "radiology",
    "medical image", "imaging", "胸片", "胸部x", "医学影像", "放射",
]

# ── Load corpus ────────────────────────────────────────────────────────

def load_corpus(dirpath):
    records = []
    corpus = Path(dirpath) / "rag_corpus.jsonl"
    if corpus.exists():
        with open(corpus, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try: records.append(json.loads(line))
                    except json.JSONDecodeError: pass
    return records

def merge_kb():
    records, seen = [], set()
    for d in KB_SOURCES:
        recs = load_corpus(d)
        print(f"  {d.name}: {len(recs)}")
        for r in recs:
            key = r.get("doi") or r.get("pmid") or r.get("arxiv_id") or r.get("title","")
            if key and key not in seen:
                seen.add(key)
                records.append(r)
    return records

# ── PDF filtering ──────────────────────────────────────────────────────

def is_pneumonia_xray(title, abstract=""):
    text = f"{title} {abstract}".lower()
    has_p = any(k in text for k in PNEU_KW)
    has_x = any(k in text for k in XRAY_KW)
    return has_p and has_x

def filter_pdfs_by_fast():
    """Fast batch check arxiv API then filter."""
    import urllib.request, xml.etree.ElementTree as ET
    pdf_ids = []
    for f in PDF_DIR.iterdir():
        if f.suffix.lower() == ".pdf":
            m = __import__('re').match(r"(\d{4}\.\d{4,5})", f.name)
            if m: pdf_ids.append(m.group(1))
    for f in (CURATED_DIR.iterdir() if CURATED_DIR.exists() else []):
        if f.suffix.lower() == ".pdf":
            m = __import__('re').match(r"(\d{4}\.\d{4,5})", f.name)
            if m: pdf_ids.append(m.group(1))
    pdf_ids = sorted(set(pdf_ids))
    print(f"  Arxiv IDs in PDFs: {len(pdf_ids)}")

    matched = []
    batch_size = 50
    for i in range(0, min(len(pdf_ids), 500), batch_size):
        batch = pdf_ids[i:i+batch_size]
        ids_str = ",".join(batch)
        url = f"http://export.arxiv.org/api/query?id_list={ids_str}&max_results={batch_size}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rag-builder/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read().decode("utf-8", errors="replace")
            root = ET.fromstring(data)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                t = entry.find("atom:title", ns)
                title = t.text.strip() if t is not None and t.text else ""
                s = entry.find("atom:summary", ns)
                abstract = s.text.strip() if s is not None and s.text else ""
                if is_pneumonia_xray(title, abstract):
                    id_el = entry.find("atom:id", ns)
                    url_t = id_el.text.strip() if id_el is not None and id_el.text else ""
                    aid = url_t.split("/abs/")[-1] if "/abs/" in url_t else ""
                    pub = entry.find("atom:published", ns)
                    year = pub.text[:4] if pub is not None and pub.text else ""
                    matched.append({"arxiv_id": aid, "title": title, "abstract": abstract, "year": year,
                                    "source_url": f"https://arxiv.org/abs/{aid}"})
        except Exception as e:
            print(f"  batch {i}: {e}")
        if (i // batch_size + 1) % 5 == 0:
            print(f"  ... checked {i+len(batch)}, matched {len(matched)}")
        time.sleep(3.5)
    print(f"  Matched pneumonia/X-ray papers: {len(matched)}")
    return matched

# ── Build FAISS ────────────────────────────────────────────────────────

def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = PROJECT_ROOT / "knowledge" / f"unified_pneumonia_rag_v2_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Unified Pneumonia/X-Ray RAG KB Builder")
    print("=" * 60)

    print("\n[1/3] Loading existing KB records")
    existing = merge_kb()
    print(f"  Unique records: {len(existing)}")

    print("\n[2/3] Filtering PDFs by arxiv metadata")
    arxiv_papers = filter_pdfs_by_fast()

    print("\n  Building document texts")
    docs = []
    seen = set()

    for r in existing:
        parts = []
        if r.get("title"): parts.append(f"标题: {r['title']}")
        content = r.get("content") or r.get("abstract") or ""
        if content: parts.append(content)
        text = "\n".join(parts)
        if text and len(text) > 50:
            key = r.get("doi") or r.get("pmid") or r.get("title","") or text[:50]
            if key not in seen:
                seen.add(key)
                docs.append({"text": text, "title": r.get("title",""), "source": r.get("source","pubmed"),
                             "arxiv_id": r.get("arxiv_id",""), "doi": r.get("doi",""),
                             "year": r.get("year",""), "url": r.get("source_url","")})

    for p in arxiv_papers:
        parts = [f"标题: {p['title']}"]
        if p.get("abstract"): parts.append(p["abstract"])
        text = "\n".join(parts)
        key = p["arxiv_id"]
        if key not in seen and len(text) > 50:
            seen.add(key)
            docs.append({"text": text, "title": p["title"], "source": "arxiv",
                         "arxiv_id": p["arxiv_id"], "year": p.get("year",""),
                         "url": p.get("source_url","")})

    print(f"  Total docs: {len(docs)} (existing={len(existing)}, arxiv={len(arxiv_papers)})")

    print(f"\n[3/3] Building FAISS index with {MODEL_PATH}")
    model = SentenceTransformer(MODEL_PATH)
    dim = model.get_embedding_dimension()
    print(f"  dim={dim}, encoding {len(docs)} docs...")

    texts = [d["text"] for d in docs]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    print(f"  embeddings: {embeddings.shape}")

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))

    faiss_path = out_dir / "index.faiss"
    faiss.write_index(index, str(faiss_path))
    print(f"  FAISS: {faiss_path.stat().st_size/1024/1024:.1f} MB")

    with open(out_dir / "index.pkl", "wb") as f:
        pickle.dump({"docs": docs, "texts": texts}, f)

    with open(out_dir / "rag_corpus.jsonl", "w", encoding="utf-8") as f:
        for i, d in enumerate(docs):
            f.write(json.dumps({"doc_id": i, "title": d.get("title",""), "content": d.get("text",""),
                                "source": d.get("source",""), "arxiv_id": d.get("arxiv_id",""),
                                "doi": d.get("doi",""), "year": d.get("year",""),
                                "url": d.get("url","")}, ensure_ascii=False) + "\n")

    manifest = {"created_at": datetime.now(timezone.utc).isoformat(),
                "total_documents": len(docs), "embedding_model": str(MODEL_PATH),
                "embedding_dim": dim, "faiss_index_type": "IndexFlatIP"}

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # ── Test ──
    print(f"\n{'='*60}")
    print("Testing retrieval...")
    print("=" * 60)
    queries = ["肺炎检测的深度学习方法", "胸部X光片中肺结节的自动识别",
               "胸腔积液在X光中的特征表现", "YOLO模型在医学影像中的应用",
               "chest X-ray pneumonia detection using CNN"]

    for q in queries:
        qvec = model.encode([q], normalize_embeddings=True)
        D, I = index.search(qvec.astype(np.float32), k=3)
        print(f"\n🔍 {q}")
        for rank, (dist, idx) in enumerate(zip(D[0], I[0]), 1):
            d = docs[idx]
            title = d.get("title", "")[:80] or "(no title)"
            print(f"  {rank}. [{dist:.4f}] {title}")

    print(f"\n{'='*60}")
    print(f"✅ DONE! KB: {out_dir}")
    print(f"   {len(docs)} docs, FAISS+jsonl+pkl ready")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()