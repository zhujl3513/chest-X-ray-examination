"""Fast-build unified pneumonia/X-ray RAG knowledge base.

Uses existing curated records + arxiv search (not 7974 individual API calls).
Builds FAISS index with BGE embeddings.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARXIV_API = "http://export.arxiv.org/api/query"
EMBED_MODEL = "BAAI/bge-base-zh-v1.5"

# ── Step 1: Load existing KB records ───────────────────────────────────

def load_corpus(dirpath: str) -> list[dict]:
    records = []
    corpus = Path(dirpath) / "rag_corpus.jsonl"
    if corpus.exists():
        with open(corpus, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return records


def merge_existing_kbs() -> list[dict]:
    kb_dirs = [
        PROJECT_ROOT / "knowledge" / "pneumonia_literature_kb_1200_20260502",
        PROJECT_ROOT / "knowledge" / "pneumonia_literature_kb_multisource_expanded_20260502",
    ]
    all_records = []
    seen = set()
    for d in kb_dirs:
        records = load_corpus(str(d))
        print(f"  {d.name}: {len(records)} records")
        for r in records:
            key = r.get("doi") or r.get("pmid") or r.get("arxiv_id") or r.get("title", "")
            if key and key not in seen:
                seen.add(key)
                all_records.append(r)
    print(f"  Unique: {len(all_records)}")
    return all_records


# ── Step 2: Search arxiv for pneumonia+X-ray+DL papers ──────────────────

def search_arxiv(query: str, max_results: int = 100, start: int = 0) -> list[dict]:
    params = {
        "search_query": query,
        "start": start,
        "max_results": min(max_results, 100),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "pneumonia-rag-builder/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  Search error: {e}")
        return []

    papers = []
    try:
        root = ET.fromstring(data)
        ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            title = title_el.text.strip() if title_el is not None and title_el.text else ""

            summary_el = entry.find("atom:summary", ns)
            abstract = summary_el.text.strip() if summary_el is not None and summary_el.text else ""

            id_el = entry.find("atom:id", ns)
            url_text = id_el.text.strip() if id_el is not None and id_el.text else ""
            arxiv_id = url_text.split("/abs/")[-1] if "/abs/" in url_text else ""

            pub_el = entry.find("atom:published", ns)
            year = pub_el.text[:4] if pub_el is not None and pub_el.text else ""

            authors = []
            for a in entry.findall("atom:author", ns):
                name_el = a.find("atom:name", ns)
                if name_el is not None and name_el.text:
                    authors.append(name_el.text)

            papers.append({
                "arxiv_id": arxiv_id, "title": title, "abstract": abstract,
                "year": year, "authors": "; ".join(authors[:5]),
                "source_url": f"https://arxiv.org/abs/{arxiv_id}",
            })
    except Exception as e:
        print(f"  Parse error: {e}")

    return papers


def bulk_search_pneumonia_papers() -> list[dict]:
    """Search arxiv for pneumonia+X-ray+DL papers in multiple batches."""
    queries = [
        '(pneumonia OR "chest x-ray" OR "chest radiograph" OR CXR) AND ("deep learning" OR CNN OR transformer OR YOLO OR detection)',
        '(pulmonary OR lung OR pleural OR nodule) AND (radiograph OR "x-ray" OR CT) AND ("deep learning" OR segmentation OR classification)',
    ]
    all_papers = []
    seen_ids = set()
    for q in queries:
        print(f'  Query: "{q[:80]}..."')
        for start in [0, 100]:
            papers = search_arxiv(f"all:{q}", max_results=100, start=start)
            new_count = 0
            for p in papers:
                if p["arxiv_id"] not in seen_ids:
                    seen_ids.add(p["arxiv_id"])
                    all_papers.append(p)
                    new_count += 1
            print(f"    start={start}: got {len(papers)}, new={new_count}")
            time.sleep(3)
    print(f"  Total arxiv search results: {len(all_papers)}")
    return all_papers


# ── Step 3: Match with local PDFs ───────────────────────────────────────

def match_local_pdfs(papers: list[dict], pdf_dir: Path) -> dict[str, Path]:
    pdf_map = {}
    pdf_files = {f.name: f for f in pdf_dir.iterdir() if f.suffix.lower() == ".pdf"}
    curated_dir = PROJECT_ROOT / "knowledge" / "论文"
    if curated_dir.exists():
        for f in curated_dir.iterdir():
            if f.suffix.lower() == ".pdf":
                pdf_files[f.name] = f

    for p in papers:
        aid = p["arxiv_id"]
        for fname, fpath in pdf_files.items():
            if fname.startswith(aid):
                pdf_map[aid] = fpath
                break
    print(f"  Matched {len(pdf_map)}/{len(papers)} papers to local PDFs")
    return pdf_map


# ── Step 4: Build documents ────────────────────────────────────────────

def build_docs(existing: list[dict], arxiv_papers: list[dict], pdf_map: dict[str, Path]) -> list[dict]:
    docs = []
    seen_keys = set()

    for r in existing:
        text_parts = []
        title = r.get("title", "")
        if title:
            text_parts.append(f"标题: {title}")
        content = r.get("content", r.get("abstract", ""))
        if content:
            text_parts.append(content)
        text = "\n".join(text_parts)
        if text and len(text) > 50:
            key = r.get("doi") or r.get("pmid") or r.get("arxiv_id") or title or text[:50]
            if key not in seen_keys:
                seen_keys.add(key)
                docs.append({
                    "text": text,
                    "title": title,
                    "source": r.get("source", "pubmed"),
                    "arxiv_id": r.get("arxiv_id", ""),
                    "doi": r.get("doi", ""),
                    "year": r.get("year", ""),
                    "url": r.get("source_url", r.get("full_text_url", "")),
                })

    for p in arxiv_papers:
        aid = p["arxiv_id"]
        title = p["title"]
        text_parts = [f"标题: {title}"]
        if p.get("abstract"):
            text_parts.append(p["abstract"])
        if aid in pdf_map:
            text_parts.append(f"[本地全文可用: {pdf_map[aid].name}]")

        text = "\n".join(text_parts)
        key = aid or title
        if key not in seen_keys:
            seen_keys.add(key)
            docs.append({
                "text": text,
                "title": title,
                "source": "arxiv",
                "arxiv_id": aid,
                "year": p.get("year", ""),
                "url": p.get("source_url", ""),
                "has_pdf": aid in pdf_map,
            })

    return docs


# ── Step 5: Embed and build FAISS ──────────────────────────────────────

def build_faiss(docs: list[dict], out_dir: Path) -> None:
    texts = [d["text"] for d in docs]
    print(f"\n  Loading {EMBED_MODEL}...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()
    print(f"  dim={dim}")

    batch_size = min(64, len(texts))
    print(f"  Encoding {len(texts)} docs (batch={batch_size})...")
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    print(f"  embeddings: {embeddings.shape}")

    import faiss
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))

    faiss_path = out_dir / "index.faiss"
    faiss.write_index(index, str(faiss_path))
    size_mb = faiss_path.stat().st_size / 1024 / 1024
    print(f"  FAISS: {size_mb:.1f} MB, {index.ntotal} vectors")

    pkl_data = {"docs": docs, "texts": texts}
    pkl_path = out_dir / "index.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(pkl_data, f)
    print(f"  PKL: {pkl_path.stat().st_size / 1024 / 1024:.1f} MB")

    corpus_path = out_dir / "rag_corpus.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for i, d in enumerate(docs):
            rec = {"doc_id": i, "title": d["title"], "content": d["text"],
                   "source": d["source"], "arxiv_id": d["arxiv_id"],
                   "doi": d["doi"], "year": d["year"], "url": d["url"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Corpus: {corpus_path.stat().st_size / 1024 / 1024:.1f} MB")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(docs),
        "embedding_model": EMBED_MODEL,
        "embedding_dim": dim,
        "faiss_index_type": "IndexFlatIP",
        "files": {"faiss": "index.faiss", "store": "index.pkl", "corpus": "rag_corpus.jsonl"},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    with open(out_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(f"""# Unified Pneumonia/X-Ray RAG Knowledge Base

- **Documents**: {len(docs)}
- **Model**: {EMBED_MODEL} ({dim}d)
- **Index**: FAISS IndexFlatIP

## Usage
```python
from sentence_transformers import SentenceTransformer
import faiss, pickle
model = SentenceTransformer("{EMBED_MODEL}")
index = faiss.read_index("index.faiss")
data = pickle.load(open("index.pkl", "rb"))
qvec = model.encode(["肺炎检测"], normalize_embeddings=True)
D, I = index.search(qvec.astype("float32"), k=5)
for i, idx in enumerate(I[0]):
    print(data["docs"][idx]["title"])
```
""")


# ── 测试检索 ──────────────────────────────────────────────────────────

def test_search(out_dir: Path):
    print(f"\n{'='*60}")
    print("Testing retrieval...")
    print(f"{'='*60}")

    from sentence_transformers import SentenceTransformer
    import faiss

    model = SentenceTransformer(EMBED_MODEL)
    index = faiss.read_index(str(out_dir / "index.faiss"))
    data = pickle.load(open(out_dir / "index.pkl", "rb"))
    docs = data["docs"]

    queries = [
        "肺炎检测的深度学习方法",
        "胸部X光片中肺结节的自动识别",
        "胸腔积液在X光中的特征表现",
        "YOLO模型在医学影像中的应用",
        "chest X-ray pneumonia detection using CNN",
    ]

    for q in queries:
        qvec = model.encode([q], normalize_embeddings=True)
        D, I = index.search(qvec.astype(np.float32), k=3)
        print(f"\n🔍 Query: {q}")
        for rank, (dist, idx) in enumerate(zip(D[0], I[0]), 1):
            d = docs[idx]
            title = d["title"][:80] if d["title"] else "(no title)"
            print(f"  {rank}. [{dist:.4f}] {title}")
            print(f"     source={d.get('source','?')} year={d.get('year','?')}")


# ── Main ────────────────────────────────────────────────────────────────

def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = PROJECT_ROOT / "knowledge" / f"unified_pneumonia_rag_{timestamp}"

    print("=" * 60)
    print("Building Unified Pneumonia/X-Ray RAG Knowledge Base")
    print("=" * 60)

    print(f"\n[1/4] Loading existing KB records...")
    existing = merge_existing_kbs()

    print(f"\n[2/4] Searching arxiv for pneumonia+X-ray+DL papers...")
    arxiv_papers = bulk_search_pneumonia_papers()

    print(f"\n[3/4] Matching with local PDFs...")
    pdf_dir = PROJECT_ROOT / "论文pdf"
    pdf_map = match_local_pdfs(arxiv_papers, pdf_dir)

    print(f"\n  Building document list...")
    docs = build_docs(existing, arxiv_papers, pdf_map)
    print(f"  Total documents: {len(docs)}")
    print(f"    From existing KB: {len([d for d in docs if d['source'] != 'arxiv'])}")
    print(f"    From arxiv search: {len([d for d in docs if d['source'] == 'arxiv'])}")
    print(f"    With local PDF: {len([d for d in docs if d.get('has_pdf')])}")

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[4/4] Building FAISS index → {out_dir.name}")
    build_faiss(docs, out_dir)

    test_search(out_dir)

    print(f"\n{'='*60}")
    print(f"✅ Done! KB saved to: {out_dir}")
    print(f"   {len(docs)} documents, FAISS + jsonl + pkl")
    print(f"{'='*60}")
    return out_dir


if __name__ == "__main__":
    main()