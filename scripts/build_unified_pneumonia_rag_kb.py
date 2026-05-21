"""Build unified pneumonia/X-ray RAG knowledge base from PDFs and existing corpora.

Steps:
1. Collect existing rag_corpus.jsonl records from prior KB builds
2. Scan 论文pdf/ for pneumonia/X-ray relevant arxiv papers via arxiv API
3. Extract full text from filtered PDFs (open-access only)
4. Embed all texts with BGE and build FAISS index
5. Save as unified self-contained knowledge base
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
import xml.etree.ElementTree as ET
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PNEUMONIA_KEYWORDS = [
    "pneumonia", "pneumonic", "pulmonary", "lung", "pleural", "consolidation",
    "atelectasis", "pneumothorax", "effusion", "edema", "nodule", "mass",
    "infiltrate", "infiltration", "opacity", "tuberculosis", "covid",
    "肺炎", "肺", "胸", "胸腔", "胸膜", "结节", "实变", "渗出",
    "肺不张", "气胸", "积液", "水肿",
]

XRAY_KEYWORDS = [
    "chest x-ray", "chest xray", "chest radiograph", "radiograph", "cxr",
    "x-ray", "xray", "computed tomography", "chest ct", " radiology",
    "medical image", " imaging", "胸片", "胸部x", "胸部 x", "胸部ct",
    "医学影像", "放射",
]

DETECTION_KEYWORDS = [
    "deep learning", "machine learning", "neural network", "convolutional",
    "transformer", "detection", "diagnosis", "classification", "segmentation",
    "localization", "localisation", "screening", "yolo", "detr", "faster r-cnn",
    "retinanet", "efficientdet", "vision transformer", "vit",
    "深度学习", "检测", "诊断", "分类", "分割", "定位", "筛查", "模型",
]

ARXIV_API = "http://export.arxiv.org/api/query"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified pneumonia RAG knowledge base.")
    parser.add_argument("--pdf-dir", default=str(PROJECT_ROOT / "论文pdf"),
                        help="Directory containing arxiv PDFs.")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "knowledge" / f"unified_pneumonia_rag_{datetime.now():%Y%m%d_%H%M}"),
                        help="Output directory.")
    parser.add_argument("--existing-kb-dirs", nargs="*", default=[
        str(PROJECT_ROOT / "knowledge" / "pneumonia_literature_kb_1200_20260502"),
        str(PROJECT_ROOT / "knowledge" / "pneumonia_literature_kb_multisource_expanded_20260502"),
    ], help="Existing KB directories to merge.")
    parser.add_argument("--curated-pdf-dir", default=str(PROJECT_ROOT / "knowledge" / "论文"),
                        help="Curated pneumonia paper directory.")
    parser.add_argument("--embed-model", default="BAAI/bge-base-zh-v1.5",
                        help="Sentence-transformers embedding model.")
    parser.add_argument("--max-pdfs", type=int, default=500,
                        help="Max PDFs to process from pdf-dir.")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Embedding batch size.")
    parser.add_argument("--arxiv-delay", type=float, default=3.0,
                        help="Seconds between arxiv API calls.")
    parser.add_argument("--skip-pdf-extract", action="store_true",
                        help="Skip PDF text extraction (metadata only).")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def extract_arxiv_id(filename: str) -> str | None:
    m = re.match(r"(\d{4}\.\d{4,5})", filename)
    return m.group(1) if m else None


def is_pneumonia_xray_paper(title: str, abstract: str) -> bool:
    text = f" {title} {abstract} ".lower()
    has_pneu = any(kw in text for kw in PNEUMONIA_KEYWORDS)
    has_xray = any(kw in text for kw in XRAY_KEYWORDS)
    has_detect = any(kw in text for kw in DETECTION_KEYWORDS)
    return has_pneu and (has_xray or has_detect)


def query_arxiv_metadata(arxiv_id: str, timeout: int = 30) -> dict[str, str] | None:
    params = {"id_list": arxiv_id, "max_results": 1}
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "pneumonia-rag-builder/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    try:
        root = ET.fromstring(data)
        ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        entry = root.find("atom:entry", ns)
        if entry is None:
            return None
        title = entry.find("atom:title", ns)
        title = title.text.strip() if title is not None and title.text else ""
        summary = entry.find("atom:summary", ns)
        summary = summary.text.strip() if summary is not None and summary.text else ""
        published = entry.find("atom:published", ns)
        year = published.text[:4] if published is not None and published.text else ""
        authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)
                   if a.find("atom:name", ns) is not None]
        cats = [c.get("term", "") for c in entry.findall("atom:category", ns)]
        return {
            "arxiv_id": arxiv_id,
            "title": title,
            "abstract": summary,
            "year": year,
            "authors": "; ".join(authors[:5]),
            "categories": "; ".join(cats[:5]),
            "source_url": f"https://arxiv.org/abs/{arxiv_id}",
        }
    except Exception:
        return None


def extract_pdf_text(pdf_path: Path) -> str:
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        text_parts = []
        for page in doc:
            t = page.get_text()
            if t.strip():
                text_parts.append(t.strip())
        doc.close()
        return "\n\n".join(text_parts)
    except ImportError:
        pass
    try:
        from pdfminer.high_level import extract_text
        return extract_text(str(pdf_path))
    except ImportError:
        pass
    return ""


def load_existing_corpus(kb_dir: str) -> list[dict]:
    records = []
    corpus_path = Path(kb_dir) / "rag_corpus.jsonl"
    if corpus_path.exists():
        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return records


def build_document_text(record: dict) -> str:
    parts = []
    if record.get("title"):
        parts.append(f"标题: {record['title']}")
    if record.get("content"):
        parts.append(record["content"])
    elif record.get("abstract"):
        parts.append(f"摘要: {record['abstract']}")
    return "\n".join(parts)


def main() -> None:
    args = parse_args()
    pdf_dir = Path(args.pdf_dir)
    out_dir = Path(args.out_dir)
    curated_dir = Path(args.curated_pdf_dir)

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading existing corpus records...")
    existing_records: list[dict] = []
    seen_ids: set[str] = set()
    for kb_dir in args.existing_kb_dirs:
        records = load_existing_corpus(kb_dir)
        print(f"  {kb_dir}: {len(records)} records")
        for r in records:
            rid = r.get("doi") or r.get("pmid") or r.get("arxiv_id") or r.get("title", "")
            if rid not in seen_ids:
                seen_ids.add(rid)
                existing_records.append(r)
    print(f"  Total unique existing records: {len(existing_records)}")

    print(f"\n[2/5] Discovering PDFs and filtering by arxiv metadata...")
    pdf_files = sorted(
        [f for f in pdf_dir.iterdir() if f.suffix.lower() == ".pdf"],
        key=lambda f: f.name,
    )
    print(f"  Total PDFs in pdf_dir: {len(pdf_files)}")

    all_arxiv_ids: set[str] = set()
    for f in pdf_files:
        aid = extract_arxiv_id(f.name)
        if aid:
            all_arxiv_ids.add(aid)

    curated_pdfs: list[Path] = []
    if curated_dir.exists():
        curated_pdfs = sorted(
            [f for f in curated_dir.iterdir() if f.suffix.lower() == ".pdf"],
            key=lambda f: f.name,
        )
        print(f"  Curated PDFs in knowledge/论文/: {len(curated_pdfs)}")
        for f in curated_pdfs:
            aid = extract_arxiv_id(f.name)
            if aid:
                all_arxiv_ids.add(aid)

    arxiv_ids_list = sorted(all_arxiv_ids)
    print(f"  Unique arxiv IDs to check: {len(arxiv_ids_list)}")

    matched_papers: list[dict] = []
    pdf_paths_for_extraction: list[Path] = []
    checked = 0

    for aid in arxiv_ids_list[:args.max_pdfs]:
        if checked > 0 and checked % 50 == 0:
            print(f"  ... checked {checked}/{min(len(arxiv_ids_list), args.max_pdfs)}, matched {len(matched_papers)}")
        checked += 1

        if args.dry_run and checked > 10:
            break

        meta = query_arxiv_metadata(aid)
        if meta is None:
            continue

        if is_pneumonia_xray_paper(meta["title"], meta["abstract"]):
            matched_papers.append(meta)
            pdf_name = f"{aid}"
            for f in pdf_files:
                if f.name.startswith(pdf_name):
                    pdf_paths_for_extraction.append(f)
                    break
            else:
                for f in curated_pdfs:
                    if f.name.startswith(pdf_name):
                        pdf_paths_for_extraction.append(f)
                        break

        if not args.dry_run:
            time.sleep(args.arxiv_delay)

    print(f"  Matched pneumonia/X-ray papers: {len(matched_papers)}")

    print(f"\n[3/5] Extracting PDF text...")
    pdf_texts: dict[str, str] = {}
    if not args.skip_pdf_extract and not args.dry_run:
        try:
            import fitz
            has_fitz = True
        except ImportError:
            has_fitz = False
            print("  WARNING: PyMuPDF not installed. Install with: pip install PyMuPDF")

        if has_fitz:
            for i, pdf_path in enumerate(pdf_paths_for_extraction):
                if (i + 1) % 20 == 0:
                    print(f"  ... extracted {i+1}/{len(pdf_paths_for_extraction)}")
                text = extract_pdf_text(pdf_path)
                if text and len(text) > 200:
                    aid = extract_arxiv_id(pdf_path.name)
                    if aid:
                        pdf_texts[aid] = text[:8000]
            print(f"  Successfully extracted text from {len(pdf_texts)} PDFs")

    print(f"\n[4/5] Building documents and embeddings...")
    documents: list[str] = []
    doc_meta: list[dict] = []

    for rec in existing_records:
        text = build_document_text(rec)
        if text and len(text) > 50:
            documents.append(text)
            doc_meta.append({
                "source": rec.get("source", "existing_kb"),
                "title": rec.get("title", ""),
                "doi": rec.get("doi", ""),
                "pmid": rec.get("pmid", ""),
                "arxiv_id": rec.get("arxiv_id", ""),
                "year": rec.get("year", ""),
                "url": rec.get("source_url", rec.get("full_text_url", "")),
            })

    for paper in matched_papers:
        aid = paper["arxiv_id"]
        text_parts = [f"标题: {paper['title']}"]
        if paper.get("abstract"):
            text_parts.append(f"摘要: {paper['abstract']}")
        if aid in pdf_texts:
            text_parts.append(f"全文摘要: {pdf_texts[aid][:4000]}")
        text = "\n".join(text_parts)
        documents.append(text)
        doc_meta.append({
            "source": "arxiv",
            "title": paper["title"],
            "arxiv_id": aid,
            "year": paper.get("year", ""),
            "url": paper.get("source_url", ""),
            "authors": paper.get("authors", ""),
            "has_fulltext": aid in pdf_texts,
        })

    for pdf_path in curated_pdfs:
        aid = extract_arxiv_id(pdf_path.name)
        if aid and aid in pdf_texts and aid not in {p["arxiv_id"] for p in matched_papers}:
            text = f"[全文文献] {pdf_texts[aid][:4000]}"
            documents.append(text)
            doc_meta.append({
                "source": "curated_pdf",
                "arxiv_id": aid,
                "has_fulltext": True,
            })

    print(f"  Total documents: {len(documents)}")

    if args.dry_run:
        print("\n[Dry run complete]")
        return

    print(f"  Loading embedding model: {args.embed_model}")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.embed_model)
    dim = model.get_sentence_embedding_dimension()
    print(f"  Embedding dimension: {dim}")

    print(f"  Computing embeddings (batch_size={args.batch_size})...")
    embeddings = model.encode(
        documents,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    print(f"  Embeddings shape: {embeddings.shape}")

    print(f"\n[5/5] Building FAISS index and saving...")
    import faiss
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    print(f"  FAISS index: {index.ntotal} vectors, dim={index.d}")

    faiss_path = out_dir / "index.faiss"
    faiss.write_index(index, str(faiss_path))
    print(f"  Saved FAISS index: {faiss_path} ({faiss_path.stat().st_size / 1024 / 1024:.1f} MB)")

    ids = list(range(len(documents)))
    texts_store = dict(zip(ids, documents))

    store_data = (ids, texts_store, doc_meta)
    pkl_path = out_dir / "index.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(store_data, f)
    print(f"  Saved store: {pkl_path} ({pkl_path.stat().st_size / 1024 / 1024:.1f} MB)")

    corpus_path = out_dir / "rag_corpus.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for i, text in enumerate(documents):
            meta = doc_meta[i] if i < len(doc_meta) else {}
            record = {
                "doc_id": i,
                "title": meta.get("title", ""),
                "content": text,
                "source": meta.get("source", ""),
                "source_url": meta.get("url", ""),
                "doi": meta.get("doi", ""),
                "pmid": meta.get("pmid", ""),
                "arxiv_id": meta.get("arxiv_id", ""),
                "year": meta.get("year", ""),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved corpus: {corpus_path} ({corpus_path.stat().st_size / 1024 / 1024:.1f} MB)")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(documents),
        "embedding_model": args.embed_model,
        "embedding_dim": dim,
        "faiss_index_type": "IndexFlatIP",
        "sources": {
            "existing_records": len(existing_records),
            "arxiv_matched": len(matched_papers),
            "pdfs_with_fulltext": len(pdf_texts),
        },
        "files": {
            "faiss_index": str(faiss_path),
            "store_pkl": str(pkl_path),
            "rag_corpus": str(corpus_path),
        },
        "usage": (
            "检索时使用: from sentence_transformers import SentenceTransformer; "
            "model = SentenceTransformer('{embed_model}'); "
            "import faiss; import pickle; "
            "index = faiss.read_index('index.faiss'); "
            "ids, texts, meta = pickle.load(open('index.pkl','rb')); "
            "query_vec = model.encode(['查询文本'], normalize_embeddings=True); "
            "D, I = index.search(query_vec.astype('float32'), k=5)"
        ).format(embed_model=args.embed_model),
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"  Saved manifest: {manifest_path}")

    readme_path = out_dir / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(f"""# Unified Pneumonia/X-Ray RAG Knowledge Base

- **Created**: {manifest['created_at']}
- **Documents**: {len(documents)}
- **Embedding Model**: {args.embed_model} ({dim}d)
- **FAISS Index**: IndexFlatIP (cosine similarity via normalized embeddings)

## Files
- `index.faiss` - FAISS vector index
- `index.pkl` - Document texts and metadata (pickle)
- `rag_corpus.jsonl` - Full corpus in JSONL format
- `manifest.json` - Build metadata

## Quick Start
```python
from sentence_transformers import SentenceTransformer
import faiss, pickle, numpy as np

model = SentenceTransformer("{args.embed_model}")
index = faiss.read_index("index.faiss")
ids, texts, meta = pickle.load(open("index.pkl", "rb"))

query = "肺炎检测的深度学习方法"
query_vec = model.encode([query], normalize_embeddings=True)
D, I = index.search(query_vec.astype(np.float32), k=5)

for i, (dist, idx) in enumerate(zip(D[0], I[0])):
    print(f"Result {{i+1}} (score={{dist:.4f}}):")
    print(texts[idx][:300])
    print("---")
```
""")
    print(f"  Saved README: {readme_path}")

    print(f"\n{'='*60}")
    print(f"Knowledge base built successfully!")
    print(f"Output: {out_dir}")
    print(f"Documents: {len(documents)}")
    print(f"FAISS size: {faiss_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()