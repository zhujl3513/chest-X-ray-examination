"""Build unified pneumonia RAG knowledge base v3 — paragraph-level chunking, no thesis.

Improvements over v2:
1. Excludes thesis PDFs (毕业论文/硕士论文/博士论文/学位论文/thesis/dissertation)
2. Paragraph-level chunking: split full text by paragraph boundaries, 500-800 chars/chunk
3. Each chunk embedded separately for better retrieval granularity
4. Full text preserved (not truncated at 4000/8000 chars)
5. Faster: reuses cached metadata from existing KB, no arxiv API calls
"""
from __future__ import annotations

import argparse, json, os, pickle, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

THESIS_KEYWORDS = [
    "毕业论文", "硕士论文", "博士论文", "学位论文",
    "thesis", "dissertation", "毕业设计", "学位",
]

CHUNK_MIN_CHARS = 400
CHUNK_MAX_CHARS = 900
CHUNK_OVERLAP_CHARS = 0


def parse_args():
    p = argparse.ArgumentParser(description="Build unified pneumonia RAG KB v3 (paragraph chunks, no thesis)")
    p.add_argument("--pdf-dir", default=str(PROJECT_ROOT / "knowledge/论文"),
                   help="Curated paper PDF directory (NOT 论文pdf which may contain thesis)")
    p.add_argument("--existing-kb-dir", default=str(PROJECT_ROOT / "knowledge/unified_pneumonia_rag_v2_20260522_0026"),
                   help="Existing KB to load metadata from")
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "knowledge" / f"unified_pneumonia_rag_v3_{datetime.now():%Y%m%d_%H%M}"),
                   help="Output directory")
    p.add_argument("--embed-model", default="BAAI/bge-base-zh-v1.5")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--chunk-min", type=int, default=CHUNK_MIN_CHARS)
    p.add_argument("--chunk-max", type=int, default=CHUNK_MAX_CHARS)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def is_thesis_pdf(filename: str) -> bool:
    fname_lower = filename.lower()
    for kw in THESIS_KEYWORDS:
        if kw.lower() in fname_lower:
            return True
    return False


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


def split_paragraphs(full_text: str, chunk_min: int, chunk_max: int) -> list[str]:
    """Split long text into paragraph-level chunks with clean boundaries.

    Strategy:
    1. Split by double newline (paragraph boundaries)
    2. Group short paragraphs together
    3. Split very long paragraphs at sentence boundaries (。！？)
    4. Each chunk: chunk_min to chunk_max chars
    """
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', full_text) if p.strip()]
    if not paragraphs:
        return []

    chunks = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_max:
            if current and len(current) >= chunk_min:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r'(?<=[。！？.!?])\s*', para)
            sent_chunk = ""
            for sent in sentences:
                s = sent.strip()
                if not s:
                    continue
                if len(sent_chunk) + len(s) + 1 <= chunk_max:
                    sent_chunk = (sent_chunk + " " + s).strip() if sent_chunk else s
                else:
                    if len(sent_chunk) >= chunk_min:
                        chunks.append(sent_chunk)
                    sent_chunk = s
            if sent_chunk:
                if current and len(current) + len(sent_chunk) + 1 <= chunk_max:
                    current = (current + " " + sent_chunk).strip()
                elif len(sent_chunk) >= chunk_min:
                    if current and len(current) >= chunk_min:
                        chunks.append(current.strip())
                    current = sent_chunk
                else:
                    current = (current + " " + sent_chunk).strip() if current else sent_chunk
        elif len(current) + len(para) + 1 <= chunk_max:
            current = (current + "\n" + para).strip() if current else para
        else:
            if current and len(current) >= chunk_min:
                chunks.append(current.strip())
            current = para

    if current and len(current) >= chunk_min:
        chunks.append(current.strip())
    elif current and chunks:
        chunks[-1] = (chunks[-1] + "\n" + current).strip()

    return chunks


def load_existing_corpus(kb_dir: str) -> tuple[list[dict], set[str]]:
    """Load existing records from rag_corpus.jsonl, deduplicate by title."""
    records = []
    seen_titles = set()
    corpus_path = Path(kb_dir) / "rag_corpus.jsonl"
    if corpus_path.exists():
        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    title = rec.get("title", "").strip()
                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        records.append(rec)
                except json.JSONDecodeError:
                    continue
    return records, seen_titles


def main():
    args = parse_args()
    pdf_dir = Path(args.pdf_dir)
    out_dir = Path(args.out_dir)
    existing_kb_dir = Path(args.existing_kb_dir)

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("UNIFIED PNEUMONIA RAG KB BUILDER v3")
    print("Features: paragraph chunks | no thesis PDFs | full text")
    print("=" * 65)

    print(f"\n[1/5] Loading existing KB records...")
    existing_records, seen_titles = load_existing_corpus(str(existing_kb_dir))
    print(f"  Loaded {len(existing_records)} unique records from: {existing_kb_dir.name}")

    print(f"\n[2/5] Scanning curated PDFs (excluding thesis)...")
    curated_pdfs = []
    thesis_skipped = []
    if pdf_dir.exists():
        all_pdfs = sorted([f for f in pdf_dir.iterdir() if f.suffix.lower() == ".pdf"], key=lambda f: f.name)
        for f in all_pdfs:
            if is_thesis_pdf(f.name):
                thesis_skipped.append(f.name)
                continue
            curated_pdfs.append(f)
    print(f"  Curated PDFs: {len(curated_pdfs)}")
    if thesis_skipped:
        print(f"  Skipped thesis PDFs ({len(thesis_skipped)}):")
        for t in thesis_skipped:
            print(f"    ✗ {t}")

    print(f"\n[3/5] Extracting PDF text with paragraph chunking...")
    all_documents = []
    all_metadata = []

    for rec in existing_records:
        content = rec.get("content", "")
        title = rec.get("title", "")
        if not content or len(content) < 50:
            continue
        text = f"标题: {title}\n{content}" if title else content
        chunks = split_paragraphs(text, args.chunk_min, args.chunk_max)
        for i, chunk in enumerate(chunks):
            all_documents.append(chunk)
            all_metadata.append({
                "source": rec.get("source", "existing_kb"),
                "title": title,
                "doi": rec.get("doi", ""),
                "pmid": rec.get("pmid", ""),
                "arxiv_id": rec.get("arxiv_id", ""),
                "year": rec.get("year", ""),
                "url": rec.get("source_url", rec.get("full_text_url", "")),
                "chunk_index": i,
                "total_chunks": len(chunks),
            })
    print(f"  Existing records: {len(existing_records)} docs → {len(all_documents)} chunks")

    n_pdf_chunks_before = len(all_documents)
    if curated_pdfs:
        try:
            import fitz
            has_fitz = True
        except ImportError:
            has_fitz = False
            print("  WARNING: PyMuPDF not installed. pip install PyMuPDF")

        if has_fitz:
            for i, pdf_path in enumerate(curated_pdfs):
                if (i + 1) % 20 == 0:
                    print(f"  ... processed {i+1}/{len(curated_pdfs)} PDFs, {len(all_documents)} chunks total")

                full_text = extract_pdf_text(pdf_path)
                if not full_text or len(full_text) < 200:
                    continue

                title = pdf_path.stem
                arxiv_match = re.match(r"(\d{4}\.\d{4,5})", pdf_path.name)
                arxiv_id = arxiv_match.group(1) if arxiv_match else ""
                if arxiv_id:
                    title_clean = re.sub(r'^\d{4}\.\d{4,5}[v\d]*[\s_]*', '', title)
                    title = title_clean or title

                chunks = split_paragraphs(full_text, args.chunk_min, args.chunk_max)
                for j, chunk in enumerate(chunks):
                    chunk_title = f"{title} [part {j+1}/{len(chunks)}]" if len(chunks) > 1 else title
                    all_documents.append(chunk)
                    all_metadata.append({
                        "source": "curated_pdf",
                        "title": chunk_title,
                        "arxiv_id": arxiv_id,
                        "year": "",
                        "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "",
                        "chunk_index": j,
                        "total_chunks": len(chunks),
                    })

    print(f"  Curated PDFs: {len(curated_pdfs)} files → {len(all_documents) - n_pdf_chunks_before} chunks")
    print(f"  Total documents (chunks): {len(all_documents)}")

    if args.dry_run:
        print("\n[Dry run complete. Would have created {len(all_documents)} chunks.]")
        print("Sample chunks:")
        for i, doc in enumerate(all_documents[:5]):
            print(f"  [{i}] title={all_metadata[i]['title'][:60]}...")
            print(f"      text: {doc[:120]}...")
        return

    print(f"\n[4/5] Computing embeddings ({args.embed_model})...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.embed_model)
    dim = model.get_sentence_embedding_dimension()
    print(f"  Embedding dimension: {dim}")

    embeddings = model.encode(
        all_documents,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    print(f"  Embeddings: {embeddings.shape}")

    print(f"\n[5/5] Building FAISS index and saving...")
    import faiss
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    print(f"  FAISS index: {index.ntotal} vectors, dim={index.d}")

    faiss_path = out_dir / "index.faiss"
    faiss.write_index(index, str(faiss_path))
    print(f"  Saved: {faiss_path} ({faiss_path.stat().st_size/1024/1024:.1f} MB)")

    docs_list = []
    texts_list = []
    for i, (doc_text, meta) in enumerate(zip(all_documents, all_metadata)):
        docs_list.append({
            "text": doc_text,
            "title": meta.get("title", ""),
            "source": meta.get("source", ""),
            "arxiv_id": meta.get("arxiv_id", ""),
            "doi": meta.get("doi", ""),
            "year": meta.get("year", ""),
            "url": meta.get("url", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "total_chunks": meta.get("total_chunks", 1),
        })
        texts_list.append(doc_text)

    store_data = {"docs": docs_list, "texts": texts_list}
    pkl_path = out_dir / "index.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(store_data, f)
    print(f"  Saved: {pkl_path} ({pkl_path.stat().st_size/1024/1024:.1f} MB)")

    corpus_path = out_dir / "rag_corpus.jsonl"
    with open(corpus_path, "w", encoding="utf-8") as f:
        for i, (doc_text, meta) in enumerate(zip(all_documents, all_metadata)):
            record = {
                "doc_id": i,
                "title": meta.get("title", ""),
                "content": doc_text,
                "source": meta.get("source", ""),
                "source_url": meta.get("url", ""),
                "doi": meta.get("doi", ""),
                "pmid": meta.get("pmid", ""),
                "arxiv_id": meta.get("arxiv_id", ""),
                "year": meta.get("year", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "total_chunks": meta.get("total_chunks", 1),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  Saved: {corpus_path} ({corpus_path.stat().st_size/1024/1024:.1f} MB)")

    manifest = {
        "version": "v3",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(all_documents),
        "embedding_model": args.embed_model,
        "embedding_dim": dim,
        "faiss_index_type": "IndexFlatIP",
        "chunking": {
            "method": "paragraph-level",
            "min_chars": args.chunk_min,
            "max_chars": args.chunk_max,
        },
        "sources": {
            "existing_records": len(existing_records),
            "curated_pdfs_processed": len(curated_pdfs),
            "thesis_skipped": len(thesis_skipped),
        },
        "files": {
            "faiss_index": str(faiss_path),
            "store_pkl": str(pkl_path),
            "rag_corpus": str(corpus_path),
        },
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*65}")
    print(f"KB v3 built successfully!")
    print(f"Output: {out_dir}")
    print(f"Documents (chunks): {len(all_documents)}")
    print(f"Chunking: paragraph-level, {args.chunk_min}-{args.chunk_max} chars")
    print(f"Thesis PDFs excluded: {len(thesis_skipped)}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()