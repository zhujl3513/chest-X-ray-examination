"""Build FAISS knowledge base from PDF papers in 论文pdf directory.

Steps:
1. Quick-scan PDF titles/abstracts (first 2 pages) to filter relevant papers
2. Extract full text from filtered PDFs
3. Chunk text with overlap
4. Embed with local BGE model
5. Build FAISS index
6. Save to knowledge/ directory

Compatible with rag_inference_qwen.py for retrieval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RELEVANCE_KEYWORDS_EN = [
    "pneumonia", "pneumonic", "pulmonary", "lung", "pleural",
    "consolidation", "atelectasis", "pneumothorax", "effusion",
    "nodule", "mass", "infiltrate", "infiltration", "opacity",
    "tuberculosis", "covid", "chest x-ray", "chest xray",
    "chest radiograph", "radiograph", "cxr", "computed tomography",
    "chest ct", "radiology", "medical image", "imaging",
    "deep learning", "neural network", "convolutional", "transformer",
    "detection", "diagnosis", "classification", "segmentation",
    "localization", "screening", "yolo", "detr", "faster r-cnn",
    "retinanet", "efficientdet", "vision transformer", "vit",
    "object detection", "computer aided diagnosis", "cad",
    "report generation", "x-ray", "xray",
]

RELEVANCE_KEYWORDS_ZH = [
    "肺炎", "肺", "胸", "胸腔", "胸膜", "结节", "实变", "渗出",
    "肺不张", "气胸", "积液", "水肿", "检测", "诊断", "分类",
    "分割", "定位", "筛查", "模型", "深度学习", "神经网络",
    "胸片", "胸部x", "胸部 x", "胸部ct", "医学影像", "放射",
    "影像学", "计算机辅助", "辅助诊断", "卷积", "transformer",
    "yolo", "detr", "目标检测",
]

MIN_RELEVANCE_HITS = 3
MAX_PDFS_TO_PROCESS = 2000
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
MIN_CHUNK_LENGTH = 60
EMBED_BATCH_SIZE = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS knowledge base from PDF papers.")
    parser.add_argument("--pdf-dir", default=str(PROJECT_ROOT / "论文pdf"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "knowledge"))
    parser.add_argument("--db-name", default="medical_rag_faiss_db_bge_zh_v1_5")
    parser.add_argument("--embed-model", default="E:/bge-base-zh-v1.5")
    parser.add_argument("--max-pdfs", type=int, default=MAX_PDFS_TO_PROCESS)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--min-chunk-length", type=int, default=MIN_CHUNK_LENGTH)
    parser.add_argument("--batch-size", type=int, default=EMBED_BATCH_SIZE)
    parser.add_argument("--min-relevance-hits", type=int, default=MIN_RELEVANCE_HITS)
    parser.add_argument("--skip-scan", action="store_true", help="Skip relevance scan, process all PDFs.")
    parser.add_argument("--scan-only", action="store_true", help="Only scan titles, don't build index.")
    parser.add_argument("--rebuild", action="store_true", help="Delete existing DB before building.")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\x00", " ").splitlines()]
    compact = " ".join(line for line in lines if line)
    compact = re.sub(r"\s+", " ", compact)
    return compact.strip()


def chunk_text(text: str, chunk_size: int, chunk_overlap: int, min_length: int) -> list[str]:
    clean = normalize_text(text)
    if len(clean) < min_length:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        chunk = clean[start:end].strip()
        if len(chunk) >= min_length:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def count_keyword_hits(text: str) -> int:
    text_lower = text.lower()
    hits = 0
    for kw in RELEVANCE_KEYWORDS_EN:
        if kw.lower() in text_lower:
            hits += 1
    for kw in RELEVANCE_KEYWORDS_ZH:
        if kw in text:
            hits += 1
    return hits


def extract_title_abstract(pdf_path: Path, max_pages: int = 2) -> str:
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            text_parts = []
            for i, page in enumerate(pdf.pages[:max_pages]):
                t = page.extract_text()
                if t:
                    text_parts.append(t)
            return "\n".join(text_parts)
    except Exception:
        return ""


def extract_full_text(pdf_path: Path) -> str:
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            text_parts = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
            return "\n".join(text_parts)
    except Exception:
        return ""


def extract_arxiv_id(filename: str) -> str | None:
    m = re.match(r"(\d{4}\.\d{4,5})", filename)
    return m.group(1) if m else None


def scan_pdfs(pdf_dir: Path, args: argparse.Namespace) -> tuple[list[Path], dict[str, dict]]:
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    print(f"扫描目录: {pdf_dir}")
    print(f"总PDF数量: {len(pdf_files)}")

    relevant: list[Path] = []
    scan_records: dict[str, dict] = {}

    for i, pdf_path in enumerate(pdf_files):
        if (i + 1) % 200 == 0:
            print(f"  扫描进度: {i + 1}/{len(pdf_files)}, 已筛选 {len(relevant)} 篇相关论文")

        title_abstract = extract_title_abstract(pdf_path)
        if not title_abstract:
            continue

        hits = count_keyword_hits(title_abstract)
        arxiv_id = extract_arxiv_id(pdf_path.name)

        record = {
            "filename": pdf_path.name,
            "arxiv_id": arxiv_id,
            "hits": hits,
            "preview": normalize_text(title_abstract)[:300],
            "size_mb": round(pdf_path.stat().st_size / (1024 * 1024), 2),
        }
        scan_records[pdf_path.name] = record

        if hits >= args.min_relevance_hits:
            relevant.append(pdf_path)

        if len(relevant) >= args.max_pdfs:
            print(f"  已达到最大处理数量 {args.max_pdfs}，停止扫描")
            break

    relevant.sort(key=lambda p: scan_records.get(p.name, {}).get("hits", 0), reverse=True)
    print(f"扫描完成: 筛选出 {len(relevant)} 篇相关论文 (关键词命中 >= {args.min_relevance_hits})")
    return relevant, scan_records


def build_knowledge_base(
    relevant_pdfs: list[Path],
    scan_records: dict[str, dict],
    args: argparse.Namespace,
) -> Path:
    from langchain_community.vectorstores import FAISS
    from sentence_transformers import SentenceTransformer

    print(f"\n加载嵌入模型: {args.embed_model}")
    embed_model = SentenceTransformer(args.embed_model)

    db_path = Path(args.out_dir) / args.db_name
    if args.rebuild and db_path.exists():
        shutil.rmtree(db_path)
        print(f"已删除旧知识库: {db_path}")
    db_path.mkdir(parents=True, exist_ok=True)

    all_texts: list[str] = []
    all_metadatas: list[dict[str, Any]] = []
    pdf_manifest: list[dict[str, Any]] = []

    print(f"\n提取全文并分块 (共 {len(relevant_pdfs)} 篇)...")
    processed = 0
    skipped_empty = 0

    for i, pdf_path in enumerate(relevant_pdfs):
        if (i + 1) % 50 == 0:
            print(f"  提取进度: {i + 1}/{len(relevant_pdfs)}, 已生成 {len(all_texts)} 个文本块")

        full_text = extract_full_text(pdf_path)
        if not full_text or len(full_text.strip()) < args.min_chunk_length:
            skipped_empty += 1
            continue

        record = scan_records.get(pdf_path.name, {})
        chunks = chunk_text(full_text, args.chunk_size, args.chunk_overlap, args.min_chunk_length)

        source_name = pdf_path.stem
        arxiv_id = record.get("arxiv_id", "")

        for chunk_idx, chunk in enumerate(chunks, start=1):
            all_texts.append(f"[来源: {source_name}]\n{chunk}")
            all_metadatas.append({
                "source": str(pdf_path),
                "filename": pdf_path.name,
                "arxiv_id": arxiv_id or "",
                "chunk": str(chunk_idx),
                "total_chunks": str(len(chunks)),
            })

        processed += 1
        pdf_manifest.append({
            "filename": pdf_path.name,
            "arxiv_id": arxiv_id,
            "chunks": len(chunks),
            "hits": record.get("hits", 0),
            "preview": record.get("preview", ""),
        })

    print(f"\n提取完成: 成功 {processed} 篇, 空文本跳过 {skipped_empty} 篇")
    print(f"总文本块: {len(all_texts)}")

    if not all_texts:
        raise RuntimeError("没有提取到任何有效文本，无法构建知识库。")

    import torch

    class LocalBGE:
        def __init__(self, model):
            self._model = model

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            embeddings = self._model.encode(
                texts,
                batch_size=args.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return embeddings.tolist()

        def embed_query(self, text: str) -> list[float]:
            embedding = self._model.encode(
                [text],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return embedding[0].tolist()

    print(f"\n构建FAISS向量索引 (嵌入维度: {embed_model.get_sentence_embedding_dimension()})...")
    local_bge = LocalBGE(embed_model)
    vectorstore = FAISS.from_texts(
        texts=all_texts,
        embedding=local_bge,
        metadatas=all_metadatas,
    )
    vectorstore.save_local(str(db_path))

    manifest_path = db_path / "build_manifest.json"
    manifest = {
        "build_time": datetime.now().isoformat(),
        "pdf_dir": str(Path(args.pdf_dir).resolve()),
        "total_pdfs_scanned": len(scan_records),
        "relevant_pdfs": len(relevant_pdfs),
        "processed_pdfs": processed,
        "skipped_empty": skipped_empty,
        "total_chunks": len(all_texts),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "embed_model": args.embed_model,
        "embed_dim": int(embed_model.get_sentence_embedding_dimension()),
        "pdf_manifest": pdf_manifest,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"构建清单已保存: {manifest_path}")

    return db_path


def verify_kb(db_path: Path, args: argparse.Namespace) -> None:
    from langchain_community.vectorstores import FAISS
    from sentence_transformers import SentenceTransformer

    print(f"\n验证知识库: {db_path}")
    embed_model = SentenceTransformer(args.embed_model)
    vectorstore = FAISS.load_local(str(db_path), embed_model, allow_dangerous_deserialization=True)

    test_queries = [
        "肺炎的胸部X线影像学表现",
        "YOLO目标检测在医学影像中的应用",
        "chest X-ray pneumonia detection deep learning",
        "肺结节检测算法",
        "胸部CT影像分割方法",
    ]

    for query in test_queries:
        docs = vectorstore.similarity_search(query, k=2)
        print(f"\n查询: {query}")
        for j, doc in enumerate(docs, 1):
            preview = doc.page_content[:150].replace("\n", " ")
            print(f"  #{j}: {preview}...")
    print("\n验证完成!")


def main() -> None:
    args = parse_args()
    pdf_dir = Path(args.pdf_dir)

    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF目录不存在: {pdf_dir}")

    t0 = time.time()

    if args.skip_scan:
        print("跳过相关性扫描, 处理所有PDF...")
        pdf_files = sorted(pdf_dir.glob("*.pdf"))[:args.max_pdfs]
        scan_records = {}
        for p in pdf_files:
            scan_records[p.name] = {"filename": p.name, "hits": args.min_relevance_hits, "preview": ""}
    else:
        relevant_pdfs, scan_records = scan_pdfs(pdf_dir, args)
        if args.scan_only:
            scan_out = Path(args.out_dir) / f"pdf_scan_{datetime.now():%Y%m%d_%H%M}.json"
            scan_out.write_text(json.dumps(scan_records, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"扫描结果已保存: {scan_out}")
            return
        pdf_files = relevant_pdfs

    db_path = build_knowledge_base(pdf_files, scan_records, args)
    verify_kb(db_path, args)

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f} 秒 ({elapsed / 60:.1f} 分钟)")
    print(f"知识库路径: {db_path}")


if __name__ == "__main__":
    main()