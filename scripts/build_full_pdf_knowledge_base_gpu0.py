#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全量PDF论文知识库构建脚本 — 多模型嵌入版 (v2 — 断点续传).

处理流程:
1. 逐页扫描所有8537篇PDF（仅第一页标题+摘要），智能筛选相关论文
2. 对相关论文提取全文，分块保存
3. 使用多个嵌入模型分别构建FAISS向量索引
4. 全部在GPU0上完成

支持的嵌入模型:
- E:/bge-base-zh-v1.5 (中文+英文，768维)
- E:/m3e-base (中文，768维)
- E:/Bio_ClinicalBERT(1) (医学英文，768维)
- E:/nlp_corom_sentence-embedding_chinese-base (中文，768维)

断点续传:
- 扫描结果保存到 scan_result.json
- 提取结果保存到 extracted_chunks.json
- 每个模型的FAISS索引独立保存
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
import torch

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
    "pleural effusion", "pneumothorax", "cardiomegaly",
    "atelectasis", "consolidation", "edema",
    "lesion", "abnormality", "pathology", "disease",
    "thoracic", "respiratory", "bronchial", "trachea",
    "mediastinal", "hilum", "hilar", "rib",
    "fracture", "cardiothoracic", "diaphragm",
    "sensitivity", "specificity", "auc", "roc",
    "f1 score", "precision", "recall",
    "annotation", "dataset", "benchmark",
    "transfer learning", "fine-tuning", "pretrained",
    "multimodal", "vision language",
]

RELEVANCE_KEYWORDS_ZH = [
    "肺炎", "肺", "胸", "胸腔", "胸膜", "结节", "实变", "渗出",
    "肺不张", "气胸", "积液", "水肿", "检测", "诊断", "分类",
    "分割", "定位", "筛查", "模型", "深度学习", "神经网络",
    "胸片", "胸部x", "胸部 x", "胸部ct", "医学影像", "放射",
    "影像学", "计算机辅助", "辅助诊断", "卷积", "transformer",
    "yolo", "detr", "目标检测",
    "肺结核", "肺结节", "肺癌", "间质性肺炎", "支气管",
    "呼吸", "纵隔", "膈肌", "肺门", "心影",
    "钙化", "空洞", "胸腔积液", "液气胸",
    "弥漫性", "纤维化", "炎症", "感染",
    "阳性", "阴性", "假阳性", "假阴性",
    "数据集", "标注", "金标准",
    "迁移学习", "微调", "预训练",
]

EMBEDDING_MODELS = {
    "bge-base-zh-v1.5": str(Path("E:/bge-base-zh-v1.5")),
    "m3e-base": str(Path("E:/m3e-base")),
    "Bio_ClinicalBERT": str(Path("E:/Bio_ClinicalBERT(1)")),
    "nlp_corom_chinese-base": str(Path("E:/nlp_corom_sentence-embedding_chinese-base")),
}

MIN_RELEVANCE_HITS = 3
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
MIN_CHUNK_LENGTH = 60
EMBED_BATCH_SIZE = 64


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build multi-model FAISS knowledge base from PDFs.")
    p.add_argument("--pdf-dir", default=str(PROJECT_ROOT / "论文pdf"))
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "knowledge"))
    p.add_argument("--db-prefix", default="papers_8537_pdf_faiss")
    p.add_argument("--models", nargs="*", default=["bge-base-zh-v1.5", "m3e-base", "Bio_ClinicalBERT", "nlp_corom_chinese-base"])
    p.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    p.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    p.add_argument("--batch-size", type=int, default=EMBED_BATCH_SIZE)
    p.add_argument("--min-hits", type=int, default=MIN_RELEVANCE_HITS)
    p.add_argument("--scan-only", action="store_true")
    p.add_argument("--skip-scan", action="store_true")
    p.add_argument("--skip-extract", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def normalize(text: str) -> str:
    lines = [l.strip() for l in text.replace("\x00", " ").splitlines()]
    return re.sub(r"\s+", " ", " ".join(l for l in lines if l)).strip()


def chunk_text(text: str, cs: int, co: int, ml: int) -> list[str]:
    c = normalize(text)
    if len(c) < ml:
        return []
    chunks = []
    start = 0
    while start < len(c):
        end = min(start + cs, len(c))
        chunk = c[start:end].strip()
        if len(chunk) >= ml:
            chunks.append(chunk)
        if end >= len(c):
            break
        start = max(end - co, start + 1)
    return chunks


def count_hits(text: str) -> int:
    tl = text.lower()
    en_hits = sum(1 for kw in RELEVANCE_KEYWORDS_EN if kw.lower() in tl)
    zh_hits = sum(1 for kw in RELEVANCE_KEYWORDS_ZH if kw in text)
    return en_hits + zh_hits


def extract_page(pdf_path: Path, max_pages: int = 1) -> str:
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            parts = []
            for i, page in enumerate(pdf.pages[:max_pages]):
                t = page.extract_text()
                if t:
                    parts.append(t)
            return "\n".join(parts)
    except Exception as e:
        return ""


def extract_full(pdf_path: Path) -> str:
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            texts = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
            return "\n".join(texts)
    except Exception:
        return ""


def extract_arxiv_id(fn: str) -> str | None:
    m = re.match(r"(\d{4}\.\d{4,5})", fn)
    return m.group(1) if m else None


def scan_pdfs(pdf_dir: Path, args: argparse.Namespace) -> tuple[list[Path], dict]:
    checkpoint_path = Path(args.out_dir) / "scan_result.json"

    if checkpoint_path.exists() and not args.rebuild:
        print(f"从断点恢复扫描结果: {checkpoint_path}")
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        relevant = [Path(p) for p in data.get("relevant_paths", []) if Path(p).exists()]
        records = data.get("records", {})
        records["relevant_count"] = len(relevant)
        records["total_count"] = data.get("total_count", 0)
        print(f"恢复: {len(relevant)}篇相关 / {records.get('total_count', 0)}篇总数")
        return relevant, records

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    print(f"PDF目录: {pdf_dir}")
    print(f"总PDF数: {len(pdf_files)}")

    relevant = []
    records = {}

    for i, pdf_path in enumerate(pdf_files):
        if (i + 1) % 500 == 0:
            print(f"  扫描: {i + 1}/{len(pdf_files)}, 相关: {len(relevant)}")

        first_page = extract_page(pdf_path, max_pages=1)
        if not first_page:
            continue

        hits = count_hits(first_page)
        aid = extract_arxiv_id(pdf_path.name)

        records[pdf_path.name] = {
            "filename": pdf_path.name,
            "arxiv_id": aid,
            "hits": hits,
            "preview": normalize(first_page)[:200],
            "size_mb": round(pdf_path.stat().st_size / (1024 * 1024), 2),
        }

        if hits >= args.min_hits:
            relevant.append(pdf_path)

    relevant.sort(key=lambda p: records.get(p.name, {}).get("hits", 0), reverse=True)
    print(f"扫描完成: {len(relevant)}/{len(pdf_files)} 篇相关 (阈值>={args.min_hits} hits)")

    hit_dist = {}
    for rec in records.values():
        h = rec["hits"]
        bucket = f"{h}" if h < 10 else f"{h // 5 * 5}-{h // 5 * 5 + 4}"
        hit_dist[bucket] = hit_dist.get(bucket, 0) + 1
    print(f"Hits分布: {json.dumps(hit_dist, ensure_ascii=False)}")

    checkpoint = {
        "relevant_paths": [str(p) for p in relevant],
        "records": records,
        "total_count": len(pdf_files),
        "relevant_count": len(relevant),
        "scan_time": datetime.now().isoformat(),
    }
    checkpoint_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"扫描结果已保存: {checkpoint_path}")

    return relevant, records


def extract_and_chunk(relevant: list[Path], records: dict, args: argparse.Namespace) -> tuple[list[str], list[dict]]:
    checkpoint_path = Path(args.out_dir) / "extracted_chunks.json"

    if checkpoint_path.exists() and not args.rebuild:
        print(f"从断点恢复提取结果: {checkpoint_path}")
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        texts = data.get("texts", [])
        metadatas = data.get("metadatas", [])
        print(f"恢复: {len(texts)}个文本块, {len(metadatas)}个元数据")
        return texts, metadatas

    print(f"\n提取全文 (共 {len(relevant)} 篇)...")
    texts = []
    metadatas = []
    processed = 0
    skipped_empty = 0
    skipped_no_text = 0

    for i, pdf_path in enumerate(relevant):
        if (i + 1) % 200 == 0:
            print(f"  提取: {i + 1}/{len(relevant)}, 块: {len(texts)}")

        ft = extract_full(pdf_path)
        if not ft:
            skipped_empty += 1
            continue

        ft_clean = normalize(ft)
        if len(ft_clean) < args.chunk_size // 10:
            skipped_no_text += 1
            continue

        rec = records.get(pdf_path.name, {})
        aid = rec.get("arxiv_id", "")
        chunks = chunk_text(ft_clean, args.chunk_size, args.chunk_overlap, args.chunk_size // 10)

        for ci, chunk in enumerate(chunks, 1):
            texts.append(f"[{pdf_path.stem}]\n{chunk}")
            metadatas.append({
                "source": str(pdf_path),
                "filename": pdf_path.name,
                "arxiv_id": aid or "",
                "chunk": ci,
                "total_chunks": len(chunks),
                "hits": rec.get("hits", 0),
                "preview": rec.get("preview", "")[:60],
            })

        processed += 1

    print(f"提取完成: {processed}篇成功, {skipped_empty}篇无内容, {skipped_no_text}篇太短, 总块数: {len(texts)}")

    checkpoint = {
        "texts": texts,
        "metadatas": metadatas,
        "processed": processed,
        "skipped_empty": skipped_empty,
        "skipped_no_text": skipped_no_text,
        "total_relevant": len(relevant),
        "extract_time": datetime.now().isoformat(),
    }
    checkpoint_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"提取结果已保存: {checkpoint_path}")

    return texts, metadatas


def build_faiss_for_model(
    model_name: str,
    model_path: str,
    texts: list[str],
    metadatas: list[dict],
    args: argparse.Namespace,
    parsed_records: dict,
) -> Path:
    from langchain_community.vectorstores import FAISS
    from sentence_transformers import SentenceTransformer

    print(f"\n{'=' * 60}")
    print(f"  嵌入模型: {model_name}")
    print(f"  路径: {model_path}")
    print(f"{'=' * 60}")

    db_path = Path(args.out_dir) / f"{args.db_prefix}_{model_name}"
    if args.rebuild and db_path.exists():
        shutil.rmtree(db_path)
    db_path.mkdir(parents=True, exist_ok=True)

    if not args.rebuild and (db_path / "index.faiss").exists():
        print(f"  FAISS索引已存在: {db_path}, 跳过")
        return db_path

    print(f"加载嵌入模型...")
    st = time.time()
    embed_model = SentenceTransformer(model_path, device="cuda:0")
    dim = embed_model.get_sentence_embedding_dimension()
    print(f"  维度: {dim}, 加载耗时: {time.time() - st:.1f}s")

    class Embedder:
        def __init__(self, model):
            self._model = model

        def embed_documents(self, docs: list[str]) -> list[list[float]]:
            return self._model.encode(
                docs, batch_size=args.batch_size, show_progress_bar=True,
                normalize_embeddings=True, convert_to_numpy=True,
            ).tolist()

        def embed_query(self, q: str) -> list[float]:
            return self._model.encode(
                [q], normalize_embeddings=True, convert_to_numpy=True,
            )[0].tolist()

    print(f"构建FAISS索引 ({len(texts)} 条)...")
    st = time.time()
    vecstore = FAISS.from_texts(texts=texts, embedding=Embedder(embed_model), metadatas=metadatas)
    vecstore.save_local(str(db_path))
    elapsed = time.time() - st
    pct = elapsed / len(texts) * 1000
    print(f"  FAISS构建完成: {elapsed:.1f}s ({elapsed / 60:.1f}min, {pct:.1f}ms/条)")

    manifest = {
        "build_time": datetime.now().isoformat(),
        "model_name": model_name,
        "model_path": model_path,
        "embed_dim": dim,
        "total_pdfs_scanned": parsed_records.get("total_count", 0),
        "relevant_pdfs": parsed_records.get("relevant_count", 0),
        "total_chunks": len(texts),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }
    (db_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    del embed_model, vecstore
    gc.collect()
    torch.cuda.empty_cache()

    return db_path


def verify_db(db_path: Path, model_name: str, model_path: str) -> None:
    from langchain_community.vectorstores import FAISS
    from sentence_transformers import SentenceTransformer

    print(f"\n  验证: {model_name}")
    emb = SentenceTransformer(model_path, device="cuda:0")
    vs = FAISS.load_local(str(db_path), emb, allow_dangerous_deserialization=True)

    queries = [
        "肺炎的胸部X线影像学表现与鉴别诊断",
        "YOLO目标检测在医学影像中的应用",
        "chest X-ray pneumonia detection deep learning",
        "肺结节检测算法与分类方法",
        "pleural effusion chest radiograph findings",
    ]
    for q in queries:
        docs = vs.similarity_search(q, k=1)
        if docs:
            preview = docs[0].page_content[:100].replace("\n", " ")
            print(f"    查询'{q[:50]}': {preview}...")
    del emb, vs
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  {model_name} 验证通过")


def main():
    args = parse_args()
    pdf_dir = Path(args.pdf_dir)
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF目录不存在: {pdf_dir}")

    valid_models = [m for m in args.models if m in EMBEDDING_MODELS and Path(EMBEDDING_MODELS[m]).exists()]
    if not valid_models:
        print("错误: 无有效嵌入模型!")
        print(f"请求: {args.models}")
        print(f"可用: {list(EMBEDDING_MODELS.keys())}")
        return

    print(f"\n{'#' * 70}")
    print(f"# 全量PDF论文知识库构建 — 多模型嵌入版 v2")
    print(f"# 时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"# GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB)")
    print(f"# 有效嵌入模型: {len(valid_models)} 个 → {', '.join(valid_models)}")
    print(f"# PDF目录: {pdf_dir}")
    print(f"# 输出目录: {args.out_dir}")
    print(f"{'#' * 70}\n")

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    if args.skip_scan:
        print("跳过扫描, 处理全部PDF...")
        relevant = sorted(pdf_dir.glob("*.pdf"))
        records = {"total_count": len(relevant), "relevant_count": len(relevant)}
    else:
        relevant, records = scan_pdfs(pdf_dir, args)

    records["relevant_count"] = len(relevant)
    records["total_count"] = records.get("total_count", len(list(pdf_dir.glob("*.pdf"))))

    if args.scan_only:
        print(f"扫描结果已保存到: {args.out_dir}")
        return

    if args.skip_extract:
        print("跳过提取, 使用已有提取结果...")
        checkpoint_path = Path(args.out_dir) / "extracted_chunks.json"
        if not checkpoint_path.exists():
            print("错误: extracted_chunks.json 不存在, 无法跳过提取!")
            return
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        texts = data.get("texts", [])
        metadatas = data.get("metadatas", [])
    else:
        texts, metadatas = extract_and_chunk(relevant, records, args)

    if not texts:
        print("无有效文本!")
        return

    print(f"\n总文本块: {len(texts)}, 平均每块{sum(len(t) for t in texts) / len(texts):.0f}字符")
    print(f"预计嵌入时间 (4模型): {len(texts) * 0.001 * 4 / 60:.0f} - {len(texts) * 0.003 * 4 / 60:.0f} 分钟")

    results = {}
    for model_name in valid_models:
        model_path = EMBEDDING_MODELS[model_name]

        try:
            db_path = build_faiss_for_model(model_name, model_path, texts, metadatas, args, records)
            verify_db(db_path, model_name, model_path)
            results[model_name] = str(db_path)
        except Exception as e:
            print(f"  ❌ 模型 {model_name} 失败: {e}")
            import traceback
            traceback.print_exc()

    elapsed = time.time() - t0
    print(f"\n{'#' * 70}")
    print(f"# 构建完成!")
    print(f"# 总耗时: {elapsed / 60:.1f} 分钟")
    print(f"# 成功模型: {len(results)}/{len(valid_models)}")
    for mn, dp in results.items():
        db_p = Path(dp)
        size_mb = 0
        if (db_p / "index.faiss").exists():
            size_mb = (db_p / "index.faiss").stat().st_size / (1024 * 1024)
        print(f"#   {mn}: {dp} ({size_mb:.0f}MB)")
    print(f"{'#' * 70}")

    summary = {
        "build_time": datetime.now().isoformat(),
        "total_elapsed_min": round(elapsed / 60, 1),
        "total_elapsed_h": round(elapsed / 3600, 1),
        "models": results,
        "total_chunks": len(texts),
        "scanned_pdfs": records.get("total_count", 0),
        "relevant_pdfs": len(relevant),
    }
    summary_path = Path(args.out_dir) / f"{args.db_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"总结: {summary_path}")


if __name__ == "__main__":
    main()