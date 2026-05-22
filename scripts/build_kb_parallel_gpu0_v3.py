#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全量PDF论文知识库构建 v3 — 多进程并行提取+GPU0嵌入加速版.

优化:
1. 扫描阶段：复用已有scan_result.json（7358篇相关已确定）
2. 提取阶段：14核多进程并行提取PDF全文，预计10-15分钟
3. 嵌入阶段：GPU0批量编码，4个模型依次构建FAISS索引
4. 全流程预计: 30-45分钟

断点续传: 提取完成后保存extracted_chunks.json，嵌入可从中断处恢复
"""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pdfplumber
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_MODELS = {
    "bge-base-zh-v1.5": r"E:\bge-base-zh-v1.5",
    "m3e-base": r"E:\m3e-base",
    "Bio_ClinicalBERT": r"E:\Bio_ClinicalBERT(1)",
    "nlp_corom_chinese-base": r"E:\nlp_corom_sentence-embedding_chinese-base",
}

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
EMBED_BATCH_SIZE = 128
NUM_WORKERS = min(14, mp.cpu_count())
DEVICE = "cuda:0"


def normalize(text: str) -> str:
    lines = [l.strip() for l in text.replace("\x00", " ").splitlines()]
    return re.sub(r"\s+", " ", " ".join(l for l in lines if l)).strip()


def chunk_text(text: str, cs: int = CHUNK_SIZE, co: int = CHUNK_OVERLAP) -> list[str]:
    c = normalize(text)
    if len(c) < 80:
        return []
    chunks = []
    start = 0
    while start < len(c):
        end = min(start + cs, len(c))
        chunk = c[start:end].strip()
        if len(chunk) >= 80:
            chunks.append(chunk)
        if end >= len(c):
            break
        start = max(end - co, start + 1)
    return chunks


def extract_one_pdf(args_tuple: tuple) -> tuple[str, list[str], dict]:
    """单一PDF提取函数，供多进程调用。返回(filename, chunks, metadata)。"""
    pdf_path_str, idx, total = args_tuple
    pdf_path = Path(pdf_path_str)
    filename = pdf_path.name

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            texts = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    texts.append(t)
            full_text = "\n".join(texts)
    except Exception:
        return filename, [], {"status": "error"}

    if not full_text or len(full_text.strip()) < 100:
        return filename, [], {"status": "empty"}

    chunks = chunk_text(full_text)
    if not chunks:
        return filename, [], {"status": "too_short"}

    stem = pdf_path.stem
    aid_match = re.match(r"(\d{4}\.\d{4,5})", stem)
    aid = aid_match.group(1) if aid_match else ""

    return filename, chunks, {
        "status": "ok",
        "arxiv_id": aid,
        "total_chunks": len(chunks),
        "size_kb": pdf_path.stat().st_size // 1024,
    }


def extract_parallel(relevant_pdf_paths: list[str], out_dir: Path) -> tuple[list[str], list[dict]]:
    """多进程并行提取所有PDF全文。"""

    checkpoint_path = out_dir / "extracted_chunks_v3.json"
    if checkpoint_path.exists():
        print(f"从断点恢复: {checkpoint_path}")
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        return data["texts"], data["metadatas"]

    total = len(relevant_pdf_paths)
    args_list = [(p, i, total) for i, p in enumerate(relevant_pdf_paths)]

    print(f"\n多进程并行提取 ({NUM_WORKERS}进程, {total}篇PDF)...")
    t0 = time.time()

    texts, metadatas = [], []
    processed, skipped = 0, 0

    chunk_size = max(50, total // 100)

    with mp.Pool(processes=NUM_WORKERS) as pool:
        for i, (filename, chunks, meta) in enumerate(pool.imap_unordered(extract_one_pdf, args_list, chunksize=20)):
            if meta.get("status") == "ok" and chunks:
                for ci, chunk in enumerate(chunks, 1):
                    texts.append(f"[{Path(filename).stem}]\n{chunk}")
                    metadatas.append({
                        "source": filename,
                        "arxiv_id": meta.get("arxiv_id", ""),
                        "chunk": ci,
                        "total_chunks": meta["total_chunks"],
                    })
                processed += 1
            else:
                skipped += 1

            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (total - i - 1) / rate / 60 if rate > 0 else 0
                print(f"  {i+1}/{total} ({rate:.0f}篇/s, {elapsed:.0f}s, 预计剩余{eta:.0f}min), 块: {len(texts)}")

    elapsed = time.time() - t0
    print(f"提取完成! {elapsed:.0f}s ({elapsed/60:.1f}min), {processed}篇成功/{skipped}篇跳过, 总块: {len(texts)}")
    print(f"速率: {total/elapsed:.0f}篇/s, {len(texts)/elapsed:.0f}块/s")

    checkpoint = {"texts": texts, "metadatas": metadatas, "processed": processed, "skipped": skipped, "total": total, "time_s": round(elapsed), "workers": NUM_WORKERS}
    checkpoint_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"提取结果已保存: {checkpoint_path} ({checkpoint_path.stat().st_size // 1048576}MB)")

    return texts, metadatas


def build_faiss_gpu(model_name: str, model_path: str, texts: list[str], metadatas: list[dict], out_dir: Path, rebuild: bool = False) -> bool:
    """GPU0构建单个模型的FAISS索引。"""
    from langchain_community.vectorstores import FAISS
    from sentence_transformers import SentenceTransformer

    db_path = out_dir / f"papers_8537_pdf_faiss_{model_name}"

    if not rebuild and (db_path / "index.faiss").exists() and (db_path / "index.pkl").exists():
        print(f"  {model_name}: 已存在, 跳过")
        return True

    if rebuild and db_path.exists():
        shutil.rmtree(db_path)
    db_path.mkdir(parents=True, exist_ok=True)

    print(f"\n  [{model_name}] 加载模型...", flush=True)
    st = time.time()
    embed_model = SentenceTransformer(model_path, device=DEVICE)
    dim = embed_model.get_sentence_embedding_dimension()
    print(f"  维度={dim}, 加载耗时{time.time()-st:.1f}s")

    class EmbedFn:
        def __init__(self, model):
            self._m = model

        def embed_documents(self, docs: list[str]) -> list[list[float]]:
            return self._m.encode(docs, batch_size=EMBED_BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True).tolist()

        def embed_query(self, q: str) -> list[float]:
            return self._m.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()

    print(f"  编码{len(texts)}条 → FAISS...", flush=True)
    st = time.time()
    vs = FAISS.from_texts(texts=texts, embedding=EmbedFn(embed_model), metadatas=metadatas)
    vs.save_local(str(db_path))
    elapsed = time.time() - st

    faiss_size = (db_path / "index.faiss").stat().st_size // 1048576
    print(f"  [{model_name}] 完成! {elapsed:.0f}s, FAISS={faiss_size}MB, 速率={len(texts)/elapsed:.0f}条/s", flush=True)

    manifest = {"model": model_name, "dim": dim, "chunks": len(texts), "build_time": datetime.now().isoformat(), "time_s": round(elapsed)}
    (db_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    del embed_model, vs
    gc.collect()
    torch.cuda.empty_cache()
    return True


def verify_index(db_path: Path, model_name: str, model_path: str) -> bool:
    """快速验证FAISS索引可用性。"""
    from sentence_transformers import SentenceTransformer
    import faiss

    try:
        emb = SentenceTransformer(model_path, device=DEVICE)
        index = faiss.read_index(str(db_path / "index.faiss"))
        print(f"  [{model_name}] 验证: dim={index.d}, ntotal={index.ntotal}", end="")

        qv = emb.encode(["肺炎 胸部X线 影像学 诊断"], normalize_embeddings=True).astype("float32")
        D, I = index.search(qv, k=1)
        if len(I[0]) > 0:
            print(f", 查询OK (top1_dist={D[0][0]:.3f})")
        else:
            print(", 查询无结果")

        del emb, index
        gc.collect()
        torch.cuda.empty_cache()
        return True
    except Exception as e:
        print(f"  [{model_name}] 验证失败: {e}")
        return False


def main():
    kb_dir = PROJECT_ROOT / "knowledge"
    scan_path = kb_dir / "scan_result.json"

    if not scan_path.exists():
        print("错误: scan_result.json 不存在! 请先运行扫描。")
        return

    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    relevant_paths = scan.get("relevant_paths", [])
    relevant_paths = [p for p in relevant_paths if os.path.exists(p)]

    torch.cuda.set_device(0)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    torch.cuda.empty_cache()

    print(f"\n{'#' * 65}")
    print(f"#  PDF知识库构建 v3 — 多进程并行+GPU0加速")
    print(f"#  时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"#  GPU0: {gpu_name} ({gpu_total:.0f}GB)")
    print(f"#  核心: {NUM_WORKERS}进程 | PDF: {len(relevant_paths)}篇")
    print(f"#  嵌入模型: {len(EMBEDDING_MODELS)}个")
    print(f"{'#' * 65}\n")

    t_total = time.time()

    extracted_path = kb_dir / "extracted_chunks_v3.json"
    if extracted_path.exists():
        data = json.loads(extracted_path.read_text(encoding="utf-8"))
        texts, metadatas = data["texts"], data["metadatas"]
        print(f"从缓存加载提取结果: {len(texts)}块")
    else:
        texts, metadatas = extract_parallel(relevant_paths, kb_dir)

    if not texts:
        print("无文本可嵌入!")
        return

    print(f"\n总块数: {len(texts)}, 平均{sum(len(t) for t in texts[:100]) / min(100, len(texts)):.0f}字符/块")
    print(f"预计嵌入(4模型): {len(texts)*0.0005*4:.0f} - {len(texts)*0.002*4:.0f}s")

    results = {}
    valid_models = {k: v for k, v in EMBEDDING_MODELS.items() if Path(v).exists()}
    for model_name, model_path in valid_models.items():
        ok = build_faiss_gpu(model_name, model_path, texts, metadatas, kb_dir, rebuild=False)
        if ok:
            verify_index(kb_dir / f"papers_8537_pdf_faiss_{model_name}", model_name, model_path)
            results[model_name] = True

    elapsed = time.time() - t_total
    print(f"\n{'#' * 65}")
    print(f"#  构建完成! 总耗时: {elapsed/60:.1f}min")
    print(f"#  成功模型: {sum(1 for v in results.values() if v)}/{len(valid_models)}")
    for mn, ok_ in results.items():
        db_p = kb_dir / f"papers_8537_pdf_faiss_{mn}"
        print(f"#    {mn}: {'OK' if ok_ else 'FAIL'}")
    print(f"#  文本块: {len(texts)} | PDF: {len(relevant_paths)}篇")
    print(f"{'#' * 65}")


if __name__ == "__main__":
    mp.freeze_support()
    main()