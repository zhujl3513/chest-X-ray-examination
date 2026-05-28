from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import html
import json
import math
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF_DIR = PROJECT_ROOT / "论文pdf"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "knowledge"
DEFAULT_MODEL = "text-embedding-qwen3-embedding-8b"
DEFAULT_LMSTUDIO_BASE = "http://localhost:1234/v1"
DEFAULT_API_KEY = os.environ.get("LM_STUDIO_API_KEY", "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY")
DEFAULT_DIM = 4096

MEDICAL_TERMS: dict[str, list[str]] = {
    "Aortic enlargement": ["aortic enlargement", "aorta", "主动脉增宽", "主动脉扩大", "主动脉"],
    "Atelectasis": ["atelectasis", "肺不张"],
    "Calcification": ["calcification", "calcified", "钙化", "钙化灶"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "heart enlargement", "心影增大", "心脏增大"],
    "Consolidation": ["consolidation", "肺实变", "实变"],
    "ILD": ["interstitial lung disease", "ild", "间质性肺病", "间质性病变"],
    "Infiltration": ["infiltration", "infiltrate", "浸润"],
    "Lung Opacity": ["lung opacity", "opacity", "opacities", "肺阴影", "肺部阴影", "阴影"],
    "Nodule/Mass": ["nodule", "mass", "nodules", "pulmonary nodule", "结节", "肿块", "结节/肿块"],
    "Other lesion": ["other lesion", "lesion", "abnormality", "其他病变", "病灶", "异常"],
    "Pleural effusion": ["pleural effusion", "effusion", "胸腔积液", "积液"],
    "Pleural thickening": ["pleural thickening", "胸膜增厚"],
    "Pneumothorax": ["pneumothorax", "气胸"],
    "Pulmonary fibrosis": ["pulmonary fibrosis", "fibrosis", "肺纤维化", "纤维化"],
    "Chest X-ray": ["chest x-ray", "chest xray", "radiograph", "x-ray", "xray", "胸部x线", "胸片", "x光"],
    "Radiology report": ["radiology report", "medical report", "影像报告", "医学报告", "诊断报告"],
    "Object detection": ["object detection", "detection", "目标检测", "病灶检测"],
    "Weak class": ["class imbalance", "long-tail", "rare class", "弱类", "类别不平衡", "长尾"],
    "YOLO": ["yolo", "yolov", "yolo11", "yolo11l"],
    "DETR": ["detr", "deformable detr", "rt-detr", "rf-detr", "rtdetr", "rfdetr"],
    "Transformer": ["transformer", "attention", "self-attention", "cross-attention"],
    "Mamba": ["mamba", "state space model", "ssm"],
    "RAG": ["retrieval augmented generation", "rag", "knowledge base", "知识库", "检索增强"],
    "GraphRAG": ["graphrag", "knowledge graph", "知识图谱", "图谱"],
    "Embedding": ["embedding", "sentence embedding", "向量", "嵌入"],
    "FAISS": ["faiss", "vector index", "向量索引"],
    "Qwen": ["qwen", "qwen3", "qwen3-embedding"],
    "VinDr-CXR": ["vindr", "vindr-cxr"],
    "ChestX-ray14": ["chestx-ray14", "chestxray14", "nih chestxray14"],
    "RSNA": ["rsna"],
}

INTEREST_EN_WORDS = {
    "chest", "x-ray", "xray", "radiograph", "radiology", "pneumonia", "lung", "pulmonary",
    "pleural", "effusion", "nodule", "mass", "opacity", "consolidation", "atelectasis",
    "pneumothorax", "fibrosis", "cardiomegaly", "detection", "segmentation", "classification",
    "transformer", "mamba", "detr", "yolo", "embedding", "retrieval", "graph", "knowledge",
}
EN_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9+\-]{2,}|[A-Z]{2,})(?:\s+(?:[A-Z][A-Za-z0-9+\-]{2,}|[A-Z]{2,}|of|and|for|with)){0,4}\b"
)
WORD_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[a-zA-Z][a-zA-Z0-9+\-]{2,}")


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r", "\n")
    text = re.sub(r"(?i)\breferences\b.*$", "", text, flags=re.S)
    text = re.sub(r"参考文献.*$", "", text, flags=re.S)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def text_quality_score(text: str) -> float:
    low = text.lower()
    score = 0.0
    for label, aliases in MEDICAL_TERMS.items():
        del label
        if any(alias.lower() in low for alias in aliases):
            score += 1.5
    cn_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    alpha_count = sum(1 for ch in text if ch.isalpha())
    score += min(cn_count / 40.0, 4.0)
    score += min(alpha_count / 250.0, 4.0)
    if re.search(r"\b(abstract|introduction|method|result|conclusion|diagnosis|radiology)\b", low):
        score += 2.0
    if re.search(r"(摘要|引言|方法|结果|结论|诊断|影像|临床)", text):
        score += 2.0
    digit_ratio = sum(1 for ch in text if ch.isdigit()) / max(len(text), 1)
    if digit_ratio > 0.35:
        score -= 4.0
    symbol_ratio = len(re.findall(r"[^a-zA-Z0-9\u4e00-\u9fff\s,.;:!?()\[\]/+\-_%、，。；：！？（）【】]", text)) / max(len(text), 1)
    if symbol_ratio > 0.12:
        score -= 4.0
    return score


def chunk_text(text: str, chunk_size: int, overlap: int, min_chars: int, max_chunks: int) -> list[dict[str, Any]]:
    text = clean_text(text)
    if len(text) < min_chars:
        return []
    stride = max(200, chunk_size - overlap)
    chunks: list[dict[str, Any]] = []
    for start in range(0, len(text), stride):
        chunk = text[start:start + chunk_size].strip()
        if len(chunk) < min_chars:
            continue
        score = text_quality_score(chunk)
        if score < 0.5:
            continue
        chunks.append({"text": chunk, "char_start": start, "info_score": round(score, 4)})
        if start + chunk_size >= len(text):
            break
    chunks.sort(key=lambda item: item["info_score"], reverse=True)
    return chunks[:max_chunks]


def chunk_signature(text: str) -> str:
    words = WORD_RE.findall(text.lower())
    if len(words) >= 20:
        key = "|".join(sorted(set(words))[:80])
    else:
        key = text[:500]
    return hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()


def extract_pdf_chunks(task: tuple[str, str, int, int, int, int, int]) -> dict[str, Any]:
    pdf_path_raw, root_raw, max_pages, chunk_size, overlap, min_chars, max_chunks = task
    pdf_path = Path(pdf_path_raw)
    root = Path(root_raw)
    started = time.time()
    try:
        import fitz

        try:
            fitz.TOOLS.mupdf_display_errors(False)
            fitz.TOOLS.mupdf_display_warnings(False)
        except Exception:
            pass
        doc = fitz.open(pdf_path)
        pages = min(len(doc), max_pages)
        texts: list[str] = []
        for page_index in range(pages):
            page_text = doc[page_index].get_text("text")
            if page_text:
                texts.append(page_text)
        meta = dict(doc.metadata or {})
        doc.close()
        text = "\n".join(texts)
    except Exception as exc:
        return {
            "source": pdf_path.name,
            "source_path": str(pdf_path),
            "relative_path": str(pdf_path.relative_to(root)) if pdf_path.is_relative_to(root) else pdf_path.name,
            "chunks": [],
            "error": repr(exc),
            "seconds": round(time.time() - started, 3),
        }

    chunks = chunk_text(text, chunk_size, overlap, min_chars, max_chunks)
    rel = str(pdf_path.relative_to(root)) if pdf_path.is_relative_to(root) else pdf_path.name
    for item in chunks:
        item["source"] = pdf_path.name
        item["source_path"] = str(pdf_path)
        item["relative_path"] = rel
        item["title"] = meta.get("title") or ""
    return {
        "source": pdf_path.name,
        "source_path": str(pdf_path),
        "relative_path": rel,
        "chunks": chunks,
        "error": None,
        "seconds": round(time.time() - started, 3),
    }


def extract_entities(text: str, max_dynamic: int = 8) -> list[str]:
    found: set[str] = set()
    low = text.lower()
    for canonical, aliases in MEDICAL_TERMS.items():
        for alias in aliases:
            alias_low = alias.lower()
            if ("\u4e00" <= alias[0] <= "\u9fff" and alias in text) or alias_low in low:
                found.add(canonical)
                break

    dynamic: Counter[str] = Counter()
    for phrase in EN_PHRASE_RE.findall(text):
        normalized = re.sub(r"\s+", " ", phrase.strip())
        if len(normalized) < 4 or len(normalized) > 80:
            continue
        phrase_low = normalized.lower()
        if any(word in phrase_low for word in INTEREST_EN_WORDS):
            dynamic[normalized] += 1
    for phrase, _count in dynamic.most_common(max_dynamic):
        found.add(phrase)
    return sorted(found)


def build_graph(chunks: list[dict[str, Any]], min_edge_weight: int, max_edges: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: Counter[tuple[str, str, str]] = Counter()
    doc_entity_counts: Counter[tuple[str, str, str]] = Counter()
    entity_counts: Counter[str] = Counter()

    for chunk in chunks:
        doc_id = f"doc::{chunk['relative_path']}"
        if doc_id not in nodes:
            nodes[doc_id] = {
                "id": doc_id,
                "label": chunk["source"],
                "type": "document",
                "source_path": chunk["source_path"],
                "count": 0,
            }
        nodes[doc_id]["count"] += 1
        entities = extract_entities(chunk["text"])
        chunk["entities"] = entities
        entity_ids = []
        for entity in entities:
            entity_id = f"entity::{entity}"
            entity_ids.append(entity_id)
            entity_counts[entity_id] += 1
            if entity_id not in nodes:
                nodes[entity_id] = {"id": entity_id, "label": entity, "type": "entity", "count": 0}
            nodes[entity_id]["count"] += 1
            doc_entity_counts[(doc_id, entity_id, "MENTIONS")] += 1
        limited = sorted(set(entity_ids))[:14]
        for src, dst in combinations(limited, 2):
            edges[(src, dst, "CO_OCCURS")] += 1

    for edge_key, weight in doc_entity_counts.items():
        if weight >= 1:
            edges[edge_key] += weight

    edge_items = [
        {"source": src, "target": dst, "relation": rel, "weight": weight}
        for (src, dst, rel), weight in edges.items()
        if rel == "MENTIONS" or weight >= min_edge_weight
    ]
    edge_items.sort(key=lambda item: (item["relation"] != "MENTIONS", -item["weight"], item["source"], item["target"]))
    if max_edges > 0:
        mention_edges = [e for e in edge_items if e["relation"] == "MENTIONS"]
        co_edges = [e for e in edge_items if e["relation"] != "MENTIONS"][:max_edges]
        edge_items = mention_edges + co_edges

    node_items = sorted(nodes.values(), key=lambda item: (item["type"], -int(item.get("count", 0)), item["label"]))
    return node_items, edge_items


def write_graphml(path: Path, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
    id_map = {node["id"]: f"n{idx}" for idx, node in enumerate(nodes)}
    with path.open("w", encoding="utf-8") as handle:
        handle.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        handle.write('<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n')
        handle.write('  <key id="label" for="node" attr.name="label" attr.type="string"/>\n')
        handle.write('  <key id="type" for="node" attr.name="type" attr.type="string"/>\n')
        handle.write('  <key id="count" for="node" attr.name="count" attr.type="int"/>\n')
        handle.write('  <key id="original_id" for="node" attr.name="original_id" attr.type="string"/>\n')
        handle.write('  <key id="relation" for="edge" attr.name="relation" attr.type="string"/>\n')
        handle.write('  <key id="weight" for="edge" attr.name="weight" attr.type="int"/>\n')
        handle.write('  <graph id="G" edgedefault="undirected">\n')
        for node in nodes:
            node_id = id_map[node["id"]]
            handle.write(f'    <node id="{node_id}">\n')
            handle.write(f'      <data key="original_id">{html.escape(str(node.get("id", "")))}</data>\n')
            handle.write(f'      <data key="label">{html.escape(str(node.get("label", "")))}</data>\n')
            handle.write(f'      <data key="type">{html.escape(str(node.get("type", "")))}</data>\n')
            handle.write(f'      <data key="count">{int(node.get("count", 0))}</data>\n')
            handle.write("    </node>\n")
        for idx, edge in enumerate(edges):
            src = id_map.get(edge["source"])
            dst = id_map.get(edge["target"])
            if src is None or dst is None:
                continue
            handle.write(f'    <edge id="e{idx}" source="{src}" target="{dst}">\n')
            handle.write(f'      <data key="relation">{html.escape(edge["relation"])}</data>\n')
            handle.write(f'      <data key="weight">{int(edge["weight"])}</data>\n')
            handle.write("    </edge>\n")
        handle.write("  </graph>\n</graphml>\n")


def post_embeddings(base_url: str, api_key: str, model: str, texts: list[str], timeout: int, retries: int) -> np.ndarray:
    url = base_url.rstrip("/") + "/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "input": texts}
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()["data"]
            vectors = [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]
            return np.asarray(vectors, dtype="float32")
        except Exception as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LM Studio embedding failed after {retries + 1} tries: {last_error}")


def probe_embeddings(args: argparse.Namespace) -> int:
    log(f"Probe LM Studio embedding model: {args.embedding_model}")
    vec = post_embeddings(
        args.lmstudio_base,
        args.api_key,
        args.embedding_model,
        ["chest x-ray pneumothorax diagnosis"],
        args.request_timeout,
        args.retries,
    )
    dim = int(vec.shape[1])
    log(f"LM Studio OK, embedding_dim={dim}")
    if dim != args.embedding_dim:
        log(f"WARN: configured dim={args.embedding_dim}, actual dim={dim}; using actual dim.")
        args.embedding_dim = dim
    return dim


def embed_all(texts: list[str], args: argparse.Namespace) -> np.ndarray:
    batches = [(idx, texts[idx:idx + args.batch_size]) for idx in range(0, len(texts), args.batch_size)]
    results: list[np.ndarray | None] = [None] * len(batches)
    started = time.time()
    done_count = 0

    def run_batch(batch_id: int, batch_texts: list[str]) -> tuple[int, np.ndarray]:
        arr = post_embeddings(
            args.lmstudio_base,
            args.api_key,
            args.embedding_model,
            batch_texts,
            args.request_timeout,
            args.retries,
        )
        return batch_id, arr

    log(f"Embedding start: chunks={len(texts)}, batch={args.batch_size}, workers={args.embedding_workers}")
    with futures.ThreadPoolExecutor(max_workers=args.embedding_workers) as executor:
        future_map = {
            executor.submit(run_batch, batch_id, batch_texts): batch_id
            for batch_id, (_start, batch_texts) in enumerate(batches)
        }
        for future in futures.as_completed(future_map):
            batch_id, arr = future.result()
            results[batch_id] = arr
            done_count += arr.shape[0]
            if done_count == len(texts) or done_count % max(args.progress_every_chunks, args.batch_size) < args.batch_size:
                elapsed = max(time.time() - started, 1e-6)
                rate = done_count / elapsed
                remain = (len(texts) - done_count) / max(rate, 1e-6)
                log(f"Embedding {done_count}/{len(texts)} ({done_count/len(texts)*100:.1f}%), {rate:.2f} chunks/s, eta {remain/60:.1f} min")

    missing = [idx for idx, item in enumerate(results) if item is None]
    if missing:
        raise RuntimeError(f"Missing embedding batches: {missing[:10]}")
    embeddings = np.vstack([item for item in results if item is not None]).astype("float32")
    return embeddings


def build_faiss_index(embeddings: np.ndarray, args: argparse.Namespace) -> faiss.Index:
    faiss.normalize_L2(embeddings)
    dim = int(embeddings.shape[1])
    if args.index_type == "flat" or embeddings.shape[0] < max(2000, args.ivf_nlist * 20):
        log(f"Build FAISS IndexFlatIP: vectors={embeddings.shape[0]}, dim={dim}")
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        return index

    nlist = min(args.ivf_nlist, max(16, int(math.sqrt(embeddings.shape[0]) * 4)))
    log(f"Build FAISS IndexIVFFlat: vectors={embeddings.shape[0]}, dim={dim}, nlist={nlist}")
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    train_count = min(embeddings.shape[0], max(10000, nlist * 80))
    index.train(embeddings[:train_count])
    index.add(embeddings)
    index.nprobe = min(16, nlist)
    return index


def search_test(output_dir: Path, args: argparse.Namespace, queries: list[str]) -> list[dict[str, Any]]:
    index = faiss.read_index(str(output_dir / "index.faiss"))
    with (output_dir / "chunks.pkl").open("rb") as handle:
        chunks = pickle.load(handle)
    rows: list[dict[str, Any]] = []
    for query in queries:
        qv = post_embeddings(args.lmstudio_base, args.api_key, args.embedding_model, [query], args.request_timeout, args.retries)
        faiss.normalize_L2(qv)
        scores, ids = index.search(qv, args.test_top_k)
        hits = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            chunk = chunks[int(idx)]
            hits.append({
                "score": float(score),
                "source": chunk.get("source"),
                "relative_path": chunk.get("relative_path"),
                "text_preview": chunk.get("text", "")[:240],
                "entities": chunk.get("entities", [])[:10],
            })
        rows.append({"query": query, "hits": hits})
    with (output_dir / "retrieval_smoke_test.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    return rows


def collect_chunks(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pdf_files = sorted(args.pdf_dir.glob("*.pdf"))
    if args.limit_pdfs > 0:
        pdf_files = pdf_files[:args.limit_pdfs]
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {args.pdf_dir}")

    log(f"PDF files: {len(pdf_files)} from {args.pdf_dir}")
    tasks = [
        (str(pdf), str(args.pdf_dir), args.max_pages, args.chunk_size, args.chunk_overlap, args.min_chars, args.max_chunks_per_pdf)
        for pdf in pdf_files
    ]
    all_chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    stats = {"pdf_total": len(pdf_files), "pdf_done": 0, "pdf_error": 0, "empty_pdf": 0, "deduped_chunks": 0}
    started = time.time()

    with futures.ProcessPoolExecutor(max_workers=args.pdf_workers) as executor:
        future_map = {executor.submit(extract_pdf_chunks, task): task[0] for task in tasks}
        for future in futures.as_completed(future_map):
            result = future.result()
            stats["pdf_done"] += 1
            if result.get("error"):
                stats["pdf_error"] += 1
            chunks = result.get("chunks") or []
            if not chunks:
                stats["empty_pdf"] += 1
            for chunk in chunks:
                sig = chunk_signature(chunk["text"])
                if sig in seen:
                    stats["deduped_chunks"] += 1
                    continue
                seen.add(sig)
                chunk["chunk_id"] = len(all_chunks)
                all_chunks.append(chunk)
            if stats["pdf_done"] % args.progress_every_pdfs == 0 or stats["pdf_done"] == len(pdf_files):
                elapsed = max(time.time() - started, 1e-6)
                rate = stats["pdf_done"] / elapsed
                remain = (len(pdf_files) - stats["pdf_done"]) / max(rate, 1e-6)
                log(
                    f"Extract {stats['pdf_done']}/{len(pdf_files)} PDFs, chunks={len(all_chunks)}, "
                    f"errors={stats['pdf_error']}, eta={remain/60:.1f} min"
                )
    return all_chunks, stats


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        name = args.output_name or f"pdf_graph_kb_qwen3_8b_{datetime.now():%Y%m%d_%H%M%S}"
        output_dir = args.output_root / name
    if output_dir.exists() and any(output_dir.iterdir()) and not args.allow_existing:
        raise FileExistsError(f"Output directory already has files: {output_dir}. Use --allow-existing or choose another name.")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build(args: argparse.Namespace) -> Path:
    args.pdf_dir = Path(args.pdf_dir).resolve()
    args.output_root = Path(args.output_root).resolve()
    output_dir = resolve_output_dir(args)
    log(f"Output: {output_dir}")
    log("Source restriction: only this PDF directory is used.")
    log(f"PDF dir: {args.pdf_dir}")
    log(f"Project Python: {sys.executable}")

    dim = probe_embeddings(args)
    chunks_path = output_dir / "chunks.pkl"
    graph_nodes_path = output_dir / "graph_nodes.json"
    graph_edges_path = output_dir / "graph_edges.json"
    if args.resume_from_chunks and chunks_path.exists():
        log(f"Resume: load existing chunks from {chunks_path}")
        with chunks_path.open("rb") as handle:
            chunks = pickle.load(handle)
        extract_stats = {"resumed_from_chunks": True}
        if graph_nodes_path.exists() and graph_edges_path.exists():
            nodes = json.loads(graph_nodes_path.read_text(encoding="utf-8"))
            edges = json.loads(graph_edges_path.read_text(encoding="utf-8"))
            log(f"Resume: existing graph loaded, nodes={len(nodes)}, edges={len(edges)}")
        else:
            log("Resume: graph files missing, rebuilding graph from chunks.")
            nodes, edges = build_graph(chunks, args.min_graph_edge_weight, args.max_graph_edges)
            write_json(output_dir / "graph_nodes.json", nodes)
            write_json(output_dir / "graph_edges.json", edges)
            write_graphml(output_dir / "knowledge_graph.graphml", nodes, edges)
    else:
        chunks, extract_stats = collect_chunks(args)
        if not chunks:
            raise RuntimeError("No valid chunks extracted.")
        log(f"Valid chunks after dedupe: {len(chunks)}")

        log("Build knowledge graph from chunks.")
        nodes, edges = build_graph(chunks, args.min_graph_edge_weight, args.max_graph_edges)
        log(f"Graph: nodes={len(nodes)}, edges={len(edges)}")

        with (output_dir / "chunks.pkl").open("wb") as handle:
            pickle.dump(chunks, handle, protocol=pickle.HIGHEST_PROTOCOL)
        write_jsonl(output_dir / "chunks.jsonl", chunks)
        write_json(output_dir / "graph_nodes.json", nodes)
        write_json(output_dir / "graph_edges.json", edges)
        write_graphml(output_dir / "knowledge_graph.graphml", nodes, edges)

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_all(texts, args)
    if embeddings.shape[1] != dim:
        raise RuntimeError(f"Embedding dim changed during run: probe={dim}, actual={embeddings.shape[1]}")
    if args.save_embeddings:
        np.save(output_dir / "embeddings.npy", embeddings)

    index = build_faiss_index(embeddings, args)
    faiss.write_index(index, str(output_dir / "index.faiss"))

    queries = [
        "胸部X线 气胸 影像学表现 诊断",
        "chest x-ray nodule mass detection radiology report",
        "肺实变 胸腔积液 鉴别诊断 治疗建议",
    ]
    test_rows = search_test(output_dir, args, queries)
    for row in test_rows:
        first = row["hits"][0] if row["hits"] else {}
        log(f"Test query: {row['query']} -> {first.get('source')} score={first.get('score')}")

    manifest = {
        "created_at": datetime.now().isoformat(),
        "project_root": str(PROJECT_ROOT),
        "python": sys.executable,
        "pdf_dir": str(args.pdf_dir),
        "output_dir": str(output_dir),
        "embedding_model": args.embedding_model,
        "embedding_dim": args.embedding_dim,
        "lmstudio_base": args.lmstudio_base,
        "pdf_workers": args.pdf_workers,
        "embedding_workers": args.embedding_workers,
        "batch_size": args.batch_size,
        "max_pages": args.max_pages,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "max_chunks_per_pdf": args.max_chunks_per_pdf,
        "index_type": args.index_type,
        "total_chunks": len(chunks),
        "graph_nodes": len(nodes),
        "graph_edges": len(edges),
        "extract_stats": extract_stats,
        "files": {
            "index": "index.faiss",
            "chunks_pickle": "chunks.pkl",
            "chunks_jsonl": "chunks.jsonl",
            "graph_nodes": "graph_nodes.json",
            "graph_edges": "graph_edges.json",
            "graphml": "knowledge_graph.graphml",
            "retrieval_test": "retrieval_smoke_test.json",
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    log("DONE.")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS KB + lightweight knowledge graph from project PDFs via LM Studio Qwen3-Embedding-8B.")
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-name", type=str, default=None)
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--resume-from-chunks", action="store_true")
    parser.add_argument("--limit-pdfs", type=int, default=0)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=1400)
    parser.add_argument("--chunk-overlap", type=int, default=180)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-chunks-per-pdf", type=int, default=8)
    parser.add_argument("--pdf-workers", type=int, default=max(2, min(16, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--embedding-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lmstudio-base", type=str, default=DEFAULT_LMSTUDIO_BASE)
    parser.add_argument("--api-key", type=str, default=DEFAULT_API_KEY)
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--request-timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--index-type", choices=["flat", "ivf"], default="flat")
    parser.add_argument("--ivf-nlist", type=int, default=512)
    parser.add_argument("--save-embeddings", action="store_true")
    parser.add_argument("--min-graph-edge-weight", type=int, default=2)
    parser.add_argument("--max-graph-edges", type=int, default=80000)
    parser.add_argument("--test-top-k", type=int, default=5)
    parser.add_argument("--progress-every-pdfs", type=int, default=100)
    parser.add_argument("--progress-every-chunks", type=int, default=512)
    return parser.parse_args()


def main() -> int:
    try:
        args = parse_args()
        build(args)
        return 0
    except KeyboardInterrupt:
        log("Interrupted by user.")
        return 130
    except Exception as exc:
        log(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
