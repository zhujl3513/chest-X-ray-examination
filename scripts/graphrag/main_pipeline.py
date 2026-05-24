"""
GraphRAG 主调度器: 双流水线编排
流水线A: PDF解析 → 向量化 → Qdrant (GPU加速)
流水线B: PDF解析 → LLM实体抽取 → Neo4j图谱
支持分步执行和断点续跑
"""
import sys, os, argparse, time
import sys, os, argparse, time
from pathlib import Path
import torch

PROJECT_ROOT = Path(r"E:\biyesheji")
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "graphrag"))

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
CHUNKS_DIR = PROJECT_ROOT / "knowledge" / "graphrag_chunks"
QDRANT_PATH = PROJECT_ROOT / "knowledge" / "qdrant_store"
EMBEDDING_MODEL_PATH = r"E:\Qwen3-Embedding-4B"

from pathlib import Path
import torch


def step1_parse_pdfs():
    """步骤1: 解析所有PDF → chunk JSONL"""
    from pdf_parser import get_all_pdf_paths, parse_all_pdfs_batch, OUTPUT_CHUNKS_DIR
    pdfs = get_all_pdf_paths()
    print(f"\n{'='*60}")
    print(f"[步骤1] PDF解析: {len(pdfs)} 个文件")
    print(f"{'='*60}\n")
    if not pdfs:
        print("[跳过] 无PDF文件")
        return
    parse_all_pdfs_batch(pdfs, OUTPUT_CHUNKS_DIR)


def step2_build_vectors():
    """步骤2: GPU批量向量化 → Qdrant入库"""
    from qdrant_store import run_embedding_pipeline
    print(f"\n{'='*60}")
    print(f"[步骤2] Embedding向量化 + Qdrant入库")
    print(f"{'='*60}\n")
    run_embedding_pipeline()


def step3_extract_entities(limit: int = 2000):
    """步骤3: LLM实体关系抽取 → 三元组JSONL"""
    from entity_extractor import run_extraction
    print(f"\n{'='*60}")
    print(f"[步骤3] LLM实体关系抽取 (最多{limit}个chunk)")
    print(f"{'='*60}\n")
    run_extraction(limit=limit)


def step4_build_graph():
    """步骤4: 三元组 → Neo4j图谱"""
    from neo4j_store import run_neo4j_pipeline
    print(f"\n{'='*60}")
    print(f"[步骤4] Neo4j图谱构建")
    print(f"{'='*60}\n")
    run_neo4j_pipeline()


_retrieval_cache = {"client": None, "model": None}


def _get_retrieval_components():
    if _retrieval_cache["client"] is None:
        from qdrant_client import QdrantClient
        _retrieval_cache["client"] = QdrantClient(path=str(QDRANT_PATH))
    if _retrieval_cache["model"] is None:
        from sentence_transformers import SentenceTransformer
        _retrieval_cache["model"] = SentenceTransformer(EMBEDDING_MODEL_PATH, device="cuda:0")
    return _retrieval_cache["client"], _retrieval_cache["model"]


def step5_retrieval_test(query: str = "肺部感染的CT表现有哪些"):
    """步骤5: 向量检索测试 (跨步骤复用模型实例)"""
    print(f"\n{'='*60}")
    print(f"[步骤5] 向量检索测试: {query}")
    print(f"{'='*60}\n")

    client, model = _get_retrieval_components()

    try:
        info = client.get_collection("medical_docs")
        count = info.points_count if hasattr(info, 'points_count') else 0
        print(f"[Qdrant] 集合向量数: {count}")
        if count == 0:
            print("[跳过] 集合为空, 请先执行 --step vector")
            return
    except Exception as e:
        print(f"[跳过] 集合不存在: {e}")
        return

    import numpy as np
    with __import__('torch').no_grad():
        qv = model.encode([query], normalize_embeddings=True)[0]

    results = client.search(
        collection_name="medical_docs",
        query_vector=qv.tolist(),
        limit=5,
    )

    for i, r in enumerate(results):
        p = r.payload or {}
        source = p.get("source_file", "?")
        page = p.get("page_num", "?")
        title = p.get("title_path", "无")
        text = (p.get("text", "") or "")[:250]
        print(f"\n结果{i+1} [score={r.score:.4f}] {source} p{page}")
        print(f"  标题层级: {title}")
        print(f"  内容: {text}...")

    print(f"\n[检索完成] 返回 {len(results)} 条结果")


def run_full_pipeline(limit_entities: int = 2000):
    t0 = time.time()
    step1_parse_pdfs()
    step2_build_vectors()
    step3_extract_entities(limit=limit_entities)
    step4_build_graph()
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"[完成] GraphRAG全流程耗时: {elapsed/60:.1f} 分钟")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GraphRAG 知识库构建工具")
    parser.add_argument("--step", type=str, default="all",
                       choices=["parse", "vector", "extract", "graph", "retrieval", "all"],
                       help="执行步骤: parse/vector/extract/graph/retrieval/all")
    parser.add_argument("--entity-limit", type=int, default=2000,
                       help="LLM实体抽取最大chunk数(默认2000)")
    parser.add_argument("--query", type=str, default="肺部感染的CT表现有哪些",
                       help="检索测试用查询文本")
    args = parser.parse_args()

    step_map = {
        "parse": step1_parse_pdfs,
        "vector": step2_build_vectors,
        "extract": lambda: step3_extract_entities(limit=args.entity_limit),
        "graph": step4_build_graph,
        "retrieval": lambda: step5_retrieval_test(query=args.query),
        "all": lambda: run_full_pipeline(limit_entities=args.entity_limit),
    }
    step_map[args.step]()