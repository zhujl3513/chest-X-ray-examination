"""
Neo4j知识图谱入库模块: 批量创建节点+关系边
读取三元组JSONL, 写入Neo4j图数据库
"""
import json, os, sys, hashlib
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

from neo4j import GraphDatabase

# ── 配置 ────────────────────────────────────────────
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "biyesheji2024"
TRIPLES_FILE = Path(r"E:\biyesheji\knowledge\graphrag_triples.jsonl")
BATCH_SIZE = 200


def get_driver():
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        print(f"[Neo4j] 连接成功: {NEO4J_URI}")
        return driver
    except Exception as e:
        print(f"[Neo4j] 连接失败: {e}")
        print("  请确保Neo4j服务已启动 (neo4j start / Neo4j Desktop)")
        return None


def create_constraints(driver):
    statements = [
        "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE",
        "CREATE INDEX entity_type_index IF NOT EXISTS FOR (n:Entity) ON (n.type)",
    ]
    with driver.session() as session:
        for stmt in statements:
            try:
                session.run(stmt)
            except Exception as e:
                tqdm.write(f"[Neo4j约束] 跳过: {str(e)[:80]}")
    print("[Neo4j] 约束/索引已就绪")


def load_triples(file_path: Path, limit: int = 0) -> List[dict]:
    triples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit > 0 and i >= limit: break
            line = line.strip()
            if line:
                triples.append(json.loads(line))
    print(f"[加载三元组] {len(triples)} 条")
    return triples


def batch_ingest(driver, triples: List[dict]):
    create_constraints(driver)

    cypher = """
    UNWIND $triples AS t
    MERGE (h:Entity {name: t.head})
      ON CREATE SET h.type = t.head_type
      ON MATCH SET h.type = CASE WHEN h.type IS NULL THEN t.head_type ELSE h.type END
    MERGE (t2:Entity {name: t.tail})
      ON CREATE SET t2.type = t.tail_type
      ON MATCH SET t2.type = CASE WHEN t2.type IS NULL THEN t.tail_type ELSE t2.type END
    MERGE (h)-[r:RELATES {type: t.relation}]->(t2)
      ON CREATE SET r.evidence = t.evidence
    """

    total_batches = (len(triples) + BATCH_SIZE - 1) // BATCH_SIZE
    pbar = tqdm(total=total_batches, desc="Neo4j写入")

    with driver.session() as session:
        for i in range(0, len(triples), BATCH_SIZE):
            batch = triples[i:i + BATCH_SIZE]
            clean_batch = []
            for t in batch:
                clean_batch.append({
                    "head": str(t.get("head", ""))[:200],
                    "head_type": str(t.get("head_type", "Unknown")),
                    "relation": str(t.get("relation", "related_to")).upper(),
                    "tail": str(t.get("tail", ""))[:200],
                    "tail_type": str(t.get("tail_type", "Unknown")),
                    "evidence": str(t.get("evidence", ""))[:500],
                })
            try:
                session.run(cypher, {"triples": clean_batch})
            except Exception as e:
                tqdm.write(f"[Neo4j错误] batch {i}: {str(e)[:100]}")
            pbar.update(1)

    pbar.close()
    print(f"[Neo4j] 写入完成: {len(triples)} 条三元组")


def get_stats(driver):
    with driver.session() as session:
        nodes = session.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
        edges = session.run("MATCH ()-[r:RELATES]->() RETURN count(r) AS c").single()["c"]
        types = [r["type"] for r in session.run("MATCH (n:Entity) RETURN DISTINCT n.type AS type")]
    print(f"[Neo4j统计] 节点: {nodes}, 边: {edges}, 实体类型: {types}")


def run_neo4j_pipeline():
    if not TRIPLES_FILE.exists():
        print(f"[错误] 三元组文件不存在: {TRIPLES_FILE}")
        print("  请先运行 entity_extractor.py")
        return

    driver = get_driver()
    if driver is None:
        return

    triples = load_triples(TRIPLES_FILE)
    if not triples:
        print("[错误] 三元组为空")
        driver.close()
        return

    batch_ingest(driver, triples)
    get_stats(driver)
    driver.close()


if __name__ == "__main__":
    run_neo4j_pipeline()