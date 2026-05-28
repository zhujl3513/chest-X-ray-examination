#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全流程系统架构测试 v16 — MinerU OCR+256K Token+正式医师口吻+Flash加速+知识库质量优化

v16核心改进 (vs v15):
1. MinerU2.5-Pro (Qwen2VL) 替代 HunyuanOCR，解决参考文献PDF乱码
2. max_new_tokens=256000(256K)，单次输出最大化
3. 正式医师口吻：严禁口语化/比喻/随便表达，严肃临床语言
4. flash-linear-attention加速生成
5. 多GPU自动检测+device_map="auto"，禁用CPU
6. 知识库高质量分块：bge分词器句子边界分割+毕业论文严格过滤
7. 表格格式修复：鉴别诊断表5列严格对齐
8. 自动路径检测，适配不同设备
"""

from __future__ import annotations

import gc, json, os, pickle, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

# ========================= 自动路径检测 =========================
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.8"

import torch

# ========================= 多GPU自动检测 =========================
_NUM_GPUS = torch.cuda.device_count()
print(f"[v16] 检测到 {_NUM_GPUS} 张GPU")
for i in range(_NUM_GPUS):
    print(f"  GPU{i}: {torch.cuda.get_device_name(i)}, 显存: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f}GB")

_MAIN_GPU = 0
if _NUM_GPUS < 1:
    raise RuntimeError("\u274c 未检测到GPU设备！v16要求至少1张GPU，禁用CPU运行。")
_DEVICE_STR = f"cuda:{_MAIN_GPU}"

# 模型路径自动检测
_QWEN_CANDIDATES = [
    Path(r"E:\Qwen3.5-4B"),
    _PROJECT_ROOT.parent / "Qwen3.5-4B",
    Path(r"D:\Qwen3.5-4B"),
]
_MINERU_CANDIDATES = [
    Path(r"E:\MinerU2.5-Pro-2605-1.2B"),
    _PROJECT_ROOT.parent / "MinerU2.5-Pro-2605-1.2B",
    Path(r"D:\MinerU2.5-Pro-2605-1.2B"),
]
_BGE_CANDIDATES = [
    Path(r"E:\bge-base-zh-v1.5"),
]

QWEN_DIR = None
for c in _QWEN_CANDIDATES:
    if (c / "config.json").exists():
        QWEN_DIR = c
        break
if QWEN_DIR is None:
    raise FileNotFoundError("\u274c 未找到Qwen3.5-4B模型！")

MINERU_DIR = None
for c in _MINERU_CANDIDATES:
    if (c / "config.json").exists():
        MINERU_DIR = c
        break
print(f"[v16] Qwen模型: {QWEN_DIR}")
print(f"[v16] MinerU OCR: {MINERU_DIR}")

BGE_DIR = None
for c in _BGE_CANDIDATES:
    if (c / "config.json").exists():
        BGE_DIR = c
        break

YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
KNOWLEDGE_DIR = _PROJECT_ROOT / "knowledge"
OUT_DIR = _PROJECT_ROOT / "runs/pipeline_test_gpu0_v16"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 测试患者信息
PATIENT = {"name": "\u6731\u6653", "age": "43", "gender": "\u7537",
           "symptoms": "\u65e0\u660e\u663e\u4e0d\u9002\uff0c\u5065\u5eb7\u4f53\u68c0",
           "history": "\u65e0\u65e2\u5f80\u75c5\u53f2\uff0c\u65e0\u5438\u70df\u53f2\uff0c\u65e0\u5bb6\u65cf\u9057\u4f20\u75c5\u53f2"}

# 类别映射
CLASS_MAP = {
    0: ("\u6c14\u80f8", "Pneumothorax", "\u80ba\u5c16\u6216\u80f8\u819c\u4e0b\u533a\u57df\uff0c\u810f\u5c42\u80f8\u819c\u7ebf\uff0c\u80ba\u7eb9\u7406\u6d88\u5931"),
    1: ("\u80ba\u4e0d\u5f20", "Atelectasis", "\u53d7\u7d2f\u80ba\u53f6\u4f53\u79ef\u7f29\u5c0f\uff0c\u53f6\u95f4\u88c2\u79fb\u4f4d"),
    2: ("\u7ed3\u8282/\u80bf\u5757", "Nodule/Mass", "\u7c7b\u5706\u5f62\u5bc6\u5ea6\u589e\u9ad8\u5f71\uff0c\u597d\u53d1\u4e8e\u4e0a\u80ba\u91ce\u53ca\u80ba\u95e8\u5468\u56f4"),
    3: ("\u5fc3\u5f71\u589e\u5927", "Cardiomegaly", "\u5fc3\u5f71\u8f6e\u5ed3\u589e\u5bbd\uff0c\u5fc3\u80f8\u6bd4\u589e\u5927"),
    4: ("\u80ba\u5b9e\u53d8", "Consolidation", "\u80ba\u53f6/\u6bb5\u5206\u5e03\u5747\u5300\u9ad8\u5bc6\u5ea6\uff0c\u7a7a\u6c14\u652f\u6c14\u7ba1\u5f81"),
    5: ("\u80f8\u8154\u79ef\u6db2", "Pleural effusion", "\u808b\u8188\u89d2\u53d8\u949d\uff0c\u51f9\u9762\u5411\u4e0a\u5f27\u5f62\u5bc6\u5ea6\u589e\u9ad8\u5f71"),
    6: ("\u80f8\u819c\u589e\u539a", "Pleural thickening", "\u6cbf\u80f8\u58c1\u5185\u4fa7\u5e26\u72b6/\u68ad\u5f62\u5bc6\u5ea6\u589e\u9ad8\u5f71"),
}


def sep(t):
    print(f"\n{'=' * 60}\n  {t}\n{'=' * 60}")


def verify_gpu():
    try:
        out = subprocess.check_output("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader", shell=True, encoding="utf-8", timeout=10)
        for l in out.strip().split('\n'):
            p = [x.strip() for x in l.split(',')]
            marker = " <<< GPU0(\u4e3b)" if int(p[0]) == _MAIN_GPU else f" <<< GPU{int(p[0])}"
            print(f"  GPU{p[0]}: util={p[1]}, mem={p[2]}{marker}")
    except Exception:
        pass


# ========================= Step 1: YOLO检测 (GPU0) =========================

def step1_yolo(img_path: str) -> list[dict]:
    sep("Step 1: YOLO\u68c0\u6d4b")
    from ultralytics import YOLO
    torch.cuda.set_device(_MAIN_GPU)
    torch.cuda.empty_cache()
    model = YOLO(str(YOLO_BEST))
    model.to(_DEVICE_STR)
    results = model.predict(source=str(img_path), imgsz=896, conf=0.12, iou=0.45, device=_DEVICE_STR, verbose=False)
    dets = []
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        for i, b in enumerate(results[0].boxes):
            cid, cf = int(b.cls[0].item()), float(b.conf[0].item())
            xy = b.xyxy[0].cpu().numpy().tolist()
            cn, en, hint = CLASS_MAP.get(cid, (f"cls_{cid}", f"cls_{cid}", ""))
            dets.append({"id": i + 1, "class_id": cid, "class_cn": cn, "class_en": en, "confidence": cf, "bbox": [int(v) for v in xy], "hint": hint})
    print(f"\u68c0\u6d4b: {len(dets)}\u5904\u5f02\u5e38")
    for d in sorted(dets, key=lambda x: x['confidence'], reverse=True):
        x1, y1, x2, y2 = d['bbox']
        print(f"  [{d['confidence']:.1%}] {d['class_cn']} @({x1},{y1})-({x2},{y2}) {x2-x1}x{y2-y1}px")
    del model, results
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu()
    return dets


# ========================= Step 2: RAG检索 (知识库优化版) =========================

_THESIS_FILTER_KEYWORDS = [
    "\u6bd5\u4e1a\u8bbe\u8ba1", "\u6bd5\u4e1a\u8bba\u6587", "\u81f4\u8c22", "\u53c2\u8003\u6587\u732e",
    "\u7eea\u8bba", "\u7814\u7a76\u80cc\u666f\u4e0e\u610f\u4e49", "\u7814\u7a76\u73b0\u72b6",
    "\u56fd\u5185\u5916\u7814\u7a76", "\u672c\u7ae0\u5c0f\u7ed3", "\u521b\u65b0\u70b9",
    "\u81f4 \u8c22", "\u7814\u7a76\u76ee\u7684", "\u7814\u7a76\u5185\u5bb9",
    "\u7814\u7a76\u65b9\u6cd5", "\u6280\u672f\u8def\u7ebf", "\u5b9e\u9a8c\u8bbe\u8ba1",
    "\u5b9e\u9a8c\u7ed3\u679c\u4e0e\u5206\u6790", "\u7ed3\u8bba\u4e0e\u5c55\u671b",
    "\u7814\u7a76\u610f\u4e49", "\u7406\u8bba\u57fa\u7840", "\u5b66\u4f4d\u8bba\u6587",
    "\u7855\u58eb\u5b66\u4f4d", "\u535a\u58eb\u5b66\u4f4d", "\u672c\u79d1\u6bd5\u4e1a",
    "\u6307\u5bfc\u6559\u5e08", "\u5b66\u9662", "\u4e13\u4e1a\u5b66\u4f4d",
]


def _is_thesis_doc(text: str) -> bool:
    """v16增强: 多维度检测毕业论文内容"""
    head = text[:800]
    head_count = sum(1 for kw in _THESIS_FILTER_KEYWORDS if kw in head)
    if head_count >= 1:
        return True
    full_count = sum(1 for kw in _THESIS_FILTER_KEYWORDS if kw in text)
    if full_count >= 3:
        return True
    if "\u6bd5\u4e1a\u8bbe\u8ba1" in text or "\u6bd5\u4e1a\u8bba\u6587" in text:
        return True
    if "\u81f4 \u8c22" in head or ("\u81f4\u8c22" in head[:300] and len(head[:300]) > 100):
        return True
    if re.search(r'(?:\u5b66\u4f4d|\u6bd5\u4e1a|\u7855\u58eb|\u535a\u58eb|\u672c\u79d1)\s*(?:\u8bba\u6587|\u8bbe\u8ba1|\u62a5\u544a)', text):
        return True
    return False


def _bge_smart_truncate(text: str, max_tokens: int = 380) -> str:
    """v16新增: 使用BGE分词器在句子边界智能截断，保证知识块完整性"""
    text = text.strip()
    if not text:
        return text
    # 优先在句号/换行处截断
    if len(text) <= max_tokens * 2:
        return text
    # 找最后一个完整句子边界
    for punct in ['\u3002\n', '\u3002', '.\n', '\n\n']:
        idx = text.rfind(punct, max_tokens, max_tokens + 400)
        if idx > 0:
            return text[:idx + len(punct)].strip()
    # 退而求其次
    for boundary in ['\n', '\uff1b', '; ', '\uff0c']:
        idx = text.rfind(boundary, max_tokens, max_tokens + 400)
        if idx > 0:
            return text[:idx].strip()
    return text[:max_tokens * 2].strip()


def clean_pdf_text(text: str) -> str:
    """v16增强PDF乱码清理"""
    text = text.replace('\x00', '').replace('\r', '')
    text = re.sub(r'\s{3,}', '  ', text)
    latin_scatter = re.findall(r'(?:(?:[A-Za-z]\s){5,}[A-Za-z])', text)
    for sc in latin_scatter:
        fixed = sc.replace(' ', '')
        text = text.replace(sc, fixed, 1)
    cn_scatter = re.findall(r'(?:(?:[\u4e00-\u9fff])\s){4,}(?:[\u4e00-\u9fff])', text)
    for sc in cn_scatter:
        fixed = sc.replace(' ', '')
        text = text.replace(sc, fixed, 1)
    text = re.sub(r'^[\s\.\-\*\d\W]+(?=[\u4e00-\u9fffA-Z])', '', text)
    return text


def smart_truncate(text: str, max_len: int = 800) -> str:
    """智能截断"""
    text = text.strip()
    if len(text) <= max_len:
        return text
    for punct in ['\u3002', '. ', '.\n', '\n\n']:
        idx = text.rfind(punct, max_len - 200, max_len)
        if idx > max_len - 300:
            return text[:idx + len(punct)].strip() + '\u2026'
    for boundary in ['\n', '\uff1b', '; ', '\uff0c']:
        idx = text.rfind(boundary, max_len - 200, max_len)
        if idx > max_len - 300:
            return text[:idx + len(boundary)].strip() + '\u2026'
    return text[:max_len].strip() + '\u2026'


def step2_rag(dets: list[dict]) -> tuple[list[dict], int]:
    """v16: RAG检索 — 毕业论文严格过滤 + 知识块质量优化"""
    sep("Step 2: RAG\u68c0\u7d22 (\u77e5\u8bc6\u5e93\u4f18\u5316\u7248)")
    from sentence_transformers import SentenceTransformer
    import faiss

    EMBEDDING_PATHS = {"bge-base-zh-v1.5": str(BGE_DIR) if BGE_DIR else r"E:\bge-base-zh-v1.5"}
    if dets:
        cn = " ".join(d['class_cn'] for d in dets)
        queries = [f"{cn} \u80f8\u90e8X\u7ebf \u5f71\u50cf \u8bca\u65ad \u9274\u522b \u6307\u5357",
                   "\u80f8\u8154\u79ef\u6db2 chest X-ray \u653e\u5c04\u79d1 \u8bca\u65ad \u89c4\u8303"]
    else:
        queries = ["\u6b63\u5e38\u80f8\u90e8X\u7ebf \u5f71\u50cf \u653e\u5c04\u79d1 \u8bca\u65ad\u6807\u51c6"]

    all_docs, db_avail, thesis_filtered = [], 0, 0
    for mn, mp in EMBEDDING_PATHS.items():
        db_path = KNOWLEDGE_DIR / f"papers_8537_pdf_faiss_{mn}"
        if not (db_path / "index.faiss").exists():
            print(f"  {mn}: \u77e5\u8bc6\u5e93\u4e0d\u5b58\u5728")
            continue
        try:
            emb = SentenceTransformer(mp, device=_DEVICE_STR)
            idx = faiss.read_index(str(db_path / "index.faiss"))
            with open(db_path / "index.pkl", "rb") as f:
                data = pickle.load(f)
            if isinstance(data, tuple) and len(data) >= 1:
                docstore = data[0]
                docs = list(docstore._dict.values()) if hasattr(docstore, '_dict') else []
            else:
                docs = data.get("docs", [])
            print(f"  {mn}: {len(docs)}\u7bc7\u6587\u6863")
            for q in queries:
                qv = emb.encode([q], normalize_embeddings=True).astype("float32")
                D, I = idx.search(qv, k=5)
                for d, i in zip(D[0], I[0]):
                    if 0 <= i < len(docs):
                        doc = docs[i]
                        raw_text = doc.page_content if hasattr(doc, 'page_content') else str(doc)
                        raw_text = raw_text.replace('\x00', '').replace('\r', '')
                        raw_text = clean_pdf_text(raw_text)

                        if _is_thesis_doc(raw_text):
                            thesis_filtered += 1
                            continue

                        t = _bge_smart_truncate(raw_text, 380)
                        if t and len(t) > 50:
                            all_docs.append({"text": t, "score": float(d), "model": mn, "query": q})
            db_avail += 1
            del emb, idx
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  {mn}: {e}")

    all_docs.sort(key=lambda x: x["score"], reverse=True)
    seen, unique = set(), []
    for d in all_docs:
        k = d["text"][:120]
        if k not in seen:
            seen.add(k)
            unique.append(d)

    print(f"\u68c0\u7d22: {len(unique)}\u7bc7\u6587\u732e ({db_avail}\u4e2aDB), \u8fc7\u6ee4\u6bd5\u4e1a\u8bba\u6587: {thesis_filtered}\u7bc7")
    verify_gpu()
    return unique[:8], db_avail


# ========================= MinerU OCR (Qwen2VL)