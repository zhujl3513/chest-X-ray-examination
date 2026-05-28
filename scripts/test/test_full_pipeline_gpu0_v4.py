#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全流程系统架构完整性测试 v4 (GPU0) — 基于YOLO事实的医学报告生成.

Pipeline: YOLO11l检测 → RAG检索 → Qwen3.5-4B直接生成中文报告
关键改进: 
1. 不使用VLM独立分析(避免幻觉), 以YOLO检测结果为事实基础
2. 固定max_new_tokens+强制停止避免重复
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.8"

import torch
from PIL import Image

DEVICE = "cuda:0"
DEVICE_IDX = 0

YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_896_revive_20260521_r12/weights/best.pt"
QWEN_DIR = Path(r"E:\Qwen3.5-4B")
KNOWLEDGE_DIR = _PROJECT_ROOT / "knowledge"
EMBED_DIR = Path(r"E:\bge-base-zh-v1.5")

PATIENT_INFO = {
    "name": "朱晓",
    "age": "43",
    "gender": "男",
    "symptoms": "无明显不适，健康体检",
    "symptom_duration": "无",
    "medical_history": "无既往病史，无吸烟史，无家族遗传病史",
}

CLASS_CN = {0: "气胸", 1: "肺不张", 2: "结节/肿块", 3: "心影增大", 4: "肺实变", 5: "胸腔积液", 6: "胸膜增厚"}
CLASS_EN = {0: "Pneumothorax", 1: "Atelectasis", 2: "Nodule/Mass", 3: "Cardiomegaly", 4: "Consolidation", 5: "Pleural effusion", 6: "Pleural thickening"}

OUT_DIR = _PROJECT_ROOT / "runs/pipeline_test_gpu0_v4"


def sep(t):
    print(f"\n{'=' * 70}\n  {t}\n{'=' * 70}")


def gpu_mem(idx=0):
    if torch.cuda.is_available():
        u = torch.cuda.memory_allocated(idx) / 1e9
        t = torch.cuda.get_device_properties(idx).total_memory / 1e9
        return u, t
    return 0.0, 0.0


def step1_yolo(img_path: str) -> list[dict]:
    sep("Step 1: YOLO11l检测(GPU0)")
    from ultralytics import YOLO
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()

    model = YOLO(str(YOLO_BEST))
    model.to(DEVICE)
    u, t = gpu_mem(DEVICE_IDX)
    print(f"GPU0显存: {u:.1f}/{t:.1f}GB")

    results = model.predict(source=str(img_path), imgsz=896, conf=0.15, iou=0.45, device=DEVICE, verbose=False)
    dets = []
    if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
        for i, b in enumerate(results[0].boxes):
            cid = int(b.cls[0].item())
            cf = float(b.conf[0].item())
            xy = b.xyxy[0].cpu().numpy().tolist()
            dets.append({
                "id": i + 1,
                "class_id": cid,
                "class_en": CLASS_EN.get(cid, f"cls_{cid}"),
                "class_cn": CLASS_CN.get(cid, f"未知{cid}"),
                "confidence": cf,
                "bbox": [int(v) for v in xy],
            })

    print(f"检测结果: {len(dets)}处异常")
    for d in sorted(dets, key=lambda x: x['confidence'], reverse=True):
        x1, y1, x2, y2 = d['bbox']
        print(f"  [{d['confidence']:.1%}] {d['class_cn']}({d['class_en']}) @({x1},{y1})-({x2},{y2})")

    del model, results
    torch.cuda.empty_cache()
    gc.collect()
    return dets


def step2_rag(dets: list[dict]) -> str:
    sep("Step 2: RAG知识库检索")
    names = [d['class_cn'] for d in dets] if dets else ["肺炎", "胸部"]
    query = " ".join(names) + " 胸部X线 影像学表现 鉴别诊断 临床指南"

    rp = KNOWLEDGE_DIR / "unified_pneumonia_rag_v2_20260522_0026"
    if not (rp / "index.faiss").exists():
        alts = sorted([p for p in KNOWLEDGE_DIR.glob("*/index.faiss") if p.parent.is_dir()])
        if alts:
            rp = alts[-1].parent
        else:
            return ""

    print(f"RAG库: {rp.name}")
    print(f"查询: {query[:100]}")

    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS

        emb = HuggingFaceEmbeddings(
            model_name=str(EMBED_DIR),
            model_kwargs={'device': DEVICE},
            encode_kwargs={'normalize_embeddings': True}
        )
        vs = FAISS.load_local(str(rp), emb, allow_dangerous_deserialization=True)
        docs_with_scores = vs.similarity_search_with_score(query, k=3)
        parts = []
        for i, (doc, score) in enumerate(docs_with_scores):
            if doc.page_content:
                text = doc.page_content.strip()
                if len(text) > 10:
                    parts.append(f"[文献{i + 1}|相似度{score:.3f}]\n{text[:600]}")
        ctx = "\n\n---\n\n".join(parts)
        print(f"检索到{len(parts)}篇文献")
        return ctx
    except Exception as e:
        print(f"RAG: {e}")
        return ""


REPORT_PROMPT = """你是一名拥有30年经验的顶级三甲医院放射科主任医师。请根据以下AI辅助检测结果和医学知识，为患者撰写一份高质量胸部X线影像学报告。

## 患者基本信息
姓名: {patient_name}
年龄: {patient_age} 岁
性别: {patient_gender}
主诉: {patient_symptoms}
症状持续时间: {patient_duration}
既往病史: {patient_history}

## AI辅助检测结果 (YOLO11l模型, 置信度阈值0.15)
{detection_summary}

## 参考医学文献知识
{rag_context}

## 报告格式要求

请严格按照以下格式生成完整的中文医学影像报告。每个章节至少写4-6句实质性内容，使用专业放射科术语。

# 胸部X线深度影像分析报告

## 🔍 主要影像发现
(描述胸片质量、体位、双侧肺野对照、心影大小、纵隔、膈肌、肋膈角、软组织等。对每个检测到的异常进行详细影像学描述: 位置、大小、密度、边界、形态特征。使用放射科专业术语如: 磨玻璃密度影(GGO)、斑片状浸润影、肺纹理增粗紊乱、肋膈角变钝等。)

## 🩺 鉴别诊断与推理
(针对检测到的主要异常, 列出至少3个可能的鉴别诊断, 每个诊断包含: 支持依据、不支持依据、可能性评级(高/中/低)、推荐的确诊检查方法。必须基于实际检测结果推理, 不能凭空编造不存在于图像中的病变。)

## 📊 临床关联分析
(将影像所见与患者年龄、性别、症状、流行病学背景关联。说明每种异常可能的病理生理机制。对比典型与非典型表现。分析检测结果与患者"无明显不适"主诉之间的一致性或矛盾性。)

## ⚠️ 风险分层与警示
(量化核心风险等级、指出可能被漏诊/误诊的影像学陷阱、需要警惕的潜在并发症、紧急程度评估(低/中/高/危急)、是否需要立即通知临床医生。)

## ✅ 临床路径建议
### A. 即刻行动(<1小时)
### B. 黄金窗口(6-24小时内)
### C. 疗效评估节点(1-4周)
### D. 随访与预防建议(3-6个月)

## 📌 总结
(3-5句话浓缩核心结论: 最重要的影像发现→最可能的诊断→最紧急的行动建议。必须与检测结果一致, 不能夸大或缩小。)

## ⚠ 关键约束
- 所有描述必须基于提供的AI检测结果, 不得凭空捏造未检测到的病变
- 如检测到多种异常, 按临床重要性排序
- 如检测结果为阴性, 必须明确写出"未见明显异常"并说明正常标准
- 专业术语建议中英对照格式: 磨玻璃密度影(Ground-Glass Opacity, GGO)
- 全文使用客观、准确的医学文书风格

请生成完整报告:"""


def step3_chinese_report(dets: list[dict], rag_ctx: str) -> str:
    sep("Step 3: Qwen3.5-4B中文医学报告(GPU0)")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()

    u, t = gpu_mem(DEVICE_IDX)
    print(f"加载前显存: {u:.1f}/{t:.1f}GB")

    if not QWEN_DIR.exists():
        alts = [Path(r"E:\Qwen3.5-2B"), Path(r"E:\Qwopus3.5-9B-v3.5")]
        for alt in alts:
            if alt.exists():
                print(f"使用备用LLM: {alt.name}")
                qwen_dir = alt
                break
        else:
            raise FileNotFoundError(f"LLM不存在: {QWEN_DIR}")
    else:
        qwen_dir = QWEN_DIR

    print(f"加载: {qwen_dir.name}")
    model = AutoModelForCausalLM.from_pretrained(
        str(qwen_dir), torch_dtype=torch.bfloat16, device_map=DEVICE, trust_remote_code=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(qwen_dir), trust_remote_code=True)
    u, _ = gpu_mem(DEVICE_IDX)
    print(f"加载后显存: {u:.1f}GB")

    if dets:
        sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
        lines = []
        for i, d in enumerate(sorted_dets, 1):
            x1, y1, x2, y2 = d['bbox']
            lines.append(f"{i}. **{d['class_cn']}**({d['class_en']}) — 置信度{d['confidence']:.1%}, 位置({x1},{y1})-({x2},{y2}), 宽{x2 - x1}px 高{y2 - y1}px")
        d_summary = "\n".join(lines)
    else:
        d_summary = "未检测到明显异常病变 (阴性结果)"

    rag_text = rag_ctx if rag_ctx else "（暂无参考文献）"

    prompt = REPORT_PROMPT.format(
        patient_name=PATIENT_INFO['name'],
        patient_age=PATIENT_INFO['age'],
        patient_gender=PATIENT_INFO['gender'],
        patient_symptoms=PATIENT_INFO['symptoms'],
        patient_duration=PATIENT_INFO['symptom_duration'],
        patient_history=PATIENT_INFO['medical_history'],
        detection_summary=d_summary,
        rag_context=rag_text[:2000],
    )

    print(f"提示词: {len(prompt)}字符")

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    print(f"输入tokens: {inputs['input_ids'].shape[1]}")

    print("生成中文报告 (max_new_tokens=3072, temperature=0.7, top_p=0.9)...")
    st = time.time()
    with torch.no_grad():
        gids = model.generate(
            **inputs,
            max_new_tokens=3072,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    elapsed = time.time() - st
    oids = gids[0][inputs['input_ids'].shape[1]:]
    report = tokenizer.decode(oids, skip_special_tokens=True)
    print(f"报告完成! {elapsed:.1f}s, {len(report)}字符")

    del model, tokenizer, inputs, gids
    torch.cuda.empty_cache()
    gc.collect()
    u, _ = gpu_mem(DEVICE_IDX)
    print(f"释放后显存: {u:.1f}GB")
    return report


def step4_quality(report: str) -> dict:
    sep("Step 4: 报告质量评估")

    sections = {
        "主要影像发现": any(k in report for k in ["主要影像发现", "影像发现", "🔍"]),
        "鉴别诊断": any(k in report for k in ["鉴别诊断", "🩺"]),
        "临床关联": any(k in report for k in ["临床关联", "📊"]),
        "风险分层": any(k in report for k in ["风险分层", "⚠️"]),
        "临床路径": any(k in report for k in ["临床路径", "✅"]),
        "总结": any(k in report for k in ["总结", "📌"]),
    }

    terms = [
        "磨玻璃", "实变", "浸润", "斑片状", "条索", "结节", "空洞", "心影", "纵隔",
        "膈肌", "肋膈角", "胸腔积液", "气胸", "肺门", "肺纹理", "密度增高影", "边界",
        "弥漫性", "局灶性", "CTR", "空气支气管征", "肺不张", "胸膜", "钙化",
        "渗出", "水肿", "增厚", "液平面",
    ]
    term_count = sum(1 for t in terms if t.lower() in report.lower())
    section_ok = sum(1 for v in sections.values() if v)
    repeat_penalty = 1.0
    if len(report) > 6000:
        dup = max(report.count("主要影像发现") - 1, 0)
        repeat_penalty = max(0.0, 1.0 - dup * 0.3)

    q = {
        "section_ok": f"{section_ok}/{len(sections)}",
        "section_pct": section_ok / len(sections) * 100,
        "terms_found": term_count,
        "terms_total": len(terms),
        "term_pct": term_count / len(terms) * 100,
        "len_chars": len(report),
        "repeat_penalty": repeat_penalty,
        "final_score": round((section_ok / len(sections) * 0.4 + term_count / len(terms) * 0.3 + repeat_penalty * 0.3) * 100),
    }

    print(f"章节: {section_ok}/{len(sections)} ({q['section_pct']:.0f}%)")
    print(f"术语: {term_count}/{len(terms)} ({q['term_pct']:.0f}%)")
    print(f"长度: {len(report)}字符")
    print(f"重复惩罚: {repeat_penalty}")
    for s, ok_ in sections.items():
        print(f"  {'✅' if ok_ else '❌'} {s}")

    if q['final_score'] >= 80:
        grade = "🏆 优秀"
    elif q['final_score'] >= 60:
        grade = "👍 良好"
    else:
        grade = "⚠ 需改进"
    print(f"\n{grade} 综合评分: {q['final_score']}/100")
    return q


def main():
    print(f"{'=' * 70}")
    print(f"  胸部X线智能诊断系统 v4 — YOLO事实+LLM报告 (GPU0)")
    print(f"  时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'=' * 70}")

    if not torch.cuda.is_available():
        print("❌ CUDA不可用!")
        sys.exit(1)

    u, t = gpu_mem(DEVICE_IDX)
    print(f"\nGPU0 ({torch.cuda.get_device_name(DEVICE_IDX)}): {u:.1f}/{t:.1f}GB")

    candidates = [
        Path(r"C:\Users\46523\Desktop\6.png"),
        Path(r"C:\Users\46523\Desktop\7.jpg"),
        Path(r"C:\Users\46523\Desktop\8.jpg"),
    ]
    test_img = next((p for p in candidates if p.exists()), None)
    if not test_img:
        import glob as g
        imgs = g.glob(str(_PROJECT_ROOT / "datasets/**/*.jpg"), recursive=True)
        test_img = Path(imgs[0]) if imgs else None

    if not test_img:
        print("❌ 无测试图像!")
        sys.exit(1)

    print(f"测试图像: {test_img}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dets = step1_yolo(str(test_img))
    rag_ctx = step2_rag(dets)
    report = step3_chinese_report(dets, rag_ctx)
    qual = step4_quality(report)

    (OUT_DIR / "final_medical_report.md").write_text(report, encoding='utf-8')
    (OUT_DIR / "detections.json").write_text(json.dumps(dets, ensure_ascii=False, indent=2), encoding='utf-8')
    meta = {"time": datetime.now().isoformat(), "dets": len(dets), "qual": qual, "model": str(YOLO_BEST)}
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    sep("全流程测试总结")
    print(f"""
  ✅ YOLO11l检测: {len(dets)}处异常
  ✅ RAG检索: {'成功' if rag_ctx else '失败(不影响流程)'}
  ✅ 中文报告: {len(report)}字符
  ✅ 质量评分: {qual['final_score']}/100
  ✅ 输出目录: {OUT_DIR}
""")
    return report


if __name__ == "__main__":
    main()