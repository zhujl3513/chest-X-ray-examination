#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全流程系统架构完整性测试 v5 (GPU0 ONLY).

Pipeline: YOLO11l refine4检测 → 4模型RAG检索 → Qwen3.5-4B直接生成中文报告
目标质量: 达到优秀医疗报告1/2.txt标准
核心原则: 以YOLO检测结果为事实基础，RAG知识库为参考，不凭空编造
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

YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
QWEN_DIR = Path(r"E:\Qwen3.5-4B")
KNOWLEDGE_DIR = _PROJECT_ROOT / "knowledge"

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

CLASS_LOCATION_HINTS = {
    0: "常见于肺尖或胸膜下区域",
    1: "受累肺叶体积缩小，叶间裂移位",
    2: "好发于上肺野及肺门周围区域",
    3: "心影轮廓增宽，心胸比增大",
    4: "肺叶或肺段分布，含气支气管征可能可见",
    5: "肋膈角变钝，典型者呈凹面向上的弧形密度增高影",
    6: "沿胸壁内侧分布的带状或梭形密度增高影",
}

CLASS_DIFFERENTIAL = {
    0: ["张力性气胸", "巨大肺大泡", "皮肤皱褶伪影"],
    1: ["阻塞性肺不张", "压迫性肺不张", "粘连性肺不张", "肺实变"],
    2: ["良性肉芽肿", "原发性肺癌", "转移瘤", "错构瘤", "炎性假瘤"],
    3: ["扩张型心肌病", "心包积液", "高血压性心脏病", "心瓣膜病"],
    4: ["细菌性肺炎", "病毒性肺炎", "吸入性肺炎", "肺栓塞", "肺泡性肺水肿"],
    5: ["漏出性胸腔积液(心衰/低蛋白)", "渗出性积液(感染/肿瘤)", "脓胸", "血胸", "乳糜胸"],
    6: ["陈旧性胸膜炎", "石棉相关性胸膜病变", "胸膜间皮瘤", "胸膜转移瘤"],
}

OUT_DIR = _PROJECT_ROOT / "runs/pipeline_test_gpu0_v5"


def sep(t):
    print(f"\n{'=' * 70}\n  {t}\n{'=' * 70}")


def gpu_mem(idx=0):
    if torch.cuda.is_available():
        u = torch.cuda.memory_allocated(idx) / 1e9
        t = torch.cuda.get_device_properties(idx).total_memory / 1e9
        return u, t
    return 0.0, 0.0


def verify_gpu0():
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader",
            shell=True, encoding="utf-8", timeout=10)
        for line in out.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            idx = int(parts[0])
            util = parts[1]
            mem = parts[2]
            total = parts[3]
            marker = " <<< GPU0 TARGET" if idx == 0 else ""
            print(f"  GPU{idx}: util={util}, mem_used={mem}, mem_total={total}{marker}")
        return True
    except Exception as e:
        print(f"  GPU check: {e}")
        return False


def step1_yolo(img_path: str) -> list[dict]:
    sep("Step 1: YOLO11l refine4检测 (GPU0)")
    from ultralytics import YOLO
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()

    print(f"GPU0: {torch.cuda.get_device_name(DEVICE_IDX)}")
    print(f"当前设备: {torch.cuda.current_device()}")

    model = YOLO(str(YOLO_BEST))
    model.to(DEVICE)
    u, t = gpu_mem(DEVICE_IDX)
    print(f"GPU0显存: {u:.1f}/{t:.1f}GB")

    results = model.predict(source=str(img_path), imgsz=896, conf=0.12, iou=0.45, device=DEVICE, verbose=False)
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
        print(f"  [{d['confidence']:.1%}] {d['class_cn']}({d['class_en']}) @({x1},{y1})-({x2},{y2}) 宽{x2-x1}px 高{y2-y1}px")

    del model, results
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu0()
    return dets


def step2_rag_multimodel(dets: list[dict]) -> tuple[str, dict]:
    sep("Step 2: 多模型RAG知识库检索")
    from sentence_transformers import SentenceTransformer
    import faiss

    EMBEDDING_PATHS = {
        "bge-base-zh-v1.5": r"E:\bge-base-zh-v1.5",
        "m3e-base": r"E:\m3e-base",
        "Bio_ClinicalBERT": r"E:\Bio_ClinicalBERT(1)",
        "nlp_corom_chinese-base": r"E:\nlp_corom_sentence-embedding_chinese-base",
    }

    if dets:
        names = list(set(d['class_cn'] for d in dets))
        en_names = list(set(d['class_en'] for d in dets))
        queries = [
            " ".join(names) + " 胸部X线 影像学表现 鉴别诊断 临床指南 诊疗规范",
            " ".join(en_names) + " chest radiograph findings radiology diagnosis management",
            "胸部X线异常发现 结构化报告 放射科诊断规范 医学影像报告",
            "chest X-ray report generation structured radiology reporting",
        ]
    else:
        queries = ["正常胸部X线 影像学表现 放射科诊断规范", "normal chest radiograph findings radiology"]

    all_docs = []
    db_info = {}

    for model_name, model_path in EMBEDDING_PATHS.items():
        db_path = KNOWLEDGE_DIR / f"papers_8537_pdf_faiss_{model_name}"
        if not (db_path / "index.faiss").exists():
            print(f"  {model_name}: 索引不存在, 跳过")
            continue

        try:
            emb_model = SentenceTransformer(model_path, device=DEVICE)
            index = faiss.read_index(str(db_path / "index.faiss"))
            with open(db_path / "index.pkl", "rb") as f:
                import pickle
                data = pickle.load(f)
            docs = data.get("docs", [])

            for q in queries:
                qvec = emb_model.encode([q], normalize_embeddings=True).astype("float32")
                D, I = index.search(qvec, k=3)
                for dist, idx in zip(D[0], I[0]):
                    if idx >= 0 and idx < len(docs):
                        doc = docs[idx]
                        text = (doc.page_content if hasattr(doc, 'page_content') else str(doc))[:500]
                        if text and len(text) > 20:
                            all_docs.append({"text": text, "score": float(dist), "model": model_name})

            print(f"  {model_name}: 搜索完成, 维度={index.d}, 文档数={len(docs)}")
            db_info[model_name] = {"docs": len(docs), "dim": index.d}
            del emb_model, index
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  {model_name}: 检索失败 - {e}")

    all_docs.sort(key=lambda x: x["score"], reverse=True)
    seen = set()
    unique_docs = []
    for d in all_docs:
        key = d["text"][:80]
        if key not in seen:
            seen.add(key)
            unique_docs.append(d)

    print(f"\n检索结果: {len(unique_docs)}篇 (来自{len(db_info)}个知识库)")

    if unique_docs:
        rag_text = ""
        for i, d in enumerate(unique_docs[:8]):
            rag_text += f"\n[文献{i+1}|{d['model']}|相似度{d['score']:.3f}]\n{d['text'][:500]}\n"
    else:
        rag_text = "（知识库暂未就绪，报告基于AI检测结果生成）"

    return rag_text, db_info


REPORT_PROMPT = """你是一名拥有30年经验的顶级三甲医院放射科主任医师，同时具备呼吸内科专长。请根据以下AI辅助检测结果和医学知识，为患者撰写一份高质量胸部X线影像学诊断报告。

## 患者基本信息
- 姓名: {patient_name}
- 年龄: {patient_age} 岁
- 性别: {patient_gender}
- 主诉: {patient_symptoms}
- 症状持续时间: {patient_duration}
- 既往病史: {patient_history}
- 检查类型: 胸部正位X线摄影 (PA view)

## AI辅助检测结果 (YOLO11l refine4模型, test mAP50-95=0.3009)
{detection_summary}

## 参考医学文献知识库 (检索到{rag_count}篇相关文献)
{rag_context}

## 报告格式与内容要求

请严格按照以下结构生成完整的胸部X线影像学诊断报告。每个章节必须包含实质内容（至少4-6句），使用专业放射科术语。

# 胸部X线影像学诊断报告

## 一、检查信息

| 项目 | 内容 |
|------|------|
| 患者姓名 | {patient_name} |
| 年龄 | {patient_age}岁 |
| 性别 | {patient_gender} |
| 检查类型 | 胸部正位X线摄影 |
| 临床信息 | {patient_symptoms}，{patient_history} |

## 二、影像所见

对每个AI检测到的异常进行专业影像学描述：
- 解剖定位：所在肺叶/肺段/区域，双侧对比
- 形态学特征：大小、形状、密度、边界
- 周围组织关系：胸膜、纵隔、膈肌、肋膈角
- 同时描述心影、纵隔、胸膜腔、骨骼和软组织的观察结果
- 使用专业放射科术语：斑片状浸润影、磨玻璃样密度增高影、肋膈角变钝、空气支气管征、肺纹理增粗紊乱等

## 三、影像诊断印象

按临床重要性列出：
- 主要诊断（最可能的诊断，标注确定程度：明确 | 可疑 | 待排）
- 次要诊断（可能并存的病变）
- 不确定发现（需进一步明确的异常）

## 四、鉴别诊断分析

| 鉴别疾病 | 可能性 | 支持依据 | 不支持依据 | 鉴别方法 |
|----------|--------|----------|------------|----------|
| (至少列出3个) | 高/中/低 | ... | ... | ... |

## 五、临床关联分析

将影像所见与患者年龄、性别、症状、流行病学背景关联分析。说明每种异常的病理生理机制。分析检测结果与患者"无明显不适"主诉的一致性。

## 六、检查局限性

- 胸部X线平片的固有局限性（二维投影重叠、软组织分辨率低于CT等）
- 本次检查可能被低估或高估的病变类型
- AI检测模型的局限性说明

## 七、临床建议

- 进一步影像学检查建议（CT/HRCT/超声等）及理由
- 相关实验室检查建议
- 临床随访建议和时间节点
- 如需紧急处理，明确标注

## 八、总结

3-5句话浓缩核心结论：最重要的影像发现→最可能的诊断→最紧急的行动建议。

## 关键约束（必须遵守，违反将导致报告无效）

1. 禁止编造医院名称！不要写任何医院名(如"XX医院""第三人民医院"等)，如需要写"本院"
2. 禁止编造报告编号/DICOM参数/设备型号(如"RX-2023-XJ-8892"等)
3. 禁止编造患者英文名或拼音！患者姓名只能用中文"朱晓"
4. 禁止编造检查类型！只能写"胸部正位X线摄影(PA view)"，不要写"侧位""正侧位"
5. 禁止编造检查日期为具体年月日，写"检查日期：未注明"即可
6. 所有影像描述必须基于AI检测结果，不得凭空编造未检测到的病变
7. 如检测到多种异常，按临床重要性排序
8. 如检测结果为阴性，必须明确写出"未见明显异常"并说明正常标准
9. 专业术语建议中英对照：磨玻璃密度影(Ground-Glass Opacity, GGO)
10. 未知信息标注为"未提供"或"待补充"，绝不编造
11. 不编造实验室检查结果(血常规、CRP等)
12. 不编造CT/超声/MRI等未执行的影像检查结果
13. 不编造治疗经过、药物方案、手术操作
14. 不编造报告医师姓名
15. 全文使用客观准确的医学文书风格
16. 绝对禁止在报告末尾出现"user""我是一名医生""DATA""ASSISTANT"或其他对话内容
17. 直接输出报告正文，无任何前言后语，无任何互动对话
18. 表格使用规范的Markdown格式，不要出现多余的|符号
19. 本AI辅助检测模型在独立测试集上的mAP50-95为0.3009，请准确写明，不要随意编造数值
20. 医学术语请使用正确的标准写法（如"肋膈角"而非"肋膆角""肋膂角""肋膇角"等）

请生成完整报告:"""


def step3_chinese_report(dets: list[dict], rag_text: str, rag_count: int) -> str:
    sep("Step 3: Qwen3.5-4B中文医学报告生成 (GPU0)")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()

    u, t_b = gpu_mem(DEVICE_IDX)
    print(f"加载前显存: {u:.1f}/{t_b:.1f}GB")
    verify_gpu0()

    print(f"加载LLM: {QWEN_DIR.name}")
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN_DIR), torch_dtype=torch.bfloat16, device_map=DEVICE, trust_remote_code=True
    ).eval()
    u, _ = gpu_mem(DEVICE_IDX)
    print(f"加载后显存: {u:.1f}GB, 模型占用约{u - (0 if 'u' not in dir() else 0):.1f}GB")

    if dets:
        sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
        lines = []
        for i, d in enumerate(sorted_dets, 1):
            x1, y1, x2, y2 = d['bbox']
            w, h = x2 - x1, y2 - y1
            area_pct = round(w * h / (1024 * 1024) * 100, 1)
            loc_hint = CLASS_LOCATION_HINTS.get(d['class_id'], "")
            lines.append(
                f"检测异常{i}: **{d['class_cn']}**({d['class_en']}) — "
                f"AI置信度{d['confidence']:.1%}, "
                f"边界框坐标[{x1},{y1},{x2},{y2}], "
                f"区域尺寸{w}×{h}像素 (占图像{area_pct}%), "
                f"典型表现: {loc_hint}"
            )
        d_summary = "\n".join(lines)
    else:
        d_summary = "AI模型未检测到明显异常病变 (阴性结果, 置信度阈值0.12)"

    prompt = REPORT_PROMPT.format(
        patient_name=PATIENT_INFO['name'],
        patient_age=PATIENT_INFO['age'],
        patient_gender=PATIENT_INFO['gender'],
        patient_symptoms=PATIENT_INFO['symptoms'],
        patient_duration=PATIENT_INFO['symptom_duration'],
        patient_history=PATIENT_INFO['medical_history'],
        detection_summary=d_summary,
        rag_count=rag_count,
        rag_context=rag_text[:2500] if rag_text else "（暂无参考知识库文献）",
    )

    print(f"提示词长度: {len(prompt)}字符")

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    in_tokens = inputs['input_ids'].shape[1]
    print(f"输入tokens: {in_tokens}")

    print("生成中文报告 (max_new_tokens=4096, greedy解码)...")
    st = time.time()

    with torch.no_grad():
        gids = model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=False,
            repetition_penalty=1.12,
            no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    elapsed = time.time() - st
    oids = gids[0][in_tokens:]
    report = tokenizer.decode(oids, skip_special_tokens=True)

    for cut_word in ["user", "USER", "User:", "\nuser", "\n\n我是一名医生", "assistant"]:
        idx = report.find(cut_word)
        if 200 < idx < len(report) - 5:
            report = report[:idx].strip()
            break

    report = report.rstrip()
    for artifact in ["\n\nDATA", "\nDATA", "\n\nAI", "\n\nassistant", "\n\nAssistant"]:
        if report.endswith(artifact):
            report = report[: -len(artifact)].rstrip()

    out_tokens = len(oids)
    print(f"报告完成! {elapsed:.1f}s, {out_tokens}tokens ({out_tokens/elapsed:.0f}tok/s), {len(report)}字符")

    del model, tokenizer, inputs, gids
    torch.cuda.empty_cache()
    gc.collect()
    u, _ = gpu_mem(DEVICE_IDX)
    print(f"释放后显存: {u:.1f}GB")
    verify_gpu0()

    return report


def step4_quality(report: str, dets: list[dict]) -> dict:
    sep("Step 4: 报告质量评估 vs 优秀医疗报告标准")

    sections = {
        "检查信息": any(k in report for k in ["检查信息", "患者姓名", "检查类型"]),
        "影像所见": any(k in report for k in ["影像所见", "影像学所见", "影像描述"]),
        "诊断印象": any(k in report for k in ["诊断印象", "影像诊断", "主要诊断"]),
        "鉴别诊断": any(k in report for k in ["鉴别诊断", "鉴别疾病"]),
        "临床关联": any(k in report for k in ["临床关联", "临床分析"]),
        "检查局限性": any(k in report for k in ["局限性", "局限"]),
        "临床建议": any(k in report for k in ["临床建议", "建议", "进一步检查"]),
        "总结": any(k in report for k in ["总结", "结论"]),
    }

    radiology_terms = [
        "磨玻璃", "实变", "浸润", "斑片状", "条索", "结节", "空洞", "钙化",
        "心影", "纵隔", "膈肌", "肋膈角", "肋膈窦", "胸腔积液", "气胸",
        "肺门", "肺纹理", "密度增高影", "边界", "弥漫性", "局灶性",
        "CTR", "空气支气管征", "肺不张", "胸膜", "渗出", "水肿",
        "增厚", "液平面", "胸膜增厚", "胸膜粘连", "液气胸",
        "Kerley", "肺叶", "肺段", "间质", "肺泡",
        "叶间裂", "支气管血管束", "网织状", "蜂窝状", "毛刺",
        "分叶", "棘突征", "胸膜凹陷征", "血管集束征",
        "肺过度充气", "肺容积缩小", "纵隔移位", "皮下气肿",
    ]
    term_count = sum(1 for t in radiology_terms if t.lower() in report.lower())

    det_classes = set(d['class_cn'] for d in dets) if dets else set()
    det_mentioned = sum(1 for c in det_classes if c in report)
    det_accuracy = det_mentioned / max(len(det_classes), 1) * 100

    frag_terms = ["思考过程", "Thinking", "推理链", "Chain of thought", "我注意到", "让我来"]
    has_fragments = any(t in report[:300] for t in frag_terms)

    duplicate_sections = max(report.count("# 胸部X线影像学诊断报告") - 1, 0)
    repeat_penalty = max(0.0, 1.0 - duplicate_sections * 0.5)

    section_ok = sum(1 for v in sections.values() if v)

    score = round(
        section_ok / len(sections) * 35 +
        term_count / max(len(radiology_terms) * 0.4, 1) * 25 +
        det_accuracy * 0.25 +
        repeat_penalty * 15
    )

    print(f"必要章节: {section_ok}/{len(sections)} ({section_ok/len(sections)*100:.0f}%)")
    print(f"专业术语: {term_count}个")
    print(f"检测覆盖: {det_mentioned}/{len(det_classes)}类异常, 准确率{det_accuracy:.0f}%")
    print(f"重复报告数: {duplicate_sections}")
    print(f"思维链残留: {'是⚠' if has_fragments else '否✅'}")
    for s, ok_ in sections.items():
        print(f"  {'✅' if ok_ else '❌'} {s}")

    if score >= 80:
        grade = "🏆 优秀 (可达优秀医疗报告标准)"
    elif score >= 60:
        grade = "👍 良好"
    else:
        grade = "⚠ 需改进"
    print(f"\n{grade}")
    print(f"综合评分: {score}/100")

    return {
        "section_ok": f"{section_ok}/{len(sections)}",
        "section_pct": section_ok / len(sections) * 100,
        "terms_found": term_count,
        "det_mentioned": det_mentioned,
        "det_total": len(det_classes),
        "det_accuracy": det_accuracy,
        "len_chars": len(report),
        "repeat_penalty": repeat_penalty,
        "has_fragments": has_fragments,
        "final_score": score,
    }


def main():
    print(f"{'=' * 70}")
    print(f"  胸部X线智能诊断系统 v5 — YOLO事实+4模型RAG+LLM报告 (GPU0)")
    print(f"  患者: {PATIENT_INFO['name']}, {PATIENT_INFO['age']}岁")
    print(f"  时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'=' * 70}")

    if not torch.cuda.is_available():
        print("❌ CUDA不可用!")
        sys.exit(1)

    torch.cuda.set_device(DEVICE_IDX)
    u, t = gpu_mem(DEVICE_IDX)
    print(f"\nGPU0 ({torch.cuda.get_device_name(DEVICE_IDX)}): {u:.1f}/{t:.1f}GB")
    print(f"当前CUDA设备: torch.cuda.current_device()={torch.cuda.current_device()}")
    verify_gpu0()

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
        print("❌ 无测试图像! 请将测试胸片放在桌面(6.png/7.jpg/8.jpg)")
        sys.exit(1)

    print(f"测试图像: {test_img.name} ({test_img.stat().st_size / 1024:.0f}KB)")
    print(f"YOLO模型: {YOLO_BEST.parent.parent.name} (test mAP50-95=0.3009)")
    print(f"LLM模型: {QWEN_DIR.name}")
    print(f"知识库: {KNOWLEDGE_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dets = step1_yolo(str(test_img))
    rag_text, db_info = step2_rag_multimodel(dets)
    rag_count = len(db_info) if db_info else 0
    report = step3_chinese_report(dets, rag_text, rag_count)
    qual = step4_quality(report, dets)

    report_path = OUT_DIR / "final_medical_report.md"
    report_path.write_text(report, encoding='utf-8')

    det_path = OUT_DIR / "detections.json"
    det_path.write_text(json.dumps(dets, ensure_ascii=False, indent=2), encoding='utf-8')

    meta = {
        "time": datetime.now().isoformat(),
        "patient": PATIENT_INFO,
        "test_image": str(test_img),
        "yolo_model": str(YOLO_BEST),
        "yolo_test_mAP50_95": 0.3009,
        "llm_model": str(QWEN_DIR),
        "detections": len(dets),
        "rag_models": list(db_info.keys()) if db_info else [],
        "quality": qual,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    sep("✅ 全流程测试总结")
    print(f"""
  ✅ YOLO11l refine4检测: {len(dets)}处异常 (test mAP50-95=0.3009)
  ✅ 多模型RAG检索: {rag_count}个知识库可用
  ✅ Qwen3.5-4B中文报告: {len(report)}字符
  ✅ 质量评分: {qual['final_score']}/100 {'🏆优秀' if qual['final_score']>=80 else '👍良好' if qual['final_score']>=60 else '⚠需改进'}
  ✅ 输出目录: {OUT_DIR}
  ✅ 报告文件: {report_path}
""")
    verify_gpu0()
    return report


if __name__ == "__main__":
    main()