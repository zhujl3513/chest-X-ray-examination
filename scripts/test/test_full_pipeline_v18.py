#!/usr/bin/env python3
"""
v18: 融合Streamlit结构化数据 + Qwen3.5-4B自由生成 + enable_thinking
- 算法预计算所有结构化临床数据（严重度、位置、鉴别诊断、风险评估）
- 单次LLM调用生成完整报告（非逐节生成）
- 启用思考模式，max_new_tokens=8192
- 思考过程保存为智能体记忆
"""
import sys, os, time, json, re, gc, random, io, subprocess
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts" / "report"))

import torch
import torch.nn.functional as F

# ════════════════════════════════════════
# 配置常量
# ════════════════════════════════════════
_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
_SECOND_GPU = 0 if _NUM_GPUS >= 2 else None
_MODEL_NAME_SHORT = "Qwen3.5-4B"
_MODEL_PATH = Path("E:/Qwen3.5-4B")
_EMBEDDING_PATH = Path("E:/Qwen3-Embedding-4B")
_RERANKER_PATH = Path("E:/qwen3-reranker-4B")
_KB_PATH = Path("E:/biyesheji/knowledge/Qwen3-Embedding-4B_combined_v17")
_VALID_DIR = Path("E:/biyesheji/datasets/rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15_subset_t6000_v0_te0_p0_82_s4292/valid")
_YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
_OUTPUT_DIR = _PROJECT_ROOT / "runs" / "pipeline_test_v18"
_RECORDS_DIR = _PROJECT_ROOT / "runs" / "pipeline_test_v18" / "thinking_records"
_IMGSZ = 896
_CONF = 0.12
_IOU = 0.45
_MAX_NEW_TOKENS = 8192

CLASS_MAP = {
    0: ("气胸", "Pneumothorax"),
    1: ("肺不张", "Ateleasis"),
    2: ("结节/肿块", "Nodule/Mass"),
    3: ("心影增大", "Cardiomegaly"),
    4: ("肺实变", "Consolidation"),
    5: ("胸腔积液", "Pleural effusion"),
    6: ("胸膜增厚", "Pleural thickening"),
}

PATIENT = {"name": "朱晓", "age": 43, "gender": "男", "symptoms": "无明显不适，健康体检", "symptom_duration": "无", "medical_history": "无"}

# ════════════════════════════════════════
# 疾病知识库（来自medical_report_engine）
# ════════════════════════════════════════
from scripts.utils.medical_knowledge_base import get_simplified_knowledge

DISEASE_KB = get_simplified_knowledge(class_ids=[0, 1, 2, 3, 4, 5, 6])


# ════════════════════════════════════════
# 辅助函数
# ════════════════════════════════════════
_ENG_PAT = re.compile(r'[a-zA-Z]')

def _is_english_output(text: str) -> bool:
    text = text.strip()
    if len(text) < 20: return False
    en_cnt = len(_ENG_PAT.findall(text[:500]))
    cn_cnt = sum(1 for c in text[:500] if '\u4e00' <= c <= '\u9fff')
    return en_cnt > max(cn_cnt * 0.8, 30)

def _is_thesis_doc(text: str) -> bool:
    return bool(re.search(r'(arXiv|IEEE|doi\.org|conference|proceedings|et al\.|Fig\.\s*\d)', text[:400]))

def _is_llm_prompt_fragment(text: str) -> bool:
    flags = ['写作要求', '禁止输出', '绝对禁止', '必须用中文', '仅直接输出',
             '患者画像', '三甲医院', '主任医师', '写作格式', '请基于']
    return sum(1 for f in flags if f in text[:300]) >= 3

def _describe_location(x1, y1, x2, y2, img_w, img_h) -> str:
    cx = (x1 + x2) / 2 / max(img_w, 1)
    cy = (y1 + y2) / 2 / max(img_h, 1)
    h = "左上" if cx < 0.4 and cy < 0.4 else "右上" if cx > 0.6 and cy < 0.4 else "左下" if cx < 0.4 and cy > 0.6 else "右下" if cx > 0.6 and cy > 0.6 else "左中" if cx < 0.4 else "右中" if cx > 0.6 else "上中" if cy < 0.4 else "下中" if cy > 0.6 else "中央"
    return f"{h}肺野"

def _assess_severity(confidence, class_index, area_ratio, location) -> str:
    if confidence > 0.8 and area_ratio > 0.1: return "severe"
    if confidence > 0.6 and area_ratio > 0.05: return "moderate"
    if confidence > 0.4: return "mild"
    return "minimal"

def _severity_cn(level):
    return {"critical":"危重", "severe":"重度", "moderate":"中度", "mild":"轻度", "minimal":"轻微"}.get(level, level)

def _analyze_consistency(findings, patient):
    symptoms = patient.get("symptoms", "")
    has_respiratory = any(kw in symptoms for kw in ["咳嗽","咳痰","发热","胸闷","气促","呼吸困难","胸痛"])
    has_cardiac = any(kw in symptoms for kw in ["心悸","胸闷","水肿","端坐"])
    finding_cats = set(f.get("category","") for f in findings)
    if not symptoms or symptoms == "未填写": return "患者症状信息缺失，无法进行文本-影像一致性验证。建议补充完整临床信息。"
    if not findings: return "患者有临床症状但AI未检测到影像异常，建议临床医生进一步检查排查（如CT）。"
    lines = []
    if has_respiratory and ("肺实质病变" in finding_cats or "胸膜病变" in finding_cats): lines.append("患者呼吸道症状与AI检出的肺部/胸膜病变方向一致")
    if has_cardiac and "心脏病变" in finding_cats: lines.append("患者心脏相关症状与AI检出的心脏病变一致")
    return "；".join(lines) if lines else "患者症状与AI发现之间未见明显方向矛盾，但信息不足以进行确切一致性评估。"

def _collect_urgent_actions(findings):
    actions = []
    for f in findings:
        for rf in f.get("red_flags", []):
            if any(kw in rf for kw in ["紧急","立即","急症","危及"]): actions.append(rf)
    return list(dict.fromkeys(actions))

def _build_risk_details(findings):
    severe_findings = [f for f in findings if f.get("severity_level") in ("critical","severe")]
    if not severe_findings and len(findings) <= 2:
        return "当前AI发现的严重程度较低，但需结合具体临床表现综合判断。"
    parts = []
    for f in findings:
        cn = f.get("class_cn","")
        if "实变" in cn: parts.append("实变病变建议结合CURB-65评分评估肺炎严重度")
        if "心影" in cn or "心脏" in cn: parts.append("心脏增大建议结合BNP及心脏超声评估心衰风险")
        if "气胸" in cn: parts.append("气胸需立即评估压缩程度，排除张力性气胸")
        if "结节" in cn or "肿块" in cn: parts.append("占位性病变建议按Fleischner指南进行恶性风险评估")
    return "；".join(parts) if parts else "结合临床进一步评估风险。"

def clean_pdf_text(raw):
    raw = raw.replace('\n', ' ').replace('\\n', ' ').replace('\t', ' ')
    raw = re.sub(r'#+\s*', '', raw)
    raw = re.sub(r'\s+', ' ', raw).strip()
    return raw

def extract_paper_id(source):
    m = re.search(r'(\d{4}\.\d{4,}(?:v\d+)?)', source)
    return m.group(1) if m else None

# ════════════════════════════════════════
# Step 0: 影像选择
# ════════════════════════════════════════
def step0_select_images():
    valid_files = sorted(f for f in os.listdir(str(_VALID_DIR)) if f.lower().endswith(('.jpg','.jpeg','.png')))
    if not valid_files:
        raise FileNotFoundError(f"VALID_DIR无图片: {_VALID_DIR}")
    k = random.randint(1, min(3, len(valid_files)))
    selected = random.sample(valid_files, k)
    paths = [str(_VALID_DIR / f) for f in selected]
    return paths

# ════════════════════════════════════════
# Step 1: YOLO检测 + 结构化临床数据
# ════════════════════════════════════════
def step1_yolo_and_structured(image_paths):
    from ultralytics import YOLO
    torch.cuda.set_device(_MAIN_GPU)
    torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"  Step 1: YOLO检测 + 结构化数据构建")
    print(f"{'='*60}")
    print(f"  测试图像: {len(image_paths)}张")

    model = YOLO(str(_YOLO_BEST))
    all_dets = []
    img_dims = []

    for ip in image_paths:
        img = Image.open(ip).convert("RGB")
        img_w, img_h = img.size
        img_dims.append((img_w, img_h))
        results = model.predict(source=img, imgsz=_IMGSZ, conf=_CONF, iou=_IOU, device=f"cuda:{_MAIN_GPU}", verbose=False)

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            for b in results[0].boxes:
                cid = int(b.cls[0].item())
                cf = float(b.conf[0].item())
                xy = b.xyxy[0].cpu().numpy().tolist()
                cn, en = CLASS_MAP.get(cid, (f"cls_{cid}", f"cls_{cid}"))
                bw, bh = xy[2] - xy[0], xy[3] - xy[1]
                pixel_area = bw * bh
                img_ratio = pixel_area / (img_w * img_h) if img_w * img_h > 0 else 0
                est_area_cm2 = img_ratio * 1500
                loc = _describe_location(xy[0], xy[1], xy[2], xy[3], img_w, img_h)
                sev = _assess_severity(cf, cid, img_ratio, (xy[0],xy[1],xy[2],xy[3],img_w,img_h))
                all_dets.append({
                    "class_cn": cn, "class_en": en, "class_idx": cid,
                    "confidence": cf, "confidence_str": f"{cf*100:.1f}%",
                    "bbox": [int(xy[0]), int(xy[1]), int(xy[2]), int(xy[3])],
                    "pixel_area": int(pixel_area), "img_ratio": round(img_ratio, 5),
                    "est_area_cm2": round(est_area_cm2, 1),
                    "location_description": loc, "severity_level": sev,
                    "severity_cn": _severity_cn(sev),
                })

    torch.cuda.empty_cache()
    del model; gc.collect()

    sorted_dets = sorted(all_dets, key=lambda x: x["confidence"], reverse=True)
    print(f"  检出异常: {len(sorted_dets)}处")
    for d in sorted_dets:
        print(f"  [{d['confidence']*100:.1f}%] {d['class_cn']} @({d['bbox'][0]},{d['bbox'][1]})-({d['bbox'][2]},{d['bbox'][3]}) {d['bbox'][2]-d['bbox'][0]}x{d['bbox'][3]-d['bbox'][1]}px, 估面={d['est_area_cm2']:.1f}cm², {d['severity_cn']}")

    # ═══ 构建结构化数据（类似medical_report_engine） ═══
    findings_structured = []
    for i, det in enumerate(sorted_dets):
        db = DISEASE_KB.get(det["class_idx"], DISEASE_KB.get(6))
        finding = {
            "id": i + 1,
            "class_cn": det["class_cn"], "class_en": det["class_en"],
            "category": db["category"],
            "confidence": round(det["confidence"], 4),
            "confidence_str": det["confidence_str"],
            "bbox": det["bbox"],
            "pixel_area": det["pixel_area"],
            "img_ratio": det["img_ratio"],
            "est_area_cm2": det["est_area_cm2"],
            "location_description": det["location_description"],
            "severity_level": det["severity_level"],
            "severity_cn": det["severity_cn"],
            "description": db["description"],
            "imaging_terms": db["imaging_terms"],
            "clinical_significance": db["clinical_significance"],
            "common_causes": db["common_causes"],
            "differential_diagnoses": db["differential_diagnoses"],
            "recommendations": db["recommendations"],
            "treatment_guidelines": db["treatment_guidelines"],
            "red_flags": db["red_flags"],
        }
        findings_structured.append(finding)

    primary = findings_structured[0] if findings_structured else None

    return sorted_dets, img_dims, findings_structured, primary

# ════════════════════════════════════════
# Step 2: RAG检索
# ════════════════════════════════════════
def step2_rag(sorted_dets):
    global _emb_model, _idx, _chunks_data, _reranker, _rk_tokenizer
    print(f"\n{'='*60}")
    print(f"  Step 2: RAG检索 (Qwen3-Embedding-4B + qwen3-reranker-4B)")
    print(f"{'='*60}")

    if not _KB_PATH.exists():
        print("  KB不存在，跳过RAG")
        return []

    import pickle as pkl
    try:
        import faiss
    except ImportError:
        print("  faiss未安装，跳过RAG")
        return []

    index_file = str(_KB_PATH / "index.faiss")
    chunks_file = str(_KB_PATH / "chunks.pkl")
    if not os.path.exists(index_file) or not os.path.exists(chunks_file):
        print("  KB索引缺失")
        return []

    idx = faiss.read_index(index_file)
    with open(chunks_file, 'rb') as f:
        chunks_data = pkl.load(f)
    print(f"  知识库: {len(chunks_data)}个chunk")

    det_cns = [d["class_cn"] for d in sorted_dets[:5]]
    queries = [f"胸部X线 {cn} 诊断 影像学特征 临床管理" for cn in det_cns]
    if not queries:
        queries = ["胸部X线正常影像学表现 健康体检"]

    all_docs = []
    for q in queries:
        qv = _emb_model.encode([q], normalize_embeddings=True).astype("float32")
        D, I = idx.search(qv, k=10)
        for d_val, i in zip(D[0], I[0]):
            if 0 <= i < len(chunks_data):
                chunk = chunks_data[i]
                raw_text = clean_pdf_text(chunk["text"].strip())
                if _is_thesis_doc(raw_text) or _is_llm_prompt_fragment(raw_text):
                    continue
                if len(raw_text) < 30:
                    continue
                cn_chars = sum(1 for c in raw_text if '\u4e00' <= c <= '\u9fff')
                if len(raw_text) > 50 and cn_chars < 10:
                    continue
                if len(raw_text) > 2000:
                    raw_text = raw_text[:2000]
                all_docs.append({"text": raw_text, "score": float(d_val), "source": chunk.get("source", "unknown"), "query": q})

    # 去重
    seen = set()
    unique_docs = []
    for doc in sorted(all_docs, key=lambda x: x["score"], reverse=True):
        key = doc["text"][:100]
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    # Rerank
    if _reranker and len(unique_docs) > 0:
        print(f"  检索: {len(unique_docs)}篇候选 → reranker精排")
        pairs = [(q, d["text"][:1500]) for doc in unique_docs for q in [doc["query"]]]
        scores = _compute_rerank_scores_batch(pairs)
        for doc, sc in zip(unique_docs, scores):
            doc["score"] = round(float(sc), 4)
        unique_docs.sort(key=lambda x: x["score"], reverse=True)

    final_docs = unique_docs[:5]
    print(f"  精选: {len(final_docs)}篇文献")
    return final_docs

def _compute_rerank_scores_batch(pairs):
    scores = []
    for q, doc in pairs:
        inputs = _rk_tokenizer(q, doc, return_tensors="pt", truncation=True, max_length=2048).to(f"cuda:{_MAIN_GPU}" if _NUM_GPUS > 0 else "cpu")
        with torch.no_grad():
            logits = _reranker(**inputs).logits
            s = float(logits[0, -1].item()) if logits.dim() > 1 else float(logits[0].item())
        scores.append(s)
    return scores

# ════════════════════════════════════════
# Step 3: 统一提示词 + LLM生成报告（思考模式）
# ════════════════════════════════════════
def _build_unified_prompt(sorted_dets, findings_structured, primary, img_dims, rag_docs, is_negative):
    """构建统一提示词：融合Streamlit结构化模板 + YOLO数据 + RAG"""

    # ── 第一部分：检测汇总 ──
    if is_negative:
        det_summary = "本次AI检测结果为阴性——未检出任何异常征象（气胸、胸腔积液、肺实变、结节/肿块、胸膜增厚、肺不张、心影增大均未检出）。"
    else:
        items = []
        for f in findings_structured:
            items.append(
                f"  {f['id']}. **{f['class_cn']}**（{f['class_en']}）\n"
                f"     - AI置信度: {f['confidence_str']} | 严重程度: {f['severity_cn']}\n"
                f"     - 位置: {f['location_description']} | bbox: {f['bbox']}\n"
                f"     - 像素面积: {f['pixel_area']}px² | 占图像: {f['img_ratio']*100:.1f}% | 估计物理面积: {f['est_area_cm2']:.1f}cm²\n"
                f"     - 疾病类别: {f['category']}\n"
                f"     - 影像学特征: {f['imaging_terms']}\n"
                f"     - 临床意义: {f['clinical_significance']}\n"
                f"     - 常见病因: {'; '.join(f['common_causes'])}\n"
                f"     - 鉴别诊断: {'; '.join(d['condition']+'('+d['probability']+'):'+d['rationale'] for d in f['differential_diagnoses'])}\n"
                f"     - 建议检查: {'; '.join(f['recommendations'])}\n"
                f"     - 治疗指南: {'; '.join(f['treatment_guidelines'])}\n"
                f"     - 红旗警示: {'; '.join(f['red_flags']) if f['red_flags'] else '无'}"
            )
        det_summary = "本次AI检测共发现 **" + str(len(findings_structured)) + "处** 异常：\n\n" + "\n".join(items)

    # ── 第二部分：结构化分析 ──
    if is_negative:
        consistency = "（阴性结果，无需一致性分析）"
        risk_detail = "无异常发现，风险评估为低风险。"
        urgent = "无紧急处理事项。"
    else:
        consistency = _analyze_consistency(findings_structured, PATIENT)
        risk_detail = _build_risk_details(findings_structured)
        urgent_acts = _collect_urgent_actions(findings_structured)
        urgent = "；".join(urgent_acts) if urgent_acts else "当前无紧急红旗警示信号。"

    # ── 第三部分：RAG ──
    rag_text = ""
    if rag_docs:
        rag_items = []
        for i, d in enumerate(rag_docs):
            paper_id = extract_paper_id(d.get("source", ""))
            id_str = f" [参见论文: [{paper_id}](https://arxiv.org/abs/{paper_id})](https://arxiv.org/abs/{paper_id})" if paper_id else ""
            rag_items.append(f"{i+1}. 相关度={d['score']:.3f}{id_str}\n   > {d['text'][:400]}")
        rag_text = "\n".join(rag_items)

    # ── 完整统一提示词 ──
    prompt = f"""你是一位三甲医院放射科主任医师，拥有30年胸部影像诊断经验。请基于以下完整的AI检测数据和结构化临床信息，撰写一份专业、完整、高质量的【胸部X线医学影像AI辅助分析报告】。

[系统指令]
1. 必须全部使用中文撰写正文（专业医学中文），不得使用英文单词或英文诊断名
2. 参考文献可使用英文
3. 严格按照下方【报告结构模板】输出，不得遗漏任何章节
4. 每个章节的内容必须充实、专业，使用正式医学语言
5. 阴性结果也同样要撰写详细的"未见异常"描述，不可留空
6. 直接输出最终报告，禁止输出"好的"、"以下是"等开场白

【报告结构模板 - 必须严格按照此格式输出】
（注意：## 表示一级章节标题，### 表示二级标题）

# 医学影像AI辅助分析报告

**报告生成时间：** [当前时间]
**AI检测模型：** YOLO11L胸部X线七分类检测模型 (896×896)
**图像分辨率：** {f'{img_dims[0][0]}×{img_dims[0][1]}' if img_dims else '未知'}

## 一、患者基本信息

| 项目 | 内容 |
|------|------|
| 姓名 | {PATIENT['name']} |
| 年龄 | {PATIENT['age']} 岁 |
| 性别 | {PATIENT['gender']} |
| 检查类型 | 胸部X线正位片（数字化摄影） |
| 主要症状 | {PATIENT['symptoms']} |
| 症状持续时间 | {PATIENT['symptom_duration']} |
| 既往病史 | {PATIENT['medical_history']} |

## 二、影像学发现

{det_summary}

## 三、影像诊断印象

[请基于上述检测结果，用"1. ""2. ""3. "等数字编号开头，逐条描述每个系统/区域的影像学表现（阳性发现描述异常特征，阴性发现描述未见异常），每条至少写足80字，使用正式医学影像学术语。对于阴性结果，按"肺部及气道"、"心脏及纵隔"、"胸膜及胸壁"、"骨骼及软组织"四个系统逐一描述未见异常。]

## 四、鉴别诊断分析

### A. 多模态证据交叉验证

[文本-影像一致性分析：
- 文本证据（患者主诉）：{PATIENT['symptoms']}
- 影像证据（AI发现）：{consistency}
- 一致性分析结论：{consistency}]

### B. 鉴别诊断列表

[生成Markdown表格，包含：鉴别诊断疾病名称 | 可能性等级(高/中/低) | 影像学支持证据 | 不支持因素 | 进一步检查建议]

## 五、临床关联分析

[使用"1. ""2. ""3. "等数字编号格式，结合患者年龄({PATIENT['age']}岁)、性别({PATIENT['gender']})、症状({PATIENT['symptoms']})、病史({PATIENT['medical_history']})，分析AI发现的临床意义，讨论可能的病理生理机制及与临床表现的关联性，共3-4条。]

## 六、检查局限性

[使用"1. ""2. ""3. "等数字编号格式，客观分析本次检查的技术局限性：包括X线二维投影的固有局限、AI模型的检测能力边界、图像质量因素、以及需要其他检查补充的方面，共3-4条。]

## 七、临床建议

[使用"1. ""2. ""3. "等数字编号格式，基于上述所有信息给出分层次的临床管理建议：包括立即处理事项、进一步检查建议、随访计划、以及生活方式建议等，共4-6条。紧急事项: {urgent}。风险评估: {risk_detail}]

## 八、总结

[用3-5句正式精炼语言概括：核心发现、主要诊断方向、关键后续步骤。不涉及政治立场，不输出政治口号。]

---

## 九、参考文献

[AI系统从医学知识库中检索到的相关文献（相关性排序）]
{rag_text if rag_text else '（本次检索未发现高度相关文献）'}

[输出完毕]"""

    return prompt

def _generate_report_with_thinking(prompt, model, tokenizer):
    """LLM生成报告（启用思考模式"""
    print(f"\n{'='*60}")
    print(f"  Step 3: LLM生成完整报告 (enable_thinking=True, max_new_tokens={_MAX_NEW_TOKENS})")
    print(f"{'='*60}")

    torch.cuda.set_device(_MAIN_GPU)
    torch.cuda.empty_cache()

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=32768).to(f"cuda:{_MAIN_GPU}")
    t0 = time.time()

    # v18: 启用思考模式
    generation_kwargs = dict(
        max_new_tokens=_MAX_NEW_TOKENS,
        do_sample=True, temperature=0.2, top_p=0.95, top_k=60,
        repetition_penalty=1.05,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )

    # Qwen3.5 enable_thinking
    try:
        generation_kwargs["enable_thinking"] = True
    except Exception:
        pass

    try:
        with torch.no_grad():
            gids = model.generate(**inputs, **generation_kwargs)
    except TypeError:
        generation_kwargs.pop("enable_thinking", None)
        with torch.no_grad():
            gids = model.generate(**inputs, **generation_kwargs)

    elapsed = time.time() - t0
    raw = tokenizer.decode(gids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    # 分离思考过程和最终回答
    thinking_content = ""
    report_content = raw
    think_start = raw.find("</think>")  # Qwen3.5 uses "thinking... response" format
    if think_start > 0:
        thinking_content = raw[:think_start].strip()
        report_content = raw[think_start:].strip()
        if report_content.lower().startswith("response"):
            report_content = report_content[8:].strip()

    # 清理
    cleaned = _clean_report_output(report_content)

    # 保存思考过程
    _RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    thinking_file = _RECORDS_DIR / f"thinking_{ts}.txt"
    with open(thinking_file, "w", encoding="utf-8") as f:
        f.write(f"=== Qwen3.5-4B 思考过程 ({ts}) ===\n")
        f.write(f"生成耗时: {elapsed:.1f}s | 输出字符: {len(raw)}\n")
        f.write(f"max_new_tokens: {_MAX_NEW_TOKENS}\n\n")
        f.write(thinking_content if thinking_content else "(未检测到分离的思考内容)")

    print(f"  生成耗时: {elapsed:.1f}s")
    print(f"  输出字符: {len(raw)} | 思考: {len(thinking_content)}字")
    print(f"  思考记录: {thinking_file.name}")

    torch.cuda.empty_cache()
    del inputs, gids; gc.collect()

    return cleaned, thinking_content, thinking_file

def _clean_report_output(raw):
    """清理LLM输出"""
    raw = raw.strip()
    raw = raw.replace('\r\n', '\n').replace('\r', '\n')

    # 去除开头的thinking/response等
    for kw in ['thinking', 'response', 'think', 'assistant', 'user', 'human']:
        while raw and raw.split('\n')[0].strip().lower() == kw:
            raw = raw.split('\n', 1)[1] if '\n' in raw else ''
    while raw and raw.split('\n')[0].strip() == '':
        raw = raw.split('\n', 1)[1] if '\n' in raw else ''

    # 截断到"输出完毕"之后
    mark = re.search(r'\[输出完毕\]', raw)
    if mark: raw = raw[:mark.start()]

    # 去掉开场白
    raw = re.sub(r'^(好的[，,]?\s*)?(以下是[^\n]*\n)', '', raw)
    raw = re.sub(r'^(好的[，,]?\s*)?(这是[^\n]*\n)', '', raw)

    # 转义修复
    raw = raw.replace('\\n', ' ').replace('\\t', ' ').replace('\uff5c', '|').replace('\u2502', '|')

    return raw.strip()

# ════════════════════════════════════════
# Step 4: 报告质量评估
# ════════════════════════════════════════
def step4_quality_check(report, sorted_dets):
    lines = report.split('\n')
    det_covered = sum(1 for d in sorted_dets if d['class_cn'] in report)
    sections = sum(1 for l in lines if l.strip().startswith('## '))
    terms = len(re.findall(r'(肺|心|胸|纵隔|膈|肋|骨|气|血|影|密度|透亮|结节|实变|增厚|积液)', report))
    warning_words = len(re.findall(r'(哈哈|嘻嘻|嘿嘿|呵呵|\*\*幸福\*\*|\*\*快乐\*\*|美好人生|共创辉煌)', report))
    total_chars = len(report)

    score = 60
    score += min(10, sections * 2)
    score += min(15, terms // 2)
    score += min(15, det_covered * 5 if sorted_dets else 10)
    score -= warning_words * 10
    score = max(0, min(100, score))

    grade = "优秀" if score >= 90 else "良好" if score >= 75 else "一般" if score >= 60 else "需改进"
    print(f"\n{'='*60}")
    print(f"  Step 4: 报告质量评估")
    print(f"{'='*60}")
    print(f"  章节: {sections} | 术语: {terms} | 检测覆盖: {det_covered}/{max(len(sorted_dets),1)}")
    print(f"  警告词: {warning_words} | 总字符: {total_chars}")
    print(f"  {'🌟' if score>=90 else '✅' if score>=75 else '⚠️' if score>=60 else '❌'} {grade} | 评分: {score}/100")
    return score

# ════════════════════════════════════════
# 主流程
# ════════════════════════════════════════
def run_pipeline():
    global _emb_model, _idx, _chunks_data, _reranker, _rk_tokenizer

    start_time = datetime.now()
    print("\n" + "#"*60)
    print(f"#  胸部X线智能诊断系统 v18 — 统一提示词 + 思考模式")
    print(f"#  GPU: {_NUM_GPUS}张, 主GPU=GPU{_MAIN_GPU}, LLM={_MODEL_NAME_SHORT}")
    print(f"#  {PATIENT['name']}, {PATIENT['age']}岁, {PATIENT['gender']}")
    print(f"#  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("#"*60)

    # 显示GPU
    for gi in range(_NUM_GPUS):
        util = subprocess.check_output(f"nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i {gi}", shell=True).decode().strip()
        mem = subprocess.check_output(f"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i {gi}", shell=True).decode().strip()
        tag = "<<< GPU{}(主)" if gi == _MAIN_GPU else ""
        print(f"  GPU{gi}: util={util}%, mem={mem} MiB {tag}")

    # 创建输出目录
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _RECORDS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 0
    image_paths = step0_select_images()

    # Step 1
    sorted_dets, img_dims, findings_structured, primary = step1_yolo_and_structured(image_paths)

    is_negative = len(sorted_dets) == 0

    # ═══ 加载模型 ═══
    # Embedding
    from sentence_transformers import SentenceTransformer
    print(f"\n  [加载] Embedding: {_EMBEDDING_PATH}")
    _emb_model = SentenceTransformer(str(_EMBEDDING_PATH), device=f"cuda:{_MAIN_GPU}")

    # Reranker
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"  [加载] Reranker: {_RERANKER_PATH}")
    _rk_tokenizer = AutoTokenizer.from_pretrained(str(_RERANKER_PATH), trust_remote_code=True)
    _reranker = AutoModelForCausalLM.from_pretrained(str(_RERANKER_PATH), torch_dtype=torch.float16, device_map=f"cuda:{_MAIN_GPU}", trust_remote_code=True).eval()

    # Step 2
    rag_docs = step2_rag(sorted_dets)

    # ═══ 加载LLM ═══
    print(f"\n  [加载] LLM: {_MODEL_PATH}")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.empty_cache()
    llm_tokenizer = AutoTokenizer.from_pretrained(str(_MODEL_PATH), trust_remote_code=True)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token
    llm_model = AutoModelForCausalLM.from_pretrained(
        str(_MODEL_PATH), torch_dtype=torch.float16,
        device_map=f"cuda:{_MAIN_GPU}", trust_remote_code=True
    ).eval()
    print(f"  LLM显存: {torch.cuda.memory_allocated(_MAIN_GPU)/1e9:.1f}GB")

    # Step 3: 构建提示词并生成
    prompt = _build_unified_prompt(sorted_dets, findings_structured, primary, img_dims, rag_docs, is_negative)
    report, thinking, thinking_file = _generate_report_with_thinking(prompt, llm_model, llm_tokenizer)

    # 保存报告
    report_file = _OUTPUT_DIR / "final_medical_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)

    # Step 4: 质量评估
    score = step4_quality_check(report, sorted_dets)

    # 保存prompt
    prompt_file = _OUTPUT_DIR / "unified_prompt.txt"
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write(prompt)

    # 摘要JSON
    summary = {
        "version": "v18",
        "generated_at": start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "patient": PATIENT,
        "image_count": len(image_paths),
        "detection_count": len(sorted_dets),
        "is_negative": is_negative,
        "rag_docs": len(rag_docs),
        "total_chars": len(report),
        "score": score,
        "thinking_chars": len(thinking),
        "thinking_file": str(thinking_file),
        "llm_model": _MODEL_NAME_SHORT,
        "max_new_tokens": _MAX_NEW_TOKENS,
        "enable_thinking": True,
    }
    with open(_OUTPUT_DIR / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 清理
    del llm_model, _emb_model, _reranker
    torch.cuda.empty_cache(); gc.collect()

    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n{'='*60}")
    print(f"  ✅ v18全流程完成")
    print(f"  异常: {len(sorted_dets)}处 | LLM: {len(report)}字 | 评分: {score}/100")
    print(f"  思考模式: ON | max_tokens: {_MAX_NEW_TOKENS}")
    print(f"  总耗时: {elapsed:.0f}s | 输出: {_OUTPUT_DIR}")
    print(f"{'='*60}")

    return report, summary

if __name__ == "__main__":
    report, summary = run_pipeline()
    print(f"\n报告预览（前200字）:")
    print(report[:200])