#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全流程系统架构完整性测试 v6 (GPU0 ONLY) — 事实数据程序化填充版.

Pipeline: YOLO11l refine4检测 → 4模型RAG检索 → 程序化报告框架 + LLM增强临床分析
核心改进: 用代码填充所有事实数据(患者信息/YOLO检测/RAG文献)，LLM仅负责分析和建议
彻底杜绝LLM编造患者信息、检测结果等问题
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

PATIENT = {
    "name": "朱晓",
    "age": "43",
    "gender": "男",
    "symptoms": "无明显不适，健康体检",
    "history": "无既往病史，无吸烟史，无家族遗传病史",
    "exam_type": "胸部正位X线摄影(PA view)",
}

CLASS_MAP = {
    0: ("气胸", "Pneumothorax", "肺尖或胸膜下区域，脏层胸膜线，肺纹理消失"),
    1: ("肺不张", "Atelectasis", "受累肺叶体积缩小，叶间裂移位，密度增高"),
    2: ("结节/肿块", "Nodule/Mass", "类圆形密度增高影，好发于上肺野及肺门周围"),
    3: ("心影增大", "Cardiomegaly", "心影轮廓增宽，心胸比>0.5"),
    4: ("肺实变", "Consolidation", "肺叶/段分布均匀密度增高，空气支气管征"),
    5: ("胸腔积液", "Pleural effusion", "肋膈角变钝，凹面向上弧形密度增高影"),
    6: ("胸膜增厚", "Pleural thickening", "沿胸壁内侧带状/梭形密度增高影"),
}

OUT_DIR = _PROJECT_ROOT / "runs/pipeline_test_gpu0_v6"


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
        out = subprocess.check_output("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader", shell=True, encoding="utf-8", timeout=10)
        for line in out.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            marker = " <<< GPU0 TARGET" if int(parts[0]) == 0 else ""
            print(f"  GPU{parts[0]}: util={parts[1]}, mem={parts[2]}/{parts[3]}{marker}")
    except Exception as e:
        print(f"  GPU check: {e}")


def step1_yolo(img_path: str) -> list[dict]:
    sep("Step 1: YOLO11l refine4检测 (GPU0)")
    from ultralytics import YOLO
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()

    print(f"GPU0: {torch.cuda.get_device_name(DEVICE_IDX)}")
    model = YOLO(str(YOLO_BEST))
    model.to(DEVICE)
    u, t = gpu_mem(DEVICE_IDX)
    print(f"显存: {u:.1f}/{t:.1f}GB")

    results = model.predict(source=str(img_path), imgsz=896, conf=0.12, iou=0.45, device=DEVICE, verbose=False)
    dets = []
    if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
        for i, b in enumerate(results[0].boxes):
            cid = int(b.cls[0].item())
            cf = float(b.conf[0].item())
            xy = b.xyxy[0].cpu().numpy().tolist()
            cn, en, hint = CLASS_MAP.get(cid, (f"cls_{cid}", f"cls_{cid}", ""))
            dets.append({"id": i + 1, "class_id": cid, "class_en": en, "class_cn": cn, "confidence": cf, "bbox": [int(v) for v in xy], "location_hint": hint})

    print(f"检测: {len(dets)}处异常")
    for d in sorted(dets, key=lambda x: x['confidence'], reverse=True):
        x1, y1, x2, y2 = d['bbox']
        print(f"  [{d['confidence']:.1%}] {d['class_cn']}({d['class_en']}) @({x1},{y1})-({x2},{y2}) {x2-x1}x{y2-y1}px")

    del model, results
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu0()
    return dets


def step2_rag(dets: list[dict]) -> tuple[str, int]:
    sep("Step 2: 多模型RAG知识库检索")
    from sentence_transformers import SentenceTransformer
    import faiss

    EMBEDDING_PATHS = {"bge-base-zh-v1.5": r"E:\bge-base-zh-v1.5", "m3e-base": r"E:\m3e-base", "Bio_ClinicalBERT": r"E:\Bio_ClinicalBERT(1)", "nlp_corom_chinese-base": r"E:\nlp_corom_sentence-embedding_chinese-base"}

    if dets:
        cn_names = " ".join(d['class_cn'] for d in dets)
        en_names = " ".join(d['class_en'] for d in dets)
        queries = [f"{cn_names} 胸部X线 影像学表现 鉴别诊断 诊疗指南", f"{en_names} chest radiograph findings diagnosis management evidence", "胸部X线结构化报告 放射科诊断规范 医学报告模板"]
    else:
        queries = ["正常胸部X线 影像学表现 放射科诊断标准", "normal chest radiograph findings radiology reporting"]

    all_docs = []
    db_available = 0

    for mn, mp in EMBEDDING_PATHS.items():
        db_path = KNOWLEDGE_DIR / f"papers_8537_pdf_faiss_{mn}"
        if not (db_path / "index.faiss").exists():
            continue
        try:
            emb = SentenceTransformer(mp, device=DEVICE)
            idx = faiss.read_index(str(db_path / "index.faiss"))
            with open(db_path / "index.pkl", "rb") as f:
                import pickle
                data = pickle.load(f)
            docs = data.get("docs", [])
            for q in queries:
                qv = emb.encode([q], normalize_embeddings=True).astype("float32")
                D, I = idx.search(qv, k=3)
                for dist, i in zip(D[0], I[0]):
                    if 0 <= i < len(docs):
                        t = (docs[i].page_content if hasattr(docs[i], 'page_content') else str(docs[i]))[:400]
                        if t and len(t) > 30:
                            all_docs.append({"text": t, "score": float(dist), "model": mn})
            db_available += 1
            print(f"  {mn}: OK, {len(docs)}篇")
            del emb, idx
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  {mn}: 检索失败 - {e}")

    all_docs.sort(key=lambda x: x["score"], reverse=True)
    seen = set()
    unique = []
    for d in all_docs:
        k = d["text"][:60]
        if k not in seen:
            seen.add(k)
            unique.append(d)

    print(f"检索: {len(unique)}篇 (来自{db_available}个知识库)")
    if unique:
        rag_text = "\n".join(f"[文献{i+1}|{d['model']}|cos={d['score']:.3f}] {d['text'][:400]}" for i, d in enumerate(unique[:6]))
    else:
        rag_text = "（知识库尚未构建完成，以AI检测结果为主要依据）"
    return rag_text, db_available


def build_report_skeleton(dets: list[dict], rag_text: str) -> str:
    """程序化构建报告框架，仅事实数据，LLM不能改这部分。"""
    sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)

    img_findings_parts = []
    for i, d in enumerate(sorted_dets, 1):
        x1, y1, x2, y2 = d['bbox']
        w, h = x2 - x1, y2 - y1
        area = round(w * h / (1024 * 1024) * 100, 1)
        level = "明确" if d['confidence'] >= 0.8 else ("可疑" if d['confidence'] >= 0.5 else "待排")
        img_findings_parts.append(f"""
**检测异常{i}: {d['class_cn']}** ({d['class_en']})
- AI检测置信度: {d['confidence']:.1%} ({level})
- 位置: 边界框坐标({x1},{y1})至({x2},{y2}), 区域尺寸 {w}×{h}像素 (占图像{area}%)
- 典型解剖位置提示: {d['location_hint']}""")

    detection_summary_text = "\n".join(img_findings_parts)

    skeleton = f"""
# 胸部X线影像学诊断报告

## 一、检查信息

| 项目 | 内容 |
|------|------|
| 患者姓名 | {PATIENT['name']} |
| 年龄 | {PATIENT['age']}岁 |
| 性别 | {PATIENT['gender']} |
| 检查类型 | {PATIENT['exam_type']} |
| 临床信息 | {PATIENT['symptoms']}，{PATIENT['history']} |
| 检查日期 | 未注明 |

## 二、影像所见

本次胸部正位X线摄影，AI辅助检测系统(YOLO11l refine4, 独立测试集mAP50-95=0.3009)检出以下异常:

{detection_summary_text}

（以下为放射科医师临床分析部分，需您根据上述AI检测结果、以下文献参考和临床经验完成）
"""
    if rag_text and "尚未构建" not in rag_text:
        skeleton += f"""

## 附：知识库检索参考 (来自{rag_text.count('[文献')}篇相关文献)
{rag_text}
"""
    skeleton += f"""

---

请根据以上AI检测结果（{len(dets)}处异常）和参考文献，生成报告的以下部分。检测结果列表是唯一的事实依据，不得添加或修改！

## 三、影像诊断印象

## 四、鉴别诊断分析

## 五、临床关联分析

## 六、检查局限性

## 七、临床建议

## 八、总结
"""
    return skeleton


ANALYSIS_PROMPT = """你是一名三甲医院放射科主任医师。请根据以下胸部X线AI检测结果，撰写影像报告的临床分析部分。

{clinical_prompt_body}

关键约束:
1. 患者姓名必须是"{patient_name}"，年龄{patient_age}岁，性别{patient_gender}
2. 检测到的异常必须与上述AI检测结果完全一致，不得增加或删减
3. 如检测为阴性，明确写"未见明显异常"
4. 医学术语使用正确写法(如"肋膈角"不是"肋膆角")
5. 不编造任何化验结果、CT/MRI发现、治疗方案、医院名称、报告编号
6. 不编造报告医师姓名
7. 本AI模型测试集mAP50-95=0.3009，请准确引用
8. 不要输出思考过程，不要输出"user""DATA"等内容

请直接输出第三至第八节的完整内容（从"## 三、影像诊断印象"开始），不要写任何前言后语:"""


def step3_clinical_analysis(dets: list[dict], rag_text: str) -> str:
    sep("Step 3: LLM临床分析增强 (GPU0)")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()
    u, tb = gpu_mem(DEVICE_IDX)
    print(f"加载前显存: {u:.1f}/{tb:.1f}GB")
    verify_gpu0()

    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(QWEN_DIR), torch_dtype=torch.bfloat16, device_map=DEVICE, trust_remote_code=True).eval()
    u, _ = gpu_mem(DEVICE_IDX)
    print(f"加载后显存: {u:.1f}GB")

    skeleton = build_report_skeleton(dets, rag_text)

    sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
    det_list_str = ""
    for i, d in enumerate(sorted_dets, 1):
        det_list_str += f"{i}. **{d['class_cn']}**({d['class_en']}) — AI置信度{d['confidence']:.1%}, 位置({d['bbox'][0]},{d['bbox'][1]})→({d['bbox'][2]},{d['bbox'][3]}), 尺寸{d['bbox'][2]-d['bbox'][0]}×{d['bbox'][3]-d['bbox'][1]}px\n"

    clinical_body = f"""
## AI检测结果（唯一事实依据，不得修改或添加）
{det_list_str}

## 患者信息
- 姓名: {PATIENT['name']} | 年龄: {PATIENT['age']}岁 | 性别: {PATIENT['gender']}
- 主诉: {PATIENT['symptoms']}
- 既往史: {PATIENT['history']}
- 检查类型: {PATIENT['exam_type']}

## 知识库参考
{rag_text[:2000] if rag_text else "暂未检索到知识库文献"}
"""

    prompt = ANALYSIS_PROMPT.format(clinical_prompt_body=clinical_body, patient_name=PATIENT['name'], patient_age=PATIENT['age'], patient_gender=PATIENT['gender'])

    print(f"提示词: {len(prompt)}字符")
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    in_tok = inputs['input_ids'].shape[1]
    print(f"输入tokens: {in_tok}")

    print("生成(greedy, max_new_tokens=3072)...")
    st = time.time()
    with torch.no_grad():
        gids = model.generate(**inputs, max_new_tokens=3072, do_sample=False, repetition_penalty=1.12, no_repeat_ngram_size=3, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    elapsed = time.time() - st
    oids = gids[0][in_tok:]
    analysis = tokenizer.decode(oids, skip_special_tokens=True)

    for cut in ["USER", "\nuser", "user:", "Assistant:", "\n\n我是一名医生"]:
        idx = analysis.find(cut)
        if 200 < idx < len(analysis) - 10:
            analysis = analysis[:idx].strip()
            break
    analysis = analysis.rstrip()
    for a in ["\n\nDATA", "\nDATA", "\n\nAI:", "\n\nassistant"]:
        if analysis.endswith(a):
            analysis = analysis[:-len(a)].rstrip()

    full_report = skeleton + "\n" + analysis
    out_tok = len(oids)
    print(f"完成! {elapsed:.1f}s, {out_tok}tokens ({out_tok/elapsed:.0f}tok/s), 分析{len(analysis)}字符, 总报告{len(full_report)}字符")

    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu0()
    return full_report


def step4_quality(report: str, dets: list[dict]) -> dict:
    sep("Step 4: 报告质量评估")

    det_cn = set(d['class_cn'] for d in dets) if dets else set()
    det_classes = set(d['class_cn'] for d in dets) if dets else set()

    sections = {"检查信息": any(k in report for k in ["检查信息", "患者姓名"]), "影像所见": "影像所见" in report, "诊断印象": any(k in report for k in ["诊断印象", "影像诊断"]), "鉴别诊断": "鉴别诊断" in report, "临床关联": any(k in report for k in ["临床关联", "临床分析"]), "检查局限性": any(k in report for k in ["局限性", "局限"]), "临床建议": any(k in report for k in ["临床建议", "建议"]), "总结": any(k in report for k in ["总结", "结论"])}

    terms = ["磨玻璃", "实变", "浸润", "斑片状", "结节", "心影", "纵隔", "膈肌", "肋膈角", "胸腔积液", "气胸", "肺门", "肺纹理", "密度增高影", "边界", "弥漫", "局灶", "空气支气管征", "肺不张", "胸膜", "渗出", "水肿", "增厚", "肺叶", "肺段", "间质", "肺泡", "叶间裂", "毛刺"]
    term_ct = sum(1 for t in terms if t.lower() in report.lower())

    det_ct = sum(1 for c in det_classes if c in report)
    det_acc = det_ct / max(len(det_classes), 1) * 100

    name_ok = PATIENT['name'] in report
    age_ok = PATIENT['age'] in report
    gender_ok = PATIENT['gender'] in report
    no_fake_hospital = not any(k in report for k in ["医院", "人民医院", "附属医院"])
    fab_score = 100 if name_ok and age_ok and gender_ok and no_fake_hospital else (50 if name_ok else 0)

    dup_ct = max(report.count("# 胸部X线影像学诊断报告") - 1, 0)
    dup_penalty = max(0.0, 1.0 - dup_ct * 0.5)
    frag = any(t in report[:300] for t in ["思考", "Thinking", "推理", "我注意到"])
    sec_ok = sum(1 for v in sections.values() if v)

    score = round(sec_ok / len(sections) * 30 + term_ct / max(len(terms) * 0.4, 1) * 20 + det_acc * 0.25 + dup_penalty * 10 + fab_score * 0.15)

    print(f"章节: {sec_ok}/{len(sections)} | 术语: {term_ct} | 检测覆盖: {det_ct}/{len(det_classes)} (准确率{det_acc:.0f}%)")
    print(f"患者姓名: {'✅' if name_ok else '❌编造'} | 年龄: {'✅' if age_ok else '❌'} | 性别: {'✅' if gender_ok else '❌'} | 无编造医院: {'✅' if no_fake_hospital else '❌'}")
    for s, ok_ in sections.items():
        print(f"  {'✅' if ok_ else '❌'} {s}")
    grade = "🏆 优秀" if score >= 85 else ("👍 良好" if score >= 65 else "⚠ 需改进")
    print(f"\n{grade} | 评分: {score}/100 | 重复: {dup_ct} | 思维链: {'是⚠' if frag else '否✅'}")

    return {"sections": f"{sec_ok}/{len(sections)}", "terms": term_ct, "det_acc": det_acc, "name_ok": name_ok, "age_ok": age_ok, "gender_ok": gender_ok, "no_fake_hospital": no_fake_hospital, "score": score, "len": len(report), "dup": dup_ct, "frag": frag}


def main():
    print(f"{'=' * 70}")
    print(f"  胸部X线智能诊断系统 v6 — 事实填充+LLM分析 (GPU0)")
    print(f"  患者: {PATIENT['name']}, {PATIENT['age']}岁")
    print(f"  时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'=' * 70}")

    if not torch.cuda.is_available():
        print("❌ CUDA不可用!")
        sys.exit(1)

    torch.cuda.set_device(DEVICE_IDX)
    u, t = gpu_mem(DEVICE_IDX)
    print(f"GPU0: {torch.cuda.get_device_name(DEVICE_IDX)}, {u:.1f}/{t:.1f}GB, device={torch.cuda.current_device()}")
    verify_gpu0()

    candidates = [Path(r"C:\Users\46523\Desktop\6.png"), Path(r"C:\Users\46523\Desktop\7.jpg"), Path(r"C:\Users\46523\Desktop\8.jpg")]
    test_img = next((p for p in candidates if p.exists()), None)
    if not test_img:
        print("❌ 无测试图像!")
        sys.exit(1)

    print(f"图像: {test_img.name} | YOLO: refine4 (mAP50-95=0.3009) | LLM: Qwen3.5-4B")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dets = step1_yolo(str(test_img))
    rag_text, rag_count = step2_rag(dets)
    report = step3_clinical_analysis(dets, rag_text)
    qual = step4_quality(report, dets)

    (OUT_DIR / "final_medical_report.md").write_text(report, encoding='utf-8')
    (OUT_DIR / "detections.json").write_text(json.dumps(dets, ensure_ascii=False, indent=2), encoding='utf-8')
    meta = {"time": datetime.now().isoformat(), "patient": PATIENT, "test_image": str(test_img), "yolo_model": str(YOLO_BEST), "yolo_test_mAP50_95": 0.3009, "detections": len(dets), "rag_models": rag_count, "quality": qual}
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    sep("✅ 全流程测试总结")
    print(f"""
  YOLO11l refine4: {len(dets)}处异常 (mAP50-95=0.3009)
  RAG: {rag_count}个知识库可用
  Qwen3.5-4B: {qual['len']}字符报告
  质量: {qual['score']}/100 {'🏆优秀' if qual['score']>=85 else '👍良好' if qual['score']>=65 else '⚠需改进'}
  输出: {OUT_DIR}
""")
    verify_gpu0()


if __name__ == "__main__":
    main()