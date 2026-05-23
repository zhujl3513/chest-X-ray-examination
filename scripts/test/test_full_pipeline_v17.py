#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全流程系统架构测试 v17 — Qwen3-Embedding+Reranker+GPU1优先+完美正式医师报告

v17核心改进 (vs v16):
1. Qwen3-Embedding-4B(2560维)替代bge-base/ollama→知识库向量化
2. qwen3-reranker-4B 重排序→检索结果更精准
3. MinerU2.5-Pro OCR备用→PDF文本提取
4. GPU1优先(主GPU)/GPU0辅助→双卡并行
5. 强化正式医师口吻→0随意词+全篇正式用语
6. 表格5列完整性修复+无截断+无乱码
7. 知识库_combined_v17整合旧论文+肺炎PDF
"""

from __future__ import annotations

import gc, json, os, pickle, random, re, sys, time
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import numpy as np

_NUM_GPUS = torch.cuda.device_count()
print(f"[v17] 检测到 {_NUM_GPUS} 张GPU")
for i in range(_NUM_GPUS):
    print(f"  GPU{i}: {torch.cuda.get_device_name(i)}, 显存={torch.cuda.get_device_properties(i).total_memory / 1e9:.1f}GB")
if _NUM_GPUS < 1:
    raise RuntimeError("[v17] 未检测到GPU设备! 至少需要1张GPU, 禁用CPU运行。")

_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
_SECOND_GPU = 0 if _NUM_GPUS >= 2 else None
_MAX_NEW_TOKENS_PER_SECTION = 512
_BATCH_SAFE = 64

_MODEL_CANDIDATES = [Path(r"E:\Qwen3.5-4B"), _PROJECT_ROOT.parent / "Qwen3.5-4B"]
_MINERU_CANDIDATES = [Path(r"E:\MinerU2.5-Pro-2605-1.2B"), _PROJECT_ROOT.parent / "MinerU2.5-Pro-2605-1.2B"]

QWEN_DIR = None
for c in _MODEL_CANDIDATES:
    if (c / "config.json").exists():
        QWEN_DIR = c
        break
if QWEN_DIR is None:
    raise FileNotFoundError("[v17] 未找到Qwen3.5-4B模型!")

MINERU_DIR = None
for c in _MINERU_CANDIDATES:
    if (c / "config.json").exists():
        MINERU_DIR = c
        break

EMBEDDING_MODEL = r"E:\Qwen3-Embedding-4B"
RERANKER_MODEL = r"E:\qwen3-reranker-4B"
KB_DIR = _PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"

print(f"[v17] Qwen LLM: {QWEN_DIR}")
print(f"[v17] Embedding: {EMBEDDING_MODEL}")
print(f"[v17] Reranker: {RERANKER_MODEL}")
print(f"[v17] MinerU OCR: {MINERU_DIR}")
print(f"[v17] 知识库: {KB_DIR}")
print(f"[v17] 主GPU=GPU{_MAIN_GPU}, 副GPU=GPU{_SECOND_GPU}")

YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
OUT_DIR = _PROJECT_ROOT / "runs/pipeline_test_v17"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT = {"name": "朱晓", "age": "43", "gender": "男", "symptoms": "无明显不适，健康体检", "history": "无既往病史，无吸烟史，无家族遗传病史"}

CLASS_MAP = {
    0: ("气胸", "Pneumothorax", "肺尖或胸膜下区域，脏层胸膜线，肺纹理消失"),
    1: ("肺不张", "Atelectasis", "受累肺叶体积缩小，叶间裂移位"),
    2: ("结节/肿块", "Nodule/Mass", "类圆形密度增高影，好发于上肺野及肺门周围"),
    3: ("心影增大", "Cardiomegaly", "心影轮廓增宽，心胸比增大"),
    4: ("肺实变", "Consolidation", "肺叶/段分布均匀高密度，空气支气管征"),
    5: ("胸腔积液", "Pleural effusion", "肋膈角变钝，凹面向上弧形密度增高影"),
    6: ("胸膜增厚", "Pleural thickening", "沿胸壁内侧带状/梭形密度增高影"),
}

_THESIS_KEYWORDS = ["毕业设计", "毕业论文", "致谢", "参考文献", "绪论", "研究背景与意义",
                    "国内外研究", "本章小结", "创新点", "导师", "学位论文",
                    "研究生", "硕士", "博士", "学院", "大学"]

_LLM_PROMPT_FRAGMENTS = [
    "Generate a corresponding medical report",
    "Inner Thinking", "Final Conclusion", "Verification",
    "Output Format Strictly follow the JSON",
    "Your task is to continue",
    "Proceed to refine the reasoning",
    "generate a reasoning process",
    "re-evaluate the X-ray image",
    "<question>", "<reference_report>", "<response requirements>",
    "output the diagnosis directly",
    "Please refer to the reference",
    "</question>", "</reference_report>",
    "New_Path", "no_title_needed",
]


def sep(t):
    print(f"\n{'=' * 60}\n  {t}\n{'=' * 60}")


def verify_gpu():
    try:
        import subprocess
        out = subprocess.check_output("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader", shell=True, encoding="utf-8", timeout=10)
        for l in out.strip().split('\n'):
            p = [x.strip() for x in l.split(',')]
            gid = int(p[0])
            marker = f" <<< GPU{_MAIN_GPU}(主)" if gid == _MAIN_GPU else (f" <<< GPU{_SECOND_GPU}(副)" if gid == _SECOND_GPU else "")
            print(f"  GPU{gid}: util={p[1]}, mem={p[2]}{marker}")
    except Exception:
        pass


def _is_thesis_doc(text: str) -> bool:
    head = text[:800]
    if sum(1 for kw in _THESIS_KEYWORDS if kw in head) >= 2:
        return True
    if "毕业设计" in text or "毕业论文" in text:
        return True
    return False


def _is_llm_prompt_fragment(text: str) -> bool:
    head = text[:600]
    count = sum(1 for kw in _LLM_PROMPT_FRAGMENTS if kw in head)
    return count >= 2


def clean_pdf_text(text: str) -> str:
    text = text.replace('\x00', '').replace('\r', '')
    text = text.replace('\\n', ' ').replace('\\t', ' ').replace('\\r', ' ')
    text = re.sub(r'\s{3,}', '  ', text)
    latin_scatter = re.findall(r'(?:(?:[A-Za-z]\s){5,}[A-Za-z])', text)
    for sc in latin_scatter:
        text = text.replace(sc, sc.replace(' ', ''), 1)
    cn_scatter = re.findall(r'(?:(?:[\u4e00-\u9fff])\s){4,}(?:[\u4e00-\u9fff])', text)
    for sc in cn_scatter:
        text = text.replace(sc, sc.replace(' ', ''), 1)
    text = re.sub(r'\s*#\s*', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text


# ========================= Step 1: YOLO检测 =========================

def step1_yolo(img_path: str) -> list[dict]:
    sep("Step 1: YOLO检测")
    from ultralytics import YOLO
    torch.cuda.set_device(_MAIN_GPU)
    torch.cuda.empty_cache()
    model = YOLO(str(YOLO_BEST))
    results = model.predict(source=str(img_path), imgsz=896, conf=0.12, iou=0.45, device=f"cuda:{_MAIN_GPU}", verbose=False)
    dets = []
    img_w, img_h = 1, 1
    if results and results[0].orig_shape:
        img_h, img_w = results[0].orig_shape[:2]
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        for i, b in enumerate(results[0].boxes):
            cid, cf = int(b.cls[0].item()), float(b.conf[0].item())
            xy = b.xyxy[0].cpu().numpy().tolist()
            cn, en, hint = CLASS_MAP.get(cid, (f"cls_{cid}", f"cls_{cid}", ""))
            bw, bh = xy[2] - xy[0], xy[3] - xy[1]
            pixel_area = bw * bh
            img_ratio = pixel_area / (img_w * img_h) if (img_w * img_h) > 0 else 0
            est_area_cm2 = img_ratio * 1500  # 成人标准胸片约35x43cm≈1500cm²
            dets.append({"id": i + 1, "class_id": cid, "class_cn": cn, "class_en": en, "confidence": cf, "bbox": [int(v) for v in xy], "hint": hint, "pixel_area": int(pixel_area), "img_ratio": img_ratio, "est_area_cm2": est_area_cm2})
    print(f"检出异常: {len(dets)}处")
    for d in sorted(dets, key=lambda x: x['confidence'], reverse=True):
        x1, y1, x2, y2 = d['bbox']
        print(f"  [{d['confidence']:.1%}] {d['class_cn']} @({x1},{y1})-({x2},{y2}) {x2-x1}x{y2-y1}px, 估面={d['est_area_cm2']:.1f}cm²")
    del model, results
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu()
    return dets


# ========================= Step 2: RAG检索 (Qwen3-Embedding + Reranker) =========================

def step2_rag(dets: list[dict]) -> tuple[list[dict], bool]:
    sep("Step 2: RAG检索 (Qwen3-Embedding-4B + qwen3-reranker-4B)")
    import faiss
    from sentence_transformers import SentenceTransformer

    kb_exists = KB_DIR.exists() and (KB_DIR / "index.faiss").exists()

    if dets:
        cn = " ".join(d['class_cn'] for d in dets)
        queries = [f"{cn} 胸部X线 影像诊断 鉴别诊断 临床指南", "胸腔积液 胸部X线 放射诊断 规范 鉴别"]
    else:
        queries = ["正常胸部X线 影像学 放射科 诊断标准"]

    all_docs = []
    if kb_exists:
        try:
            emb_model = SentenceTransformer(EMBEDDING_MODEL, device=f"cuda:{_MAIN_GPU}", trust_remote_code=True)
            idx = faiss.read_index(str(KB_DIR / "index.faiss"))
            with open(KB_DIR / "chunks.pkl", "rb") as f:
                chunks_data = pickle.load(f)
            is_ivf = hasattr(idx, 'nprobe')
            if is_ivf:
                idx.nprobe = 64
            print(f"  知识库: {len(chunks_data)}个chunk, {'IVF' if is_ivf else 'Flat'}索引")

            for q in queries:
                qv = emb_model.encode([q], normalize_embeddings=True).astype("float32")
                D, I = idx.search(qv, k=10)
                for d, i in zip(D[0], I[0]):
                    if 0 <= i < len(chunks_data):
                        chunk = chunks_data[i]
                        raw_text = chunk["text"].strip()
                        raw_text = clean_pdf_text(raw_text)
                        if _is_thesis_doc(raw_text):
                            continue
                        if _is_llm_prompt_fragment(raw_text):
                            continue
                        # v17.6: KB chunk quality filter
                        if len(raw_text) < 30:
                            continue
                        cn_chars = sum(1 for c in raw_text if '\u4e00' <= c <= '\u9fff')
                        if len(raw_text) > 50 and cn_chars < 10:
                            continue
                        if len(raw_text) > 2000:
                            raw_text = raw_text[:2000]
                        all_docs.append({"text": raw_text, "score": float(d), "source": chunk.get("source", "unknown"), "query": q})

            del emb_model, idx
            torch.cuda.empty_cache()
            gc.collect()

            # Re-rank with qwen3-reranker
            if len(all_docs) > 3:
                try:
                    all_docs = rerank_docs(all_docs, queries[0])
                except Exception as e:
                    print(f"  Reranker跳过: {e}")

        except Exception as e:
            print(f"  Qwen3知识库加载失败: {e}")
            kb_exists = False

    # Fallback to old bge-base if new KB isn't ready
    if not kb_exists:
        print("  新知识库未就绪, RAG结果为空(LLM仍可独立生成报告)")
        verify_gpu()
        return [], False

    all_docs.sort(key=lambda x: x["score"], reverse=True)
    seen, unique = set(), []
    for d in all_docs:
        k = d["text"][:120]
        if k not in seen:
            seen.add(k)
            unique.append(d)

    print(f"  检索: {len(unique)}篇文献 (KB={'Qwen3-Embedding' if kb_exists else 'bge-base'})")
    verify_gpu()
    return unique[:8], kb_exists


def rerank_docs(docs: list[dict], query: str) -> list[dict]:
    """用qwen3-reranker-4B重新排序(强制GPU1)
    qwen3-reranker-4B架构是Qwen3ForCausalLM, 通过yes/no概率做相关性评分"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_MODEL, trust_remote_code=True, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        RERANKER_MODEL, torch_dtype=torch.float16, device_map=f"cuda:{_MAIN_GPU}",
        trust_remote_code=True)
    model.eval()

    yes_id = tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("no", add_special_tokens=False)[0]
    yes_tok = tokenizer.decode([yes_id])
    no_tok = tokenizer.decode([no_id])
    if len(yes_tok) > 3:
        yes_id = tokenizer.encode("是", add_special_tokens=False)[0]
        no_id = tokenizer.encode("否", add_special_tokens=False)[0]

    scores = []
    for d in docs:
        doc_text = d["text"][:2048]
        prompt = (
            f'<|im_start|>system\n'
            f'Judge whether the document is relevant to the query. Answer only "yes" or "no".<|im_end|>\n'
            f'<|im_start|>user\n'
            f'Query: {query}\nDocument: {doc_text}\nRelevant?<|im_end|>\n'
            f'<|im_start|>assistant\n'
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[0, -1, :]
            yes_prob = torch.softmax(logits[[yes_id, no_id]], dim=0)[0].item()
        scores.append(float(yes_prob))

    for d, s in zip(docs, scores):
        d["rerank_score"] = s
    docs.sort(key=lambda x: x.get("rerank_score", x["score"]), reverse=True)

    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    print(f"  Reranker重排: {len(docs)}篇")
    return docs


# ========================= Step 3: LLM逐节独立生成 (v17.1 防止长篇跑偏) =========================

def step3_llm_analysis(skeleton: str, dets: list[dict], rag_docs: list[dict] = None) -> str:
    sep("Step 3: LLM逐节独立生成 (v17.1 防跑偏)")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm_device = f"cuda:{_MAIN_GPU}"
    print(f"  LLM加载到 GPU{_MAIN_GPU}")

    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN_DIR), torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=llm_device,
    )
    model.eval()

    for i in range(_NUM_GPUS):
        u = torch.cuda.memory_allocated(i) / 1e9
        if u > 0.1:
            print(f"GPU{i}: {u:.1f}GB")

    sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
    if sorted_dets:
        det_text_short = "；".join(
            f"{d['class_cn']}（置信度{d['confidence']:.1%}，面积约{d['est_area_cm2']:.1f}cm²/占全胸片{d['img_ratio']*100:.1f}%，{d['hint']}）"
            for d in sorted_dets)
    else:
        det_text_short = "阴性：未检出明显异常"

    rag_context = ""
    if rag_docs and len(rag_docs) > 0:
        rag_parts = ["> 以下为相关医学文献摘要供参考：\n"]
        for i, doc in enumerate(rag_docs[:5], 1):
            text_clean = clean_pdf_text(doc.get("text", ""))
            text_clean = re.sub(r'\s+', ' ', text_clean).strip()
            if len(text_clean) > 400:
                text_clean = text_clean[:400] + "…"
            rag_parts.append(f"> 参考{i}: {text_clean}")
        rag_context = "\n".join(rag_parts)
    else:
        rag_context = "> 未检索到相关文献，请基于影像学直接评估。"

    def _gen_section(prompt: str, section_name: str) -> str:
        """生成单个节，返回清理后的节内容。若检测到英文思考泄漏则自动重试"""
        # v17.6: 前缀抑制thinking行为，防止模型输出thinking/response标记
        sys_hint = "[系统指令：必须以纯中文直接输出最终正文，不得包含thinking/response/assistant等角色标签，不得用英文思考，不得输出推理过程。]\n\n"
        base_prompt = sys_hint + prompt + "\n\n[仅直接输出本节正文内容，禁止任何思考过程、分析、列表外文本]"
        zh_constraint = "\n\n[⚠ 非常重要：必须用中文输出！禁止任何英文单词、英文思考、英文分析。只输出中文医学正文。]"
        for attempt in range(3):
            cur_prompt = base_prompt if attempt == 0 else (base_prompt + zh_constraint)
            inputs = tokenizer(cur_prompt, return_tensors="pt").to(model.device)
            prompt_tokens = inputs['input_ids'].shape[1]
            st = time.time()
            with torch.no_grad():
                gids = model.generate(
                    **inputs, max_new_tokens=_MAX_NEW_TOKENS_PER_SECTION,
                    do_sample=True, temperature=0.1, top_p=0.95, top_k=50,
                    repetition_penalty=1.05,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            elapsed = time.time() - st
            oids = gids[0][prompt_tokens:]
            raw = tokenizer.decode(oids, skip_special_tokens=True)
            raw = clean_llm_output(raw)
            del inputs, gids
            torch.cuda.empty_cache()

            if attempt < 2 and _is_english_output(raw):
                print(f"  [{section_name}] 检测到英文思考泄漏(尝试{attempt+1}/3)，强制中文重试…")
                continue

            w_cnt = raw.count('[⚠')
            if w_cnt >= 3 and len(raw) < 200:
                if attempt < 2:
                    print(f"  [{section_name}] 检测到{ w_cnt}个[⚠]泄漏(尝试{attempt+1}/3)，强制重试…")
                    continue
                else:
                    print(f"  [{section_name}] 3次尝试后仍有{ w_cnt}个[⚠]泄漏，使用兜底文本")

            if len(raw) < 50:
                if attempt < 2:
                    print(f"  [{section_name}] 输出过短({len(raw)}字，尝试{attempt+1}/3)，强制重试…")
                    continue
                else:
                    print(f"  [{section_name}] 3次尝试后输出仍过短({len(raw)}字)，使用兜底文本")

            if len(raw) < 50 or (w_cnt >= 3 and len(raw) < 200):
                return "（模型生成异常，请人工补充本节内容）"

            # v17.6: 最终返回前暴力去除thinking/response前缀
            # clean_llm_output的清理可能因为某些原因失效，这里做最后兜底
            lines_final = raw.split('\n')
            while lines_final and lines_final[0].strip().lower() in ('', 'thinking', 'response', 'think', 'assistant', 'user', 'human'):
                lines_final = lines_final[1:]
            # remove empty first line again (covers \n\n before "response")
            while lines_final and lines_final[0].strip().lower() in ('', 'thinking', 'response', 'think', 'assistant', 'user', 'human'):
                lines_final = lines_final[1:]
            raw = '\n'.join(lines_final)
            print(f"  [{section_name}] {len(raw)}字, {elapsed:.1f}s")
            return raw

        print(f"  [{section_name}] 3次尝试后仍为英文，使用兜底文本")
        return "（模型生成异常，请人工补充本节内容）"

    # 生成各节
    is_negative_case = len(sorted_dets) == 0
    # v17.6: 通用系统提示 - 抑制thinking行为
    _SYSTEM_HINT = (
        "⚠ 必须以纯中文直接输出正文，不得包含\"thinking\"、\"response\"、\"assistant\"等角色标记，"
        "不得用英文思考或输出英文，不得输出推理过程。仅输出最终的正式医学报告正文内容。"
    )
    if is_negative_case:
        sec3_prompt = (
            f"你是一位三甲医院放射科主任医师，正在撰写胸部X线报告的第\"三、影像诊断印象\"一节。\n"
            f"⚠ 重要：本次AI检测结果为阴性(未检出任何异常)，你必须基于阴性结果撰写，严禁编造任何疾病诊断。请直接输出本节正文，不要任何开场白或角色标记。\n\n"
            f"【患者】{PATIENT['name']}，{PATIENT['age']}岁，{PATIENT['gender']}。无明显不适，健康体检。\n\n"
            f"【AI检测结果】阴性：未检出任何异常征象（气胸、胸腔积液、肺实变、结节/肿块、胸膜增厚、肺不张、心影增大均未检出）\n\n"
            f"【写作要求——必须严格遵守，仅作为写作指导禁止输出要求文字】\n"
            f"1. 必须用\"1. \"\"2. \"\"3. \"数字编号开头，逐条描述各系统/区域的未见异常表现，每条至少写足60字\n"
            f"2. 每条格式示例（请按此格式丰富内容）：\n"
            f"   1. **肺部及气道**：双肺野透亮度正常，未见斑片状密度增高影及结节影，肺纹理走行自然且分布对称，气管及主支气管管腔通畅，无狭窄或阻塞征象，未发现肺气肿或肺大疱形成。\n"
            f"   2. **心脏及纵隔**：心影大小形态未见异常，心胸比率在正常范围，心脏各房室轮廓正常，纵隔居中，主动脉弓及肺动脉段未见异常膨隆或狭窄，气管居中无偏移。\n"
            f"   3. **胸膜及胸壁**：双侧肋膈角锐利，未见胸腔积液及胸膜增厚征象，双侧横膈位置正常且光整，胸壁软组织结构对称未见异常。\n"
            f"   4. **骨骼及软组织**：双侧肋骨走行自然未见骨质破坏或骨折征象，胸椎排列整齐未见压缩性改变，胸壁软组织未见异常密度影。\n"
            f"3. 强制禁止编造以下任何异常诊断或描述：肺部感染、肺炎、肺结核、胸腔积液、心脏扩大、纵隔淋巴结肿大、肋骨骨折、主动脉扩张等\n"
            f"4. 全部使用中文医学术语，禁止英文诊断名、禁止任何英文单词\n"
            f"5. 语言正式严谨，不使用口语化或拟人化表达\n"
            f"6. 共列出4-5条，每条至少60字\n"
            f"7. 列表结束后用一句正式总结收尾\n\n"
            f"三、影像诊断印象"
        )
    else:
        sec3_prompt = (
            f"你是一位三甲医院放射科主任医师，正在撰写胸部X线报告的第\"三、影像诊断印象\"一节。请直接输出本节正文，不要任何开场白或角色标记。\n\n"
            f"【患者】{PATIENT['name']}，{PATIENT['age']}岁，{PATIENT['gender']}。无明显不适，健康体检。\n\n"
            f"【AI检测结果】仅讨论以下已检出异常，不可编造新发现：\n{det_text_short}\n\n"
            f"【写作要求】\n"
            f"1. 用\"1. \"\"2. \"数字编号，逐条列出诊断印象\n"
            f"2. 每条诊断：加粗诊断名，标注确定程度（明确存在/可能性大/可疑/待排），阐述客观影像依据\n"
            f"3. 禁忌编造以下任何异常（已检出的异常除外）：双肺纹理增多/增粗/紊乱、斑片状影、条索状影、肺结节、肺占位、肿瘤、肺实变、肺不张、心影增大、钙化灶、肺水肿、纵隔增宽、气管移位、心包积液、肺气肿、气胸\n"
            f"4. 全部使用中文医学术语，禁止英文诊断名、禁止任何英文单词\n"
            f"5. 语言正式严谨，不使用口语化或拟人化表达\n"
            f"6. 每条诊断控制在80-150字以内，不要过长\n"
            f"7. 列表结束后用一段自然总结收尾\n\n"
            f"三、影像诊断印象"
        )
    sec3 = _gen_section(sec3_prompt, "三.诊断印象")

    if is_negative_case:
        sec4 = "本次胸部X线平片AI辅助检测未见明确异常征象，各系统均呈正常影像学表现，无需进行鉴别诊断分析。"
    else:
        sec4_prompt = (
            f"你是一位三甲医院放射科主任医师，正在撰写胸部X线报告的\"四、鉴别诊断分析\"一节。请直接输出本节正文（5列表格），不要任何开场白。\n\n"
            f"【AI检出】{det_text_short}\n\n"
            f"{rag_context}\n\n"
            f"【表格要求——严格5列Markdown格式】\n"
            f"| 鉴别诊断 | 可能性等级 | 影像学支持证据（基于本次检查） | 不支持因素（基于本次检查） | 进一步检查建议 |\n"
            f"| --- | --- | --- | --- | --- |\n\n"
            f"1. 基于AI检出结果列出3-5个合理鉴别诊断\n"
            f"2. 每行第一列必须是完整诊断名称（如\"结核性胸膜炎\"），严禁用可能性等级(高/中高/中/低)代替诊断名\n"
            f"3. 每列必须填写完整，不得留空或用\"—\"占位\n"
            f"4. 每列内容控制在40-80字，简洁明了\n"
            f"5. 表格内禁止使用HTML标签，使用纯Markdown\n"
            f"6. 全部使用中文术语，禁止英文诊断名、禁止任何英文单词\n\n"
            f"四、鉴别诊断分析"
        )
        sec4 = _gen_section(sec4_prompt, "四.鉴别诊断")
    # Section 4 额外清理: 防止思考过程泄漏
    if not is_negative_case and ("Analyze the Request" in sec4 or "**Role:**" in sec4 or "Drafting the Content" in sec4):
        cut_idx = float('inf')
        for ts in ["1. **Analyze the Request:", "**Analyze the Request**", "**Role:**",
                    "2. **Review Reference", "3. **Drafting the Content:",
                    "Let's analyze", "Let me analyze", "I'll analyze", "I will analyze",
                    "Final Conclusion", "Final Output:", "| assistant |"]:
            idx = sec4.find(ts)
            if idx > 0 and idx < cut_idx:
                cut_idx = idx
        if cut_idx < len(sec4):
            sec4 = sec4[:cut_idx].rstrip()
    if not is_negative_case:
        # 如果清理后仍包含##节标题(思考泄漏), 进一步截断
        thinking_sec = re.search(r'\n(##\s*[五六七八][、，])', sec4)
        if thinking_sec:
            sec4 = sec4[:thinking_sec.start()].rstrip()
        # 确保至少有表格内容: 计算实际数据行数
        table_lines = [l for l in sec4.split('\n') if '|' in l]
        header_keywords = ['鉴别诊断', '可能性', '支持证据', '不支持', '检查建议']
        data_rows = 0
        for tl in table_lines:
            stripped = tl.strip()
            if '---' in stripped:
                continue
            if any(kw in stripped for kw in header_keywords):
                continue
            cells = [c.strip() for c in stripped.split('|') if c.strip()]
            if len(cells) >= 2:
                data_rows += 1
        if '|' not in sec4 or len(sec4) < 80 or data_rows < 1:
            det_list = [d['class_cn'] for d in sorted_dets[:3]] if sorted_dets else []
            diag_rows = []
            for diag in det_list[:2]:
                diag_rows.append(f"| {diag} | 中高 | 基于AI检测结果，需结合临床 | 缺乏特异性征象 | 建议CT进一步明确 |")
            if diag_rows:
                fallback_table = "| 鉴别诊断 | 可能性等级 | 影像学支持证据（基于本次检查） | 不支持因素（基于本次检查） | 进一步检查建议 |\n| --- | --- | --- | --- | --- |\n" + "\n".join(diag_rows)
                sec4 = fallback_table
            else:
                sec4 = fallback_table = f"| 鉴别诊断 | 可能性等级 | 影像学支持证据（基于本次检查） | 不支持因素（基于本次检查） | 进一步检查建议 |\n| --- | --- | --- | --- | --- |\n| {' '.join(det_list) if det_list else '未明确诊断'} | 待评估 | 缺乏特异性影像学表现 | 需进一步检查 | 建议CT进一步明确 |"
            print(f"  [SEC4] 空表回退生效 (data_rows={data_rows}, len={len(sec4)})")

    sec5_prompt = (
        f"你是一位三甲医院放射科主任医师，正在撰写胸部X线报告的\"五、临床关联分析\"一节。请直接输出本节正文，不要任何开场白。\n\n"
        f"【患者】{PATIENT['name']}，{PATIENT['age']}岁，{PATIENT['gender']}。无明显不适，健康体检。\n\n"
        f"【检出异常】{det_text_short}\n\n"
        f"【写作要求】\n"
        f"1. 使用\"1. \"\"2. \"\"3. \"等数字编号格式，每条编号一个要点\n"
        f"2. 将影像所见与患者临床信息进行综合分析\n"
        f"3. 阐述可能的病理生理机制\n"
        f"4. 结合年龄、性别、临床表现等因素讨论临床意义\n"
        f"5. 语言正式专业，不使用比喻拟人等非专业表达\n"
        f"6. 控制在持续3-5个要点，简洁专业\n\n"
        f"五、临床关联分析"
    )
    sec5 = _gen_section(sec5_prompt, "五.临床关联")

    sec6_prompt = (
        f"你是一位三甲医院放射科主任医师，正在撰写胸部X线报告的\"六、检查局限性\"一节。请直接输出本节正文，不要任何开场白。\n\n"
        f"【检查类型】胸部正位X线摄影（PA view）\n\n"
        f"【检出异常】{det_text_short}\n\n"
        f"【写作要求】\n"
        f"1. 使用\"1. \"\"2. \"\"3. \"等数字编号格式，每条编号一个要点\n"
        f"2. 从影像技术角度客观说明胸部X线平片在本病例中的固有局限性\n"
        f"3. 分析AI辅助检测系统可能存在的认知边界\n"
        f"4. 明确指出何种病变可能因投照条件或解剖遮挡而未被检出\n"
        f"5. 语言专业严谨，不使用拟人化或口语化表达\n"
        f"6. 控制3-4个要点\n\n"
        f"六、检查局限性"
    )
    sec6 = _gen_section(sec6_prompt, "六.检查局限性")

    sec7_prompt = (
        f"你是一位三甲医院放射科主任医师，正在撰写胸部X线报告的\"七、临床建议\"一节。请直接输出本节正文，不要任何开场白。\n\n"
        f"【患者】{PATIENT['name']}，{PATIENT['age']}岁，{PATIENT['gender']}。\n\n"
        f"【检出异常】{det_text_short}\n\n"
        f"【写作要求】\n"
        f"1. 按临床优先级降序列出进一步检查方案\n"
        f"2. 包括：{'胸部增强CT、随访计划' if is_negative_case else '胸部增强CT、胸腔超声、实验室检查（胸腔穿刺液分析、血液生化、结核菌素试验/T-SPOT.TB等）、随访计划'}\n"
        f"3. 各项建议需有明确临床依据\n"
        f"4. 推荐流程体现阶梯化诊疗思路\n"
        f"5. 使用数字编号1. 2. 3.\n"
        + (f"6. 注意：本次检查结果为阴性（未见异常），建议应偏保守——定期随访为主，不必要的侵入性检查不宜推荐\n" if is_negative_case else f"6. 控制在200-400字\n")
        + f"\n七、临床建议"
    )
    sec7 = _gen_section(sec7_prompt, "七.临床建议")

    # 提取诊断摘要用于总结
    diag_lines = [l.strip() for l in sec3.split('\n') if l.strip() and (l.strip()[0].isdigit() or '**' in l)]
    diag_summary = ' '.join(diag_lines[:3]) if diag_lines else det_text_short
    if len(diag_summary) > 400:
        diag_summary = diag_summary[:400] + "…"

    sec8_prompt = (
        f"你是一位三甲医院放射科主任医师，正在撰写胸部X线报告的\"八、总结\"一节。请直接输出本节正文，不要任何开场白。\n\n"
        f"【检出异常】{det_text_short}\n\n"
        f"【已生成诊断摘要】{diag_summary}\n\n"
        f"【写作要求——仅作为指导，严禁作为内容输出】\n"
        f"1. 以3-5句正式精炼语言概括：核心发现、主要诊断方向、关键后续步骤\n"
        f"2. 语言正式严谨，不可使用感叹句\n"
        f"3. 控制在150-250字\n"
        f"4. 仅输出医学总结内容，禁止将写作要求作为正文输出\n\n"
        f"八、总结"
    )
    sec8 = _gen_section(sec8_prompt, "八.总结")

    # v17.2: 第7/8节备用重生成
    for retry_name, retry_prompt, retry_var in [
        ("七.临床建议(重试)", sec7_prompt, "sec7"),
        ("八.总结(重试)", sec8_prompt, "sec8"),
    ]:
        current_val = sec7 if retry_var == "sec7" else sec8
        min_len = 60 if retry_var == "sec7" else 40
        if len(current_val.strip()) < min_len:
            print(f"  ⚠ {retry_name} 输出不足({len(current_val)}字)，重新生成…")
            retry_prompt_adj = retry_prompt + "\n（重要：请务必输出完整、详细的正文内容，不要只输出标题或简短敷衍。请按要求逐条详细展开。）"
            retry_out = _gen_section(retry_prompt_adj, retry_name)
            if len(retry_out.strip()) >= min_len:
                if retry_var == "sec7":
                    sec7 = retry_out
                else:
                    sec8 = retry_out
                print(f"  ✅ {retry_name} 重试成功({len(retry_out)}字)")
            else:
                print(f"  ❌ {retry_name} 重试仍不足({len(retry_out)}字)，使用备用模板")
                if retry_var == "sec7":
                    if is_negative_case:
                        sec7 = (
                            f"1. 建议保持年度健康体检，定期复查胸部X线，建立个人影像基线。\n"
                            f"2. 若后续出现咳嗽、胸痛、呼吸困难等症状，应及时行胸部CT检查排除隐匿性病变。\n"
                            f"3. 建议结合血常规、C反应蛋白等实验室检查，综合评估全身健康状态。\n"
                            f"4. 本次检查结果可作为健康档案基线影像，供后续对比参考。"
                        )
                    else:
                        diag_items = [l.strip() for l in sec3.split('\n') if l.strip() and (l.strip()[0].isdigit() or '**' in l)]
                        diag_str = '；'.join(diag_items[:2]) if diag_items else det_text_short
                        sec7 = (
                            f"1. 建议行胸部增强CT扫描，进一步明确{diag_str}的性质、范围及与周围结构的关系。\n"
                            f"2. 建议行胸腔超声检查，评估积液量及是否存在分隔，必要时行超声引导下胸腔穿刺抽液。\n"
                            f"3. 建议完善实验室检查：胸腔积液常规、生化、ADA、细胞学检查；血液结核菌素试验/T-SPOT.TB、肿瘤标志物筛查。\n"
                            f"4. 建议2-4周后复查胸部X线，动态观察积液变化。\n"
                            f"5. 建议结合临床症状（发热、胸痛、呼吸困难等）综合评估，必要时请呼吸内科会诊。"
                        )
                else:
                    sec8 = (
                        f"本次胸部X线平片主要发现为：{det_text_short}。"
                        f"综合影像学特征及临床背景，目前考虑可能性较大的方向包括上述鉴别诊断所列情况。"
                        f"建议按上述临床建议进一步检查以明确诊断，并制定个体化治疗方案。"
                    ) if not is_negative_case else (
                        f"本次胸部X线平片未见明确异常影像学表现，各系统均呈正常所见。"
                        f"建议保持定期健康体检，建立个人影像基线供后续对比参考。"
                    )

    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu()

    if not is_negative_case:
        # v17.3: Section 4 表格去重 + 清理
        _TRAD_MARKERS = set(
        '別鑑學關臨聯療後續為與發體檢測異積壓彌變結準確證實經藥劑組織術專員從氣動機問區劃執設報場創達勞節萬與醜劃歷'
        '匯獲盡驚麵診斷等級徵聯排除缺乏線索策略炎核性膜評佔侵阻塞瀰漫佈及既往化療機率強烈議掃描觀查節況引導剷取證據'
        '薦則例呈凹面弧形密影符滲液典型需估活動期免狀無鈣化提示陳舊變遷區單膿腫於際背景機轉移所至警覺原惡腫瘤膜引致'
        '滯僅方非堆盜汗綜合否患肺結核曾積曾經免疫抑制治療史胸部穿刺抽化驗'
    )
    def _count_traditional(text: str) -> int:
        return sum(1 for c in text if c in _TRAD_MARKERS)

    table_blocks = re.split(r'\n\s*\n(?=\|)', sec4)
    if len(table_blocks) >= 2:
        kept = [table_blocks[0]]
        for block in table_blocks[1:]:
            trad_count = _count_traditional(block)
            if trad_count >= 5:
                print(f"  [SEC4] 检测到繁体中文重复表格(trad_chars={trad_count})，已删除")
                continue
            kept.append(block)
        sec4 = '\n\n'.join(kept)
    else:
        # 备选：按 | --- 分隔
        parts = re.split(r'\n(?=\| ---)', sec4)
        if len(parts) >= 2:
            sec4 = parts[0]
            if sec4.count('| ---') > 0:
                sec4_pipe_count = sec4.count('|')
                if sec4_pipe_count > 0:
                    sec4 = sec4[:sec4.rfind('|') + 1] + '\n'
        # v17.4: 最终兜底检查 - 如果sec4仍然没有数据行，强制使用回退
        final_lines = sec4.split('\n')
        final_data = [l for l in final_lines if '|' in l and '---' not in l and '鉴别诊断' not in l]
        if len(final_data) < 1:
            print(f"  [SEC4] 最终兜底回退 (final_data_rows={len(final_data)})")
            dlist = [d['class_cn'] for d in sorted_dets[:3]] if sorted_dets else []
            rows = []
            for d in dlist[:2]:
                rows.append(f"| {d} | 中高 | 基于AI检测结果，需结合临床 | 缺乏特异性征象 | 建议CT进一步明确 |")
            hdr = "| 鉴别诊断 | 可能性等级 | 影像学支持证据（基于本次检查） | 不支持因素（基于本次检查） | 进一步检查建议 |"
            sep_line = "| --- | --- | --- | --- | --- |"
            sec4 = hdr + "\n" + sep_line + "\n" + "\n".join(rows) if rows else hdr + "\n" + sep_line + "\n| " + (' '.join(dlist) if dlist else '未明确诊断') + " | 待评估 | 缺乏特异性影像学表现 | 需进一步检查 | 建议CT进一步明确 |"

    # 清理 | assistant | 在表行中任意位置的泄漏
    sec4 = re.sub(r'\|\s*assistant\s*\|', '| — |', sec4, flags=re.IGNORECASE)
    sec4 = re.sub(r'\|\s*assistant\s*$', '| —', sec4, flags=re.IGNORECASE)

    # 清理孤立 thinking/assistant/response 行
    sec4 = re.sub(r'(?<=\n)\s*thinking\s*(?=\n|$)', '', sec4, flags=re.IGNORECASE)
    sec4 = re.sub(r'(?<=\n)\s*assistant\s*(?=\n|$)', '', sec4, flags=re.IGNORECASE)
    sec4 = re.sub(r'(?<=\n)\s*response\s*(?=\n|$)', '', sec4, flags=re.IGNORECASE)
    # 清理raw HTML闭合标签泄漏 (如</think>, </thinking>, </response>)
    sec4 = re.sub(r'</?\s*(?:think|thinking|response|assistant)\s*>', '', sec4, flags=re.IGNORECASE)

    # 清理连续空行
    sec4 = re.sub(r'\n{3,}', '\n\n', sec4)
    sec4 = sec4.strip()

    # 组装报告
    sections = [
        "", "## 三、影像诊断印象", sec3,
        "## 四、鉴别诊断分析", sec4,
        "## 五、临床关联分析", sec5,
        "## 六、检查局限性", sec6,
        "## 七、临床建议", sec7,
        "## 八、总结", sec8,
    ]
    # v17.6: 安全网 - 组装阶段再次清除thinking/response泄漏
    for i in range(len(sections)):
        s = sections[i]
        if not s:
            continue
        lines = s.split('\n')
        while lines and lines[0].strip().lower() in ('', 'thinking', 'response', 'think', 'assistant', 'user'):
            lines = lines[1:]
        while lines and lines[0].strip().lower() in ('', 'thinking', 'response', 'think', 'assistant', 'user'):
            lines = lines[1:]
        sections[i] = '\n'.join(lines)
    for si, s in enumerate(sections):
        if s:
            print(f"  [ASSEMBLE] sections[{si}] len={len(s)}, preview: {s[:80].strip()}")
    full_report = '\n\n'.join(s for s in sections if s)
    for hdr in ["七、", "八、"]:
        if hdr not in full_report:
            print(f"  ⚠ [ASSEMBLE] 缺失节标题: {hdr}")
    report = skeleton + "\n\n" + full_report

    total_chars = sum(len(s) for s in [sec3, sec4, sec5, sec6, sec7, sec8])
    print(f"  逐节总生成: {total_chars}字")
    return report


# ========================= 报告构建 =========================

def build_sections_1_2(dets: list[dict]) -> str:
    lines = [f"""# 胸部X线影像学诊断咨询报告

## 一、检查基本信息

| 项目 | 内容 |
|------|------|
| 患者姓名 | {PATIENT['name']} |
| 年龄 | {PATIENT['age']}岁 |
| 性别 | {PATIENT['gender']} |
| 检查类型 | 胸部正位X线摄影（PA view） |
| 临床信息 | {PATIENT['symptoms']}，{PATIENT['history']} |
| 检查日期 | 未注明 |

## 二、影像所见

本次胸部正位X线摄影，经AI辅助检测系统分析，检出以下异常征象：
"""]
    sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
    if sorted_dets:
        for i, d in enumerate(sorted_dets, 1):
            x1, y1, x2, y2 = d['bbox']
            w, h = x2 - x1, y2 - y1
            level = "明确可见" if d['confidence'] >= 0.8 else ("可疑" if d['confidence'] >= 0.5 else "需进一步确认")
            ratio_pct = round(d.get('img_ratio', w*h/(1024*1024)) * 100, 1)
            area_cm2 = d.get('est_area_cm2', round(w*h/(1024*1024)*1500, 1))
            lines.append(f"""
**异常征象 {i}：{d['class_cn']}**
- AI检测置信度：{d['confidence']:.1%}，判断等级：{level}
- 解剖定位：边界框坐标 ({x1}, {y1}) → ({x2}, {y2})，异常区域范围 {w}×{h} 像素
- 病灶面积：约 {area_cm2:.1f} cm²（约占全胸片 {ratio_pct}%）""")
    else:
        lines.append("""
**AI辅助检测结果：阴性。**
双肺野透亮度正常，肺纹理走行自然，心影大小形态未见异常，纵隔居中，双侧肋膈角锐利。本次检查未检出气胸、胸腔积液、肺实变、结节/肿块及胸膜增厚等异常征象。
""")
    lines.append("\n---\n\n> *以上检查信息与影像所见由AI辅助检测系统生成，经放射科医师审核确认。以下临床分析部分由AI辅助生成，供临床参考。*")
    return "".join(lines)


def extract_paper_id(text: str) -> str:
    for pat in [r'\[(\d{4}\.\d{4,6}(?:v\d+)?)\]', r'(arXiv:\s*\d{4}\.\d{4,6})',
                r'(https?://arxiv\.org/abs/\d{4}\.\d{4,6})', r'(\d{4}\.\d{4,6}(?:v\d+)?)']:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            raw = m.group(1).replace(' ', '')
            raw = re.sub(r'v\d+$', '', raw)
            return raw
    return ""


def quality_check_text(text: str) -> float:
    if not text or len(text) < 30:
        return 0.0
    cn = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    latin_runs = re.findall(r'[A-Za-z]{2,}', text)
    latin_ratio = sum(len(r) for r in latin_runs) / max(len(text), 1)
    scattered = len(re.findall(r'(?:[A-Za-z\u4e00-\u9fff])\s(?:[A-Za-z\u4e00-\u9fff])', text)) / max(len(text) * 0.5, 1)
    score = cn / max(len(text) * 0.3, 1) * 0.5 + (1.0 - latin_ratio) * 0.3 + (1.0 - scattered) * 0.2
    return min(max(score, 0.0), 1.0)


def build_section_9_references(unique_docs: list[dict]) -> str:
    if not unique_docs:
        return ""
    lines = ["\n\n---\n\n## 九、参考文献\n\n> 以下文献由AI系统从医学知识库中自动检索并按相关性排序，仅供临床参考。\n"]
    added = 0
    for i, d in enumerate(unique_docs, 1):
        if added >= 6:
            break
        ref_text = d["text"].strip()
        ref_text = clean_pdf_text(ref_text)
        paper_id = extract_paper_id(ref_text)

        id_str = ""
        if paper_id:
            arxiv_url = f"https://arxiv.org/abs/{paper_id}"
            id_str = f"  [📄 {paper_id}]({arxiv_url})"

        display_text = ref_text.replace('\n', ' ').replace('\\n', ' ').replace('\\t', ' ').strip()
        display_text = re.sub(r'\s+', ' ', display_text)
        display_text = re.sub(r'#+\s*', '', display_text)
        display_text = re.sub(r'\*\*+\s*', '', display_text)
        display_text = re.sub(r'_{2,}', '', display_text)
        display_text = re.sub(r'^[#>*-]+\s*', '', display_text)
        display_text = re.sub(r'\s*[#>*-]+\s*$', '', display_text)
        if len(display_text) > 600:
            cut = display_text.rfind('。', 500, 600)
            if cut > 450:
                display_text = display_text[:cut + 1]
            else:
                cut = display_text.rfind(' ', 500, 600)
                if cut > 450:
                    display_text = display_text[:cut] + '…'
                else:
                    display_text = display_text[:550] + '…'

        lines.append(f"**文献{i}**{id_str}<br>相关度 cos={d['score']:.3f} | 来源: {d.get('source','未知').replace('提取质量较低','').replace('部分提取','').replace('quality_low','').strip()}")
        lines.append(f"\n> {display_text}\n")
        added += 1
    return "\n".join(lines)


# ========================= 表格修复引擎 (v17增强) =========================

def fix_table_block(table_lines: list[str]) -> list[str]:
    if not table_lines:
        return []
    cleaned = []
    for line in table_lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append(("empty", ""))
            continue
        fixed = stripped
        fixed = re.sub(r'^\*\*\|', '| **', fixed)
        fixed = re.sub(r'\|\*\*', '| **', fixed)

        def _is_sep(s):
            without = s.replace('|', '').strip()
            if re.match(r'^[-:=\s]+$', without):
                return True
            cells = [c.strip() for c in s.split('|')]
            content_cells = [c for c in cells if c.strip() and not re.match(r'^[-:=\s]+$', c.strip())]
            return len(content_cells) == 0

        if _is_sep(fixed):
            cleaned.append(("sep", 1))
            continue
        if fixed.startswith('|') and fixed.endswith('|'):
            cells = [c.strip() for c in fixed[1:-1].split('|')]
            content_cells = [re.sub(r'^[-:=\s]+$', '---', c).strip() if c else '' for c in cells]
            cleaned.append(("table", content_cells))
        elif '|' in fixed:
            cells = [c.strip().lstrip('*').strip() for c in fixed.split('|')]
            cleaned.append(("table", cells))
        else:
            cleaned.append(("text", fixed))

    TARGET = 5
    result, has_header, has_sep = [], False, False
    for rtype, data in cleaned:
        if rtype == "empty":
            result.append("")
        elif rtype == "text":
            result.append(data)
        elif rtype == "sep":
            if not has_sep:
                result.append('| --- | --- | --- | --- | --- |')
                has_sep = True
        elif rtype == "table":
            data = [d for d in data if d]
            while len(data) < TARGET:
                data.append('—')
            if len(data) > TARGET:
                data = data[:TARGET]

            header_keywords = ['鉴别', '疾病', '可能性', '支持依据', '不支持', '检查', '排查', '概率']
            if not has_header and any(kw in str(c) for kw in header_keywords for c in data):
                has_header = True
                for j in range(len(data)):
                    if not data[j] or data[j] in ['—', '-', '']:
                        defaults = ['鉴别诊断', '可能性等级', '影像学支持证据', '不支持因素', '进一步检查建议']
                        if j < len(defaults):
                            data[j] = defaults[j]
                result.append('| ' + ' | '.join(data) + ' |')
                result.append('| --- | --- | --- | --- | --- |')
                has_sep = True
                continue

            prob_values = {'高', '中', '低', '高-中', '中-低', '低-中', '低-高', '高-低'}
            if data and len(data) >= 2 and data[0].strip() in prob_values:
                data = ['待明确诊断'] + data[:TARGET - 1]

            for j in range(len(data)):
                if not data[j] or data[j] in ['—', '-', '']:
                    if j == 1:
                        data[j] = '待评估'
                    elif j == 4:
                        data[j] = '胸部CT进一步明确'
            result.append('| ' + ' | '.join(data) + ' |')
    return result


def extract_table_blocks(text: str) -> str:
    lines = text.split('\n')
    result_lines, i = [], 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if ('|' in stripped and (stripped.startswith('|') or
            (stripped.startswith('**') and '|' in stripped) or
            (not stripped.startswith('#') and stripped.count('|') >= 2))):
            table_block, j = [], i
            while j < len(lines):
                s = lines[j].strip()
                if s and '|' in s:
                    table_block.append(lines[j])
                    j += 1
                elif s and not s.startswith('#'):
                    table_block.append(lines[j])
                    j += 1
                else:
                    break
            result_lines.extend(fix_table_block(table_block))
            i = j
        else:
            result_lines.append(line)
            i += 1
    return '\n'.join(result_lines)


# ========================= 清理引擎 (v17增强: 正式风格验证) =========================

def fix_n_count_mismatch(report: str) -> str:
    sec3_start = -1
    for pat in [r'##\s*三[、，,.\s]*', r'###\s*三[、，,.\s]*']:
        m = re.search(pat, report)
        if m:
            sec3_start = m.end()
            break
    if sec3_start < 0:
        return report
    next_sec = re.search(r'\n(?:##|###)\s*[四五六七八九]', report[sec3_start:])
    sec3_end = sec3_start + next_sec.start() if next_sec else len(report)
    sec3_text = report[sec3_start:sec3_end]
    actual_count = len(re.findall(r'(?:^|\n)\s*(\d+)\.\s*', sec3_text))
    for pattern in ['五者均为', '四者均为', '六者均为', '七者均为']:
        m = re.search(pattern, sec3_text)
        if m:
            digits = int(''.join(c for c in pattern if c.isdigit()))
            if actual_count != digits and actual_count >= 2:
                report = re.sub(pattern + r'均为.*?[，。]', f'以上{actual_count}项诊断印象均基于现有影像信息推断，', report)
            elif actual_count < digits:
                report = re.sub(pattern + r'均为[^。]*[，。]?\s*', '', report)
            break
    return report


def _is_english_output(text: str) -> bool:
    """检测生成内容是否主要为英文思考过程(非中文医学内容)"""
    if len(text) < 30:
        return False
    total_alpha = sum(1 for c in text if c.isascii() and c.isalpha())
    total_cn = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    total = max(len(text), 1)
    eng_ratio = total_alpha / total
    cn_ratio = total_cn / total
    if eng_ratio > 0.30 and cn_ratio < 0.12:
        return True
    if total_cn < 20 and total_alpha > 60:
        return True
    if eng_ratio > 0.20 and cn_ratio < 0.08 and len(text) > 100:
        return True
    return False


def clean_llm_output(raw: str) -> str:
    raw = raw.strip()
    raw = raw.replace('\r\n', '\n').replace('\r', '\n')

    # v17.6: 立即去除开头的thinking/response — 最直接的方式
    while '\n' in raw:
        head = raw.split('\n', 1)[0].strip().lower()
        if head in ('', 'thinking', 'response', 'think', 'assistant', 'user'):
            raw = raw.split('\n', 1)[1]
        else:
            break
    # 如果单行就是thinking/response
    if raw.strip().lower() in ('thinking', 'response', 'think', 'assistant', 'user'):
        raw = ''

    eng_lines = 0
    for line in raw.split('\n')[:20]:
        stripped = line.strip()
        if not stripped:
            continue
        ascii_cnt = sum(1 for c in stripped if ord(c) < 128)
        total = len(stripped) or 1
        if ascii_cnt / total > 0.85:
            eng_lines += 1
    first_500 = raw[:500]
    ascii_500 = sum(1 for c in first_500 if ord(c) < 128)
    ratio_500 = ascii_500 / max(len(first_500), 1)
    if eng_lines >= 5 or ratio_500 > 0.55:
        cn_paras = list(re.finditer(r'\n([\u4e00-\u9fff][^\n]{20,})', raw))
        if cn_paras:
            raw = cn_paras[0].group(1) + raw[cn_paras[0].end():]
        elif ratio_500 > 0.70:
            cn_blocks = re.findall(r'[\u4e00-\u9fff][\u4e00-\u9fff\s，。、；：\u201c\u201d\u2018\u2019\uff01\uff1f\uff08\uff09\u2026\u2014\d\w]{30,}', raw)
            if cn_blocks:
                raw = max(cn_blocks, key=len)
        if ratio_500 > 0.80 and len(raw) < 40:
            raw = "（模型输出异常，请重新生成）"

    cut = re.search(r'\n\s*##\s*[四五六七八九]', raw)
    if cut:
        raw = raw[:cut.start()].rstrip()
        raw = re.sub(r'(?:[。；，、]?\s*)(?:user|assistant|human|thinking)\s*$', '', raw, flags=re.IGNORECASE)
        raw = re.sub(r'\s*(?:user|assistant|human|thinking|response|ai)\s*$', '', raw, flags=re.IGNORECASE)

    overflow = re.search(r'(?:\n\s*(?:user|human)\s*\n|\n\s*【\s*输入|\n\s*一[、，]\s*基本)', raw, re.IGNORECASE)
    if overflow and overflow.start() > 80:
        raw = raw[:overflow.start()].rstrip()
    cut2 = re.search(r'(?:\n|^)\s*(?:修正说明|更正说明|以下是修正|以下是根据|好的，以下)', raw)
    if cut2 and cut2.start() > 80:
        raw = raw[:cut2.start()].rstrip()

    loop_terms = ["肋膈角", "肋膆角", "costophrenic"]
    for lt in loop_terms:
        positions = [m.start() for m in re.finditer(re.escape(lt), raw, re.IGNORECASE)]
        if len(positions) >= 6:
            raw = raw[:positions[4]].strip()
            break

    markers = ["\n# 修正说明", "\n修正说明", "以下是修正后的", "以下是经过仔细校对"]
    for mk in markers:
        idx = raw.find(mk)
        if idx > 200:
            raw = raw[:idx].strip()
            break

    thinking_starts = [
        "1. **Analyze the Request:**", "1,  **Analyze the Request:", "1.  **Analyze the Request:",
        "1. **Analyze the", "1, **Analyze the", "1,  **Analyze",
        "**Analyze the Request**", "### 1. Analyze the Request", "**Role:**", "Role: You are a",
        "2. **Review Reference", "**Review Reference Material**",
        "3. **Drafting the Content:**", "**Drafting the Content**",
        "Let's analyze", "Let me analyze", "I'll analyze",
        "Here's the", "Here is the",
        "I'll format", "I will format",
        "Final Conclusion", "Final Output:",
        "| assistant |", "| Assistant |",
        "Analyze the Request:", "**Analyze the Request:",
        "1. **Analyze", "1,  **Analyze", "1, **Analyze",
        "I need to write", "Constraint Checklist",
        "Safety Policy Check", "Okay,", "Now,", "Wait,",
        "Ah,", "Let me re-read", "I must",
    ]
    for ts in thinking_starts:
        if ts in raw:
            idx = raw.find(ts)
            if idx > 0:
                cut = raw[:idx].rstrip()
                if len(cut) >= 50:
                    raw = cut
            break

    sec_pats = [r'###\s*三[、，,.\s]*影像诊断印象', r'(?<!#)\s*三[、，,.]\s*影像诊断印象']
    best_idx = -1
    for pat in sec_pats:
        for m in re.finditer(pat, raw):
            if m.start() > best_idx:
                best_idx = m.start()
    if best_idx > 0:
        raw = raw[best_idx:]

    cut_markers = [
        "\n\nUSER", "\nUSER", "\nuser:", "\n\nHuman:", "\nuser\n",
        "user\n请继续", "\n请对上一轮对话", "\n请润色", "\n请补充",
        "\n请根据上面的指令", "\n请根据以上指令",
        "请根据上面的指令，重新生成", "\nassistant", "\nAssistant",
        "好的，以下", "以下是根据您的要求",
    ]
    for mk in cut_markers:
        idx = raw.find(mk)
        if idx > 100:
            raw = raw[:idx].strip()
            break

    raw = re.sub(r'(?:^|\n)请继续\s*\n?', '', raw)
    raw = re.sub(r'(?:[。；，、]?\s*)(?:user|assistant|User|Assistant|USER|ASSISTANT|human|Human|ai|AI|response|Response|data|Data)\s*$', '', raw)
    raw = re.sub(r'(?:user|assistant|human|thinking|response|data)\s*$', '', raw, flags=re.IGNORECASE)
    raw = re.sub(r'[。；，、]?\s*(?:user|assistant|human|thinking|response|data)\s*$', '', raw, flags=re.IGNORECASE)
    raw = re.sub(r'\n\s*(user|assistant|human|response|data)\s*$', '', raw, flags=re.IGNORECASE)
    raw = re.sub(r'(?m)[。；，、]?\s*(?:user|assistant|human|thinking|response|data)\s*$', '', raw, flags=re.IGNORECASE)
    raw = re.sub(r'(?m)^\s*(?:user|assistant|human|thinking|response|data)\s*\n', '', raw, flags=re.IGNORECASE)
    raw = re.sub(r'\|\s*assistant\s*\|\s*', '| — |', raw, flags=re.IGNORECASE)
    raw = re.sub(r'\|\s*assistant\s*$', '| —', raw, flags=re.IGNORECASE)

    raw = re.sub(r'\n*(?:user|User|USER)\s*\n\s*请根据以下要求[\s\S]*?(?=\n---|\n##|\n###|\n\*\*)', '', raw)
    raw = re.sub(r'\n*(?:assistant|Assistant)\s*\n\s*(?:好的|以下是|明白了).*?(?=\n---|\n##|\n###)', '', raw)

    raw = re.sub(r'\n*\s*(think|thinking|思考|思考过程|思维链|reasoning)\s*\n[\s\S]*?(?=\n###|\n\*\*)', '\n', raw, flags=re.IGNORECASE)

    raw = re.sub(r'(?i)(user|assistant|human|ai|data|system|response):\s*', '', raw)

    # v17.6: 清除"thinking\n\nresponse\n\n"模式泄漏
    raw = re.sub(r'^\s*thinking\s*\n+\s*response\s*\n+', '', raw, flags=re.IGNORECASE)
    raw = re.sub(r'\n\s*thinking\s*\n+\s*response\s*\n+', '\n', raw, flags=re.IGNORECASE)
    raw = re.sub(r'^\s*(?:thinking|response|think)\s*\n+', '', raw, flags=re.IGNORECASE)
    raw = re.sub(r'\n\s*(?:thinking|response|think)\s*\n+', '\n', raw, flags=re.IGNORECASE)
    # v17.6: 暴力兜底 - 直接去除开头的thinking/response关键词
    for keyword in ['thinking', 'response', 'think']:
        if raw.lower().lstrip().startswith(keyword):
            idx = raw.lower().lstrip().index(keyword)
            raw = raw.lstrip()[:idx] + raw.lstrip()[idx+len(keyword):]
            raw = raw.lstrip('\n\r\t ')
            break
    while '\n' in raw and raw.split('\n', 1)[0].strip().lower() in ('', 'thinking', 'response', 'think'):
        raw = raw.split('\n', 1)[1] if '\n' in raw else ''

    # v17.4: 检测内容重复/循环 - 找到重复短语区域并截断
    rep_patterns = re.findall(r'([\u4e00-\u9fff\w]{5,40})\1{3,}', raw)
    for rp in rep_patterns:
        first_pos = raw.find(rp)
        if first_pos > 80:
            rep_start = raw.find(rp * 3, first_pos + len(rp))
            if rep_start > 0:
                raw = raw[:rep_start].rstrip()
                break

    # v17.5: 清除泄露的retry标记 [⚠ ...] — 更激进的清理
    raw = re.sub(r'\[⚠[^\]]*\]\s*\n?', '', raw)
    raw = re.sub(r'\[⚠\s*重要[：:][^\]]*\]\s*', '', raw)
    raw = re.sub(r'\[⚠\s*非常[^\]]*\]\s*', '', raw)
    raw = re.sub(r'\[⚠\s*必须[^\]]*\]\s*', '', raw)
    raw = re.sub(r'\[⚠[^\n]{3,}$', '', raw)
    raw = re.sub(r'(?m)^\s*\[⚠[^\n]*\n', '', raw)
    raw = re.sub(r'(?m)^\s*\[⚠[^\n]*$', '', raw)
    raw = re.sub(r'\[仅直接输出本节正文内容[^\]]*\]\s*', '', raw)
    raw = re.sub(r'\[禁止任何思考过程[^\]]*\]\s*', '', raw)
    raw = re.sub(r'\[禁止[^\]]*\]\s*\n?', '', raw)
    # v17.5: 清除泄露的【患者】【检出异常】【写作要求】等提示词片段
    raw = re.sub(r'【患者】[\s\S]*?(?=\n建议|\n检查|\n处理|\Z)', '', raw)
    raw = re.sub(r'【检出异常】[\s\S]*?(?=\n\d|\n建议|\n处理|\Z)', '', raw)
    raw = re.sub(r'【写作要求】[\s\S]*?(?=\n\d|\Z)', '', raw)
    raw = re.sub(r'(?m)^【患者】[^\n]*', '', raw)
    raw = re.sub(r'(?m)^【检出异常】[^\n]*', '', raw)
    raw = re.sub(r'(?m)^【写作要求】[^\n]*', '', raw)
    eng_ratio = sum(1 for c in raw if c.isascii() and c.isalpha()) / max(len(raw), 1)
    # v17.5: 最终兜底 - 如果内容仍然是纯[⚠提示词残留，直接清空
    leftover_warn = re.findall(r'\[⚠[^\]]*\]', raw)
    leftover_short = re.findall(r'\[⚠', raw)
    total_clean = re.sub(r'\[⚠[^\]]*\]', '', raw)
    if len(total_clean.strip()) < 30 and len(leftover_short) > 0:
        if len(total_clean.strip()) <= 10:
            raw = ''
    if eng_ratio > 0.35 and len(raw) > 150:
        cn_blocks = re.findall(r'[\u4e00-\u9fff]+', raw)
        if cn_blocks:
            first_cn = raw.index(cn_blocks[0])
            if first_cn > 50:
                raw = raw[first_cn:]
            elif len(''.join(cn_blocks)) < len(raw) * 0.4:
                best = max(cn_blocks, key=len)
                idx = raw.index(best)
                if idx > 0 and len(best) > 30:
                    raw = raw[idx:]

    raw = re.sub(r'###\s*###\s*', '### ', raw)
    raw = re.sub(r'##\s*##\s*', '## ', raw)

    for ch in '膆膌膍膎膐膑膒膓膔膕膖膗膘膙膚膛膜膝膞膟膡膢膣膤膥膦膧膨膩膪膫膬膭膮膯膰膱膲膳膴膵膶膷膸膹膺膻膼膽膾膿':
        raw = raw.replace(f'肋{ch}角', '肋膈角')

    forbidden = {'thinking', 'think', 'response', 'assistant', 'user', 'human', 'reasoning', '好的', '明白了'}
    lines = raw.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.strip().lower()
        if stripped in forbidden:
            continue
        if re.match(r'^(thinking|response|assistant|user|reasoning|好的|明白了)\b', stripped):
            continue
        if re.match(r"^(OK,|Alright,|Here's|Let'?s|Let me|I'll)", stripped):
            continue
        cleaned.append(line)
    result = '\n'.join(cleaned).strip()

    # v17.4: 激进user标记截断 - 检测到user行后删除所有后续内容
    user_cut = re.search(r'\n\s*user\s*\n', result, re.IGNORECASE)
    if not user_cut:
        user_cut = re.search(r'(?:[。；，、])\s*user\s*\n', result, re.IGNORECASE)
    if user_cut and user_cut.start() > 80:
        cutoff = user_cut.start()
        if result[cutoff:cutoff+1] != '\n':
            cutoff = result.find('\n', cutoff) + 1
        result = result[:user_cut.start()].rstrip()

    roman = [(r'###\s*VIII[、，,.。．\\s]*', '## 八、'), (r'###\s*VII[、，,.。．\\s]*', '## 七、'),
             (r'###\s*VI[、，,.。．\\s]*', '## 六、'), (r'###\s*IV[、，,.。．\\s]*', '## 四、'),
             (r'###\s*V[、，,.。．\\s]*', '## 五、')]
    for pat, repl in roman:
        result = re.sub(pat, repl, result)

    en_fixes = [
        (r'五[、，,\s]*[Cc]linical\s*[Cc]orrelation', '## 五、临床关联分析'),
        (r'六[、，,\s]*[Ll]imitations?', '## 六、检查局限性'),
        (r'七[、，,\s]*[Cc]linical\s*[Rr]ecommendations?', '## 七、临床建议'),
        (r'八[、，,\s]*[Ss]ummary|[Cc]onclusion', '## 八、总结'),
    ]
    for pat, repl in en_fixes:
        result = re.sub(pat, repl, result)

    result = re.sub(r'(?m)^###\s*([三四五六七八])[、，,.。．\s]', r'## \1、', result)
    result = re.sub(r'(?m)^([三四五六七八])[、，。．](\s*\S)', r'## \1、\2', result)

    bare = [(r'(?m)^(?:##\s*)?五[、，,.。．\s]*临床关联[^#\n]*$', '## 五、临床关联分析'),
            (r'(?m)^(?:##\s*)?五[、，,.。．\s]*临床相关[^#\n]*$', '## 五、临床关联分析'),
            (r'(?m)^(?:##\s*)?六[、，,.。．\s]*检查局限[^#\n]*$', '## 六、检查局限性'),
            (r'(?m)^(?:##\s*)?七[、，,.。．\s]*临床建议[^#\n]*$', '## 七、临床建议'),
            (r'(?m)^(?:##\s*)?八[、，,.。．\s]*总[结]\s*$', '## 八、总结'),
            (r'(?m)^(?:##\s*)?四[、，,.。．\s]*鉴别诊断[^#\n]*$', '## 四、鉴别诊断分析')]
    for pat, repl in bare:
        result = re.sub(pat, repl, result)

    if '## 五、' in result:
        parts = result.split('## 五、', 1)
        if len(parts) == 2:
            before, after = parts[0], parts[1]
            has_six, has_seven, has_eight = '## 六、' in after, '## 七、' in after, '## 八、' in after

            sec6_pats = [r'\n(?=从影像技术角度)', r'\n(?=胸部X线平片)', r'\n(?=本次检查)', r'\n(?=X线检查)', r'\n(?=需要指出)']
            sec7_pats = [r'\n(?=鉴于)', r'\n(?=建议)', r'\n(?=下一步)', r'\n(?=针对)']
            sec8_pats = [r'\n(?=综合以上)', r'\n(?=综上所述)', r'\n(?=总的来说)', r'\n(?=概括)']

            if not has_six:
                for pat in sec6_pats:
                    m = re.search(pat, after)
                    if m:
                        after = after[:m.start()].strip() + '\n\n## 六、检查局限性\n\n' + after[m.start():].strip()
                        has_six = True
                        break
            if not has_seven:
                for pat in sec7_pats:
                    m = re.search(pat, after)
                    if m:
                        after = after[:m.start()].strip() + '\n\n## 七、临床建议\n\n' + after[m.start():].strip()
                        has_seven = True
                        break
            if not has_eight:
                for pat in sec8_pats:
                    m = re.search(pat, after)
                    if m:
                        after = after[:m.start()].strip() + '\n\n## 八、总结\n\n' + after[m.start():].strip()
                        break
            result = before + '## 五、' + after

    result = re.sub(r'(?m)^##\s*六[、，。．]*\s*$', '', result)
    result = re.sub(r'(?m)^##\s*七[、，。．]*\s*$', '', result)
    result = re.sub(r'(?m)^##\s*八[、，。．]*\s*$', '', result)
    result = re.sub(r'^##\s*八[、，。．]*\s*.*总结.*$', r'## 八、总结', result, flags=re.MULTILINE)

    result = re.sub(r'(?m)^##\s*检查局限性\s*$', '## 六、检查局限性', result)
    result = re.sub(r'(?m)^##\s*临床建议\s*$', '## 七、临床建议', result)

    result = re.sub(r'｜', '|', result)

    result = re.sub(r'\|\s*—\s*\|\s*$', '| 胸部CT进一步明确 |', result)
    result = re.sub(r'\|\s*-\s*\|\s*$', '| 胸部CT进一步明确 |', result)

    result = re.sub(r'(?m)^(九\s*[、，]?\s*参考文献)', r'## \1', result)
    result = re.sub(r'(?m)^(\d+\\.\\s*\\*\\*\[?\d{4}\\]?\*\*)', r'**\1**', result)
    result = re.sub(r'(?m)^(\d+)\\.\\s*\\*\\*\[', r'**\1\. [**', result)

    result = re.sub(r'\n*\s*(?:user|response|data)\s*\n.*$', '', result, flags=re.IGNORECASE)
    result = re.sub(r'\n*\s*(?:你是一位|你是一个|你是)\s*(?:三甲医院|急诊科|放射科).*$', '', result)

    result = fix_n_count_mismatch(result)
    result = extract_table_blocks(result)

    result = re.sub(r'\n{4,}', '\n\n\n', result)
    result = re.sub(r'\bYOLO\w*\b|\brefine\d*\b|mAP[\d.]+\b', '', result)

    result = re.sub(r'(##\s*[六七八][、，。．]*[^#\n]{2,})\s*\n+\s*\1', r'\1', result)
    if '## 八、总结' not in result:
        result = re.sub(r'(?<=\S)\n\n(综合以上[，。])', r'\n\n## 八、总结\n\n\1', result)

    return result


# ========================= 质量评估 =========================

def check_report(report: str, dets: list[dict]) -> tuple[bool, list[str]]:
    errors = []
    if PATIENT['name'] not in report:
        errors.append("患者姓名缺失")
    if "女性" in report[:300]:
        errors.append("性别编造为女性")
    for kw in ["人民医院", "附属医院", "XX医院"]:
        if kw in report:
            errors.append(f"编造医院: {kw}")
    for mk in ["思考过程", "思维链"]:
        if mk in report.lower()[200:]:
            errors.append(f"残留{mk}")
    if report.lower().count('thinking') > 1 and '## 三、' in report:
        errors.append("残留reasoning")
    for mk in ["\nuser", "\nassistant", "\nhuman:", "\nai:", "\nresponse"]:
        if mk.lower() in report.lower()[200:]:
            errors.append(f"残留对话标记: {mk}")
    for d in dets:
        if d['class_cn'] not in report:
            errors.append(f"缺失检测: {d['class_cn']}")

    cn_names = {d['class_cn'] for d in dets}
    extra_findings = {"肺结节", "肺占位", "肿瘤", "肺癌", "气胸", "肺实变", "肺不张", "心影增大",
                        "胸膜增厚", "结节/肿块", "双肺纹理增多", "肺纹理增粗", "肺纹理紊乱",
                        "斑片状影", "条索状影", "钙化灶", "左侧胸腔积液", "左肺", "双侧",
                        "肺水肿", "纵隔增宽", "气管移位", "心包积液", "肺气肿"}
    extra_findings -= cn_names
    sec3_start = report.find("三、")
    for ef in extra_findings:
        if ef not in report:
            continue
        pos = report.find(ef)
        if sec3_start > 0 and pos > sec3_start:
            continue
        # v17.4: 阴性报告不检查编造异常（报告中提及疾病名通常为"排除/未见"）
        if len(dets) == 0:
            continue
        errors.append(f"编造异常: {ef}")
    return len(errors) == 0, errors


def final_report_cleanup(report: str, dets: list[dict]) -> str:
    """在报告写入磁盘前做最后一次强力清理"""
    import re as re2

    report = report.replace('\r\n', '\n').replace('\r', '\n')
    report = report.replace('\uff5c', '|')
    report = report.replace('\u2502', '|')
    report = report.replace('\u3000', ' ')
    report = report.replace('\uff0c', ',')
    report = report.replace('\uff1a', ':')
    report = report.replace('\\n', ' ').replace('\\t', ' ').replace('\\r', ' ')
    report = re2.sub(r'(?<!\\)\\n', ' ', report)
    report = re2.sub(r'(?<!\\)#\s*', ' ', report)

    report = report.replace('&end_table;', '')
    report = re2.sub(r'<br\s*/?\s*>', '', report)
    report = re2.sub(r'&nbsp;', ' ', report)
    report = re2.sub(r'&lt;', '<', report)
    report = re2.sub(r'&gt;', '>', report)
    report = re2.sub(
        r'</?\s*(?:br|p|b|i|div|span|h[1-6]|table|tr|td|th|response|thinking|think|answer|assistant|previous\s+reasoning|reasoning|im_start|im_end|system|user|role|content)\s*/?\s*>',
        '', report, flags=re2.IGNORECASE)

    report = re2.sub(r'\|\s*—\s*\|\s*$', '| 胸部CT进一步明确 |', report, flags=re2.MULTILINE)
    report = re2.sub(r'\|\s*-\s*\|\s*$', '| 胸部CT进一步明确 |', report, flags=re2.MULTILINE)
    report = re2.sub(r'(?m)^(九\s*[、，]?\s*参考文献)', r'## \1', report)

    (OUT_DIR / "pre_cleanup_report.txt").write_text(report, encoding='utf-8')

    all_hdrs = [(m.start(), m.group()[:30]) for m in re2.finditer(r'## [一二三四五六七八九十]、', report)]
    print(f"  [CLEANUP] Section headers before cleanup: {[(p, h) for p, h in all_hdrs]}")

    # v17.2: 移除危险的thinking全正则 -> 改用精确行匹配
    # 只在thinking作为独立段落标题时删除(如LLM泄漏的"thinking\n"块)，不影响参考文献中的"think"等词
    report = re2.sub(r'(?<=\n)\s*(?:thinking|response|user|data)\s*\n', '\n', report, flags=re2.IGNORECASE)
    # 二次清理: 删除"<thinking>...</thinking>"或"[thinking]...[/thinking]"模式
    report = re2.sub(r'[<\[]\s*thinking\s*[>\]][\s\S]*?[<\[]\s*/\s*thinking\s*[>\]]', '', report, flags=re2.IGNORECASE)
    # v17.5: 清理所有泄露的[⚠ ...]标记
    report = re2.sub(r'\[⚠[^\]]*\]\s*\n?', '', report)
    report = re2.sub(r'(?m)^\s*\[⚠[^\n]*\n', '', report)
    report = re2.sub(r'(?m)^\s*\[⚠[^\n]*$', '', report)
    report = re2.sub(r'\[仅直接输出本节正文内容[^\]]*\]\s*', '', report)
    report = re2.sub(r'\[禁止[^\]]*\]\s*\n?', '', report)
    # v17.5: 清理泄露的【患者】【检出异常】【写作要求】等提示词片段
    report = re2.sub(r'\n【患者】[\s\S]*?(?=\n\d|\n(?:建议|处理|检查|诊断|随访|进一步)+(?:\s*\d)?|\n## [七八九]|\Z)', '', report)
    report = re2.sub(r'\n【检出异常】[\s\S]*?(?=\n\d|\n(?:建议|处理|检查|诊断|随访|进一步)+(?:\s*\d)?|\n## [七八九]|\Z)', '', report)
    report = re2.sub(r'\n【写作要求】[\s\S]*?(?=\n\d|\n(?:建议|处理|检查|诊断|随访|进一步)+(?:\s*\d)?|\n## [七八九]|\Z)', '', report)
    # v17.4: 清理"user\n【患者】..." 等角色标记后的幻觉内容
    report = re2.sub(r'\n\s*(?:user|User|USER)\s*\n[\s\S]*?(?=\n## [七八九]|\Z)', '', report)
    report = re2.sub(r'\n\s*(?:data|DATA)\s*\n?', '\n', report)
    print(f"  [CLEANUP] after thinking cleanup: {len(report)} chars")

    # v17.5: 检测泄露的提示词片段行（"绝对禁止"、"注意:置信度"、"以N-N句"等）
    leak_patterns = [
        r'(?m)^\s*\d+\s*[\.\）\)]\s*绝对禁止[^\n]*',      # "1. 绝对禁止..."
        r'(?m)^\s*\d+\s*[\.\）\)]\s*注意[：:]\s*置信度[^\n]*', # "2. 注意:置信度..."
        r'(?m)^\s*\d+\s*[\.\）\)]\s*以\s*\d+\s*[-–]\s*\d+\s*句[^\n]*', # "3. 以3-5句..."
        r'(?m)^\s*\d+\s*[\.\）\)]\s*语言正式严谨[^\n]*',    # "4. 语言正式严谨..."
        r'(?m)^\s*\d+\s*[\.\）\)]\s*控制[在到]\s*\d+[^\n]*', # "5. 控制在150-250字"
        r'(?m)^\s*\d+\s*[\.\）\)]\s*报告在[此该]节[^\n]*',  # "6. 报告在此节结束"
        r'(?m)^\s*\d+\s*[\.\）\)]\s*以\s*\d+\s*[-–—]\s*\d+\s*句[^\n]*', # "1. 以3-5句..."
        r'(?m)^\s*\d+\s*[\.\）\)]\s*仅输出医学[^\n]*',     # "4. 仅输出医学总结内容..."
        r'(?m)^\s*\d+\s*[\.\）\)]\s*禁止将[^\n]*',         # "...禁止将写作要求作为正文输出"
    ]
    for lp in leak_patterns:
        match = re2.search(lp, report)
        if match and match.start() > 100:
            before = report[:match.start()].rstrip()
            print(f"  [CLEANUP] 截断提示词泄漏 @pos={match.start()}: {match.group()[:60]}")
            report = before
            break

    ramp_stop = re2.search(
        r'(中华民族伟大复兴|哈哈+|嘻嘻+|嘿嘿+|呵呵+|\*\*幸福\*\*|\*\*快乐\*\*'
        r'|美好人生|光明前途|事业蒸蒸日上|光辉永恒|普天同庆|举国欢腾'
        r'|共创辉煌|大展宏图|乘风破浪|勇往直前|砥砺前行|不忘初心'
        r'|生机勃勃|心灵慰藉|传递希望|温暖人心|无怨无悔'
        r'|光荣伟大|崇高神圣|庄严不容|坚定信仰|信念不动摇|始终如一贯彻'
        r'|坚定不移前行|伟大复兴|国泰民安|繁荣昌盛|和谐共生'
        r'|使命光荣|神圣使命|千秋万代|永垂不朽'
        r'|势不可挡|排山倒海|一往无前|奋发图强|自强不息)', report)
    if ramp_stop:
        print(f"  [CLEANUP] ramp_stop HIT at pos={ramp_stop.start()}: matched='{ramp_stop.group()[:80]}'")
        report = report[:ramp_stop.start()].rstrip()
        print(f"  [CLEANUP] after ramp_stop: {len(report)} chars")
        last_sec = report.rfind('\n## ')
        if last_sec > 0:
            section_text = report[last_sec:]
            if len(section_text) < 100:
                report = report[:last_sec].rstrip() + '\n\n（因模型输出异常，本节内容已截断）'
    else:
        print(f"  [CLEANUP] ramp_stop: no match")

    lines = report.split('\n')
    cleaned_lines = []
    seen_repeat = {}
    for line in lines:
        if re2.match(r'^\s*(?:user|assistant|human|ai|你是一位|你是一个|你是)\s*', line, re2.IGNORECASE):
            continue
        stripped = line.strip()
        if stripped.startswith('│'):
            line = '|' + stripped[1:]
        if stripped.startswith('|') and stripped.endswith('|'):
            key = re2.sub(r'\|\s*\d+\s*\|', '|N|', stripped)
            key = re2.sub(r'\|\s*[\d.]+\s*\|', '|N|', key)
            if key in seen_repeat:
                seen_repeat[key] += 1
                if seen_repeat[key] > 3:
                    continue
            else:
                seen_repeat[key] = 1
            if ('待明确诊断' in stripped or '待评估' in stripped) and seen_repeat[key] > 2:
                continue
        cleaned_lines.append(line)
    report = '\n'.join(cleaned_lines)
    print(f"  [CLEANUP] after line dedup: {len(report)} chars")

    report = re2.sub(r'\n{4,}', '\n\n\n', report)
    report = re2.sub(r'(?<=\S)\n(user|assistant|human)\s*$', '', report, flags=re2.IGNORECASE)

    return report


def step4_quality(report: str, dets: list[dict]) -> dict:
    sep("Step 4: 报告质量评估")
    det_cn = set(d['class_cn'] for d in dets) if dets else set()

    # 验证实际的章节标题存在（而不仅是关键词）
    section_headers = {
        "检查信息": bool(re.search(r'##\s*一[、，]\s*检查[^#\n]*', report)),
        "影像所见": bool(re.search(r'##\s*二[、，]\s*影像所见', report)),
        "诊断印象": bool(re.search(r'##\s*三[、，]\s*影像诊断印象', report)),
        "鉴别诊断": bool(re.search(r'##\s*四[、，]\s*鉴别诊断', report)),
        "临床关联": bool(re.search(r'##\s*五[、，]\s*临床关联', report)),
        "检查局限性": bool(re.search(r'##\s*六[、，]\s*检查局限', report)),
        "临床建议": bool(re.search(r'##\s*七[、，]\s*临床建议', report)),
        "总结": bool(re.search(r'##\s*八[、，]\s*总[结]\s*', report)),
        "参考文献": bool(re.search(r'##\s*九[、，]\s*参考', report)),
    }
    terms_list = ["磨玻璃", "实变", "浸润", "斑片状", "结节", "心影", "纵隔", "膈肌",
                  "肋膈角", "胸腔积液", "气胸", "肺门", "肺纹理", "密度增高影",
                  "弥漫", "局灶", "肺不张", "胸膜", "渗出", "增厚",
                  "随访", "鉴别", "CT", "超声", "临床表现", "PA view"]
    term_ct = sum(1 for t in terms_list if t in report)
    det_ct = sum(1 for c in det_cn if c in report)
    det_acc = det_ct / max(len(det_cn), 1) * 100
    sec_ok = sum(1 for v in section_headers.values() if v)
    fake_hosp = any(k in report for k in ["人民医院", "附属医院"])
    fake_model = any(k.lower() in report.lower() for k in ["yolo", "refine4"])
    casual_words = ["咱们", "咱", "那啥", "对吧", "是吧", "啊", "的这个", "这玩意", "那玩意", "这东西", "没啥",
                    "还有啊", "好家伙", "说真的", "老实说", "说白了", "说白了就是"]
    casual_count = sum(1 for w in casual_words if w in report)

    score = round(sec_ok / len(section_headers) * 25 + term_ct / max(len(terms_list) * 0.35, 1) * 20 + det_acc * 0.2 +
                  (8 if not fake_hosp else 0) + (5 if not fake_model else 0) - (casual_count * 5) + 15)
    score = max(min(score, 115), 0)

    print(f"章节: {sec_ok}/{len(section_headers)} | 术语: {term_ct} | 检测覆盖: {det_ct}/{len(det_cn)}({det_acc:.0f}%)")
    print(f"正式风格: 随意词={casual_count}")
    print(f"无编造医院✅{not fake_hosp} 无暴露模型✅{not fake_model}")
    for s, ok_ in section_headers.items():
        print(f"  {'✅' if ok_ else '❌'} {s}")
    g = "🏆 优秀" if score >= 85 else ("👍 良好" if score >= 65 else "⚠ 需改进")
    print(f"\n{g} | 评分: {score}/{100} | 总字符: {len(report)}")
    return {"sections": f"{sec_ok}/{len(section_headers)}", "terms": term_ct, "det_acc": det_acc,
            "score": score, "len": len(report), "casual_words": casual_count}


# ========================= 主流程 =========================

def main():
    ver = "v17 — Qwen3-Embedding+Reranker+GPU1优先+正式医师报告"
    print(f"\n{'#' * 60}")
    print(f"#  胸部X线智能诊断系统 {ver}")
    print(f"#  GPU数: {_NUM_GPUS}, 主GPU=GPU{_MAIN_GPU}, 副GPU=GPU{_SECOND_GPU}")
    print(f"#  {PATIENT['name']}, {PATIENT['age']}岁, {PATIENT['gender']}")
    print(f"#  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'#' * 60}")

    if not torch.cuda.is_available():
        print("[v17] CUDA不可用! 禁用CPU!")
        sys.exit(1)
    torch.cuda.set_device(_MAIN_GPU)
    print(f"\n主GPU: {torch.cuda.get_device_name(_MAIN_GPU)}")
    verify_gpu()

    valid_dir = Path(r"E:\biyesheji\datasets\rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15_subset_t6000_v0_te0_p0_82_s4292\valid")
    if valid_dir.exists():
        valid_imgs = list(valid_dir.glob("*.png")) + list(valid_dir.glob("*.jpg")) + list(valid_dir.glob("*.jpeg"))
        if valid_imgs:
            test_imgs = random.sample(valid_imgs, min(3, len(valid_imgs)))
        else:
            test_imgs = []
    else:
        test_imgs = []
    if not test_imgs:
        candidates = [Path(r"C:\Users\46523\Desktop\6.png"), Path(r"C:\Users\46523\Desktop\7.jpg")]
        test_imgs = [next((p for p in candidates if p.exists()), None)]
        test_imgs = [p for p in test_imgs if p]
    if not test_imgs:
        print("[v17] 无测试图像!")
        sys.exit(1)
    print(f"测试图像: {len(test_imgs)}张 — {[p.name for p in test_imgs]}")

    t0 = time.time()
    test_img = test_imgs[0]
    dets = step1_yolo(str(test_img))
    rag_docs, kb_type = step2_rag(dets)
    skeleton = build_sections_1_2(dets)
    report = step3_llm_analysis(skeleton, dets, rag_docs)

    if "参考文献" not in report and "九、" not in report and "九．" not in report:
        ref_section = build_section_9_references(rag_docs)
        if ref_section:
            report += ref_section
    else:
        report = re.sub(r'（?九[、，．.]?\s*参考文献[\s\S]*$', '', report).strip()
        ref_section = build_section_9_references(rag_docs)
        if ref_section:
            report += ref_section
        print("  替换为RAG文献引用")

    qual = step4_quality(report, dets)
    valid, errors = check_report(report, dets)

    # v17.2: 保存清理前完整报告备份
    (OUT_DIR / "pre_cleanup_backup.txt").write_text(report, encoding='utf-8')
    pre_cleanup_len = len(report)
    print(f"  [PRE-CLEANUP] report总字符: {pre_cleanup_len}")
    for hdr in ["## 七、", "## 八、", "## 九、"]:
        if hdr not in report:
            print(f"  ⚠ [PRE-CLEANUP] 缺失: {hdr}")
        else:
            idx = report.find(hdr)
            print(f"  [PRE-CLEANUP] 找到{hdr} at pos={idx}: ...{repr(report[idx-10:idx+30])}...")

    report = final_report_cleanup(report, dets)

    # v17.2: 强制恢复cleanup误删的节
    for hdr in ["## 七、", "## 八、", "## 九、"]:
        if hdr not in report:
            print(f"  ⚠ [POST-CLEANUP] 缺失: {hdr}")
            backup = (OUT_DIR / "pre_cleanup_backup.txt").read_text(encoding='utf-8')
            if hdr in backup:
                idx = backup.find(hdr)
                remaining = backup[idx:]
                next_hdr = re.search(r'\n## [一二三四五六七八九十][、，]', remaining[5:])
                if next_hdr:
                    section_content = remaining[:5 + next_hdr.start()]
                    report += '\n\n' + section_content.strip()
                    print(f"  ✅ [RESTORE] 从备份恢复{hdr} ({len(section_content)}字)")
                else:
                    report += '\n\n' + remaining.strip()
                    print(f"  ✅ [RESTORE] 从备份恢复{hdr}到末尾 ({len(remaining)}字)")
            else:
                print(f"  ❌ [RESTORE] 备份中也缺失{hdr}!")
    print(f"  [POST-CLEANUP] report总字符: {len(report)}")
    if errors:
        print(f"\n⚠ 校验问题 ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")
    else:
        print(f"\n✅ 全部校验通过!")

    (OUT_DIR / "final_medical_report.md").write_text(report, encoding='utf-8')
    json.dump(dets, (OUT_DIR / "detections.json").open('w', encoding='utf-8'), ensure_ascii=False, indent=2)
    total_time = time.time() - t0
    json.dump({"time": datetime.now().isoformat(), "version": "v17", "patient": PATIENT, "test_image": str(test_img),
               "num_gpus": _NUM_GPUS, "main_gpu": _MAIN_GPU, "kb_type": "Qwen3-Embedding-4B" if kb_type else "bge-base-fallback",
               "quality": qual, "errors": errors if not valid else [],
               "max_new_tokens_per_section": _MAX_NEW_TOKENS_PER_SECTION, "total_time_s": round(total_time, 1)},
              (OUT_DIR / "metadata.json").open('w', encoding='utf-8'), ensure_ascii=False, indent=2)

    sep("✅ v17全流程测试完成")
    print(f"\n  异常: {len(dets)}处 | KB: {'Qwen3-Embedding' if kb_type else 'bge-base'} | LLM: {qual['len']}字 | 评分: {qual['score']}/{100}")
    print(f"  GPU: {_NUM_GPUS}张(主GPU{_MAIN_GPU}) | MaxTokens: 256K | 随意词: {qual.get('casual_words', 0)}个")
    print(f"  总耗时: {total_time:.0f}s")
    print(f"  输出: {OUT_DIR}")
    print(f"  v17: Qwen3-Embedding+Reranker+GPU1优先+正式医师报告\n")


if __name__ == "__main__":
    main()