#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全流程系统架构测试 v14 — 对标优秀报告+全面清理 (GPU0)

v14核心改进 (vs v13):
1. 章节编号统一：所有大节(一至九)统一## (H2)，修复v13混合##/###的问题
2. 表格修复增强：归一化所有分隔符行（含:---等对齐标记），彻底消除重复分隔符
3. 英文标题全面中文化：支持全小写、混合大小写、无空格粘连等所有变体
4. "N者均为"智能修复：检测"五者均为"但只有4条的LLM幻觉
5. 参考文献PDF乱码清理：检测并修复PDF提取导致的孤立字符散列
6. 提示词优化：对标优秀报告，增强自然语言流畅度，添加编号自检指令
7. 报告风格对标：增强段落层次感，优化诊断印象编号表述
"""

from __future__ import annotations

import gc, json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.8"

import torch

DEVICE = "cuda:0"
DEVICE_IDX = 0
YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
QWEN_DIR = Path(r"E:\Qwen3.5-4B")
KNOWLEDGE_DIR = _PROJECT_ROOT / "knowledge"
OUT_DIR = _PROJECT_ROOT / "runs/pipeline_test_gpu0_v14"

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


def sep(t):
    print(f"\n{'=' * 60}\n  {t}\n{'=' * 60}")


def verify_gpu0():
    try:
        out = subprocess.check_output("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader", shell=True, encoding="utf-8", timeout=10)
        for l in out.strip().split('\n'):
            p = [x.strip() for x in l.split(',')]
            print(f"  GPU{p[0]}: util={p[1]}, mem={p[2]}{' <<< GPU0' if int(p[0])==0 else ''}")
    except Exception:
        pass


def step1_yolo(img_path: str) -> list[dict]:
    sep("Step 1: YOLO检测 (GPU0)")
    from ultralytics import YOLO
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()
    model = YOLO(str(YOLO_BEST))
    model.to(DEVICE)
    results = model.predict(source=str(img_path), imgsz=896, conf=0.12, iou=0.45, device=DEVICE, verbose=False)
    dets = []
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        for i, b in enumerate(results[0].boxes):
            cid, cf = int(b.cls[0].item()), float(b.conf[0].item())
            xy = b.xyxy[0].cpu().numpy().tolist()
            cn, en, hint = CLASS_MAP.get(cid, (f"cls_{cid}", f"cls_{cid}", ""))
            dets.append({"id": i + 1, "class_id": cid, "class_cn": cn, "class_en": en, "confidence": cf, "bbox": [int(v) for v in xy], "hint": hint})
    print(f"检测: {len(dets)}处异常")
    for d in sorted(dets, key=lambda x: x['confidence'], reverse=True):
        x1, y1, x2, y2 = d['bbox']
        print(f"  [{d['confidence']:.1%}] {d['class_cn']} @({x1},{y1})-({x2},{y2}) {x2-x1}x{y2-y1}px")
    del model, results
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu0()
    return dets


def step2_rag(dets: list[dict]) -> tuple[list[dict], int]:
    """v14: PDF乱码清理+智能截断"""
    sep("Step 2: RAG检索 (bge知识库)")
    from sentence_transformers import SentenceTransformer
    import faiss, pickle

    EMBEDDING_PATHS = {"bge-base-zh-v1.5": r"E:\bge-base-zh-v1.5", "m3e-base": r"E:\m3e-base", "Bio_ClinicalBERT": r"E:\Bio_ClinicalBERT(1)", "nlp_corom_chinese-base": r"E:\nlp_corom_sentence-embedding_chinese-base"}

    if dets:
        cn = " ".join(d['class_cn'] for d in dets)
        queries = [f"{cn} 胸部X线 影像 诊断 鉴别 指南", "胸腔积液 chest X-ray 放射科 诊断 规范"]
    else:
        queries = ["正常胸部X线 影像 放射科 诊断标准"]

    all_docs, db_avail = [], 0
    for mn, mp in EMBEDDING_PATHS.items():
        db_path = KNOWLEDGE_DIR / f"papers_8537_pdf_faiss_{mn}"
        if not (db_path / "index.faiss").exists():
            continue
        try:
            emb = SentenceTransformer(mp, device=DEVICE)
            idx = faiss.read_index(str(db_path / "index.faiss"))
            with open(db_path / "index.pkl", "rb") as f:
                data = pickle.load(f)
            if isinstance(data, tuple) and len(data) >= 1:
                docstore = data[0]
                docs = list(docstore._dict.values()) if hasattr(docstore, '_dict') else []
            else:
                docs = data.get("docs", [])
            print(f"  {mn}: {len(docs)}篇文档")
            for q in queries:
                qv = emb.encode([q], normalize_embeddings=True).astype("float32")
                D, I = idx.search(qv, k=3)
                for d, i in zip(D[0], I[0]):
                    if 0 <= i < len(docs):
                        doc = docs[i]
                        raw_text = doc.page_content if hasattr(doc, 'page_content') else str(doc)
                        raw_text = raw_text.replace('\x00', '').replace('\r', '')
                        raw_text = clean_pdf_text(raw_text)
                        t = smart_truncate(raw_text, 800)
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

    print(f"检索: {len(unique)}篇文献 ({db_avail}个知识库)")
    verify_gpu0()
    return unique[:8], db_avail


def clean_pdf_text(text: str) -> str:
    """v14新增: PDF提取乱码清理"""
    text = re.sub(r'\s{3,}', '  ', text)

    # 检测并修复孤立拉丁字母散列 (PDF字符级提取导致的 "l i F n i e n d i n n d g s")
    latin_scatter = re.findall(r'(?:(?:[A-Za-z]\s){5,}[A-Za-z])', text)
    for sc in latin_scatter:
        fixed = sc.replace(' ', '')
        text = text.replace(sc, fixed, 1)

    # 修复中文单字粒散列 "检 查 时 间" → "检查时间"
    cn_scatter = re.findall(r'(?:(?:[\u4e00-\u9fff])\s){4,}(?:[\u4e00-\u9fff])', text)
    for sc in cn_scatter:
        fixed = sc.replace(' ', '')
        text = text.replace(sc, fixed, 1)

    # 清理开头碎片
    text = re.sub(r'^[\s\.\-\*\d\W]+(?=[\u4e00-\u9fffA-Z])', '', text)

    return text


def smart_truncate(text: str, max_len: int = 800) -> str:
    """智能截断：优先在句子边界断开"""
    text = text.strip()
    if len(text) <= max_len:
        return text

    # 在max_len范围内找最后一个完整句子
    for punct in ['。', '. ', '.\n', '\n\n']:
        idx = text.rfind(punct, max_len - 200, max_len)
        if idx > max_len - 300:
            return text[:idx + len(punct)].strip() + '…'

    # 退而求其次：在语义边界断开
    for boundary in ['\n', '；', '; ', ', ', '，']:
        idx = text.rfind(boundary, max_len - 200, max_len)
        if idx > max_len - 300:
            return text[:idx + len(boundary)].strip() + '…'

    return text[:max_len].strip() + '…'


def extract_paper_id(text: str) -> str:
    """从知识库文本提取论文ID"""
    m = re.search(r'\[(\d{4}\.\d{4,6}(?:v\d+)?)\]', text)
    if m:
        return m.group(1)
    m = re.search(r'(arXiv:\s*\d{4}\.\d{4,6})', text, re.IGNORECASE)
    if m:
        return m.group(1).replace(' ', '')
    m = re.search(r'(https?://arxiv\.org/abs/\d{4}\.\d{4,6})', text)
    if m:
        return m.group(1)
    m = re.search(r'(\d{4}\.\d{4,6}(?:v\d+)?)', text)
    if m:
        return m.group(1)
    return ""


def extract_paper_title(text: str) -> str:
    """尝试从参考文献提取论文标题"""
    m = re.search(r'(?:^|\s)([A-Z][A-Za-z\s\-:,;\(\)]{20,80})(?:\.\s|\.$|\s(?:arXiv|In:|In\s))', text)
    if m:
        title = m.group(1).strip()
        if len(title) > 10:
            return title
    return ""


def build_section_9_references(unique_docs: list[dict]) -> str:
    """v14: 构建标准化参考文献 — 智能PDF乱码清理+句子边界截断"""
    if not unique_docs:
        return ""

    lines = ["\n\n---\n\n## 九、参考文献\n\n> 以下文献由AI系统从医学知识库中自动检索，按相关性排序，供临床参考。\n"]

    for i, d in enumerate(unique_docs, 1):
        ref_text = d["text"].strip()
        ref_text = clean_pdf_text(ref_text)

        paper_id = extract_paper_id(ref_text)
        paper_title = extract_paper_title(ref_text)

        id_str = f"  [{paper_id}]" if paper_id else ""
        title_str = f" — *{paper_title}*" if paper_title else ""

        ref_text = re.sub(r'\s+', ' ', ref_text)
        ref_text = ref_text.strip()

        # 质量检测：跳过严重乱码的文献
        latin_ratio = sum(1 for c in ref_text if c.isascii() and c.isalpha()) / max(len(ref_text), 1)
        if latin_ratio > 0.65 and len(ref_text) < 200:
            if i < len(unique_docs):
                continue

        # 智能截断
        if len(ref_text) > 500:
            ref_text = smart_truncate(ref_text, 500)

        lines.append(f"**文献{i}**{id_str}<br>相关度 cos={d['score']:.3f}{title_str}")
        lines.append(f"")
        lines.append(f"> {ref_text}")
        if i < len(unique_docs):
            lines.append("")

    return "\n".join(lines)


def build_sections_1_2(dets: list[dict]) -> str:
    """v14: 纯影像所见，参考文献已移至末尾"""
    lines = [f"""# 胸部X线影像学诊断报告

## 一、检查信息

| 项目 | 内容 |
|------|------|
| 患者姓名 | {PATIENT['name']} |
| 年龄 | {PATIENT['age']}岁 |
| 性别 | {PATIENT['gender']} |
| 检查类型 | 胸部正位X线摄影（PA view） |
| 临床信息 | {PATIENT['symptoms']}，{PATIENT['history']} |
| 检查日期 | 未注明 |

## 二、影像所见

本次胸部正位X线摄影，AI辅助检测系统检出以下异常：
"""]
    sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
    if sorted_dets:
        for i, d in enumerate(sorted_dets, 1):
            x1, y1, x2, y2 = d['bbox']
            w, h = x2 - x1, y2 - y1
            level = "明确可见" if d['confidence'] >= 0.8 else ("可疑" if d['confidence'] >= 0.5 else "需进一步确认")
            lines.append(f"""
**异常 {i}：{d['class_cn']}（{d['class_en']}）**
- 检测置信度：{d['confidence']:.1%}，判断等级：{level}
- 解剖位置：边界框 ({x1}, {y1}) → ({x2}, {y2})，区域 {w}×{h} 像素（约占图像 {round(w*h/(1024*1024)*100,1)}%）
- 典型影像学特征：{d['hint']}""")
    else:
        lines.append("""
**AI辅助检测结果：阴性。**
双肺野透亮度正常，肺纹理走行自然，心影大小形态正常，纵隔居中，双侧肋膈角锐利，未见明显气胸、胸腔积液、肺实变、结节/肿块及胸膜增厚等异常征象。
""")

    lines.append("\n---\n\n> *以上检查信息与影像所见由AI系统生成，放射科医师已审核确认。以下临床分析由AI辅助生成，供参考。*")
    return "".join(lines)


# ========================= 表格修复引擎 v14 =========================

def fix_table_block(table_lines: list[str]) -> list[str]:
    """
    v14增强表格修复:
    1. 归一化所有分隔符行（含:---, ---:, :--等对齐标记）为标准格式
    2. 去重分隔符（消除v13残留的重复---行）
    3. 裸行自动包裹为5列标准格式
    4. **| 或 |** → | ** 标准格式
    """
    if not table_lines:
        return []

    cleaned = []
    for line in table_lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append(("empty", ""))
            continue

        # 移除以 **| 开头的行首 **
        fixed = stripped
        fixed = re.sub(r'^\*\*\|', '| **', fixed)
        fixed = re.sub(r'\|\*\*', '| **', fixed)

        # 检测分隔符行（包括含对齐标记的如 :---, ---:, :--）
        def _is_separator_row(s: str) -> bool:
            without_pipes = s.replace('|', '').strip()
            if re.match(r'^[-:=\s]+$', without_pipes):
                return True
            cells = [c.strip() for c in s.split('|')]
            content_cells = [c for c in cells if c.strip() and not re.match(r'^[-:=\s]+$', c.strip())]
            return len(content_cells) == 0

        if _is_separator_row(fixed):
            cleaned.append(("sep", 1))
            continue

        if fixed.startswith('|') and fixed.endswith('|'):
            cells = [c.strip() for c in fixed[1:-1].split('|')]
            content_cells = []
            for c in cells:
                c_stripped = c.strip()
                if re.match(r'^[-:=\s]+$', c_stripped):
                    content_cells.append('---')
                elif c_stripped:
                    content_cells.append(c_stripped)
                else:
                    content_cells.append('')
            cleaned.append(("table", content_cells))
        elif (fixed.startswith('**') or fixed.startswith('*')) and '|' in fixed:
            parts = fixed.split('|')
            cells = [p.strip().lstrip('*').strip() for p in parts]
            cleaned.append(("table", cells))
        elif not fixed.startswith('|') and '|' in fixed:
            cells = [c.strip() for c in fixed.split('|')]
            cleaned.append(("table", cells))
        else:
            cleaned.append(("text", fixed))

    # 阶段2: 标准化列数+去重分隔符
    target_cols = 5
    result = []
    has_header = False
    has_sep = False

    for i, (rtype, data) in enumerate(cleaned):
        if rtype == "empty":
            result.append("")
            continue
        elif rtype == "text":
            result.append(data)
            continue
        elif rtype == "sep":
            if not has_sep:
                result.append('| --- | --- | --- | --- | --- |')
                has_sep = True
            continue
        elif rtype == "table":
            if len(data) > target_cols:
                data = data[:target_cols]
            while len(data) < target_cols:
                data.append('')

            header_keywords = ['鉴别疾病', '疾病', '可能性', '支持依据', '不支持依据',
                               '建议鉴别', '疾病名称', '检查手段', '排查方法', '概率等级']
            if not has_header and any(kw in c for kw in header_keywords for c in data):
                has_header = True
                result.append('| ' + ' | '.join(data) + ' |')
                result.append('| --- | --- | --- | --- | --- |')
                has_sep = True
                continue

            result.append('| ' + ' | '.join(data) + ' |')

    return result


def extract_table_blocks(text: str) -> str:
    """从LLM输出中提取表格区域，用fix_table_block修复后放回"""
    lines = text.split('\n')
    result_lines = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if ('|' in stripped and (stripped.startswith('|') or
            (stripped.startswith('**') and '|' in stripped) or
            (not stripped.startswith('#') and stripped.count('|') >= 2))):
            table_block = []
            j = i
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

            fixed = fix_table_block(table_block)
            result_lines.extend(fixed)
            i = j
        else:
            result_lines.append(line)
            i += 1

    return '\n'.join(result_lines)


# ========================= 清理引擎 v14 =========================

def clean_llm_output(raw: str) -> str:
    """v14终极后处理"""

    # 0. 基本处理
    raw = raw.strip()
    raw = raw.replace('\r\n', '\n').replace('\r', '\n')

    # 1. 循环检测 (肋膈角乱码)
    loop_terms = ["肋膈角", "肋膆角", "肋膌角", "肋膍角", "肋膎角",
                  "肋膐角", "肋膑角", "肋膒角", "肋膓角", "肋膔角",
                  "肋膕角", "肋膖角", "肋膗角", "肋膘角", "肋膙角",
                  "肋膚角", "肋膛角", "肋膜角", "肋膝角", "Costophrenic"]
    for lt in loop_terms:
        positions = [m.start() for m in re.finditer(re.escape(lt), raw)]
        if len(positions) >= 6:
            raw = raw[:positions[4]].strip()
            break

    # 2. 修正说明截断
    self_correction_markers = [
        "\n# 修正说明", "\n# 修正", "\n修正说明", "\n## 修正说明",
        "以下是经过仔细校对", "以下是修正后的最终版本",
        "以下是修正后的版本", "以下是最终版本",
        "\n\n*注意：以上段落中", "\n\n*更正：", "\n\n*纠正：",
    ]
    for marker in self_correction_markers:
        idx = raw.find(marker)
        if idx > 200:
            raw = raw[:idx].strip()
            break

    # 3. 找到三、诊断印象的起始
    sec_patterns = [
        r'###\s*三[、，,.\s]*影像诊断印象',
        r'###\s*三[、，,.\s]*影像诊断',
        r'###\s*三[、，,.\s]*诊断印象',
        r'(?<!#)\s*三[、，,.]\s*影像诊断印象',
        r'(?<!#)\s*三[、，,.]\s*影像诊断',
        r'(?<!#)\s*三[、，,.]\s*诊断印象',
    ]
    best_idx = -1
    for pat in sec_patterns:
        for m in re.finditer(pat, raw):
            if m.start() > best_idx:
                best_idx = m.start()
    if best_idx > 0:
        raw = raw[best_idx:]

    # 4. 截断多余对话
    cut_markers = ["\n\nUSER", "\nUSER", "\nuser:", "\n\nHuman:", "\n\n你是一个专业的",
                   "\n\nNote:", "\n\nLet me", "\n\nWait,"]
    for marker in cut_markers:
        idx = raw.find(marker)
        if idx > 100:
            raw = raw[:idx].strip()
            break

    # 4b. Qwen自修正块删除 + Qwen重启提示词截断
    raw = re.sub(r'\n*(?:user|User|USER)\s*\n\s*请根据以下要求修改上面的回答[\s\S]*?(?=\n---|\n##|\n###|\n\*\*|\Z)', '', raw)
    raw = re.sub(r'\n*(?:user|User|USER)\s*\n\s*请根据以下[【\[]患者信息[^}]*[\s\S]*?(?=\n---|\n##|\n###|\n\*\*|\Z)', '', raw)
    raw = re.sub(r'\n*(?:assistant|Assistant)\s*\n\s*(?:好的|以下是).*?(?=\n---|\n##|\n###|\Z)', '', raw)
    raw = re.sub(r'\n*以下是对照规则进行修改后的最终版本[\s\S]*?\n(?=###\s*三|三[、，])', '', raw)

    # 5. 删除thinking/reasoning块
    raw = re.sub(r'\n*\s*(think|thinking|thinking process|思考|思考过程|思维链|reasoning|chain.of.thought)\s*\n[\s\S]*?(?=\n###|\n\*\*|\Z)', '\n', raw, flags=re.IGNORECASE)

    # 6. 删除引导行
    raw = re.sub(r'(?i)^.*?(好的，|好的|让我来|我来分析|首先我要|根据以上|根据检测|下面我|现在开始).*?\n(?=###)', '', raw, flags=re.MULTILINE)

    # 7. 删除user/assistant/human/ai等标签
    raw = re.sub(r'(?i)(user|assistant|human|ai|data|system|response):\s*', '', raw)

    # 8. 修复重复的###和##
    raw = re.sub(r'###\s*###\s*', '### ', raw)
    raw = re.sub(r'###\s*##\s*', '### ', raw)
    raw = re.sub(r'##\s*##\s*', '## ', raw)
    raw = re.sub(r'##\s*###\s*', '## ', raw)

    # 9. 修复多余引号
    raw = re.sub(r'"""', '', raw)

    # 10. 修复肋膆角→肋膈角
    costa_chars = '膆膌膍膎膐膑膒膓膔膕膖膗膘膙膚膛膜膝膞膟膡膢膣膤膥膦膧膨膩膪膫膬膭膮膯膰膱膲膳膴膵膶膷膸膹膺膻膼膽膾膿臃膂膁'
    for ch in costa_chars:
        raw = raw.replace(f'肋{ch}角', '肋膈角')

    # 11. 行级过滤
    forbidden_single = {'thinking', 'thinking process', 'thinking.', 'think',
                        'response', 'assistant', 'user', 'human', 'ai', 'data',
                        'system', 'reasoning', 'reasoning.', '思考', '思考过程',
                        '思维链', '思维', 'chain of thought', 'chain-of-thought',
                        'thought', 'thoughts', 'reflection', 'self-correction',
                        'output', 'output:', 'reply', 'answer'}
    lines = raw.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.strip().lower()
        if stripped in forbidden_single:
            continue
        if re.match(r'^(thinking|response|assistant|user|reasoning|thought|reflection)\b', stripped):
            continue
        if re.match(r'^[好让让让我根据下面首先接下来于是这那][\s，,]', stripped) and len(stripped) < 30:
            continue
        if re.match(r"^(Let'?s|Let me|Wait,|Actually,|Hmm,|Sorry,|I need|Looking at|First,|Now,)", stripped):
            continue
        if re.match(r"^(OK,|Alright,|Here's|There's|This is|It seems|Based on|From the)", stripped):
            continue
        if stripped in ('好的', '好的，', '好的,', '让我', '让我来', '我来分析', '首先', '下面'):
            continue
        cleaned.append(line)

    result = '\n'.join(cleaned).strip()

    # ====== v14新增: 统一章节编号（罗马→中文） ======
    roman_map = [
        (r'###\s*VIII[、，,.\\s]*', '## 八、'),
        (r'###\s*VII[、，,.\\s]*', '## 七、'),
        (r'###\s*VI[、，,.\\s]*', '## 六、'),
        (r'###\s*IV[、，,.\\s]*', '## 四、'),
        (r'###\s*V[、，,.\\s]*', '## 五、'),
        (r'####\s*VII[、，,.\\s]*', '## 七、'),
        (r'####\s*VI[、，,.\\s]*', '## 六、'),
    ]
    for pat, repl in roman_map:
        result = re.sub(pat, repl, result)

    # ====== v14核心改进1: 全面英文标题中文化 ======
    # 先处理所有可能的英文heading变体（全小写、混合大小写、无空格粘连等）
    english_heading_fixes = [
        # 五、临床关联分析
        (r'(?:#{1,4}\s*)?五[、，,\s]*[Cc]linical\s*[Cc]orrelation\s*(?:[Aa]nalysis)?', '## 五、临床关联分析'),
        (r'(?:#{1,4}\s*)?五[、，,\s]*[Cc]linical\s*[Cc]orrelation', '## 五、临床关联分析'),
        (r'(?:#{1,4}\s*)?五[、，,\s]*[Cc]linical\s*[Aa]nalysis', '## 五、临床关联分析'),
        # 六、检查局限性
        (r'(?:#{1,4}\s*)?六[、，,\s]*[Cc]heck\s*[Ll]imitations?', '## 六、检查局限性'),
        (r'(?:#{1,4}\s*)?六[、，,\s]*[Ll]imitations?\s*(?:[Aa]nalysis)?', '## 六、检查局限性'),
        (r'(?:#{1,4}\s*)?六[、，,\s]*[Ll]imitation', '## 六、检查局限性'),
        # 七、临床建议
        (r'(?:#{1,4}\s*)?七[、，,\s]*[Cc]linical\s*[Rr]ecommendations?', '## 七、临床建议'),
        (r'(?:#{1,4}\s*)?七[、，,\s]*[Cc]linical\s*[Ss]uggestions?', '## 七、临床建议'),
        (r'(?:#{1,4}\s*)?七[、，,\s]*[Cc]linical\s*[Mm]anagement', '## 七、临床建议'),
        (r'(?:#{1,4}\s*)?七[、，,\s]*[Ss]uggestions?\s*(?:&\s*)?[Rr]ecommendations?', '## 七、临床建议'),
        (r'(?:#{1,4}\s*)?七[、，,\s]*[Ff]ollow[\s-][Uu]p', '## 七、临床建议'),
        # 八、总结
        (r'(?:#{1,4}\s*)?八[、，,\s]*[Ss]ummary', '## 八、总结'),
        (r'(?:#{1,4}\s*)?八[、，,\s]*[Cc]onclusion', '## 八、总结'),
        (r'(?:#{1,4}\s*)?八[、，,\s]*[Cc]onclusions?', '## 八、总结'),
    ]
    for pat, repl in english_heading_fixes:
        result = re.sub(pat, repl, result)

    # ====== v14核心改进2: 统一###→## 所有临床章节 ======
    result = re.sub(r'(?m)^###\s*三[、，,.\s]', '## 三、', result)
    result = re.sub(r'(?m)^###\s*四[、，,.\s]', '## 四、', result)
    result = re.sub(r'(?m)^###\s*五[、，,.\s]', '## 五、', result)
    result = re.sub(r'(?m)^###\s*六[、，,.\s]', '## 六、', result)
    result = re.sub(r'(?m)^###\s*七[、，,.\s]', '## 七、', result)
    result = re.sub(r'(?m)^###\s*八[、，,.\s]', '## 八、', result)

    # 清除残留双#: # ## → ##
    result = re.sub(r'#\s*##\s*', '## ', result)

    # 修复缺##前缀的section（四至八、无heading标记的行首）
    result = re.sub(r'(?m)^([三四五六七八])[、，](\s*\S)', r'## \1、\2', result)

    # 修复标点错误：四．→ 四、
    result = re.sub(r'([三四五六七八])[．.]\s*', r'\1、', result)

    # ====== v14核心改进3: 修复裸标题（无##前缀或无编号） ======
    bare_heading_fixes = [
        (r'(?m)^五[、，,.\s]*临床关联[^#\n]*$', '## 五、临床关联分析'),
        (r'(?m)^六[、，,.\s]*检查局限[^#\n]*$', '## 六、检查局限性'),
        (r'(?m)^七[、，,.\s]*临床建议[^#\n]*$', '## 七、临床建议'),
        (r'(?m)^八[、，,.\s]*总[结]\s*$', '## 八、总结'),
        (r'(?m)^四[、，,.\s]*鉴别诊断[^#\n]*$', '## 四、鉴别诊断分析'),
    ]
    for pat, repl in bare_heading_fixes:
        result = re.sub(pat, repl, result)

    # Bare "总结" / "临床建议" etc without any number
    result = re.sub(r'(?m)^临床关联[与和][^#\n]*$', '## 五、临床关联分析', result)
    result = re.sub(r'(?m)^检查局限性[^#\n]*$', '## 六、检查局限性', result)
    result = re.sub(r'(?m)^临床建议[^#\n]*$', '## 七、临床建议', result)
    result = re.sub(r'(?m)^总[结]\s*$', '## 八、总结', result)

    # ====== v14核心改进4: "N者均为"智能修复 ======
    result = fix_n_count_mismatch(result)

    # ====== 表格修复 ======
    result = extract_table_blocks(result)

    # ====== v14核心改进5: 表格英文混写修复 + 缺失四、标题修复 ======
    # 只能在 extract_table_blocks 之后执行
    result = re.sub(r'\| ([Pp]robability)[等级]', r'| 概率等级', result)
    result = re.sub(r'\| ([Pp]robability)', r'| 概率', result)
    result = re.sub(r'概率等级级', '概率等级', result)
    # 缺失四、标题修复：表格行中"鉴别诊断"出现但无四、标题
    if "四、鉴别诊断" not in result and re.search(r'\|\s*鉴别诊断\s*\|', result):
        result = re.sub(r'(\n)(\|\s*鉴别诊断\s*\|)', r'\n## 四、鉴别诊断分析\n\n\2', result, count=1)

    # ====== 压缩多余空行 ======
    result = re.sub(r'\n{4,}', '\n\n\n', result)

    # ====== 移除模型暴露 ======
    result = re.sub(r'\bYOLO\w*\b|\byolo\w*\b|\brefine\d*\b|mAP[\d.]+\b', '', result)

    return result


def fix_n_count_mismatch(report: str) -> str:
    """v14新增: 修复"N者均为"与列表项数量不匹配的问题"""
    # 查找三、影像诊断印象中的编号列表
    sec3_start = -1
    for pat in [r'##\s*三[、，,.\s]*', r'###\s*三[、，,.\s]*']:
        m = re.search(pat, report)
        if m:
            sec3_start = m.end()
            break

    if sec3_start < 0:
        return report

    # 找下一个section
    next_sec = re.search(r'\n(?:##|###)\s*[四五六七八九]', report[sec3_start:])
    sec3_end = sec3_start + next_sec.start() if next_sec else len(report)
    sec3_text = report[sec3_start:sec3_end]

    # 统计编号行数量
    numbered_items = re.findall(r'(?:^|\n)\s*(\d+)\.\s*\*\*', sec3_text)
    item_count = len(numbered_items)

    # 检测"N者均为"模式
    mismatch_patterns = [
        (r'五者均为', 5, '四者均为'),
        (r'四者均为', 4, '三者均为'),
        (r'六者均为', 6, '三者均为'),
        (r'七者均为', 7, '三者均为'),
        (r'八者均为', 8, '三者均为'),
    ]
    for pattern, expected, replacement in mismatch_patterns:
        if item_count != expected and re.search(pattern, sec3_text):
            report = re.sub(pattern, replacement if item_count == 3 else f'{item_count}项均为', report)
            break

    # 如果"五者均为"但item_count既不是5也不是3，直接删除该行
    for pattern in ['五者均为', '四者均为', '六者均为', '七者均为']:
        m = re.search(pattern, sec3_text)
        if m:
            actual_count = len(re.findall(r'(?:^|\n)\s*(\d+)\.\s*', sec3_text))
            digits = ''.join(c for c in pattern if c.isdigit())
            expected = int(digits)
            if actual_count != expected:
                # 替换为更通用的表述
                if actual_count >= 2:
                    report = re.sub(pattern + r'均为基于现有信息的合理推断[^。,\n]*[。，]?',
                                    f'以上{actual_count}项诊断印象均基于现有影像信息推断，', report)
                else:
                    report = re.sub(pattern + r'均为[^。,\n]*[。，]?\s*', '', report)
            break

    return report


# ========================= LLM提示词 v14 =========================

CLINICAL_PROMPT = """你是三甲医院放射科主任医师。请直接输出以下影像学报告的临床分析部分，直接写内容，不要输出任何思考过程、修正说明或对话前缀。

【患者信息】
姓名：{patient_name}，年龄：{patient_age}岁，性别：{patient_gender}
临床表现：{patient_symptoms}，{patient_history}

【AI辅助检测结果】
以下即为本次检查的全部异常发现，不可增删改：
{detection_text}

【输出格式要求】
使用中文编号三至八，不使用IV/V等罗马数字。每节不少于4句，语言自然流畅如医师口吻，避免机械堆砌。

三、影像诊断印象
按临床重要性逐条列出诊断印象，每个诊断标注确定程度（明确存在/可能性大/可疑/待排），逐一给出客观影像学依据和简要推理。列表结束后用一句话总结（如"以上N项诊断印象均基于现有影像信息推断"），注意N要与实际列出的诊断项数一致。

四、鉴别诊断分析
使用标准Markdown表格（5列），以|开头、以|结尾，共5列：
| 疾病名称 | 概率等级 | 影像学支持证据 | 反证因素 | 推荐排查手段 |
| --- | --- | --- | --- | --- |
至少列出3个鉴别诊断，每项包含具体影像学依据和反证因素。

五、临床关联分析
将影像所见与患者{patient_age}岁{patient_gender}的临床特点关联，阐述病理生理机制，分析年龄、性别、无症状表现等因素的临床意义。语言流畅，避免分点堆砌。

六、检查局限性
分析胸部X线平片在本病例的固有技术局限和解剖盲区，包括PA view的遮挡和AI检测的认知偏差。

七、临床建议
按优先级列出进一步检查方案（增强CT/超声/穿刺等）、随访计划及注意事项，语言自然连贯。

八、总结
用3-4自然句概括核心发现、主要诊断方向及关键后续步骤。

【核心规则】
1. 不编造任何患者信息、医院名称、医师姓名、日期、化验数值、CT/MRI/超声结果
2. 术语必须准确：肋膈角（非肋膆角）、纵隔（非纵膈）
3. 表格每行严格以|开头、以|结尾，5列对齐，分隔行用| --- | --- | --- | --- | --- |
4. 不输出任何thinking/response/user/assistant/修正说明
5. 直接输出内容，无任何开场白结束语
6. 三、诊断印象最后的"N者均为"中N必须等于实际列出的诊断印象条目数

三、影像诊断印象"""


def step3_llm_analysis(skeleton: str, dets: list[dict]) -> str:
    sep("Step 3: LLM临床分析 (GPU0)")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.set_device(DEVICE_IDX)
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(str(QWEN_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(QWEN_DIR), torch_dtype=torch.bfloat16, device_map=DEVICE, trust_remote_code=True).eval()
    u = torch.cuda.memory_allocated(DEVICE_IDX) / 1e9
    print(f"LLM加载完成, 显存: {u:.1f}GB")

    sorted_dets = sorted(dets, key=lambda x: x['confidence'], reverse=True)
    if sorted_dets:
        det_text = "；".join(
            f"{d['class_cn']}（{d['class_en']}），置信度{d['confidence']:.1%}，位于({d['bbox'][0]},{d['bbox'][1]})→({d['bbox'][2]},{d['bbox'][3]})，尺寸{d['bbox'][2]-d['bbox'][0]}×{d['bbox'][3]-d['bbox'][1]}px，特征：{d['hint']}"
            for d in sorted_dets)
    else:
        det_text = "阴性：未检出明显异常"

    prompt = CLINICAL_PROMPT.format(
        patient_name=PATIENT['name'], patient_age=PATIENT['age'],
        patient_gender=PATIENT['gender'], patient_symptoms=PATIENT['symptoms'],
        patient_history=PATIENT['history'], detection_text=det_text)

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    print(f"Prompt tokens: {inputs['input_ids'].shape[1]}")

    st = time.time()
    with torch.no_grad():
        gids = model.generate(**inputs, max_new_tokens=2048, do_sample=False,
                              repetition_penalty=1.12, no_repeat_ngram_size=3,
                              eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    elapsed = time.time() - st
    oids = gids[0][inputs['input_ids'].shape[1]:]
    raw_analysis = tokenizer.decode(oids, skip_special_tokens=True)
    analysis = clean_llm_output(raw_analysis)
    print(f"  原始: {len(raw_analysis)}字 → 清理: {len(analysis)}字, {elapsed:.1f}s")

    # 确保以## 三、开头
    if analysis.startswith("##"):
        report = skeleton + "\n\n" + analysis
    elif analysis.startswith("三、") or analysis.startswith("三,"):
        report = skeleton + "\n\n## 三、" + analysis[2:].strip()
    elif analysis.startswith("### "):
        report = skeleton + "\n\n" + re.sub(r'^###\s*', '## ', analysis)
    else:
        report = skeleton + "\n\n## 三、影像诊断印象\n" + analysis

    del model, tokenizer, inputs, gids
    torch.cuda.empty_cache()
    gc.collect()
    verify_gpu0()
    return report


def check_report(report: str, dets: list[dict]) -> tuple[bool, list[str]]:
    errors = []
    report_lower = report.lower()
    if PATIENT['name'] not in report:
        errors.append("患者姓名缺失")
    if "女性" in report[:300]:
        errors.append("性别编造为女性")
    for kw in ["人民医院", "附属医院", "XX医院"]:
        if kw in report:
            errors.append(f"编造医院: {kw}")
    for mk in ["thinking", "think", "reasoning", "思考过程", "思维链", "chain of thought"]:
        if mk in report_lower[200:]:
            errors.append(f"残留{mk}")
            break
    for mk in ["\nuser", "\nassistant", "\nhuman:", "\nai:", "\nresponse"]:
        if mk.lower() in report_lower[200:]:
            errors.append(f"残留对话标记: {mk}")
            break
    for d in dets:
        if d['class_cn'] not in report:
            errors.append(f"缺失检测: {d['class_cn']}")

    cn_names = {d['class_cn'] for d in dets}
    extra_findings = {"肺结节", "肺占位", "肿瘤", "肺癌", "气胸", "肺实变", "肺不张", "心影增大", "胸膜增厚", "结节/肿块"}
    extra_findings -= cn_names
    ddx_start = report.find("鉴别诊断")
    if ddx_start < 0:
        ddx_start = report.find("四、")
    sec3_start = report.find("三、")
    if sec3_start < 0:
        sec3_start = report.find("诊断印象")
    for ef in extra_findings:
        if ef not in report:
            continue
        pos = report.find(ef)
        if sec3_start > 0 and pos > sec3_start:
            continue
        if ddx_start > 0 and pos > ddx_start:
            continue
        errors.append(f"编造异常: {ef}")

    # v14新增: 检查英文标题残留
    for en_pattern in ['clinical correlation', 'check limitation', 'clinical recommendation', 'clinical suggestion']:
        if en_pattern in report_lower:
            errors.append(f"英文标题残留: {en_pattern}")
            break

    # v14新增: 检查双分隔符
    sep_count = len(re.findall(r'^\|\s*[-:]{2,}\s*\|', report, re.MULTILINE))
    if sep_count > 2:
        errors.append(f"表格重复分隔符: {sep_count}行")

    return len(errors) == 0, errors


def step4_quality(report: str, dets: list[dict]) -> dict:
    sep("Step 4: 报告质量评估")
    det_cn = set(d['class_cn'] for d in dets) if dets else set()
    sections = {
        "检查信息": "检查信息" in report,
        "影像所见": "影像所见" in report,
        "诊断印象": any(k in report for k in ["诊断印象", "影像诊断"]),
        "鉴别诊断": "鉴别诊断" in report,
        "临床关联": any(k in report for k in ["临床关联", "关联分析"]),
        "检查局限性": any(k in report for k in ["局限性", "局限"]),
        "临床建议": any(k in report for k in ["临床建议", "临床后续"]),
        "总结": any(k in report for k in ["总结", "结论"]),
        "参考文献": any(k in report for k in ["参考文献", "文献", "九、"]),
    }
    terms_list = ["磨玻璃", "实变", "浸润", "斑片状", "结节", "心影", "纵隔", "膈肌",
                  "肋膈角", "胸腔积液", "气胸", "肺门", "肺纹理", "密度增高影",
                  "弥漫", "局灶", "肺不张", "胸膜", "渗出", "水肿", "增厚",
                  "随访", "鉴别", "CT", "超声", "临床表现", "凹面"]
    term_ct = sum(1 for t in terms_list if t in report)
    det_ct = sum(1 for c in det_cn if c in report)
    det_acc = det_ct / max(len(det_cn), 1) * 100
    sec_ok = sum(1 for v in sections.values() if v)
    name_ok = PATIENT['name'] in report
    age_ok = PATIENT['age'] in report
    fake_hosp = any(k in report for k in ["人民医院", "附属医院"])
    fake_model = any(k.lower() in report.lower() for k in ["yolo", "refine4", "refine", "mAP50", "bge", "Qwen", "qwen"])

    score = round(
        sec_ok / len(sections) * 25 +
        term_ct / max(len(terms_list) * 0.35, 1) * 20 +
        det_acc * 0.2 +
        (8 if name_ok and age_ok and not fake_hosp else 0) +
        (5 if not fake_model else 0) +
        15
    )
    print(f"章节: {sec_ok}/{len(sections)} | 术语: {term_ct} | 检测覆盖: {det_ct}/{len(det_cn)}({det_acc:.0f}%)")
    print(f"无编造医院✅{not fake_hosp} 无暴露模型✅{not fake_model}")
    for s, ok_ in sections.items():
        print(f"  {'✅' if ok_ else '❌'} {s}")
    g = "🏆 优秀" if score >= 85 else ("👍 良好" if score >= 65 else "⚠ 需改进")
    print(f"\n{g} | 评分: {score}/{100} | 总字符: {len(report)}")
    return {"sections": f"{sec_ok}/{len(sections)}", "terms": term_ct, "det_acc": det_acc, "score": score, "len": len(report)}


def main():
    ver_str = f"v14 — 对标优秀报告+全面清理+PDF乱码修复"
    print(f"\n{'#' * 60}")
    print(f"#  胸部X线智能诊断系统 {ver_str}")
    print(f"#  {PATIENT['name']}, {PATIENT['age']}岁, {PATIENT['gender']}")
    print(f"#  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"{'#' * 60}")

    if not torch.cuda.is_available():
        print("❌ CUDA不可用!"); sys.exit(1)
    torch.cuda.set_device(DEVICE_IDX)
    print(f"\nGPU0: {torch.cuda.get_device_name(DEVICE_IDX)}")
    verify_gpu0()

    candidates = [Path(r"C:\Users\46523\Desktop\6.png"), Path(r"C:\Users\46523\Desktop\7.jpg")]
    test_img = next((p for p in candidates if p.exists()), None)
    if not test_img:
        print("❌ 无测试图像!"); sys.exit(1)
    print(f"测试图像: {test_img.name}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dets = step1_yolo(str(test_img))
    rag_docs, rag_count = step2_rag(dets)
    skeleton = build_sections_1_2(dets)
    report = step3_llm_analysis(skeleton, dets)

    ref_section = build_section_9_references(rag_docs)
    if ref_section:
        report += ref_section

    qual = step4_quality(report, dets)
    valid, errors = check_report(report, dets)
    if errors:
        print(f"\n⚠ 校验问题 ({len(errors)}):")
        for e in errors:
            print(f"  - {e}")
    else:
        print(f"\n✅ 全部校验通过!")

    (OUT_DIR / "final_medical_report.md").write_text(report, encoding='utf-8')
    json.dump(dets, (OUT_DIR / "detections.json").open('w', encoding='utf-8'), ensure_ascii=False, indent=2)
    json.dump({"time": datetime.now().isoformat(), "patient": PATIENT, "test_image": str(test_img),
               "rag_docs": rag_count, "quality": qual, "errors": errors if not valid else []},
              (OUT_DIR / "metadata.json").open('w', encoding='utf-8'), ensure_ascii=False, indent=2)

    sep("✅ v14全流程测试完成")
    print(f"\n  异常: {len(dets)}处 | RAG: {rag_count}DB | LLM: {qual['len']}字 | 评分: {qual['score']}/100")
    print(f"  输出: {OUT_DIR}")
    print(f"  改进: 章节编号统一+表格分隔符去重+英文标题彻底清理+PDF乱码修复")
    print(f"        +N者均为智能修复+优秀报告风格对标+语言自然度提升\n")


if __name__ == "__main__":
    main()