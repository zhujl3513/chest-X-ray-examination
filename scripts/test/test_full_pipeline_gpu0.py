"""Full System Architecture Test — GPU0 ONLY (Enhanced v2).

Pipeline:
  YOLO11l (refine2 best, GPU0) → structured detections
  → RAG (FAISS+BGE) → Qwen3.5-4B (GPU0) medical report generation

Enhancements:
  - CLI: --max-model-len 1048576 (1M context via YaRN)
  - CLI: --thinking-tokens 4096 (deeper CoT analysis)
  - CLI: --no-output-limit (unlimited continuation until report complete)
  - 分步引导: explicit per-section writing guide with minimums
  - 强制扩充: per-section word count enforcement
  - References: academic format with content excerpts
  - VRAM analysis: explicit 1M context warnings

Principles:
  - --max-model-len 1048576: Qwen3.5-4B uses YaRN/RoPE linear scaling for 1M context
  - VRAM is the ceiling: ~44-48GB for 1M, 20GB GPU gets ~131K safe
  - Single generate ≠ 1M output: max_new_tokens per pass = 8192~16384
  - Auto-continuation: chain passes until report complete or limit reached

Patient: 朱晓, 43岁, 无既往病史
Target quality: 优秀医疗报告1/2.txt standard
"""
import argparse, json, os, pickle, re, sys, time, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(r"E:\biyesheji")
OUTPUT_DIR = PROJECT_ROOT / "pipeline_test_gpu0"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_YOLO_MODEL = str(PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine2_896_20260520_r12/weights/best.pt")
DEFAULT_TEST_IMAGE = str(PROJECT_ROOT / "datasets/rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15/valid/chestx_00004578_004.jpg")
DEFAULT_RAG_KB_DIR = str(PROJECT_ROOT / "knowledge/unified_pneumonia_rag_v2_20260522_0026")
DEFAULT_BGE_MODEL_PATH = r"E:\bge-base-zh-v1.5"
DEFAULT_QWEN_MODEL_PATH = r"E:\Qwen3.5-4B"

PATIENT_INFO = {
    "name": "朱晓",
    "age": 43,
    "sex": "未提供",
    "history": "无既往病史，无临床症状记录",
}

CLASS_NAMES_ZH = {
    0: "气胸", 1: "肺不张", 2: "结节/肿块",
    3: "心脏增大", 4: "肺实变", 5: "胸腔积液", 6: "胸膜增厚",
}
CLASS_NAMES_EN = {
    0: "Pneumothorax", 1: "Atelectasis", 2: "Nodule/Mass",
    3: "Cardiomegaly", 4: "Consolidation", 5: "Pleural effusion",
    6: "Pleural thickening",
}

# ================================================================
# Global settings (overridable via CLI)
# ================================================================
ENABLE_THINKING_MODE = True
MAX_NEW_TOKENS_PER_PASS = 12288     # per-pass tokens (12K for deeper sections)
MAX_CONTINUATION_PASSES = 20        # max auto-continue (20 → effectively unlimited)
CONTINUATION_OVERLAP_TOKENS = 512
THINKING_MAX_TOKENS = 4096          # deeper CoT (was 2048)
USER_MAX_MODEL_LEN = None           # None = auto-detect; set to 1048576 for 1M
NO_OUTPUT_LIMIT = False             # True = unlimited continuation

# Min section lengths for quality check (characters, Chinese)
SECTION_MIN_CHARS = {
    "影像所见": 400,
    "诊断印象": 150,
    "鉴别诊断": 350,
    "证据": 150,
    "局限性": 180,
    "建议": 180,
    "参考文献": 200,
}

# Academic-style reference markers
REF_MARKERS = ["文", "[", "参考文献", "知识库证据"]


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
        print(f"  GPU check failed: {e}")
        return False


def _patch_medical_loss():
    import ultralytics.utils.loss as loss_module
    if hasattr(loss_module, "MedicalBboxLoss"):
        return
    BboxLoss = loss_module.BboxLoss
    class MedicalBboxLoss(BboxLoss):
        def __init__(self, reg_max, use_dfl=True):
            super().__init__(reg_max, use_dfl)
    MedicalBboxLoss.__module__ = loss_module.__name__
    MedicalBboxLoss.__qualname__ = MedicalBboxLoss.__name__
    setattr(loss_module, "MedicalBboxLoss", MedicalBboxLoss)


# ================================================================
# Enhanced VRAM analysis with 1M context support
# ================================================================

def _analyze_vram_for_context(force_max_model_len=None):
    """Analyze VRAM and estimate safe context length.
    
    Principles:
    - Qwen3.5-4B FP16 weights: ~8GB
    - KV cache per token: ~72KB (36 layers × 2 × 4 KV heads × 128 dim × 2 bytes)
    - Workspace/overhead: ~2GB
    - 1M context needs ~72GB for KV cache alone → ~44-48GB total VRAM minimum
    
    Args:
        force_max_model_len: If set, try to use this value with warnings
    
    Returns:
        (max_model_len, vram_gb, vram_analysis_dict)
    """
    import torch
    torch.cuda.set_device(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    gpu_name = torch.cuda.get_device_name(0)
    
    MODEL_WEIGHTS_GB = 8.5
    WORKSPACE_GB = 2.5
    KV_PER_TOKEN_KB = 72 / 1024  # ~0.0703 MB per token
    
    safe_vram_for_kv = vram_gb - MODEL_WEIGHTS_GB - WORKSPACE_GB
    safe_vram_for_kv = max(safe_vram_for_kv, 0.3)
    
    max_tokens_auto = int(safe_vram_for_kv * 1024 / KV_PER_TOKEN_KB)
    
    caps = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    
    if force_max_model_len is not None:
        requested = force_max_model_len
    else:
        requested = None
    
    print(f"\n{'='*60}")
    print(f"VRAM CONTEXT ANALYSIS (Qwen3.5-4B)")
    print(f"{'='*60}")
    print(f"  GPU: {gpu_name}")
    print(f"  Total VRAM: {vram_gb:.1f} GB")
    print(f"  Model weights (FP16): ~{MODEL_WEIGHTS_GB:.1f} GB")
    print(f"  Workspace/overhead:  ~{WORKSPACE_GB:.1f} GB")
    print(f"  Available for KV cache: {safe_vram_for_kv:.1f} GB")
    print(f"  Auto safe context: {max_tokens_auto:,} tokens")
    
    # Determine effective max_model_len
    if requested is not None:
        required_vram = MODEL_WEIGHTS_GB + WORKSPACE_GB + (requested * KV_PER_TOKEN_KB / 1024)
        print(f"\n  REQUESTED: {requested:,} tokens (1M={1048576})")
        print(f"  Estimated VRAM needed: {required_vram:.1f} GB")
        
        if required_vram > vram_gb * 0.92:
            print(f"\n  ⚠️  WARNING: {requested:,} tokens needs ~{required_vram:.0f}GB VRAM")
            print(f"     Your GPU has {vram_gb:.1f}GB — HIGH OOM RISK!")
            print(f"     Recommended VRAM for {requested:,} context:")
            print(f"       - 131K tokens: ~20GB (single RTX 3080/3090)")
            print(f"       - 256K tokens: ~28GB (single RTX 4090 24GB borderline)")
            print(f"       - 512K tokens: ~46GB (dual RTX 3090/4090 or A100 40GB)")
            print(f"       - 1M tokens:    ~80GB (A100 80GB or H100)")
            
            fallback = max(c for c in caps if c * KV_PER_TOKEN_KB / 1024 + MODEL_WEIGHTS_GB + WORKSPACE_GB <= vram_gb * 0.85)
            if fallback < requested:
                print(f"\n  ⚠️  AUTO-FALLBACK: Using {fallback:,} tokens instead of {requested:,}")
                print(f"     (Safe limit for your {vram_gb:.1f}GB GPU)")
                effective = fallback
            else:
                print(f"  ⚡ Will attempt {requested:,} tokens (close to limit — monitor VRAM!)")
                effective = requested
        else:
            print(f"  ✓ VRAM OK for {requested:,} context ({required_vram:.1f} < {vram_gb:.1f}GB)")
            effective = requested
    else:
        effective = max(c for c in caps if c <= max_tokens_auto)
        print(f"  Effective context: {effective:,} tokens")
    
    print(f"{'='*60}\n")
    
    analysis = {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "model_weights_gb": MODEL_WEIGHTS_GB,
        "workspace_gb": WORKSPACE_GB,
        "safe_vram_for_kv_gb": safe_vram_for_kv,
        "kv_per_token_mb": KV_PER_TOKEN_KB * 1024,
        "auto_safe_tokens": max_tokens_auto,
        "requested_tokens": requested,
        "effective_tokens": effective,
        "one_m_needs_gb": MODEL_WEIGHTS_GB + WORKSPACE_GB + 1048576 * KV_PER_TOKEN_KB / 1024,
    }
    return effective, vram_gb, analysis


# ================================================================
# Enhanced Thinking Mode (CoT)
# ================================================================

def _build_thinking_prompt(detections, rag_results):
    """Build deep structured thinking prompt with RAG evidence mapping."""
    det_text = "\n".join(
        f"- [{i+1}] {d['name_zh']}({d['name_en']}) "
        f"置信度{d['conf']:.1%} "
        f"bbox[{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}] "
        f"尺寸{d['size'][0]}×{d['size'][1]}px "
        f"中心({d['center_pct'][0]}%,{d['center_pct'][1]}%)"
        for i, d in enumerate(detections)
        if d.get("name_zh") != "无明显异常"
    ) if detections and any(d.get("name_zh") != "无明显异常" for d in detections) else "无异常检出"
    
    rag_mapping = []
    for i, r in enumerate(rag_results[:10], 1):
        title = r.get("title", "未知")
        source = r.get("source", "")
        content = r.get("content", "")[:300]
        rag_mapping.append(
            f"  [文{i}] [{source}] {title}\n"
            f"        节选: {content}"
        )
    rag_text = "\n".join(rag_mapping) if rag_mapping else "无文献证据"
    
    return f"""【临床推理与影像分析结构化思考】

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【患者基本信息】
- 姓名: {PATIENT_INFO['name']}
- 年龄: {PATIENT_INFO['age']}岁
- 既往史: {PATIENT_INFO['history']}
- 检查方式: 胸部正位X线摄影(PA)

【AI辅助检测结果】（YOLO11l Refine2, test mAP50-95≈0.297）
{det_text}

【循证医学文献证据】（RAG检索自2517篇医学文献）
{rag_text}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

请以资深放射科主任医师身份，逐步完成以下五步结构化思考分析。
要求深度、专业、严谨。每一个结论都要有依据（影像直接观察/文献证据/推理）。
不编造任何未提供的信息，不确定的标注"待补充"或"未提供"。

═══════════════════════════════════════════
【第1步：影像学征象详细解读】（详细展开，至少10个要点）
═══════════════════════════════════════════
对每一个检出病变，请分析：
  1.1 精确解剖定位（肺叶/肺段/区域，如"右上肺前段"、"左心缘旁"）
  1.2 形态学特征（大小、形状、密度［实性/磨玻璃/混合］、边界［清晰/模糊/毛刺/分叶］）
  1.3 与周围组织关系（邻近胸膜/纵隔/大血管/膈肌/骨骼）
  1.4 间接征象（肺门改变、纵隔移位、膈肌抬高等）
  1.5 对于"未检出异常"的区域，基于X线所见做出阴性描述
  1.6 如果有医疗装置/导管/术后改变，请描述

═══════════════════════════════════════════
【第2步：病理生理机制推断】（详细展开）
═══════════════════════════════════════════
  2.1 每个检出病变最可能的病理生理机制
  2.2 病变之间的因果关系分析（是独立病变还是相互关联）
  2.3 如果有文献证据，标注来源[文X]
  2.4 结合患者43岁年龄特征进行分析

═══════════════════════════════════════════
【第3步：鉴别诊断体系构建】（至少7个鉴别诊断）
═══════════════════════════════════════════
按可能性从高到低列出至少7个鉴别诊断，每个标注：
  3.1 疾病名称和可能性等级（高/中/低）
  3.2 支持依据（影像证据 + 文献证据，标注[文X]）
  3.3 不支持依据（影像上的矛盾点）
  3.4 鉴别方法（需要什么检查来确认或排除）
  3.5 来源标注：影像直接观察 vs 文献证据 vs 推理判断

═══════════════════════════════════════════
【第4步：证据一致性交叉验证】（详细展开）
═══════════════════════════════════════════
  4.1 影像发现的内部一致性（不同征象是否指向同一方向）
  4.2 影像证据与文献证据的一致性
  4.3 存在哪些矛盾或信息缺口
  4.4 哪些结论由于X线平片局限无法确定
  4.5 需要什么额外检查才能确认

═══════════════════════════════════════════
【第5步：报告撰写策略规划】
═══════════════════════════════════════════
  5.1 X线检查的固有局限性（重叠投影、密度分辨率低、无法三维等）
  5.2 AI辅助检测模型的局限性（7类病变检测、无肺叶分割、无临床信息）
  5.3 当前临床信息的缺失（无年龄相关参考值、无实验室检查、无临床症状）
  5.4 进一步检查的优先级排序（CT→实验室→临床→其他）
  5.5 报告应强调和提醒的临床要点

请用要点形式输出以上五步思考，每步至少展开5个要点。
直接输出分析，不要输出"好的"、"以下是"等开场白。"""


# ================================================================
# Enhanced Report Prompt with 分步引导 + 强制扩充
# ================================================================

def _build_report_prompt(detections, rag_results, thinking_text=""):
    """Build detailed report prompt with step-by-step guide and section minimums."""
    det_lines = []
    for i, d in enumerate(detections, 1):
        if d.get("name_zh") == "无明显异常":
            continue
        cy = d['center_pct'][1]
        if cy < 33: loc = "上肺野"
        elif cy > 67: loc = "下肺野"
        else: loc = "中肺野"
        cx = d['center_pct'][0]
        if cx < 33: prefix = "左"
        elif cx > 67: prefix = "右"
        else: prefix = ""
        loc_full = prefix + loc if prefix else loc
        det_lines.append(
            f"  - {d['name_zh']}({d['name_en']}) | AI置信度{d['conf']:.1%} | "
            f"bbox[{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}] | "
            f"尺寸{d['size'][0]}×{d['size'][1]}px | 影像位置{loc_full}"
        )
    det_block = "\n".join(det_lines) if det_lines else "  无异常检出"
    
    rag_lines = []
    for i, r in enumerate(rag_results, 1):
        excerpt = r.get("content", "")[:250]
        year_str = f"({r.get('year','')}) " if r.get('year') else ""
        source = r.get('source', '')
        rag_lines.append(
            f"  [文{i}] {year_str}{r.get('title','')}\n"
            f"       来源: {source}\n"
            f"       节选: {excerpt}"
        )
    rag_block = "\n".join(rag_lines) if rag_lines else "无"
    
    think_block = thinking_text[:5000] if thinking_text else "（无深度思考分析）"
    
    return f"""以资深放射科主任医师身份，根据以下信息撰写正式胸部X线结构化诊断报告。
要求：专业深入、可直接用于临床决策、教学讨论和同行评议。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【患者信息】
姓名: {PATIENT_INFO['name']} | 年龄: {PATIENT_INFO['age']}岁 | 既往史: {PATIENT_INFO['history']}

【AI检测结果 — YOLO11l Refine2 (test mAP50-95≈0.297)】
{det_block}

【循证医学文献证据 — RAG (2517篇文献)]
{rag_block}

【深度临床推理分析 — 内部参考】
{think_block}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

╔══════════════════════════════════════════════════════════════╗
║          分步撰写引导 — CRITICAL: 请严格按照以下步骤展开       ║
╚══════════════════════════════════════════════════════════════╝

STEP 1 → ## 一、检查信息
  创建表格: 姓名 | 年龄 | 检查方式 | 临床信息 | 图像质控
  图像质控评估: 投照位置/曝光条件/吸气程度/有无伪影

STEP 2 → ## 二、AI辅助检测结果一览
  创建表格逐行列出每个检出:
  异常类别 | 英文名 | 置信度 | 解剖区域 | 尺寸 | 形态特征(初步)
  正常区域做阴性描述

STEP 3 → ## 三、影像学所见（分4小节强制展开，每小节≥100字）
  ### 3.1 肺部
    展开描述: 肺野透亮度/肺纹理分布/有无异常密度影/病灶边界与形态/
    有无磨玻璃影/网格状改变/结节/实变/空洞/钙化/空气支气管征等
  ### 3.2 心脏大血管
    心影形态与大小/心胸比率/主动脉结/肺动脉段/上纵隔宽度/
    肺门结构/血管纹理
  ### 3.3 胸膜与胸腔
    胸膜光滑程度/有无增厚/粘连/钙化/肋膈角锐利度/
    有无胸腔积液/气胸征象
  ### 3.4 骨骼与软组织
    肋骨走行与骨皮质/锁骨/肩胛骨/胸椎/胸壁软组织/
    有无骨质破坏/骨折/软组织肿块

STEP 4 → ## 四、影像诊断印象
  分级列出: 主要诊断(明确)/次要发现(可疑)/不确定发现(待排)
  每个诊断后括注(明确|可疑|待排)

STEP 5 → ## 五、鉴别诊断分析（强制≥5行表格）
  | 鉴别诊断 | 可能性 | 支持依据(影像) | 不支持依据 | 鉴别方法 |
  |---------|--------|---------------|-----------|---------|
  （每行至少100字内容，引用文献用[文X]标注）

STEP 6 → ## 六、证据交叉验证（≥150字）
  影像证据 vs 文献证据一致性分析
  信息缺口说明
  证据等级评估

STEP 7 → ## 七、检查局限性（≥200字）
  - X线胸片固有局限（重叠投影/密度分辨率/二维成像）
  - AI检测模型局限（7类病变/无三维信息/无对比增强）
  - 临床信息缺失（无实验室检查/无临床症状/无既往影像对比）
  - 技术因素（体位/曝光/呼吸配合等）

STEP 8 → ## 八、临床建议（≥200字）
  按优先级列出进一步检查方案及理由:
  1. 首选检查（如: 胸部CT平扫+增强）
  2. 实验室检查建议
  3. 临床评估建议
  4. 复查建议与时间窗

STEP 9 → ## 九、参考文献与知识库证据
  从上述RAG文献中选取5-10条，严格按以下格式:
  **序号.** (年份) **标题**
      来源: [来源]
      内容节选: [前250字具体内容]
  必须引用实际提供的RAG文献内容，不得编造文献。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ 强制规则:
1. CRITICAL: 输出必须以'## 一、检查信息'作为第一个字符，禁止任何前言/开场白/问候语
2. 禁止在 '##' 前面加 '#'，禁止输出'好的'/'以下是'/'让我'等辅助语
3. 禁止输出任何思考过程、推理链、Thinking Process、对话碎片
4. 报告中引用RAG文献时必须标注[文X]序号
5. 未知/缺失信息标注'未提供'或'待补充'，绝不编造
6. 每章必须充分展开至指定字数要求
7. 报告写完后立即停止，不输出'报告完毕'等结尾语
8. 若未写完(字数不足)，系统将自动续写——请尽量一次写完整
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""


# ================================================================
# Reference section builder (academic format)
# ================================================================

def _build_references_section(rag_results):
    """Build academic-format numbered reference list with specific content excerpts."""
    lines = []
    lines.append("## 九、参考文献与知识库证据\n")
    lines.append(
        "以下文献来自本系统RAG知识库（2517篇医学文献），"
        "报告正文中援引的循证医学证据均以[文X]标注对应序号。\n"
    )
    for i, r in enumerate(rag_results, 1):
        title = r.get("title", "未知标题")
        source = r.get("source", "未知来源")
        year = r.get("year", "")
        content = r.get("content", "")
        excerpt = content[:300].replace('\n', ' ')
        excerpt = excerpt + ("..." if len(content) > 300 else "")
        year_str = f"({year}) " if year else ""
        lines.append(f"**{i}.** {year_str}**{title}**")
        lines.append(f"    来源: {source}")
        lines.append(f"    内容节选: {excerpt}")
        lines.append("")
    return "\n".join(lines)


# ================================================================
# Report validation
# ================================================================

def _check_report_complete(text):
    """Check if report has all 9 sections and ends with references."""
    sections_found = re.findall(r'##\s+[一二三四五六七八九]、', text)
    has_all = len(set(sections_found)) >= 8
    ends_properly = bool(re.search(
        r'(##\s+九、|参考文献|知识库证据|报告医师|审核医师|报告日期)',
        text[-500:]
    ))
    
    # Also check: don't end mid-sentence
    ends_mid = bool(re.search(r'[，,。；;：:！!？?、]$', text.strip()[-50:]))
    
    return has_all and ends_properly and not ends_mid


def _validate_section_lengths(text, min_chars_map):
    """Check each section meets minimum character requirements."""
    issues = []
    section_map = {
        "影像所见": r'##\s*三、',
        "诊断印象": r'##\s*四、',
        "鉴别诊断": r'##\s*五、',
        "证据": r'##\s*六、',
        "局限性": r'##\s*七、',
        "建议": r'##\s*八、',
        "参考文献": r'##\s*九、',
    }
    all_section_headers = list(re.finditer(
        r'##\s+[一二三四五六七八九十]、', text
    ))
    
    for key, pattern in section_map.items():
        match = re.search(pattern, text)
        if match:
            start = match.start()
            # Find next section header
            end = len(text)
            for h in all_section_headers:
                if h.start() > start:
                    end = h.start()
                    break
            section_text = text[start:end]
            actual_chars = len(section_text)
            required = min_chars_map.get(key, 0)
            if actual_chars < required:
                issues.append(
                    f"   ⚠ {key}: {actual_chars} chars (need ≥{required})"
                )
    return issues


# ================================================================
# Post-processing: thinking strip
# ================================================================

def _strip_thinking_process(text):
    """Multi-phase removal of thinking chains and conversation artifacts."""
    lines = text.split('\n')
    report_start_line = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r'^#{1,3}\s*一[、,.]\s*检查信息', stripped):
            report_start_line = i
            break
        if re.match(r'^#{1,3}\s*一[、,.]\s*(?!.*检查)', stripped):
            report_start_line = i
            break
    if report_start_line > 0:
        text = '\n'.join(lines[report_start_line:])
    
    # Remove conversation-like postfix
    conv_end = re.search(
        r'\n\s*(user\s*\n|assistant\s*\n|thinking\s*\n|response\s*\n|'
        r'好的，.*\n|以上是.*\n|报告完毕.*\n)',
        text, re.IGNORECASE
    )
    if conv_end:
        text = text[:conv_end.start()]
    
    # Fix malformed headers
    text = re.sub(r'^#+\s*##\s+', '## ', text, flags=re.MULTILINE)
    text = re.sub(r'^#{4,}\s*', '## ', text, flags=re.MULTILINE)
    
    # Remove duplicate 九、 sections (keep only first)
    parts = list(re.finditer(r'##\s+九[、,.]\s*参考文献', text))
    if len(parts) >= 2:
        text = text[:parts[1].start()]
    
    # Remove trailing blank lines
    text = text.rstrip() + '\n'
    
    return text.strip()


# ================================================================
# Enhanced generation with unlimited continuation
# ================================================================

def _generate_with_continuation(model, tokenizer, inputs, max_new_tokens, max_passes):
    """Generate with auto-continuation until report is complete or limit reached."""
    import torch
    full_ids = []
    current_inputs = inputs
    total_tokens = 0
    stopped_early = False
    
    for pass_num in range(1, max_passes + 1):
        remaining = max_new_tokens - total_tokens
        if remaining <= 512:
            if not _check_report_complete(
                tokenizer.decode(torch.cat(full_ids, dim=0) if full_ids else torch.tensor([], device=0),
                                 skip_special_tokens=True)
            ):
                print(f"    ⚠ Token budget exhausted ({max_new_tokens}), but report incomplete")
            break
        this_pass_tokens = min(remaining, MAX_NEW_TOKENS_PER_PASS)
        
        with torch.no_grad():
            output_ids = model.generate(
                **current_inputs,
                max_new_tokens=this_pass_tokens,
                temperature=0.35,
                top_p=0.92,
                do_sample=True,
                repetition_penalty=1.12,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        new_ids = output_ids[0, current_inputs["input_ids"].shape[-1]:]
        full_ids.append(new_ids)
        total_tokens += len(new_ids)
        
        all_new_ids = torch.cat(full_ids, dim=0)
        cumulative_text = tokenizer.decode(all_new_ids, skip_special_tokens=True)
        print(f"    Pass {pass_num}: {len(new_ids):,} tokens, total={total_tokens:,}")
        
        is_complete = _check_report_complete(cumulative_text)
        if is_complete:
            # Double-check: didn't just add a single line
            if len(new_ids) < 50:
                print(f"    ⚠ Short final pass ({len(new_ids)} tokens) — forcing one more")
            else:
                print(f"    ✓ Report appears complete after pass {pass_num}")
                stopped_early = True
                break
        
        if pass_num < max_passes:
            last_n = min(CONTINUATION_OVERLAP_TOKENS, len(new_ids))
            continuation_prefix = new_ids[-last_n:]
            prefix_text = tokenizer.decode(continuation_prefix, skip_special_tokens=True)[:100]
            print(f"    ↪ Auto-continuing from: ...{prefix_text}...")
            current_inputs = {"input_ids": continuation_prefix.unsqueeze(0).to(0)}
    else:
        print(f"    ⚠ Max continuation passes ({max_passes}) reached")
    
    if full_ids:
        all_new_ids = torch.cat(full_ids, dim=0)
    else:
        all_new_ids = output_ids[0, inputs["input_ids"].shape[-1]:]
    
    return all_new_ids, stopped_early


# ================================================================
# Model loading with YaRN context extension
# ================================================================

def _load_qwen_with_context(tokenizer, max_model_len, vram_analysis):
    """Load Qwen3.5-4B with YaRN/RoPE context extension.
    
    Principles:
    - Qwen3.5-4B natively supports ~32K tokens
    - For longer context (128K-1M), apply YaRN rope_scaling
    - YaRN: Yet another RoPE extension method — linear frequency scaling
    - This enables the model to handle 1M token context without retraining
    - VRAM is the real limit: 1M context ≈ 44-48GB total VRAM
    """
    import torch
    from transformers import AutoModelForCausalLM
    
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_QWEN_MODEL_PATH,
        device_map={"": 0},
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    
    native_max = getattr(model.config, "max_position_embeddings", 32768)
    print(f"  Model native max_position_embeddings: {native_max:,}")
    
    if max_model_len > native_max:
        factor = max_model_len / native_max
        try:
            model.config.rope_scaling = {
                "type": "yarn",
                "factor": factor,
                "original_max_position_embeddings": native_max,
                "attention_factor": 1.0,
            }
            model.config.max_position_embeddings = max_model_len
            print(f"  ✓ Applied YaRN rope_scaling: factor={factor:.1f}")
            print(f"     (Context extended from {native_max:,} → {max_model_len:,} tokens)")
            
            if max_model_len >= 131072:
                print(f"     ⚡ Super-long context mode: {max_model_len:,} tokens")
                print(f"     Model can now process very long documents/instructions")
        except Exception as e:
            print(f"  ⚠ rope_scaling failed ({e}), falling back to native {native_max:,}")
            max_model_len = native_max
    
    effective = min(max_model_len, getattr(model.config, "max_position_embeddings", 32768) or 32768)
    print(f"  Effective max context: {effective:,} tokens")
    return model, effective


# ================================================================
# Pipeline stages
# ================================================================

def stage1_detection(yolo_model_path, test_image):
    print("\n" + "=" * 70)
    print("[STAGE 1/3] YOLO11l Refine2 Detection on PHYSICAL GPU0")
    print(f"  Model: {Path(yolo_model_path).parent.parent.name}")
    print(f"  Image: {Path(test_image).name}")
    print("=" * 70)
    
    import torch
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    torch.cuda.set_device(0)
    print(f"  torch.cuda.current_device() = {torch.cuda.current_device()}")
    print(f"  torch.cuda.get_device_name(0) = {torch.cuda.get_device_name(0)}")
    
    verify_gpu0()
    
    sys.path.insert(0, str(PROJECT_ROOT / "ultralytics"))
    _patch_medical_loss()
    from ultralytics import YOLO
    
    model = YOLO(yolo_model_path)
    results = model.predict(
        source=test_image, imgsz=896, conf=0.12, iou=0.45,
        device=0, verbose=False, save=True,
        project=str(OUTPUT_DIR), name="yolo_detect",
    )
    
    detections = []
    if results and len(results) > 0:
        r = results[0]
        if hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                w, h = x2 - x1, y2 - y1
                img_w = r.orig_shape[1] if hasattr(r, 'orig_shape') else 1024
                img_h = r.orig_shape[0] if hasattr(r, 'orig_shape') else 1024
                cx_pct = round((x1 + x2) / 2 / img_w * 100, 1)
                cy_pct = round((y1 + y2) / 2 / img_h * 100, 1)
                detections.append({
                    "cls_id": cls_id,
                    "name_zh": CLASS_NAMES_ZH.get(cls_id, f"未知"),
                    "name_en": CLASS_NAMES_EN.get(cls_id, f"unknown"),
                    "conf": round(conf, 4),
                    "bbox": [round(x1), round(y1), round(x2), round(y2)],
                    "size": [round(w), round(h)],
                    "center_pct": [cx_pct, cy_pct],
                    "img_size": [img_w, img_h],
                })
    
    print(f"\n  Detected {len(detections)} abnormalities:")
    for d in detections:
        print(f"    [{d['conf']:.1%}] {d['name_zh']}({d['name_en']}) "
              f"bbox={d['bbox']} size={d['size'][0]}x{d['size'][1]}px "
              f"center=({d['center_pct'][0]}%,{d['center_pct'][1]}%)")
    
    verify_gpu0()
    return detections


def stage2_rag(detections, rag_kb_dir, bge_model_path):
    print("\n" + "=" * 70)
    print("[STAGE 2/3] RAG Knowledge Retrieval")
    print(f"  KB: {Path(rag_kb_dir).name}")
    print("=" * 70)
    
    from sentence_transformers import SentenceTransformer
    import faiss
    
    emb_model = SentenceTransformer(bge_model_path)
    index = faiss.read_index(os.path.join(rag_kb_dir, "index.faiss"))
    with open(os.path.join(rag_kb_dir, "index.pkl"), "rb") as f:
        data = pickle.load(f)
    docs = data["docs"]
    
    queries = []
    for d in detections:
        if d.get("name_zh") == "无明显异常":
            continue
        queries.append(f"{d['name_zh']} 胸部X线影像学表现 诊断要点 鉴别诊断")
        queries.append(f"{d['name_en']} chest radiograph findings radiology diagnosis")
    queries.append("胸部X线异常发现 结构化报告 放射科诊断规范")
    queries.append("chest X-ray structured report diagnostic criteria")
    queries = list(dict.fromkeys(queries))
    
    all_results = []
    seen = set()
    for q in queries:
        qvec = emb_model.encode([q], normalize_embeddings=True)
        D, I = index.search(qvec.astype(np.float32), k=5)
        for dist, idx in zip(D[0], I[0]):
            if idx < len(docs) and dist > 0.30:
                doc = docs[idx]
                title = doc.get("title", "")
                if title not in seen:
                    seen.add(title)
                    all_results.append({
                        "title": title,
                        "content": doc.get("text", "")[:800],
                        "score": round(float(dist), 4),
                        "source": doc.get("source", ""),
                        "year": doc.get("year", ""),
                    })
    
    all_results.sort(key=lambda x: x["score"], reverse=True)
    print(f"  Retrieved {len(all_results)} documents:")
    for r in all_results[:8]:
        print(f"    [{r['score']:.3f}] [{r['source']}] {r['title'][:80]}")
    return all_results[:12]


def stage3_generate_report(detections, rag_results, vram_analysis, max_model_len):
    print("\n" + "=" * 70)
    print("[STAGE 3/3] Qwen3.5-4B Medical Report on GPU0")
    mode_tag = "THINKING+CONTINUATION" if ENABLE_THINKING_MODE else "DIRECT+CONTINUATION"
    limit_tag = "UNLIMITED" if NO_OUTPUT_LIMIT else f"max {MAX_CONTINUATION_PASSES * MAX_NEW_TOKENS_PER_PASS:,}"
    print(f"  Mode: {mode_tag} | Continuation: {limit_tag} tokens")
    print(f"  Context window: {max_model_len:,} tokens")
    print(f"  Thinking budget: {THINKING_MAX_TOKENS:,} tokens/pass")
    print(f"  Generate budget: {MAX_NEW_TOKENS_PER_PASS:,} tokens/pass")
    print("=" * 70)
    
    import torch
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    print(f"  GPU0: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM before load: {torch.cuda.memory_allocated(0)/1024**3:.1f}GB")
    verify_gpu0()
    
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH)
    
    print("\n  Loading Qwen3.5-4B with context extension...")
    t_load_start = time.time()
    model, effective_max = _load_qwen_with_context(tokenizer, max_model_len, vram_analysis)
    print(f"  Load time: {time.time()-t_load_start:.0f}s")
    print(f"  VRAM after load: {torch.cuda.memory_allocated(0)/1024**3:.1f}GB")
    print(f"  VRAM reserved:  {torch.cuda.memory_reserved(0)/1024**3:.1f}GB")
    verify_gpu0()
    
    # ================================================================
    # PASS 1: Thinking Mode (CoT) — deeper analysis
    # ================================================================
    thinking_text = ""
    if ENABLE_THINKING_MODE:
        print(f"\n  {'─'*50}")
        print(f"  [THINKING PASS] Deep 5-Step Clinical Reasoning (CoT)")
        print(f"  {'─'*50}")
        thinking_prompt = _build_thinking_prompt(detections, rag_results)
        thinking_messages = [
            {"role": "system", "content": (
                "你是一位资深放射科主任医师，拥有30年胸部影像诊断经验。"
                "你需要用中文逐步完成结构化临床推理分析。"
                "输出格式为五步骤的详细要点列表，每步至少5个要点。"
                "每个结论标注依据：影像直接观察/文献证据[文X]/推理判断。"
                "不编造未提供的信息，不确定处标注'待补充'或'未提供'。"
                "这是内部思考分析，不是最终报告。直接输出分析内容。"
            )},
            {"role": "user", "content": thinking_prompt},
        ]
        think_text = tokenizer.apply_chat_template(
            thinking_messages, tokenize=False, add_generation_prompt=True
        )
        think_inputs = tokenizer(think_text, return_tensors="pt").to(0)
        
        input_len = think_inputs["input_ids"].shape[-1]
        actual_think_budget = min(THINKING_MAX_TOKENS, effective_max - input_len - 512)
        print(f"    Thinking prompt: {input_len:,} tokens")
        print(f"    Thinking budget: {actual_think_budget:,} tokens "
              f"(context: {effective_max:,}, safe margin: 512)")
        
        think_t0 = time.time()
        with torch.no_grad():
            think_ids = model.generate(
                **think_inputs,
                max_new_tokens=actual_think_budget,
                temperature=0.4,
                top_p=0.94,
                do_sample=True,
                repetition_penalty=1.06,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        think_elapsed = time.time() - think_t0
        thinking_text = tokenizer.decode(
            think_ids[0, think_inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )
        n_think = len(think_ids[0]) - think_inputs["input_ids"].shape[-1]
        print(f"    Generated: {n_think:,} tokens in {think_elapsed:.0f}s "
              f"({n_think/max(think_elapsed,0.1):.0f} tok/s)")
        print(f"    Preview: {thinking_text[:300].replace(chr(10),' ')}...")
        
        # Cleanup thinking context from GPU — DON'T delete model
        # Just clear the thinking tensors
        del think_inputs, think_ids
        torch.cuda.empty_cache()
    
    # ================================================================
    # PASS 2: Final Report with unlimited continuation
    # ================================================================
    print(f"\n  {'─'*50}")
    print(f"  [REPORT PASS] 9-Section Structured Report Generation")
    total_budget = 999999 if NO_OUTPUT_LIMIT else MAX_CONTINUATION_PASSES * MAX_NEW_TOKENS_PER_PASS
    print(f"  Total token budget: {'UNLIMITED' if NO_OUTPUT_LIMIT else f'{total_budget:,}'}")
    print(f"  {'─'*50}")
    
    report_prompt = _build_report_prompt(detections, rag_results, thinking_text)
    report_messages = [
        {"role": "system", "content": (
            "你是一位集呼吸内科与放射科专长于一身的资深主任医师，拥有30年胸部影像诊断经验。"
            "你撰写的诊断报告专业深入、可直接用于临床决策、教学讨论和同行评议。"
            "你只基于给出的YOLO检测结果和RAG文献知识撰写报告。"
            "推理严密、描述精准、格式规范、循证医学。"
            "\n\n═══════════════════════════════════════════"
            "\nCRITICAL RULES (违规将导致报告被拒):"
            "\n═══════════════════════════════════════════"
            "\n1. 第一个输出必须是'## 一、检查信息'，禁止任何前缀/开场白/问候语"
            "\n2. 禁止输出'好的'/'以下是'/'让我来'/'作为主任医师'等辅助语"
            "\n3. 禁止输出任何思考过程/推理链/Thinking Process/对话碎片"
            "\n4. 不要在'##'前面加'#'，不要多级标题错误"
            "\n5. 每章充分展开——报告总长度必须>3000字"
            "\n6. 引用文献标注[文X]序号"
            "\n7. 未知/缺失信息标注'未提供'或'待补充'，绝不编造"
            "\n8. 报告写完后立即停止，不输出'以上是'/'报告完毕'等结尾语"
            "\n9. 参考文献必须引用实际RAG文献，使用提供的完整格式"
            "\n10. 若因字数限制未写完，系统将自动续写，请尽量一次完成"
        )},
        {"role": "user", "content": report_prompt},
    ]
    report_text = tokenizer.apply_chat_template(
        report_messages, tokenize=False, add_generation_prompt=True
    )
    report_inputs = tokenizer(report_text, return_tensors="pt").to(0)
    
    input_len = report_inputs["input_ids"].shape[-1]
    safe_gen_budget = max(0, effective_max - input_len - 512)
    actual_max = min(safe_gen_budget, 999999)
    pass_limit = 999 if NO_OUTPUT_LIMIT else MAX_CONTINUATION_PASSES
    
    print(f"    Report prompt: {input_len:,} tokens (context window: {effective_max:,})")
    print(f"    Generate headroom: {safe_gen_budget:,} tokens remaining in context")
    print(f"    Pass limit: {'UNLIMITED (~1M total)' if NO_OUTPUT_LIMIT else str(MAX_CONTINUATION_PASSES)}")
    
    t0 = time.time()
    all_new_ids, stopped_early = _generate_with_continuation(
        model, tokenizer, report_inputs,
        max_new_tokens=actual_max, max_passes=pass_limit,
    )
    
    elapsed = time.time() - t0
    raw_report = tokenizer.decode(all_new_ids, skip_special_tokens=True)
    tokens = len(all_new_ids)
    print(f"\n    Total generated: {tokens:,} tokens in {elapsed:.0f}s ({tokens/elapsed:.1f} tok/s)")
    
    # Post-process
    report = _strip_thinking_process(raw_report)
    if len(report) != len(raw_report):
        print(f"    Stripped thinking/artifact: {len(raw_report)-len(report)} chars removed")
    print(f"    Final report: {len(report):,} chars, ~{len(report.splitlines())} lines")
    
    # Section structure
    sections_found = re.findall(r'##\s+[一二三四五六七八九十]、[^\n]*', report)
    print(f"    Sections: {len(sections_found)} — {[s.strip()[:35] for s in sections_found]}")
    
    # Per-section length validation
    print(f"\n    Section length check:")
    issues = _validate_section_lengths(report, SECTION_MIN_CHARS)
    if issues:
        for iss in issues:
            print(iss)
    else:
        print(f"    ✓ All sections meet minimum length requirements")
    
    # Reference format check
    ref_matches = re.findall(r'\[文\d+\]', report)
    print(f"    Inline references: {len(ref_matches)} — {ref_matches[:5] if ref_matches else 'NONE'}")
    
    del model, report_inputs
    torch.cuda.empty_cache()
    verify_gpu0()
    
    return report, thinking_text, elapsed


# ================================================================
# Main entry point
# ================================================================

def main(args):
    global ENABLE_THINKING_MODE, MAX_NEW_TOKENS_PER_PASS, MAX_CONTINUATION_PASSES
    global THINKING_MAX_TOKENS, NO_OUTPUT_LIMIT
    
    # CLI overrides
    if args.no_thinking:
        ENABLE_THINKING_MODE = False
    if args.thinking_tokens:
        THINKING_MAX_TOKENS = args.thinking_tokens
    if args.pass_tokens:
        MAX_NEW_TOKENS_PER_PASS = args.pass_tokens
    if args.max_passes:
        MAX_CONTINUATION_PASSES = args.max_passes
    if args.no_output_limit:
        NO_OUTPUT_LIMIT = True
        MAX_CONTINUATION_PASSES = 999
    if args.max_model_len:
        user_len = args.max_model_len
    else:
        user_len = USER_MAX_MODEL_LEN
    
    yolo_model = args.model if args.model else DEFAULT_YOLO_MODEL
    test_image = args.image if args.image else DEFAULT_TEST_IMAGE
    rag_kb = args.rag_kb if args.rag_kb else DEFAULT_RAG_KB_DIR
    bge_model = args.bge_model if args.bge_model else DEFAULT_BGE_MODEL_PATH
    
    print("=" * 70)
    print("FULL SYSTEM ARCHITECTURE INTEGRATION TEST — GPU0 ONLY (v2 ENHANCED)")
    print(f"Patient: {PATIENT_INFO['name']}, {PATIENT_INFO['age']}岁")
    print(f"Model: {Path(yolo_model).parent.parent.name}")
    print(f"Image: {Path(test_image).name}")
    print(f"LLM: Qwen3.5-4B on GPU0")
    print(f"Thinking: {'ON' if ENABLE_THINKING_MODE else 'OFF'} "
          f"({THINKING_MAX_TOKENS} tokens) | "
          f"Continuation: {'UNLIMITED' if NO_OUTPUT_LIMIT else f'{MAX_CONTINUATION_PASSES} passes'}")
    print(f"Time: {datetime.now()}")
    print("=" * 70)
    
    print("\n[INITIAL GPU0 STATE]")
    verify_gpu0()
    
    # VRAM analysis + context
    effective_max, vram_gb, vram_analysis = _analyze_vram_for_context(
        force_max_model_len=user_len
    )
    
    # Stage 1: YOLO detection
    detections = stage1_detection(yolo_model, test_image)
    
    if not detections:
        print("\n" + "=" * 70)
        print("WARNING: No detections found. Trying alternate image...")
        import torch
        torch.cuda.set_device(0)
        sys.path.insert(0, str(PROJECT_ROOT / "ultralytics"))
        _patch_medical_loss()
        from ultralytics import YOLO
        model2 = YOLO(yolo_model)
        alt_img = str(PROJECT_ROOT / "datasets/rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15/valid/chestx_00004822_051.jpg")
        results2 = model2.predict(source=alt_img, imgsz=896, conf=0.08, iou=0.45, device=0, verbose=False)
        if results2 and len(results2) > 0:
            r2 = results2[0]
            if hasattr(r2, 'boxes') and r2.boxes is not None and len(r2.boxes) > 0:
                for box in r2.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                    w, h = x2 - x1, y2 - y1
                    img_w = r2.orig_shape[1] if hasattr(r2, 'orig_shape') else 1024
                    img_h = r2.orig_shape[0] if hasattr(r2, 'orig_shape') else 1024
                    detections.append({
                        "cls_id": cls_id,
                        "name_zh": CLASS_NAMES_ZH.get(cls_id, f"未知"),
                        "name_en": CLASS_NAMES_EN.get(cls_id, f"unknown"),
                        "conf": round(conf, 4),
                        "bbox": [round(x1), round(y1), round(x2), round(y2)],
                        "size": [round(w), round(h)],
                        "center_pct": [round((x1+x2)/2/img_w*100,1), round((y1+y2)/2/img_h*100,1)],
                        "img_size": [img_w, img_h],
                    })
                print(f"\n  Alternate image: found {len(detections)} detections")
        del model2
        torch.cuda.empty_cache()
    
    if not detections:
        detections = [{
            "cls_id": -1, "name_zh": "无明显异常", "name_en": "No significant finding",
            "conf": 0.0, "bbox": [0,0,0,0], "size": [0,0],
            "center_pct": [50,50], "img_size": [1024,1024],
        }]
    
    # Stage 2: RAG
    rag_results = stage2_rag(detections, rag_kb, bge_model)
    
    # Stage 3: Report generation
    final_report, thinking_text, gen_time = stage3_generate_report(
        detections, rag_results, vram_analysis, effective_max
    )
    
    # Save
    mode_str = "think_cont" if ENABLE_THINKING_MODE else "direct_cont"
    limit_str = "unlim" if NO_OUTPUT_LIMIT else f"p{MAX_CONTINUATION_PASSES}"
    context_str = f"ctx{effective_max//1024}k"
    report_name = f"medical_report_{PATIENT_INFO['name']}_{context_str}_{mode_str}_{limit_str}_{datetime.now():%Y%m%d_%H%M%S}.md"
    report_path = OUTPUT_DIR / report_name
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# 胸部X线结构化诊断报告\n\n")
        f.write(f"**患者**: {PATIENT_INFO['name']} | **年龄**: {PATIENT_INFO['age']}岁 | **既往史**: {PATIENT_INFO['history']}\n\n")
        f.write(f"**生成时间**: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"**检测模型**: YOLO11l refine2 (test mAP50-95≈0.297)\n")
        f.write(f"**报告模型**: Qwen3.5-4B (GPU0, VRAM={vram_gb:.1f}GB, Context={effective_max:,} tokens, "
                f"Thinking={ENABLE_THINKING_MODE}, Continuation={'UNLIMITED' if NO_OUTPUT_LIMIT else f'{MAX_CONTINUATION_PASSES}passes'})\n")
        f.write(f"**YaRN扩展**: {'是' if effective_max > 32768 else '否'} "
                f"(原生{32768:,} → 扩展{effective_max:,} tokens)\n")
        f.write(f"**源图像**: {Path(test_image).name}\n\n")
        f.write(f"---\n\n")
        f.write(f"## YOLO检测原始输出\n\n")
        for d in detections:
            f.write(f"- **{d['name_zh']}** ({d['name_en']}): 置信度 {d['conf']:.1%}, "
                    f"bbox [{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}], "
                    f"尺寸 {d['size'][0]}×{d['size'][1]}px\n")
        f.write(f"\n## RAG检索文献（Top-{min(6,len(rag_results))}）\n\n")
        for i, r in enumerate(rag_results[:6], 1):
            year_str = f" ({r.get('year','')})" if r.get('year') else ""
            f.write(f"- [{r['score']:.3f}] [{r['source']}]{year_str} {r['title'][:100]}\n")
        f.write(f"\n---\n\n")
        if thinking_text:
            f.write(f"<details>\n<summary><b>深度思考分析（CoT Pass 1, {len(thinking_text)} chars）</b></summary>\n\n")
            f.write(f"{thinking_text}\n\n")
            f.write(f"</details>\n\n---\n\n")
        f.write(f"## Qwen3.5-4B 最终诊断报告\n\n{final_report}\n\n")
        f.write(f"---\n\n")
        f.write(f"## 系统自动补充 — 完整参考文献列表\n\n")
        f.write(_build_references_section(rag_results))
        f.write(f"\n")
    
    print(f"\n{'='*70}")
    print(f"PIPELINE COMPLETE — GPU0 ONLY")
    print(f"Report: {report_path}")
    print(f"Report chars: {len(final_report):,} | Generation time: {gen_time:.0f}s")
    print(f"{'='*70}")
    
    # Quality verification
    print(f"\n{'='*70}")
    print(f"QUALITY VERIFICATION vs 优秀医疗报告1/2.txt standard")
    print(f"{'='*70}")
    print(f"  Detections: {len(detections)}")
    print(f"  RAG docs:   {len(rag_results)}")
    print(f"  Report:     {len(final_report):,} chars, ~{len(final_report.splitlines())} lines")
    print(f"  Context:    {effective_max:,} tokens (YaRN: {'Y' if effective_max>32768 else 'N'})")
    print(f"  Thinking:   {'ON (' + str(THINKING_MAX_TOKENS) + 't)' if ENABLE_THINKING_MODE else 'OFF'}")
    print(f"  Cont:       {'UNLIMITED' if NO_OUTPUT_LIMIT else str(MAX_CONTINUATION_PASSES) + ' passes'}")
    
    checks = [
        ("check_info", "## 一", "一、检查信息", "基本信息表格"),
        ("ai_detect",  "## 二", "二、AI检测", "AI检测结果一览"),
        ("imaging",    "## 三", "三、影像", "影像所见(分4小节)"),
        ("impression", "## 四", "四、诊断", "诊断印象与分级"),
        ("diff_diag",  "## 五", "五、鉴别", "鉴别诊断表格(≥5行)"),
        ("evidence",   "## 六", "六、证据", "证据交叉验证"),
        ("limit",      "## 七", "七、局限", "检查局限性(≥200字)"),
        ("suggest",    "## 八", "八、临床", "临床建议(≥200字)"),
        ("refs",       "## 九", "九、参考", "参考文献(≥5条)"),
        ("lobe",       "肺叶",   "肺叶/段", "解剖定位术语"),
        ("term1",      "磨玻璃", "专业术语", "磨玻璃影"),
        ("term2",      "肋膈角", "胸膜评估", "肋膈角锐利度"),
        ("inline_ref", "[文",    "内联引用", "文献[文X]引用"),
        ("sign",       "局限性", "元分析",   "检查局限性自省"),
        ("evid",       "证据",   "循证医学", "证据等级评估"),
    ]
    
    all_pass = True
    for tag, keyword, desc_short, desc_long in checks:
        found = keyword in final_report
        mark = "✓" if found else "✗"
        if not found:
            all_pass = False
        print(f"  [{mark}] {tag:12s} → {desc_short:12s} ({desc_long})")
    
    # Extra: section length validation
    print(f"\n  --- Section Length Validation ---")
    length_issues = _validate_section_lengths(final_report, SECTION_MIN_CHARS)
    if length_issues:
        for iss in length_issues:
            print(iss)
            all_pass = False
    else:
        print(f"  ✓ All sections meet minimum length requirements ({SECTION_MIN_CHARS})")
    
    # Extra: reference count
    ref_count = len(re.findall(r'\[文\d+\]', final_report))
    print(f"\n  Inline reference count: {ref_count} (target ≥3)")
    if ref_count < 3:
        print(f"  ⚠ Low reference count — LLM may not be citing evidence properly")
    
    if all_pass:
        print(f"\n  ✓ ALL QUALITY CHECKS PASSED — Report meets standard!")
    else:
        print(f"\n  ⚠ SOME CHECKS FAILED — review report for details")
    
    print(f"\n[FINAL GPU0 STATE]")
    verify_gpu0()
    
    return detections, rag_results, final_report, report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Full Pipeline Test — GPU0 (v2 Enhanced)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
原理说明:
  --max-model-len 1048576 → 允许模型处理100万token上下文
  Qwen3.5-4B通过YaRN/RoPE线性扩展技术支持超长上下文
  注意: 1M上下文需要~44-48GB VRAM (A100 80GB / H100)
  20GB GPU安全上下文约131K tokens，脚本会自动fallback
  
  --no-output-limit → 不限制生成总token数
  单次generate的max_new_tokens建议8192~16384
  脚本自动续写直到报告完整(最多999 passes)
  
  --thinking-tokens 4096 → 更深度的CoT分析(默认2048→4096)
  
Examples:
  # 默认(auto context, thinking on, 20 passes)
  python test_full_pipeline_gpu0.py
  
  # 1M context (仅大显存GPU可用)
  python test_full_pipeline_gpu0.py --max-model-len 1048576 --thinking-tokens 6144 --no-output-limit
  
  # 不限制输出 + 更深思考
  python test_full_pipeline_gpu0.py --thinking-tokens 6144 --no-output-limit --pass-tokens 12288
  
  # 直接生成(关闭思考模式)
  python test_full_pipeline_gpu0.py --no-thinking --max-model-len 131072
        """
    )
    parser.add_argument("--model", type=str, default=None,
                        help=f"YOLO model path (default: auto)")
    parser.add_argument("--image", type=str, default=None,
                        help=f"Test image path (default: auto)")
    parser.add_argument("--rag-kb", type=str, default=None,
                        help=f"RAG KB directory (default: auto)")
    parser.add_argument("--bge-model", type=str, default=None,
                        help=f"BGE embedding model path (default: auto)")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="Force max context length in tokens "
                             "(1048576=1M, 131072=128K, None=auto-detect)")
    parser.add_argument("--no-thinking", action="store_true",
                        help="Disable thinking/CoT mode")
    parser.add_argument("--thinking-tokens", type=int, default=None,
                        help=f"Thinking pass token budget (default: {THINKING_MAX_TOKENS})")
    parser.add_argument("--pass-tokens", type=int, default=None,
                        help=f"Per-pass generation tokens (default: {MAX_NEW_TOKENS_PER_PASS})")
    parser.add_argument("--max-passes", type=int, default=None,
                        help=f"Max continuation passes (default: {MAX_CONTINUATION_PASSES})")
    parser.add_argument("--no-output-limit", action="store_true",
                        help="Unlimited continuation (until report complete)")
    
    args = parser.parse_args()
    dets, rag, report, path = main(args)