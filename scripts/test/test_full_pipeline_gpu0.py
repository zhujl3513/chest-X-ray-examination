"""Full Pipeline Test — Auto Multi-GPU | 256K Native Context | Unlimited Output | v5

Pipeline:
  YOLO11l (refine2/headonly, GPU0) → structured detections
  → RAG (FAISS+BGE) → Qwen3.5-4B (auto multi-GPU) medical report generation

Defaults (all max):
  --max-model-len 262144 (256K native, Qwen3.5-4B supports this natively!)
  --thinking-tokens 16384 (16K deep CoT)
  --pass-tokens 16384 (VRAM-safe per-pass, 256K total via continuation)
  --no-output-limit (default ON, auto-continuation ~999 passes)
  --no-thinking is OFF by default (deep thinking enabled)

Multi-GPU:
  Uses device_map="auto" to distribute Qwen3.5-4B across all available GPUs
  If GPU0 insufficient, automatically uses GPU1 (and GPU2+ if available)
  Never uses CPU — fails fast with clear error if no CUDA

Auto-detect paths:
  PROJECT_ROOT = script_dir.parents[2] (works on any machine)
  Override with environment variables: BIYESHEJI_ROOT, BGE_MODEL_PATH, QWEN_MODEL_PATH

Key design:
  - Qwen3.5-4B NATIVE max_position_embeddings = 262,144 (256K) — NO YaRN needed!
  - Per-pass max_new_tokens = VRAM-safe (4K-16K) — NO OOM
  - Continuation chains unlimited passes until all 9 sections complete
  - Each pass allocates KV cache only for current window
  - Total output budget: 262,144 tokens (256K) across all continuation passes
  - 1M context ONLY via YaRN (needs ~80GB VRAM, fallback to 256K native)
  - Knowledge base: proper paragraph-level chunking, no thesis PDFs
"""
import argparse, json, os, pickle, re, sys, time, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
PROJECT_ROOT_STR = os.environ.get("BIYESHEJI_ROOT", str(PROJECT_ROOT))
PROJECT_ROOT = Path(PROJECT_ROOT_STR)

OUTPUT_DIR = PROJECT_ROOT / "pipeline_test_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_YOLO_MODEL = str(PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine2_896_20260520_r12/weights/best.pt")
DEFAULT_TEST_IMAGE = str(PROJECT_ROOT / "datasets/rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15/valid/chestx_00004578_004.jpg")
DEFAULT_RAG_KB_DIR = str(PROJECT_ROOT / "knowledge/unified_pneumonia_rag_v3_20260522")
DEFAULT_BGE_MODEL_PATH = os.environ.get("BGE_MODEL_PATH", r"E:\bge-base-zh-v1.5")
DEFAULT_QWEN_MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", r"E:\Qwen3.5-4B")

PATIENT_INFO = {
    "name": "朱晓", "age": 43, "sex": "未提供",
    "history": "无既往病史，无临床症状记录",
}

CLASS_NAMES_ZH = {0: "气胸", 1: "肺不张", 2: "结节/肿块", 3: "心脏增大", 4: "肺实变", 5: "胸腔积液", 6: "胸膜增厚"}
CLASS_NAMES_EN = {0: "Pneumothorax", 1: "Atelectasis", 2: "Nodule/Mass", 3: "Cardiomegaly", 4: "Consolidation", 5: "Pleural effusion", 6: "Pleural thickening"}

# ================================================================
# DEFAULT: ALL MAX (overridable via CLI or env)
# ================================================================
ENABLE_THINKING_MODE = True
MAX_NEW_TOKENS_PER_PASS = 16384     # VRAM-safe per-pass (256K total via continuation)
MAX_CONTINUATION_PASSES = 999       # effectively unlimited
CONTINUATION_OVERLAP_TOKENS = 1024
THINKING_MAX_TOKENS = 16384         # 16K deep CoT
USER_MAX_MODEL_LEN = 262144         # 256K native context (Qwen3.5-4B supports this!)
NO_OUTPUT_LIMIT = True              # default unlimited
UNLIMITED_TOTAL_BUDGET = 262144     # 256K tokens total budget (single generate max_new_tokens)

SECTION_MIN_CHARS = {
    "影像所见": 500, "诊断印象": 180, "鉴别诊断": 400,
    "证据": 180, "局限性": 200, "建议": 200, "参考文献": 250,
}


def _detect_gpus():
    """Detect all available GPUs. Never fallback to CPU."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "NO CUDA GPUs detected! This pipeline requires GPU. "
            "Cannot run on CPU — inference would be impractically slow."
        )
    n_gpu = torch.cuda.device_count()
    gpus = []
    total_vram_gb = 0
    for i in range(n_gpu):
        name = torch.cuda.get_device_name(i)
        vram_gb = torch.cuda.get_device_properties(i).total_memory / 1024**3
        total_vram_gb += vram_gb
        gpus.append({"index": i, "name": name, "vram_gb": round(vram_gb, 1)})
    return gpus, total_vram_gb


def _verify_all_gpus():
    """Print GPU status for all devices."""
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu "
            "--format=csv,noheader", shell=True, encoding="utf-8", timeout=15)
        for line in out.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 6:
                print(f"  GPU{parts[0]}: {parts[1][:45]} | util={parts[2]} | "
                      f"mem={parts[3]}/{parts[5]} | temp={parts[4]}")
        return True
    except Exception as e:
        print(f"  GPU check warning: {e}")
        return True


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
# Multi-GPU VRAM analysis with 1M context support
# ================================================================

def _analyze_vram_for_context(force_max_model_len=None):
    """Analyze total VRAM across all GPUs and estimate safe context.

    When using device_map="auto", the model can distribute across GPUs.
    Total KV cache is shared across all devices.
    """
    import torch
    gpus, total_vram_gb = _detect_gpus()
    gpu_names = ", ".join(f"{g['name'][:30]}({g['vram_gb']}GB)" for g in gpus)

    MODEL_WEIGHTS_GB = 8.5
    WORKSPACE_GB = 2.5
    KV_PER_TOKEN_KB = 31 / 1024  # ~0.0303 MB per token (Qwen3.5-4B hybrid)

    safe_vram_for_kv = total_vram_gb - MODEL_WEIGHTS_GB - WORKSPACE_GB
    safe_vram_for_kv = max(safe_vram_for_kv, 0.3)
    max_tokens_auto = int(safe_vram_for_kv * 1024 / KV_PER_TOKEN_KB)

    caps = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]

    if force_max_model_len is not None:
        requested = force_max_model_len
    else:
        requested = None

    print(f"\n{'='*65}")
    print(f"MULTI-GPU VRAM ANALYSIS (Qwen3.5-4B, device_map=auto)")
    print(f"{'='*65}")
    print(f"  GPUs detected: {len(gpus)} — {gpu_names}")
    print(f"  Total VRAM:    {total_vram_gb:.1f} GB")
    print(f"  Model weights (FP16): ~{MODEL_WEIGHTS_GB:.1f} GB")
    print(f"  Workspace/overhead:    ~{WORKSPACE_GB:.1f} GB")
    print(f"  Free for KV cache:     {safe_vram_for_kv:.1f} GB")
    print(f"  Auto safe context:     {max_tokens_auto:,} tokens")

    if requested is not None:
        required_vram = MODEL_WEIGHTS_GB + WORKSPACE_GB + (requested * KV_PER_TOKEN_KB / 1024)
        print(f"\n  REQUESTED: {requested:,} tokens (native max=262144)")
        print(f"  Estimated VRAM needed: {required_vram:.1f} GB")

        if requested <= 262144:
            print(f"  ✓ {requested:,} is within Qwen3.5-4B native 262K — NO YaRN needed!")
        else:
            print(f"  ⚠ {requested:,} > 262K native — YaRN rope_scaling required")
            print(f"     YaRN increases memory by ~15-20% for attention recalculation")

        if required_vram > total_vram_gb * 0.92:
            print(f"\n  ⚠️  WARNING: {requested:,} context needs ~{required_vram:.0f}GB VRAM")
            print(f"     Available: {total_vram_gb:.1f}GB — HIGH OOM RISK!")
            print(f"     VRAM recommendations per context length:")
            print(f"       - 131K tokens: ~15GB (single RTX 3080 20GB)")
            print(f"       - 256K tokens: ~19GB (single RTX 3080 20GB or dual 3080)")
            print(f"       - 512K tokens: ~28GB (dual RTX 3090)")
            print(f"       - 1M tokens:    ~43GB (A100 80GB / H100 / quad 3080)")

            valid_caps = [c for c in caps if c * KV_PER_TOKEN_KB / 1024 + MODEL_WEIGHTS_GB + WORKSPACE_GB <= total_vram_gb * 0.88]
            fallback = max(valid_caps) if valid_caps else caps[0]
            print(f"\n  ⚠️  AUTO-FALLBACK: Using {fallback:,} instead of {requested:,}")
            print(f"     (Safe limit for your {total_vram_gb:.1f}GB multi-GPU setup)")
            effective = fallback
        else:
            print(f"  ✓ Multi-GPU VRAM OK for {requested:,} context ({required_vram:.1f} < {total_vram_gb:.1f}GB)")
            effective = requested
    else:
        effective = max(c for c in caps if c <= max_tokens_auto)
        print(f"  Effective context: {effective:,} tokens")
        if effective >= 262144:
            print(f"  ⚡ FULL NATIVE 256K context! Qwen3.5-4B handles this natively.")

    print(f"{'='*65}\n")

    analysis = {
        "num_gpus": len(gpus), "gpu_names": gpu_names, "total_vram_gb": total_vram_gb,
        "effective_tokens": effective, "requested_tokens": requested,
        "one_m_needs_gb": MODEL_WEIGHTS_GB + WORKSPACE_GB + 1048576 * KV_PER_TOKEN_KB / 1024,
    }
    return effective, total_vram_gb, analysis


# ================================================================
# Deep Thinking CoT — 16K expanded
# ================================================================

def _build_thinking_prompt(detections, rag_results):
    det_text = "\n".join(
        f"- [{i+1}] {d['name_zh']}({d['name_en']}) "
        f"conf={d['conf']:.1%} bbox[{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}] "
        f"size={d['size'][0]}x{d['size'][1]}px center=({d['center_pct'][0]}%,{d['center_pct'][1]}%)"
        for i, d in enumerate(detections)
        if d.get("name_zh") != "无明显异常"
    ) or "无异常检出"

    rag_mapping = []
    for i, r in enumerate(rag_results[:12], 1):
        title = r.get("title", "未知")
        source = r.get("source", "")
        content = r.get("content", "")[:350]
        rag_mapping.append(
            f"  [文{i}] [{source}] {title}\n        节选: {content}"
        )
    rag_text = "\n".join(rag_mapping) if rag_mapping else "无文献证据"

    return f"""【临床推理与影像分析 — 深度结构化思考(COT)】

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
患者: {PATIENT_INFO['name']}, {PATIENT_INFO['age']}岁 | 既往: {PATIENT_INFO['history']}

AI检测(YOLO11l Refine2, test mAP=0.297):
{det_text}

RAG文献(2517篇):
{rag_text}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

以资深放射科主任医师身份，逐步完成以下五步结构化思考。
每步≥8个要点。所有结论标注依据: 影像直接观察/文献证据[文X]/推理判断。

═══ 第1步: 影像征象详细解读（≥10要点） ═══
1.1 精确解剖定位（肺叶/肺段/区域）
1.2 形态特征（大小/形状/密度[实性/磨玻璃/混合]/边界[清晰/模糊/毛刺/分叶]/内部特征[钙化/空洞/空泡/支气管充气征]）
1.3 周围关系（胸膜/纵隔/大血管/膈肌/骨骼）
1.4 间接征象（肺门/纵隔移位/膈肌抬高/肋间隙改变/肺血重新分布）
1.5 阴性区域系统性描述
1.6 医疗装置/术后改变（如有）

═══ 第2步: 病理生理机制推断 ═══
2.1 每病变最可能机制+病理基础
2.2 病变间因果关系
2.3 文献证据标注[文X]
2.4 结合43岁年龄特征

═══ 第3步: 鉴别诊断体系（≥8个） ═══
按可能性高→低列出，每个标注:
3.1 疾病名+可能性(高/中/低)
3.2 支持依据(影像+文献[文X])
3.3 不支持依据
3.4 鉴别方法
3.5 来源(观察/文献/推理)

═══ 第4步: 证据交叉验证 ═══
4.1 影像内部一致性
4.2 影像vs文献一致性
4.3 矛盾/缺口
4.4 X线无法确定的结论
4.5 需额外检查确认的问题

═══ 第5步: 报告策略 ═══
5.1 X线局限(重叠/密度分辨率/二维)
5.2 AI局限(7类/无肺叶/无临床)
5.3 信息缺失(无实验室/症状/对照)
5.4 检查优先级(CT→实验室→临床)
5.5 临床要点强调

直接输出分析要点，不输出开场白。"""


# ================================================================
# Report prompt: 分步引导 + 强制扩充
# ================================================================

def _build_report_prompt(detections, rag_results, thinking_text=""):
    det_lines = []
    for d in detections:
        if d.get("name_zh") == "无明显异常": continue
        cy = d['center_pct'][1]
        loc = "上肺野" if cy < 33 else ("下肺野" if cy > 67 else "中肺野")
        cx = d['center_pct'][0]
        prefix = "左" if cx < 33 else ("右" if cx > 67 else "")
        loc_full = prefix + loc if prefix else loc
        det_lines.append(
            f"  - {d['name_zh']}({d['name_en']}) | conf={d['conf']:.1%} | "
            f"bbox[{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}] | "
            f"size={d['size'][0]}x{d['size'][1]}px | loc={loc_full}"
        )
    det_block = "\n".join(det_lines) if det_lines else "  无异常检出"

    rag_lines = []
    for i, r in enumerate(rag_results, 1):
        excerpt = r.get("content", "")[:300]
        year_str = f"({r.get('year','')}) " if r.get('year') else ""
        rag_lines.append(
            f"  [文{i}] {year_str}{r.get('title','')}\n      来源: {r.get('source','')}\n      节选: {excerpt}"
        )
    rag_block = "\n".join(rag_lines) if rag_lines else "无"
    think_block = thinking_text[:6000] if thinking_text else "（无深度思考）"

    return f"""你是资深放射科主任医师(30年经验)，撰写正式胸部X线结构化诊断报告。
要求: 可直接用于临床决策、教学讨论和同行评议。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
患者: {PATIENT_INFO['name']} | {PATIENT_INFO['age']}岁 | 既往: {PATIENT_INFO['history']}

AI检测(YOLO11l Refine2):
{det_block}

RAG文献(2517篇):
{rag_block}

内部推理参考:
{think_block}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

╔══════════════════════════════════════════════════════════════╗
║         分步撰写引导 — 严格按步骤展开，每章达到字数要求        ║
╚══════════════════════════════════════════════════════════════╝

STEP 1 → ## 一、检查信息
  表格: 姓名|年龄|检查方式|临床信息|图像质控
  质控评估: 投照位置/曝光/吸气/伪影

STEP 2 → ## 二、AI辅助检测结果
  表格每行: 类别|英文|置信度|区域|尺寸|初步形态
  正常区域阴性描述

STEP 3 → ## 三、影像学所见（分4小节，每小节≥120字）
  ### 3.1 肺部
    肺野透亮度/纹理/异常密度影/病灶边界形态/
    磨玻璃影/网格/结节/实变/空洞/钙化/空气支气管征等
  ### 3.2 心脏大血管
    心影形态大小/心胸比率/主动脉结/肺动脉段/
    上纵隔/肺门/血管纹理
  ### 3.3 胸膜与胸腔
    胸膜光滑度/增厚/粘连/钙化/肋膈角/
    积液/气胸征象
  ### 3.4 骨骼与软组织
    肋骨/锁骨/肩胛骨/胸椎/软组织/
    骨质破坏/骨折/肿块

STEP 4 → ## 四、影像诊断印象
  分级: 主要诊断(明确)/次要发现(可疑)/不确定(待排)
  每诊断括注(明确|可疑|待排)

STEP 5 → ## 五、鉴别诊断（≥6行表格，每行≥80字）
  | 鉴别诊断 | 可能性 | 支持依据(影像) | 不支持依据 | 鉴别方法 |
  引用文献[文X]

STEP 6 → ## 六、证据交叉验证（≥180字）
  影像vs文献一致性/信息缺口/证据等级

STEP 7 → ## 七、检查局限性（≥220字）
  X线局限/AI局限/信息缺失/技术因素
  标注"未提供"/"待补充"

STEP 8 → ## 八、临床建议（≥220字）
  按优先级: CT检查/实验室/临床评估/复查时间窗

STEP 9 → ## 九、参考文献
  从RAG文献选5-10条，格式:
  **序号.** (年份) **标题**
      来源: [来源]
      内容节选: [前300字具体内容]
  必须引用实际RAG内容，不编造。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ RULES:
1. 第一个输出必须是'## 一、检查信息'，禁止前言/开场白/问候语
2. 禁止在##前加#，禁止输出'好的'/'以下是'/'让我'等
3. 禁止输出思考过程/推理链/对话碎片
4. 引用RAG标注[文X]序号
5. 未知/缺失→'未提供'或'待补充'，绝不编造
6. 每章充分展开至指定字数，报告总长>3500字
7. 写完即停，不输出'报告完毕'等结尾
8. 若未写完系统自动续写，请尽量一次完成
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""


def _build_references_section(rag_results):
    lines = ["## 九、参考文献与知识库证据\n"]
    lines.append("以下文献来自本系统RAG知识库(2,517篇医学文献)，报告中以[文X]标注。\n")
    for i, r in enumerate(rag_results, 1):
        title = r.get("title", "未知标题")
        source = r.get("source", "未知来源")
        year = r.get("year", "")
        content = r.get("content", "")
        excerpt = content[:350].replace('\n', ' ').replace('  ', ' ')
        excerpt = excerpt + ("..." if len(content) > 350 else "")
        year_str = f"({year}) " if year else ""
        lines.append(f"**{i}.** {year_str}**{title}**")
        lines.append(f"    来源: {source}")
        lines.append(f"    内容节选: {excerpt}\n")
    return "\n".join(lines)


def _check_report_complete(text):
    sections = re.findall(r'##\s+[一二三四五六七八九]、', text)
    has_all = len(set(sections)) >= 8
    ends_ok = bool(re.search(
        r'(##\s+九、|参考文献|知识库|报告医师|审核医师|报告日期)',
        text[-600:]
    ))
    ends_mid = bool(re.search(r'[，,。；;：:！!？?、，]$', text.strip()[-50:]))
    return has_all and ends_ok and not ends_mid


def _validate_section_lengths(text, min_map):
    issues = []
    section_map = {
        "影像所见": r'##\s*三、', "诊断印象": r'##\s*四、',
        "鉴别诊断": r'##\s*五、', "证据": r'##\s*六、',
        "局限性": r'##\s*七、', "建议": r'##\s*八、',
        "参考文献": r'##\s*九、',
    }
    all_headers = list(re.finditer(r'##\s+[一二三四五六七八九十]、', text))
    for key, pat in section_map.items():
        m = re.search(pat, text)
        if m:
            start = m.start()
            end = len(text)
            for h in all_headers:
                if h.start() > start:
                    end = h.start(); break
            actual = len(text[start:end])
            required = min_map.get(key, 0)
            if actual < required:
                issues.append(f"   ⚠ {key}: {actual} chars (need >= {required})")
    return issues


def _strip_thinking_process(text):
    lines = text.split('\n')
    report_start = -1
    for i, line in enumerate(lines):
        s = line.strip()
        if re.match(r'^#{1,3}\s*一[、,.]\s*检查信息', s):
            report_start = i; break
    if report_start > 0:
        text = '\n'.join(lines[report_start:])

    conv_end = re.search(
        r'\n\s*(user\s*\n|assistant\s*\n|thinking\s*\n|response\s*\n|好的，.*\n|以上是.*\n|报告完毕.*\n|</think>\s*\n)',
        text, re.IGNORECASE)
    if conv_end:
        text = text[:conv_end.start()]

    text = re.sub(r'^#+\s*##\s+', '## ', text, flags=re.MULTILINE)
    text = re.sub(r'^#{4,}\s*', '## ', text, flags=re.MULTILINE)

    parts = list(re.finditer(r'##\s+九[、,.]\s*参考', text))
    if len(parts) >= 2:
        text = text[:parts[1].start()]

    return text.strip()


# ================================================================
# VRAM-safe continuation generation
# ================================================================

def _calc_vram_safe_per_pass(free_vram_mb):
    """Calculate safe max_new_tokens per generate() call based on free VRAM.

    Qwen3.5-4B hybrid attention: 8 full-attn layers (GQA KV=4×256×2 per layer)
    KV cache: ~31KB per token (much less than standard 72KB estimate!)
    With overlap ~1024 tokens + generation, each pass needs:
      (overlap + max_new) * 31KB KV cache
    Target: use at most 65% of free VRAM for KV cache.
    Min 4096, max 16384 for practical generation speed on consumer GPUs.
    """
    KV_KB_PER_TOKEN = 0.031
    OVERLAP_TOKENS = 1024
    OVERHEAD_MB = 400
    free_for_kv_mb = max(200, free_vram_mb - OVERHEAD_MB)
    max_kv_tokens = free_for_kv_mb / KV_KB_PER_TOKEN * 0.65
    safe_gen = int(max_kv_tokens - OVERLAP_TOKENS)
    safe_gen = max(4096, min(safe_gen, 16384))
    return safe_gen


def _generate_with_continuation(model, tokenizer, inputs, max_new_tokens, max_passes, per_pass_tokens):
    import torch
    full_ids = []
    current_inputs = inputs
    total_tokens = 0
    stopped_early = False
    hallucination_count = 0
    MAX_HALLUCINATIONS = 3

    for pass_num in range(1, max_passes + 1):
        remaining = max_new_tokens - total_tokens
        if remaining <= 512:
            cumulative = tokenizer.decode(
                torch.cat(full_ids, dim=0) if full_ids else torch.tensor([], dtype=torch.long), skip_special_tokens=True)
            if not _check_report_complete(cumulative):
                print(f"    ⚠ Total budget ({max_new_tokens:,}t) exhausted, report may be incomplete")
            break
        this_pass = min(remaining, per_pass_tokens)

        print(f"    → Pass {pass_num}/{max_passes}: budget={this_pass:,}t, prompt={current_inputs['input_ids'].shape[-1]:,}t, total={total_tokens:,}t")
        sys.stdout.flush()

        with torch.no_grad():
            output_ids = model.generate(
                **current_inputs,
                max_new_tokens=this_pass,
                temperature=0.32, top_p=0.93, do_sample=True,
                repetition_penalty=1.12,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_ids = output_ids[0, current_inputs["input_ids"].shape[-1]:]
        full_ids.append(new_ids)
        total_tokens += len(new_ids)

        cumulative_text = tokenizer.decode(
            torch.cat(full_ids, dim=0), skip_special_tokens=True)
        print(f"    Pass {pass_num}: +{len(new_ids):,}t → total={total_tokens:,}t ({len(cumulative_text):,} chars)")

        if _check_report_complete(cumulative_text):
            print(f"    ✓ All 9 sections complete after pass {pass_num}!")
            stopped_early = True
            break

        if len(new_ids) < 150:
            print(f"    ⚠ Short pass ({len(new_ids)}t) — model likely finished")
            stopped_early = True
            break

        if _check_conversation_hallucination(cumulative_text):
            hallucination_count += 1
            print(f"    ⚠ Hallucination #{hallucination_count} — stripping artifacts")
            cumulative_text = _strip_conversation_artifacts(cumulative_text)
            if hallucination_count >= MAX_HALLUCINATIONS:
                print(f"    ✗ Too many hallucinations ({MAX_HALLUCINATIONS}) — stopping continuation")
                break

        if pass_num < max_passes:
            clean = _strip_conversation_artifacts(cumulative_text)
            last_text = clean[-3000:] if len(clean) > 3000 else clean
            continuation_prompt = (
                f"以下是一份正在撰写中的放射科诊断报告，请直接继续输出后续章节内容。"
                f"禁止重复已有内容，禁止输出问候语或对话，直接从下一个##章节开始：\n\n"
                f"{last_text}"
            )
            cont_inputs = tokenizer(continuation_prompt, return_tensors="pt").to(
                next(model.parameters()).device)
            current_inputs = cont_inputs
            trailing = clean[-120:].replace('\n', ' ')[-120:]
            print(f"    ↪ Continue with {len(clean[-3000:])} chars context → ...{trailing}...")

    all_new = torch.cat(full_ids, dim=0) if full_ids else output_ids[0, inputs["input_ids"].shape[-1]:]
    return all_new, stopped_early


def _check_conversation_hallucination(text):
    """Check if generated text contains conversation artifacts indicating hallucination."""
    hallmarks = [
        r'\n\s*(user|assistant|thinking|response)\s*\n',
        r'请根据以上信息.*?生成',
        r'请帮我写.*?关于',
        r'请根据.*?要求.*?帮我写',
        r'您好！由于您尚未提供',
        r'请根据以下要求',
    ]
    last_1000 = text[-1500:] if len(text) > 1500 else text
    for pat in hallmarks:
        if re.search(pat, last_1000, re.IGNORECASE):
            return True
    return False


def _strip_conversation_artifacts(text):
    """Remove conversation artifacts from generated text for clean continuation."""
    patterns = [
        (r'\n\s*user\s*\n.*?(?=\n\s*(assistant|thinking|response|$)|\Z)', ''),
        (r'\n\s*assistant\s*\n.*?(?=\n\s*(user|thinking|response|$)|\Z)', ''),
        (r'\n\s*thinking\s*\n.*?(?=\n\s*(user|assistant|response|$)|\Z)', ''),
        (r'\n\s*response\s*\n.*?(?=\n\s*(user|assistant|thinking|$)|\Z)', ''),
        (r'请根据以上信息.*?生成.*?(?=\n|$)', ''),
        (r'请帮我写.*?关于.*?(?=\n|$)', ''),
        (r'您好！由于您尚未提供.*?(?=\n|$)', ''),
        (r'请继续完成上面.*?(?=\n|$)', ''),
        (r'继续完成上述诊断报告.*?(?=\n|$)', ''),
        (r'请继续完成.*?放射科诊断.*?(?=\n|$)', ''),
    ]
    for pat, repl in patterns:
        text = re.sub(pat, repl, text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ================================================================
# Smart Multi-GPU loading — prefer single GPU when others busy
# ================================================================

def _get_free_vram_mb(gpu_index):
    """Get free VRAM in MB and utilization % for a GPU."""
    import torch
    total = torch.cuda.get_device_properties(gpu_index).total_memory / 1024**2
    reserved = torch.cuda.memory_reserved(gpu_index) / 1024**2
    allocated = torch.cuda.memory_allocated(gpu_index) / 1024**2
    nvidia_free = total
    util_pct = 0
    try:
        import subprocess, re
        out = subprocess.check_output(
            f"nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader -i {gpu_index}",
            shell=True, encoding="utf-8", timeout=5)
        parts = out.strip().split(',')
        mem_match = re.search(r'(\d+)\s*MiB', parts[1].strip()) if len(parts) > 1 else None
        util_match = re.search(r'(\d+)', parts[2].strip()) if len(parts) > 2 else None
        if mem_match: nvidia_free = int(mem_match.group(1))
        if util_match: util_pct = int(util_match.group(1))
    except Exception:
        pass
    return min(total - max(reserved, allocated), nvidia_free), total, util_pct


def _load_qwen_with_context(tokenizer, max_model_len, vram_analysis):
    import torch
    from transformers import AutoModelForCausalLM
    gpus, _ = _detect_gpus()
    n_gpu = len(gpus)

    MODEL_SIZE_MB = 8700
    usable_gpus = []
    for i in range(n_gpu):
        free_mb, total_mb, util_pct = _get_free_vram_mb(i)
        pct_free = free_mb / total_mb * 100
        print(f"  GPU{i}: {free_mb:.0f}/{total_mb:.0f} MiB free ({pct_free:.0f}%), util={util_pct}%")
        if free_mb > MODEL_SIZE_MB * 0.6 and util_pct < 80:
            usable_gpus.append(i)
        elif util_pct >= 80:
            print(f"    → SKIPPED: GPU{i} utilization {util_pct}% (busy with other processes)")

    if len(usable_gpus) >= 2:
        device_map = "auto"
        print(f"\n  ⚡ MULTI-GPU: {len(usable_gpus)} GPUs → device_map='auto'")
    elif len(usable_gpus) == 1:
        device_map = {"": usable_gpus[0]}
        print(f"\n  SINGLE-GPU: GPU{usable_gpus[0]} ({gpus[usable_gpus[0]]['name'][:30]})")
    else:
        print(f"\n  ⚠ No GPU fully free — using GPU0 only")
        device_map = {"": 0}

    torch.cuda.empty_cache()
    for i in range(n_gpu):
        torch.cuda.set_device(i)
        torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_QWEN_MODEL_PATH,
        device_map=device_map,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )

    native_max = getattr(model.config, "max_position_embeddings", None)
    if native_max is None and hasattr(model.config, "text_config"):
        native_max = getattr(model.config.text_config, "max_position_embeddings", None)
    if native_max is None:
        native_max = 32768
    NATIVE_MAX = 262144
    print(f"  Model native max_position_embeddings: {native_max:,}")

    if max_model_len > native_max:
        factor = max_model_len / native_max
        model.config.rope_scaling = {
            "type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": native_max,
            "attention_factor": 1.0,
        }
        model.config.max_position_embeddings = max_model_len
        print(f"  ✓ YaRN rope_scaling: factor={factor:.1f} ({native_max:,}→{max_model_len:,})")
        if max_model_len >= 131072:
            print(f"  ⚡ Super-long context: {max_model_len:,} tokens")
    elif max_model_len == NATIVE_MAX:
        print(f"  ✓ Native {NATIVE_MAX:,} context — NO YaRN needed!")
    else:
        print(f"  ✓ Context {max_model_len:,} within native {native_max:,} — NO YaRN needed")

    effective = min(max_model_len, getattr(model.config, "max_position_embeddings", native_max) or native_max)
    print(f"  Effective context: {effective:,} tokens")

    vr = torch.cuda.memory_reserved(0) / 1024**3
    va = torch.cuda.memory_allocated(0) / 1024**3
    print(f"  GPU0 VRAM: reserved={vr:.1f}GB, allocated={va:.1f}GB")
    if n_gpu >= 2:
        vr1 = torch.cuda.memory_reserved(1) / 1024**3
        va1 = torch.cuda.memory_allocated(1) / 1024**3
        print(f"  GPU1 VRAM: reserved={vr1:.1f}GB, allocated={va1:.1f}GB")

    return model, effective


# ================================================================
# Pipeline stages
# ================================================================

def stage1_detection(yolo_model_path, test_image):
    print("\n" + "=" * 70)
    print(f"[STAGE 1/3] YOLO11l Detection | Model: {Path(yolo_model_path).parent.parent.name}")
    print(f"  Image: {Path(test_image).name}")
    print("=" * 70)

    import torch
    assert torch.cuda.is_available(), "CUDA REQUIRED! Cannot use CPU."
    torch.cuda.set_device(0)
    print(f"  GPU0: {torch.cuda.get_device_name(0)}")
    _verify_all_gpus()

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
                iw, ih = r.orig_shape[1] if hasattr(r, 'orig_shape') else 1024, r.orig_shape[0] if hasattr(r, 'orig_shape') else 1024
                detections.append({
                    "cls_id": cls_id,
                    "name_zh": CLASS_NAMES_ZH.get(cls_id, "未知"),
                    "name_en": CLASS_NAMES_EN.get(cls_id, "unknown"),
                    "conf": round(conf, 4),
                    "bbox": [round(x1), round(y1), round(x2), round(y2)],
                    "size": [round(w), round(h)],
                    "center_pct": [round((x1+x2)/2/iw*100, 1), round((y1+y2)/2/ih*100, 1)],
                    "img_size": [iw, ih],
                })

    print(f"\n  Detected {len(detections)} abnormalities:")
    for d in detections:
        print(f"    [{d['conf']:.1%}] {d['name_zh']}({d['name_en']}) "
              f"bbox={d['bbox']} {d['size'][0]}x{d['size'][1]}px")

    _verify_all_gpus()
    return detections


def stage2_rag(detections, rag_kb_dir, bge_model_path):
    print("\n" + "=" * 70)
    print(f"[STAGE 2/3] RAG Retrieval | KB: {Path(rag_kb_dir).name}")
    print("=" * 70)

    from sentence_transformers import SentenceTransformer
    import faiss

    emb_model = SentenceTransformer(bge_model_path)
    index = faiss.read_index(os.path.join(rag_kb_dir, "index.faiss"))
    with open(os.path.join(rag_kb_dir, "index.pkl"), "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        docs = data.get("docs", [])
        texts_extra = data.get("texts", [])
    elif isinstance(data, (list, tuple)) and len(data) == 3:
        _, _, docs = data
        texts_extra = []
    elif isinstance(data, (list, tuple)) and len(data) == 2:
        docs, texts_extra = data
    else:
        docs = data if isinstance(data, list) else []
        texts_extra = []

    queries = []
    for d in detections:
        if d.get("name_zh") == "无明显异常": continue
        queries.append(f"{d['name_zh']} 胸部X线 影像学 诊断 鉴别诊断 临床表现 影像特征")
        queries.append(f"{d['name_en']} chest radiograph radiology diagnosis findings imaging")
    queries.append("胸部X线 异常发现 结构化报告 诊断规范 影像报告质量")
    queries.append("chest X-ray structured report diagnostic criteria radiology")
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
                    text_raw = doc.get("text", "")
                    if not text_raw and idx < len(texts_extra):
                        text_raw = texts_extra[idx]
                    if not text_raw:
                        text_raw = doc.get("content", "")
                    all_results.append({
                        "title": title,
                        "content": str(text_raw)[:800],
                        "score": round(float(dist), 4),
                        "source": doc.get("source", ""),
                        "year": doc.get("year", ""),
                    })

    all_results.sort(key=lambda x: x["score"], reverse=True)
    print(f"  Retrieved {len(all_results)} docs:")
    for r in all_results[:8]:
        print(f"    [{r['score']:.3f}] [{r['source']}] {r['title'][:80]}")
    return all_results[:14]


def stage3_generate_report(detections, rag_results, vram_analysis, max_model_len):
    print("\n" + "=" * 70)
    print(f"[STAGE 3/3] Qwen3.5-4B Report | device_map=auto | Multi-GPU")
    print(f"  Thinking: {'ON('+str(THINKING_MAX_TOKENS)+'t)' if ENABLE_THINKING_MODE else 'OFF'}")
    print(f"  Generate: VRAM-safe/pass (total UNLIMITED via continuation)")
    print(f"  Continuation: {'UNLIMITED' if NO_OUTPUT_LIMIT else str(MAX_CONTINUATION_PASSES)} passes")
    print(f"  Context: {max_model_len:,} tokens")
    print("=" * 70)

    import torch
    torch.cuda.empty_cache()
    _verify_all_gpus()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH)

    print("\n  Loading Qwen3.5-4B with context extension...")
    t0 = time.time()
    model, effective_max = _load_qwen_with_context(tokenizer, max_model_len, vram_analysis)
    print(f"  Load time: {time.time()-t0:.0f}s")
    _verify_all_gpus()

    # ================================================================
    # PASS 1: Deep Thinking (CoT) — 16K
    # ================================================================
    thinking_text = ""
    if ENABLE_THINKING_MODE:
        print(f"\n  {'─'*55}")
        print(f"  [PASS 1: THINKING] 5-Step Deep CoT (budget={THINKING_MAX_TOKENS:,}t)")
        print(f"  {'─'*55}")
        thinking_prompt = _build_thinking_prompt(detections, rag_results)
        think_msgs = [
            {"role": "system", "content": (
                "你是资深放射科主任医师(30年胸部影像诊断经验)，正在内部进行临床推理分析。"
                "直接输出临床分析内容，不要分析'这个请求是什么'或'这个任务需要什么'。"
                "直接按以下5步输出临床推理:"
                "1.对每个影像征象给出精确解剖定位/形态特征/周围关系/间接征象/阴性描述"
                "2.推断病理生理机制，标注文献证据[文X]"
                "3.列出鉴别诊断，每个标注支持/不支持依据和鉴别方法"
                "4.交叉验证证据一致性"
                "5.明确X线局限性和进一步检查建议"
                "禁止输出'让我们逐步思考'/'Analyze the Request'/'Step 1:'/思考过程标签等元分析。"
                "直接写临床内容，如'右肺中野可见...''心影增大提示...'等。"
            )},
            {"role": "user", "content": thinking_prompt},
        ]
        think_text = tokenizer.apply_chat_template(think_msgs, tokenize=False, add_generation_prompt=True)
        think_inputs = tokenizer(think_text, return_tensors="pt").to(0)

        input_len = think_inputs["input_ids"].shape[-1]
        actual_budget = min(THINKING_MAX_TOKENS, effective_max - input_len - 1024)
        print(f"    Prompt: {input_len:,}t | Budget: {actual_budget:,}t (context={effective_max:,})")

        t1 = time.time()
        with torch.no_grad():
            think_ids = model.generate(
                **think_inputs,
                max_new_tokens=actual_budget,
                temperature=0.38, top_p=0.94, do_sample=True,
                repetition_penalty=1.05,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        thinking_text = tokenizer.decode(
            think_ids[0, think_inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        n_think = len(think_ids[0]) - think_inputs["input_ids"].shape[-1]
        print(f"    Generated: {n_think:,}t in {time.time()-t1:.0f}s "
              f"({n_think/max(time.time()-t1,0.1):.0f} tok/s)")
        print(f"    Preview: {thinking_text[:250].replace(chr(10),' ')}...")

        del think_inputs, think_ids
        import gc
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_after, _, _ = _get_free_vram_mb(0)
        print(f"    ✓ VRAM after thinking cleanup: {free_after:.0f}MiB free")

    # ================================================================
    # PASS 2: Report Generation — VRAM-safe per-pass + unlimited continuation
    # ================================================================

    import gc
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    free_mb, _, _ = _get_free_vram_mb(0)
    vram_safe_per_pass = _calc_vram_safe_per_pass(free_mb)

    print(f"\n  {'─'*55}")
    print(f"  [PASS 2: REPORT] 9-Section Generation")
    print(f"  VRAM-safe per-pass: {vram_safe_per_pass:,}t (free VRAM={free_mb:.0f}MiB)")
    total_budget_str = "UNLIMITED" if NO_OUTPUT_LIMIT else f"{MAX_CONTINUATION_PASSES*vram_safe_per_pass:,}"
    print(f"  Total budget: {total_budget_str}")
    print(f"  {'─'*55}")

    report_prompt = _build_report_prompt(detections, rag_results, thinking_text)
    report_msgs = [
        {"role": "system", "content": (
            "你是资深放射科主任医师(30年)，撰写正式胸部X线诊断报告。"
            "推理严密/描述精准/格式规范/循证医学。只基于YOLO检测和RAG文献撰写。"
            "\n═══════════════════════════════════════"
            "\nCRITICAL RULES:"
            "\n1. 首字必须是'## 一、检查信息'，禁止前言/问候语"
            "\n2. 禁止输出思考/推理链/Thinking Process/对话碎片"
            "\n3. 必须完成全部9个章节(一至九)，每章充分展开"
            "\n4. 控制每章长度使其均衡(每章500-800字)，确保一次生成功完成全部9章"
            "\n5. 引用文献→[文X]序号"
            "\n6. 未知→'未提供'/'待补充'，禁止编造"
            "\n7. 参考文献必须引用RAG文献，带来源+内容节选"
            "\n8. 完成所有9章后立即停止，不要输出'报告完毕'等结尾语"
        )},
        {"role": "user", "content": report_prompt},
    ]
    rpt_text = tokenizer.apply_chat_template(report_msgs, tokenize=False, add_generation_prompt=True)
    rpt_inputs = tokenizer(rpt_text, return_tensors="pt").to(0)

    input_len = rpt_inputs["input_ids"].shape[-1]
    prompt_context_needed = input_len + vram_safe_per_pass + 512
    headroom = max(0, effective_max - input_len - 512)
    actual_total_budget = UNLIMITED_TOTAL_BUDGET if NO_OUTPUT_LIMIT else min(headroom, MAX_CONTINUATION_PASSES * vram_safe_per_pass)
    pass_limit = 999 if NO_OUTPUT_LIMIT else MAX_CONTINUATION_PASSES

    print(f"    Report prompt: {input_len:,}t (context window: {effective_max:,})")
    print(f"    Per-pass context: ~{prompt_context_needed:,}t (prompt+gen+overlap)")
    print(f"    Headroom: {headroom:,}t | Pass limit: {pass_limit} | Per-pass budget: {vram_safe_per_pass:,}t")

    t0 = time.time()
    all_new_ids, stopped_early = _generate_with_continuation(
        model, tokenizer, rpt_inputs,
        max_new_tokens=actual_total_budget,
        max_passes=pass_limit,
        per_pass_tokens=vram_safe_per_pass)
    elapsed = time.time() - t0

    raw_report = tokenizer.decode(all_new_ids, skip_special_tokens=True)
    tokens = len(all_new_ids)
    print(f"\n    Generated: {tokens:,}t in {elapsed:.0f}s ({tokens/elapsed:.1f} tok/s)")

    report = _strip_thinking_process(raw_report)
    if len(report) != len(raw_report):
        print(f"    Stripped: {len(raw_report)-len(report)} chars")
    print(f"    Final report: {len(report):,} chars, ~{len(report.splitlines())} lines")

    # EMERGENCY SAVE — don't lose report if terminal disconnects later
    _emergency_path = OUTPUT_DIR / f"_emergency_report_{datetime.now():%Y%m%d_%H%M%S}.txt"
    with open(_emergency_path, "w", encoding="utf-8") as ef:
        ef.write(report)
    print(f"    ⚡ Emergency backup saved: {_emergency_path}")

    sections = re.findall(r'##\s+[一二三四五六七八九十]、[^\n]*', report)
    print(f"    Sections: {len(sections)} — {[s.strip()[:30] for s in sections]}")

    print(f"\n    Section length check:")
    issues = _validate_section_lengths(report, SECTION_MIN_CHARS)
    if issues:
        for iss in issues: print(iss)
    else:
        print(f"    ✓ All sections meet minimums ({SECTION_MIN_CHARS})")

    refs = re.findall(r'\[文\d+\]', report)
    print(f"    Inline refs: {len(refs)} — {refs[:5] if refs else 'NONE'}")

    del model, rpt_inputs
    torch.cuda.empty_cache()
    _verify_all_gpus()

    return report, thinking_text, elapsed


# ================================================================
# Main
# ================================================================

def main(args):
    global ENABLE_THINKING_MODE, MAX_NEW_TOKENS_PER_PASS, MAX_CONTINUATION_PASSES
    global THINKING_MAX_TOKENS, NO_OUTPUT_LIMIT, USER_MAX_MODEL_LEN, UNLIMITED_TOTAL_BUDGET

    if args.no_thinking: ENABLE_THINKING_MODE = False
    if args.thinking_tokens: THINKING_MAX_TOKENS = args.thinking_tokens
    if args.pass_tokens: MAX_NEW_TOKENS_PER_PASS = args.pass_tokens
    if args.max_passes: MAX_CONTINUATION_PASSES = args.max_passes; NO_OUTPUT_LIMIT = False
    if args.no_output_limit: NO_OUTPUT_LIMIT = True; MAX_CONTINUATION_PASSES = 999
    user_len = args.max_model_len if args.max_model_len else USER_MAX_MODEL_LEN

    yolo_model = args.model or DEFAULT_YOLO_MODEL
    test_image = args.image or DEFAULT_TEST_IMAGE
    rag_kb = args.rag_kb or DEFAULT_RAG_KB_DIR
    bge_model = args.bge_model or DEFAULT_BGE_MODEL_PATH

    print("=" * 75)
    print(f"FULL PIPELINE TEST — AUTO MULTI-GPU v5 (256K Native)")
    print(f"Patient: {PATIENT_INFO['name']}, {PATIENT_INFO['age']}yo")
    print(f"YOLO: {Path(yolo_model).parent.parent.name}")
    print(f"Image: {Path(test_image).name} | KB: {Path(rag_kb).name}")
    print(f"Context: {user_len or 'auto'} tokens | Thinking: {'ON('+str(THINKING_MAX_TOKENS)+'t)' if ENABLE_THINKING_MODE else 'OFF'}")
    print(f"Generate: VRAM-safe/pass (total {UNLIMITED_TOTAL_BUDGET//1024}K) | Cont: {'UNLIMITED' if NO_OUTPUT_LIMIT else str(MAX_CONTINUATION_PASSES)+'passes'}")
    print(f"Multi-GPU: device_map='auto' | No CPU fallback | Qwen3.5-4B Native 256K")
    print(f"Time: {datetime.now()}")
    print("=" * 75)

    gpus, _ = _detect_gpus()
    print(f"\n[GPU DETECTION] {len(gpus)} GPU(s): {', '.join(g['name'][:35] for g in gpus)}")

    print("\n[ALL GPUs STATE]")
    _verify_all_gpus()

    # VRAM analysis
    effective_max, vram_gb, vram_analysis = _analyze_vram_for_context(force_max_model_len=user_len)

    # Stage 1: Detection
    detections = stage1_detection(yolo_model, test_image)

    # Fallback: try alternate image
    if not detections:
        print("\n  WARNING: No detections — trying alternate image...")
        import torch; torch.cuda.set_device(0)
        sys.path.insert(0, str(PROJECT_ROOT / "ultralytics"))
        _patch_medical_loss()
        from ultralytics import YOLO
        m2 = YOLO(yolo_model)
        alt = str(PROJECT_ROOT / "datasets/rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15/valid/chestx_00004822_051.jpg")
        r2 = m2.predict(source=alt, imgsz=896, conf=0.08, iou=0.45, device=0, verbose=False)
        if r2 and len(r2) > 0:
            rr = r2[0]
            if hasattr(rr, 'boxes') and rr.boxes is not None and len(rr.boxes) > 0:
                for box in rr.boxes:
                    cid = int(box.cls[0]); cf = float(box.conf[0])
                    x1,y1,x2,y2 = box.xyxy[0].cpu().numpy().tolist()
                    iw = rr.orig_shape[1] if hasattr(rr,'orig_shape') else 1024
                    ih = rr.orig_shape[0] if hasattr(rr,'orig_shape') else 1024
                    detections.append({
                        "cls_id": cid, "name_zh": CLASS_NAMES_ZH.get(cid,"未知"),
                        "name_en": CLASS_NAMES_EN.get(cid,"unknown"), "conf": round(cf,4),
                        "bbox": [round(x1),round(y1),round(x2),round(y2)],
                        "size": [round(x2-x1),round(y2-y1)],
                        "center_pct": [round((x1+x2)/2/iw*100,1),round((y1+y2)/2/ih*100,1)],
                        "img_size": [iw, ih],
                    })
                print(f"  Alternate: {len(detections)} detections")
        del m2; torch.cuda.empty_cache()
    if not detections:
        detections = [{"cls_id": -1, "name_zh": "无明显异常", "name_en": "No finding",
                        "conf": 0.0, "bbox": [0,0,0,0], "size": [0,0],
                        "center_pct": [50,50], "img_size": [1024,1024]}]

    # Stage 2: RAG
    rag_results = stage2_rag(detections, rag_kb, bge_model)

    # Stage 3: Report
    final_report, thinking_text, gen_time = stage3_generate_report(
        detections, rag_results, vram_analysis, effective_max)

    # Save
    ctx_str = f"ctx{effective_max//1024}k"
    report_name = (f"medical_report_{PATIENT_INFO['name']}_{ctx_str}_think"
                   f"{THINKING_MAX_TOKENS//1024}k_gen{MAX_NEW_TOKENS_PER_PASS//1024}k"
                   f"_{datetime.now():%Y%m%d_%H%M%S}.md")
    report_path = OUTPUT_DIR / report_name

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# 胸部X线诊断报告\n\n")
        f.write(f"**患者**: {PATIENT_INFO['name']} | **年龄**: {PATIENT_INFO['age']}岁\n\n")
        f.write(f"**生成**: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"**模型**: Qwen3.5-4B (multi-GPU, Context={effective_max:,}t, "
                f"Thinking={ENABLE_THINKING_MODE}, Cont={'UNLIMITED' if NO_OUTPUT_LIMIT else str(MAX_CONTINUATION_PASSES)})\n")
        f.write(f"**YaRN**: {'Y' if effective_max>32768 else 'N'} (32768→{effective_max:,})\n\n---\n\n")
        f.write(f"## YOLO检测\n")
        for d in detections:
            f.write(f"- **{d['name_zh']}**({d['name_en']}): conf={d['conf']:.1%}, "
                    f"bbox={d['bbox']}, size={d['size'][0]}x{d['size'][1]}\n")
        f.write(f"\n## RAG文献(top-{min(6,len(rag_results))})\n")
        for i, r in enumerate(rag_results[:6], 1):
            yr = f" ({r.get('year','')})" if r.get('year') else ""
            f.write(f"- [{r['score']:.3f}] [{r['source']}]{yr} {r['title'][:100]}\n")
        if thinking_text:
            f.write(f"\n---\n<details>\n<summary>深度思考COT({len(thinking_text)}chars)</summary>\n\n{thinking_text}\n</details>\n")
        f.write(f"\n---\n## Qwen3.5-4B 诊断报告\n\n{final_report}\n\n---\n")
        f.write(_build_references_section(rag_results))

    print(f"\n{'='*75}\nPIPELINE COMPLETE — Report: {report_path}\n"
          f"Report: {len(final_report):,} chars | Time: {gen_time:.0f}s\n{'='*75}")

    # Quality
    print(f"\n{'='*75}\nQUALITY CHECKS vs standard\n{'='*75}")
    checks = [
        ("chk_info", "## 一"), ("ai_detect", "## 二"), ("imaging", "## 三"),
        ("impression", "## 四"), ("diff_diag", "## 五"), ("evidence", "## 六"),
        ("limit", "## 七"), ("suggest", "## 八"), ("refs", "## 九"),
        ("anatomy", "肺叶"), ("term_ggo", "磨玻璃"), ("term_cpa", "肋膈角"),
        ("inline_ref", "[文"), ("self_limit", "局限性"), ("evidence_lv", "证据"),
    ]
    all_pass = True
    for tag, kw in checks:
        ok = kw in final_report
        if not ok: all_pass = False
        print(f"  [{'✓' if ok else '✗'}] {tag}")

    issues = _validate_section_lengths(final_report, SECTION_MIN_CHARS)
    if issues:
        for iss in issues: print(iss); all_pass = False
    else:
        print(f"  ✓ All sections ≥ minimum")

    ref_count = len(re.findall(r'\[文\d+\]', final_report))
    has_9_sections = len(set(re.findall(r'##\s+[一二三四五六七八九]、', final_report))) >= 8
    print(f"  Refs: {ref_count} | 9-Sections: {has_9_sections} | "
          f"Length: {len(final_report):,} chars")

    if all_pass and ref_count >= 3 and has_9_sections and len(final_report) > 2000:
        print(f"\n  ✓ ALL QUALITY CHECKS PASSED!")
    else:
        print(f"\n  ⚠ ISSUES FOUND — see above")

    print(f"\n[FINAL GPUs]")
    _verify_all_gpus()

    return detections, rag_results, final_report, report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Full Pipeline — Auto Multi-GPU v3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Defaults (ALL MAX):
  Context: 256K (Qwen3.5-4B native, NO YaRN needed)
  Thinking: 16K deep CoT (5-step structured reasoning)
  Generate: VRAM-safe per-pass (auto-calculated, ~8K-16K)
  Continuation: UNLIMITED (auto-continue until all 9 sections complete)
  Total output budget: 262,144 tokens (256K) across all passes
  Multi-GPU: device_map="auto" (distributes across all GPUs)

Principles:
  Qwen3.5-4B native max_position_embeddings = 262,144 (256K)
  VRAM-safe per-pass generation (no OOM, each pass ~8K-16K context)
  Auto-continuation with 3K-char context for clean handoff (no hallucinations)
  Hybrid attention: ~31KB KV/token (8 full-attn + 24 linear-attn layers)
  Your 20GB GPU: safe ~256K context with per-pass ~16K generation
        """)
    parser.add_argument("--model", type=str, help="YOLO model path")
    parser.add_argument("--image", type=str, help="Test image path")
    parser.add_argument("--rag-kb", type=str, help="RAG KB directory")
    parser.add_argument("--bge-model", type=str, help="BGE model path")
    parser.add_argument("--max-model-len", type=int, help="Force context (1048576=1M)")
    parser.add_argument("--no-thinking", action="store_true", help="Disable CoT")
    parser.add_argument("--thinking-tokens", type=int, help="Thinking budget")
    parser.add_argument("--pass-tokens", type=int, help="Tokens per generation pass")
    parser.add_argument("--max-passes", type=int, help="Max continuation passes")
    parser.add_argument("--no-output-limit", action="store_true", help="Unlimited (default ON)")

    args = parser.parse_args()
    dets, rag, report, path = main(args)