"""Full Pipeline Test — Auto GPU Preselection | 128K Native Context | Unlimited Output | v8

Pipeline:
  YOLO11l (refine2/headonly) → structured detections
  → RAG (BM25+Qwen3-Embedding-4B+qwen3-reranker-4B) → Qwen3.5-4B medical report

Defaults (all max):
  --max-model-len 131072 (128K, well within Qwen3.5-4B native 256K)
  --pass-tokens 16384 (VRAM-safe per-pass, total UNLIMITED via continuation)
  --no-output-limit (default ON, auto-continuation ~999 passes)

GPU Preselection: Before any torch import, checks nvidia-smi and sets CUDA_VISIBLE_DEVICES.
  If GPU0 busy → auto-select GPU1. Both busy → GPU0 with reduced context.

v8 changes:
  - Random image selection from valid/images/ directory (1 random per test)
  - Real date format in report header (YYYY年MM月DD日)
  - Removed 设备型号/阅片医师 fields from report
  - Strengthened 鉴别诊断 table rules (mandatory disease names, ≥8 rows)
  - Faster thinking (default 5120t, CLI --thinking-tokens for override)
  - [文X] format enforcement (no space) + checker accepts both [文1] and [文 1]
  - Anti-empty sub-section rules strengthened
  - VRAM-safe cap raised 16K→28K
  - English stripping less aggressive (CJK-aware)
  - MinerU2.5 path added for future document parsing integration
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
DEFAULT_TEST_IMAGE = str(PROJECT_ROOT / "datasets/rf_detr_pneupos_weaksmall1024_20260429_from_r14best_r15_subset_t6000_v0_te0_p0_82_s4292/valid")
DEFAULT_RAG_KB_DIR = str(PROJECT_ROOT / "knowledge/unified_pneumonia_rag_v3_20260522")
DEFAULT_EMBED_MODEL_PATH = os.environ.get("EMBED_MODEL_PATH", r"E:\Qwen3-Embedding-4B")
DEFAULT_RERANKER_MODEL_PATH = os.environ.get("RERANKER_MODEL_PATH", r"E:\qwen3-reranker-4B")
DISABLE_RERANKER = False  # Using embedding cosine similarity (no classification head needed)
DEFAULT_QWEN_MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", r"E:\Qwen3.5-4B")
DEFAULT_MINERU_MODEL_PATH = os.environ.get("MINERU_MODEL_PATH", r"E:\MinerU2.5-Pro-2605-1.2B")

# ================================================================
# GPU preselection — must run BEFORE any torch import
# If GPU0 is busy training, force CUDA_VISIBLE_DEVICES to use GPU1
# ================================================================
def _preselect_gpu_for_pipeline():
    """Check GPU availability via nvidia-smi and set CUDA_VISIBLE_DEVICES.
    Must be called before any torch import so torch sees the correct devices.
    Returns the preselected GPU index (0 or 1)."""
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu --format=csv,noheader",
            shell=True, encoding="utf-8", timeout=10)
        gpus = []
        for line in out.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 4:
                idx = int(parts[0])
                free_mb = float(parts[1].replace('MiB','').replace('MB','').strip())
                total_mb = float(parts[2].replace('MiB','').replace('MB','').strip())
                util = int(parts[3].replace('%','').strip())
                gpus.append({"idx": idx, "free_mb": free_mb, "total_mb": total_mb, "util": util})

        MODEL_NEED_MB = 9000
        KV_NEED_MB = 3500
        TOTAL_NEED_MB = MODEL_NEED_MB + KV_NEED_MB

        print(f"\n[GPU PRESELECT] Checking GPUs via nvidia-smi...")
        for g in gpus:
            enough_vram = g["free_mb"] > TOTAL_NEED_MB
            enough_util = g["util"] < 70
            usable = enough_vram and enough_util
            reason = ""
            if not enough_vram:
                reason = f" (need >{TOTAL_NEED_MB}MiB, have {g['free_mb']:.0f}MiB)"
            if not enough_util:
                reason += f" (util {g['util']}% > 70%)"
            print(f"  GPU{g['idx']}: {g['free_mb']:.0f}/{g['total_mb']:.0f}MiB free, util={g['util']}% {'✓' if usable else '✗'+reason}")

        for g in sorted(gpus, key=lambda x: x["idx"]):
            if g["free_mb"] > TOTAL_NEED_MB and g["util"] < 70:
                os.environ['CUDA_VISIBLE_DEVICES'] = str(g["idx"])
                print(f"  → Selected GPU{g['idx']} (CUDA_VISIBLE_DEVICES={g['idx']})")
                return g["idx"]

        # Fallback: try any GPU with util < 50% even if VRAM is tight
        for g in sorted(gpus, key=lambda x: -x["free_mb"]):
            if g["util"] < 50:
                os.environ['CUDA_VISIBLE_DEVICES'] = str(g["idx"])
                print(f"  → Fallback GPU{g['idx']} (low util={g['util']}%, VRAM={g['free_mb']:.0f}MiB)")
                return g["idx"]

        print(f"  ⚠ All GPUs busy! Using GPU0 with reduced context.")
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        return 0
    except Exception as e:
        print(f"  GPU preselection error: {e}, using default")
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        return 0

PRESELECTED_GPU = _preselect_gpu_for_pipeline()
print(f"  CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', 'NOT SET')}\n")

PATIENT_INFO = {
    "name": "朱晓", "age": 43, "gender": "男",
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
THINKING_MAX_TOKENS = 5120          # 5K deep CoT (fast, sufficient for 5-step reasoning)
USER_MAX_MODEL_LEN = 262144         # 256K native context (Qwen3.5-4B supports this!)
NO_OUTPUT_LIMIT = True              # default unlimited
UNLIMITED_TOTAL_BUDGET = 262144     # 256K tokens total budget (single generate max_new_tokens)

SECTION_MIN_CHARS = {
    "影像所见": 500, "诊断印象": 180, "鉴别诊断": 400,
    "证据": 180, "局限性": 200, "建议": 200, "参考文献": 250,
}


def _detect_gpus():
    """Detect all available GPUs using nvidia-smi + torch. Never fallback to CPU."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "NO CUDA GPUs detected! This pipeline requires GPU. "
            "Cannot run on CPU — inference would be impractically slow."
        )
    gpus = []
    total_vram_gb = 0
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader",
            shell=True, encoding="utf-8", timeout=10)
        for line in out.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                idx = int(parts[0])
                name = parts[1].strip()
                vram_mb = float(parts[2].replace('MiB','').replace('MB','').strip())
                vram_gb = vram_mb / 1024
                total_vram_gb += vram_gb
                gpus.append({"index": idx, "name": name, "vram_gb": round(vram_gb, 1)})
    except Exception as e:
        print(f"  nvidia-smi fallback: {e}, using torch.cuda")
        n_gpu = torch.cuda.device_count()
        for i in range(n_gpu):
            name = torch.cuda.get_device_name(i)
            vram_gb = torch.cuda.get_device_properties(i).total_memory / 1024**3
            total_vram_gb += vram_gb
            gpus.append({"index": i, "name": name, "vram_gb": round(vram_gb, 1)})
    if not gpus:
        raise RuntimeError("No GPUs found via nvidia-smi or torch.cuda!")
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
    print(f"MULTI-GPU VRAM ANALYSIS (Qwen3.5-4B, best single-GPU)")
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

def _filter_thinking_chinese_only(text):
    """Strip English meta-thinking lines, keep only Chinese structured output.
    
    Removes:
      - Lines with >60% ASCII/English characters
      - Lines starting with English meta-tags ('Thinking Process:', 'Analyze', etc.)
      - 'response', 'assistant', 'user', 'thinking' standalone lines
    Keeps:
      - Lines containing Chinese characters
      - Structured headers like ═══ 第1步 ═══
    """
    import unicodedata
    clean_lines = []
    english_meta_patterns = [
        r'^[\s]*thinking\s*process', r'^[\s]*analyze', r'^[\s]*step\s*\d',
        r'^[\s]*let\s+me', r'^[\s]*let\'?s', r'^[\s]*wait', r'^[\s]*okay',
        r'^[\s]*drafting', r'^[\s]*note', r'^[\s]*check', r'^[\s]*correction',
        r'^[\s]*final', r'^[\s]*constraint', r'^[\s]*actually', r'^[\s]*self',
        r'^[\s]*input', r'^[\s]*citation', r'^[\s]*format', r'^[\s]*assistant',
        r'^[\s]*user\s*$', r'^[\s]*response\s*$', r'^[\s]*thinking\s*$',
    ]
    
    for line in text.split('\n'):
        stripped = line.strip()
        if not stripped:
            clean_lines.append('')
            continue
        
        # Always keep headers
        if '═══' in stripped and '第' in stripped:
            clean_lines.append(line)
            continue
        
        # Count Chinese vs English chars
        chinese_chars = sum(1 for c in stripped if '\u4e00' <= c <= '\u9fff' or '\u3400' <= c <= '\u4dbf')
        ascii_chars = sum(1 for c in stripped if ord(c) < 128 and c.isalpha())
        total_alpha = chinese_chars + ascii_chars
        
        # Skip if English meta patterns match
        if any(re.search(p, stripped, re.IGNORECASE) for p in english_meta_patterns):
            continue
        
        # Skip if line is all English (no Chinese) and has alpha chars
        if chinese_chars == 0 and ascii_chars > 0:
            continue
        
        # Skip if >50% English (but has some Chinese)
        if total_alpha > 0 and ascii_chars / max(total_alpha, 1) > 0.45:
            continue
        
        clean_lines.append(line)
    
    result = '\n'.join(clean_lines)
    result = re.sub(r'\n{3,}', '\n\n', result)
    return result.strip()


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

以资深放射科主任医师和肺炎专家身份，逐步完成以下五步结构化思考。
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

    return f"""你是资深放射科主任医师和肺炎专家(30年经验)，撰写正式胸部X线结构化诊断报告。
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
  ⚠️ 必须使用Markdown表格，禁止用段落代替表格！
  表格格式（至少10行）:
  | 项目 | 内容 |
  |:---|:---|
  | 姓名 | {{患者名}} |
  | 性别 | 男/女 |
  | 年龄 | {{N}}岁 |
  | 检查日期 | {{今天真实日期，格式：YYYY年M月D日}} |
  | 检查方式 | 胸部正侧位X线平片(数字化DR) |
  | 投照体位 | 后前位(PA)+左侧位 |
  | 临床诊断 | (原申请单诊断) |
  | 临床信息 | (主要症状/体征) |
  | 图像质控(投照位置) | 标准/可接受/欠佳 |
  | 图像质控(曝光条件) | 适中/过曝/欠曝 |
  | 图像质控(吸气深度) | 充分(前肋达第6肋以上)/欠佳 |
  | 图像质控(运动伪影) | 无/轻度/明显 |
  | 既往史 | (无/有)+简要说明 |
  表格后加一行文字说明未提供/待补充项

STEP 2 → ## 二、AI辅助检测结果
  表格每行: 类别|英文|置信度|区域|尺寸|初步形态
  正常区域阴性描述

STEP 3 → ## 三、影像学所见（分4小节，每小节≥120字）
  ⚠️ 每小节至少引用1个[文X]支持诊断描述！
  ### 3.1 肺部
    肺野透亮度/纹理/异常密度影/病灶边界形态/
    磨玻璃影/网格/结节/实变/空洞/钙化/空气支气管征等
    有异常→引用[文X]描述；无异常→"两肺纹理清晰，未见明确实质病变"
  ### 3.2 心脏大血管
    心影形态大小/心胸比率/主动脉结/肺动脉段/
    上纵隔/肺门/血管纹理
    AI检出心脏增大→引用[文X]说明诊断标准和临床意义
  ### 3.3 胸膜与胸腔
    胸膜光滑度/增厚/粘连/钙化/肋膈角/
    积液/气胸征象
  ### 3.4 骨骼与软组织
    肋骨/锁骨/肩胛骨/胸椎/软组织/
    骨质破坏/骨折/肿块

STEP 4 → ## 四、影像诊断印象（≥200字，至少引用2个[文X]）
  ⚠️ 每个诊断必须引用[文X]佐证诊断标准或临床依据！
  分级: 主要诊断(明确)/次要发现(可疑)/不确定(待排)
  每诊断括注(明确|可疑|待排)+引用[文X]

STEP 5 → ## 五、鉴别诊断（≥6行表格，每行≥80字，必须引用[文X]）
  ⚠️ 每行第1列必须是疾病中文全称（如'高血压性心脏病'/'扩张型心肌病'），严禁留空或缩写！
  ⚠️ 必须生成≥8行，每行都填满5列，严禁出现空单元格！
  | 鉴别诊断 | 可能性 | 支持依据(影像·文献) | 不支持依据 | 鉴别方法 |
  |:---|:---|:---|:---|:---|
  | (疾病全称) | 高/中/低 | (影像描述)+[文X] | ... | 心脏超声/胸部CT等 |
  每行必须引用文献[文X]，总计≥6个引用
  所有英文疾病名改为中文: TB→肺结核, CAD→冠心病, COPD→慢阻肺, DCM→扩张型心肌病

STEP 6 → ## 六、证据交叉验证（≥400字，分4独立小节，每小节≥80字）
  ⚠️ 必须分4个独立小节（### 6.1/6.2/6.3/6.4），每个小节≥80字具体内容！
  ### 6.1 AI结果与文献标准对照（≥80字）
  - 逐条列出AI检测结果(注明置信度)，对照RAG文献[文X]的标准定义和诊断阈值
  - 明确标注"一致"/"部分一致"/"不一致"
  - 示例: "AI检出心脏增大(95.6%)与[文X]定义的心胸比>0.5标准一致"
  - 必须写满3行以上内容，禁止仅写"本节略"
  
  ### 6.2 文献支持程度分级评估（≥80字）
  - 强支持(≥3篇一致): 列出具体文献[文X][文Y]和结论
  - 中等支持(1-2篇): 列出并说明局限性
  - 弱支持/缺乏证据: 如实标注"文献证据不足"
  - 必须写满3行以上内容
  
  ### 6.3 信息缺口与矛盾点识别（≥80字）
  - 列出所有"影像/文献/临床"三方不一致之处
  - 示例: "AI高置信度(95.6%)检出心脏增大，但患者43岁无明显心衰症状——需超声确认"
  - 写实际缺口，不要写"无矛盾"一笔带过
  - 必须写满3行以上内容
  
  ### 6.4 证据等级综合评定（≥80字）
  - 整体证据等级: 高/中/低
  - 每项结论的可信度评级
  - 需额外证据弥补的关键缺口

STEP 7 → ## 七、检查局限性（≥300字）
  分4类独立小节（### 7.1/7.2/7.3/7.4），每小节≥60字具体内容
  必须写具体、实际的内容，不要写"无"或"不适用"
  ### 7.1 模态固有局限
  - X线二维投影/组织重叠/分辨率限制
  - 对磨玻璃影、小结节、纵隔病变不敏感
  ### 7.2 X线技术局限
  - 曝光条件/投照体位/吸气深度对图像质量影响
  - 本次检查具体体位(PA+侧位)的覆盖范围说明
  ### 7.3 AI检测技术局限（≥60字，引用[文X]说明AI局限性）
  - 置信度≠确诊(本次最高95.6%，但仅为统计学概率)
  - YOLO11l模型泛化差异: 训练集特征与本次影像的异同[文X]
  - 单次AI检测无时序对比，无法判断进展/稳定
  - 特定类别(结节<5mm/GGO/纵隔肿块)敏感性可能较低
  ### 7.4 信息缺失
  - 无既往胸片对比→无法判断急慢性
  - 无实验室检查(血常规/炎症指标/BNP/心肌酶)
  - 无超声/CT对照确认
  - 无完整病史(仅知姓名/年龄)

STEP 8 → ## 八、临床建议（≥500字，至少引用1个[文X]）
  分三部分，每部分≥150字：
  ### 8.1 进一步检查建议（P0/P1分级）
  - P0紧急（48h内完成）：超声心动图(TTE)测EF值+室壁厚度/心电图(ECG)/胸部CT平扫
  - P1次急（1-2周内）：冠脉CTA排查冠心病/实验室检查(BNP/NT-proBNP/心肌酶谱/cTnI/血常规/电解质/肝肾功能/甲功/血糖血脂)
  - P2择期（1-3月内）：24h动态心电图/心脏MRI(如TTE不明确)/肺功能检测
  - 说明每项检查的临床目的和预期发现
  
  ### 8.2 随访与监测计划
  - 短期（1-3个月）：复查胸片对比心影变化/血压日记(早晚各一次)/体重监测(每周)
  - 中期（3-6个月）：心脏超声复查/评估治疗效果/调整用药方案
  - 长期（每年）：年度体检含心脏超声+心电图/胸片/血液生化全套
  - 紧急就医指征(出现以下任一立即急诊)：
    * 突发胸闷/胸痛/呼吸困难
    * 心悸伴头晕/晕厥
    * 下肢水肿/夜间阵发性呼吸困难/端坐呼吸
    * 血压持续>160/100mmHg
  
  ### 8.3 患者全方位健康指导（≥200字）
  从以下8个维度给出具体可执行的建议：
  **1. 饮食调整（限钠+低脂+高钾镁）**
  - 每日食盐<5g(约一啤酒瓶盖)，减少酱油/味精/咸菜/腌制品
  - 增加富含钾食物：香蕉/土豆/菠菜/番茄/橙子/豆类
  - 增加富含镁食物：坚果/全谷物/深绿叶菜/黑巧克力
  - 限制饱和脂肪及反式脂肪：减少红肉/油炸食品/奶油/糕点
  - 推荐DASH饮食或地中海饮食模式
  **2. 运动康复（循序渐进）**
  - 每周≥150分钟中等强度有氧运动(快走/游泳/骑自行车)
  - 运动前热身5-10分钟/运动后放松拉伸
  - 靶心率=(220-年龄)×60-70%=110-125次/分
  - 避免突然剧烈运动/竞技性运动/憋气用力动作(如举重)
  - 运动中若出现胸闷/头晕/过度疲劳立即停止
  **3. 体重管理**
  - 目标BMI: 18.5-24 kg/m²
  - 腰围目标: 男性<90cm/女性<85cm
  - 每周减重0.5-1kg为宜(如需减重)
  - 记录每周体重变化
  **4. 血压监测与管理**
  - 家庭自测血压：晨起排尿后服药前/睡前各一次
  - 使用经认证的上臂式电子血压计
  - 记录血压日记(日期/时间/收缩压/舒张压/心率)
  - 目标血压<140/90mmHg(如能耐受可<130/80)
  - 血压波动大或持续升高需及时就医调整用药
  **5. 戒烟限酒**
  - 彻底戒烟(包括电子烟)，避免二手烟环境
  - 酒精摄入: 男性<25g乙醇/天(约啤酒750ml/葡萄酒250ml/白酒50ml)
  - 最好完全戒酒(尤其合并高血压/心力衰竭时)
  - 可寻求戒烟门诊帮助(尼古丁替代/药物辅助)
  **6. 心理调适与睡眠管理**
  - 保持情绪稳定，避免焦虑/抑郁/过度紧张
  - 规律作息: 每日睡眠7-8小时/固定就寝和起床时间
  - 睡前避免咖啡因/酒精/剧烈运动/电子屏幕
  - 必要时心理咨询或认知行为治疗
  - 培养放松习惯: 深呼吸/冥想/渐进式肌肉放松
  **7. 用药依从性**
  - 严格遵医嘱用药，不擅自停药/改量/换药
  - 了解药物名称/剂量/用法/常见副作用
  - 设置服药提醒(手机闹钟/药盒)
  - 定期复诊评估药物疗效及不良反应
  - 如需服用NSAIDs(如布洛芬)需咨询医生(可能加重水钠潴留)
  **8. 中医调理（辅助参考）**
  - 情志调养：保持心情舒畅，避免七情过激
  - 适当食疗：山楂/丹参/三七/黄芪等（需在中医师指导下）
  - 穴位保健：内关/神门/足三里/太冲等穴位按摩
  - 注意保暖：避免寒冷刺激诱发血管收缩

STEP 9 → ## 九、参考文献
  从RAG文献选5-10条，格式:
  **序号.** (年份) **标题**
      来源: [来源]
      内容节选: [前300字具体内容]
  必须引用实际RAG内容，不编造。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ FINAL RULES（违反将导致报告不合格）:
1. 第一个输出必须是'## 一、检查信息'，禁止前言/开场白/问候语/翻译表
2. 禁止在##前加#，禁止输出'好的'/'以下是'/'让我'等
3. 禁止输出思考过程/推理链/对话碎片/翻译对照表
4. ⚠️ [文X]引用铁律：三/四/五/六/七/八每章≥1个[文X]，五≥6个，全文≥12个。格式如'与[文3]报道一致'。注意：[文3]不是[文 3]（数字紧接文）
5. 未知/缺失→'未提供'或'待补充'，绝不编造
6. 每章充分展开至指定字数，报告总长>3500字
7. ⚠️ 6.1/6.2/6.3/6.4/7.3/8.1/8.2/8.3每小节≥60字，禁止仅写标题或###后紧跟另一个###而中间无内容
8. 写完即停，不输出'报告完毕'等结尾
9. 若未写完系统自动续写，请尽量一次完成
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
    """Strip English thinking, conversation artifacts, and residual meta-text from report."""
    lines = text.split('\n')
    report_start = -1
    for i, line in enumerate(lines):
        s = line.strip()
        if re.match(r'^#{1,3}\s*一[、,.]\s*检查信息', s):
            report_start = i; break
    if report_start > 0:
        text = '\n'.join(lines[report_start:])

    # Remove conversation artifacts
    conv_end = re.search(
        r'\n\s*(user\s*\n|assistant\s*\n|thinking\s*\n|response\s*\n'
        r'|好的，.*\n|以上是.*\n|报告完毕.*\n| response\s*\n'
        r'|Let me.*\n|Wait,.*\n|Okay[,\.].*\n)',
        text, re.IGNORECASE)
    if conv_end:
        text = text[:conv_end.start()]

    # Fix heading levels
    text = re.sub(r'^#+\s*##\s+', '## ', text, flags=re.MULTILINE)
    text = re.sub(r'^#{4,}\s*', '## ', text, flags=re.MULTILINE)

    # Remove duplicate reference sections
    parts = list(re.finditer(r'##\s+九[、,.]\s*参考', text))
    if len(parts) >= 2:
        text = text[:parts[1].start()]

    # Strip any residual English-only lines at the end
    lines = text.split('\n')
    for i in range(len(lines) - 1, -1, -1):
        s = lines[i].strip()
        if not s:
            continue
        chinese_chars = sum(1 for c in s if '\u4e00' <= c <= '\u9fff')
        ascii_chars = sum(1 for c in s if ord(c) < 128 and c.isalpha())
        if chinese_chars == 0 and ascii_chars > 3:
            lines[i] = ''
            break
        break
    text = '\n'.join(lines)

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
    safe_gen = max(4096, min(safe_gen, 28672))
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
    """Get free VRAM in MB and utilization % for a GPU (uses nvidia-smi)."""
    import torch, subprocess, re
    try:
        out = subprocess.check_output(
            f"nvidia-smi --query-gpu=index,memory.total,memory.free,memory.used,utilization.gpu --format=csv,noheader -i {gpu_index}",
            shell=True, encoding="utf-8", timeout=5)
        parts = out.strip().split(',')
        if len(parts) >= 5:
            total_mb = float(parts[1].strip().replace('MiB','').replace('MB','').strip())
            free_mb = float(parts[2].strip().replace('MiB','').replace('MB','').strip())
            util = int(re.search(r'(\d+)', parts[4].strip()).group(1)) if re.search(r'(\d+)', parts[4].strip()) else 0
            return free_mb, total_mb, util
    except Exception:
        pass
    try:
        total = torch.cuda.get_device_properties(gpu_index).total_memory / 1024**2
        reserved = torch.cuda.memory_reserved(gpu_index) / 1024**2
        return total - reserved, total, 0
    except Exception:
        return 0, 0, 0


def _load_qwen_with_context(tokenizer, max_model_len, vram_analysis):
    import torch
    from transformers import AutoModelForCausalLM

    n_devices = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0) if n_devices > 0 else "UNKNOWN"
    free_mb, total_mb, _ = _get_free_vram_mb(0)
    pct_free = free_mb / total_mb * 100 if total_mb > 0 else 0
    print(f"  GPU0 (visible): {gpu_name[:50]} | {free_mb:.0f}/{total_mb:.0f} MiB free ({pct_free:.0f}%)")
    print(f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','NOT SET')}")

    device_map = {"": 0}
    print(f"\n  SINGLE-GPU: device 0 (preselected via CUDA_VISIBLE_DEVICES)")

    torch.cuda.empty_cache()

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(DEFAULT_QWEN_MODEL_PATH, trust_remote_code=True)
    print(f"  Config: {type(config).__name__}, model_type={config.model_type}")

    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_QWEN_MODEL_PATH,
        config=config,
        device_map=device_map,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    print(f"  Attn: SDPA (flash_sdp={torch.backends.cuda.flash_sdp_enabled()})")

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
    del model, results
    import gc
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return detections


def stage2_rag(detections, rag_kb_dir, embed_model_path, reranker_model_path=None):
    print("\n" + "=" * 70)
    print(f"[STAGE 2/3] RAG Retrieval | KB: {Path(rag_kb_dir).name}")
    print(f"  Method: BM25 coarse + qwen3-reranker-4B fine")
    print("=" * 70)

    # Load KB texts (v3 format)
    with open(os.path.join(rag_kb_dir, "index.pkl"), "rb") as f:
        kb_data = pickle.load(f)

    docs = kb_data.get("docs", [])
    texts = kb_data.get("texts", [])
    if not texts and docs:
        texts = [d.get("text", "") for d in docs]
    print(f"  KB: {len(texts):,} chunks loaded")

    # Build keyword queries from detections
    queries = []
    for d in detections:
        if d.get("name_zh") == "无明显异常": continue
        queries.append(d["name_zh"])
        queries.append(d["name_en"])
    queries.append("胸部X线")
    queries.append("胸片")
    queries.append("chest radiograph")
    queries = list(dict.fromkeys(queries))

    # BM25-like keyword scoring (快速粗筛)
    print(f"  Coarse filtering {len(texts):,} chunks with keywords: {queries}")
    import re
    t0 = time.time()
    scored = []
    keys_lower = [q.lower() for q in queries]
    for idx, text in enumerate(texts):
        text_lower = str(text).lower()[:2000]
        score = sum(1 for k in keys_lower if k in text_lower)
        if score > 0:
            scored.append((score, idx))

    scored.sort(key=lambda x: -x[0])
    top_candidates = scored[:80]
    print(f"    {len(scored)}/{len(texts)} matched, top-{len(top_candidates)} ({(time.time()-t0):.0f}s)")

    if not top_candidates:
        print("    WARNING: no matches, returning empty")
        return []

    # Rerank with qwen3-reranker-4B (embedding cosine similarity, no classification head needed)
    if reranker_model_path and os.path.isdir(reranker_model_path):
        import torch
        from transformers import AutoModel, AutoTokenizer

        print(f"  Loading reranker (embedding mode): qwen3-reranker-4B...")
        t1 = time.time()
        reranker_tok = AutoTokenizer.from_pretrained(reranker_model_path, trust_remote_code=True)
        if reranker_tok.pad_token is None:
            reranker_tok.pad_token = reranker_tok.eos_token
        reranker_model = AutoModel.from_pretrained(
            reranker_model_path, trust_remote_code=True,
            dtype=torch.float16, device_map="cuda:0"
        )
        reranker_model.eval()
        print(f"    Loaded in {time.time()-t1:.0f}s")

        query_str = f"{PATIENT_INFO['name']} {PATIENT_INFO['age']}岁 "
        query_str += " ".join(d.get("name_zh", "") for d in detections if d.get("name_zh") != "无明显异常")
        query_str += " 胸部X线诊断 影像学 临床表现"

        def encode_text(text):
            inputs = reranker_tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda:0")
            with torch.no_grad():
                out = reranker_model(**inputs)
                return out.last_hidden_state.mean(dim=1)

        q_emb = encode_text(query_str)

        print(f"    Reranking {len(top_candidates)} docs by cosine similarity...")
        scores = []
        for _, idx in top_candidates:
            d_text = str(texts[idx])[:800]
            d_emb = encode_text(d_text)
            sim = torch.cosine_similarity(q_emb, d_emb).item()
            scores.append((sim, idx))

        del reranker_model, reranker_tok
        torch.cuda.empty_cache()

        scores.sort(key=lambda x: -x[0])
        top_candidates = [(s, idx) for s, idx in scores[:16]]
        print(f"    Top rerank score: {top_candidates[0][0]:.4f}" if top_candidates else "")
    else:
        print(f"  No reranker, using keyword scores only")

    # Format results
    results = []
    for score, idx in top_candidates[:14]:
        doc = docs[idx] if idx < len(docs) else {}
        chunk_text = str(texts[idx])[:800] if idx < len(texts) else ""
        results.append({
            "title": doc.get("title", f"chunk_{idx}"),
            "content": chunk_text,
            "score": float(score),
            "source": doc.get("source", ""),
            "year": str(doc.get("year", "")),
        })

    print(f"  Final top docs:")
    for r in results[:8]:
        print(f"    [{r['score']:.3f}] [{r['source']}] {r['title'][:80]}")
    return results


def stage3_generate_report(detections, rag_results, vram_analysis, max_model_len):
    print("\n" + "=" * 70)
    print(f"[STAGE 3/3] Qwen3.5-4B Report | Single-GPU (best available)")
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

    # Determine input device for multi-GPU model
    try:
        input_device = model.model.embed_tokens.weight.device
    except Exception:
        input_device = next(model.parameters()).device
    print(f"  Input device: {input_device} (embedding layer)")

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
                "\n═══════════════════════════════════════"
                "\n🚫 绝对禁令（违反即为不合格输出，导致诊断报告无效）:"
                "\n1. 推理全程使用中文。允许标准医学术语缩写(AI/CT/MRI/DR/PA/X线/DL/ROC/AUC/NPV/PPV等)，禁止完整英文句子"
                "\n2. 禁止'Thinking Process'/'Analyze'/'Step 1:'/'Let me'/'Wait'/'Okay'/'Drafting'等英文思考碎片"
                "\n3. 禁止分析'这个请求是什么'/'我需要做什么'/'禁止英文够不够严格'等元推理——直接输出影像诊断内容"
                "\n4. 禁止用英文序号(1. 2. 3.)——必须用中文序号(1.1 1.2 一、二、)"
                "\n5. ⚠️ 严禁输出英文术语翻译对照表！严禁'AI→人工智能/CT→计算机断层扫描/MRI→磁共振'等逐词对照！严禁讨论如何使用英文缩写！"
                "\n═══════════════════════════════════════"
                "\n✅ 必须遵守的好输出规范:"
                "\n1. 全程中文推理，允许自然嵌入标准缩写(如'AI检出、CT确认、X线表现')，不要翻译缩写"
                "\n2. 直接用'═══ 第1步：影像征象详细解读 ═══'作为各步骤标题"
                "\n3. 所有结论标注依据：影像直接观察/文献证据[文X]/推理判断"
                "\n4. 每步≥8个要点，第1步≥10个要点，第3步≥8个鉴别疾病"
                "\n5. 直接写临床内容如'心影增大，心胸比>0.5'、'右肺中野可见片状实变影[文3]'。注意：[文3]不是[文 3]"
            )},
            {"role": "user", "content": thinking_prompt},
        ]
        think_text = tokenizer.apply_chat_template(think_msgs, tokenize=False, add_generation_prompt=True)
        think_inputs = tokenizer(think_text, return_tensors="pt").to(input_device)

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

        # Filter: strip English meta-thinking, keep only Chinese structured output
        thinking_text = _filter_thinking_chinese_only(thinking_text)
        print(f"    After Chinese filter: {len(thinking_text):,} chars")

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
            "全程使用中文，禁止完整英文句子。允许标准医学术语缩写(如AI/CT/MRI/DR/PA/X线/DL等)，但报告正文必须中文。"
            "推理严密/描述精准/格式规范/循证医学。只基于YOLO检测和RAG文献撰写。"
            "\n═══════════════════════════════════════"
            "\nCRITICAL RULES（违规导致报告不合格）:"
            "\n1. 首字必须是'## 一、检查信息'，禁止前言/问候语/完整英文/翻译对照表"
            "\n2. 禁止输出思考/推理链/Thinking Process/对话碎片/英文句子/翻译对照表"
            "\n3. 必须完成全部9个章节(一至九)，每章充分展开"
            "\n4. 控制每章长度使其均衡(每章500-800字)，确保一次生成功完成全部9章"
            "\n5. ⚠️ [文X]引用铁律：步骤三/四/五/六/七/八每个章节至少1个[文X]，步骤五≥6个，全文≥12个[文X]。格式如'与[文3]报道的0.50阈值一致'。注意：[文3]不是[文 3]（数字紧接文，中间无空格）"
            "\n6. 未知→'未提供'/'待补充'，禁止编造"
            "\n7. 参考文献必须引用RAG文献，带来源+内容节选"
            "\n8. 完成所有9章后立即停止，不要输出'报告完毕'等结尾语"
            "\n9. ##八、临床建议 必须包含8.1检查建议、8.2随访计划、8.3患者全方位健康指导"
            "\n10. ⚠️ 子章节铁律：6.1/6.2/6.3/6.4/7.3/8.1/8.2/8.3每个子章节≥60字(3行以上)，必须有具体医学内容，严禁仅写标题或'本节略'/'参阅上文'"
            "\n11. ⚠️ 严禁###标题后紧跟另一个###标题而中间无内容！每个###小节标题独占一行后，下一行必须是正文正文（非另一个###），否则报告无效！"
            "\n12. ⚠️ 禁止包含'设备型号'/'阅片医师'/'报告医师'字段！表格只保留必要医学信息栏"
            "\n═══════════════════════════════════════"
            "\n⚠️ 完成9章后立即自检：①[文X]≥12个（格式[文3]无空格）？②6.1-6.4/7.3/8.1-8.3均有≥60字？③无###空小节？→不满足则补充缺失内容"
        )},
        {"role": "user", "content": report_prompt},
    ]
    rpt_text = tokenizer.apply_chat_template(report_msgs, tokenize=False, add_generation_prompt=True)
    rpt_inputs = tokenizer(rpt_text, return_tensors="pt").to(input_device)

    input_len = rpt_inputs["input_ids"].shape[-1]
    headroom = max(0, effective_max - input_len - 512)

    # CRITICAL: cap per-pass tokens by context headroom (prevents OOM/silent hangs)
    if vram_safe_per_pass > headroom:
        old = vram_safe_per_pass
        vram_safe_per_pass = max(256, headroom)
        print(f"    ⚠ VRAM-safe ({old:,}t) > context headroom ({headroom:,}t) → capped to {vram_safe_per_pass:,}t")

    prompt_context_needed = input_len + vram_safe_per_pass + 512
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
    # Random image selection if directory is given
    if os.path.isdir(test_image):
        import random as _random
        jpgs = sorted([
            os.path.join(test_image, f) for f in os.listdir(test_image)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
        if jpgs:
            num_pick = 1
            picked = _random.sample(jpgs, num_pick)
            print(f"  Randomly selected 1 image from {len(jpgs)} valid images:")
            print(f"    {os.path.basename(picked[0])}")
            test_image = picked[0]
        else:
            raise FileNotFoundError(f"No images found in {test_image}")
    rag_kb = args.rag_kb or DEFAULT_RAG_KB_DIR
    embed_model = args.embed_model or DEFAULT_EMBED_MODEL_PATH
    reranker_model = None
    if not args.no_rerank and not DISABLE_RERANKER:
        reranker_model = args.reranker_model or DEFAULT_RERANKER_MODEL_PATH

    print("=" * 75)
    print(f"FULL PIPELINE TEST — AUTO MULTI-GPU v6 (Qwen3-Embedding+Reranker)")
    print(f"Patient: {PATIENT_INFO['name']}, {PATIENT_INFO['age']}yo")
    print(f"YOLO: {Path(yolo_model).parent.parent.name}")
    print(f"Image: {Path(test_image).name} | KB: {Path(rag_kb).name}")
    print(f"Context: {user_len or 'auto'} tokens | Thinking: {'ON('+str(THINKING_MAX_TOKENS)+'t)' if ENABLE_THINKING_MODE else 'OFF'}")
    print(f"Generate: VRAM-safe/pass (total {UNLIMITED_TOTAL_BUDGET//1024}K) | Cont: {'UNLIMITED' if NO_OUTPUT_LIMIT else str(MAX_CONTINUATION_PASSES)+'passes'}")
    print(f"Multi-GPU: best-available single GPU | No CPU fallback | Qwen3.5-4B Native 256K")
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
    rag_results = stage2_rag(detections, rag_kb, embed_model, reranker_model)

    # VRAM cleanup before loading Qwen
    import torch
    import gc
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # Stage 3: Report
    final_report, thinking_text, gen_time = stage3_generate_report(
        detections, rag_results, vram_analysis, effective_max)

    # Save two versions:
    # 1) _full.md — preview with YOLO, RAG, Chinese-only COT, full report, refs (调试用)
    # 2) _report.md — formal clean medical report (正式报告，给用户看)
    ctx_str = f"ctx{effective_max//1024}k"
    base_name = (f"medical_report_{PATIENT_INFO['name']}_{ctx_str}_think"
                 f"{THINKING_MAX_TOKENS//1024}k_gen{MAX_NEW_TOKENS_PER_PASS//1024}k"
                 f"_{datetime.now():%Y%m%d_%H%M%S}")
    full_path = OUTPUT_DIR / f"{base_name}_full.md"
    report_path = OUTPUT_DIR / f"{base_name}_report.md"

    refs_section = _build_references_section(rag_results)

    # ---- _full.md: 完整预览版（调试/开发用） ----
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(f"# 胸部X线诊断报告（完整预览版）\n\n")
        f.write(f"**患者**: {PATIENT_INFO['name']} | **年龄**: {PATIENT_INFO['age']}岁\n\n")
        f.write(f"**生成**: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"**模型**: Qwen3.5-4B | Context={effective_max:,}t | "
                f"Thinking={'ON('+str(THINKING_MAX_TOKENS)+'t)' if ENABLE_THINKING_MODE else 'OFF'} | "
                f"Cont={'UNLIMITED' if NO_OUTPUT_LIMIT else str(MAX_CONTINUATION_PASSES)}\n\n---\n\n")
        f.write(f"## YOLO检测结果\n")
        for d in detections:
            f.write(f"- **{d['name_zh']}**({d['name_en']}): conf={d['conf']:.1%}, "
                    f"bbox={d['bbox']}, size={d['size'][0]}x{d['size'][1]}\n")
        f.write(f"\n## RAG文献(top-{min(8,len(rag_results))})\n")
        for i, r in enumerate(rag_results[:8], 1):
            yr = f" ({r.get('year','')})" if r.get('year') else ""
            f.write(f"- [{r['score']:.3f}] [{r['source']}]{yr} {r['title'][:120]}\n")
        if thinking_text and len(thinking_text) > 80:
            f.write(f"\n---\n<details>\n<summary>结构化深度思考（{len(thinking_text)}字符）— 已过滤英文，仅保留中文推理内容</summary>\n\n{thinking_text}\n</details>\n")
        f.write(f"\n---\n## Qwen3.5-4B 诊断报告（完整输出）\n\n{final_report}\n\n---\n")
        f.write(refs_section)

    # ---- _report.md: 正式版（给用户/临床展示） ----
    # Strip any residual English or thinking fragments from final report
    clean_report = final_report
    # Remove English-only lines (lines with <20% CJK chars and 4+ consecutive English letters)
    clean_lines = []
    for line in clean_report.split('\n'):
        cjk_chars = sum(1 for c in line if '\u4e00' <= c <= '\u9fff' or '\u3000' <= c <= '\u303f')
        has_en = bool(re.search(r'[a-zA-Z]{4,}', line))
        if has_en and len(line.strip()) > 0 and cjk_chars < max(1, len(line) * 0.2):
            continue
        clean_lines.append(line)
    clean_report = '\n'.join(clean_lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# 胸部X线诊断报告\n\n")
        f.write(f"**患者姓名**: {PATIENT_INFO['name']} | **性别**: {PATIENT_INFO['gender']} | **年龄**: {PATIENT_INFO['age']}岁\n")
        f.write(f"**报告日期**: {datetime.now():%Y年%m月%d日} | **检查方式**: 胸部正侧位X线平片（数字化DR）\n")
        f.write(f"**AI辅助**: YOLO11l Refine2 + Qwen3.5-4B 智能生成\n\n---\n\n")
        f.write(f"{clean_report}\n\n---\n\n")
        f.write(f"*本报告由AI辅助生成，仅供临床参考，最终诊断以执业医师审核签字为准。*")

    print(f"\n{'='*75}\nPIPELINE COMPLETE")
    print(f"  📋 正式报告: {report_path}")
    print(f"  🔍 完整预览: {full_path}")
    print(f"Report: {len(final_report):,} chars | Time: {gen_time:.0f}s\n{'='*75}")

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

    ref_count = len(re.findall(r'\[文\s*\d+\]', final_report))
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
    parser.add_argument("--embed-model", type=str, help="Embed model path (Qwen3-Embedding-4B)")
    parser.add_argument("--reranker-model", type=str, help="Reranker model path (qwen3-reranker-4B)")
    parser.add_argument("--no-rerank", action="store_true", help="Disable reranking")
    parser.add_argument("--max-model-len", type=int, help="Force context (1048576=1M)")
    parser.add_argument("--no-thinking", action="store_true", help="Disable CoT")
    parser.add_argument("--thinking-tokens", type=int, help="Thinking budget")
    parser.add_argument("--pass-tokens", type=int, help="Tokens per generation pass")
    parser.add_argument("--max-passes", type=int, help="Max continuation passes")
    parser.add_argument("--no-output-limit", action="store_true", help="Unlimited (default ON)")

    args = parser.parse_args()
    dets, rag, report, path = main(args)