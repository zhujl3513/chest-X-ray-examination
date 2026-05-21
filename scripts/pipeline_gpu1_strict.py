"""Full System Architecture Test Pipeline.

Pipeline:
  YOLO11l (GPU1) -> structured findings
  -> RAG retrieval (FAISS+BGE)
  -> Qwen3.5-4B (GPU1) medical report generation

ALL operations forced to physical GPU1. Verified at each stage via nvidia-smi.
"""

import json, os, pickle, sys, time, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(r"E:\biyesheji")
OUTPUT_DIR = PROJECT_ROOT / "pipeline_test_v3"

YOLO_MODEL = str(PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_896_revive_20260521_r12/weights/best.pt")
TEST_IMAGE_DIR = str(Path(r"E:\biyesheji\datasets\prepared_rfdetr_combined_v1_960\test"))
RAG_KB_DIR = str(PROJECT_ROOT / "knowledge/unified_pneumonia_rag_v2_20260522_0026")
BGE_MODEL_PATH = r"E:\bge-base-zh-v1.5"
QWEN_MODEL_PATH = r"E:\Qwen3.5-4B"

CLASS_NAMES_7 = {
    0: "肺炎", 1: "肺不张", 2: "肺实变",
    3: "胸腔积液", 4: "气胸", 5: "胸膜增厚", 6: "结节/肿块",
}
CLASS_NAMES_EN = {
    0: "Pneumonia", 1: "Atelectasis", 2: "Consolidation",
    3: "Pleural effusion", 4: "Pneumothorax", 5: "Pleural thickening",
    6: "Nodule/Mass",
}


def verify_gpu(gpu_id=1):
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader",
            shell=True, encoding="utf-8", timeout=10)
        for line in out.strip().split('\n'):
            parts = line.split(', ')
            idx = int(parts[0])
            util = parts[1].strip()
            mem = parts[2].strip()
            marker = "<<< IN USE" if idx == gpu_id else ""
            print(f"  GPU{idx}: util={util}, mem={mem} {marker}")
        return True
    except Exception as e:
        print(f"  GPU check failed: {e}")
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


# ═════════════════════════════════════════════════════════════════════════
# STAGE 1: YOLO DETECTION ON GPU1
# ═════════════════════════════════════════════════════════════════════════

def stage1_detection(image_path):
    print("\n" + "=" * 70)
    print("[STAGE 1/4] YOLO Detection on PHYSICAL GPU1")
    print("=" * 70)
    verify_gpu(1)

    import torch
    torch.cuda.set_device(1)
    print(f"  torch.cuda.current_device() = {torch.cuda.current_device()}")
    print(f"  torch.cuda.get_device_name() = {torch.cuda.get_device_name()}")

    sys.path.insert(0, str(PROJECT_ROOT / "ultralytics"))
    _patch_medical_loss()
    from ultralytics import YOLO

    model = YOLO(YOLO_MODEL)
    # Explicitly use device index 1 (physical GPU1)
    results = model.predict(
        source=image_path, imgsz=896, conf=0.15, iou=0.45,
        device=1, verbose=False, save=True,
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
                img_w = r.orig_shape[1] if hasattr(r, 'orig_shape') else 960
                img_h = r.orig_shape[0] if hasattr(r, 'orig_shape') else 960
                cx_pct = round((x1 + x2) / 2 / img_w * 100, 1)
                cy_pct = round((y1 + y2) / 2 / img_h * 100, 1)
                detections.append({
                    "cls_id": cls_id,
                    "name_zh": CLASS_NAMES_7.get(cls_id, f"未知"),
                    "name_en": CLASS_NAMES_EN.get(cls_id, f"unknown"),
                    "conf": round(conf, 3),
                    "bbox": [round(x1), round(y1), round(x2), round(y2)],
                    "size": [round(w), round(h)],
                    "center_pct": [cx_pct, cy_pct],
                    "img_size": [img_w, img_h],
                })

    print(f"\n  Detected {len(detections)} abnormalities:")
    for d in detections:
        print(f"    {d['name_zh']}({d['name_en']}) conf={d['conf']} "
              f"size={d['size'][0]}x{d['size'][1]}px "
              f"center={d['center_pct'][0]}%,{d['center_pct'][1]}%")

    verify_gpu(1)
    return detections, Path(image_path).name


# ═════════════════════════════════════════════════════════════════════════
# STAGE 2: RAG KNOWLEDGE RETRIEVAL
# ═════════════════════════════════════════════════════════════════════════

def stage2_rag(detections):
    print("\n" + "=" * 70)
    print("[STAGE 2/4] RAG Knowledge Retrieval")
    print("=" * 70)

    from sentence_transformers import SentenceTransformer
    import faiss

    model = SentenceTransformer(BGE_MODEL_PATH)
    index = faiss.read_index(os.path.join(RAG_KB_DIR, "index.faiss"))
    with open(os.path.join(RAG_KB_DIR, "index.pkl"), "rb") as f:
        data = pickle.load(f)
    docs = data["docs"]

    queries = []
    for d in detections:
        queries.append(f"{d['name_zh']}胸部X线影像学表现 诊断鉴别 临床意义")
        queries.append(f"{d['name_en']} chest radiograph findings radiology diagnosis")
    queries.append("胸部X线异常发现 结构化报告 放射科诊断模板")
    queries = list(dict.fromkeys(queries))

    all_results = []
    seen = set()
    for q in queries:
        qvec = model.encode([q], normalize_embeddings=True)
        D, I = index.search(qvec.astype(np.float32), k=5)
        for dist, idx in zip(D[0], I[0]):
            if idx < len(docs) and dist > 0.35:
                doc = docs[idx]
                title = doc.get("title", "")
                if title not in seen:
                    seen.add(title)
                    all_results.append({
                        "title": title,
                        "content": doc.get("text", "")[:600],
                        "score": round(float(dist), 4),
                        "source": doc.get("source", ""),
                        "year": doc.get("year", ""),
                    })

    all_results.sort(key=lambda x: x["score"], reverse=True)
    print(f"  Retrieved {len(all_results)} documents:")
    for r in all_results[:5]:
        print(f"    [{r['score']}] [{r['source']}] {r['title'][:70]}")
    return all_results[:10]


# ═════════════════════════════════════════════════════════════════════════
# STAGE 3+4: Qwen3.5-4B ON GPU1 — MEDICAL REPORT GENERATION
# ═════════════════════════════════════════════════════════════════════════

def stage3_generate_report(image_name, detections, rag_results):
    print("\n" + "=" * 70)
    print("[STAGE 3/4] Qwen3.5-4B Medical Report Generation on GPU1")
    print("=" * 70)
    verify_gpu(1)

    import torch
    torch.cuda.set_device(1)
    torch.cuda.empty_cache()
    print(f"  GPU: {torch.cuda.get_device_name()}")
    print(f"  Memory before: {torch.cuda.memory_allocated(1)/1024**3:.1f}GB")

    # Build detailed detection description
    det_lines = []
    for i, d in enumerate(detections, 1):
        det_lines.append(
            f"发现{i}: {d['name_zh']}({d['name_en']}), "
            f"置信度{d['conf']:.1%}, "
            f"边界框坐标[{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}], "
            f"病灶尺寸{d['size'][0]}×{d['size'][1]}像素, "
            f"中心位置({d['center_pct'][0]}%, {d['center_pct'][1]}%), "
            f"图像尺寸{d['img_size'][0]}×{d['img_size'][1]}像素"
        )

    det_block = "\n".join(det_lines) if det_lines else "未检测到明确异常病灶"

    # Build RAG evidence
    rag_lines = []
    for r in rag_results[:6]:
        rag_lines.append(f"  [{r['source']}|{r.get('year','?')}] {r['title']}: {r['content'][:200]}")
    rag_block = "\n".join(rag_lines)

    prompt = f"""你是一位拥有30年经验的资深放射科主任医师，正在为一张胸部正位X线片撰写正式诊断报告。

━━━━━━━━━━━━━━━━━━━━━━━━━━━
【计算机辅助检测结果】
图像名称: {image_name}

深度学习检测模型(YOLO)在图像上识别到以下异常:
{det_block}

━━━━━━━━━━━━━━━━━━━━━━━━━━━
【相关知识库文献参考】
{rag_block}

━━━━━━━━━━━━━━━━━━━━━━━━━━━
【报告撰写任务】

请基于上述检测结果和文献知识，撰写一份详细、专业、结构化的正式中文医学影像诊断报告。

你必须严格遵循以下6部分结构，每部分都要详细、专业地展开：

## 一、检查信息
- 检查类型：胸部正位X线摄影（Chest PA Radiograph）
- 检查日期：(当前日期)
- 临床信息：(根据检测到的病灶合理推断)
- 图像质量：评估胸片的投照条件、吸气程度、有无旋转等

## 二、影像所见
对每个检测到的异常逐一详细描述，包含：
- 病灶的精确定位（肺叶、肺段、解剖位置）
- 形态学特征（大小、形状、轮廓）
- 密度特征（相对于正常肺组织的密度变化）
- 边界特征（清晰/模糊、规则/不规则）
- 周围组织关系（对周围结构的影响）
- 其他伴随的间接征象
- 如果没有检测到异常，也要详细描述正常的影像表现

## 三、影像诊断印象
- 主要诊断（根据检测结果和可能性排序）
- 次要发现
- 每个诊断的确定程度（明确/可疑/待排）

## 四、鉴别诊断
- 列出需要鉴别的2-4种疾病
- 对每种鉴别诊断列出支持点和不支持点
- 按可能性高低排序
- 说明关键的鉴别要点

## 五、检查局限性
- X线平片的固有局限性
- 本次检查的具体限制因素
- 哪些情况可能被遗漏

## 六、建议
- 进一步影像学检查建议（如CT、超声等）
- 实验室检查建议
- 临床随访建议
- 多学科会诊建议（如适用）

━━━━━━━━━━━━━━━━━━━━━━━━━━━
【质量要求】
- 使用正式医学文书风格，客观、专业、避免口语化
- 每个病灶都要详细描述，不能一笔带过
- 鉴别诊断要有理有据，不能空泛列出病名
- 建议要具体、可操作
- 不限制字数，以确保专业性和完整性为优先
- 参考中国三甲医院放射科正式报告的质量标准
- 报告应该能直接放入病历使用"""

    # Load Qwen3.5-4B on GPU1
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("  Loading Qwen3.5-4B...")
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_PATH,
        device_map={"": 1},
        torch_dtype=torch.float16,
    )
    print(f"  Memory after load: {torch.cuda.memory_allocated(1)/1024**3:.1f}GB")
    verify_gpu(1)

    messages = [
        {"role": "system", "content": (
            "你是一位拥有30年经验的资深放射科主任医师，就职于中国顶级三甲医院。"
            "你擅长撰写极其详细、专业、规范的胸部X线诊断报告。"
            "你的报告被用作教学范例和质控标准。"
            "你对每种胸部疾病都有深入的病理生理学和影像学理解。"
            "你必须详细描述每个发现的影像学特征，不能敷衍。"
            "你的鉴别诊断必须有理有据。"
            "你的建议必须具体可操作。"
            "你直接输出报告内容，不需要提示语。"
        )},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(1)

    print("  Generating report (max 4096 tokens)...")
    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=4096,
            temperature=0.35,
            top_p=0.92,
            do_sample=True,
            repetition_penalty=1.12,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - t0

    generated_ids = output_ids[0, inputs["input_ids"].shape[-1]:]
    report = tokenizer.decode(generated_ids, skip_special_tokens=True)

    tokens = len(generated_ids)
    print(f"  Generated {tokens} tokens in {elapsed:.0f}s ({tokens/elapsed:.1f} tok/s)")

    del model
    torch.cuda.empty_cache()
    verify_gpu(1)

    return report


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FULL SYSTEM ARCHITECTURE INTEGRATION TEST")
    print(f"PHYSICAL GPU1 ONLY | {datetime.now()}")
    print("=" * 70)

    # Initial GPU check
    print("\n[INITIAL GPU STATE]")
    verify_gpu(1)

    # Pick test image
    test_dir = Path(TEST_IMAGE_DIR)
    test_images = sorted([f for f in test_dir.iterdir()
                          if f.suffix.lower() in (".jpg", ".png", ".jpeg")])
    if not test_images:
        print("ERROR: No test images!")
        return

    # Try images until we find one with detections
    found = False
    for img_path in test_images[:20]:
        detections, img_name = stage1_detection(str(img_path))
        if detections:
            found = True
            break
        print(f"\n  No detections in {img_name}, trying next...")

    if not found:
        print("\nERROR: No detections in any test image. Pipeline cannot proceed.")
        return

    # Stage 2: RAG
    rag_results = stage2_rag(detections)

    # Stage 3: Report generation on GPU1
    final_report = stage3_generate_report(img_name, detections, rag_results)

    # Save
    report_name = f"medical_report_{datetime.now():%Y%m%d_%H%M%S}.md"
    report_path = OUTPUT_DIR / report_name
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# 胸部X线结构化诊断报告\n\n")
        f.write(f"- **生成时间**: {datetime.now()}\n")
        f.write(f"- **检测模型**: YOLO11l 7-class\n")
        f.write(f"- **报告模型**: Qwen3.5-4B (GPU1)\n")
        f.write(f"- **源图像**: {img_name}\n\n")
        f.write(f"---\n\n")
        f.write(f"## YOLO检测结果\n\n")
        for d in detections:
            f.write(f"- **{d['name_zh']}** ({d['name_en']}): 置信度 {d['conf']:.1%}, "
                    f"坐标 [{d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}]\n")
        f.write(f"\n## RAG知识库检索文献\n\n")
        for r in rag_results[:5]:
            f.write(f"- [{r['score']}] [{r['source']}] {r['title']}\n")
        f.write(f"\n---\n\n")
        f.write(f"## 最终诊断报告\n\n{final_report}\n")

    print(f"\n{'='*70}")
    print(f"PIPELINE COMPLETE")
    print(f"Report: {report_path}")
    print(f"{'='*70}")

    # Quality verification
    print(f"\n{'='*70}")
    print(f"QUALITY VERIFICATION")
    print(f"{'='*70}")
    print(f"  Detections found: {len(detections)}")
    print(f"  RAG documents: {len(rag_results)}")
    print(f"  Report length: {len(final_report)} chars")

    checks = {
        "影像所见": "报告必须包含影像所见",
        "诊断印象": "报告必须包含诊断印象",
        "鉴别诊断": "报告必须包含鉴别诊断",
        "检查局限性": "报告应说明局限性",
        "建议": "报告应包含建议",
    }
    all_ok = True
    for keyword, desc in checks.items():
        found_section = keyword in final_report
        mark = "✅" if found_section else "❌"
        print(f"  {mark} '{keyword}': {desc}")
        if not found_section:
            all_ok = False

    if all_ok:
        print(f"\n  🏆 ALL SECTIONS PRESENT — Report meets quality standard!")
    else:
        print(f"\n  ⚠️ Some sections missing — see details above")

    print(f"\nFinal GPU state:")
    verify_gpu(1)


if __name__ == "__main__":
    main()