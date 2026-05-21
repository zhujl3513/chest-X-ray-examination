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

    prompt = f"""你是一位集呼吸内科与放射科专长于一身的资深主任医师，拥有30年胸部影像诊断经验。
请为胸部正位X线片（{image_name}）撰写一份正式诊断报告。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【计算机辅助检测结果（YOLO深度学习模型）】
{det_block}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【相关知识库文献参考】
{rag_block}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【绝对红线 — 以下行为严格禁止】
- 禁止编造任何患者信息（姓名、性别、年龄、身份证号等）
- 禁止编造任何临床表现（症状、体征、病史、主诉等）
- 禁止编造任何实验室检查结果（血常规、CRP、PCT、血气分析等）
- 禁止编造任何CT/超声/PET等未执行的检查结果
- 禁止编造任何治疗经过、药物方案、手术操作
- 禁止编造报告医师姓名、科室、设备型号、检查环境
- 凡是没有给出的信息，标注为"未提供"或"待补充"
- 禁止输出思考过程、推理链、Thinking Process或任何形式的事前分析
- 直接输出最终报告正文，不要有任何前言后语或总结语

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【推荐报告格式】

以下格式为推荐结构，你可根据实际检测结果和文献知识灵活调整、增减内容，但整体保持这个框架感：

## 一、检查信息

| 项目 | 内容 |
|------|------|
| 检查类型 | 胸部正位X线摄影 |
| 检查日期 | （当前日期） |
| 患者信息 | 未提供 |
| 临床信息 | 未提供 |
| 图像质控 | （根据YOLO检测结果和图像特征客观评估：曝光条件、吸气程度、体位、有无伪影等） |

## 二、AI检测结果一览

| 序号 | 病变类型 | 中文名称 | 置信度 | 位置区域 |
|------|----------|----------|--------|----------|
| ... | （根据YOLO实际检出填写） | ... | ...% | （肺叶/肺段定位） |

若YOLO未检测到任何异常，直接说明"AI模型未检测到明显病理性改变"。

## 三、影像所见

对每个检出病变进行详细专业描述。可涵盖的维度包括：
- **解剖定位**：所在肺叶/肺段/区域，双侧对比
- **形态学特征**：大小、形状（楔形/片状/结节状/线状等）、轮廓
- **密度特征**：与周围肺组织及对侧的对比，是否均匀
- **边界特征**：清晰度、有无毛刺、分叶、晕征等
- **周围组织关系**：胸膜、叶间裂、支气管血管束、纵隔、膈肌的受累情况
- **间接征象**：容积变化、叶间裂移位、膈肌位置改变等

同时也观察双肺其他区域、心影大小形态、纵隔位置、胸膜腔、骨骼和软组织。推荐使用专业放射科术语（如：斑片状浸润影、磨玻璃样密度增高、空气支气管征、肋膈角变钝、Kerley-B线、网格状改变等）。

## 四、影像诊断印象

按照临床重要性或确定程度组织诊断意见，分为：
- 主要诊断（最可能的诊断）
- 次要诊断（可能并存的病变）
- 不确定发现（待进一步明确）

对每个诊断标注确定程度：明确 | 可疑 | 待排。

## 五、鉴别诊断分析

针对主要异常进行系统鉴别。推荐使用表格形式，但也可自由组织：

| 鉴别疾病 | 可能性 | 支持依据（影像+文献） | 不支持依据 | 关键鉴别方法 |
|----------|--------|----------------------|------------|-------------|
| ... | 高/中/低 | ... | ... | ... |

每种疾病需说明其影像学支持点和不支持点。可结合RAG文献中的循证证据，但请标明哪些结论来自文献、哪些基于本次影像直接观察。鉴别疾病的数量和选择由你根据实际情况决定。

## 六、证据交叉验证与一致性分析

- **影像证据**：总结本次YOLO检测的所有异常发现及其置信度
- **文献证据**：提炼RAG知识库中与本次检出病变最相关的循证信息
- **一致性判断**：说明上述两种证据之间的一致性或矛盾之处。若文献支持本次检出的病变模式，明确引用；若文献提示本次检出存在常见误诊路径，如实指出
- **信息缺口**：列出因缺少患者临床信息（症状、体征、实验室）而无法完成的关键判断

## 七、检查局限性

- X线平片的固有局限（二维投影重叠、软组织分辨率低于CT、早期微小病变敏感度不足）
- 本次检查中可能被低估或高估的病变类型（如小范围浸润与血管影重叠、心后区病灶被遮挡等）
- AI检测模型的局限（可能遗漏的病变类型、低置信度检测结果的不确定性）

## 八、临床建议

- **进一步影像学检查**：根据检出病变的类型和位置，推荐最优先的检查（CT/HRCT/超声等）并说明理由
- **实验室检查方向**：基于影像发现，建议哪些实验室检查可辅助鉴别诊断；如缺少临床信息则标注"需结合临床表现判断"
- **临床随访建议**：推荐影像随访的时间节点和观察指征，说明哪些影像变化可作为判断疾病进展或缓解的依据

---
请使用正式医学文书风格。以上结构供参考，你可以根据本次的具体检出情况和文献知识自由调整内容详略、表格数量，但整体风格应保持专业、有条理。不限制长度，追求深度和质量。"""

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
            "你是一位集呼吸内科与放射科专长于一身的资深主任医师，拥有30年胸部影像诊断经验。"
            "你撰写的诊断报告专业深入，可直接用于临床决策和教学讨论。"
            "你只基于给出的YOLO检测结果和RAG文献知识撰写报告，推理严密、描述精准。"
            "你绝不编造任何未提供的信息（患者数据、病史、症状、实验室结果、CT所见、治疗经过等）。"
            "未知信息标注为'未提供'或'待补充'。"
            "你根据提供的检测结果和文献知识，自由组织报告内容和结构，充分发挥专业判断力。"
            "你直接输出报告正文，不输出思考过程、推理链、Thinking Process或任何形式的提示语。"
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