"""Full pipeline: YOLO detection -> RAG retrieval -> VLM medical report generation.

Architecture:
  1. YOLO11l detects lesions on chest X-ray -> structured findings
  2. RAG retrieves relevant literature from FAISS knowledge base
  3. Ollama qwen3vl4b (VLM) sees the image + detection results + RAG context -> detailed medical report
  4. Qwen3.5-4B (LLM) refines the report to match quality standard

Uses CUDA_VISIBLE_DEVICES=1 so device=cuda:0.
"""

import json, os, pickle, sys, time, base64
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(r"E:\biyesheji")

YOLO_MODEL = str(PROJECT_ROOT / "runs" / "detect" / "yolo11l_7class_weakboost_896_revive_20260521_r12" / "weights" / "best.pt")
TEST_IMAGE_DIR = str(Path(r"E:\biyesheji\datasets\prepared_rfdetr_combined_v1_960\test"))
RAG_KB_DIR = str(PROJECT_ROOT / "knowledge" / "unified_pneumonia_rag_v2_20260522_0026")
BGE_MODEL_PATH = r"E:\bge-base-zh-v1.5"
DEVICE = "cuda:0"
OUTPUT_DIR = PROJECT_ROOT / "pipeline_test_output"

CLASS_NAMES_7 = {
    0: "Pneumonia", 1: "Atelectasis", 2: "Consolidation",
    3: "Pleural effusion", 4: "Pneumothorax", 5: "Pleural thickening",
    6: "Nodule/Mass",
}

CLASS_NAMES_ZH = {
    0: "肺炎", 1: "肺不张", 2: "肺实变",
    3: "胸腔积液", 4: "气胸", 5: "胸膜增厚",
    6: "结节/肿块",
}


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


def run_yolo_detection(image_path: str) -> dict:
    print(f"\n[Stage 1] YOLO Detection: {Path(image_path).name}")
    sys.path.insert(0, str(PROJECT_ROOT / "ultralytics"))
    _patch_medical_loss()
    from ultralytics import YOLO

    model = YOLO(YOLO_MODEL)
    results = model.predict(
        source=image_path, imgsz=896, conf=0.15, iou=0.45,
        device=DEVICE, verbose=False, save=True,
        project=str(OUTPUT_DIR), name="yolo_detect",
    )

    detections = []
    if results and len(results) > 0:
        r = results[0]
        if r.boxes is not None and len(r.boxes) > 0:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                detections.append({
                    "class_id": cls_id,
                    "class_en": CLASS_NAMES_7.get(cls_id, f"unknown_{cls_id}"),
                    "class_zh": CLASS_NAMES_ZH.get(cls_id, f"未知_{cls_id}"),
                    "confidence": round(conf, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                })

    print(f"  Found {len(detections)} detections")
    for d in detections:
        print(f"    {d['class_zh']} ({d['class_en']}) conf={d['confidence']}")
    return {"detections": detections, "source": Path(image_path).name}


def run_rag_retrieval(detections: list[dict], top_k: int = 5) -> list[dict]:
    print(f"\n[Stage 2] RAG Retrieval")
    from sentence_transformers import SentenceTransformer
    import faiss

    model = SentenceTransformer(BGE_MODEL_PATH)
    index = faiss.read_index(os.path.join(RAG_KB_DIR, "index.faiss"))
    data = pickle.load(open(os.path.join(RAG_KB_DIR, "index.pkl"), "rb"))
    docs = data["docs"]

    queries = []
    for d in detections:
        queries.append(f"{d['class_zh']}的放射学表现和诊断")
        queries.append(f"{d['class_en']} chest X-ray findings diagnosis")
    queries.append("胸部X线多类别异常检测与诊断")
    queries = list(dict.fromkeys(queries))

    all_results = []
    seen_titles = set()
    for q in queries:
        qvec = model.encode([q], normalize_embeddings=True)
        D, I = index.search(qvec.astype(np.float32), k=top_k)
        for dist, idx in zip(D[0], I[0]):
            if idx < len(docs) and dist > 0.35:
                doc = docs[idx]
                title = doc.get("title", "")
                if title not in seen_titles:
                    seen_titles.add(title)
                    all_results.append({
                        "title": title,
                        "content": doc.get("text", "")[:500],
                        "score": round(float(dist), 4),
                        "source": doc.get("source", ""),
                    })

    all_results.sort(key=lambda x: x["score"], reverse=True)
    all_results = all_results[:10]
    print(f"  Retrieved {len(all_results)} relevant documents")
    for r in all_results[:3]:
        print(f"    [{r['score']}] {r['title'][:60]}")
    return all_results


def run_vlm_ollama(image_path: str, prompt: str) -> str:
    import requests

    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    print(f"  Calling Ollama qwen3vl4b-thinking-local...")
    resp = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen3vl4b-thinking-local",
            "messages": [
                {"role": "system", "content": "你是一位资深放射科医师，擅长撰写详细专业的胸部X线诊断报告。请用中文回答，不要使用thinking标签。"},
                {"role": "user", "content": prompt, "images": [img_b64]},
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 4096},
        },
        timeout=600,
    )
    result = resp.json()
    text = result.get("message", {}).get("content", "")
    if not text:
        text = result.get("response", "")
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    print(f"  VLM generated {len(text)} chars")
    return text


def run_vlm_report(image_path: str, detections: list[dict], rag_results: list[dict]) -> str:
    print(f"\n[Stage 3] VLM Report Generation")

    det_text = "\n".join([
        f"- {d['class_zh']}({d['class_en']}): 置信度{d['confidence']}, 位置[{d['bbox'][0]:.0f},{d['bbox'][1]:.0f}]-[{d['bbox'][2]:.0f},{d['bbox'][3]:.0f}]"
        for d in detections
    ])

    rag_text = "\n".join([
        f"[{r['source']}] {r['title']}: {r['content'][:200]}"
        for r in rag_results[:5]
    ])

    prompt = f"""你是一位资深放射科医师，正在为一张胸部X线片撰写详细的结构化医学报告。

## 检测系统输出
以下是由YOLO深度学习检测模型在胸片上识别到的异常病灶：
{det_text}

## 相关文献参考
{rag_text}

## 任务要求
请基于以上检测信息和文献参考，结合你对胸部X线影像的专业知识，撰写一份详细、专业、结构化的中文医学报告。

严格规则：
- 禁止编造任何患者信息（姓名、性别、年龄等）
- 禁止编造任何临床表现（症状、体征、病史等）
- 未知信息标注"未提供"或"待补充"
- 禁止输出思考过程或Thinking Process

报告必须包含以下部分，且每个部分都要详细展开：

1. **检查信息**：检查类型（患者信息标注未提供）、图像质量
2. **影像所见**：详细描述每个检测到的异常的影像学特征，包括位置、形态、密度、边界、范围等
3. **印象**：对影像所见的专业总结和诊断印象
4. **鉴别诊断**：列出需要鉴别的主要疾病，并说明支持和不支持的依据
5. **局限性**：说明X线检查的局限性
6. **建议**：下一步检查和处理建议

要求：
- 使用正式医学文书风格，客观、专业
- 每个病灶都要详细描述其影像学特征
- 鉴别诊断要有理有据
- 建议要具体且实用
- 不限制长度，确保报告完整性和专业性
- 参考优秀医疗报告的质量标准"""

    return run_vlm_ollama(image_path, prompt)


def run_llm_refine(vlm_report: str, detections: list[dict]) -> str:
    print(f"\n[Stage 4] LLM Refinement (Qwen3.5-4B)")

    det_text = ", ".join([f"{d['class_zh']}(置信度{d['confidence']})" for d in detections])

    refine_prompt = f"""你是一位资深放射科主任医师，正在审核和润色一份胸部X线报告。

原始报告：
{vlm_report}

检测到的病灶：{det_text}

请对报告进行以下润色：
1. 确保所有检测到的病灶都有详细的影像学描述
2. 鉴别诊断要有理有据，列出支持和不支持的依据
3. 使用更专业、更规范的医学术语
4. 确保报告结构完整：检查信息、影像所见、印象、鉴别诊断、局限性、建议
5. 删除任何编造的患者信息（姓名、性别、年龄、症状、病史等），标注为"未提供"
6. 不限制长度，确保专业性和完整性

请输出润色后的完整报告："""

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"  Loading Qwen3.5-4B...")
        tokenizer = AutoTokenizer.from_pretrained(r"E:\Qwen3.5-4B")
        model = AutoModelForCausalLM.from_pretrained(
            r"E:\Qwen3.5-4B",
            device_map=DEVICE,
            torch_dtype=torch.float16,
        )

        messages = [
            {"role": "system", "content": "你是一位资深放射科主任医师，擅长撰写和审核高质量的胸部X线诊断报告。"},
            {"role": "user", "content": refine_prompt},
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)

        output_ids = model.generate(
            **inputs, max_new_tokens=4096, temperature=0.3, top_p=0.9,
            do_sample=True, repetition_penalty=1.15,
        )
        generated = output_ids[0, inputs["input_ids"].shape[-1]:]
        refined = tokenizer.decode(generated, skip_special_tokens=True)

        print(f"  LLM refined to {len(refined)} chars")
        del model
        torch.cuda.empty_cache()
        return refined

    except Exception as e:
        print(f"  Qwen3.5 failed: {e}")
        print("  Falling back to Ollama...")
        return run_llm_ollama_refine(refine_prompt)


def run_llm_ollama_refine(prompt: str) -> str:
    import requests

    resp = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen3.5:0.8b",
            "messages": [
                {"role": "system", "content": "你是一位资深放射科主任医师，擅长撰写和审核高质量的胸部X线诊断报告。"},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 4096},
        },
        timeout=600,
    )
    result = resp.json()
    text = result.get("message", {}).get("content", "")
    if not text:
        text = result.get("response", "")
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    print(f"  Ollama LLM refined to {len(text)} chars")
    return text


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FULL PIPELINE: YOLO -> RAG -> VLM -> LLM Refine")
    print(f"Device: {DEVICE} | Time: {datetime.now()}")
    print("=" * 70)

    test_dir = Path(TEST_IMAGE_DIR)
    test_images = sorted([f for f in test_dir.iterdir() if f.suffix.lower() in (".jpg", ".png", ".jpeg")])
    if not test_images:
        print("ERROR: No test images found!")
        return

    image_path = str(test_images[0])
    print(f"\nTest image: {image_path}")

    # Stage 1
    det_result = run_yolo_detection(image_path)
    detections = det_result["detections"]

    if not detections:
        print("\nNo detections, trying more images...")
        for img in test_images[1:10]:
            det_result = run_yolo_detection(str(img))
            if det_result["detections"]:
                image_path = str(img)
                detections = det_result["detections"]
                break

    if not detections:
        print("ERROR: No detections in any test image!")
        return

    # Stage 2
    rag_results = run_rag_retrieval(detections)

    # Stage 3
    vlm_report = run_vlm_report(image_path, detections, rag_results)

    # Stage 4
    final_report = run_llm_refine(vlm_report, detections)

    # Save
    report_path = OUTPUT_DIR / f"medical_report_{datetime.now():%Y%m%d_%H%M}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# 胸部X线结构化诊断报告\n\n")
        f.write(f"**生成时间**: {datetime.now()}\n\n")
        f.write(f"**检测模型**: {Path(YOLO_MODEL).parent.parent.name}\n\n")
        f.write(f"**源图像**: {Path(image_path).name}\n\n")
        f.write(f"## YOLO检测结果\n\n")
        for d in detections:
            f.write(f"- {d['class_zh']}({d['class_en']}): 置信度{d['confidence']}\n")
        f.write(f"\n## RAG检索文献\n\n")
        for r in rag_results[:5]:
            f.write(f"- [{r['score']}] {r['title']}\n")
        f.write(f"\n## VLM原始报告\n\n{vlm_report}\n\n")
        f.write(f"## 最终报告（LLM润色后）\n\n{final_report}\n")

    print(f"\n{'='*70}")
    print(f"Report saved: {report_path}")
    print(f"{'='*70}")

    print(f"\nQuality Check:")
    print(f"  Detections: {len(detections)}")
    print(f"  RAG docs: {len(rag_results)}")
    print(f"  VLM report: {len(vlm_report)} chars")
    print(f"  Final report: {len(final_report)} chars")
    for s in ["影像所见", "印象", "鉴别诊断", "建议"]:
        found = s in final_report
        print(f"  Section '{s}': {'OK' if found else 'MISSING'}")


if __name__ == "__main__":
    main()