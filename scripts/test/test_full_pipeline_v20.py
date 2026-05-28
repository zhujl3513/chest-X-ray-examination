import sys, os, time, random, json, gc, re, traceback
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.makedirs(str(_PROJECT_ROOT / "test_reports_v20"), exist_ok=True)

_GPU_YOLO = 0
_GPU_LLM = 1
_MAX_NEW_TOKENS = 16384
_ENABLE_THINKING = True
_YOLO_MODEL = _PROJECT_ROOT / "runs/detect/pipeline_s3_14class_transfer_896_20260522_r12/weights/best.pt"
_LLM_PATH = Path("E:/Qwen3.5-4B")
_EMBEDDING_PATH = Path("E:/Qwen3-Embedding-4B")
_RERANKER_PATH = Path("E:/qwen3-reranker-4B")
_KB_PATH = _PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"

_CLASS_MAP = {
    0:("主动脉增宽","Aortic enlargement"),1:("肺不张","Atelectasis"),2:("钙化","Calcification"),
    3:("心脏增大","Cardiomegaly"),4:("肺实变","Consolidation"),5:("间质性肺病","ILD"),
    6:("浸润","Infiltration"),7:("肺阴影","Lung Opacity"),8:("结节/肿块","Nodule/Mass"),
    9:("其他病变","Other lesion"),10:("胸腔积液","Pleural effusion"),
    11:("胸膜增厚","Pleural thickening"),12:("气胸","Pneumothorax"),
    13:("肺纤维化","Pulmonary fibrosis")
}

from scripts.utils.medical_knowledge_base import get_disease_knowledge_by_name


llm_model = None
llm_tokenizer = None
emb_model = None
reranker_model = None
re_tokenizer = None
yolo_model = None

def load_all_models():
    global llm_model, llm_tokenizer, emb_model, reranker_model, re_tokenizer, yolo_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
    from sentence_transformers import SentenceTransformer
    from ultralytics import YOLO

    torch.cuda.set_device(_GPU_LLM)
    print("[1/4] 加载 Qwen3.5-4B LLM → GPU1")
    t0 = time.time()
    llm_tokenizer = AutoTokenizer.from_pretrained(str(_LLM_PATH), trust_remote_code=True)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token
    llm_model = AutoModelForCausalLM.from_pretrained(str(_LLM_PATH), torch_dtype=torch.float16,
        device_map={"": _GPU_LLM}, trust_remote_code=True).eval()
    print(f"  完成 ({time.time()-t0:.1f}s) VRAM_GPU{_GPU_LLM}:{torch.cuda.memory_allocated(_GPU_LLM)/1e9:.1f}GB")

    torch.cuda.set_device(_GPU_YOLO)
    print("[2/4] 加载 Qwen3-Embedding-4B → GPU0")
    t0 = time.time()
    emb_model = SentenceTransformer(str(_EMBEDDING_PATH), device=f"cuda:{_GPU_YOLO}")
    print(f"  完成 ({time.time()-t0:.1f}s) VRAM_GPU{_GPU_YOLO}:{torch.cuda.memory_allocated(_GPU_YOLO)/1e9:.1f}GB")

    torch.cuda.set_device(_GPU_LLM)
    print("[3/4] 加载 qwen3-reranker-4B → GPU1 (用完即释放)")
    t0 = time.time()
    re_tokenizer = AutoTokenizer.from_pretrained(str(_RERANKER_PATH), trust_remote_code=True)
    reranker_model = AutoModelForSequenceClassification.from_pretrained(str(_RERANKER_PATH),
        torch_dtype=torch.float16, device_map={"": _GPU_LLM}, trust_remote_code=True).eval()
    print(f"  完成 ({time.time()-t0:.1f}s)")

    torch.cuda.set_device(_GPU_YOLO)
    print(f"[4/4] 加载 YOLO11L → GPU0: {_YOLO_MODEL.name}")
    t0 = time.time()
    yolo_model = YOLO(str(_YOLO_MODEL))
    yolo_model.to(f"cuda:{_GPU_YOLO}")
    print(f"  完成 ({time.time()-t0:.1f}s)")

    print(f"\n=== VRAM 使用 ===")
    for g in [0,1]:
        a = torch.cuda.memory_allocated(g)/1e9
        t = torch.cuda.get_device_properties(g).total_memory/1e9
        print(f"GPU{g}: {a:.2f}/{t:.2f}GB ({a/t*100:.0f}%)")
    return True

def do_rag_retrieval(detection_classes):
    import faiss, pickle as pkl
    idx_f = str(_KB_PATH / "index.faiss")
    chk_f = str(_KB_PATH / "chunks.pkl")
    if not os.path.exists(idx_f) or not os.path.exists(chk_f):
        return []
    idx = faiss.read_index(idx_f)
    with open(chk_f, 'rb') as f:
        chunks = pkl.load(f)
    queries = [f"胸部X线 {cn} 诊断 影像学特征 临床管理" for cn in detection_classes[:5] if cn]
    all_docs = []
    for q in queries:
        qv = emb_model.encode([q], normalize_embeddings=True).astype("float32")
        D, I = idx.search(qv, k=8)
        for dv, i in zip(D[0], I[0]):
            if 0 <= i < len(chunks):
                ch = chunks[i]
                rt = ch["text"].strip().replace('\n',' ').replace('\t',' ')
                rt = re.sub(r'\s+',' ', rt)[:1500]
                if len(rt) < 30: continue
                cn_chars = sum(1 for c in rt if '\u4e00'<=c<='\u9fff')
                if cn_chars < 10: continue
                all_docs.append({"text":rt,"score":float(dv),"source":ch.get("source","?")})
    seen = set()
    unique = []
    for d in sorted(all_docs, key=lambda x:x["score"], reverse=True):
        k = d["text"][:80]
        if k not in seen:
            seen.add(k); unique.append(d)
    return unique[:5]

def desc_location(x1,y1,x2,y2,iw,ih):
    cx=(x1+x2)/2/max(iw,1); cy=(y1+y2)/2/max(ih,1)
    if cx<0.4 and cy<0.4: return "左上肺野"
    if cx>0.6 and cy<0.4: return "右上肺野"
    if cx<0.4 and cy>0.6: return "左下肺野"
    if cx>0.6 and cy>0.6: return "右下肺野"
    if cx<0.4: return "左中肺野"
    if cx>0.6: return "右中肺野"
    if cy<0.4: return "上中肺野"
    if cy>0.6: return "下中肺野"
    return "中央肺野"

def assess_severity(conf, bbox, iw, ih):
    bw,bh=bbox[2]-bbox[0],bbox[3]-bbox[1]
    ir=(bw*bh)/(iw*ih) if iw*ih else 0
    if conf>0.8 and ir>0.1: return "重度"
    if conf>0.6 and ir>0.05: return "中度"
    if conf>0.4: return "轻度"
    return "轻微"

def build_prompt(detections, image_path, img_shape):
    iw, ih = img_shape[1], img_shape[0]
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    sorted_dets = sorted(detections, key=lambda x:x["confidence"], reverse=True)
    det_cns = [d.get("class_cn","") for d in sorted_dets]
    rag_docs = do_rag_retrieval(det_cns) if det_cns else []

    lines = [f"## 影像原始数据", f"- 图像: {Path(image_path).name}", f"- 分辨率: {iw}×{ih}",
             f"- 检出异常: {len(sorted_dets)}处"]
    if sorted_dets:
        lines.append("\n| 序号 | 名称 | 英文 | 置信度 | 严重程度 | 位置 | 面积 |")
        lines.append("|------|------|------|--------|----------|------|------|")
        for i,d in enumerate(sorted_dets):
            cn=d.get("class_cn","?"); en=d.get("class","?")
            cf=d.get("confidence",0); bb=d.get("bbox",[0,0,0,0])
            loc=desc_location(*bb,iw,ih); sev=assess_severity(cf,bb,iw,ih)
            pa=int((bb[2]-bb[0])*(bb[3]-bb[1]))
            lines.append(f"| {i+1} | {cn} | {en} | {cf*100:.1f}% | {sev} | {loc} | {pa}px² |")
        lines.append("\n### 知识库参考")
        for i,d in enumerate(sorted_dets):
            cn=d.get("class_cn","")
            kb=get_disease_knowledge_by_name(cn) or {}
            if kb:
                lines.append(f"\n**{cn}**: {kb.get('imaging_terms','')} | {kb.get('clinical_significance','')}")
                lines.append(f"病因: {'; '.join(kb.get('common_causes',[]))}")
                lines.append(f"警示: {'; '.join(kb.get('red_flags',[]))}")
                lines.append(f"检查: {'; '.join(kb.get('recommendations',[]))}")
                lines.append(f"治疗: {'; '.join(kb.get('treatment_guidelines',[]))}")

    rag_ctx = "（未检索到相关文献）"
    if rag_docs:
        rag_ctx = "### 医学文献\n\n"
        for i,d in enumerate(rag_docs):
            rag_ctx += f"{i+1}. 相关度={d['score']:.3f}\n   > {d['text'][:400]}\n\n"

    data_section = "\n".join(lines)
    prompt = f"""你是一位拥有30年临床经验的三甲医院放射科主任医师。请基于以下AI辅助检测数据，撰写一份完整的胸部X线医学影像AI辅助分析报告。

[核心原则]
1. 全部使用中文撰写正文
2. 严格基于提供的数据和知识撰写，严禁凭空编造
3. 对阴性结果也必须详细描述，不得留空
4. 使用正式、客观、专业的医学语言
5. 直接输出完整报告，严禁"好的""以下是报告"等开场白
6. 严禁输出任何政治内容

[患者信息]
姓名: 朱晓 | 年龄: 43岁 | 性别: 男 | 症状: 无明显不适健康体检 | 检查: 胸部X线正位片
既往病史: 无

[输出格式 — 完整Markdown报告]
# 医学影像AI辅助分析报告
报告时间: {now_str} | AI引擎: YOLO11L+Qwen3.5-4B | 图像: {Path(image_path).name}

## 一、患者基本信息
表格输出姓名、年龄、性别、检查类型、症状、病史

## 二、影像学发现
总体概述(2-3句)+表格列出异常发现。逐项详析每处异常。若无异常则按四个系统分别描述阴性发现（每个系统2-3句完整描述，不能只写"未见异常"四个字）

## 三、影像诊断印象
1. 2. 3. 编号列出诊断印象，至少4条。阴性系统需明确说明"未见明确异常征象"

## 四、鉴别诊断分析
A. 文本证据与影像证据一致性分析
B. 鉴别诊断表格(疾病名称|可能性|支持证据|不支持因素|进一步检查)，至少2-4项

## 五、临床关联分析
1. 2. 3. 编号(3-4条)，结合年龄性别症状分析AI发现与临床表现的关联

## 六、检查局限性
1. 2. 3. 编号(3-4条)，X线二维局限、AI模型边界、图像质量等

## 七、临床建议
1. 2. 3. 编号(4-6条)，分紧急处理/进一步检查/随访/生活方式

## 八、总结
3-5句概括核心发现和管理建议

## 九、参考文献
{rag_ctx}
---
{data_section}

[输出完毕]"""
    return prompt, sorted_dets, rag_docs

def generate_report(detections, image_path, img_shape):
    prompt, sorted_dets, rag_docs = build_prompt(detections, image_path, img_shape)
    torch.cuda.set_device(_GPU_LLM)
    messages = [{"role":"system","content":"你是一位拥有30年临床经验的放射科主任医师。请严格按照用户指令中的格式要求撰写完整医学报告。"},
                {"role":"user","content": prompt}]
    text = llm_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=_ENABLE_THINKING)
    inputs = llm_tokenizer(text, return_tensors="pt", truncation=True, max_length=262144).to(f"cuda:{_GPU_LLM}")
    gk = dict(max_new_tokens=_MAX_NEW_TOKENS, do_sample=True, temperature=0.15, top_p=0.95, top_k=50,
              repetition_penalty=1.03, eos_token_id=llm_tokenizer.eos_token_id,
              pad_token_id=llm_tokenizer.pad_token_id or llm_tokenizer.eos_token_id)
    t0 = time.time()
    with torch.no_grad():
        gids = llm_model.generate(**inputs, **gk)
    gen_time = time.time() - t0
    raw = llm_tokenizer.decode(gids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    out_tokens = gids.shape[1] - inputs["input_ids"].shape[1]
    thinking = ""
    report = raw
    tp = report.find(" response")
    if tp > 0:
        thinking = report[:tp].strip()
        report = report[tp:].strip()
    if report.lower().startswith("response"):
        report = report[8:].strip()
    report = report.strip().replace('\r\n','\n')
    mark = re.search(r'\[输出完毕\]', report)
    if mark:
        report = report[:mark.start()]
    report = re.sub(r'^(好的[，,]?\s*)?(以下是[^\n]*\n)','',report)
    report = report.strip()
    torch.cuda.empty_cache(); gc.collect()
    del inputs, gids

    rec_dir = _PROJECT_ROOT / "runs/llm_thinking_records"
    os.makedirs(str(rec_dir), exist_ok=True)
    tsp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(str(rec_dir/f"thinking_{tsp}.txt"),"w",encoding="utf-8") as f:
        f.write(f"=== Thinking Record {tsp} ===\nTokens:{out_tokens} Time:{gen_time:.1f}s max_tokens:{_MAX_NEW_TOKENS} thinking_enabled:{_ENABLE_THINKING}\n{thinking or '(no thinking)'}")

    return report, out_tokens, gen_time, thinking, sorted_dets, rag_docs

def check_report_quality(report, sorted_dets):
    score = 100
    checks = []
    sections = ["患者基本信息","影像学发现","影像诊断印象","鉴别诊断分析","临床关联分析","检查局限性","临床建议","总结"]
    for s in sections:
        if s in report:
            checks.append(("包含章节:"+s, True, "+0"))
        else:
            checks.append(("包含章节:"+s, False, "-5"))
            score -= 5
    if len(report) < 500:
        checks.append(("报告长度>500字", False, "-20"))
        score -= 20
    else:
        checks.append((f"报告长度:{len(report)}字", True, "+0"))
    has_table = "|---" in report
    checks.append((f"包含表格", has_table, "+0" if has_table else "-3"))
    if not has_table: score -= 3
    for d in sorted_dets:
        cn = d.get("class_cn","")
        if cn and cn in report:
            checks.append((f"提及检测发现:{cn}", True, "+0"))
        elif cn:
            checks.append((f"提及检测发现:{cn}", False, "-8"))
            score -= 8
    bad_patterns = [r'好的[，,]\s*', r'以下是[^\n]*报告', r'好的，我将', r'好的，我']
    for bp in bad_patterns:
        if re.search(bp, report):
            checks.append(("无开场白:"+bp, False, "-5"))
            score -= 5
    score = max(0, min(100, score))
    return score, checks

def detect_image(image_path):
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    results = yolo_model.predict(img, imgsz=896, conf=0.12, iou=0.45, verbose=False)
    detections = []
    if results and results[0].boxes and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i])
            cn, en = _CLASS_MAP.get(cls_id, (f"类别{cls_id}",f"class{cls_id}"))
            conf = float(boxes.conf[i])
            xyxy = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
            detections.append({"id":i+1,"class":en,"class_cn":cn,"confidence":conf,"bbox":xyxy})
    return detections, img.size

def run_full_test():
    print("="*70)
    print("V20 全流程测试: YOLO11L(GPU0) + Qwen3.5-4B(GPU1)")
    print("="*70)
    load_all_models()

    search_dirs = [
        "E:/biyesheji/datasets/text_classification_yolo/chestxray14_multilabel/images/test",
        "E:/biyesheji/datasets/rf_detr_all14_subset3500_20260428/test",
        "E:/biyesheji/datasets/prepared_rfdetr_combined_v1_960/test",
        "E:/biyesheji/datasets/prepared_rfdetr_combined_v1_960/valid",
    ]
    valid_images = []
    for d in search_dirs:
        p = Path(d)
        if p.exists():
            imgs = list(p.glob("*.jpg")) + list(p.glob("*.png"))
            if imgs:
                valid_images = imgs
                print(f"找到图片目录: {p} ({len(valid_images)}张)")
                break
    if not valid_images:
        print("ERROR: 找不到测试图片")
        return

    random.shuffle(valid_images)
    test_count = min(5, len(valid_images))
    all_results = []
    total_start = time.time()

    for idx in range(test_count):
        img_path = valid_images[idx]
        print(f"\n{'='*60}")
        print(f"[{idx+1}/{test_count}] 测试图片: {img_path.name}")
        print(f"{'='*60}")

        t0 = time.time()
        detections, img_shape = detect_image(str(img_path))
        det_time = time.time()-t0
        print(f"  检测: {det_time:.1f}s, 发现{len(detections)}处异常")
        for d in detections:
            print(f"    [{d['id']}] {d['class_cn']} ({d['class']}) 置信度{d['confidence']*100:.1f}%")

        t0 = time.time()
        report, out_tokens, gen_time, thinking, sorted_dets, rag_docs = generate_report(detections, str(img_path), img_shape)
        total_llm = time.time()-t0
        print(f"  报告生成: {total_llm:.1f}s, {out_tokens}tok, {out_tokens/gen_time if gen_time>0 else 0:.1f}tok/s")

        score, quality_checks = check_report_quality(report, sorted_dets)
        print(f"  质量评分: {score}/100")

        out_file = _PROJECT_ROOT / f"test_reports_v20/report_{idx+1}_{img_path.stem}.md"
        with open(str(out_file),"w",encoding="utf-8") as f:
            f.write(report)

        all_results.append({
            "image": img_path.name,
            "detections": len(detections),
            "detection_classes": [d["class_cn"] for d in detections],
            "detection_time_s": round(det_time,1),
            "report_tokens": out_tokens,
            "generation_time_s": round(gen_time,1),
            "total_llm_time_s": round(total_llm,1),
            "tokens_per_second": round(out_tokens/gen_time,1) if gen_time>0 else 0,
            "quality_score": score,
            "report_file": str(out_file),
            "rag_docs": len(rag_docs),
            "thinking_chars": len(thinking)
        })

        torch.cuda.empty_cache(); gc.collect()
        time.sleep(1)

    total_time = time.time() - total_start
    summary = {
        "test_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_count": test_count,
        "total_time_s": round(total_time,1),
        "avg_detection_time_s": round(np.mean([r["detection_time_s"] for r in all_results]),1),
        "avg_generation_time_s": round(np.mean([r["generation_time_s"] for r in all_results]),1),
        "avg_tokens_per_second": round(np.mean([r["tokens_per_second"] for r in all_results]),1),
        "avg_quality_score": round(np.mean([r["quality_score"] for r in all_results]),1),
        "max_quality_score": max(r["quality_score"] for r in all_results),
        "min_quality_score": min(r["quality_score"] for r in all_results),
        "total_report_tokens": sum(r["report_tokens"] for r in all_results),
        "model_config": {"max_new_tokens": _MAX_NEW_TOKENS, "gpu_layout": "YOLO+Reranker→GPU0, LLM+Embedding→GPU1"},
        "results": all_results
    }

    summary_file = _PROJECT_ROOT / f"test_reports_v20/full_pipeline_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(str(summary_file),"w",encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}")
    print(f"测试完成! 共{test_count}张图片 | 总耗时{total_time:.1f}s")
    print(f"平均检测: {summary['avg_detection_time_s']}s | 平均生成: {summary['avg_generation_time_s']}s")
    print(f"平均速度: {summary['avg_tokens_per_second']} tok/s | 平均质量: {summary['avg_quality_score']}/100")
    print(f"摘要文件: {summary_file.name}")
    print(f"报告目录: test_reports_v20/")
    return summary

if __name__ == "__main__":
    run_full_test()