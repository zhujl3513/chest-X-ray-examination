#!/usr/bin/env python3
"""
v18 FastAPI检测服务器 — 端口8527
- YOLO检测 + RAG + Qwen3.5-4B思考模式统一生成
- HTML前端: 拖拽上传 → 实时检测 → 完整医学报告
- 支持内网(172.22.127.93:8527)和向日葵域名(lp756ik4435.vicp.fun:38647)
"""
import sys, os, io, re, time, json, gc, random
from pathlib import Path
from datetime import datetime

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts" / "report"))

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
_MODEL_NAME_SHORT = "Qwen3.5-4B"
_MODEL_PATH = Path("E:/Qwen3.5-4B")
_EMBEDDING_PATH = Path("E:/Qwen3-Embedding-4B")
_RERANKER_PATH = Path("E:/qwen3-reranker-4B")
_KB_PATH = Path("E:/biyesheji/knowledge/Qwen3-Embedding-4B_combined_v17")
_YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
_OUTPUT_DIR = _PROJECT_ROOT / "runs" / "pipeline_test_v18"
_IMGSZ, _CONF, _IOU = 896, 0.12, 0.45
_MAX_NEW_TOKENS = 8192

CLASS_MAP = {0: ("气胸","Pneumothorax"),1: ("肺不张","Atelectasis"),2: ("结节/肿块","Nodule/Mass"),3: ("心影增大","Cardiomegaly"),4: ("肺实变","Consolidation"),5: ("胸腔积液","Pleural effusion"),6: ("胸膜增厚","Pleural thickening")}
from scripts.utils.medical_knowledge_base import get_simplified_knowledge

DISEASE_KB = get_simplified_knowledge(class_ids=[0, 1, 2, 3, 4, 5, 6])

PATIENT = {"name":"朱晓","age":43,"gender":"男","symptoms":"无明显不适，健康体检","symptom_duration":"无","medical_history":"无"}

# 全局模型
_yolo_model = None
_llm_model, _llm_tokenizer = None, None
_emb_model = None
_reranker, _rk_tokenizer = None, None
_startup_time = None
_total_requests, _total_ms = 0, 0.0

app = FastAPI(title="Chest X-ray AI Diagnosis System v18", version="v18.0")

@app.on_event("startup")
async def startup():
    global _yolo_model, _llm_model, _llm_tokenizer, _emb_model, _reranker, _rk_tokenizer, _startup_time
    _startup_time = time.time()

    from ultralytics import YOLO
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sentence_transformers import SentenceTransformer

    torch.cuda.set_device(_MAIN_GPU)
    torch.cuda.empty_cache()

    print(f"[v18 Server] Loading YOLO: {_YOLO_BEST}")
    _yolo_model = YOLO(str(_YOLO_BEST))

    print(f"[v18 Server] Loading Embedding: {_EMBEDDING_PATH}")
    _emb_model = SentenceTransformer(str(_EMBEDDING_PATH), device=f"cuda:{_MAIN_GPU}")

    print(f"[v18 Server] Loading Reranker: {_RERANKER_PATH}")
    _rk_tokenizer = AutoTokenizer.from_pretrained(str(_RERANKER_PATH), trust_remote_code=True)
    _reranker = AutoModelForCausalLM.from_pretrained(str(_RERANKER_PATH), torch_dtype=torch.float16, device_map=f"cuda:{_MAIN_GPU}", trust_remote_code=True).eval()

    print(f"[v18 Server] Loading LLM: {_MODEL_PATH}")
    torch.cuda.empty_cache()
    _llm_tokenizer = AutoTokenizer.from_pretrained(str(_MODEL_PATH), trust_remote_code=True)
    if _llm_tokenizer.pad_token is None: _llm_tokenizer.pad_token = _llm_tokenizer.eos_token
    _llm_model = AutoModelForCausalLM.from_pretrained(str(_MODEL_PATH), torch_dtype=torch.float16, device_map=f"cuda:{_MAIN_GPU}", trust_remote_code=True).eval()
    print(f"[v18 Server] LLM VRAM: {torch.cuda.memory_allocated(_MAIN_GPU)/1e9:.1f}GB")
    print(f"[v18 Server] Ready on port 8527 | GPU{_MAIN_GPU}: {torch.cuda.get_device_name(_MAIN_GPU)}")

@app.get("/health")
async def health():
    return {"status":"ok","gpu":torch.cuda.get_device_name(_MAIN_GPU),"uptime_s":round(time.time()-_startup_time,1) if _startup_time else 0,"requests":_total_requests}

@app.get("/stats")
async def stats():
    return {"requests_total":_total_requests,"avg_ms":round(_total_ms/max(_total_requests,1),1),"uptime_s":round(time.time()-_startup_time,1) if _startup_time else 0}

def step1_yolo_and_structured(img: Image.Image):
    img_w, img_h = img.size
    results = _yolo_model.predict(source=img, imgsz=_IMGSZ, conf=_CONF, iou=_IOU, device=f"cuda:{_MAIN_GPU}", verbose=False)
    all_dets = []
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        for b in results[0].boxes:
            cid = int(b.cls[0].item()); cf = float(b.conf[0].item())
            xy = b.xyxy[0].cpu().numpy().tolist()
            cn, en = CLASS_MAP.get(cid,(f"cls_{cid}",f"cls_{cid}"))
            bw,bh = xy[2]-xy[0], xy[3]-xy[1]
            pixel_area = bw*bh
            img_ratio = pixel_area/(img_w*img_h) if img_w*img_h>0 else 0
            est_area_cm2 = img_ratio*1500
            cx = (xy[0]+xy[2])/2/max(img_w,1); cy = (xy[1]+xy[3])/2/max(img_h,1)
            loc = "左上" if cx<0.4 and cy<0.4 else "右上" if cx>0.6 and cy<0.4 else "左下" if cx<0.4 and cy>0.6 else "右下" if cx>0.6 and cy>0.6 else "左中" if cx<0.4 else "右中" if cx>0.6 else "上中" if cy<0.4 else "下中" if cy>0.6 else "中央"
            loc = f"{loc}肺野"
            sev = "severe" if cf>0.8 and img_ratio>0.1 else "moderate" if cf>0.6 and img_ratio>0.05 else "mild" if cf>0.4 else "minimal"
            all_dets.append({"class_cn":cn,"class_en":en,"class_idx":cid,"confidence":cf,"confidence_str":f"{cf*100:.1f}%","bbox":[int(xy[0]),int(xy[1]),int(xy[2]),int(xy[3])],"pixel_area":int(pixel_area),"img_ratio":round(img_ratio,5),"est_area_cm2":round(est_area_cm2,1),"location_description":loc,"severity_level":sev,"severity_cn":{"critical":"危重","severe":"重度","moderate":"中度","mild":"轻度","minimal":"轻微"}.get(sev,sev)})
    sorted_dets = sorted(all_dets, key=lambda x:x["confidence"], reverse=True)
    findings = []
    for i,det in enumerate(sorted_dets):
        db = DISEASE_KB.get(det["class_idx"],DISEASE_KB.get(6))
        findings.append({"id":i+1,"class_cn":det["class_cn"],"class_en":det["class_en"],"category":db["category"],"confidence":round(det["confidence"],4),"confidence_str":det["confidence_str"],"bbox":det["bbox"],"pixel_area":det["pixel_area"],"img_ratio":det["img_ratio"],"est_area_cm2":det["est_area_cm2"],"location_description":det["location_description"],"severity_level":det["severity_level"],"severity_cn":det["severity_cn"],"description":db["description"],"imaging_terms":db["imaging_terms"],"clinical_significance":db["clinical_significance"],"common_causes":db["common_causes"],"differential_diagnoses":db["differential_diagnoses"],"recommendations":db["recommendations"],"treatment_guidelines":db["treatment_guidelines"],"red_flags":db["red_flags"]})
    return sorted_dets, (img_w,img_h), findings, (findings[0] if findings else None)

def step2_rag_quick(sorted_dets):
    import pickle as pkl
    try: import faiss
    except ImportError: return []
    index_file = str(_KB_PATH/"index.faiss"); chunks_file = str(_KB_PATH/"chunks.pkl")
    if not os.path.exists(index_file) or not os.path.exists(chunks_file): return []
    idx = faiss.read_index(index_file)
    with open(chunks_file,'rb') as f: chunks_data = pkl.load(f)
    det_cns = [d["class_cn"] for d in sorted_dets[:5]] or ["正常胸部X线影像学表现"]
    queries = [f"胸部X线 {cn} 诊断 影像学特征 临床管理" for cn in det_cns]
    all_docs = []
    for q in queries:
        qv = _emb_model.encode([q], normalize_embeddings=True).astype("float32")
        D,I = idx.search(qv, k=8)
        for dv,i in zip(D[0],I[0]):
            if 0<=i<len(chunks_data):
                chunk = chunks_data[i]; rt = chunk["text"].strip().replace('\n',' ').replace('\t',' ')
                rt = re.sub(r'\s+',' ',rt)[:1500]
                if len(rt)<30: continue
                cn_chars = sum(1 for c in rt if '\u4e00'<=c<='\u9fff')
                if len(rt)>50 and cn_chars<10: continue
                all_docs.append({"text":rt,"score":float(dv),"source":chunk.get("source","?")})
    seen=set(); unique=[]
    for d in sorted(all_docs,key=lambda x:x["score"],reverse=True):
        key=d["text"][:80]
        if key not in seen: seen.add(key); unique.append(d)
    return unique[:5]

def _extract_paper_id(source):
    m = re.search(r'(\d{4}\.\d{4,}(?:v\d+)?)', source)
    return m.group(1) if m else None

def _build_report_prompt(sorted_dets, findings, img_w, img_h, rag_docs, is_negative):
    if is_negative:
        det_summary = "本次AI检测结果为阴性——未检出任何异常征象。"
        consistency = "（阴性结果，无需一致性分析）"
        risk_detail = "无异常发现，风险评估为低风险。"
        urgent = "无紧急处理事项。"
    else:
        items = []
        for f in findings:
            items.append(f"  {f['id']}. **{f['class_cn']}**（{f['class_en']}）\n     - 置信度: {f['confidence_str']} | 严重程度: {f['severity_cn']} | 位置: {f['location_description']}\n     - 像素面积: {f['pixel_area']}px² | 占图像: {f['img_ratio']*100:.1f}% | 估计物理面积: {f['est_area_cm2']:.1f}cm²\n     - 类别: {f['category']} | 影像特征: {f['imaging_terms']}\n     - 临床意义: {f['clinical_significance']}\n     - 常见病因: {'; '.join(f['common_causes'])}\n     - 鉴别诊断: {'; '.join(d['condition']+'('+d['probability']+'):'+d['rationale'] for d in f['differential_diagnoses'])}\n     - 建议: {'; '.join(f['recommendations'])}\n     - 治疗指南: {'; '.join(f['treatment_guidelines'])}")
        det_summary = "本次AI检测共发现 **"+str(len(findings))+"处** 异常：\n\n"+"\n".join(items)
        consistency = "患者症状信息: "+PATIENT["symptoms"]+" | 结合AI发现分析一致性。"
        risk_detail = "结合检测结果的严重程度和临床意义进行风险评估。"
        urgent = "如有红旗警示信号请列出紧急处理事项。"

    rag_text = ""
    if rag_docs:
        rag_items = []
        for i,d in enumerate(rag_docs):
            pid = _extract_paper_id(d.get("source",""))
            id_str = f" [arXiv:{pid}](https://arxiv.org/abs/{pid})" if pid else ""
            rag_items.append(f"{i+1}. 相关度={d['score']:.3f}{id_str}\n   > {d['text'][:400]}")
        rag_text = "\n".join(rag_items)

    return f"""你是一位三甲医院放射科主任医师，拥有30年胸部影像诊断经验。请基于以下AI检测数据和结构化临床信息，撰写一份完整、专业、高质量的【胸部X线医学影像AI辅助分析报告】。

[系统指令]
1. 必须全部使用中文撰写正文，不得使用英文单词或英文诊断名
2. 参考文献可使用中英文
3. 严格按照下方【报告结构模板】输出，不得遗漏任何章节
4. 每个章节内容必须充实、专业，使用正式医学语言
5. 阴性结果也要撰写详细的"未见异常"描述，不可留空
6. 直接输出最终报告，禁止任何开场白

【报告结构模板 - 必须严格按此格式输出】

# 医学影像AI辅助分析报告

**报告生成时间：** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**AI检测模型：** YOLO11L (896×896, 7分类)
**图像分辨率：** {img_w}×{img_h}

## 一、患者基本信息

| 项目 | 内容 |
|------|------|
| 姓名 | {PATIENT['name']} |
| 年龄 | {PATIENT['age']} 岁 |
| 性别 | {PATIENT['gender']} |
| 检查类型 | 胸部X线正位片（数字化摄影） |
| 主要症状 | {PATIENT['symptoms']} |
| 症状持续时间 | {PATIENT['symptom_duration']} |
| 既往病史 | {PATIENT['medical_history']} |

## 二、影像学发现

{det_summary}

## 三、影像诊断印象

[用"1. ""2. ""3. "数字编号，逐条描述各系统/区域影像学表现（阳性发现描述异常特征，阴性按肺部及气道/心脏及纵隔/胸膜及胸壁/骨骼软组织四个系统描述），每条至少80字]

## 四、鉴别诊断分析

### A. 多模态证据交叉验证
[文本-影像一致性分析：文本证据(患者主诉): {PATIENT['symptoms']} | 影像证据(AI发现): {consistency}]

### B. 鉴别诊断列表
[Markdown表格: 疾病名称 | 可能性(高/中/低) | 支持证据 | 不支持因素 | 进一步检查建议，至少列出2-3个鉴别诊断]

## 五、临床关联分析

[用"1. ""2. ""3. "数字编号，结合患者年龄({PATIENT['age']}岁)、性别({PATIENT['gender']})、症状、病史，分析临床意义和病理生理机制，3-4条]

## 六、检查局限性

[用"1. ""2. ""3. "数字编号，客观分析技术局限性：X线二维投影局限、AI检测边界、图像质量因素，3-4条]

## 七、临床建议

[用"1. ""2. ""3. "数字编号，分层次临床管理建议：紧急事项({urgent})、进一步检查、随访计划，{risk_detail}，4-6条]

## 八、总结

[3-5句精炼概括核心发现、诊断方向、后续步骤，不输出政治口号]

---

## 九、参考文献

{rag_text if rag_text else '（本次检索未发现高度相关文献）'}

[输出完毕]"""

def _clean_report(raw: str) -> str:
    raw = raw.strip().replace('\r\n','\n').replace('\r','\n')
    for kw in ['thinking','response','think','assistant','user','human']:
        while raw and raw.split('\n')[0].strip().lower()==kw:
            raw = raw.split('\n',1)[1] if '\n' in raw else ''
    while raw and raw.split('\n')[0].strip()=='':
        raw = raw.split('\n',1)[1] if '\n' in raw else ''
    mark = re.search(r'\[输出完毕\]', raw)
    if mark: raw = raw[:mark.start()]
    raw = re.sub(r'^(好的[，,]\s*)?(以下是[^\n]*\n)','',raw)
    raw = raw.replace('\\n',' ').replace('\uff5c','|')
    return raw.strip()

def _generate_report(prompt: str) -> tuple[str, str]:
    torch.cuda.set_device(_MAIN_GPU); torch.cuda.empty_cache()
    inputs = _llm_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=32768).to(f"cuda:{_MAIN_GPU}")
    t0 = time.time()
    gen_kwargs = dict(max_new_tokens=_MAX_NEW_TOKENS, do_sample=True, temperature=0.2, top_p=0.95, top_k=60, repetition_penalty=1.05, eos_token_id=_llm_tokenizer.eos_token_id, pad_token_id=_llm_tokenizer.pad_token_id or _llm_tokenizer.eos_token_id)
    try: gen_kwargs["enable_thinking"] = True
    except: pass
    try:
        with torch.no_grad(): gids = _llm_model.generate(**inputs, **gen_kwargs)
    except TypeError:
        gen_kwargs.pop("enable_thinking",None)
        with torch.no_grad(): gids = _llm_model.generate(**inputs, **gen_kwargs)
    elapsed = time.time()-t0
    raw = _llm_tokenizer.decode(gids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    think_start = raw.find(" response")
    thinking = raw[:think_start].strip() if think_start>0 else ""
    report_raw = raw[think_start:].strip() if think_start>0 else raw
    if report_raw.lower().startswith("response"): report_raw = report_raw[8:].strip()
    cleaned = _clean_report(report_raw)
    torch.cuda.empty_cache(); del inputs,gids;gc.collect()
    return cleaned, elapsed, thinking

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    global _total_requests, _total_ms
    _total_requests += 1
    t0 = time.time()
    contents = await file.read()
    if len(contents) > 20*1024*1024: raise HTTPException(400, "File too large")

    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        img.verify(); img = Image.open(io.BytesIO(contents)).convert("RGB")
    except: raise HTTPException(400, "Invalid image")

    sorted_dets, (img_w,img_h), findings, primary = step1_yolo_and_structured(img)
    is_negative = len(sorted_dets)==0
    rag_docs = step2_rag_quick(sorted_dets)
    prompt = _build_report_prompt(sorted_dets, findings, img_w, img_h, rag_docs, is_negative)
    report, gen_elapsed, thinking = _generate_report(prompt)

    elapsed_ms = (time.time()-t0)*1000; _total_ms += elapsed_ms

    # Save
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rpt_file = _OUTPUT_DIR / f"report_{ts}.md"
    with open(rpt_file,"w",encoding="utf-8") as f: f.write(report)

    return JSONResponse({"report":report,"detections":sorted_dets,"count":len(sorted_dets),"image_size":[img_w,img_h],"inference_ms":round(elapsed_ms,1),"gen_s":round(gen_elapsed,1),"total_s":round(elapsed_ms/1000,1)})

@app.get("/", response_class=HTMLResponse)
async def index():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>胸部X线AI辅助诊断系统 v18</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Microsoft YaHei','PingFang SC',sans-serif;background:linear-gradient(135deg,#0a1628 0%,#1a2a4a 100%);min-height:100vh;color:#e0e6ed}
.header{background:linear-gradient(90deg,#0d2137,#162d4a);padding:16px 24px;display:flex;align-items:center;gap:16px;border-bottom:1px solid #1e3a5f}
.header h1{font-size:20px;color:#4fc3f7;font-weight:600}
.header .badge{background:#1565c0;color:#fff;padding:4px 12px;border-radius:12px;font-size:12px}
.container{max-width:1400px;margin:0 auto;padding:24px;display:flex;gap:24px;flex-wrap:wrap}
.upload-panel{flex:1;min-width:380px;background:rgba(255,255,255,0.04);border-radius:16px;border:1px solid #1e3a5f;padding:24px}
.upload-zone{border:2px dashed #1e3a5f;border-radius:12px;padding:48px 24px;text-align:center;cursor:pointer;transition:all .3s;margin-bottom:20px}
.upload-zone:hover,.upload-zone.drag{border-color:#4fc3f7;background:rgba(79,195,247,0.05)}
.upload-zone svg{width:48px;height:48px;color:#4fc3f7;margin-bottom:12px}
.upload-zone p{color:#8899aa;font-size:14px}
.btn{display:inline-block;padding:10px 24px;border-radius:8px;font-size:14px;font-weight:500;cursor:pointer;border:none;transition:all .2s}
.btn-primary{background:linear-gradient(135deg,#1565c0,#1976d2);color:#fff}
.btn-primary:hover{background:linear-gradient(135deg,#1976d2,#2196f3);transform:translateY(-1px)}
.btn-primary:disabled{opacity:.5;cursor:not-allowed}
.btn-secondary{background:rgba(255,255,255,0.08);color:#b0bec5;border:1px solid #1e3a5f}
.btn-secondary:hover{background:rgba(255,255,255,0.12)}
#preview-area{display:none;margin-top:16px;text-align:center}
#preview-area img{max-width:100%;max-height:320px;border-radius:12px;border:1px solid #1e3a5f}
.loading{display:none;text-align:center;padding:24px}
.loading .spinner{width:40px;height:40px;border:3px solid #1e3a5f;border-top-color:#4fc3f7;border-radius:50%;animation:spin 1s linear infinite;margin:0 auto 12px}
@keyframes spin{to{transform:rotate(360deg)}}
.report-panel{flex:2;min-width:500px;background:rgba(255,255,255,0.04);border-radius:16px;border:1px solid #1e3a5f;padding:24px;max-height:85vh;overflow-y:auto}
.report-panel h2{color:#4fc3f7;font-size:18px;margin-bottom:16px}
.report-content{font-size:14px;line-height:1.8;color:#c8d6e5}
.report-content h1{font-size:22px;color:#e0e6ed;margin:16px 0 8px;border-bottom:2px solid #1565c0;padding-bottom:8px}
.report-content h2{font-size:18px;color:#4fc3f7;margin:24px 0 12px}
.report-content h3{font-size:15px;color:#81d4fa;margin:16px 0 8px}
.report-content table{width:100%;border-collapse:collapse;margin:12px 0}
.report-content th,.report-content td{border:1px solid #1e3a5f;padding:8px 12px;text-align:left;font-size:13px}
.report-content th{background:rgba(21,101,192,0.2);color:#4fc3f7;font-weight:600}
.report-content blockquote{border-left:3px solid #1565c0;padding:8px 16px;margin:12px 0;background:rgba(21,101,192,0.06);border-radius:0 8px 8px 0}
.report-content a{color:#4fc3f7;text-decoration:none}
.report-content a:hover{text-decoration:underline}
.report-content hr{border:none;border-top:1px solid #1e3a5f;margin:24px 0}
.stats-bar{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px}
.stat{background:rgba(21,101,192,0.1);padding:8px 16px;border-radius:8px;font-size:13px;color:#81d4fa}
.stat span{color:#4fc3f7;font-weight:600}
.det-badge{display:inline-block;padding:2px 8px;border-radius:6px;font-size:12px;margin:2px}
.det-badge.high{background:rgba(239,83,80,0.2);color:#ef5350;border:1px solid rgba(239,83,80,0.3)}
.det-badge.mid{background:rgba(255,167,38,0.2);color:#ffa726;border:1px solid rgba(255,167,38,0.3)}
.det-badge.low{background:rgba(102,187,106,0.2);color:#66bb6a;border:1px solid rgba(102,187,106,0.3)}
@media(max-width:768px){.container{flex-direction:column;padding:12px}.report-panel{max-height:none}}
</style>
</head>
<body>
<div class="header">
<h1>🏥 胸部X线AI辅助诊断系统</h1>
<span class="badge">v18 · Qwen3.5-4B · Thinking Mode</span>
<span class="badge" style="background:#2e7d32">YOLO11L · 7分类</span>
</div>
<div class="container">
<div class="upload-panel">
<div class="upload-zone" id="dropZone">
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
<p>拖拽胸部X线图像到此处<br>或点击选择文件</p>
<p style="margin-top:8px;font-size:12px;color:#5c7a9a">支持 JPG / PNG / DICOM，最大20MB</p>
</div>
<input type="file" id="fileInput" accept="image/*" style="display:none" multiple>
<div style="display:flex;gap:12px">
<button class="btn btn-primary" id="analyzeBtn" onclick="startAnalysis()" disabled>🔬 开始分析</button>
<button class="btn btn-secondary" onclick="clearAll()">🗑 清除</button>
</div>
<div id="preview-area"></div>
<div class="loading" id="loading">
<div class="spinner"></div>
<p style="color:#8899aa">AI正在分析中，请稍候…</p>
<p style="color:#5c7a9a;font-size:12px;margin-top:4px">启用思考模式 · 生成完整医学报告</p>
</div>
<div id="detStats" style="margin-top:12px"></div>
</div>
<div class="report-panel" id="reportPanel">
<h2>📋 医学影像分析报告</h2>
<div class="report-content" id="reportContent">
<p style="color:#5c7a9a;text-align:center;padding:40px 0">上传胸部X线图像并点击"开始分析"<br>AI将自动检测异常并生成完整的医学报告</p>
</div>
</div>
</div>
<script>
let selectedFiles=[];
const dropZone=document.getElementById('dropZone');
const fileInput=document.getElementById('fileInput');
const analyzeBtn=document.getElementById('analyzeBtn');
const previewArea=document.getElementById('previewArea');
const loading=document.getElementById('loading');
const reportContent=document.getElementById('reportContent');
const detStats=document.getElementById('detStats');
dropZone.addEventListener('click',()=>fileInput.click());
dropZone.addEventListener('dragover',e=>{e.preventDefault();dropZone.classList.add('drag')});
dropZone.addEventListener('dragleave',()=>dropZone.classList.remove('drag'));
dropZone.addEventListener('drop',e=>{e.preventDefault();dropZone.classList.remove('drag');handleFiles(e.dataTransfer.files)});
fileInput.addEventListener('change',e=>handleFiles(e.target.files));
function handleFiles(files){selectedFiles=Array.from(files).filter(f=>f.type.startsWith('image/'));if(selectedFiles.length>0){analyzeBtn.disabled=false;showPreviews()}else{analyzeBtn.disabled=true}}
function showPreviews(){previewArea.style.display='block';previewArea.innerHTML=selectedFiles.map((f,i)=>`<img src="${URL.createObjectURL(f)}" alt="预览${i+1}" style="max-width:200px;max-height:150px;margin:4px;border-radius:8px">`).join('');detStats.innerHTML=`<div class="stats-bar"><div class="stat">已选择 <span>${selectedFiles.length}</span> 张图像</div></div>`}
async function startAnalysis(){if(selectedFiles.length===0)return;analyzeBtn.disabled=true;loading.style.display='block';previewArea.style.display='none';const formData=new FormData();selectedFiles.forEach(f=>formData.append('files',f));try{const resp=await fetch('/detect',{method:'POST',body:formData});if(!resp.ok)throw new Error('Server error');const data=await resp.json();displayReport(data)}catch(e){reportContent.innerHTML=`<p style="color:#ef5350">❌ 分析失败: ${e.message}</p>`}finally{loading.style.display='none';analyzeBtn.disabled=false;detStats.innerHTML=''}}
function displayReport(data){const dets=data.detections||[];const badges=dets.map(d=>`<span class="det-badge ${d.confidence>0.8?'high':d.confidence>0.5?'mid':'low'}">${d.class_cn} ${d.confidence_str}</span>`).join(' ');detStats.innerHTML=`<div class="stats-bar"><div class="stat">检出 <span>${dets.length}</span> 处异常</div><div class="stat">推理 <span>${data.inference_ms}</span>ms</div><div class="stat">报告生成 <span>${data.gen_s}</span>s</div><div class="stat">总耗时 <span>${data.total_s}</span>s</div></div><div style="margin-top:8px">${badges}</div>`;reportContent.innerHTML=data.report.replace(/\n/g,'<br>').replace(/^# (.+)/gm,'<h1>$1</h1>').replace(/^## (.+)/gm,'<h2>$1</h2>').replace(/^### (.+)/gm,'<h3>$1</h3>').replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/(https?:\/\/[^\s)]+)/g,'<a href="$1" target="_blank">$1</a>');}
function clearAll(){selectedFiles=[];analyzeBtn.disabled=true;previewArea.style.display='none';previewArea.innerHTML='';reportContent.innerHTML='<p style="color:#5c7a9a;text-align:center;padding:40px 0">上传胸部X线图像并点击"开始分析"<br>AI将自动检测异常并生成完整的医学报告</p>';detStats.innerHTML=''}
</script>
</body>
</html>"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8527))
    print(f"[v18 Server] Starting on 0.0.0.0:{port} | GPU{_MAIN_GPU}")
    print(f"[v18 Server] Internal: http://172.22.127.93:{port}")
    print(f"[v18 Server] Sunlogin: http://lp756ik4435.vicp.fun:38647")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")