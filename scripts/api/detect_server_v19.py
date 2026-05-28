#!/usr/bin/env python3
"""
v19 FastAPI 服务端 — 端口8527 — 纯提示词控制 + 思考模式 + 智能体记忆
完全自包含（不依赖test文件）
"""
import sys, os, time, json, re, gc, random, io, base64, pickle as pkl, subprocess, asyncio, concurrent.futures
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts" / "report"))

_MODEL_PATH = Path("E:/Qwen3.5-4B")
_EMBEDDING_PATH = Path("E:/Qwen3-Embedding-4B")
_RERANKER_PATH = Path("E:/qwen3-reranker-4B")
_KB_PATH = Path("E:/biyesheji/knowledge/Qwen3-Embedding-4B_combined_v17")
_YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"

_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
_IMGSZ, _CONF, _IOU = 896, 0.12, 0.45
_MAX_NEW_TOKENS = 8192
_PORT = 8527

_CLASS_MAP = {
    0: ("气胸","Pneumothorax"), 1: ("肺不张","Atelectasis"),
    2: ("结节/肿块","Nodule/Mass"), 3: ("心影增大","Cardiomegaly"),
    4: ("肺实变","Consolidation"), 5: ("胸腔积液","Pleural effusion"),
    6: ("胸膜增厚","Pleural thickening"),
}

from scripts.utils.medical_knowledge_base import get_simplified_knowledge

_DISEASE_KB = get_simplified_knowledge(class_ids=[0, 1, 2, 3, 4, 5, 6])


_PATIENT = {"name":"朱晓","age":43,"gender":"男","symptoms":"无明显不适，健康体检","symptom_duration":"无","medical_history":"无"}
_OUTPUT_DIR = _PROJECT_ROOT / "runs" / "server_v19"
_RECORDS_DIR = _OUTPUT_DIR / "thinking_records"

def _desc_loc(x1,y1,x2,y2,iw,ih):
    cx=(x1+x2)/2/max(iw,1); cy=(y1+y2)/2/max(ih,1)
    return ("左上" if cx<0.4 and cy<0.4 else "右上" if cx>0.6 and cy<0.4 else "左下" if cx<0.4 and cy>0.6 else "右下" if cx>0.6 and cy>0.6 else "左中" if cx<0.4 else "右中" if cx>0.6 else "上中" if cy<0.4 else "下中" if cy>0.6 else "中央")+"肺野"

def _assess(cf,ir):
    if cf>0.8 and ir>0.1: return "重度"
    if cf>0.6 and ir>0.05: return "中度"
    if cf>0.4: return "轻度"
    return "轻微"

def _is_thesis(t): return bool(re.search(r'(arXiv|IEEE|doi\.org|conference|proceedings)',t[:400]))

def _extract_pid(s): m=re.search(r'(\d{4}\.\d{4,}(?:v\d+)?)',s); return m.group(1) if m else None

# ── 全局模型 ──
llm_model=None; llm_tokenizer=None; emb_model=None; yolo_model=None; reranker_model=None; re_tokenizer=None

def load_models():
    global llm_model,llm_tokenizer,emb_model,yolo_model,reranker_model,re_tokenizer
    from ultralytics import YOLO
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
    print(f"# 加载 YOLO: {_YOLO_BEST}"); yolo_model=YOLO(str(_YOLO_BEST))
    print(f"# 加载 Embedding: {_EMBEDDING_PATH}"); emb_model=SentenceTransformer(str(_EMBEDDING_PATH),device=f"cuda:{_MAIN_GPU}")
    print(f"# 加载 Reranker: {_RERANKER_PATH}")
    re_tokenizer=AutoTokenizer.from_pretrained(str(_RERANKER_PATH),trust_remote_code=True)
    reranker_model=AutoModelForSequenceClassification.from_pretrained(str(_RERANKER_PATH),torch_dtype=torch.float16,device_map=f"cuda:{_MAIN_GPU}").eval()
    print(f"# 加载 LLM: {_MODEL_PATH}")
    llm_tokenizer=AutoTokenizer.from_pretrained(str(_MODEL_PATH),trust_remote_code=True)
    if llm_tokenizer.pad_token is None: llm_tokenizer.pad_token=llm_tokenizer.eos_token
    llm_model=AutoModelForCausalLM.from_pretrained(str(_MODEL_PATH),torch_dtype=torch.float16,device_map=f"cuda:{_MAIN_GPU}",trust_remote_code=True).eval()
    print(f"# 模型加载完成 | GPU{_MAIN_GPU}: {torch.cuda.memory_allocated(_MAIN_GPU)/1e9:.1f}GB")

def do_rag(sorted_dets):
    import faiss
    if not _KB_PATH.exists(): return []
    idx_f,chk_f=str(_KB_PATH/"index.faiss"),str(_KB_PATH/"chunks.pkl")
    if not os.path.exists(idx_f) or not os.path.exists(chk_f): return []
    idx=faiss.read_index(idx_f)
    with open(chk_f,'rb') as f: chunks=pkl.load(f)
    det_cns=[d["class_cn"] for d in sorted_dets[:5]] or ["正常胸部"]
    queries=[f"胸部X线 {cn} 诊断 影像学特征 临床管理" for cn in det_cns]
    all_docs=[]
    for q in queries:
        qv=emb_model.encode([q],normalize_embeddings=True).astype("float32")
        D,I=idx.search(qv,k=8)
        for dv,i in zip(D[0],I[0]):
            if 0<=i<len(chunks):
                ch=chunks[i]; rt=ch["text"].strip().replace('\n',' ').replace('\t',' '); rt=re.sub(r'\s+',' ',rt)[:1500]
                if len(rt)<30: continue
                cn_chars=sum(1 for c in rt if '\u4e00'<=c<='\u9fff')
                if len(rt)>50 and cn_chars<10: continue
                if _is_thesis(rt): continue
                all_docs.append({"text":rt,"score":float(dv),"source":ch.get("source","?")})
    seen=set(); unique=[]
    for d in sorted(all_docs,key=lambda x:x["score"],reverse=True):
        k=d["text"][:80]
        if k not in seen: seen.add(k); unique.append(d)
    return unique[:5]

def _build_data_ctx(sorted_dets,img_dims):
    w,h=img_dims[0] if img_dims else (0,0)
    ctx=f"""## 影像原始数据
- 图像分辨率: {w}×{h}像素
- 检测模型: YOLO11L胸部X线七分类检测模型 (输入尺寸: {_IMGSZ}×{_IMGSZ})
- 置信度阈值: {_CONF} | IoU阈值: {_IOU}"""
    if not sorted_dets:
        ctx+="\n- 检测结果: 阴性 — 未检出任何异常征象"
    else:
        ctx+=f"\n- 检出异常总数: {len(sorted_dets)}处\n\n### 逐项检测数据\n"
        ctx+="| 序号 | 中文名称 | 英文名称 | 疾病类别 | 置信度 | 严重程度 | 位置 | 像素面积(px²) | 占图比例(%) | 估计物理面积(cm²) | bbox坐标 |\n"
        ctx+="|------|----------|----------|----------|--------|----------|------|---------------|-------------|--------------------|----------|\n"
        for i,d in enumerate(sorted_dets):
            db=_DISEASE_KB.get(d["class_idx"],_DISEASE_KB.get(6))
            ctx+=f"| {i+1} | {d['class_cn']} | {d['class_en']} | {db['category']} | {d['confidence_pct']} | {d['severity']} | {d['location']} | {d['pixel_area']} | {d['img_ratio']*100:.1f} | {d['est_area_cm2']} | ({d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}) |\n"
        ctx+="\n### 各病变医学知识库参考\n"
        for i,d in enumerate(sorted_dets):
            db=_DISEASE_KB.get(d["class_idx"],_DISEASE_KB.get(6))
            ctx+=f"""\n**病变{i+1}: {d['class_cn']}（{d['class_en']}）**
- 影像学特征: {db['imaging_terms']}
- 临床意义: {db['clinical_significance']}
- 常见病因: {'; '.join(db['common_causes'])}
- 鉴别诊断: {'; '.join(f"{dd['condition']}({dd['probability']}可能):{dd['rationale']}" for dd in db['differential_diagnoses'])}
- 建议检查: {'; '.join(db['recommendations'])}
- 治疗指南: {'; '.join(db['treatment_guidelines'])}
- 红旗警示: {'; '.join(db['red_flags'])}\n"""
    return ctx

def _build_rag_ctx(rag_docs):
    if not rag_docs: return "（未检索到相关文献）"
    ctx="### 检索到的医学文献\n\n"
    for i,d in enumerate(rag_docs):
        pid=_extract_pid(d.get("source",""))
        id_str=f"[{pid}](https://arxiv.org/abs/{pid})" if pid else ""
        ctx+=f"{i+1}. 相关度={d['score']:.3f} {id_str}\n   > {d['text'][:500]}\n\n"
    return ctx

def _build_prompt(sorted_dets,img_dims,rag_docs):
    data_ctx=_build_data_ctx(sorted_dets,img_dims)
    rag_ctx=_build_rag_ctx(rag_docs)
    return f"""你是一位拥有30年临床经验的三甲医院放射科主任医师。请基于以下AI辅助系统提供的【原始检测数据】，撰写一份完整、专业、高水平的【胸部X线医学影像AI辅助分析报告】。

[核心原则]
1. 本报告所有正文必须使用中文，参考文献可用英文
2. 必须基于下方提供的检测数据、知识库参考数据、文献数据来撰写报告
3. 严禁凭空编造不存在的检测数值或临床表现
4. 对阴性结果也必须撰写详细描述，不得留空章节
5. 使用正式、客观、专业的医学语言风格
6. 直接输出完整报告，严禁输出"好的"、"以下是报告"等任何开场白
7. 严禁输出政治内容

[报告格式]

# 医学影像AI辅助分析报告

**报告生成时间：** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**AI检测模型：** YOLO11L (胸部X线七分类, {_IMGSZ}×{_IMGSZ})
**图像分辨率：** {img_dims[0][0] if img_dims else '未知'}×{img_dims[0][1] if img_dims else '未知'}

## 一、患者基本信息

| 项目 | 内容 |\n|------|------|\n| 姓名 | {_PATIENT['name']} |\n| 年龄 | {_PATIENT['age']} 岁 |\n| 性别 | {_PATIENT['gender']} |\n| 检查类型 | 胸部X线正位片（数字化摄影） |\n| 主要症状 | {_PATIENT['symptoms']} |\n| 症状持续时间 | {_PATIENT['symptom_duration']} |\n| 既往病史 | {_PATIENT['medical_history']} |

## 二、影像学发现

先写总体概述，然后以表格列出各项异常（序号、名称、置信度、严重程度、位置、面积）。再逐项详细描述：(A)影像学特征、(B)位置与范围、(C)知识库关联分析。阴性结果按"肺部及气道"、"心脏及纵隔"、"胸膜及胸壁"、"骨骼及软组织"描述。

## 三、影像诊断印象

使用"1. ""2. "数字编号，覆盖四个系统。阳性详述特征，阴性写"未见异常"。

## 四、鉴别诊断分析

### A. 多模态证据交叉验证
分析文本-临床一致性。

### B. 鉴别诊断列表
Markdown表格：疾病名称|可能性|影像学支持证据|不支持因素|进一步检查。至少2-4项。

## 五、临床关联分析

1. 2. 3. 编号，结合患者({_PATIENT['age']}岁/{_PATIENT['gender']})、症状({_PATIENT['symptoms']})、病史({_PATIENT['medical_history']})，分析AI发现与临床表现的关联。共3-4条。

## 六、检查局限性

1. 2. 3. 编号，分析X线二维投影局限、AI模型边界、图像质量、需补充CT/超声/实验室等方面。共3-4条。

## 七、临床建议

1. 2. 3. 编号，(A)紧急事项(B)进一步检查(C)随访计划(D)生活方式建议。共4-6条。

## 八、总结

3-5句概括核心发现、诊断方向、后续步骤。

---

## 九、参考文献
{rag_ctx}
---
## 附录
{data_ctx}
[输出完毕]"""

def _clean(raw):
    raw=raw.strip().replace('\r\n','\n').replace('\r','\n')
    for kw in ['thinking','response','think','assistant','user','human']:
        while raw and raw.split('\n')[0].strip().lower()==kw:
            raw=raw.split('\n',1)[1] if '\n' in raw else ''
    while raw and raw.split('\n')[0].strip()=='':
        raw=raw.split('\n',1)[1] if '\n' in raw else ''
    mark=re.search(r'\[输出完毕\]',raw)
    if mark: raw=raw[:mark.start()]
    for pfx in [r'^(好的[，,]?\s*)?(以下是[^\n]*\n)',r'^(好的[，,]?\s*)?(这是[^\n]*\n)']:
        raw=re.sub(pfx,'',raw)
    return raw.strip()

# ── FastAPI ──
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app=FastAPI(title="胸部X线智能诊断系统 v19",version="19.0.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

@app.get("/",response_class=HTMLResponse)
async def index():
    return """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0"><title>胸部X线智能诊断系统 v19</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Microsoft YaHei',system-ui;background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);min-height:100vh;color:#e0e0e0}
.container{max-width:1100px;margin:0 auto;padding:20px}
.header{text-align:center;padding:24px 0}
.header h1{font-size:2em;background:linear-gradient(90deg,#4facfe,#00f2fe);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.header p{color:#888;margin-top:8px}
.panel{background:rgba(255,255,255,0.05);border-radius:16px;padding:28px;border:1px solid rgba(255,255,255,0.1)}
.upload-zone{border:2px dashed rgba(255,255,255,0.2);border-radius:12px;padding:36px;text-align:center;cursor:pointer;transition:.3s;margin-bottom:18px}
.upload-zone:hover{border-color:#4facfe;background:rgba(79,172,254,0.05)}
.btn-row{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}
.btn{padding:12px 32px;border:none;border-radius:8px;font-size:16px;cursor:pointer;font-weight:600;transition:.3s}
.btn-p{background:linear-gradient(135deg,#4facfe,#00f2fe);color:#000}
.btn-p:hover{transform:translateY(-2px);box-shadow:0 8px 25px rgba(79,172,254,0.3)}
.btn-p:disabled{opacity:.5;transform:none;cursor:not-allowed}
.btn-r{background:rgba(255,255,255,0.1);color:#ccc}
.preview-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;margin:14px 0}
.preview-item{position:relative;border-radius:8px;overflow:hidden;background:#000}
.preview-item img{width:100%;height:160px;object-fit:contain}
.preview-rm{position:absolute;top:4px;right:4px;width:22px;height:22px;background:rgba(255,0,0,0.7);border:none;border-radius:50%;color:#fff;cursor:pointer;font-size:12px}
.status-bar{padding:12px;background:rgba(255,255,255,0.05);border-radius:8px;margin:14px 0;display:flex;align-items:center;gap:8px;font-size:14px}
.spinner{width:18px;height:18px;border:2px solid rgba(255,255,255,0.2);border-top-color:#4facfe;border-radius:50%;animation:spin .8s linear infinite;display:none}
@keyframes spin{to{transform:rotate(360deg)}}
.err{color:#ff4757;font-size:14px;margin:8px 0}
.report{background:rgba(255,255,255,0.03);border-radius:12px;padding:22px;margin-top:18px;max-height:60vh;overflow-y:auto;line-height:1.6}
.report h1{color:#4facfe;font-size:1.5em;border-bottom:2px solid rgba(79,172,254,0.3);padding-bottom:10px;margin-bottom:16px}
.report h2{color:#00f2fe;font-size:1.15em;margin:20px 0 10px}
.report table{width:100%;border-collapse:collapse;margin:10px 0}
.report td,.report th{border:1px solid rgba(255,255,255,0.15);padding:7px 10px;font-size:13px}
.report th{background:rgba(79,172,254,0.1)}
@media(max-width:768px){.container{padding:10px}.panel{padding:16px}.header h1{font-size:1.3em}}
</style></head><body><div class="container"><div class="header"><h1>胸部X线智能诊断系统</h1><p>YOLO11L + Qwen3.5-4B + RAG | 思考模式 | v19</p></div><div class="panel"><div class="upload-zone" id="dz"><svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg><p>拖放胸部X线图片，或点击选择</p><p style="font-size:12px;color:#666;margin-top:4px">支持JPG/PNG | 最大5张</p><input type="file" id="fi" multiple accept="image/*" style="display:none"></div><div class="preview-grid" id="pg"></div><div class="btn-row"><button class="btn btn-p" id="db" onclick="go()" disabled>开始AI检测分析</button><button class="btn btn-r" onclick="reset()">清除重置</button></div><div class="status-bar"><div class="spinner" id="sp"></div><span id="st">等待上传图片...</span></div><div class="err" id="err"></div><div id="result"></div></div></div><script>
var dz=document.getElementById('dz'),fi=document.getElementById('fi'),pg=document.getElementById('pg'),db=document.getElementById('db'),sp=document.getElementById('sp'),st=document.getElementById('st'),files=[];
dz.addEventListener('click',()=>fi.click());
dz.addEventListener('dragover',e=>{e.preventDefault()});
dz.addEventListener('drop',e=>{e.preventDefault();handle(e.dataTransfer.files)});
fi.addEventListener('change',e=>handle(e.target.files));
function handle(fl){for(let f of fl){if(!f.type.startsWith('image/'))continue;files.push(f)}files=files.slice(0,5);render();db.disabled=files.length===0;st.textContent=files.length?'已选 '+files.length+' 张':'等待上传...'}
function render(){pg.innerHTML=files.map((f,i)=>'<div class="preview-item"><img src="'+URL.createObjectURL(f)+'"><button class="preview-rm" onclick="rm('+i+')">&times;</button></div>').join('')}
function rm(i){files.splice(i,1);render();db.disabled=files.length===0}
async function go(){if(!files.length)return;db.disabled=true;sp.style.display='block';st.textContent='正在AI分析...';document.getElementById('err').textContent='';var fd=new FormData();for(let f of files)fd.append('images',f);
try{var r=await fetch('/detect',{method:'POST',body:fd});if(!r.ok){var e=await r.json();throw new Error(e.detail)}var d=await r.json();st.textContent='检出'+d.detection_count+'处 | 报告'+d.total_chars+'字 | '+d.elapsed+'s';document.getElementById('result').innerHTML='<div class="report">'+d.report_markdown+'</div>'}
catch(e){document.getElementById('err').textContent='错误: '+e.message;st.textContent='失败'}finally{sp.style.display='none';db.disabled=false}}
function reset(){files=[];fi.value='';pg.innerHTML='';db.disabled=true;st.textContent='等待上传图片...';document.getElementById('err').textContent='';document.getElementById('result').innerHTML=''}
</script></body></html>"""

@app.get("/health")
async def health():
    return {"status":"ok","gpu":_MAIN_GPU,"models_loaded":llm_model is not None,"max_tokens":_MAX_NEW_TOKENS,"thinking":True}

@app.get("/stats")
async def stats():
    u=subprocess.check_output(f"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -i {_MAIN_GPU}",shell=True).decode().strip().split(", ")
    return {"gpu":_MAIN_GPU,"util":u[0],"mem_used":u[1],"mem_total":u[2]}

@app.post("/detect")
async def detect(images:list[UploadFile]=File(...)):
    t0=time.time();paths=[]
    os.makedirs(str(_OUTPUT_DIR),exist_ok=True)
    for img in images[:5]:
        p=str(_OUTPUT_DIR/img.filename)
        with open(p,"wb") as f: f.write(await img.read()); paths.append(p)

    loop=asyncio.get_event_loop()

    def _sync_detect():
        torch.cuda.set_device(_MAIN_GPU)
        raw=[]; img_dims=[]
        for ip in paths:
            im=Image.open(ip).convert("RGB"); w,h=im.size; img_dims.append((w,h))
            r=yolo_model.predict(source=im,imgsz=_IMGSZ,conf=_CONF,iou=_IOU,device=f"cuda:{_MAIN_GPU}",verbose=False)
            if r and r[0].boxes is not None and len(r[0].boxes)>0:
                for b in r[0].boxes:
                    cid=int(b.cls[0].item()); cf=float(b.conf[0].item()); xy=b.xyxy[0].cpu().numpy().tolist()
                    cn,en=_CLASS_MAP.get(cid,(f"cls_{cid}",f"cls_{cid}"))
                    bw,bh=xy[2]-xy[0],xy[3]-xy[1]; pa=bw*bh; ir=pa/(w*h) if w*h else 0
                    raw.append({"class_cn":cn,"class_en":en,"class_idx":cid,"confidence":round(cf,4),
                        "confidence_pct":f"{cf*100:.1f}%","bbox":[int(x) for x in xy],
                        "pixel_area":int(pa),"img_ratio":round(ir,5),"est_area_cm2":round(ir*1500,1),
                        "location":_desc_loc(xy[0],xy[1],xy[2],xy[3],w,h),"severity":_assess(cf,ir)})
        sorted_dets=sorted(raw,key=lambda x:x["confidence"],reverse=True)
        rag_docs=do_rag(sorted_dets)
        prompt=_build_prompt(sorted_dets,img_dims,rag_docs)

        torch.cuda.empty_cache()
        inputs=llm_tokenizer(prompt,return_tensors="pt",truncation=True,max_length=32768).to(f"cuda:{_MAIN_GPU}")
        gk=dict(max_new_tokens=_MAX_NEW_TOKENS,do_sample=True,temperature=0.15,top_p=0.95,top_k=50,
                repetition_penalty=1.03,eos_token_id=llm_tokenizer.eos_token_id,
                pad_token_id=llm_tokenizer.pad_token_id or llm_tokenizer.eos_token_id)
        with torch.no_grad(): gids=llm_model.generate(**inputs,**gk)

        raw_out=llm_tokenizer.decode(gids[0][inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        thinking=""; rr=raw_out
        tp=rr.find(" response")
        if tp>0: thinking=rr[:tp].strip(); rr=rr[tp:].strip()
        if rr.lower().startswith("response"): rr=rr[8:].strip()
        cleaned=_clean(rr)

        torch.cuda.empty_cache(); del inputs,gids; gc.collect()
        return sorted_dets,cleaned,thinking,prompt

    sorted_dets,cleaned,thinking,prompt=await loop.run_in_executor(None,_sync_detect)

    tsp=datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(str(_RECORDS_DIR),exist_ok=True)
    thk_name=f"thinking_{tsp}.txt"
    with open(str(_RECORDS_DIR/thk_name),"w",encoding="utf-8") as f:
        f.write(f"=== Qwen3.5-4B 思考 ({tsp}) ===\nmax_tokens:{_MAX_NEW_TOKENS}\n{thinking if thinking else '(无)'}")
    with open(str(_OUTPUT_DIR/f"report_{tsp}.md"),"w",encoding="utf-8") as f:
        f.write(cleaned)

    return JSONResponse({"success":True,"detection_count":len(sorted_dets),"detections":sorted_dets,
        "total_chars":len(cleaned),"elapsed":round(time.time()-t0,1),"report_markdown":cleaned,
        "thinking_file":thk_name,"max_new_tokens":_MAX_NEW_TOKENS,"enable_thinking":True,
        "architecture":"纯提示词控制输出 — 算法仅提供检测数据+KB参考+文献检索"})

if __name__=="__main__":
    print(f"\n{'#'*60}\n#  胸部X线智能诊断系统 v19")
    print(f"#  LLM: Qwen3.5-4B | enable_thinking: ON | max_tokens: {_MAX_NEW_TOKENS}")
    print(f"#  端口: {_PORT} | GPU{_MAIN_GPU}\n{'#'*60}")
    load_models()
    uvicorn.run(app,host="0.0.0.0",port=_PORT,log_level="info")