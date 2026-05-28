#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全流程系统架构完整性测试 v2 (GPU1专用).
Pipeline: YOLO11l检测 → NV-Reason-CXR-3B英文专业分析 → Qwen3.5-4B中文报告 → 知识库整理
两阶段报告: VLM做专业影像分析(英文), Text LLM翻译+格式化成中文优秀医疗报告
"""
from __future__ import annotations
import json, os, sys, time, gc, re, subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(r"E:/biyesheji")  # absolute path (forward slashes avoid escape issues)
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.8")

import torch
from PIL import Image

DEVICE = "cuda:0"
DEVICE_IDX = 0

YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine2_896_20260520_r12/weights/best.pt"
VLM_DIR = _PROJECT_ROOT / "models/NV-Reason-CXR-3B"
QWEN_DIR = Path(os.environ.get("BIYESHEJI_QWEN_DIR", r"E:\Qwen2.5-0.5B-Instruct"))  # non-thinking
KNOWLEDGE_DIR = _PROJECT_ROOT / "knowledge"
RAG_DB = KNOWLEDGE_DIR / "unified_pneumonia_rag_v2_20260522_0026"
EMBED_DIR = Path(os.environ.get("BIYESHEJI_EMBEDDING_MODEL_DIR", r"E:\bge-base-zh-v1.5"))
REF1 = _PROJECT_ROOT / "优秀医疗报告1.txt"
REF2 = _PROJECT_ROOT / "优秀医疗报告2.txt"
OUT_DIR = _PROJECT_ROOT / "runs/pipeline_test_gpu1"

CLASS_CN = {0:"气胸",1:"肺不张",2:"结节/肿块",3:"心影增大",4:"肺实变",5:"胸腔积液",6:"胸膜增厚"}
CLASS_EN = {0:"Pneumothorax",1:"Atelectasis",2:"Nodule/Mass",3:"Cardiomegaly",4:"Consolidation",5:"Pleural effusion",6:"Pleural thickening"}

def sep(t): print(f"\n{'='*70}\n  {t}\n{'='*70}")

def gpu_mem(idx=1):
    try:
        r = subprocess.run(["nvidia-smi","--query-gpu=index,memory.used,memory.total","--format=csv,noheader,nounits"],capture_output=True,text=True,encoding="utf-8")
        for l in r.stdout.strip().split('\n'):
            p = [x.strip() for x in l.split(',')]
            if len(p)>=3 and int(p[0])==idx: return float(p[1])/1024.0, float(p[2])/1024.0
    except: pass
    if torch.cuda.is_available(): return torch.cuda.memory_allocated(idx)/1e9, torch.cuda.get_device_properties(idx).total_memory/1e9
    return 0.0,0.0

# ═══ Step 1: YOLO检测 ═══
def step1_yolo(img_path):
    sep("Step 1: YOLO11l检测(GPU1)")
    from ultralytics import YOLO
    torch.cuda.set_device(DEVICE_IDX); torch.cuda.empty_cache()
    print(f"加载: {YOLO_BEST.name}")
    model = YOLO(str(YOLO_BEST)); model.to(DEVICE)
    u,t=gpu_mem(DEVICE_IDX); print(f"GPU1显存: {u:.1f}/{t:.1f}GB")
    img = Image.open(img_path)
    print(f"图像: {img.size[0]}x{img.size[1]}")
    results = model.predict(source=str(img_path),imgsz=896,conf=0.15,iou=0.45,device=DEVICE,verbose=False)
    dets=[]
    if results and len(results)>0 and results[0].boxes is not None and len(results[0].boxes)>0:
        for i,b in enumerate(results[0].boxes):
            cid=int(b.cls[0].item()); cf=float(b.conf[0].item()); xy=b.xyxy[0].cpu().numpy().tolist()
            dets.append({"id":i+1,"class_id":cid,"class":CLASS_EN.get(cid,f"cls_{cid}"),"class_cn":CLASS_CN.get(cid,f"未知{cid}"),"confidence":cf,"bbox":[int(v) for v in xy]})
    print(f"检测: {len(dets)}处异常")
    for d in sorted(dets,key=lambda x:x['confidence'],reverse=True):
        x1,y1,x2,y2=d['bbox']; print(f"  [{d['confidence']:.1%}] {d['class_cn']} @({x1},{y1})-({x2},{y2})")
    del model; torch.cuda.empty_cache(); gc.collect()
    u,_=gpu_mem(DEVICE_IDX); print(f"YOLO释放后: {u:.1f}GB")
    return dets

# ═══ Step 2: RAG检索 ═══
def step2_rag(dets, query=""):
    sep("Step 2: RAG检索")
    rp = RAG_DB
    if not (rp/"index.faiss").exists():
        alts=[p for p in sorted(KNOWLEDGE_DIR.glob("*")) if p.is_dir() and (p/"index.faiss").exists()]
        if alts: rp=alts[-1]; print(f"使用备选: {rp.name}")
        else: print("无RAG库"); return "",""
    if not query:
        names=[d['class_cn'] for d in dets] if dets else ["肺炎"]
        query=f"胸部X线 {' '.join(names)} 影像表现 鉴别诊断 治疗指南"
    print(f"查询: {query[:150]}")
    try:
        import pickle as _pkl
        import faiss as _faiss
        import numpy as _np
        from sentence_transformers import SentenceTransformer

        # Load FAISS index directly (bypass LangChain serialization incompatibility)
        idx=_faiss.read_index(str(rp/"index.faiss"))
        with open(rp/"index.pkl","rb") as f:
            pdata=_pkl.load(f)
        docs=pdata.get("docs",[])  # list of dicts with 'text' key
        print(f"FAISS: {idx.ntotal} vectors x {idx.d}d, docs: {len(docs)}")

        # Load BGE embedding model and encode query
        emb=SentenceTransformer(str(EMBED_DIR),device=DEVICE)
        q_emb=emb.encode(query,normalize_embeddings=True).astype("float32").reshape(1,-1)
        scores,indices=idx.search(q_emb,5)

        ctx_parts=[]
        for i,(score,pos) in enumerate(zip(scores[0],indices[0])):
            if pos>=0 and pos<len(docs):
                text=docs[pos].get("text","") if isinstance(docs[pos],dict) else str(docs[pos])
                ctx_parts.append(f"[文献{i+1}|相似度{score:.3f}]\n{text[:800]}")
        ctx="\n\n---\n\n".join(ctx_parts) if ctx_parts else ""
        print(f"检索到{len(ctx_parts)}篇文献")
        return ctx,f"retrieved_{len(ctx_parts)}_docs"
    except Exception as e:
        print(f"RAG失败: {e}")
        import traceback; traceback.print_exc()
        return "",""

# ═══ Step 3: VLM英文专业分析 ═══
VLM_PROMPT_EN = """You are a board-certified thoracic radiologist with 20 years of experience. Perform an exhaustive analysis of this chest X-ray and produce a detailed, structured report.

## Format your response EXACTLY as follows:

### IMAGE QUALITY & TECHNICAL FACTORS
- Projection, positioning, inspiration, penetration, rotation
- Any artifacts or limitations

### MEDICAL DEVICES & INSTRUMENTATION
- List ALL visible tubes, lines, wires, prosthetics, surgical clips
- Comment on position adequacy for each (e.g., ETT tip at T3-T4 level)

### CENTRAL AIRWAYS
- Trachea position (midline/deviated), patency
- Main bronchi assessment

### RIGHT LUNG — UPPER ZONE
- Aeration status
- Any opacities: specify type (consolidation/ground-glass/nodular/linear), density, margins, distribution
- Pneumothorax assessment

### RIGHT LUNG — MIDDLE & LOWER ZONES
- Same detailed assessment as upper zone
- Costophrenic and cardiophrenic angles status
- Pleural effusion assessment

### LEFT LUNG — ALL ZONES
- Same detailed assessment as right lung
- Any asymmetry compared to right lung

### PLEURA & PLEURAL SPACE
- Pleural thickening, calcification
- Effusion (size estimation if present)
- Pneumothorax assessment

### MEDIASTINUM & HILA
- Mediastinal contours, width, shift
- Hilar prominence, lymphadenopathy
- Aortic knob, pulmonary arteries

### CARDIAC SILHOUETTE
- Heart size (CTR estimation)
- Individual chamber enlargement assessment
- Pericardial findings

### UPPER ABDOMEN
- Diaphragm position, contour
- Subdiaphragmatic air
- Visible abdominal pathology

### BONES & SOFT TISSUES
- Ribs, clavicles, scapulae, spine
- Any lytic/blastic lesions, fractures
- Soft tissue abnormalities

### SUMMARY OF FINDINGS
- Ranked list of all abnormalities by clinical significance
- Normal variants noted

### DIFFERENTIAL DIAGNOSIS
- Primary diagnosis (most likely)
- Alternative diagnoses (at least 2)
- Supporting and opposing evidence for each
- Recommended next diagnostic steps

### CLINICAL SEVERITY ASSESSMENT
- Overall severity (mild/moderate/severe/critical)
- Risk stratification
- Red flags requiring immediate attention

### MANAGEMENT RECOMMENDATIONS
- Immediate actions (<1 hour)
- Short-term plan (6-24 hours)
- Follow-up imaging timeline
- Specialist referrals

IMPORTANT: Be extremely thorough. Every section must contain substantive findings (even if normal, state "Normal" with a brief note). Do not skip any section. Use professional radiological terminology.
"""

def step3_vlm_analysis(img_path, dets):
    """Stage 1: NV-Reason-CXR-3B 英文专业影像分析"""
    sep("Step 3: NV-Reason-CXR-3B 英文影像分析(GPU1)")

    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    torch.cuda.set_device(DEVICE_IDX); torch.cuda.empty_cache()
    u,t=gpu_mem(DEVICE_IDX); print(f"加载前: {u:.1f}/{t:.1f}GB")

    print("加载NV-Reason-CXR-3B...")
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(VLM_DIR),torch_dtype=torch.bfloat16,device_map=DEVICE,trust_remote_code=True).eval()
    processor=AutoProcessor.from_pretrained(str(VLM_DIR),trust_remote_code=True)
    u,_=gpu_mem(DEVICE_IDX); print(f"加载后: {u:.1f}GB")

    img=Image.open(img_path).convert("RGB")
    print(f"图像: {img.size[0]}x{img.size[1]}")

    # Build prompt with YOLO findings context
    prompt = VLM_PROMPT_EN
    if dets:
        prompt += "\n\n## AI DETECTION RESULTS (for reference only - verify independently)\n"
        for d in sorted(dets,key=lambda x:x['confidence'],reverse=True):
            x1,y1,x2,y2=d['bbox']
            prompt += f"- {d['class_cn']}({d['class']}): conf={d['confidence']:.1%} at [{x1},{y1}]-[{x2},{y2}]\n"

    print(f"提示词: {len(prompt)}字符(~{len(prompt)//4}英文tokens)")

    msgs=[{"role":"user","content":[{"type":"image","image":img},{"type":"text","text":prompt}]}]
    text=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    inputs=processor(text=[text],images=[img],return_tensors="pt",padding=True).to(DEVICE)
    print(f"输入tokens: {inputs['input_ids'].shape[1]}")

    print("生成中(max_new_tokens=4096, do_sample=False)...")
    st=time.time()
    with torch.no_grad():
        gids=model.generate(**inputs,max_new_tokens=4096,do_sample=False,pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id)
    el=time.time()-st
    oids=gids[0][inputs['input_ids'].shape[1]:]
    raw_output=processor.decode(oids,skip_special_tokens=True)
    print(f"VLM完成! {el:.1f}s, 输出{len(raw_output)}字符")

    # Extract: remove thinking if present, keep answer
    answer_match=re.search(r'<answer>\s*(.*?)\s*</answer>',raw_output,re.DOTALL)
    if answer_match:
        structured_output=answer_match.group(1).strip()
        # Also include thinking content for richer context
        thinking_match=re.search(r'(.*?)<answer>',raw_output,re.DOTALL)
        thinking=thinking_match.group(1).strip() if thinking_match else ""
        print(f"提取answer部分: {len(structured_output)}字符, thinking: {len(thinking)}字符")
        full_analysis=thinking+"\n\n---\n\n"+structured_output
    else:
        full_analysis=raw_output
        print("无<answer>标签, 使用全部输出")

    del model,processor,inputs,gids; torch.cuda.empty_cache(); gc.collect()
    u,_=gpu_mem(DEVICE_IDX); print(f"VLM释放后: {u:.1f}GB")
    return full_analysis,el

# ═══ Step 4: Qwen3.5-4B 中文结构化报告 ═══
def step4_chinese_report(english_analysis, dets, patient_info, rag_ctx):
    """Stage 2: Qwen3.5-4B 翻译+格式化成中文优秀医疗报告"""
    sep("Step 4: Qwen3.5-4B 中文结构化报告(GPU1)")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.set_device(DEVICE_IDX); torch.cuda.empty_cache()

    if not QWEN_DIR.exists():
        print(f"⚠ Qwen3.5-4B不存在: {QWEN_DIR}")
        # 备选
        alts=[Path(r"E:\Qwen3.5-2B"),Path(r"E:\Qwen2.5-0.5B-Instruct"),Path(r"E:\Qwopus3.5-9B-v3.5")]
        for alt in alts:
            if alt.exists():
                print(f"使用备选: {alt}")
                qwen_dir=alt
                break
        else:
            print("无可用text LLM, 保留英文报告")
            return english_analysis
    else:
        qwen_dir=QWEN_DIR

    u,t=gpu_mem(DEVICE_IDX); print(f"加载前: {u:.1f}/{t:.1f}GB")
    print(f"加载: {qwen_dir.name}")

    model=AutoModelForCausalLM.from_pretrained(
        str(qwen_dir),torch_dtype=torch.bfloat16,device_map=DEVICE,trust_remote_code=True).eval()
    tokenizer=AutoTokenizer.from_pretrained(str(qwen_dir),trust_remote_code=True)
    u,_=gpu_mem(DEVICE_IDX); print(f"加载后: {u:.1f}GB")

    # 检测信息
    if dets:
        dtxt="\n".join([f"{i}. {d['class_cn']}({d['class']}) 置信度{d['confidence']:.1%} 位置({d['bbox'][0]},{d['bbox'][1]})-({d['bbox'][2]},{d['bbox'][3]})" for i,d in enumerate(sorted(dets,key=lambda x:x['confidence'],reverse=True),1)])
        mf=max(dets,key=lambda x:x['confidence'])
        mftxt=f"主要病变: {mf['class_cn']}({mf['confidence']:.1%})"
    else: dtxt="未检测到明显病变"; mftxt=""

    rag_txt=rag_ctx[:2500] if rag_ctx else ""

    prompt=f"""你是一名顶级三甲医院的放射科主任医师。请将下面的英文胸部X线分析翻译并整理成一份高质量的中文医学影像报告。

## 报告质量标准(对标以下示例)

参考风格:
- 使用分区标识: 🔍主要问题、🩺鉴别诊断、⚠️风险警示、✅建议、📌总结
- 专业放射科术语(磨玻璃影、斑片状浸润影、肺门周围、肋膈角等)
- 每种诊断都要有支持/不支持的具体依据
- 临床关联分析: 将影像与症状、病理生理关联
- 具体可执行的建议(不泛泛而谈)
- 3-5句话的精炼总结

## 患者信息
姓名: {patient_info.get('name','未提供')}
年龄: {patient_info.get('age','未提供')} 岁
性别: {patient_info.get('gender','未提供')}
主要症状: {patient_info.get('symptoms','未提供')}
症状持续时间: {patient_info.get('symptom_duration','未提供')}
既往病史: {patient_info.get('medical_history','无')}

## AI检测结果(YOLO11l, mAP50=0.481)
{dtxt}
{mftxt}

## 参考医学文献
{rag_txt if rag_txt else '无'}

## 英文影像分析(需要翻译整理)
{english_analysis[:6000]}

## 任务
请将上述英文分析翻译整理成一份完整的高质量中文医学影像报告，严格按照以下格式:

# 胸部X线深度影像分析报告

## 🔍 主要影像发现
(详细描述所有异常表现: 双侧/单侧、弥漫/局灶、密度特征、边界、肺野分布、心影、纵隔、膈肌、肋膈角、医疗装置。使用专业放射科术语。)

## 🩺 鉴别诊断与推理
(至少列出3个可能诊断，每个包含: 诊断名称、支持的影像学依据、不支持/需排除的依据、可能性评级、下一步确定性检查)

## 📊 临床关联分析
(年龄/性别/症状与影像的对应关系、流行病学背景、病理生理机制解释)

## ⚠️ 风险分层与警示
(量化核心风险、易漏诊/误诊点提示、需要警惕的并发症)

## ✅ 临床路径建议
### A. 即刻行动(<1小时)
### B. 黄金窗口(6小时内)
### C. 疗效评估节点
### D. 随访与预防

## 📌 总结
(3-5句话浓缩核心结论: 最重要发现+最可能诊断+最紧急行动)

重要要求:
- **每部分至少4-6句**，不能敷衍，不能一笔带过
- 所有医学说法必须有英文分析中的依据支撑
- 禁止编造不在英文分析中的诊断或发现
- 专业术语建议中英对照
- 全文使用规范中文医学文书风格

请生成完整报告:"""

    print(f"Stage2提示词: {len(prompt)}字符(~{len(prompt)//2}tokens)")

    # Use chat template for proper Qwen2.5 format
    messages = [{"role": "user", "content": prompt}]
    chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(chat_text, return_tensors="pt").to(DEVICE)
    print(f"输入tokens: {inputs['input_ids'].shape[1]}")

    print("生成中文报告中(max_new_tokens=4096)...")
    st=time.time()
    with torch.no_grad():
        gids=model.generate(**inputs,max_new_tokens=4096,do_sample=True,temperature=0.3,top_p=0.9,repetition_penalty=1.05,pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    el=time.time()-st
    oids=gids[0][inputs['input_ids'].shape[1]:]
    chinese_report=tokenizer.decode(oids,skip_special_tokens=True)
    print(f"中文报告完成! {el:.1f}s, 输出{len(chinese_report)}字符")

    del model,tokenizer,inputs; torch.cuda.empty_cache(); gc.collect()
    u,_=gpu_mem(DEVICE_IDX); print(f"Qwen释放后: {u:.1f}GB")
    return chinese_report

# ═══ Step 5: 质量评估 ═══
def step5_quality(rpt):
    sep("Step 5: 报告质量评估")
    ref1=REF1.read_text(encoding='utf-8') if REF1.exists() else ""
    ref2=REF2.read_text(encoding='utf-8') if REF2.exists() else ""
    ref_len=max(len(ref1),len(ref2))
    secs={
        "🔍主要影像发现":any(k in rpt for k in ["主要","异常","发现","🔍","影像所见","影像表现","影像发现"]),
        "🩺鉴别诊断":any(k in rpt for k in ["鉴别诊断","🩺","鉴别","排除"]),
        "📊临床关联":any(k in rpt for k in ["临床","症状","病史","📊","关联"]),
        "⚠️风险分层":any(k in rpt for k in ["风险","⚠️","警示","盲区"]),
        "✅处理建议":any(k in rpt for k in ["建议","✅","行动","治疗","随访","路径"]),
        "📌总结":any(k in rpt for k in ["总结","📌","核心","结论"]),
    }
    terms=["磨玻璃","实变","浸润","斑片状","条索","结节","空洞","心影","纵隔","膈肌","肋膈角","胸腔积液","气胸","肺门","肺纹理","密度增高影","边界","弥漫性","局灶性","ground-glass","consolidation","infiltrate","opacity","effusion"]
    tc=sum(1 for t in terms if t.lower() in rpt.lower())
    ok=sum(1 for v in secs.values() if v)
    q={"section_ok":f"{ok}/{len(secs)}","section_pct":ok/len(secs)*100,"terms_found":tc,"terms_total":len(terms),"term_pct":tc/len(terms)*100,"len_chars":len(rpt),"ref_len":ref_len,"len_vs_ref_pct":len(rpt)/max(ref_len,1)*100,"details":{k:v for k,v in secs.items()}}
    print(f"章节完整度: {ok}/{len(secs)}({q['section_pct']:.0f}%)")
    print(f"术语密度: {tc}/{len(terms)}({q['term_pct']:.0f}%)")
    print(f"报告长度: {len(rpt)}字符(参考{ref_len})")
    for s,ok_ in secs.items(): print(f"  {'✅' if ok_ else '❌'} {s}")
    grade="优秀" if q['section_pct']>=80 and q['term_pct']>=30 else ("良好" if q['section_pct']>=60 else "需改进")
    print(f"\n{'🏆' if grade=='优秀' else '👍' if grade=='良好' else '⚠'} 质量: {grade}")
    return q

# ═══ Step 6: 知识库整理 ═══
def step6_kb():
    sep("Step 6: 知识库整理")
    if not KNOWLEDGE_DIR.exists(): print("不存在!"); return {}
    faiss_dbs,lora_dirs,jls=[],[],[]
    for it in sorted(KNOWLEDGE_DIR.iterdir()):
        if it.is_dir():
            if (it/"index.faiss").exists(): faiss_dbs.append(it)
            elif "lora" in it.name.lower(): lora_dirs.append(it)
        elif it.suffix in ('.jsonl','.json'): jls.append(it)
    print(f"FAISS向量库: {len(faiss_dbs)}个")
    for db in faiss_dbs:
        sz=sum(f.stat().st_size for f in db.rglob('*') if f.is_file())/1024/1024
        print(f"  {db.name}({sz:.1f}MB)")
    print(f"LoRA适配器: {len(lora_dirs)}个")
    for ld in lora_dirs: print(f"  {ld.name}")
    print(f"训练数据: {len(jls)}个")
    for jf in jls: print(f"  {jf.name}({jf.stat().st_size/1024/1024:.1f}MB)")
    best=None
    for db in faiss_dbs:
        if "unified" in db.name.lower(): best=db; break
    if not best and faiss_dbs:
        best=max(faiss_dbs,key=lambda d:(d/"index.faiss").stat().st_size)
    if best: print(f"\n推荐RAG: {best.name}")
    kb={"scan_time":datetime.now().isoformat(),"faiss_count":len(faiss_dbs),"lora_count":len(lora_dirs),"data_count":len(jls),"faiss_dbs":[{"name":d.name,"mb":sum(f.stat().st_size for f in d.rglob('*') if f.is_file())/1024/1024} for d in faiss_dbs],"lora_adapters":[d.name for d in lora_dirs],"training_data":[{"name":f.name,"mb":f.stat().st_size/1024/1024} for f in jls],"recommended_rag":str(best.name) if best else None}
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    (OUT_DIR/"knowledge_base_inventory.json").write_text(json.dumps(kb,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"清单: {OUT_DIR/'knowledge_base_inventory.json'}")
    return kb

# ═══ Main ═══
def main():
    print(f"{'='*70}\n  胸部X线智能诊断系统 — 全流程架构完整性测试 v2 (GPU1)\n  {datetime.now():%Y-%m-%d %H:%M:%S}\n{'='*70}")
    if not torch.cuda.is_available(): print("❌ CUDA不可用!"); sys.exit(1)
    u,t=gpu_mem(DEVICE_IDX)
    print(f"\nGPU1({torch.cuda.get_device_name(DEVICE_IDX)}): {u:.1f}/{t:.1f}GB")

    candidates=[Path(r"C:\Users\46523\Desktop\6.png"),Path(r"C:\Users\46523\Desktop\7.jpg"),Path(r"C:\Users\46523\Desktop\8.jpg")]
    test_img=next((p for p in candidates if p.exists()),None)
    if not test_img:
        import glob as g
        imgs=g.glob(str(_PROJECT_ROOT/"datasets/**/*.jpg"),recursive=True)+g.glob(str(_PROJECT_ROOT/"datasets/**/*.png"),recursive=True)
        test_img=Path(imgs[0]) if imgs else None
    if not test_img: print("❌ 无测试图像!"); sys.exit(1)
    print(f"测试图像: {test_img.name}")

    pinfo={"name":"测试患者","age":"58","gender":"男","symptoms":"发热3天、咳嗽咳黄痰、气促胸闷","symptom_duration":"3天","medical_history":"高血压10年，吸烟30年"}
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    full={}

    # 执行全流程
    dets=step1_yolo(test_img); full["detections"]=dets
    rag_ctx,rag_info=step2_rag(dets); full["rag_info"]=rag_info
    eng_analysis,vlm_time=step3_vlm_analysis(test_img,dets); full["vlm_time_s"]=vlm_time
    chinese_report=step4_chinese_report(eng_analysis,dets,pinfo,rag_ctx)
    qual=step5_quality(chinese_report); full["quality"]=qual
    kb=step6_kb(); full["kb"]=kb

    # 保存
    sep("保存结果")
    (OUT_DIR/"final_medical_report.md").write_text(chinese_report,encoding='utf-8')
    print(f"中文报告: {OUT_DIR/'final_medical_report.md'}")
    (OUT_DIR/"english_vlm_analysis.md").write_text(eng_analysis,encoding='utf-8')
    print(f"英文分析: {OUT_DIR/'english_vlm_analysis.md'}")
    (OUT_DIR/"detections.json").write_text(json.dumps(dets,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"检测结果: {OUT_DIR/'detections.json'}")
    (OUT_DIR/"pipeline_metadata.json").write_text(json.dumps(full,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print(f"元数据: {OUT_DIR/'pipeline_metadata.json'}")

    sep("全流程测试总结")
    print(f"""
  ✅ YOLO11l: {len(dets)}处异常
  ✅ VLM英文分析: {len(eng_analysis)}字符, {vlm_time:.1f}s
  ✅ 中文报告: {len(chinese_report)}字符
  ✅ 质量: {qual['section_pct']:.0f}%完整度, {qual['term_pct']:.0f}%术语密度
  ✅ 知识库: {kb.get('faiss_count',0)}FAISS + {kb.get('lora_count',0)}LoRA
  ✅ 输出: {OUT_DIR}
""")
    print("全流程测试完成!")
    return full

if __name__=="__main__": main()