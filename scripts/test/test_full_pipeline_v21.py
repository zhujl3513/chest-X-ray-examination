import sys, os, time, gc, re, json, io, traceback
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.makedirs(str(_PROJECT_ROOT / "test_reports_v21"), exist_ok=True)

_GPU_YOLO = 1
_GPU_LLM = 0
_MAX_NEW_TOKENS = 16384
_ENABLE_THINKING = True
_YOLO_MODEL = _PROJECT_ROOT / "runs/detect/pipeline_s3_14class_transfer_896_20260522_r12/weights/best.pt"
_LLM_PATH = Path("E:/Qwen3.5-4B")
_EMBEDDING_PATH = Path("E:/Qwen3-Embedding-4B")
_RERANKER_PATH = Path("E:/qwen3-reranker-4B")
_KB_PATH = _PROJECT_ROOT / "knowledge/Qwen3-Embedding-4B_combined_v17"

_MSG = []
def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"; print(line); _MSG.append(line)

llm_model=None; llm_tokenizer=None; emb_model=None
reranker_model=None; re_tokenizer=None; yolo_model=None

def step1_load_models():
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
    from sentence_transformers import SentenceTransformer
    from ultralytics import YOLO
    global llm_model, llm_tokenizer, emb_model, reranker_model, re_tokenizer, yolo_model

    torch.cuda.set_device(_GPU_LLM)
    t0=time.time()
    log(f"[1/4] 加载 Qwen3.5-4B LLM -> GPU{_GPU_LLM}")
    llm_tokenizer = AutoTokenizer.from_pretrained(str(_LLM_PATH), trust_remote_code=True)
    if llm_tokenizer.pad_token is None: llm_tokenizer.pad_token = llm_tokenizer.eos_token
    llm_model = AutoModelForCausalLM.from_pretrained(str(_LLM_PATH), torch_dtype=torch.float16,
        device_map={"": _GPU_LLM}, trust_remote_code=True).eval()
    vram_llm = torch.cuda.memory_allocated(_GPU_LLM)/1e9
    log(f"  LLM完成 ({time.time()-t0:.1f}s) VRAM GPU{_GPU_LLM}: {vram_llm:.1f}GB")

    torch.cuda.set_device(_GPU_YOLO)
    t0=time.time()
    log(f"[2/4] 加载 Qwen3-Embedding-4B -> GPU{_GPU_YOLO}")
    emb_model = SentenceTransformer(str(_EMBEDDING_PATH), device=f"cuda:{_GPU_YOLO}")
    vram = torch.cuda.memory_allocated(_GPU_YOLO)/1e9
    log(f"  Embed完成 ({time.time()-t0:.1f}s) VRAM GPU{_GPU_YOLO}: {vram:.1f}GB")

    t0=time.time()
    log(f"[3/4] 加载 YOLO11L -> GPU{_GPU_YOLO}")
    yolo_model = YOLO(str(_YOLO_MODEL))
    yolo_model.to(f"cuda:{_GPU_YOLO}")
    vram = torch.cuda.memory_allocated(_GPU_YOLO)/1e9
    log(f"  YOLO完成 ({time.time()-t0:.1f}s) VRAM GPU{_GPU_YOLO}: {vram:.1f}GB")

    t0=time.time()
    log(f"[4/4] 加载 qwen3-reranker-4B -> GPU{_GPU_YOLO} (用完释放)")
    re_tokenizer = AutoTokenizer.from_pretrained(str(_RERANKER_PATH), trust_remote_code=True)
    reranker_model = AutoModelForSequenceClassification.from_pretrained(str(_RERANKER_PATH),
        torch_dtype=torch.float16, device_map={"": _GPU_YOLO}, trust_remote_code=True).eval()
    vram = torch.cuda.memory_allocated(_GPU_YOLO)/1e9
    log(f"  Reranker完成 ({time.time()-t0:.1f}s) VRAM GPU{_GPU_YOLO}: {vram:.1f}GB")

    log("=== VRAM ===")
    for g in [0,1]:
        a=torch.cuda.memory_allocated(g)/1e9; t=torch.cuda.get_device_properties(g).total_memory/1e9
        log(f"GPU{g}: {a:.2f}/{t:.2f}GB ({a/t*100:.0f}%)")
    return True

def step2_yolo_detect(image):
    results = yolo_model(image, imgsz=896, conf=0.1, iou=0.45, device=f"cuda:{_GPU_YOLO}")
    detections = []
    CLASS_CN = {0:"主动脉增宽",1:"肺不张",2:"钙化",3:"心脏增大",4:"肺实变",5:"间质性肺病",
                6:"浸润",7:"肺阴影",8:"结节/肿块",9:"其他病变",10:"胸腔积液",11:"胸膜增厚",
                12:"气胸",13:"肺纤维化"}
    CLASS_EN = {0:"Aortic enlargement",1:"Atelectasis",2:"Calcification",3:"Cardiomegaly",
                4:"Consolidation",5:"ILD",6:"Infiltration",7:"Lung Opacity",8:"Nodule/Mass",
                9:"Other lesion",10:"Pleural effusion",11:"Pleural thickening",12:"Pneumothorax",
                13:"Pulmonary fibrosis"}
    if results and len(results)>0:
        r=results[0]
        if hasattr(r,'boxes') and r.boxes is not None:
            for i,box in enumerate(r.boxes):
                conf=float(box.conf[0])
                if conf<0.10: continue
                cls_id=int(box.cls[0])
                xyxy=box.xyxy[0].cpu().numpy()
                x1,y1,x2,y2=map(int,xyxy)
                detections.append({"id":i+1,"class":CLASS_EN.get(cls_id,f"class{cls_id}"),
                    "class_cn":CLASS_CN.get(cls_id,f"类别{cls_id}"),"confidence":float(conf),
                    "bbox":[x1,y1,x2,y2]})
    return detections

def step3_rag_and_rerank(detections):
    import faiss, pickle as pkl
    idx_f=str(_KB_PATH/"index.faiss"); chk_f=str(_KB_PATH/"chunks.pkl")
    if not os.path.exists(idx_f) or not os.path.exists(chk_f): return []
    idx=faiss.read_index(idx_f)
    with open(chk_f,'rb') as f: chunks=pkl.load(f)
    det_cns=[d.get("class_cn","") for d in detections[:5]] or ["胸部X线"]
    queries=[f"胸部X线 {cn} 诊断 影像学特征 临床管理" for cn in det_cns if cn]
    all_docs=[]
    for q in queries:
        qv=emb_model.encode([q],normalize_embeddings=True).astype("float32")
        D,I=idx.search(qv,k=8)
        for dv,i in zip(D[0],I[0]):
            if 0<=i<len(chunks):
                ch=chunks[i]; rt=ch["text"].strip().replace('\n',' ').replace('\t',' ')
                rt=re.sub(r'\s+',' ',rt)[:1500]
                if len(rt)<30: continue
                cn_chars=sum(1 for c in rt if '\u4e00'<=c<='\u9fff')
                if cn_chars<10: continue
                all_docs.append({"text":rt,"score":float(dv),"source":ch.get("source","?")})
    reranker_loaded=False
    if reranker_model is not None:
        try:
            pairs=[]
            for d in all_docs:
                q=f"胸部X线影像学发现 临床诊断 治疗"
                pairs.append((q,d["text"]))
            if pairs:
                inputs=re_tokenizer(pairs,padding=True,truncation=True,max_length=2048,return_tensors="pt").to(f"cuda:{_GPU_YOLO}")
                with torch.no_grad():
                    scores=reranker_model(**inputs,return_dict=True).logits.view(-1).cpu().tolist()
                for d,s in zip(all_docs,scores): d["rerank_score"]=s
                all_docs.sort(key=lambda x:x.get("rerank_score",0),reverse=True)
                reranker_loaded=True
        except Exception: pass
    seen=set();unique=[]
    for d in all_docs:
        k=d["text"][:80]
        if k not in seen: seen.add(k); unique.append(d)
    return unique[:5]

def step4_llm_generate(detections, img_shape):
    global reranker_model
    iw,ih=img_shape[1],img_shape[0]
    sorted_dets=sorted(detections, key=lambda x:x["confidence"], reverse=True)
    rag_docs=step3_rag_and_rerank(sorted_dets)
    if reranker_model is not None:
        del reranker_model; reranker_model=None
    torch.cuda.set_device(_GPU_YOLO); torch.cuda.empty_cache(); gc.collect()

    _KB = {
        "气胸":{"imaging_terms":"肺纹理消失、脏层胸膜线可见","clinical_significance":"可导致呼吸衰竭",
            "common_causes":["自发性气胸","外伤"],"red_flags":["张力性气胸为急症"],
            "recommendations":["立即评估压缩程度","胸部CT进一步明确"],
            "treatment_guidelines":["轻度(<20%)观察","中度需穿刺","重度引流"]},
        "肺不张":{"imaging_terms":"肺容积减小、密度增高、叶间裂移位","clinical_significance":"可致低氧血症",
            "common_causes":["气道阻塞","术后"],"red_flags":["大面积肺不张"],
            "recommendations":["支气管镜检查","胸部CT"],
            "treatment_guidelines":["解除气道阻塞","物理治疗"]},
        "结节/肿块":{"imaging_terms":"边界清晰的类圆形高密度影","clinical_significance":"需鉴别良恶性",
            "common_causes":["良性肉芽肿","原发性肺癌"],"red_flags":["随访增大提示恶性"],
            "recommendations":["Fleischner指南管理","CT薄层评估"],
            "treatment_guidelines":["良性定期随访","恶性手术切除"]},
        "心脏增大":{"imaging_terms":"心影轮廓增大、心胸比率>0.5","clinical_significance":"心衰标志",
            "common_causes":["高血压性心脏病","心肌病"],"red_flags":["急性心衰"],
            "recommendations":["心脏超声+BNP","心电图"],
            "treatment_guidelines":["控制血压","利尿剂","专科随访"]},
        "肺实变":{"imaging_terms":"均匀密度增高影、含气支气管征","clinical_significance":"肺部感染影像学表现",
            "common_causes":["细菌性肺炎","肺水肿"],"red_flags":["合并脓毒症"],
            "recommendations":["血常规+CRP","痰培养","CT"],
            "treatment_guidelines":["经验性抗生素","氧疗","重症住院"]},
        "胸腔积液":{"imaging_terms":"肋膈角变钝、外高内低弧形","clinical_significance":"病因多样",
            "common_causes":["心力衰竭","感染","肿瘤"],"red_flags":["大量积液致呼吸困难"],
            "recommendations":["超声定位","诊断性穿刺"],
            "treatment_guidelines":["利尿","穿刺引流","对因治疗"]},
        "胸膜增厚":{"imaging_terms":"沿胸壁不规则线状高密度影","clinical_significance":"慢性过程",
            "common_causes":["陈旧性胸膜炎","结核"],"red_flags":["增厚+胸痛+消瘦警惕间皮瘤"],
            "recommendations":["对比既往影像","CT评估"],
            "treatment_guidelines":["稳定无需处理","活动性抗炎"]},
        "主动脉增宽":{"imaging_terms":"主动脉轮廓增宽、弓突出","clinical_significance":"动脉瘤潜在征兆",
            "common_causes":["高血压","动脉粥样硬化"],"red_flags":["急性胸痛排除夹层"],
            "recommendations":["监测血压","定期影像","CTA/MRA"],
            "treatment_guidelines":["控制血压","定期随访"]},
        "钙化":{"imaging_terms":"高密度钙质沉着影","clinical_significance":"多为陈旧性或良性",
            "common_causes":["陈旧性肉芽肿","错构瘤"],"red_flags":["偏心病灶警惕恶性"],
            "recommendations":["CT薄层评估形态"],
            "treatment_guidelines":["良性定期随访","不典型需活检"]},
        "间质性肺病":{"imaging_terms":"网格状、蜂窝状、磨玻璃影","clinical_significance":"弥漫性间质纤维化",
            "common_causes":["IPF","结缔组织病"],"red_flags":["急性加重致呼吸衰竭"],
            "recommendations":["HRCT明确类型","肺功能"],
            "treatment_guidelines":["抗纤维化/免疫抑制","氧疗"]},
        "浸润":{"imaging_terms":"边界模糊斑片状密度增高影","clinical_significance":"非特异性表现",
            "common_causes":["早期肺炎","病毒性肺炎"],"red_flags":["免疫抑制需警惕"],
            "recommendations":["血常规+CRP","短期CT复查"],
            "treatment_guidelines":["抗感染/抗炎","随访"]},
        "肺阴影":{"imaging_terms":"肺内不透光影，磨玻璃或实性","clinical_significance":"需进一步鉴别",
            "common_causes":["感染","ARDS/肺水肿"],"red_flags":["快速进展伴呼吸衰竭"],
            "recommendations":["短期随访","结合临床"],
            "treatment_guidelines":["针对可能病因","随访1-2周"]},
        "其他病变":{"imaging_terms":"无法归入以上类别的异常影像","clinical_significance":"需综合判断",
            "common_causes":["先天性变异","术后改变"],"red_flags":["排除恶性"],
            "recommendations":["详细记录特征","MDT讨论"],
            "treatment_guidelines":["明确诊断后按指南处理"]},
        "肺纤维化":{"imaging_terms":"网格状、蜂窝状、牵拉性支气管扩张","clinical_significance":"不可逆终末期改变",
            "common_causes":["IPF","石棉肺","药物性"],"red_flags":["急性加重死亡率>50%"],
            "recommendations":["HRCT明确UIP类型","肺功能","ILD-MDT"],
            "treatment_guidelines":["抗纤维化治疗","长期氧疗","肺康复"]},
    }

    lines=["## 影像原始数据",f"- 分辨率: {iw}x{ih}",f"- 检出: {len(sorted_dets)}处"]
    if sorted_dets:
        lines.append("\n| 序号 | 名称 | 置信度 | 位置 |")
        lines.append("|------|------|--------|------|")
        for i,d in enumerate(sorted_dets):
            cn=d.get("class_cn","?"); cf=d.get("confidence",0)
            bb=d.get("bbox",[0,0,0,0]); loc=f"({bb[0]},{bb[1]})-({bb[2]},{bb[3]})"
            lines.append(f"| {i+1} | {cn} | {cf*100:.1f}% | {loc} |")
        lines.append("\n### 知识库参考")
        for i,d in enumerate(sorted_dets[:5]):
            cn=d.get("class_cn",""); k=_KB.get(cn,{})
            if k:
                lines.append(f"\n**{cn}**: {k.get('imaging_terms','')} | {k.get('clinical_significance','')}")
                lines.append(f"病因: {'; '.join(k.get('common_causes',[]))}")

    rag_ctx="（未检索到相关文献）"
    if rag_docs:
        rag_ctx="### 医学文献\n\n"
        for i,d in enumerate(rag_docs): rag_ctx+=f"{i+1}. 相关度={d['score']:.3f}\n   > {d['text'][:400]}\n\n"

    now_str=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    data_section="\n".join(lines)
    prompt=f"""你是一位拥有30年临床经验的三甲医院放射科主任医师。请基于以下AI辅助检测数据，撰写一份完整的胸部X线医学影像AI辅助分析报告。

[核心原则]
1. 全部使用中文撰写正文
2. 严格基于提供的数据和知识撰写，严禁凭空编造
3. 对阴性结果也必须详细描述
4. 使用正式、客观、专业的医学语言
5. 直接输出完整报告，严禁"好的""以下是报告"等开场白

[患者信息]
姓名: 测试患者 | 年龄: 45岁 | 性别: 男 | 症状: 胸闷咳嗽3天 | 检查: 胸部X线正位片
既往病史: 高血压5年

[输出格式 — 完整Markdown报告]
# 医学影像AI辅助分析报告
报告时间: {now_str}

## 一、患者基本信息
表格输出姓名、年龄、性别、检查类型、症状、病史

## 二、影像学发现
总体概述(2-3句)+表格列出异常发现。逐项详析每处异常。若无异常则详细描述各系统阴性发现。

## 三、影像诊断印象
编号列出诊断印象，至少3条。

## 四、鉴别诊断分析
鉴别诊断表格(疾病名称|可能性|支持证据|不支持因素)，至少2-4项

## 五、临床关联分析
编号3-4条，结合年龄性别症状分析

## 六、检查局限性
编号3-4条

## 七、临床建议
编号4-6条

## 八、总结
3-5句概括

## 九、参考文献
{rag_ctx}
---
{data_section}

[输出完毕]"""

    torch.cuda.set_device(_GPU_LLM)
    messages=[{"role":"system","content":"你是一位拥有30年临床经验的放射科主任医师。请严格按照用户指令中的格式要求撰写完整医学报告。先进行深度思考分析，然后输出最终报告。"},
              {"role":"user","content":prompt}]
    text=llm_tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=_ENABLE_THINKING)
    inputs=llm_tokenizer(text,return_tensors="pt",truncation=True,max_length=262144).to(f"cuda:{_GPU_LLM}")
    gk=dict(max_new_tokens=_MAX_NEW_TOKENS,do_sample=True,temperature=0.6,top_p=0.95,top_k=50,
            repetition_penalty=1.03,eos_token_id=llm_tokenizer.eos_token_id,
            pad_token_id=llm_tokenizer.pad_token_id or llm_tokenizer.eos_token_id)
    t0=time.time()
    with torch.no_grad(): gids=llm_model.generate(**inputs,**gk)
    gen_time=time.time()-t0
    raw=llm_tokenizer.decode(gids[0][inputs["input_ids"].shape[1]:],skip_special_tokens=True)
    out_tokens=int(gids.shape[1]-inputs["input_ids"].shape[1])
    thinking=""; report=raw
    tp=report.find(" response")
    if tp>0: thinking=report[:tp].strip(); report=report[tp:].strip()
    if report.lower().startswith("response"): report=report[8:].strip()
    cleaned=report.strip().replace('\r\n','\n').replace('\r','\n')
    mark=re.search(r'\[输出完毕\]',cleaned)
    if mark: cleaned=cleaned[:mark.start()]
    for pfx in [r'^(好的[，,]?\s*)?(以下是[^\n]*\n)',r'^(好的[，,]?\s*)?(这是[^\n]*\n)']:
        cleaned=re.sub(pfx,'',cleaned)
    cleaned=cleaned.strip()
    log(f"  LLM生成完成: {gen_time:.1f}s, tokens={out_tokens}, thinking={len(thinking)}chars")
    return cleaned, thinking, out_tokens, gen_time

def step5_test_pdf(report_text):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    buf=io.BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,leftMargin=0.6*inch,rightMargin=0.6*inch,
        topMargin=0.5*inch,bottomMargin=0.5*inch)
    font_paths=["C:\\Windows\\Fonts\\msyh.ttc","C:\\Windows\\Fonts\\simsun.ttc","C:\\Windows\\Fonts\\simhei.ttf"]
    cn_font=None
    for fp in font_paths:
        if os.path.exists(fp):
            try: pdfmetrics.registerFont(TTFont('ChineseFont',fp)); cn_font='ChineseFont'; break
            except Exception: continue
    if cn_font is None: cn_font='Helvetica'
    styles=getSampleStyleSheet()
    body_style=styles['Normal']; body_style.fontName=cn_font; body_style.fontSize=10
    title_style=styles['Heading1']; title_style.fontName=cn_font
    h2_style=styles['Heading2']; h2_style.fontName=cn_font
    story=[Paragraph("医学影像AI辅助分析报告",title_style),Spacer(1,0.2*inch)]
    for line in report_text[:5000].split('\n'):
        line=line.strip()
        if not line: continue
        safe=line.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
        if line.startswith('#'): story.append(Paragraph(safe,h2_style))
        else: story.append(Paragraph(safe,body_style))
    doc.build(story)
    buf.seek(0)
    return buf.getvalue()

def step6_test_quality(detections):
    sys.path.insert(0,str(_PROJECT_ROOT/"scripts/report"))
    from medical_report_engine import build_structured_report, score_report_quality
    patient_info={"name":"测试患者","age":"45岁","gender":"男","symptoms":"胸闷咳嗽3天","medical_history":"高血压5年"}
    structured=build_structured_report(detections=detections,patient_info=patient_info,image_shape=(512,512,3))
    quality=score_report_quality(structured)
    return quality

def main():
    log("="*60)
    log("v21 全流程测试 — GPU0:LLM | GPU1:YOLO+Embed+Reranker(用完释放)")
    log(f"thinking={_ENABLE_THINKING} | max_tokens={_MAX_NEW_TOKENS}")
    log("="*60)
    results={}

    try:
        log("\n>>> STEP1: 加载所有模型")
        step1_load_models(); results['step1']='PASS'
    except Exception as e:
        log(f"STEP1 FAIL: {e}"); results['step1']=f'FAIL: {e}'
        traceback.print_exc(); return results

    try:
        log("\n>>> STEP2: YOLO检测 (合成图像512x512)")
        synth=np.random.randint(0,255,(512,512,3),dtype=np.uint8)
        dets=step2_yolo_detect(synth)
        log(f"  检出: {len(dets)}处"); results['step2']=f'PASS ({len(dets)} detections)'
        results['detections']=dets
    except Exception as e:
        log(f"STEP2 FAIL: {e}"); results['step2']=f'FAIL: {e}'
        traceback.print_exc(); results['detections']=[]

    try:
        log("\n>>> STEP3: RAG检索+Reranker重排")
        rag_docs=step3_rag_and_rerank(results.get('detections',[]))
        log(f"  检索到: {len(rag_docs)}条文献"); results['step3']=f'PASS ({len(rag_docs)} docs)'
    except Exception as e:
        log(f"STEP3 FAIL: {e}"); results['step3']=f'FAIL: {e}'
        traceback.print_exc()

    try:
        log("\n>>> STEP4: LLM生成报告")
        report,thinking,tokens,gen_time=step4_llm_generate(results.get('detections',[]),(512,512,3))
        log(f"  报告长度: {len(report)}字"); results['step4']=f'PASS ({len(report)} chars, {tokens} tokens, {gen_time:.1f}s)'
        results['report']=report[:500]
        results['thinking_len']=len(thinking)
        if len(thinking)>50: log(f"  思考过程: {thinking[:200]}...")
    except Exception as e:
        log(f"STEP4 FAIL: {e}"); results['step4']=f'FAIL: {e}'
        traceback.print_exc()

    try:
        log("\n>>> STEP5: PDF生成测试")
        if results.get('report'):
            pdf_bytes=step5_test_pdf(results['report'])
            log(f"  PDF大小: {len(pdf_bytes)/1024:.1f}KB"); results['step5']=f'PASS ({len(pdf_bytes)/1024:.1f}KB)'
        else: results['step5']='SKIP (no report)'
    except Exception as e:
        log(f"STEP5 FAIL: {e}"); results['step5']=f'FAIL: {e}'
        traceback.print_exc()

    try:
        log("\n>>> STEP6: 质量评分测试")
        quality=step6_test_quality(results.get('detections',[]))
        log(f"  质量评分: {quality['total_score']}/{quality['max_score']} ({quality['percentage']}%) {quality['grade']}")
        results['step6']=f"PASS ({quality['total_score']}/{quality['max_score']}, {quality['grade']})"
        results['quality']=quality
    except Exception as e:
        log(f"STEP6 FAIL: {e}"); results['step6']=f'FAIL: {e}'
        traceback.print_exc()

    passed=sum(1 for k in ['step1','step2','step3','step4','step5','step6'] if results.get(k,'').startswith('PASS'))
    log(f"\n{'='*60}")
    log(f"全流程结果: {passed}/6 通过")
    for k in ['step1','step2','step3','step4','step5','step6']:
        log(f"  {k}: {results.get(k,'?')}")
    log(f"{'='*60}")

    ts=datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path=_PROJECT_ROOT/f"test_reports_v21/v21_pipeline_test_{ts}.txt"
    with open(str(report_path),'w',encoding='utf-8') as f:
        f.write('\n'.join(_MSG))
        f.write('\n\n=== JSON ===\n')
        json.dump({k:str(v) for k,v in results.items() if k!='report'},f,ensure_ascii=False,indent=2)
    log(f"\n报告已保存: {report_path}")
    return results

if __name__=="__main__":
    main()