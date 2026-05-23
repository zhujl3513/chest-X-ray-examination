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

_LLM_DISEASE_KB = {
    "气胸":{"imaging_terms":"肺纹理消失、脏层胸膜线可见、肺组织向肺门压缩","clinical_significance":"可导致呼吸衰竭，张力性气胸危及生命",
        "common_causes":["自发性气胸","外伤","COPD","医源性"],"red_flags":["张力性气胸为急症需立即处理"],
        "differential_diagnoses":[{"condition":"肺大疱","probability":"中","rationale":"需鉴别薄壁含气囊腔"}],
        "recommendations":["立即评估压缩程度","观察或胸腔闭式引流","胸部CT进一步明确"],
        "treatment_guidelines":["轻度(<20%)观察","中度需穿刺抽气","重度行胸腔闭式引流"]},
    "肺不张":{"imaging_terms":"肺容积减小、密度增高、叶间裂移位、膈肌抬高","clinical_significance":"可导致通气/血流比例失调和低氧血症",
        "common_causes":["气道阻塞","胸腔积液压迫","术后","痰栓"],"red_flags":["大面积肺不张可导致严重低氧血症"],
        "differential_diagnoses":[{"condition":"肺实变","probability":"中","rationale":"均为密度增高影但容积变化不同"}],
        "recommendations":["支气管镜排除气道阻塞","胸部CT明确病因","肺功能检查"],
        "treatment_guidelines":["解除气道阻塞","胸部物理治疗","支气管镜吸痰"]},
    "结节/肿块":{"imaging_terms":"边界清晰的类圆形高密度影，大小不一","clinical_significance":"需鉴别良恶性，早期肺癌筛查核心目标",
        "common_causes":["良性肉芽肿","错构瘤","原发性肺癌","转移瘤"],"red_flags":["随访增大提示恶性可能","毛刺征+胸膜凹陷征提示肺癌"],
        "differential_diagnoses":[{"condition":"肺内淋巴结","probability":"中","rationale":"小而光滑的周围性结节需鉴别"}],
        "recommendations":["按Fleischner指南随访管理","CT薄层扫描详细评估","高风险者PET-CT或穿刺活检"],
        "treatment_guidelines":["良性结节定期随访观察","高度可疑恶性行手术切除"]},
    "心脏增大":{"imaging_terms":"心影轮廓增大、心胸比率>0.5、心脏横径增宽、心腰部饱满","clinical_significance":"心衰、心肌病、心包积液的影像学标志",
        "common_causes":["高血压性心脏病","扩张型心肌病","缺血性心肌病","瓣膜病","心包积液"],
        "red_flags":["急性心力衰竭表现","端坐呼吸+双下肢水肿"],
        "differential_diagnoses":[{"condition":"心包积液","probability":"高","rationale":"心影呈烧瓶样增大需鉴别"},{"condition":"心肌病","probability":"中","rationale":"需结合超声心动图评估"}],
        "recommendations":["心脏超声+BNP","心电图","若合并心衰症状需紧急处理"],
        "treatment_guidelines":["控制血压及基础病因","利尿剂+ACEI/ARB","心脏专科随访"]},
    "肺实变":{"imaging_terms":"均匀密度增高影、含气支气管征、边界不清、肺段/肺叶分布","clinical_significance":"最常见的肺部感染影像学表现，严重可致脓毒症",
        "common_causes":["细菌性肺炎","病毒性肺炎","吸入性肺炎","肺水肿","肺泡出血"],
        "red_flags":["合并脓毒症休克","呼吸衰竭","免疫抑制患者"],
        "differential_diagnoses":[{"condition":"肺不张","probability":"中","rationale":"均为密度增高但肺容积变化不同"},{"condition":"肺泡细胞癌","probability":"低","rationale":"慢性进展的实变需鉴别"}],
        "recommendations":["血常规+CRP+PCT","痰培养及药敏","胸部CT明确范围","CURB-65评分"],
        "treatment_guidelines":["经验性抗生素治疗","支持治疗（氧疗、补液）","重症者住院治疗"]},
    "胸腔积液":{"imaging_terms":"肋膈角变钝或消失、沿胸壁的弧形高密度影、上缘呈外高内低弧形","clinical_significance":"病因多样，可为心衰、感染、肿瘤等原因导致",
        "common_causes":["心力衰竭","感染","低蛋白血症","恶性肿瘤胸膜转移","肺栓塞"],
        "red_flags":["大量积液致呼吸困难","脓胸需紧急引流","血性积液提示恶性可能"],
        "differential_diagnoses":[{"condition":"胸膜增厚","probability":"中","rationale":"积液为游离液体而增厚为纤维化"},{"condition":"肺底积液","probability":"低","rationale":"卧位或CT可鉴别"}],
        "recommendations":["超声定位定界","诊断性胸腔穿刺","胸部CT增强扫描","BNP+心脏超声排查心衰"],
        "treatment_guidelines":["利尿（心衰性）","胸腔穿刺引流","针对病因治疗"]},
    "胸膜增厚":{"imaging_terms":"沿胸壁的不规则线状或带状高密度影，不随体位改变","clinical_significance":"通常为慢性过程，可为陈旧性病变或活动性炎症",
        "common_causes":["陈旧性胸膜炎","结核性胸膜炎","石棉接触","外伤后","间皮瘤"],
        "red_flags":["广泛增厚+胸痛+消瘦需排除间皮瘤","活动性进展提示活动性炎症"],
        "differential_diagnoses":[{"condition":"少量胸腔积液","probability":"中","rationale":"卧位胸片或超声可鉴别"},{"condition":"胸膜斑块","probability":"低","rationale":"局限性钙化性增厚需考虑石棉相关"}],
        "recommendations":["对比既往影像资料判断稳定性","若为新出现需CT进一步评估","必要时胸膜活检"],
        "treatment_guidelines":["陈旧稳定性无需特殊处理","活动性炎症需抗炎治疗","定期随访观察变化"]},
    "主动脉增宽":{"imaging_terms":"主动脉轮廓增宽、主动脉弓突出、降主动脉迂曲扩张","clinical_significance":"主动脉瘤或夹层的潜在征兆",
        "common_causes":["高血压","动脉粥样硬化","主动脉瘤","马力综合征"],"red_flags":["急性胸痛+主动脉增宽需急诊排除夹层"],
        "differential_diagnoses":[{"condition":"纵隔增宽","probability":"中","rationale":"需鉴别纵隔肿瘤或淋巴结肿大"}],
        "recommendations":["监测血压严格控制","定期影像随访","必要时CTA/MRA","血管外科会诊"],
        "treatment_guidelines":["控制血压及危险因素","动脉瘤达指征时支架/手术","定期随访6-12月"]},
    "钙化":{"imaging_terms":"高密度钙质沉着影，可位于肺实质、淋巴结、胸膜、血管壁","clinical_significance":"多为陈旧性或良性，特定分布需警惕",
        "common_causes":["陈旧性肉芽肿","肺错构瘤","矽肺","血管钙化"],"red_flags":["偏心病灶需警惕恶性"],
        "differential_diagnoses":[{"condition":"肺结节","probability":"中","rationale":"良性钙化vs恶性非钙化结节"}],
        "recommendations":["CT薄层评估钙化形态","典型良性无需处理","必要时增强扫描"],
        "treatment_guidelines":["典型良性定期随访","不典型需PET-CT/活检"]},
    "间质性肺病":{"imaging_terms":"网格状、蜂窝状、磨玻璃密度影，小叶间隔增厚","clinical_significance":"多种病因导致的弥漫性肺间质纤维化",
        "common_causes":["IPF","结缔组织病","过敏性肺炎","药物性ILD","结节病"],"red_flags":["急性加重可致呼吸衰竭"],
        "differential_diagnoses":[{"condition":"肺水肿","probability":"中","rationale":"间质水肿可呈类似网格影"}],
        "recommendations":["HRCT明确ILD类型","肺功能+弥散","风湿免疫全套","必要时BAL"],
        "treatment_guidelines":["抗纤维化/免疫抑制","戒烟","长期氧疗","肺康复"]},
    "浸润":{"imaging_terms":"边界模糊的斑片状或片状密度增高影，可单发或多发","clinical_significance":"非特异性，可为感染早期、炎症或早期肿瘤",
        "common_causes":["早期肺炎","病毒性肺炎","过敏性肺炎","嗜酸粒细胞性肺炎"],"red_flags":["免疫抑制需警惕机会性感染"],
        "differential_diagnoses":[{"condition":"肺实变","probability":"高","rationale":"实变密度更高更均匀"}],
        "recommendations":["血常规+CRP+PCT","对比既往影像","短期CT复查"],
        "treatment_guidelines":["针对病因抗感染/抗炎","短期随访观察"]},
    "肺阴影":{"imaging_terms":"肺内不透光影，可呈磨玻璃或实性密度","clinical_significance":"涵盖多种病变的通用术语，需进一步鉴别",
        "common_causes":["感染","ARDS/肺水肿","吸入性肺炎","肺泡出血"],"red_flags":["快速进展伴呼吸衰竭"],
        "differential_diagnoses":[{"condition":"肺实变","probability":"高","rationale":"实变密度更高更均匀"}],
        "recommendations":["短期影像随访","结合临床及实验室","必要时CT"],
        "treatment_guidelines":["针对最可能病因经验性治疗","短期随访1-2周"]},
    "其他病变":{"imaging_terms":"无法归入以上类别的胸部异常影像表现","clinical_significance":"需结合具体特征、临床表现和病史综合判断",
        "common_causes":["先天性变异","术后改变","异物","纵隔病变"],"red_flags":["需排除恶性病变"],
        "differential_diagnoses":[{"condition":"需逐一排除各类特定病变","probability":"N/A","rationale":"多维度鉴别"}],
        "recommendations":["详细记录影像特征","结合完整临床资料","必要时MDT讨论"],
        "treatment_guidelines":["明确诊断后按对应指南处理","诊断不明时对症支持"]},
    "肺纤维化":{"imaging_terms":"网格状、蜂窝状、牵拉性支气管扩张、肺容积减小","clinical_significance":"不可逆终末期肺部改变，可致呼吸衰竭和肺动脉高压",
        "common_causes":["IPF","结缔组织病","石棉肺","药物性","放疗后"],"red_flags":["急性加重死亡率>50%"],
        "differential_diagnoses":[{"condition":"间质性肺病","probability":"高","rationale":"ILD为广义诊断"}],
        "recommendations":["HRCT明确UIP/非UIP","肺功能+弥散+6MWT","自身抗体全套","肺动脉压评估","ILD-MDT"],
        "treatment_guidelines":["抗纤维化治疗","长期氧疗","肺康复","终末期评估肺移植","定期监测"]},
}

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
            kb=_LLM_DISEASE_KB.get(cn,{})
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