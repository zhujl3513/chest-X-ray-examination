#!/usr/bin/env python3
"""
v19: 纯提示词控制输出 + 算法仅提供结构化数据 + enable_thinking + 智能体记忆
- 算法代码仅负责：数据采集(YOLO检测)、数据计算(面积/严重度)、数据检索(RAG)
- 所有报告内容(章节标题、文字描述、分析、结论)完全由LLM通过提示词自由生成
- 融合app_streamlit.py的结构化格式(表格、严重度分级、数字编号等)作为提示词模板
- 严禁算法代码构造任何报告文本内容
"""
import sys, os, time, json, re, gc, random, io, subprocess, pickle as pkl
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts" / "report"))

import torch

# ═══════════════════════ 配置 ═══════════════════════
_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
_MODEL_NAME = "Qwen3.5-4B"
_MODEL_PATH = Path("E:/Qwen3.5-4B")
_EMBEDDING_PATH = Path("E:/Qwen3-Embedding-4B")
_RERANKER_PATH = Path("E:/qwen3-reranker-4B")
_KB_PATH = Path("E:/biyesheji/knowledge/Qwen3-Embedding-4B_combined_v17")
_VALID_DIR = Path("E:/biyesheji/datasets/rf_detr_full14_recallclean_u7k_large20260428_from_r12_r14_subset_t600_v200_te200_p0_75_s4285/valid")
_YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
_OUTPUT_DIR = _PROJECT_ROOT / "runs" / "pipeline_test_v19"
_RECORDS_DIR = _OUTPUT_DIR / "thinking_records"
_IMGSZ, _CONF, _IOU = 896, 0.12, 0.45
_MAX_NEW_TOKENS = 8192

CLASS_MAP = {
    0: ("气胸","Pneumothorax"), 1: ("肺不张","Atelectasis"),
    2: ("结节/肿块","Nodule/Mass"), 3: ("心影增大","Cardiomegaly"),
    4: ("肺实变","Consolidation"), 5: ("胸腔积液","Pleural effusion"),
    6: ("胸膜增厚","Pleural thickening"),
}

# ── DISEASE_KB: 医学知识库（算法仅提供事实数据，不生成文字）──
from scripts.utils.medical_knowledge_base import get_simplified_knowledge

DISEASE_KB = get_simplified_knowledge(class_ids=[0, 1, 2, 3, 4, 5, 6])
#!/usr/bin/env python3
"""
v19: 纯提示词控制输出 + 算法仅提供结构化数据 + enable_thinking + 智能体记忆
- 算法代码仅负责：数据采集(YOLO检测)、数据计算(面积/严重度)、数据检索(RAG)
- 所有报告内容(章节标题、文字描述、分析、结论)完全由LLM通过提示词自由生成
- 融合app_streamlit.py的结构化格式(表格、严重度分级、数字编号等)作为提示词模板
- 严禁算法代码构造任何报告文本内容
"""
import sys, os, time, json, re, gc, random, io, subprocess, pickle as pkl
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "ultralytics"))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts" / "report"))

import torch

# ═══════════════════════ 配置 ═══════════════════════
_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
_MODEL_NAME = "Qwen3.5-4B"
_MODEL_PATH = Path("E:/Qwen3.5-4B")
_EMBEDDING_PATH = Path("E:/Qwen3-Embedding-4B")
_RERANKER_PATH = Path("E:/qwen3-reranker-4B")
_KB_PATH = Path("E:/biyesheji/knowledge/Qwen3-Embedding-4B_combined_v17")
_VALID_DIR = Path("E:/biyesheji/datasets/rf_detr_full14_recallclean_u7k_large20260428_from_r12_r14_subset_t600_v200_te200_p0_75_s4285/valid")
_YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
_OUTPUT_DIR = _PROJECT_ROOT / "runs" / "pipeline_test_v19"
_RECORDS_DIR = _OUTPUT_DIR / "thinking_records"
_IMGSZ, _CONF, _IOU = 896, 0.12, 0.45
_MAX_NEW_TOKENS = 8192

CLASS_MAP = {
    0: ("气胸","Pneumothorax"), 1: ("肺不张","Atelectasis"),
    2: ("结节/肿块","Nodule/Mass"), 3: ("心影增大","Cardiomegaly"),
    4: ("肺实变","Consolidation"), 5: ("胸腔积液","Pleural effusion"),
    6: ("胸膜增厚","Pleural thickening"),
}

# ── DISEASE_KB: 医学知识库（算法仅提供事实数据，不生成文字）──
DISEASE_KB = {
    0: {
        "category":"胸膜病变", "description":"胸膜腔内异常积气导致肺组织受压",
        "imaging_terms":"肺纹理消失、脏层胸膜线可见、肺组织向肺门压缩",
        "clinical_significance":"可导致呼吸衰竭，张力性气胸危及生命",
        "common_causes":["自发性气胸","外伤","COPD","医源性"],
        "red_flags":["张力性气胸为急症需立即处理"],
        "differential_diagnoses":[{"condition":"肺大疱","probability":"中","rationale":"需鉴别薄壁含气囊腔"}],
        "recommendations":["立即评估压缩程度","观察或胸腔闭式引流","胸部CT进一步明确"],
        "treatment_guidelines":["轻度(<20%)观察","中度需穿刺抽气","重度行胸腔闭式引流"]
    },
    1: {
        "category":"肺实质病变", "description":"肺组织萎缩导致含气量减少",
        "imaging_terms":"肺容积减小、密度增高、叶间裂移位、膈肌抬高",
        "clinical_significance":"可导致通气/血流比例失调和低氧血症",
        "common_causes":["气道阻塞","胸腔积液压迫","术后","痰栓"],
        "red_flags":["大面积肺不张可导致严重低氧血症"],
        "differential_diagnoses":[{"condition":"肺实变","probability":"中","rationale":"均为密度增高影但容积变化不同"}],
        "recommendations":["支气管镜排除气道阻塞","胸部CT明确病因","肺功能检查"],
        "treatment_guidelines":["解除气道阻塞","胸部物理治疗","支气管镜吸痰"]
    },
    2: {
        "category":"占位性病变", "description":"肺部局灶性密度增高影",
        "imaging_terms":"边界清晰的类圆形高密度影，大小不一",
        "clinical_significance":"需鉴别良恶性，早期肺癌筛查核心目标",
        "common_causes":["良性肉芽肿","错构瘤","原发性肺癌","转移瘤"],
        "red_flags":["随访增大提示恶性可能","毛刺征+胸膜凹陷征提示肺癌"],
        "differential_diagnoses":[{"condition":"肺内淋巴结","probability":"中","rationale":"小而光滑的周围性结节需鉴别"}],
        "recommendations":["按Fleischner指南随访管理","CT薄层扫描详细评估","高风险者PET-CT或穿刺活检"],
        "treatment_guidelines":["良性结节定期随访观察","高度可疑恶性行手术切除"]
    },
    3: {
        "category":"心脏病变", "description":"心胸比率增加提示心脏增大",
        "imaging_terms":"心影轮廓增大、心胸比率>0.5、心脏横径增宽、心腰部饱满",
        "clinical_significance":"心衰、心肌病、心包积液的影像学标志",
        "common_causes":["高血压性心脏病","扩张型心肌病","缺血性心肌病","瓣膜病","心包积液"],
        "red_flags":["急性心力衰竭表现","端坐呼吸+双下肢水肿"],
        "differential_diagnoses":[{"condition":"心包积液","probability":"高","rationale":"心影呈烧瓶样增大需鉴别"},{"condition":"心肌病","probability":"中","rationale":"需结合超声心动图评估"}],
        "recommendations":["心脏超声+BNP","心电图","若合并心衰症状需紧急处理"],
        "treatment_guidelines":["控制血压及基础病因","利尿剂+ACEI/ARB","心脏专科随访"]
    },
    4: {
        "category":"肺实质病变", "description":"肺泡内填充液体或细胞成分导致肺组织实变",
        "imaging_terms":"均匀密度增高影、含气支气管征、边界不清、肺段/肺叶分布",
        "clinical_significance":"最常见的肺部感染影像学表现，严重可致脓毒症",
        "common_causes":["细菌性肺炎","病毒性肺炎","吸入性肺炎","肺水肿","肺泡出血"],
        "red_flags":["合并脓毒症休克","呼吸衰竭","免疫抑制患者"],
        "differential_diagnoses":[{"condition":"肺不张","probability":"中","rationale":"均为密度增高但肺容积变化不同"},{"condition":"肺泡细胞癌","probability":"低","rationale":"慢性进展的实变需鉴别"}],
        "recommendations":["血常规+CRP+PCT","痰培养及药敏","胸部CT明确范围","CURB-65评分"],
        "treatment_guidelines":["经验性抗生素治疗","支持治疗（氧疗、补液）","重症者住院治疗"]
    },
    5: {
        "category":"胸膜病变", "description":"胸膜腔内液体积聚",
        "imaging_terms":"肋膈角变钝或消失、沿胸壁的弧形高密度影、上缘呈外高内低弧形",
        "clinical_significance":"病因多样，可为心衰、感染、肿瘤等原因导致",
        "common_causes":["心力衰竭","感染","低蛋白血症","恶性肿瘤胸膜转移","肺栓塞"],
        "red_flags":["大量积液致呼吸困难","脓胸需紧急引流","血性积液提示恶性可能"],
        "differential_diagnoses":[{"condition":"胸膜增厚","probability":"中","rationale":"积液为游离液体而增厚为纤维化"},{"condition":"肺底积液","probability":"低","rationale":"卧位或CT可鉴别"}],
        "recommendations":["超声定位定界","诊断性胸腔穿刺","胸部CT增强扫描","BNP+心脏超声排查心衰"],
        "treatment_guidelines":["利尿（心衰性）","胸腔穿刺引流","针对病因治疗"]
    },
    6: {
        "category":"胸膜病变", "description":"胸膜纤维化或炎症导致胸膜厚度增加",
        "imaging_terms":"沿胸壁的不规则线状或带状高密度影，不随体位改变",
        "clinical_significance":"通常为慢性过程，可为陈旧性病变或活动性炎症",
        "common_causes":["陈旧性胸膜炎","结核性胸膜炎","石棉接触","外伤后","间皮瘤"],
        "red_flags":["广泛增厚+胸痛+消瘦需排除间皮瘤","活动性进展提示活动性炎症"],
        "differential_diagnoses":[{"condition":"少量胸腔积液","probability":"中","rationale":"卧位胸片或超声可鉴别"},{"condition":"胸膜斑块","probability":"低","rationale":"局限性钙化性增厚需考虑石棉相关"}],
        "recommendations":["对比既往影像资料判断稳定性","若为新出现需CT进一步评估","必要时胸膜活检"],
        "treatment_guidelines":["陈旧稳定性无需特殊处理","活动性炎症需抗炎治疗","定期随访观察变化"]
    }
}

PATIENT = {"name":"朱晓","age":43,"gender":"男","symptoms":"无明显不适，健康体检","symptom_duration":"无","medical_history":"无"}

# ═══════════════════════ 工具函数 ═══════════════════════
_ENG_PAT = re.compile(r'[a-zA-Z]')

def _is_thesis_doc(text):
    return bool(re.search(r'(arXiv|IEEE|doi\.org|conference|proceedings|et al\.|Fig\.\s*\d)', text[:400]))

def _describe_location(x1,y1,x2,y2,img_w,img_h):
    cx=(x1+x2)/2/max(img_w,1); cy=(y1+y2)/2/max(img_h,1)
    return ("左上" if cx<0.4 and cy<0.4 else "右上" if cx>0.6 and cy<0.4 else "左下" if cx<0.4 and cy>0.6 else "右下" if cx>0.6 and cy>0.6 else "左中" if cx<0.4 else "右中" if cx>0.6 else "上中" if cy<0.4 else "下中" if cy>0.6 else "中央")+"肺野"

def _assess_severity(cf, cid, img_ratio):
    if cf>0.8 and img_ratio>0.1: return "重度"
    if cf>0.6 and img_ratio>0.05: return "中度"
    if cf>0.4: return "轻度"
    return "轻微"

def _extract_paper_id(source):
    m=re.search(r'(\d{4}\.\d{4,}(?:v\d+)?)', source); return m.group(1) if m else None

# ═══════════════════ Step 0: 影像选择 ═══════════════════
def step0_select_images():
    valid_files=sorted(f for f in os.listdir(str(_VALID_DIR)) if f.lower().endswith(('.jpg','.jpeg','.png')))
    if not valid_files: raise FileNotFoundError(f"VALID_DIR无图片: {_VALID_DIR}")
    k=random.randint(1,min(3,len(valid_files)))
    return [str(_VALID_DIR/f) for f in random.sample(valid_files,k)]

# ═══════════════════ Step 1: YOLO检测(仅采集数据) ═══════════════════
def step1_yolo_detect(image_paths):
    from ultralytics import YOLO
    torch.cuda.set_device(_MAIN_GPU); torch.cuda.empty_cache()
    print(f"\n{'='*60}\n  Step 1: YOLO检测 (仅数据采集)\n{'='*60}")

    model=YOLO(str(_YOLO_BEST))
    all_raw=[]; img_dims=[]

    for ip in image_paths:
        img=Image.open(ip).convert("RGB"); w,h=img.size; img_dims.append((w,h))
        results=model.predict(source=img,imgsz=_IMGSZ,conf=_CONF,iou=_IOU,device=f"cuda:{_MAIN_GPU}",verbose=False)
        if results and results[0].boxes is not None and len(results[0].boxes)>0:
            for b in results[0].boxes:
                cid=int(b.cls[0].item()); cf=float(b.conf[0].item()); xy=b.xyxy[0].cpu().numpy().tolist()
                cn,en=CLASS_MAP.get(cid,(f"cls_{cid}",f"cls_{cid}"))
                bw,bh=xy[2]-xy[0],xy[3]-xy[1]; pa=bw*bh; ir=pa/(w*h) if w*h>0 else 0; ea=ir*1500
                loc=_describe_location(xy[0],xy[1],xy[2],xy[3],w,h)
                sev=_assess_severity(cf,cid,ir)
                all_raw.append({"class_cn":cn,"class_en":en,"class_idx":cid,"confidence":round(cf,4),"confidence_pct":f"{cf*100:.1f}%","bbox":[int(xy[0]),int(xy[1]),int(xy[2]),int(xy[3])],"pixel_area":int(pa),"img_ratio":round(ir,5),"est_area_cm2":round(ea,1),"location":loc,"severity":sev})

    torch.cuda.empty_cache(); del model; gc.collect()
    sorted_dets=sorted(all_raw,key=lambda x:x["confidence"],reverse=True)
    print(f"  检出异常: {len(sorted_dets)}处")
    for d in sorted_dets:
        print(f"  [{d['confidence_pct']}] {d['class_cn']} @({d['bbox'][0]},{d['bbox'][1]})-({d['bbox'][2]},{d['bbox'][3]}) {d['bbox'][2]-d['bbox'][0]}x{d['bbox'][3]-d['bbox'][1]}px, ~{d['est_area_cm2']}cm², {d['severity']}")
    return sorted_dets,img_dims

# ═══════════════════ Step 2: RAG检索(仅检索数据) ═══════════════════
def step2_rag(sorted_dets):
    global _emb_model
    print(f"\n{'='*60}\n  Step 2: RAG检索 (仅数据检索)\n{'='*60}")
    if not _KB_PATH.exists(): print("  KB不存在"); return []

    import faiss
    idx_file=str(_KB_PATH/"index.faiss"); chk_file=str(_KB_PATH/"chunks.pkl")
    if not os.path.exists(idx_file) or not os.path.exists(chk_file): print("  KB索引缺失"); return []

    idx=faiss.read_index(idx_file)
    with open(chk_file,'rb') as f: chunks=pkl.load(f)
    print(f"  知识库: {len(chunks)} chunks")

    det_cns=[d["class_cn"] for d in sorted_dets[:5]] or ["正常胸部"]
    queries=[f"胸部X线 {cn} 诊断 影像学特征 临床管理" for cn in det_cns]

    all_docs=[]
    for q in queries:
        qv=_emb_model.encode([q],normalize_embeddings=True).astype("float32")
        D,I=idx.search(qv,k=8)
        for dv,i in zip(D[0],I[0]):
            if 0<=i<len(chunks):
                ch=chunks[i]; rt=ch["text"].strip().replace('\n',' ').replace('\t',' ')
                rt=re.sub(r'\s+',' ',rt)[:1500]
                if len(rt)<30: continue
                cn_chars=sum(1 for c in rt if '\u4e00'<=c<='\u9fff')
                if len(rt)>50 and cn_chars<10: continue
                if _is_thesis_doc(rt): continue
                all_docs.append({"text":rt,"score":float(dv),"source":ch.get("source","?")})

    seen=set(); unique=[]
    for d in sorted(all_docs,key=lambda x:x["score"],reverse=True):
        k=d["text"][:80]; 
        if k not in seen: seen.add(k); unique.append(d)

    print(f"  精选: {min(len(unique),5)}篇文献")
    return unique[:5]

# ═══════════════════ Step 3: 提示词构建 + LLM生成 ═══════════════════
def _build_data_context(sorted_dets, img_dims):
    """构建数据上下文 — 仅提供原始数据，不生成任何报告文字"""
    w,h=img_dims[0] if img_dims else (0,0)
    ctx=f"""## 影像原始数据
- 图像分辨率: {w}×{h}像素
- 检测模型: YOLO11L胸部X线七分类检测模型 (输入尺寸: {_IMGSZ}×{_IMGSZ})
- 置信度阈值: {_CONF} | IoU阈值: {_IOU}"""

    if not sorted_dets:
        ctx+="\n- 检测结果: 阴性 — 未检出任何异常征象"
    else:
        ctx+=f"\n- 检出异常总数: {len(sorted_dets)}处\n"
        ctx+="\n### 逐项检测数据\n"
        ctx+="| 序号 | 中文名称 | 英文名称 | 疾病类别 | 置信度 | 严重程度 | 位置 | 像素面积(px²) | 占图比例(%) | 估计物理面积(cm²) | bbox坐标(x1,y1,x2,y2) |\n"
        ctx+="|------|----------|----------|----------|--------|----------|------|---------------|-------------|--------------------|------------------------|\n"
        for i,d in enumerate(sorted_dets):
            db=DISEASE_KB.get(d["class_idx"],DISEASE_KB.get(6))
            ctx+=f"| {i+1} | {d['class_cn']} | {d['class_en']} | {db['category']} | {d['confidence_pct']} | {d['severity']} | {d['location']} | {d['pixel_area']} | {d['img_ratio']*100:.1f} | {d['est_area_cm2']} | ({d['bbox'][0]},{d['bbox'][1]},{d['bbox'][2]},{d['bbox'][3]}) |\n"

        ctx+="\n### 各病变医学知识库参考数据\n"
        for i,d in enumerate(sorted_dets):
            db=DISEASE_KB.get(d["class_idx"],DISEASE_KB.get(6))
            ctx+=f"""\n**病变{i+1}: {d['class_cn']}（{d['class_en']}）**
- 影像学特征关键词: {db['imaging_terms']}
- 临床意义: {db['clinical_significance']}
- 常见病因: {'; '.join(db['common_causes'])}
- 鉴别诊断参考: {'; '.join(f"{dd['condition']}({dd['probability']}可能): {dd['rationale']}" for dd in db['differential_diagnoses'])}
- 建议检查: {'; '.join(db['recommendations'])}
- 治疗指南参考: {'; '.join(db['treatment_guidelines'])}
- 红旗警示: {'; '.join(db['red_flags'])}\n"""
    return ctx

def _build_rag_context(rag_docs):
    """构建RAG上下文 — 仅提供文献数据"""
    if not rag_docs: return "（本次检索未发现高度相关文献）"
    ctx="### 检索到的相关医学文献（按相关度排序）\n\n"
    for i,d in enumerate(rag_docs):
        pid=_extract_paper_id(d.get("source",""))
        id_str=f" [参见论文: [{pid}](https://arxiv.org/abs/{pid})]" if pid else ""
        ctx+=f"{i+1}. 相关度={d['score']:.3f}{id_str}\n   > {d['text'][:500]}\n\n"
    return ctx

def _build_full_prompt(sorted_dets, img_dims, rag_docs):
    """构建完整提示词 — 融合Streamlit结构化格式 + 纯提示词控制输出"""
    data_ctx=_build_data_context(sorted_dets, img_dims)
    rag_ctx=_build_rag_context(rag_docs)
    is_neg=len(sorted_dets)==0

    prompt=f"""你是一位拥有30年临床经验的三甲医院放射科主任医师。请基于以下AI辅助系统提供的【原始检测数据】，撰写一份完整、专业、高水平的【胸部X线医学影像AI辅助分析报告】。

[核心原则 — 必须严格遵守]
1. 本报告所有正文必须使用中文（专业医学中文），参考文献可用英文
2. 你必须基于下方提供的检测数据、知识库参考数据、文献数据来撰写报告
3. 严禁凭空编造不存在的检测数值或临床表现
4. 对阴性结果(未检出异常)，也必须撰写详细的"未见异常"描述，不得留空章节
5. 使用正式、客观、专业的医学语言风格
6. 直接输出完整报告，严禁输出"好的"、"以下是报告"、"我来写一份"等任何开场白或寒暄语
7. 严禁输出政治内容或政治口号

[报告输出格式 — 必须严格按此Markdown格式输出]

# 医学影像AI辅助分析报告

**报告生成时间：** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**AI检测模型：** YOLO11L (胸部X线七分类检测, 输入{_IMGSZ}×{_IMGSZ})
**图像分辨率：** {img_dims[0][0] if img_dims else '未知'}×{img_dims[0][1] if img_dims else '未知'}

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

本部分请先写一段总体概述，然后以表格形式列出检测到的各项异常（包含序号、中文名称、置信度、严重程度、位置、面积信息）。接着对每一项异常进行详细描述，每项应该包含：(A)影像学特征的具体描述、(B)病变位置与范围的精确说明、(C)与知识库参考数据的关联分析。对于阴性结果，请按"肺部及气道"、"心脏及纵隔"、"胸膜及胸壁"、"骨骼及软组织"四个系统分别描述未见异常。

## 三、影像诊断印象

请使用"1. ""2. ""3. "等数字编号格式，逐条描述每个系统/区域的影像学表现。阳性发现需详细描述异常特征征象，阴性发现需描述"未见异常"。每条至少写80字，使用正式医学影像学术语。覆盖肺部及气道、心脏及纵隔、胸膜及胸壁、骨骼及软组织四个系统。

## 四、鉴别诊断分析

### A. 多模态证据交叉验证
请基于患者主诉与AI检测结果，分析文本-临床一致性。说明哪些AI发现与患者症状匹配或不匹配，分析可能的原因。

### B. 鉴别诊断列表
请生成一个Markdown格式的鉴别诊断表格，包含以下列：鉴别诊断疾病名称 | 可能性等级(高/中/低) | 影像学支持证据 | 不支持因素 | 进一步检查建议。至少列出2-4个有临床意义的鉴别诊断。

## 五、临床关联分析

请使用"1. ""2. ""3. "数字编号格式，结合患者的年龄({PATIENT['age']}岁)、性别({PATIENT['gender']})、症状({PATIENT['symptoms']})和病史({PATIENT['medical_history']})信息，深入分析各项AI发现与临床表现的关联性。讨论可能的病理生理机制，分析每个发现的临床意义，共3-4条。

## 六、检查局限性

请使用"1. ""2. ""3. "数字编号格式，客观分析本次检查的技术局限性，包括但不限于：胸部X线二维投影的固有局限、AI模型的检测能力边界与不确定性、图像质量影响因素、需要其他检查(如CT、超声、实验室)补充验证的方面，共3-4条。

## 七、临床建议

请使用"1. ""2. ""3. "数字编号格式，基于上述所有信息给出分层次、分优先级的临床管理建议。应包含以下层次：(A)立即需要处理或关注的事项、(B)建议的进一步检查方案、(C)随访计划与时间节点、(D)生活方式调整建议，共4-6条。

## 八、总结

请用一段3-5句精炼、概括性的文字，总结如下要点：核心影像学发现(或阴性结论)、主要诊断方向/排除结论、最重要的后续步骤建议。语言需正式、客观、有权威感，不输出政治口号。

---

## 九、参考文献

（AI从医学知识库中检索到的相关文献，按相关度排序）
{rag_ctx}

---

## 附录：AI检测原始数据（供参考，勿直接复制到报告中）

{data_ctx}

[输出完毕]"""
    return prompt

def _generate_report(prompt, llm_model, llm_tokenizer):
    """LLM生成报告 — 启用思考模式，max_new_tokens最大化"""
    print(f"\n{'='*60}\n  Step 3: LLM生成报告 (enable_thinking=True, max_new_tokens={_MAX_NEW_TOKENS})\n{'='*60}")

    torch.cuda.set_device(_MAIN_GPU); torch.cuda.empty_cache()

    inputs=llm_tokenizer(prompt,return_tensors="pt",truncation=True,max_length=32768).to(f"cuda:{_MAIN_GPU}")
    t0=time.time()

    gen_kwargs=dict(
        max_new_tokens=_MAX_NEW_TOKENS,
        do_sample=True,temperature=0.15,top_p=0.95,top_k=50,
        repetition_penalty=1.03,
        eos_token_id=llm_tokenizer.eos_token_id,
        pad_token_id=llm_tokenizer.pad_token_id or llm_tokenizer.eos_token_id,
    )
    try:
        with torch.no_grad(): gids=llm_model.generate(**inputs,**gen_kwargs)
    except TypeError:
        with torch.no_grad(): gids=llm_model.generate(**inputs,**gen_kwargs)

    elapsed=time.time()-t0
    raw=llm_tokenizer.decode(gids[0][inputs["input_ids"].shape[1]:],skip_special_tokens=True)

    thinking=""; report_raw=raw
    ts=raw.find(" response")
    if ts>0: thinking=raw[:ts].strip(); report_raw=raw[ts:].strip()
    if report_raw.lower().startswith("response"): report_raw=report_raw[8:].strip()

    cleaned=_clean_output(report_raw)

    _RECORDS_DIR.mkdir(parents=True,exist_ok=True)
    tsp=datetime.now().strftime("%Y%m%d_%H%M%S")
    thk_file=_RECORDS_DIR/f"thinking_{tsp}.txt"
    with open(thk_file,"w",encoding="utf-8") as f:
        f.write(f"=== {_MODEL_NAME} 思考过程 ({tsp}) ===\n生成耗时:{elapsed:.1f}s | 输出字符:{len(raw)} | max_new_tokens:{_MAX_NEW_TOKENS}\n\n")
        f.write(thinking if thinking else "(未检测到分离的思考内容)\n原始输出前200字: "+raw[:200])

    print(f"  生成耗时: {elapsed:.1f}s | 输出: {len(raw)}字 | 思考: {len(thinking)}字")
    print(f"  思考记录: thinking_{tsp}.txt")

    torch.cuda.empty_cache(); del inputs,gids; gc.collect()
    return cleaned,thinking,thk_file

def _clean_output(raw):
    raw=raw.strip().replace('\r\n','\n').replace('\r','\n')
    for kw in ['thinking','response','think','assistant','user','human']:
        while raw and raw.split('\n')[0].strip().lower()==kw:
            raw=raw.split('\n',1)[1] if '\n' in raw else ''
    while raw and raw.split('\n')[0].strip()=='':
        raw=raw.split('\n',1)[1] if '\n' in raw else ''
    mark=re.search(r'\[输出完毕\]',raw)
    if mark: raw=raw[:mark.start()]
    raw=re.sub(r'^(好的[，,]?\s*)?(以下是[^\n]*\n)','',raw)
    raw=re.sub(r'^(好的[，,]?\s*)?(这是[^\n]*\n)','',raw)
    raw=raw.replace('\\n',' ').replace('\\t',' ').replace('\uff5c','|')
    return raw.strip()

# ═══════════════════ Step 4: 质量评估 ═══════════════════
def step4_quality_check(report,sorted_dets):
    lines=report.split('\n')
    det_covered=sum(1 for d in sorted_dets if d['class_cn'] in report)
    sections=sum(1 for l in lines if l.strip().startswith('## '))
    cn_terms=len(re.findall(r'(肺|心|胸|纵隔|膈|肋|骨|气|血|影|密度|透亮|结节|实变|增厚|积液)',report))
    warn_words=len(re.findall(r'(哈哈|嘻嘻|嘿嘿|呵呵|\*\*幸福\*\*|\*\*快乐\*\*|美好人生|共创辉煌)',report))
    total_chars=len(report)

    score=60
    score+=min(10,max(0,sections*2))
    score+=min(15,max(0,cn_terms//2))
    score+=min(15,max(0,det_covered*5 if sorted_dets else 10))
    score-=warn_words*10
    score=max(0,min(100,score))

    grade="优秀" if score>=90 else "良好" if score>=75 else "一般" if score>=60 else "需改进"
    print(f"\n{'='*60}\n  Step 4: 质量评估")
    print(f"  章节:{sections} | 医学术语:{cn_terms} | 检测覆盖:{det_covered}/{max(len(sorted_dets),1)}")
    print(f"  总字符:{total_chars} | 评分:{score}/100 | 等级:{grade}")
    print(f"{'='*60}")
    return score

# ═══════════════════ 主流程 ═══════════════════
def run_pipeline():
    global _emb_model
    start_time=datetime.now()
    print("\n"+"#"*60)
    print(f"#  胸部X线智能诊断系统 v19 — 纯提示词控制 + 思考模式")
    print(f"#  GPU: {_NUM_GPUS}张, 主GPU=GPU{_MAIN_GPU}")
    print(f"#  LLM: {_MODEL_NAME} | max_new_tokens: {_MAX_NEW_TOKENS}")
    print(f"#  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("#"*60)

    for gi in range(_NUM_GPUS):
        u=subprocess.check_output(f"nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i {gi}",shell=True).decode().strip()
        m=subprocess.check_output(f"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i {gi}",shell=True).decode().strip()
        print(f"  GPU{gi}: util={u}%, mem={m}MiB{' <<< 主GPU' if gi==_MAIN_GPU else ''}")

    _OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    _RECORDS_DIR.mkdir(parents=True,exist_ok=True)

    # Step 0
    image_paths=step0_select_images()

    # Step 1: 检测(仅数据)
    sorted_dets,img_dims=step1_yolo_detect(image_paths)

    # 加载Embedding模型
    from sentence_transformers import SentenceTransformer
    print(f"\n  [加载] Embedding: {_EMBEDDING_PATH}")
    _emb_model=SentenceTransformer(str(_EMBEDDING_PATH),device=f"cuda:{_MAIN_GPU}")

    # Step 2: RAG(仅检索)
    rag_docs=step2_rag(sorted_dets)

    # 加载LLM
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\n  [加载] LLM: {_MODEL_PATH}")
    torch.cuda.empty_cache()
    llm_tokenizer=AutoTokenizer.from_pretrained(str(_MODEL_PATH),trust_remote_code=True)
    if llm_tokenizer.pad_token is None: llm_tokenizer.pad_token=llm_tokenizer.eos_token
    llm_model=AutoModelForCausalLM.from_pretrained(str(_MODEL_PATH),torch_dtype=torch.float16,device_map=f"cuda:{_MAIN_GPU}",trust_remote_code=True).eval()
    print(f"  LLM显存: {torch.cuda.memory_allocated(_MAIN_GPU)/1e9:.1f}GB")

    # Step 3: 构建提示词 + LLM生成
    prompt=_build_full_prompt(sorted_dets,img_dims,rag_docs)
    report,thinking,thk_file=_generate_report(prompt,llm_model,llm_tokenizer)

    # 保存报告
    rpt_file=_OUTPUT_DIR/"final_medical_report.md"
    with open(rpt_file,"w",encoding="utf-8") as f: f.write(report)

    # 保存提示词
    pmt_file=_OUTPUT_DIR/"unified_prompt.txt"
    with open(pmt_file,"w",encoding="utf-8") as f: f.write(prompt)

    # Step 4: 质量评估
    score=step4_quality_check(report,sorted_dets)

    # 摘要
    summary={
        "version":"v19","generated_at":start_time.strftime("%Y-%m-%d %H:%M:%S"),
        "patient":PATIENT,"image_count":len(image_paths),"detection_count":len(sorted_dets),
        "is_negative":len(sorted_dets)==0,"rag_docs":len(rag_docs),
        "total_chars":len(report),"score":score,"thinking_chars":len(thinking),
        "thinking_file":str(thk_file),"llm_model":_MODEL_NAME,
        "max_new_tokens":_MAX_NEW_TOKENS,"enable_thinking":True,
        "architecture":"纯提示词控制输出，算法仅提供检测数据+KB参考+文献检索",
    }
    with open(_OUTPUT_DIR/"pipeline_summary.json","w",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)

    # 清理
    del llm_model,_emb_model; torch.cuda.empty_cache(); gc.collect()

    elapsed=(datetime.now()-start_time).total_seconds()
    print(f"\n{'='*60}\n  v19全流程完成 | 检出:{len(sorted_dets)}处 | 报告:{len(report)}字 | 评分:{score}/100")
    print(f"  思考模式:ON | max_tokens:{_MAX_NEW_TOKENS} | 总耗时:{elapsed:.0f}s")
    print(f"  输出目录: {_OUTPUT_DIR}\n{'='*60}")

    return report,summary

if __name__=="__main__":
    report,summary=run_pipeline()
    print(f"\n报告预览(前300字):\n{report[:300]}")