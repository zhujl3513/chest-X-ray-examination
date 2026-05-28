"""基于YOLO深度学习与AI大模型的医学影像辅助诊断平台"""
from __future__ import annotations
import io
import os
import sys
import json
import base64
from datetime import datetime
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_SCRIPTS_DIR = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import streamlit as st
import numpy as np
import cv2
import torch, re, pickle as pkl, gc
from PIL import Image, ImageDraw, ImageFont
from scripts.utils.lm_manager import LMPipeline, activity_touch, ensure_role_loaded, schedule_idle_unload


def _patch_streamlit_upload_diagnostics():
    if os.environ.get("BIYESHEJI_UPLOAD_DIAG", "").strip() != "1":
        return
    try:
        from streamlit.web.server.upload_file_request_handler import UploadFileRequestHandler
    except Exception:
        return
    if getattr(UploadFileRequestHandler, "_biyesheji_upload_diag", False):
        return
    original_send_error = UploadFileRequestHandler.send_error

    def _send_error_with_log(self, status_code=500, **kwargs):
        try:
            print(
                "[UploadDiag] "
                f"status={status_code}, reason={kwargs.get('reason')}, "
                f"method={getattr(self.request, 'method', '')}, "
                f"uri={getattr(self.request, 'uri', '')}, "
                f"origin={self.request.headers.get('Origin')}, "
                f"content_type={self.request.headers.get('Content-Type')}, "
                f"content_length={self.request.headers.get('Content-Length')}",
                flush=True,
            )
        except Exception:
            pass
        return original_send_error(self, status_code, **kwargs)

    UploadFileRequestHandler.send_error = _send_error_with_log
    UploadFileRequestHandler._biyesheji_upload_diag = True


_patch_streamlit_upload_diagnostics()

_MODEL_ROOT = Path("E:/")
_LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
_LM_STUDIO_API_KEY = os.environ.get("LM_STUDIO_API_KEY", "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY")
_LM_STUDIO_MODEL = "qwen3.6-35b-a3b-apex"
_LM_STUDIO_MAX_TOKENS = 80000
_LM_STUDIO_CHAT_MAX_TOKENS = int(os.environ.get("LM_STUDIO_CHAT_MAX_TOKENS", "2048"))
_LM_STUDIO_EXPERT_COUNT = 8
_LM_STUDIO_TIMEOUT = 1200
_LM_STUDIO_EMBEDDING_MODEL = "text-embedding-qwen3-embedding-8b"
_LM_STUDIO_RERANKER_MODEL = "qwen3-reranker-4b-llama_cpp"
_USE_VLM_PIPELINE = True
_pipeline = None

def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = LMPipeline()
    return _pipeline

def _has_faiss_kb(path: Path) -> bool:
    return (path / "index.faiss").exists() and (path / "chunks.pkl").exists()

def _discover_kb_paths():
    kb_dir = _PROJECT_ROOT / "knowledge"
    if not kb_dir.exists():
        return []
    env_path = os.environ.get("BIYESHEJI_KB_PATH", "").strip()
    preferred = []
    if env_path:
        preferred.append(Path(env_path))
    preferred.extend([
        kb_dir / "pdf_graph_kb_qwen3_8b_full_20260526",
        kb_dir / "_smoke_pdf_graph_kb_qwen3_8b_v2",
        kb_dir / "_smoke_pdf_graph_kb_qwen3_8b",
    ])
    discovered = []
    for pattern in ("medical_papers_kb_qwen3_8b_*", "pdf_graph_kb_qwen3_8b_*", "Qwen3-Embedding-4B_combined_*"):
        discovered.extend(sorted(kb_dir.glob(pattern), reverse=True))
    seen = set()
    result = []
    for path in [*preferred, *discovered]:
        path = Path(path)
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        if _has_faiss_kb(path):
            result.append(path)
    return result

_KB_PATHS = _discover_kb_paths()
_KB_PATH = _KB_PATHS[0] if _KB_PATHS else None
_KB_PATH_V2 = _KB_PATHS[1] if len(_KB_PATHS) > 1 else None
_GPU_YOLO = 0
_GPU_LLM = 0
_ENABLE_THINKING = True
import sys as _sys_module
import threading as _threading_module
import concurrent.futures as _futures_module
import queue as _queue_module
_S3_R12_MODEL = _PROJECT_ROOT / "runs/detect/pipeline_s3_14class_transfer_896_20260522_r12/weights/best.pt"
_LLM_DISEASE_KB = {
    "气胸": {"category":"胸膜病变","imaging_terms":"肺纹理消失、脏层胸膜线可见、肺组织向肺门压缩","clinical_significance":"可导致呼吸衰竭，张力性气胸危及生命","common_causes":["自发性气胸","外伤","COPD","医源性"],"red_flags":["张力性气胸为急症需立即处理"],"differential_diagnoses":[{"condition":"肺大疱","probability":"中","rationale":"需鉴别薄壁含气囊腔"}],"recommendations":["立即评估压缩程度","观察或胸腔闭式引流","胸部CT进一步明确"],"treatment_guidelines":["轻度(<20%)观察","中度需穿刺抽气","重度行胸腔闭式引流"]},
    "肺不张": {"category":"肺实质病变","imaging_terms":"肺容积减小、密度增高、叶间裂移位、膈肌抬高","clinical_significance":"可导致通气/血流比例失调和低氧血症","common_causes":["气道阻塞","胸腔积液压迫","术后","痰栓"],"red_flags":["大面积肺不张可导致严重低氧血症"],"differential_diagnoses":[{"condition":"肺实变","probability":"中","rationale":"均为密度增高影但容积变化不同"}],"recommendations":["支气管镜排除气道阻塞","胸部CT明确病因","肺功能检查"],"treatment_guidelines":["解除气道阻塞","胸部物理治疗","支气管镜吸痰"]},
    "结节/肿块": {"category":"占位性病变","imaging_terms":"边界清晰的类圆形高密度影，大小不一","clinical_significance":"需鉴别良恶性，早期肺癌筛查核心目标","common_causes":["良性肉芽肿","错构瘤","原发性肺癌","转移瘤"],"red_flags":["随访增大提示恶性可能","毛刺征+胸膜凹陷征提示肺癌"],"differential_diagnoses":[{"condition":"肺内淋巴结","probability":"中","rationale":"小而光滑的周围性结节需鉴别"}],"recommendations":["按Fleischner指南随访管理","CT薄层扫描详细评估","高风险者PET-CT或穿刺活检"],"treatment_guidelines":["良性结节定期随访观察","高度可疑恶性行手术切除"]},
    "心影增大": {"category":"心脏病变","imaging_terms":"心影轮廓增大、心胸比率>0.5、心脏横径增宽、心腰部饱满","clinical_significance":"心衰、心肌病、心包积液的影像学标志","common_causes":["高血压性心脏病","扩张型心肌病","缺血性心肌病","瓣膜病","心包积液"],"red_flags":["急性心力衰竭表现","端坐呼吸+双下肢水肿"],"differential_diagnoses":[{"condition":"心包积液","probability":"高","rationale":"心影呈烧瓶样增大需鉴别"},{"condition":"心肌病","probability":"中","rationale":"需结合超声心动图评估"}],"recommendations":["心脏超声+BNP","心电图","若合并心衰症状需紧急处理"],"treatment_guidelines":["控制血压及基础病因","利尿剂+ACEI/ARB","心脏专科随访"]},
    "肺实变": {"category":"肺实质病变","imaging_terms":"均匀密度增高影、含气支气管征、边界不清、肺段/肺叶分布","clinical_significance":"最常见的肺部感染影像学表现，严重可致脓毒症","common_causes":["细菌性肺炎","病毒性肺炎","吸入性肺炎","肺水肿","肺泡出血"],"red_flags":["合并脓毒症休克","呼吸衰竭","免疫抑制患者"],"differential_diagnoses":[{"condition":"肺不张","probability":"中","rationale":"均为密度增高但肺容积变化不同"},{"condition":"肺泡细胞癌","probability":"低","rationale":"慢性进展的实变需鉴别"}],"recommendations":["血常规+CRP+PCT","痰培养及药敏","胸部CT明确范围","CURB-65评分"],"treatment_guidelines":["经验性抗生素治疗","支持治疗（氧疗、补液）","重症者住院治疗"]},
    "胸腔积液": {"category":"胸膜病变","imaging_terms":"肋膈角变钝或消失、沿胸壁的弧形高密度影、上缘呈外高内低弧形","clinical_significance":"病因多样，可为心衰、感染、肿瘤等原因导致","common_causes":["心力衰竭","感染","低蛋白血症","恶性肿瘤胸膜转移","肺栓塞"],"red_flags":["大量积液致呼吸困难","脓胸需紧急引流","血性积液提示恶性可能"],"differential_diagnoses":[{"condition":"胸膜增厚","probability":"中","rationale":"积液为游离液体而增厚为纤维化"},{"condition":"肺底积液","probability":"低","rationale":"卧位或CT可鉴别"}],"recommendations":["超声定位定界","诊断性胸腔穿刺","胸部CT增强扫描","BNP+心脏超声排查心衰"],"treatment_guidelines":["利尿（心衰性）","胸腔穿刺引流","针对病因治疗"]},
    "胸膜增厚": {"category":"胸膜病变","imaging_terms":"沿胸壁的不规则线状或带状高密度影，不随体位改变","clinical_significance":"通常为慢性过程，可为陈旧性病变或活动性炎症","common_causes":["陈旧性胸膜炎","结核性胸膜炎","石棉接触","外伤后","间皮瘤"],"red_flags":["广泛增厚+胸痛+消瘦需排除间皮瘤","活动性进展提示活动性炎症"],"differential_diagnoses":[{"condition":"少量胸腔积液","probability":"中","rationale":"卧位胸片或超声可鉴别"},{"condition":"胸膜斑块","probability":"低","rationale":"局限性钙化性增厚需考虑石棉相关"}],"recommendations":["对比既往影像资料判断稳定性","若为新出现需CT进一步评估","必要时胸膜活检"],"treatment_guidelines":["陈旧稳定性无需特殊处理","活动性炎症需抗炎治疗","定期随访观察变化"]},
    "主动脉增宽": {"category":"血管病变","imaging_terms":"主动脉轮廓增宽、主动脉弓突出、降主动脉迂曲扩张","clinical_significance":"主动脉瘤或主动脉夹层的潜在征兆，老年患者常见高血压相关改变","common_causes":["高血压","动脉粥样硬化","主动脉瘤","马力综合征","梅毒性主动脉炎"],"red_flags":["急性胸痛+主动脉增宽需急诊排除主动脉夹层","快速进展性增宽提示动脉瘤扩张"],"differential_diagnoses":[{"condition":"纵隔增宽","probability":"中","rationale":"需鉴别纵隔肿瘤或淋巴结肿大"},{"condition":"主动脉迂曲","probability":"低","rationale":"老年人常见退行性改变需鉴别"}],"recommendations":["监测血压严格控制","定期影像随访评估增宽速度","必要时CTA/MRA评估","血管外科会诊"],"treatment_guidelines":["控制血压及动脉粥样硬化危险因素","动脉瘤达手术指征时行支架植入或开放手术","定期随访（每6-12个月）"]},
    "钙化": {"category":"其他","imaging_terms":"高密度钙质沉着影，可位于肺实质、淋巴结、胸膜、血管壁","clinical_significance":"多为陈旧性或良性过程，但特定分布模式需警惕潜在病变","common_causes":["陈旧性肉芽肿（结核/真菌）","肺错构瘤","矽肺","支气管结石","血管钙化"],"red_flags":["肺结节内钙化形态异常（偏心病灶）需警惕恶性","弥漫性微钙化需考虑肺泡微结石症"],"differential_diagnoses":[{"condition":"肺结节","probability":"中","rationale":"良性钙化结节vs恶性非钙化结节需CT鉴别"},{"condition":"支气管结石","probability":"低","rationale":"钙化灶侵蚀支气管壁可致咯血"}],"recommendations":["CT薄层扫描评估钙化形态（层状/爆米花样/弥漫）","良性典型钙化无需特殊处理","必要时增强扫描排除软组织成分"],"treatment_guidelines":["典型良性钙化（弥漫/层状/中心性）定期随访","不典型钙化需进一步PET-CT或活检","对症处理咯血或感染等并发症"]},
    "间质性肺病": {"category":"肺实质病变","imaging_terms":"网格状、蜂窝状、磨玻璃密度影，小叶间隔增厚，肺结构扭曲","clinical_significance":"多种病因导致的弥漫性肺间质纤维化，可致进行性呼吸衰竭","common_causes":["特发性肺纤维化(IPF)","结缔组织病相关ILD","过敏性肺炎","药物性ILD","结节病","石棉肺"],"red_flags":["急性加重可导致呼吸衰竭","快速进展型需紧急评估肺移植"],"differential_diagnoses":[{"condition":"肺水肿","probability":"中","rationale":"间质水肿可呈类似网格影但分布不同"},{"condition":"肺部感染","probability":"中","rationale":"非典型感染可呈间质改变"}],"recommendations":["高分辨率CT(HRCT)明确ILD类型","肺功能检查+弥散功能","风湿免疫全套排除继发病因","必要时支气管镜肺泡灌洗"],"treatment_guidelines":["根据ILD亚型选择抗纤维化或免疫抑制治疗","戒烟及避免职业暴露","长期氧疗（低氧血症者）","肺康复训练"]},
    "浸润": {"category":"肺实质病变","imaging_terms":"边界模糊的斑片状或片状密度增高影，可单发或多发","clinical_significance":"非特异性表现，可为感染早期、炎症或早期肿瘤","common_causes":["早期肺炎","病毒性肺炎","过敏性肺炎","嗜酸粒细胞性肺炎","肺泡细胞癌"],"red_flags":["免疫抑制患者需警惕机会性感染","持续不减需排除肿瘤"],"differential_diagnoses":[{"condition":"肺实变","probability":"高","rationale":"实变密度更高且更均匀"},{"condition":"肺水肿","probability":"中","rationale":"分布以肺门为中心呈蝶翼状"}],"recommendations":["血常规+CRP+PCT评估感染","对比既往影像评估动态变化","短期内CT复查","必要时支气管镜检查"],"treatment_guidelines":["根据病因选择抗感染或抗炎治疗","随访观察短期变化","免疫抑制者需扩大病原学检查"]},
    "肺阴影": {"category":"肺实质病变","imaging_terms":"肺内不透光影（opacity），可呈磨玻璃或实性密度","clinical_significance":"涵盖多种病变的通用影像学术语，需进一步鉴别具体病因","common_causes":["感染","ARDS/肺水肿","吸入性肺炎","肺泡出血","早期肿瘤"],"red_flags":["快速进展伴呼吸衰竭","咯血伴阴影增大"],"differential_diagnoses":[{"condition":"肺实变","probability":"高","rationale":"实变密度更高更均匀"},{"condition":"肺不张","probability":"中","rationale":"伴容积减小的密度增高"}],"recommendations":["短期影像随访观察变化","结合临床及实验室检查","必要时CT进一步评估","根据分布和形态缩小鉴别范围"],"treatment_guidelines":["针对最可能病因经验性治疗","短期随访（1-2周）评估演变","多学科协作明确诊断"]},
    "其他病变": {"category":"其他","imaging_terms":"无法归入以上类别的胸部异常影像表现","clinical_significance":"需结合具体影像特征、临床表现和病史综合判断","common_causes":["先天性变异","术后改变","异物","纵隔病变","胸壁病变"],"red_flags":["需明确排除恶性病变","快速进展者需紧急评估"],"differential_diagnoses":[{"condition":"需逐一排除各类特定病变","probability":"N/A","rationale":"综合影像+临床+实验室多维度鉴别"}],"recommendations":["详细记录影像特征的精确描述","结合完整临床资料综合判断","必要时多学科MDT讨论","短期随访或进一步检查明确"],"treatment_guidelines":["明确诊断后按对应疾病指南处理","诊断不明时以对症支持为主","定期随访评估演变"]},
    "肺纤维化": {"category":"肺实质病变","imaging_terms":"网格状、蜂窝状、牵拉性支气管扩张、肺容积减小、弥漫分布","clinical_significance":"不可逆的终末期肺部改变，可导致呼吸衰竭和肺动脉高压","common_causes":["特发性肺纤维化(IPF)","结缔组织病","石棉肺","药物性","放疗后","过敏性肺炎终末期"],"red_flags":["急性加重死亡率高(>50%)","合并肺动脉高压提示预后不良"],"differential_diagnoses":[{"condition":"间质性肺病(ILD)","probability":"高","rationale":"ILD为广义诊断，纤维化为其终末阶段"},{"condition":"肺气肿","probability":"低","rationale":"均为肺结构破坏但机制不同"}],"recommendations":["高分辨率CT(HRCT)明确UIP或非UIP类型","肺功能+弥散功能+6分钟步行试验","风湿免疫+自身抗体全套","心脏超声评估肺动脉压力","多学科ILD-MDT讨论"],"treatment_guidelines":["抗纤维化治疗（吡非尼酮/尼达尼布）","长期氧疗（SpO2<88%）","肺康复训练","终末期评估肺移植","定期肺功能+CT监测进展"]},
}

_saved_kb_cache = None
import time as _time_module

def _check_lm_studio():
    from openai import OpenAI
    try:
        client = OpenAI(base_url=_LM_STUDIO_BASE_URL, api_key=_LM_STUDIO_API_KEY, timeout=10.0)
        models = client.models.list()
        print(f"[LM Studio] 已连接 (base_url={_LM_STUDIO_BASE_URL}); 模型按需加载/闲时卸载")
        _show_vram()
        return True
    except Exception as e:
        print(f"[LM Studio] 连接失败: {e}，请确认LM Studio本地服务已启动")
        return False

def _lm_studio_embed(texts, model=None):
    """通过LM Studio API获取embeddings"""
    from openai import OpenAI
    try:
        ensure_role_loaded("embedding", unload_others=False)
    except Exception as exc:
        print(f"[RAG] Embedding按需加载失败，尝试直接调用: {exc}", flush=True)
    client = OpenAI(base_url=_LM_STUDIO_BASE_URL, api_key=_LM_STUDIO_API_KEY, timeout=60)
    m = model or _LM_STUDIO_EMBEDDING_MODEL
    if isinstance(texts, str):
        texts = [texts]
    resp = client.embeddings.create(model=m, input=texts)
    return np.array([r.embedding for r in resp.data], dtype="float32")

def _lm_studio_rerank(query, documents, model=None):
    """通过LM Studio chat completions API实现rerank评分
    
    LM Studio没有原生/v1/rerank端点，所以用chat接口让reranker模型
    对每个文档打分(0-1)来实现精排。
    """
    from openai import OpenAI
    m = model or _LM_STUDIO_RERANKER_MODEL
    try:
        try:
            ensure_role_loaded("reranker", unload_others=False)
        except Exception as load_exc:
            print(f"[RAG] Reranker按需加载失败，尝试直接调用: {load_exc}", flush=True)
        client = OpenAI(base_url=_LM_STUDIO_BASE_URL, api_key=_LM_STUDIO_API_KEY, timeout=90)
        # 批量构建评分请求：让模型对每个文档与query的相关性打分
        scores = []
        batch_prompt = "你是一个文档相关性评分器。给定一个查询和一个文档片段，请只输出一个0到1之间的小数，表示文档与查询的相关程度。1表示完全相关，0表示完全不相关。只输出数字，不要其他文字。"
        import concurrent.futures
        import re as _re_rerank

        def _score_doc(doc_text):
            try:
                resp = client.chat.completions.create(
                    model=m,
                    messages=[
                        {"role": "system", "content": batch_prompt},
                        {"role": "user", "content": f"查询：{query}\n\n文档：{doc_text[:300]}"}
                    ],
                    max_tokens=8,
                    temperature=0.0,
                )
                raw = resp.choices[0].message.content.strip()
                nums = _re_rerank.findall(r'[\d.]+', raw)
                score = float(nums[0]) if nums else 0.0
                return min(max(score, 0.0), 1.0)
            except Exception:
                return 0.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(documents)) as executor:
            scores = list(executor.map(_score_doc, documents))
        if len(scores) == len(documents):
            print(f"[RAG] Reranker精排完成: {len(scores)}篇文档, 最高分={max(scores):.3f}", flush=True)
            return scores
    except Exception as exc:
        print(f"[RAG] LM Studio Reranker不可用: {exc}", flush=True)
    print("[RAG] Reranker不可用，已跳过精排，使用混合评分排序", flush=True)
    return []

def _free_embedding():
    try:
        schedule_idle_unload()
    except Exception:
        pass

def _load_reranker():
    try:
        ensure_role_loaded("reranker", unload_others=False)
    except Exception as exc:
        print(f"[RAG] Reranker加载失败: {exc}", flush=True)

def _free_reranker():
    try:
        schedule_idle_unload()
    except Exception:
        pass

def _free_llm():
    try:
        schedule_idle_unload()
    except Exception:
        pass
    print("[LLM] 已交给LM Studio按需/闲时卸载管理")

def _show_vram():
    try:
        if not torch.cuda.is_available():
            print("[VRAM] CUDA不可用，无法检测显存")
            return
        for g in range(torch.cuda.device_count()):
            a = torch.cuda.memory_allocated(g) / 1e9
            t = torch.cuda.get_device_properties(g).total_memory / 1e9
            print(f"[VRAM] GPU{g}: {a:.1f}/{t:.1f}GB ({a/t*100:.0f}%)")
    except Exception as e:
        print(f"[VRAM] 检测失败: {e}")

def _load_kb(idx_f, chk_f):
    import faiss
    if not os.path.exists(idx_f) or not os.path.exists(chk_f):
        return None, None
    return faiss.read_index(idx_f), pkl.load(open(chk_f, 'rb'))

def _do_rag_retrieval(detections):
    import faiss
    t0 = _time_module.time()
    print(f"[RAG] 开始检索 (检测到{len(detections)}处异常)", flush=True)
    _sys_module.stdout.flush()
    t1 = _time_module.time()
    print(f"[RAG] LM Studio Embedding就绪: {_LM_STUDIO_EMBEDDING_MODEL}", flush=True)
    _sys_module.stdout.flush()

    global _saved_kb_cache
    if _saved_kb_cache is None:
        _saved_kb_cache = {}
    kb_sources = []
    for kb_path in _KB_PATHS:
        idx_f = str(kb_path / "index.faiss")
        chk_f = str(kb_path / "chunks.pkl")
        if os.path.exists(idx_f) and os.path.exists(chk_f):
            kb_sources.append((idx_f, chk_f))
    kb_loaded = []
    for src, (idx_f, chk_f) in enumerate(kb_sources):
        if not os.path.exists(idx_f) or not os.path.exists(chk_f):
            continue
        cache_key = f"{idx_f}|{chk_f}"
        if cache_key in _saved_kb_cache:
            kb_loaded.append(_saved_kb_cache[cache_key] + (src,))
        else:
            print(f"[RAG] 加载知识库索引: {idx_f}", flush=True)
            _sys_module.stdout.flush()
            t_load = _time_module.time()
            loaded_idx = faiss.read_index(idx_f)
            loaded_chunks = pkl.load(open(chk_f, 'rb'))
            entry = (loaded_idx, loaded_chunks)
            _saved_kb_cache[cache_key] = entry
            kb_loaded.append(entry + (src,))
            print(f"[RAG] 索引加载耗时: {_time_module.time()-t_load:.1f}s", flush=True)
            _sys_module.stdout.flush()
    t2 = _time_module.time()
    print(f"[RAG] 知识库加载总耗时: {t2-t1:.1f}s", flush=True)
    _sys_module.stdout.flush()

    disease_aliases = {
        "气胸": "pneumothorax pleural line collapsed lung",
        "肺不张": "atelectasis volume loss mediastinal shift",
        "钙化": "calcification calcified pulmonary nodule",
        "心影增大": "cardiomegaly cardiothoracic ratio enlarged heart",
        "心脏增大": "cardiomegaly cardiothoracic ratio enlarged heart",
        "肺实变": "consolidation pneumonia air bronchogram",
        "间质性肺病": "interstitial lung disease ILD reticular opacity",
        "浸润": "infiltration infiltrate pneumonia opacity",
        "肺阴影": "lung opacity pulmonary opacity chest radiograph",
        "肺部高密度影": "lung opacity pulmonary opacity chest radiograph",
        "结节/肿块": "nodule mass pulmonary nodule lung cancer",
        "其他病灶": "other lesion abnormality chest x-ray",
        "胸腔积液": "pleural effusion costophrenic angle blunting",
        "胸膜增厚": "pleural thickening pleural disease",
        "肺纤维化": "pulmonary fibrosis reticular opacity honeycombing",
        "正常胸部": "normal chest x-ray radiology report",
    }
    det_cns = [d.get("class_cn", "") for d in detections[:5]] or ["正常胸部"]
    queries = [
        f"胸部X线 {cn} {disease_aliases.get(cn, '')} diagnosis imaging findings radiology report"
        for cn in det_cns if cn
    ]
    all_docs = []
    seen_texts = set()
    for q in queries:
        words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', q)
        keywords = [w for w in words if len(w) >= 2]
        qv = _lm_studio_embed(q)
        qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
        for idx, chunks, kb_src in kb_loaded:
            if idx.d != qv.shape[1]:
                print(f"[RAG] 跳过索引（维度不匹配: 索引{idx.d} vs 查询{qv.shape[1]}），请用当前Embedding模型重建索引", flush=True)
                _sys_module.stdout.flush()
                continue
            D, I = idx.search(qv, k=10)
            for dv, i in zip(D[0], I[0]):
                if 0 <= i < len(chunks):
                    ch = chunks[i]
                    rt = ch["text"].strip().replace('\n', ' ').replace('\t', ' ')
                    rt = re.sub(r'\s+', ' ', rt)[:1500]
                    if len(rt) < 30:
                        continue
                    tkey = rt[:120]
                    if tkey in seen_texts:
                        continue
                    seen_texts.add(tkey)
                    kw_hits = sum(1 for kw in keywords if kw.lower() in rt.lower())
                    hybrid_score = float(dv) * 0.7 + min(kw_hits / max(len(keywords), 1), 1.0) * 0.3
                    all_docs.append({"text": rt, "score": float(dv), "hybrid_score": hybrid_score,
                                     "kw_hits": kw_hits, "source": ch.get("source", "?")})
    t3 = _time_module.time()
    print(f"[RAG] Embedding搜索耗时: {t3-t2:.1f}s, 候选文档数: {len(all_docs)}", flush=True)
    _sys_module.stdout.flush()
    _free_embedding()
    t4 = _time_module.time()
    print(f"[RAG] FAISS搜索完成: {t4-t3:.1f}s", flush=True)
    _sys_module.stdout.flush()

    print(f"[RAG] LM Studio Reranker就绪: {_LM_STUDIO_RERANKER_MODEL}", flush=True)
    _sys_module.stdout.flush()
    t5 = _time_module.time()
    if all_docs:
        try:
            doc_texts = [d["text"] for d in all_docs]
            query = "胸部X线影像学发现 临床诊断 治疗"
            scores = _lm_studio_rerank(query, doc_texts)
            if len(scores) == len(all_docs):
                for d, s in zip(all_docs, scores):
                    d["rerank_score"] = s
                all_docs.sort(key=lambda x: x.get("rerank_score", x.get("hybrid_score", 0)), reverse=True)
            else:
                all_docs.sort(key=lambda x: x.get("hybrid_score", x["score"]), reverse=True)
            t6 = _time_module.time()
            print(f"[RAG] Reranker精排耗时: {t6-t5:.1f}s", flush=True)
            _sys_module.stdout.flush()
        except Exception as e:
            print(f"[RAG] Reranker失败，回退到混合排序: {e}", flush=True)
            _sys_module.stdout.flush()
            all_docs.sort(key=lambda x: x.get("hybrid_score", x["score"]), reverse=True)
    else:
        all_docs.sort(key=lambda x: x.get("hybrid_score", x["score"]), reverse=True)
    seen = set()
    unique = []
    for d in all_docs:
        k = d["text"][:80]
        if k not in seen:
            seen.add(k)
            unique.append(d)
    result = unique[:8]
    print(f"[RAG] 检索完成, 总耗时: {_time_module.time()-t0:.1f}s, 最终文档数: {len(result)}", flush=True)
    _sys_module.stdout.flush()
    return result

def _assess_severity(conf, bbox, img_w, img_h):
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ir = (bw * bh) / (img_w * img_h) if img_w * img_h else 0
    if conf > 0.8 and ir > 0.1:
        return "重度"
    if conf > 0.6 and ir > 0.05:
        return "中度"
    if conf > 0.4:
        return "轻度"
    return "轻微"

def _desc_location(x1, y1, x2, y2, iw, ih):
    cx = (x1 + x2) / 2 / max(iw, 1)
    cy = (y1 + y2) / 2 / max(ih, 1)
    if cx < 0.4 and cy < 0.4: return "左上肺野"
    if cx > 0.6 and cy < 0.4: return "右上肺野"
    if cx < 0.4 and cy > 0.6: return "左下肺野"
    if cx > 0.6 and cy > 0.6: return "右下肺野"
    if cx < 0.4: return "左中肺野"
    if cx > 0.6: return "右中肺野"
    if cy < 0.4: return "上中肺野"
    if cy > 0.6: return "下中肺野"
    return "中央肺野"

def _build_full_prompt(detections, patient_info, image_shape):
    img_w, img_h = image_shape[:2] if image_shape else (0, 0)
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    sorted_dets = sorted(detections, key=lambda x: x.get("confidence", 0), reverse=True)
    rag_docs = _do_rag_retrieval(sorted_dets)

    data_lines = [f"## 影像原始数据", f"- 图像分辨率: {img_w}×{img_h}像素",
                  f"- 检测模型: YOLO11L胸部X线十四分类检测模型", f"- 检出异常总数: {len(sorted_dets)}处"]
    if sorted_dets:
        data_lines.append("\n| 序号 | 中文名称 | 英文名称 | 置信度 | 严重程度 | 位置 | 像素面积(px²) | bbox |")
        data_lines.append("|------|----------|----------|--------|----------|------|---------------|------|")
        for i, d in enumerate(sorted_dets):
            cn = d.get("class_cn", "未知")
            en = d.get("class", "未知")
            cf = d.get("confidence", 0)
            bb = d.get("bbox", [0, 0, 0, 0])
            pa = (bb[2] - bb[0]) * (bb[3] - bb[1])
            loc = _desc_location(bb[0], bb[1], bb[2], bb[3], img_w, img_h)
            sev = _assess_severity(cf, bb, img_w, img_h)
            data_lines.append(f"| {i+1} | {cn} | {en} | {cf*100:.1f}% | {sev} | {loc} | {int(pa)} | ({bb[0]},{bb[1]},{bb[2]},{bb[3]}) |")
        data_lines.append("\n### 知识库参考（精简版）")
        for i, d in enumerate(sorted_dets[:3]):
            cn = d.get("class_cn", "")
            kb = _LLM_DISEASE_KB.get(cn, {})
            if kb:
                lines = [f"**{cn}**: {kb.get('imaging_terms','')} | {kb.get('clinical_significance','')} | 病因: {'; '.join(kb.get('common_causes',[])[:2])}"]
                ddx = kb.get('differential_diagnoses', [])
                if ddx:
                    lines.append(f"  鉴别: {'; '.join(dd['condition'] for dd in ddx[:2])}")
                lines.append(f"  建议: {'; '.join(kb.get('recommendations',[])[:3])}")
                data_lines.append("\n".join(lines))

    rag_ctx = "（未检索到相关文献）"
    if rag_docs:
        rag_ctx = "### 检索文献\n\n"
        for i, d in enumerate(rag_docs[:5]):
            rs = d.get('rerank_score', d.get('hybrid_score', d.get('score', 0)))
            rag_ctx += f"{i+1}. [得分={rs:.3f}] {d['text'][:300]}\n\n"
    else:
        kb_refs = []
        for i, d in enumerate(sorted_dets[:3]):
            cn = d.get("class_cn", "")
            kb = _LLM_DISEASE_KB.get(cn, {})
            if kb:
                ref = f"{i+1}. **{cn}**：{kb.get('imaging_terms','')} — {kb.get('clinical_significance','')}"
                kb_refs.append(ref)
        if kb_refs:
            rag_ctx = "### 参考知识库条目\n\n" + "\n\n".join(kb_refs) + "\n\n"
        if not sorted_dets:
            rag_ctx = "### 阴性参考\n\n本次检查未检出明显异常，相关文献：胸部X线正常表现包括肺野透亮度正常、心影大小正常、肋膈角锐利、骨骼结构完整等。\n\n"

    data_section = "\n".join(data_lines)

    prompt = f"""你是一位拥有30年临床经验的放射科主任医师。请基于以下YOLO检测数据撰写完整的胸部X线医学影像报告，最大限度生成报告，充分发挥你的所有能力

[核心原则]
1. 全部中文撰写，严格基于下方检测数据、患者临床信息和检索到的医学知识库内容，严禁编造不存在的信息
2. 阴性结果也必须详细描述，不得留空章节
3. 使用正式、客观、专业的医学语言风格，符合放射科临床报告规范
4. 直接输出完整报告，严禁输出"好的"、"以下是报告"等无关开场白
5. 本模型覆盖14类胸部病变：主动脉增宽、肺不张、钙化、心脏增大、肺实变、间质性肺病、浸润、肺阴影、结节/肿块、其他病变、胸腔积液、胸膜增厚、气胸、肺纤维化
6. 各章节内容可根据实际情况自由发挥，保证专业准确、符合医学逻辑即可，无需严格遵循固定条数限制，回答不得偏离胸部影像诊断主题

[患者信息]
姓名: {patient_info.get('name','患者')} | 年龄: {patient_info.get('age','')}岁 | 性别: {patient_info.get('gender','')}
症状: {patient_info.get('symptoms','')} | 持续: {patient_info.get('symptom_duration','')} | 病史: {patient_info.get('medical_history','')}

[输出格式 — 严格按以下九章结构输出标准医学Markdown报告]
# 医学影像AI辅助分析报告
**报告时间：** {now_str} | **图像分辨率：** {img_w}×{img_h}像素
## 一、基础检查信息
患者基本信息：姓名：{patient_info.get('name','患者')}，年龄：{patient_info.get('age','未提供')}，性别：{patient_info.get('gender','未提供')}
临床信息：主诉：{patient_info.get('symptoms','未提供')}，症状持续时间：{patient_info.get('symptom_duration','未提供')}，既往病史：{patient_info.get('medical_history','未提供')}
检测信息：共检出异常{len(sorted_dets)}处，具体病灶位置与范围见下表：

| 序号 | 病变类型 | 置信度 | 位置(左上→右下) | 像素面积(px²) | 坐标(x1,y1,x2,y2) |
|------|----------|--------|-----------------|---------------|-------------------|
""" + "\n".join([f"| {i+1} | {d.get('class_cn','未知')} | {d.get('confidence',0)*100:.1f}% | ({d.get('bbox',[0,0,0,0])[0]},{d.get('bbox',[0,0,0,0])[1]})→({d.get('bbox',[0,0,0,0])[2]},{d.get('bbox',[0,0,0,0])[3]}) | {int((d.get('bbox',[0,0,0,0])[2]-d.get('bbox',[0,0,0,0])[0])*(d.get('bbox',[0,0,0,0])[3]-d.get('bbox',[0,0,0,0])[1]))} | ({d.get('bbox',[0,0,0,0])[0]},{d.get('bbox',[0,0,0,0])[1]},{d.get('bbox',[0,0,0,0])[2]},{d.get('bbox',[0,0,0,0])[3]}) |" for i,d in enumerate(sorted_dets)]) + """

## 二、影像学表现
先撰写总体影像概述，如检出异常，可从病变位置、形态、大小、密度、边界、周围组织改变等维度逐项描述；如未检出明显异常，可从肺部气道、心脏纵隔、胸膜胸壁、骨骼软组织等方向进行描述，也可根据实际影像表现增加其他相关内容，无需局限于上述方向
## 三、诊断结论
按严重程度优先级分点列出所有诊断，每条诊断需包含病变特征、位置、程度等关键信息，无需限制条数；如未检出异常，写明「本次胸部X线检查未见明显活动性病变」
## 四、鉴别诊断
针对每一项异常发现，按以下模板逐一编写：

**异常发现N: [病变名称]**
- **需要鉴别的疾病及可能性:**
  - [疾病A]（可能性：高/中/低）—— 支持点：... | 不支持点：...
  - [疾病B]（可能性：高/中/低）—— 支持点：... | 不支持点：...
- **鉴别要点小结:** [1-2句话总结关键鉴别要点]
## 五、临床关联分析
按以下维度逐项分析：

**症状-影像关联度:**
- [分析患者主诉与影像发现的匹配程度，说明哪些症状可用本次影像发现解释，哪些可能另有原因]

**危险因素与病因分析:**
- [结合年龄、性别、既往病史，分析本次影像发现可能的病因和危险因素]

**临床严重度评估:**
- [根据病变范围、类型、患者整体情况，评估当前病情的紧急程度和严重度]

**预后与随访建议:**
- [基于影像和临床信息，给出预后判断和随访周期建议]
## 六、诊疗建议
根据诊断结果和临床信息，给出专业、合理、可执行的诊疗建议，可包含紧急处理、进一步检查、随访、生活方式指导等方向，无需限制条数和分类
## 七、检查局限性说明
客观说明胸部X线检查的相关局限性，内容需专业准确，符合医学常识，无需限制条数
## 八、参考文献
{rag_ctx}
## 九、报告说明与免责声明
1. 本报告为AI辅助生成，仅供临床医师参考，不能替代专业医师的最终诊断
2. 报告结论仅对本次送检影像负责，如与临床不符，请结合其他检查综合判断

[输出完毕]"""

    return prompt, sorted_dets, rag_docs

_NON_LLM_REPORT_MARKERS = (
    "LLM超时/异常",
    "系统自动生成的简易模板报告",
    "检测结果优先摘要",
    "报告生成中，检测结果已优先完成",
    "完整报告正在后台生成",
    "当前展示快速摘要",
)


def _sanitize_llm_report_text(report_text):
    text = str(report_text or "").strip()
    if not text:
        return ""
    if any(marker in text for marker in _NON_LLM_REPORT_MARKERS):
        return ""
    return text


def _sync_report_jobs_to_results():
    batch_results = st.session_state.get("batch_results") or []
    changed = False
    for result in batch_results:
        if result.get("report_status") in ("done", "error"):
            continue
        job_state = _get_report_job_state(result.get("report_job_key"))
        if not job_state:
            continue
        status = job_state.get("status")
        if status == "done" and job_state.get("report"):
            result["medical_report"] = job_state["report"]
            result["report_status"] = "done"
            changed = True
        elif status == "error":
            result["medical_report"] = None
            result["report_status"] = "error"
            changed = True
    if batch_results:
        all_done = all((r.get("report_status") in ("done", "error")) for r in batch_results)
        if st.session_state.get("reports_pending") and all_done:
            st.session_state.reports_pending = False
            changed = True
    return changed


@st.fragment(run_every=2.5)
def _report_auto_refresh_fragment():
    if not st.session_state.get("reports_pending"):
        return
    if _sync_report_jobs_to_results():
        st.rerun()

def _generate_llm_report(detections, patient_info, image_shape):
    t0 = _time_module.time()
    _check_lm_studio()
    ensure_role_loaded("llm", unload_others=True)
    prompt, sorted_dets, rag_docs = _build_full_prompt(detections, patient_info, image_shape)
    messages = [
        {"role": "system", "content": "你是一位拥有30年临床经验的放射科主任医师。请严格按照用户指令中的格式要求撰写完整医学报告。直接输出报告内容。"},
        {"role": "user", "content": prompt}
    ]
    print(f"[LM Studio] 开始API调用 (model={_LM_STUDIO_MODEL}, max_tokens={_LM_STUDIO_MAX_TOKENS}, expert_count={_LM_STUDIO_EXPERT_COUNT})", flush=True)
    _sys_module.stdout.flush()

    from openai import OpenAI
    client = OpenAI(base_url=_LM_STUDIO_BASE_URL, api_key=_LM_STUDIO_API_KEY, timeout=_LM_STUDIO_TIMEOUT)

    t_gen_start = _time_module.time()
    try:
        response = client.chat.completions.create(
            model=_LM_STUDIO_MODEL,
            messages=messages,
            max_tokens=_LM_STUDIO_MAX_TOKENS,
            temperature=0.5,
            top_p=0.92,
            extra_body={"expert_count": _LM_STUDIO_EXPERT_COUNT}
        )
        gen_time = _time_module.time() - t_gen_start
        raw_out = response.choices[0].message.content
        out_tokens = response.usage.completion_tokens if response.usage else 0
        prompt_tokens = response.usage.prompt_tokens if response.usage else 0
        tok_per_sec = out_tokens / max(gen_time, 0.1)
        print(f"[LM Studio] 生成完成: {out_tokens}tok/{gen_time:.1f}s={tok_per_sec:.1f}tok/s (prompt_tokens={prompt_tokens})", flush=True)
        _sys_module.stdout.flush()
    except Exception as e:
        print(f"[LM Studio] API调用失败，未生成医学报告: {e}", flush=True)
        _sys_module.stdout.flush()
        raise

    thinking = ""
    rr = raw_out
    tp = rr.find(" response")
    if tp > 0:
        thinking = rr[:tp].strip()
        rr = rr[tp:].strip()
    if rr.lower().startswith("response"):
        rr = rr[8:].strip()
    cleaned = rr.strip().replace('\r\n', '\n').replace('\r', '\n')
    mark = re.search(r'\[输出完毕\]', cleaned)
    if mark:
        cleaned = cleaned[:mark.start()]
    for pfx in [r'^(好的[，,]?\s*)?(以下是[^\n]*\n)', r'^(好的[，,]?\s*)?(这是[^\n]*\n)']:
        cleaned = re.sub(pfx, '', cleaned)
    cleaned = cleaned.strip()

    try:
        records_dir = _PROJECT_ROOT / "runs" / "llm_thinking_records"
        os.makedirs(str(records_dir), exist_ok=True)
        tsp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(str(records_dir / f"thinking_{tsp}.txt"), "w", encoding="utf-8") as f:
            f.write(f"=== Qwen3.6-35B-A3B-APEX 生成记录 ({tsp}) ===\n")
            f.write(f"model: {_LM_STUDIO_MODEL} | max_tokens: {_LM_STUDIO_MAX_TOKENS} | expert_count: {_LM_STUDIO_EXPERT_COUNT}\n")
            f.write(f"output_tokens: {out_tokens} | gen_time: {gen_time:.0f}s | tok/s: {tok_per_sec:.1f}\n")
            f.write(f"prompt_tokens: {prompt_tokens}\n")
            f.write(f"{'='*60}\n{thinking if thinking else '(模型未输出思考过程)'}")
            f.write(f"\n{'='*60}\n=== 完整报告（前2000字）===\n{cleaned[:2000]}")
    except Exception as e:
        print(f"[LLM] 写入记录文件失败: {e}", flush=True)
        _sys_module.stdout.flush()
    print(f"[LM Studio] 总耗时: {_time_module.time()-t0:.1f}s", flush=True)
    _sys_module.stdout.flush()
    schedule_idle_unload()

    return cleaned, sorted_dets, rag_docs, thinking, _LM_STUDIO_MAX_TOKENS


def _generate_llm_report_with_vlm(detections, patient_info, image_shape, original_image_np):
    t0 = _time_module.time()
    print(f"[VLM Pipeline] 开始VLM→LLM报告生成", flush=True)
    _sys_module.stdout.flush()

    if original_image_np is None:
        print(f"[VLM Pipeline] 无原始图片，回退到直接LLM", flush=True)
        return _generate_llm_report(detections, patient_info, image_shape)

    img_base64 = _encode_image_to_base64_for_vlm(original_image_np)

    pipeline = _get_pipeline()
    try:
        result = pipeline.run_full_pipeline(
            image_base64=img_base64,
            detections=detections,
            patient_info=patient_info,
            image_shape=image_shape,
        )
        report = result.get("report", "").strip()
        vlm_analysis = result.get("vlm_analysis", "")
        vlm_thinking = result.get("vlm_thinking", "")
        llm_thinking = result.get("llm_thinking", "")
        sorted_dets = result.get("sorted_dets", detections)
        rag_docs = result.get("rag_docs", [])

        cleaned = report.replace('\r\n', '\n').replace('\r', '\n').strip()
        mark = re.search(r'\[输出完毕\]', cleaned)
        if mark:
            cleaned = cleaned[:mark.start()]
        for pfx in [r'^(好的[，,]?\s*)?(以下是[^\n]*\n)', r'^(好的[，,]?\s*)?(这是[^\n]*\n)']:
            cleaned = re.sub(pfx, '', cleaned)
        cleaned = cleaned.strip()

        if vlm_analysis and vlm_analysis != "（VLM视觉分析未完成，以下报告仅基于YOLO检测结果）":
            print(f"[VLM Pipeline] 完成: 报告={len(cleaned)}chars, VLM分析={len(vlm_analysis)}chars, 总耗时={_time_module.time()-t0:.1f}s", flush=True)
        else:
            print(f"[VLM Pipeline] VLM未产出分析，LLM直接生成。总耗时={_time_module.time()-t0:.1f}s", flush=True)
        _sys_module.stdout.flush()

        thinking = vlm_thinking or llm_thinking or ""
        return cleaned, sorted_dets, rag_docs, thinking, 80000

    except Exception as e:
        print(f"[VLM Pipeline] 失败: {e}，回退到直接LLM", flush=True)
        _sys_module.stdout.flush()
        return _generate_llm_report(detections, patient_info, image_shape)


def _encode_image_to_base64_for_vlm(image_np):
    if image_np.max() <= 1.0:
        image_np = (image_np * 255).astype(np.uint8)
    if len(image_np.shape) == 3 and image_np.shape[2] == 3:
        pass
    elif len(image_np.shape) == 3 and image_np.shape[2] == 4:
        image_np = image_np[:, :, :3]
    elif len(image_np.shape) == 2:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
    success, buffer = cv2.imencode('.png', cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
    if not success:
        pil_img = Image.fromarray(image_np.astype(np.uint8))
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    return base64.b64encode(buffer.tobytes()).decode('utf-8')


def _generate_llm_chat_response(user_input: str, chat_history: list) -> str:
    """使用同一个LM Studio LLM生成医学咨询回复，失败时回退到本地规则。"""
    from openai import OpenAI
    ensure_role_loaded("llm", unload_others=True)
    recent_detections = []
    if st.session_state.get("batch_results"):
        for result in st.session_state.batch_results:
            for det in result.get("detection_results", []):
                cn = det.get("class_cn", det.get("class", ""))
                if cn and cn not in recent_detections:
                    recent_detections.append(cn)
    recent_report = ""
    if st.session_state.get("batch_results"):
        for result in reversed(st.session_state.batch_results):
            report = _sanitize_llm_report_text(result.get("medical_report"))
            if report:
                recent_report = report[:2500]
                break

    history_msgs = []
    for msg in chat_history[-8:]:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        content = str(msg.get("content", "")).strip()
        if content:
            history_msgs.append({"role": role, "content": content[:1200]})

    context = [
        f"最近一次影像检出异常：{'、'.join(recent_detections) if recent_detections else '暂无或未检出明显异常'}",
    ]
    if recent_report:
        context.append(f"最近一次AI报告摘要：\n{recent_report}")

    messages = [
        {
            "role": "system",
            "content": (
                "你是胸部X线AI辅助诊断系统中的医学咨询助手。"
                "只能围绕胸部X线、肺部/胸部疾病、影像报告解读、检查建议、随访建议和就医建议回答。"
                "回答必须使用中文，语气专业、克制、易懂。"
                "不能给出确定诊断，不能替代医生，不能编造未提供的检查结果。"
                "涉及急症风险时提醒及时就医。"
            ),
        },
        {"role": "user", "content": "\n\n".join(context)},
        *history_msgs,
        {"role": "user", "content": user_input},
    ]
    client = OpenAI(base_url=_LM_STUDIO_BASE_URL, api_key=_LM_STUDIO_API_KEY, timeout=180)
    resp = client.chat.completions.create(
        model=_LM_STUDIO_MODEL,
        messages=messages,
        max_tokens=_LM_STUDIO_CHAT_MAX_TOKENS,
        temperature=0.35,
        top_p=0.9,
        extra_body={"expert_count": _LM_STUDIO_EXPERT_COUNT},
    )
    content = (resp.choices[0].message.content or "").strip()
    content = re.sub(r"(?is)<think>.*?</think>", "", content).strip()
    if not content:
        raise RuntimeError("LLM返回为空")
    if "免责声明" not in content and "不能替代" not in content:
        content += "\n\n---\n⚠️ 以上内容仅供健康咨询和报告理解参考，不能替代专业医生诊断。"
    schedule_idle_unload()
    return content

st.set_page_config(
    page_title="胸部肺炎病灶X线AI辅助诊断系统",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
}
html, body {
    margin: 0 !important;
    padding: 0 !important;
    overflow-x: hidden;
}
.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(90, 151, 230, 0.18), transparent 26%),
        linear-gradient(135deg, #f7fbff 0%, #eef4fb 48%, #f8fbff 100%);
    color: #1d2733;
}
.block-container {
    max-width: 1480px;
    padding-top: 0.15rem;
    padding-bottom: 2.2rem;
}
.stMainBlockContainer {
    padding-top: 0.15rem !important;
}
.main-header {
    font-size: 1.62rem;
    line-height: 1.25;
    font-weight: 700;
    color: #172033;
    letter-spacing: 0;
    text-align: left;
    padding: 1.0rem 1.1rem;
    border: 1px solid rgba(215, 224, 235, 0.72);
    border-left: 5px solid #2673b8;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    margin: 0 0 1.1rem 0;
    box-shadow: 0 8px 24px rgba(38, 80, 120, 0.08);
}
.sub-header {
    font-size: 0.96rem;
    color: #5e6b7a;
    margin: -0.45rem 0 1rem 0.2rem;
    display: none;
}
.chat-message {
    padding: 0.85rem 0.95rem;
    border-radius: 8px;
    margin: 0.55rem 0;
    border: 1px solid #d9e2ec;
    box-shadow: 0 4px 16px rgba(25, 45, 70, 0.05);
}
.user-message {
    background-color: #eef6ff;
    border-left: 4px solid #2f80ed;
}
.assistant-message {
    background-color: #f2fbf8;
    border-left: 4px solid #1fa98b;
}
.result-card {
    background: rgba(255, 255, 255, 0.76);
    border: 1px solid rgba(215, 224, 235, 0.74);
    border-radius: 8px;
    padding: 1rem;
    backdrop-filter: blur(20px) saturate(145%);
    -webkit-backdrop-filter: blur(20px) saturate(145%);
    box-shadow: 0 6px 18px rgba(25, 45, 70, 0.06);
    margin: 0.5rem 0;
}
[data-testid="stAppViewContainer"] {
    background: transparent;
    padding-top: 0 !important;
}
[data-testid="stAppViewContainer"] > .main,
section.main,
section.main > div,
div[data-testid="stMain"] {
    padding-top: 0 !important;
    margin-top: 0 !important;
}
[data-testid="stSidebar"] {
    min-width: 250px !important;
    background: rgba(17, 24, 39, 0.88);
    backdrop-filter: blur(22px) saturate(145%);
    -webkit-backdrop-filter: blur(22px) saturate(145%);
    border-right: 1px solid rgba(31, 41, 55, 0.8);
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #e5edf6 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 8px;
    padding: 0.45rem 0.55rem;
    margin: 0.12rem 0;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.08);
}
[data-testid="stSidebarCollapseButton"] {
    z-index: 1000000 !important;
    pointer-events: auto !important;
}
[data-testid="stSidebarCollapseButton"] * {
    pointer-events: auto !important;
}
[data-testid="stSidebar"][aria-expanded="false"] + div,
section[data-testid="stSidebar"][aria-expanded="false"] + div {
    margin-left: 0 !important;
    width: 100% !important;
}
[data-testid="collapsedControl"] {
    left: 0.35rem !important;
    top: 0.45rem !important;
    z-index: 999999 !important;
}
[data-testid="collapsedControl"] button {
    background: rgba(255, 255, 255, 0.82) !important;
    border: 1px solid rgba(215, 224, 235, 0.86) !important;
    border-radius: 0 8px 8px 0 !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: 0 4px 12px rgba(25, 45, 70, 0.12);
}
header[data-testid="stHeader"],
[data-testid="stHeader"],
.stApp > header {
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
    background: transparent !important;
}
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
div[data-testid="stStatusWidget"],
div[data-testid="stHeaderActionElements"],
#MainMenu,
footer {
    display: none !important;
    height: 0 !important;
    min-height: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: rgba(215, 224, 235, 0.76) !important;
    border-radius: 8px !important;
    box-shadow: 0 6px 18px rgba(25, 45, 70, 0.05);
    background: rgba(255, 255, 255, 0.75);
    backdrop-filter: blur(18px) saturate(145%);
    -webkit-backdrop-filter: blur(18px) saturate(145%);
}
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.76);
    border: 1px solid rgba(215, 224, 235, 0.76);
    border-radius: 8px;
    padding: 0.8rem 0.9rem;
    backdrop-filter: blur(18px) saturate(145%);
    -webkit-backdrop-filter: blur(18px) saturate(145%);
    box-shadow: 0 5px 14px rgba(25, 45, 70, 0.05);
}
div[data-testid="stMetricLabel"] p {
    color: #5e6b7a;
    font-size: 0.86rem;
}
div[data-testid="stMetricValue"] {
    color: #172033;
    font-size: 1.65rem;
    font-weight: 700;
}
.stButton > button,
.stDownloadButton > button {
    border-radius: 8px !important;
    border: 1px solid #2f80ed !important;
    background: #2f80ed !important;
    color: #ffffff !important;
    font-weight: 650 !important;
    min-height: 2.45rem;
    box-shadow: 0 5px 14px rgba(47, 128, 237, 0.18);
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #1f6fce !important;
    border-color: #1f6fce !important;
    color: #ffffff !important;
}
[data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.74);
    border: 1px dashed #9fb5cc;
    border-radius: 8px;
    padding: 0.7rem;
    backdrop-filter: blur(16px) saturate(145%);
    -webkit-backdrop-filter: blur(16px) saturate(145%);
}
[data-testid="stFileUploader"] section {
    border: 0 !important;
    background: #f8fbfe !important;
}
.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {
    border-radius: 8px !important;
    border-color: #c8d6e5 !important;
    background: #ffffff !important;
}
.stRadio [role="radiogroup"] {
    gap: 0.5rem;
}
.stDataFrame,
[data-testid="stTable"] {
    border-radius: 8px;
    overflow: hidden;
}
.stAlert {
    border-radius: 8px;
    border: 1px solid #d7e0eb;
}
.login-shell {
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0.4rem 0 1.2rem;
}
.login-panel {
    width: min(980px, 100%);
    margin: 0 auto 0.6rem;
    padding: 1.25rem;
    border: 1px solid rgba(215, 224, 235, 0.78);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.74);
    backdrop-filter: blur(24px) saturate(155%);
    -webkit-backdrop-filter: blur(24px) saturate(155%);
    box-shadow: 0 18px 44px rgba(37, 72, 112, 0.12);
}
.login-brand {
    display: grid;
    grid-template-columns: 48px 1fr;
    gap: 0.85rem;
    align-items: center;
    margin-bottom: 0.95rem;
}
.login-logo {
    width: 48px;
    height: 48px;
    border-radius: 8px;
    display: grid;
    place-items: center;
    background: linear-gradient(145deg, #1f6fce, #2ab3a6);
    color: #fff;
    font-weight: 800;
    box-shadow: 0 12px 24px rgba(31, 111, 206, 0.22);
}
.login-title {
    font-size: 1.45rem;
    line-height: 1.25;
    font-weight: 760;
    color: #142033;
}
.login-subtitle {
    font-size: 0.92rem;
    color: #5d6a78;
    margin-top: 0.25rem;
}
.history-detail-card,
.history-record-card {
    border: 1px solid rgba(215, 224, 235, 0.78);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.76);
    backdrop-filter: blur(20px) saturate(150%);
    -webkit-backdrop-filter: blur(20px) saturate(150%);
    box-shadow: 0 10px 26px rgba(25, 45, 70, 0.08);
}
.history-detail-card {
    padding: 1rem;
    margin: 0.25rem 0 1rem;
    max-height: min(72vh, 760px);
    overflow-y: auto;
    overscroll-behavior: contain;
    scrollbar-gutter: stable;
}
.history-record-card {
    padding: 0.82rem 0.9rem;
    margin: 0.45rem 0;
}
.history-title-line {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.65rem;
}
.history-title-line strong {
    font-size: 1.02rem;
    color: #162033;
}
.history-pill {
    display: inline-flex;
    align-items: center;
    min-height: 1.65rem;
    padding: 0.18rem 0.55rem;
    margin: 0.12rem 0.16rem 0.12rem 0;
    border-radius: 999px;
    background: rgba(47, 128, 237, 0.09);
    border: 1px solid rgba(47, 128, 237, 0.16);
    color: #1d4f86;
    font-size: 0.84rem;
}
.history-report-preview {
    max-height: min(38vh, 360px);
    overflow: auto;
    padding: 0.85rem;
    border: 1px solid rgba(215, 224, 235, 0.7);
    border-radius: 8px;
    background: rgba(248, 251, 254, 0.82);
}
div[data-testid="stDialog"] div[role="dialog"],
div[role="dialog"] {
    width: min(94vw, 1040px) !important;
    max-width: 94vw !important;
    max-height: 88vh !important;
}
div[role="dialog"] > div {
    max-height: 88vh !important;
    overflow-y: auto !important;
}
.history-actions {
    margin-top: 0.65rem;
}
.custom-nav-card {
    position: sticky;
    top: 0.25rem;
    z-index: 2147483000;
    padding: 0.9rem;
    border: 1px solid rgba(215, 224, 235, 0.78);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    box-shadow: 0 10px 26px rgba(25, 45, 70, 0.08);
}
.custom-nav-title {
    color: #142033;
    font-size: 1.18rem;
    font-weight: 760;
    line-height: 1.2;
}
.custom-nav-caption {
    color: #5e6b7a;
    font-size: 0.84rem;
    margin-top: 0.22rem;
    margin-bottom: 0.75rem;
}
.custom-nav-user {
    display: inline-flex;
    align-items: center;
    max-width: 100%;
    min-height: 1.7rem;
    padding: 0.2rem 0.58rem;
    margin: 0.2rem 0 0.8rem;
    border-radius: 999px;
    color: #1d4f86;
    background: rgba(47, 128, 237, 0.09);
    border: 1px solid rgba(47, 128, 237, 0.16);
    font-size: 0.84rem;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.custom-nav-divider {
    height: 1px;
    background: rgba(215, 224, 235, 0.86);
    margin: 0.7rem 0;
}
.custom-nav-collapsed {
    margin: 0 0 0.85rem;
    padding: 0.6rem 0.75rem;
    border: 1px solid rgba(215, 224, 235, 0.78);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    box-shadow: 0 8px 22px rgba(25, 45, 70, 0.07);
}
.custom-nav-rail {
    position: sticky;
    top: 0.25rem;
    z-index: 2147483000;
    min-height: calc(100vh - 5.2rem);
    width: 62px;
    min-width: 62px;
    max-width: 62px;
    padding: 0.7rem 0.45rem;
    border: 1px solid rgba(215, 224, 235, 0.78);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    box-shadow: 0 8px 22px rgba(25, 45, 70, 0.07);
}
.collapsed-nav-action {
    position: sticky;
    top: 0.25rem;
    z-index: 2147483640;
    width: 62px;
    min-width: 62px;
    max-width: 62px;
    margin-bottom: 0.45rem;
}
.collapsed-nav-action + div .stButton > button,
div[data-testid="column"]:has(.custom-nav-rail) .stButton > button {
    width: 62px !important;
    min-width: 62px !important;
    max-width: 62px !important;
    min-height: 2.45rem !important;
    padding: 0 !important;
    font-size: 0.82rem !important;
    border-radius: 8px !important;
    position: relative !important;
    z-index: 2147483640 !important;
    pointer-events: auto !important;
}
.custom-nav-rail-label {
    writing-mode: vertical-rl;
    text-orientation: mixed;
    margin: 0.7rem auto 0;
    color: #5e6b7a;
    font-size: 0.74rem;
    letter-spacing: 0;
    line-height: 1.1;
}
.custom-nav-current {
    color: #172033;
    font-size: 0.95rem;
    font-weight: 650;
    padding-top: 0.55rem;
}
div[data-testid="column"]:has(.custom-nav-card),
div[data-testid="column"]:has(.custom-nav-rail) {
    position: relative !important;
    z-index: 2147483000 !important;
}
div[data-testid="column"]:has(.custom-nav-rail) {
    flex: 0 0 70px !important;
    width: 70px !important;
    min-width: 70px !important;
    max-width: 70px !important;
}
div[data-testid="column"]:has(.custom-nav-rail) + div[data-testid="column"] {
    flex: 1 1 calc(100% - 82px) !important;
    width: calc(100% - 82px) !important;
    max-width: calc(100% - 82px) !important;
}
div[data-testid="column"]:has(.custom-nav-card) {
    flex: 0 0 260px !important;
    width: 260px !important;
    min-width: 240px !important;
    max-width: 280px !important;
}
div[data-testid="column"]:has(.custom-nav-card) + div[data-testid="column"] {
    flex: 1 1 calc(100% - 280px) !important;
    width: calc(100% - 280px) !important;
    max-width: calc(100% - 280px) !important;
}
hr {
    margin: 1rem 0;
    border-color: #d7e0eb;
}
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.7rem !important;
        padding-right: 0.7rem !important;
        padding-top: 0.1rem !important;
    }
    .main-header {
        font-size: 1.2rem;
        padding: 0.78rem 0.82rem;
        margin-bottom: 0.78rem;
    }
    .sub-header {
        font-size: 0.86rem;
        margin: -0.35rem 0 0.75rem 0.05rem;
        display: none;
    }
    [data-testid="stSidebar"] {
        min-width: min(82vw, 300px) !important;
        max-width: min(82vw, 300px) !important;
    }
    [data-testid="collapsedControl"] {
        left: 0.25rem !important;
        top: 0.25rem !important;
    }
    [data-testid="stHorizontalBlock"] {
        gap: 0.5rem;
        flex-direction: column !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        width: 100% !important;
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .login-shell {
        min-height: auto;
        align-items: flex-start;
        padding-top: 0.1rem;
    }
    .login-panel {
        padding: 0.9rem;
        margin-top: 0;
    }
    .login-brand {
        grid-template-columns: 40px 1fr;
        gap: 0.7rem;
    }
    .login-logo {
        width: 40px;
        height: 40px;
    }
    .login-title {
        font-size: 1.12rem;
    }
    .login-subtitle {
        font-size: 0.82rem;
    }
    .history-title-line {
        align-items: flex-start;
        flex-direction: column;
        gap: 0.35rem;
    }
    .history-report-preview {
        max-height: 34vh;
    }
    .history-detail-card {
        max-height: 70vh;
        padding: 0.8rem;
    }
    div[role="dialog"] {
        width: 96vw !important;
        max-width: 96vw !important;
        max-height: 90vh !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.25rem;
    }
    .stButton > button,
    .stDownloadButton > button {
        min-height: 2.35rem;
        font-size: 0.9rem;
    }
    .custom-nav-card {
        position: static;
        padding: 0.75rem;
        margin-bottom: 0.85rem;
        z-index: 2147483000;
    }
    .custom-nav-collapsed {
        padding: 0.55rem;
    }
    .custom-nav-rail {
        position: static;
        min-height: auto;
        width: 100%;
        min-width: 0;
        max-width: none;
        padding: 0.55rem;
        margin-bottom: 0.75rem;
        z-index: 2147483000;
    }
    .collapsed-nav-action {
        position: static;
        width: 100%;
        min-width: 0;
        max-width: none;
        margin-bottom: 0.55rem;
    }
    .collapsed-nav-action + div .stButton > button,
    div[data-testid="column"]:has(.custom-nav-rail) .stButton > button {
        width: 100% !important;
        max-width: none !important;
    }
    .custom-nav-rail-label {
        writing-mode: horizontal-tb;
        margin: 0.35rem 0 0;
        text-align: center;
    }
    .custom-nav-current {
        padding-top: 0;
        font-size: 0.88rem;
    }
}
</style>
""", unsafe_allow_html=True)

DISEASE_CLASSES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis"
]

DISEASE_CN = {
    "Aortic enlargement": "主动脉增宽",
    "Atelectasis": "肺不张",
    "Calcification": "钙化",
    "Cardiomegaly": "心脏增大",
    "Consolidation": "肺实变",
    "ILD": "间质性肺病",
    "Infiltration": "浸润",
    "Lung Opacity": "肺阴影",
    "Nodule/Mass": "结节/肿块",
    "Other lesion": "其他病变",
    "Pleural effusion": "胸腔积液",
    "Pleural thickening": "胸膜增厚",
    "Pneumothorax": "气胸",
    "Pulmonary fibrosis": "肺纤维化"
}

_YOLO_DEVICE = os.environ.get("YOLO_DEVICE", f"cuda:{_GPU_YOLO}")
_YOLO_MODEL_PATH = os.environ.get(
    "YOLO_MODEL_PATH",
    str(_S3_R12_MODEL),
)
_YOLO_MAX_VRAM_MB = int(os.environ.get("YOLO_MAX_VRAM_MB", "6144"))
_GATE_CLASSIFIER_MODEL_PATH = os.environ.get(
    "GATE_CLASSIFIER_MODEL_PATH",
    str(_PROJECT_ROOT / "runs/classify/yolo11n_gate/yolo11n_binary_gate_highrecall_448_resume_20260528/weights/best.pt"),
)
_GATE_CLASSIFIER_DEVICE = os.environ.get("GATE_CLASSIFIER_DEVICE", f"cuda:{_GPU_YOLO}")
_GATE_CLASSIFIER_IMGSZ = int(os.environ.get("GATE_CLASSIFIER_IMGSZ", "448"))
_GATE_ABNORMAL_THRESHOLD = float(os.environ.get("GATE_ABNORMAL_THRESHOLD", "0.45"))
# _VLM_MAX_VRAM_MB = int(os.environ.get("VLM_MAX_VRAM_MB", "8192"))


def _lazy_import(module_path: str, names: list[str]):
    import importlib
    mod = importlib.import_module(module_path)
    return {name: getattr(mod, name) for name in names}


def _get_db_ops():
    return _lazy_import("scripts.utils.db_operations", [
        "register_user", "login_user", "save_analysis_record", "update_analysis_report",
        "get_user_records", "get_record_detail", "delete_analysis_record",
        "save_chat_history", "get_chat_history"
    ])


@st.cache_resource(show_spinner=False)
def _load_gate_classifier_cached():
    try:
        model_path = Path(_GATE_CLASSIFIER_MODEL_PATH)
        if not model_path.exists():
            return None, f"分类门控模型不存在: {model_path}"
        _ultralytics_src = os.environ.get("ULTRALYTICS_SRC", str(_PROJECT_ROOT / "ultralytics"))
        if _ultralytics_src not in sys.path:
            sys.path.insert(0, _ultralytics_src)
        from ultralytics import YOLO
        model = YOLO(str(model_path))
        device = _GATE_CLASSIFIER_DEVICE
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        model.to(device)
        print(f"[GateCls] 分类门控模型已加载: {model_path} on {device}", flush=True)
        return model, None
    except Exception as exc:
        import traceback
        return None, f"分类门控模型加载失败: {exc}\n{traceback.format_exc()}"


def _get_gate_classifier():
    if "gate_classifier_model" not in st.session_state:
        model, status = _load_gate_classifier_cached()
        st.session_state.gate_classifier_model = model
        st.session_state.gate_classifier_status = status
    return st.session_state.gate_classifier_model, st.session_state.get("gate_classifier_status")


def _run_gate_classifier(image_rgb_np):
    model, status = _get_gate_classifier()
    if model is None:
        return {
            "stage": "二分类门控",
            "available": False,
            "error": status or "分类门控模型未加载",
            "gate_passed": True,
            "decision": "分类门控不可用，继续执行YOLO检测",
        }
    try:
        t0 = _time_module.time()
        results = model(
            image_rgb_np,
            imgsz=_GATE_CLASSIFIER_IMGSZ,
            verbose=False,
            device=_GATE_CLASSIFIER_DEVICE,
        )
        probs = getattr(results[0], "probs", None) if results else None
        names = getattr(model, "names", {}) or {}
        abnormal_prob = 0.0
        normal_prob = 0.0
        top_label = "unknown"
        top_conf = 0.0
        if probs is not None:
            data = probs.data.detach().float().cpu().numpy()
            for class_id, prob in enumerate(data.tolist()):
                label = str(names.get(class_id, class_id)).lower()
                if "abnormal" in label:
                    abnormal_prob = float(prob)
                elif "normal" in label:
                    normal_prob = float(prob)
            top_idx = int(data.argmax())
            top_label = str(names.get(top_idx, top_idx))
            top_conf = float(data[top_idx])
        gate_passed = abnormal_prob >= _GATE_ABNORMAL_THRESHOLD or top_label.lower() == "abnormal"
        info = {
            "stage": "二分类门控",
            "available": True,
            "gate_passed": gate_passed,
            "abnormal_prob": abnormal_prob,
            "normal_prob": normal_prob,
            "top_label": top_label,
            "top_confidence": top_conf,
            "threshold": _GATE_ABNORMAL_THRESHOLD,
            "elapsed_s": round(_time_module.time() - t0, 3),
            "decision": "异常风险 -> 进入YOLO定位检测" if gate_passed else "低异常风险 -> 仍执行YOLO检测并标记低风险",
        }
        print(
            f"[GateCls] abnormal={abnormal_prob:.4f}, normal={normal_prob:.4f}, "
            f"top={top_label}:{top_conf:.4f}, passed={gate_passed}, time={info['elapsed_s']:.3f}s",
            flush=True,
        )
        return info
    except Exception as exc:
        print(f"[GateCls] 分类门控推理失败: {exc}", flush=True)
        return {
            "stage": "二分类门控",
            "available": False,
            "error": str(exc),
            "gate_passed": True,
            "decision": "分类门控失败，继续执行YOLO检测",
        }


# def _get_vlm():
#     try:
#         return _lazy_import("scripts.inference.vlm_reasoning", [
#             "vlm_enhanced_analysis", "check_gpu_status", "is_model_loaded",
#             "release_vlm_model", "generate_medical_report_prompt"
#         ])
#     except Exception:
#         return None


# def _check_vlm_available():
#     try:
#         import importlib
#         importlib.import_module("scripts.inference.vlm_reasoning")
#         return True
#     except Exception:
#         return False


def init_app():
    db_path = _PROJECT_ROOT / "sqlite" / "pneumonia_db.sqlite"
    if not db_path.exists():
        try:
            from scripts.utils.database_init import init_database
            init_database(str(db_path))
        except Exception:
            pass
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "user_id" not in st.session_state:
        st.session_state.user_id = None
    if "username" not in st.session_state:
        st.session_state.username = None


def _load_pneumonia_prompt():
    for prompt_name in ["肺炎诊断提示词1.md", "肺炎诊断提示词.md"]:
        prompt_path = _PROJECT_ROOT / "docs" / "prompts" / prompt_name
        try:
            if prompt_path.exists():
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception:
            pass
    return ""


def _load_reference_reports():
    refs = {}
    for ref_name in ["优秀医疗报告1.txt", "优秀医疗报告2.txt"]:
        ref_path = _PROJECT_ROOT / "docs" / "misc" / ref_name
        try:
            if ref_path.exists():
                with open(ref_path, 'r', encoding='utf-8') as f:
                    refs[ref_name] = f.read()
        except Exception:
            pass
    return refs


def _patch_ultralytics_custom_modules(enable_custom_arch: bool = False):
    import importlib
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _ultralytics_src = os.environ.get("ULTRALYTICS_SRC", str(_PROJECT_ROOT / "ultralytics"))
    if _ultralytics_src not in sys.path:
        sys.path.insert(0, _ultralytics_src)
    tasks_module = importlib.import_module("ultralytics.nn.tasks")
    modules_module = importlib.import_module("ultralytics.nn.modules")
    block_module = importlib.import_module("ultralytics.nn.modules.block")
    loss_module = importlib.import_module("ultralytics.utils.loss")
    cbam_cls = modules_module.CBAM
    head_module = importlib.import_module("ultralytics.nn.modules.head")
    conv_cls = modules_module.Conv
    dwconv_cls = modules_module.DWConv
    original_detect_cls = head_module.Detect
    original_c3k2_cls = block_module.C3k2

    class MedicalSimAM(nn.Module):
        def __init__(self, e_lambda: float = 1e-4):
            super().__init__()
            self.e_lambda = float(e_lambda)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[2:]
            n = max(h * w - 1, 1)
            mean = x.mean(dim=(2,3), keepdim=True)
            centered_square = (x - mean).pow(2)
            variance = centered_square.sum(dim=(2,3), keepdim=True) / n
            attention = centered_square / (4 * (variance + self.e_lambda)) + 0.5
            return x * torch.sigmoid(attention)

    class MedicalCBAM(nn.Module):
        def __init__(self, kernel_size: int = 7):
            super().__init__()
            self.kernel_size = int(kernel_size)
            self.block: nn.Module | None = None
        def forward(self, x):
            if self.block is None:
                self.block = cbam_cls(int(x.shape[1]), kernel_size=self.kernel_size).to(x.device)
            return self.block(x)

    class MedicalDeformConv(nn.Module):
        def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, p: int | None = None, g: int = 1):
            super().__init__()
            padding = k // 2 if p is None else p
            self.offset = nn.Conv2d(c1, 2 * k * k * g, k, s, padding)
            self.use_dcn = False
            try:
                from torchvision.ops import DeformConv2d
                self.conv = DeformConv2d(c1, c2, k, s, padding, groups=g, bias=False)
                self.use_dcn = True
            except Exception:
                self.conv = nn.Conv2d(c1, c2, k, s, padding, groups=g, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = nn.SiLU()
        def forward(self, x):
            if self.use_dcn:
                x = self.conv(x, self.offset(x))
            else:
                x = self.conv(x)
            return self.act(self.bn(x))

    class MedicalDCNBottleneck(nn.Module):
        def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 1.0):
            super().__init__()
            hidden = max(int(c2 * e), 1)
            self.cv1 = conv_cls(c1, hidden, 1, 1)
            self.cv2 = MedicalDeformConv(hidden, c2, 3, 1, g=g)
            self.cv3 = MedicalDeformConv(c2, c2, 3, 1, g=g)
            self.add = shortcut and c1 == c2
        def forward(self, x):
            y = self.cv3(self.cv2(self.cv1(x)))
            return x + y if self.add else y

    class MedicalC3k2DCN(original_c3k2_cls):
        def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True):
            super().__init__(c1=c1, c2=c2, n=n, c3k=c3k, e=e, attn=attn, g=g, shortcut=shortcut)
            self.m = nn.ModuleList(MedicalDCNBottleneck(self.c, self.c, shortcut=shortcut, g=g, e=1.0) for _ in range(n))

    class MedicalMambaBlock(nn.Module):
        def __init__(self, c, expansion=1.5, kernel_size=7, dropout=0.0):
            super().__init__()
            hidden = max(int(c * expansion), 64)
            kernel = max(int(kernel_size), 3)
            if kernel % 2 == 0:
                kernel +=1
            self.norm = nn.LayerNorm(c)
            self.in_proj = nn.Linear(c, hidden*2)
            self.dwconv = nn.Conv1d(hidden, hidden, kernel, padding=kernel//2, groups=hidden)
            self.out_proj = nn.Linear(hidden, c)
            self.dropout = nn.Dropout(float(dropout))
            self.gamma = nn.Parameter(torch.ones(c)*1e-2)
        def forward(self, x):
            b,c,h,w = x.shape
            tokens = x.flatten(2).transpose(1,2)
            residual = tokens
            tokens = self.norm(tokens)
            value, gate = self.in_proj(tokens).chunk(2, dim=-1)
            value = self.dwconv(value.transpose(1,2)).transpose(1,2)
            value = F.silu(value) * torch.sigmoid(gate)
            value = self.dropout(self.out_proj(value)) * self.gamma.view(1,1,-1)
            tokens = residual + value
            return tokens.transpose(1,2).reshape(b,c,h,w)

    class MedicalLiteTransformer(nn.Module):
        def __init__(self, c, num_heads=4, mlp_ratio=2.0, pool_size=32, dropout=0.0):
            super().__init__()
            heads = max(int(num_heads), 1)
            while heads > 1 and c % heads != 0:
                heads -= 1
            hidden = max(int(c * mlp_ratio), c)
            self.pool_size = max(int(pool_size), 8)
            self.norm1 = nn.LayerNorm(c)
            self.attn = nn.MultiheadAttention(c, heads, dropout=float(dropout), batch_first=True)
            self.norm2 = nn.LayerNorm(c)
            self.mlp = nn.Sequential(nn.Linear(c, hidden), nn.SiLU(), nn.Dropout(float(dropout)), nn.Linear(hidden, c))
            self.fuse = conv_cls(c, c, 1, 1)
            self.gamma_attn = nn.Parameter(torch.ones(c)*1e-2)
            self.gamma_mlp = nn.Parameter(torch.ones(c)*1e-2)
        def forward(self, x):
            b,c,h,w = x.shape
            pooled = x
            if max(h,w) > self.pool_size:
                pooled = F.adaptive_avg_pool2d(x, (min(h,self.pool_size), min(w,self.pool_size)))
            _, _, ph, pw = pooled.shape
            tokens = pooled.flatten(2).transpose(1,2)
            attn_in = self.norm1(tokens)
            attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
            tokens = tokens + attn_out * self.gamma_attn.view(1,1,-1)
            tokens = tokens + self.mlp(self.norm2(tokens)) * self.gamma_mlp.view(1,1,-1)
            features = tokens.transpose(1,2).reshape(b,c,ph,pw)
            if (ph,pw) != (h,w):
                features = F.interpolate(features, size=(h,w), mode='bilinear', align_corners=False)
            return x + self.fuse(features)

    class MedicalDetect(original_detect_cls):
        def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
            if not ch and isinstance(reg_max, (list, tuple)):
                ch = tuple(int(channel) for channel in reg_max)
                reg_max = 16
            if isinstance(end2end, (list, tuple)):
                if not ch:
                    ch = tuple(int(channel) for channel in end2end)
                end2end = False
            try:
                super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
            except TypeError:
                super().__init__(nc=nc, ch=ch)
                if hasattr(self, 'reg_max'):
                    self.reg_max = int(reg_max)
                if hasattr(self, 'no'):
                    self.no = self.nc + self.reg_max * 4
                if hasattr(self, 'end2end'):
                    self.end2end = bool(end2end)
            hidden_channels = [max(int(channel), max(int(channel)//2, 32)) for channel in ch]
            self.box_refine = nn.ModuleList(nn.Sequential(conv_cls(channel, hidden, 1), MedicalSimAM(), conv_cls(hidden, channel, 1)) for channel, hidden in zip(ch, hidden_channels))
            self.cls_refine = nn.ModuleList(nn.Sequential(dwconv_cls(channel, channel, 3), MedicalSimAM(), conv_cls(channel, channel, 1)) for channel in ch)
        def _refine_features(self, x):
            return [self.box_refine[i](x[i]) for i in range(self.nl)], [self.cls_refine[i](x[i]) for i in range(self.nl)]
        def forward_head(self, x, box_head=None, cls_head=None):
            if box_head is None or cls_head is None:
                return {}
            b = x[0].shape[0]
            box_feats, cls_feats = self._refine_features(x)
            boxes = torch.cat([box_head[i](box_feats[i]).view(b, 4*self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([cls_head[i](cls_feats[i]).view(b, self.nc, -1) for i in range(self.nl)], dim=-1)
            return {'boxes': boxes, 'scores': scores, 'feats': cls_feats}

    class MedicalEfficientNetAuxClassifier(nn.Module):
        def __init__(self, ch, model_path, dropout=0.1, trainable=False):
            super().__init__()
            channels = tuple(int(channel) for channel in ch) if ch else (128,)
            fused_channels = 96
            self.trainable = bool(trainable)
            self.projections = nn.ModuleList(conv_cls(channel, fused_channels, 1, 1) for channel in channels)
            self.fuse = nn.Sequential(conv_cls(fused_channels * len(channels), 128, 3, 1), MedicalSimAM(), nn.Conv2d(128, 3, 1, 1, bias=True))
            self.classifier = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(128, 1))
        def forward(self, feats):
            target_h = max(int(feat.shape[2]) for feat in feats)
            target_w = max(int(feat.shape[3]) for feat in feats)
            fused_inputs = []
            for proj, feat in zip(self.projections, feats):
                p = proj(feat)
                if p.shape[2] != target_h or p.shape[3] != target_w:
                    p = F.interpolate(p, size=(target_h, target_w), mode='bilinear', align_corners=False)
                fused_inputs.append(p)
            pseudo_rgb = self.fuse(torch.cat(fused_inputs, dim=1))
            return self.classifier(F.adaptive_avg_pool2d(pseudo_rgb, (1,1)).flatten(1))

    class MedicalMultiTaskDetect(MedicalDetect):
        def __init__(self, nc=80, reg_max=16, end2end=False, ch=()):
            super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
            aux_input_dim = max(sum(int(channel) for channel in ch), int(ch[-1]) if ch else 128)
            aux_hidden = max(min(aux_input_dim // 2, 512), 128)
            self.aux_pool = nn.AdaptiveAvgPool2d(1)
            self.aux_classifier = nn.Sequential(nn.Linear(aux_input_dim, aux_hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(aux_hidden, 1))
            self.last_aux_logits = None
        def forward_head(self, x, box_head=None, cls_head=None):
            if box_head is None or cls_head is None:
                self.last_aux_logits = None
                return {}
            b = x[0].shape[0]
            box_feats, cls_feats = self._refine_features(x)
            pooled = [self.aux_pool(cf).flatten(1) for cf in cls_feats]
            self.last_aux_logits = self.aux_classifier(torch.cat(pooled, dim=1)).view(b, 1)
            boxes = torch.cat([box_head[i](box_feats[i]).view(b, 4*self.reg_max, -1) for i in range(self.nl)], dim=-1)
            scores = torch.cat([cls_head[i](cls_feats[i]).view(b, self.nc, -1) for i in range(self.nl)], dim=-1)
            return {'boxes': boxes, 'scores': scores, 'feats': cls_feats, 'aux_logits': self.last_aux_logits}

    def _env_float(name, default):
        raw = os.environ.get(name)
        return float(raw) if raw and str(raw).strip() else default

    class MedicalBboxLoss(loss_module.BboxLoss):
        def __init__(self, reg_max=16):
            super().__init__(reg_max)
            self.top_weight = _env_float('BIYESHEJI_CIOU_TOP_WEIGHT', 1.0)
            self.bottom_weight = _env_float('BIYESHEJI_CIOU_BOTTOM_WEIGHT', 1.0)
            self.left_weight = _env_float('BIYESHEJI_CIOU_LEFT_WEIGHT', 1.0)
            self.right_weight = _env_float('BIYESHEJI_CIOU_RIGHT_WEIGHT', 1.0)
            self.dice_gain = _env_float('BIYESHEJI_DICE_LOSS_GAIN', 0.0)
        def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz=None, stride=None):
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            if weight.numel() == 0:
                z = pred_dist.sum() * 0.0
                return z, z
            fg_t = target_bboxes[fg_mask]
            if imgsz is not None:
                scale = torch.as_tensor(imgsz, device=target_bboxes.device, dtype=target_bboxes.dtype).flatten()
                img_h = float(scale[0].item()) if scale.numel()>0 else 1.0
                img_w = float(scale[1].item()) if scale.numel()>1 else img_h
            else:
                img_w = float(fg_t[:, 2].amax().detach().item()) if fg_t.numel()>0 else 1.0
                img_h = float(fg_t[:, 3].amax().detach().item()) if fg_t.numel()>0 else 1.0
            img_w = max(img_w, 1.0)
            img_h = max(img_h, 1.0)
            cx = (((fg_t[:,0]+fg_t[:,2])*0.5)/img_w).clamp(0.0,1.0)
            cy = (((fg_t[:,1]+fg_t[:,3])*0.5)/img_h).clamp(0.0,1.0)
            horizontal_w = (1.0-cx)*self.left_weight + cx*self.right_weight
            vertical_w = (1.0-cy)*self.top_weight + cy*self.bottom_weight
            direction_w = ((horizontal_w + vertical_w)*0.5).unsqueeze(-1)
            safe_sum = torch.as_tensor(target_scores_sum, device=pred_dist.device, dtype=pred_dist.dtype).clamp_min(1e-6)
            iou = loss_module.bbox_iou(pred_bboxes[fg_mask], fg_t, xywh=False, CIoU=True)
            iou = torch.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)
            loss_iou = ((1.0 - iou)*weight*direction_w).sum()/safe_sum
            if self.dice_gain>0:
                pred_f = pred_bboxes[fg_mask]
                x1i = torch.maximum(pred_f[:,0], fg_t[:,0])
                y1i = torch.maximum(pred_f[:,1], fg_t[:,1])
                x2i = torch.minimum(pred_f[:,2], fg_t[:,2])
                y2i = torch.minimum(pred_f[:,3], fg_t[:,3])
                wi = (x2i - x1i).clamp_min(0.0)
                hi = (y2i - y1i).clamp_min(0.0)
                inter = wi * hi
                pred_a = ((pred_f[:,2]-pred_f[:,0]).clamp_min(0.0)) * ((pred_f[:,3]-pred_f[:,1]).clamp_min(0.0))
                target_a = ((fg_t[:,2]-fg_t[:,0]).clamp_min(0.0)) * ((fg_t[:,3]-fg_t[:,1]).clamp_min(0.0))
                dice = (2.0*inter +1e-6)/(pred_a + target_a +1e-6)
                dice = torch.nan_to_num(dice, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(-1)
                loss_dice = ((1.0 - dice)*weight*direction_w).sum()/safe_sum
                loss_iou = loss_iou + loss_dice * self.dice_gain
            if self.dfl_loss:
                target_l = loss_module.bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max -1)
                loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_l[fg_mask]) * weight
                loss_dfl = torch.nan_to_num(loss_dfl, nan=0.0, posinf=0.0, neginf=0.0)
                loss_dfl = loss_dfl.sum() / safe_sum
            else:
                loss_dfl = pred_dist.sum() *0.0
            return loss_iou, loss_dfl

    class MedicalMultiTaskDetectionLoss(loss_module.v8DetectionLoss):
        def __init__(self, model, tal_topk=10):
            super().__init__(model, tal_topk=tal_topk)
            self._head = model.model[-1]
            self.aux_gain = _env_float('BIYESHEJI_MULTITASK_CLS_GAIN', 0.35)
        def forward(self, preds, batch):
            feats = preds[1] if isinstance(preds, (list, tuple)) else None
            aux_logits = None
            if feats is not None and isinstance(feats, dict) and 'aux_logits' in feats:
                aux_logits = feats['aux_logits']
            loss_box, loss_cls, loss_dfl = super().forward(preds, batch)
            if aux_logits is not None and 'cls' in batch:
                cls_labels = batch['cls'].view(-1)
                b_size = int(len(cls_labels) // len(batch['img']) if batch.get('img', None) is not None else 1)
                binary_target = torch.zeros(b_size, dtype=torch.float32, device=aux_logits.device)
                if 'batch_idx' in batch:
                    unique_indices = batch['batch_idx'].unique()
                    if unique_indices.numel()>0:
                        pos_mask = cls_labels >=0
                        if pos_mask.any():
                            pos_indices = batch['batch_idx'][pos_mask].unique()
                            if pos_indices.numel()>0:
                                binary_target[pos_indices.long()] =1.0
                loss_aux = F.binary_cross_entropy_with_logits(aux_logits.view_as(binary_target), binary_target)
                loss_cls = loss_cls + loss_aux * self.aux_gain
            return loss_box, loss_cls, loss_dfl

    for cls in (MedicalSimAM, MedicalCBAM, MedicalDeformConv, MedicalDCNBottleneck, MedicalC3k2DCN,
                MedicalMambaBlock, MedicalLiteTransformer, MedicalDetect,
                MedicalEfficientNetAuxClassifier, MedicalMultiTaskDetect):
        cls.__module__ = 'ultralytics.nn.tasks'
        cls.__qualname__ = cls.__name__
        globals()[cls.__name__] = cls

    for loss_cls in (MedicalBboxLoss, MedicalMultiTaskDetectionLoss):
        loss_cls.__module__ = 'ultralytics.utils.loss'
        loss_cls.__qualname__ = loss_cls.__name__
        globals()[loss_cls.__name__] = loss_cls
        setattr(loss_module, loss_cls.__name__, loss_cls)

    head_module.MedicalDetect = MedicalDetect
    head_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect
    head_module.MedicalEfficientNetAuxClassifier = MedicalEfficientNetAuxClassifier
    modules_module.MedicalSimAM = MedicalSimAM
    modules_module.MedicalCBAM = MedicalCBAM
    modules_module.MedicalDeformConv = MedicalDeformConv
    modules_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    modules_module.MedicalC3k2DCN = MedicalC3k2DCN
    modules_module.MedicalMambaBlock = MedicalMambaBlock
    modules_module.MedicalLiteTransformer = MedicalLiteTransformer
    tasks_module.MedicalSimAM = MedicalSimAM
    tasks_module.MedicalCBAM = MedicalCBAM
    tasks_module.MedicalDeformConv = MedicalDeformConv
    tasks_module.MedicalDCNBottleneck = MedicalDCNBottleneck
    tasks_module.MedicalC3k2DCN = MedicalC3k2DCN
    tasks_module.MedicalMambaBlock = MedicalMambaBlock
    tasks_module.MedicalLiteTransformer = MedicalLiteTransformer
    tasks_module.MedicalDetect = MedicalDetect
    tasks_module.MedicalEfficientNetAuxClassifier = MedicalEfficientNetAuxClassifier
    tasks_module.MedicalMultiTaskDetect = MedicalMultiTaskDetect
    tasks_module._biyesheji_custom_modules_registered = True
    if enable_custom_arch:
        selected = MedicalMultiTaskDetect if os.environ.get('BIYESHEJI_MULTITASK_CLS','').lower() in ('1','true','yes') else MedicalDetect
        head_module.Detect = selected
        block_module.C3k2 = MedicalC3k2DCN
        modules_module.C3k2 = MedicalC3k2DCN
        tasks_module.Detect = selected
        tasks_module.C3k2 = MedicalC3k2DCN
        tasks_module._biyesheji_custom_modules_arch_patch = True


@st.cache_resource(show_spinner=False)
def _load_yolo_model_cached():
    import torch
    try:
        _ultralytics_src = os.environ.get("ULTRALYTICS_SRC", str(_PROJECT_ROOT / "ultralytics"))
        if _ultralytics_src not in sys.path:
            sys.path.insert(0, _ultralytics_src)
        _patch_ultralytics_custom_modules(enable_custom_arch=False)
        model_path = Path(_YOLO_MODEL_PATH)
        if not model_path.exists():
            candidates = sorted(_PROJECT_ROOT.glob("runs/detect/*/weights/best.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
            if candidates:
                model_path = candidates[0]
            else:
                candidates = sorted(_PROJECT_ROOT.glob("runs/detect/*/weights/epoch*.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
                if candidates:
                    model_path = candidates[0]
                else:
                    return None, f"模型文件不存在: {model_path}，请设置 YOLO_MODEL_PATH 环境变量"
        from ultralytics import YOLO
        model = YOLO(str(model_path))
        if torch.cuda.is_available():
            ngpu = torch.cuda.device_count()
            gpu_id = _GPU_YOLO if _GPU_YOLO < ngpu else 0
            device = f"cuda:{gpu_id}"
            print(f"[Model] 指定GPU{_GPU_YOLO}, 可用{ngpu}个, 实际使用: {device}", flush=True)
        else:
            device = "cpu"
            print(f"[Model] CUDA不可用，使用CPU", flush=True)
        model.to(device)
        # ===== GPU Warmup: 强制完成CUDA内核编译，避免首次推理延迟 =====
        if device != "cpu":
            try:
                _warmup_t0 = _time_module.time()
                _dummy = torch.zeros(1, 3, 448, 448, device=device)
                _ = model(_dummy, verbose=False, device=device)
                del _dummy
                torch.cuda.empty_cache()
                _warmup_vram = torch.cuda.memory_allocated(gpu_id) / 1e9
                print(f"[Model] CUDA warmup完成: {_time_module.time()-_warmup_t0:.2f}s, VRAM={_warmup_vram:.2f}GB", flush=True)
            except Exception as warmup_exc:
                print(f"[Model] CUDA warmup失败(将回退CPU推理): {warmup_exc}", flush=True)
        return model, None
    except Exception as e:
        import traceback
        return None, f"模型加载失败: {e}\n{traceback.format_exc()}"


def _get_model():
    if "yolo_model" not in st.session_state:
        with st.spinner("正在加载检测模型..."):
            m, s = _load_yolo_model_cached()
            st.session_state.yolo_model = m
            st.session_state.yolo_status = s
    return st.session_state.yolo_model, st.session_state.yolo_status


def _check_gpu_vram(device_str: str, max_mb: int) -> bool:
    try:
        import torch
        if not torch.cuda.is_available():
            return True
        idx = 0
        if device_str.startswith("cuda:"):
            try:
                idx = int(device_str.split(":")[1])
            except Exception:
                pass
        total = torch.cuda.get_device_properties(idx).total_mem // (1024 * 1024)
        allocated = torch.cuda.memory_allocated(idx) // (1024 * 1024)
        return allocated <= max_mb
    except Exception:
        return True


def convert_to_8bit_rgb(image: Image.Image) -> Image.Image:
    img_np = np.array(image)
    if img_np.dtype == np.uint16:
        img_np = (img_np / 256).astype(np.uint8)
    elif img_np.dtype in (np.int16, np.int32, np.int64, np.float16, np.float32, np.float64):
        img_np = np.clip(img_np, 0, 65535).astype(np.float32)
        img_np = (img_np / 256).astype(np.uint8)
    if len(img_np.shape) == 2:
        return Image.fromarray(img_np, 'L').convert('RGB')
    elif len(img_np.shape) == 3:
        if img_np.shape[2] == 4:
            return Image.fromarray(img_np).convert('RGB')
        elif img_np.shape[2] == 1:
            img_np = img_np.squeeze(2)
            return Image.fromarray(img_np, 'L').convert('RGB')
        elif img_np.shape[2] == 3:
            return Image.fromarray(img_np)
    return image.convert('RGB')


def enrich_detection_descriptions(detections, image_size):
    try:
        from scripts.report.yolo_medgemma_zh_report_pipeline import enrich_detection_records
        width, height = image_size
        return enrich_detection_records(detections, width, height)
    except Exception:
        return detections


def _get_gpu_info():
    """获取GPU信息用于显示"""
    try:
        import torch
        if torch.cuda.is_available():
            nc = torch.cuda.device_count()
            gpus = []
            for i in range(nc):
                name = torch.cuda.get_device_name(i)
                total = torch.cuda.get_device_properties(i).total_mem // (1024**3)
                gpus.append(f"{name} ({total}GB)")
            return {"available": True, "count": nc, "names": gpus, "device": _YOLO_DEVICE}
    except Exception:
        pass
    return {"available": False, "count": 0, "names": [], "device": "cpu"}


def _lung_segmentation_mask(img_bgr, min_body_area_ratio=0.10):
    """肺部区域分割：使用Otsu阈值+形态学操作提取身体区域，屏蔽黑色背景
    
    Args:
        img_bgr: BGR格式的胸部X线图像 (numpy array)
        min_body_area_ratio: 身体区域占图像的最小面积比，低于此值返回全1 mask
    
    Returns:
        mask: 二值掩膜 (0=背景/体外, 255=身体/肺区域)
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    _, binary_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, binary_fixed = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    otsu_ratio = np.sum(binary_otsu > 0) / (h * w)
    fixed_ratio = np.sum(binary_fixed > 0) / (h * w)
    if otsu_ratio > 0.02 and otsu_ratio < 0.95:
        binary = binary_otsu
    elif fixed_ratio > 0.02 and fixed_ratio < 0.95:
        binary = binary_fixed
    else:
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large, iterations=3)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_small, iterations=2)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.ones((h, w), dtype=np.uint8) * 255
    contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
    mask = np.zeros((h, w), dtype=np.uint8)
    total_area = 0
    for cnt in contours_sorted:
        ca = cv2.contourArea(cnt)
        if ca < (h * w) * 0.005:
            break
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        total_area += ca
    area_ratio = total_area / (h * w)
    if area_ratio < min_body_area_ratio:
        return np.ones((h, w), dtype=np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel_small, iterations=1)
    return mask


def _filter_detections_outside_body(detections, body_mask, min_overlap_ratio=0.5):
    """后处理：过滤掉身体区域外的假阳性检测框（严格模式）
    
    Args:
        detections: draw_detections_on_image返回的检测列表
        body_mask: 身体区域掩膜
        min_overlap_ratio: 检测框与身体区域的最小重叠比（默认0.5，即至少50%面积在身体内）
    
    Returns:
        filtered: 过滤后的检测列表
        removed_count: 被过滤的检测数
    """
    if body_mask is None or len(detections) == 0:
        return detections, 0
    h, w = body_mask.shape
    filtered = []
    removed = 0
    edge_margin = max(h, w) * 0.03
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        x1_c = max(0, int(x1))
        y1_c = max(0, int(y1))
        x2_c = min(w, int(x2))
        y2_c = min(h, int(y2))
        if x2_c <= x1_c or y2_c <= y1_c:
            removed += 1
            continue
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        if 0 <= int(cy) < h and 0 <= int(cx) < w:
            center_val = body_mask[int(cy), int(cx)]
            if center_val == 0:
                removed += 1
                continue
        box_area = (x2_c - x1_c) * (y2_c - y1_c)
        if box_area <= 0:
            removed += 1
            continue
        overlap = np.sum(body_mask[y1_c:y2_c, x1_c:x2_c] > 0)
        overlap_ratio = overlap / box_area
        near_edge = (x1 < edge_margin or y1 < edge_margin or (w - x2) < edge_margin or (h - y2) < edge_margin)
        effective_threshold = min_overlap_ratio * (1.5 if near_edge else 1.0)
        if overlap_ratio < effective_threshold:
            removed += 1
            continue
        det_width = x2 - x1
        det_height = y2 - y1
        if det_width > w * 0.8 and overlap_ratio < 0.7:
            removed += 1
            continue
        filtered.append(det)
    return filtered, removed


def draw_detections_on_image(image, results, conf_threshold=0.25):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        font_small = ImageFont.load_default()
    color_map = {
        "Aortic enlargement": "#ff4444", "Atelectasis": "#ff8800", "Calcification": "#ffff00",
        "Cardiomegaly": "#ff00ff", "Consolidation": "#ff9966", "ILD": "#00ff88",
        "Infiltration": "#88ff00", "Lung Opacity": "#ff6600", "Nodule/Mass": "#ffcc00",
        "Other lesion": "#888888", "Pleural effusion": "#00ffff", "Pleural thickening": "#0088ff",
        "Pneumothorax": "#ff0000", "Pulmonary fibrosis": "#cc44ff",
        "default": "#00ff00"
    }
    detections = []
    if results and len(results) > 0:
        result = results[0]
        if hasattr(result, 'boxes') and result.boxes is not None:
            boxes = result.boxes
            for i, box in enumerate(boxes):
                conf = float(box.conf[0]) if hasattr(box, 'conf') else 0
                if conf < conf_threshold:
                    continue
                cls_id = int(box.cls[0]) if hasattr(box, 'cls') else 0
                class_name = DISEASE_CLASSES[cls_id] if cls_id < len(DISEASE_CLASSES) else "Unknown"
                class_cn = DISEASE_CN.get(class_name, class_name)
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box, 'xyxy') else box.xyxy[0]
                x1, y1, x2, y2 = map(int, xyxy)
                color = color_map.get(class_name, color_map["default"])
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                label = f"{class_cn} {conf:.2f}"
                text_bbox = draw.textbbox((x1, y1 - 20), label, font=font)
                draw.rectangle(text_bbox, fill=color)
                draw.text((x1 + 5, y1 - 18), label, fill="white", font=font)
                draw.ellipse([x1, y1, x1 + 25, y1 + 25], fill=color)
                draw.text((x1 + 8, y1 + 3), str(i+1), fill="white", font=font_small)
                detections.append({
                    "id": i+1, "class": class_name, "class_cn": class_cn,
                    "confidence": conf, "bbox": [x1, y1, x2, y2],
                    "area": (x2-x1)*(y2-y1)
                })
    detections = enrich_detection_descriptions(detections, image.size)
    return image, detections


def generate_medical_report(detections, patient_info, image_shape, original_image=None):
    if _USE_VLM_PIPELINE and original_image is not None:
        return _generate_llm_report_with_vlm(detections, patient_info, image_shape, original_image)[0]
    return _generate_llm_report(detections, patient_info, image_shape)[0]


_REPORT_JOB_STATE = {}
_REPORT_JOB_LOCK = _threading_module.Lock()


def _start_report_generation_job(job_key, record_id, user_id, detections, patient_info, image_shape, original_image=None):
    if not job_key:
        return
    detections = list(detections or [])
    patient_info = dict(patient_info or {})
    with _REPORT_JOB_LOCK:
        current = _REPORT_JOB_STATE.get(job_key)
        if current and current.get("status") in ("pending", "done"):
            return
        _REPORT_JOB_STATE[job_key] = {
            "status": "pending",
            "report": None,
            "error": None,
            "started_at": _time_module.time(),
            "record_id": record_id,
        }

    def _worker():
        t0 = _time_module.time()
        try:
            print(f"[ReportAsync] 后台报告开始: key={job_key}, record_id={record_id}", flush=True)
            report = generate_medical_report(detections, patient_info, image_shape, original_image)
            if record_id and int(record_id) > 0 and user_id:
                try:
                    db = _get_db_ops()
                    db["update_analysis_report"](int(record_id), int(user_id), report)
                except Exception as exc:
                    print(f"[ReportAsync] DB报告回写失败: {exc}", flush=True)
            with _REPORT_JOB_LOCK:
                _REPORT_JOB_STATE[job_key] = {
                    "status": "done",
                    "report": report,
                    "error": None,
                    "started_at": _REPORT_JOB_STATE.get(job_key, {}).get("started_at", t0),
                    "finished_at": _time_module.time(),
                    "record_id": record_id,
                }
            print(f"[ReportAsync] 后台报告完成: key={job_key}, 耗时={_time_module.time()-t0:.1f}s", flush=True)
        except Exception as exc:
            with _REPORT_JOB_LOCK:
                _REPORT_JOB_STATE[job_key] = {
                    "status": "error",
                    "report": None,
                    "error": str(exc),
                    "started_at": _REPORT_JOB_STATE.get(job_key, {}).get("started_at", t0),
                    "finished_at": _time_module.time(),
                    "record_id": record_id,
                }
            print(f"[ReportAsync] 后台报告失败: key={job_key}, error={exc}", flush=True)

    thread = _threading_module.Thread(target=_worker, name=f"report-job-{job_key}", daemon=True)
    thread.start()


def _get_report_job_state(job_key):
    if not job_key:
        return None
    with _REPORT_JOB_LOCK:
        state = _REPORT_JOB_STATE.get(job_key)
        return dict(state) if state else None


def display_medical_report(detections, patient_info, image_shape, medical_report=None):
    if detections:
        _show_detection_summary_table(detections)
        st.divider()
    if medical_report:
        st.markdown(medical_report)
        st.divider()
        st.warning("**免责声明**：本报告由AI辅助诊断系统自动生成，仅供临床医生参考，不能替代专业医生的最终诊断。所有临床决策应由具备执业资格的医师根据完整临床资料综合判断。如有不适，请及时就医。")


def _show_detection_summary_table(detections):
    rows = []
    for idx, d in enumerate(detections):
        class_name = d.get('class_cn', d.get('class', d.get('class_name_cn', 'Unknown')))
        conf = d.get('confidence', 0.0)
        bbox = d.get('bbox', [0, 0, 0, 0])
        rows.append({"序号":d.get('id',idx+1),"病变类型":class_name,"置信度":f"{conf*100:.1f}%","位置":f"({bbox[0]},{bbox[1]})-({bbox[2]},{bbox[3]})"})
    st.dataframe(rows, use_container_width=True, hide_index=True)





def generate_report_filename(patient_info):
    name = patient_info.get('name', '未命名')
    name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_'))
    name = name.strip() or "未命名"
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    return f"{name}_X线AI辅助分析报告_{timestamp}"


def markdown_to_text(markdown_text):
    text = markdown_text
    text = text.replace('##', '').replace('#', '')
    text = text.replace('**', '').replace('*', '')
    text = text.replace('---', '\n')
    return text


def _strip_text_for_pdf(text):
    """保留文本结构和格式标签，仅移除会损坏PDF的emoji"""
    import re
    emoji_ranges = [
        r'[\U0001F300-\U0001F9FF]', r'[\U0001FA00-\U0001FA6F]', r'[\U0001FA70-\U0001FAFF]',
        r'[\U00002600-\U000027BF]', r'[\U0001F600-\U0001F64F]', r'[\U0001F680-\U0001F6FF]',
        r'[\U0001F900-\U0001F9FF]', r'[\u2702-\u27B0]', r'[\U0001F100-\U0001F1FF]',
        r'[\U0001F200-\U0001F2FF]', r'[\U0001F400-\U0001F53F]', r'[\U0001F700-\U0001F77F]',
        r'[\U0001F780-\U0001F7FF]',
    ]
    for pat in emoji_ranges:
        text = re.sub(pat, '', text)
    text = re.sub(r'\ufe0f', '', text)
    text = re.sub(r'\ufe0e', '', text)
    text = re.sub(r'\u200d', '', text)
    return text


def _md_to_pdf_story(report_text, chinese_font, styles, comparison_image_bytes=None):
    """将Markdown文本解析为reportlab story列表，保留表格和完整格式"""
    import re
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, HRFlowable, Image
    from reportlab.lib import colors
    from reportlab.lib.units import inch, mm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER

    title_style = ParagraphStyle('MdTitle', fontName=chinese_font, fontSize=18, leading=24,
                                  spaceAfter=12, spaceBefore=6)
    h1_style = ParagraphStyle('MdH1', fontName=chinese_font, fontSize=16, leading=22,
                               textColor=colors.HexColor('#1a1a2e'), spaceAfter=8, spaceBefore=12)
    h2_style = ParagraphStyle('MdH2', fontName=chinese_font, fontSize=14, leading=19,
                               textColor=colors.HexColor('#16213e'), spaceAfter=6, spaceBefore=10)
    h3_style = ParagraphStyle('MdH3', fontName=chinese_font, fontSize=12, leading=16,
                               textColor=colors.HexColor('#0f3460'), spaceAfter=4, spaceBefore=8)
    h4_style = ParagraphStyle('MdH4', fontName=chinese_font, fontSize=11, leading=15,
                               textColor=colors.HexColor('#333333'), spaceAfter=3, spaceBefore=6)
    body_style = ParagraphStyle('MdBody', fontName=chinese_font, fontSize=10, leading=14,
                                 spaceAfter=4, spaceBefore=2)
    bold_body_style = ParagraphStyle('MdBoldBody', fontName=chinese_font, fontSize=10, leading=14,
                                      spaceAfter=4, spaceBefore=2)
    list_style = ParagraphStyle('MdList', fontName=chinese_font, fontSize=10, leading=14,
                                 leftIndent=20, spaceAfter=2, spaceBefore=1)
    num_list_style = ParagraphStyle('MdNumList', fontName=chinese_font, fontSize=10, leading=14,
                                     leftIndent=20, spaceAfter=2, spaceBefore=1)
    table_cell_style = ParagraphStyle('MdTableCell', fontName=chinese_font, fontSize=9, leading=12,
                                       alignment=TA_LEFT)
    table_header_style = ParagraphStyle('MdTableHeader', fontName=chinese_font, fontSize=9, leading=12,
                                         alignment=TA_CENTER)

    story = []
    text = _strip_text_for_pdf(report_text)
    lines = text.split('\n')

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.match(r'^[-*_]{3,}$', stripped):
            story.append(Spacer(1, 6))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cccccc')))
            story.append(Spacer(1, 6))
            i += 1
            continue

        # Table detection: line starts with | and has at least one more |
        if stripped.startswith('|') and stripped.count('|') >= 2 and not re.match(r'^\|[\s\-:]+\|', stripped):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith('|') and lines[i].strip().count('|') >= 2:
                table_lines.append(lines[i].strip())
                i += 1
            # Filter out separator lines like |---|:---|
            data_rows = [tl for tl in table_lines if not re.match(r'^\|[\s\-:]+\|', tl)]
            if len(data_rows) >= 2:
                all_rows = []
                for tl in data_rows:
                    cells = [c.strip() for c in tl.split('|')[1:-1]]
                    all_rows.append(cells)
                if all_rows:
                    ncols = max(len(r) for r in all_rows)
                    normalized = []
                    for r in all_rows:
                        while len(r) < ncols:
                            r.append('')
                        normalized.append([Paragraph(c, table_cell_style) for c in r])
                    header_row = normalized[0]
                    body_rows = normalized[1:]
                    header_paras = [Paragraph(c.getPlainText() if hasattr(c, 'getPlainText') else str(c),
                                              table_header_style) for c in header_row]
                    tbl = Table([header_paras] + body_rows, colWidths=None)
                    tbl_style = TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.white),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
                        ('FONTNAME', (0, 0), (-1, -1), chinese_font),
                        ('FONTSIZE', (0, 0), (-1, -1), 9),
                        ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
                        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#d5dbdb')),
                        ('LINEBELOW', (0, 0), (-1, 0), 1, colors.HexColor('#999999')),
                        ('TOPPADDING', (0, 0), (-1, -1), 4),
                        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                        ('LEFTPADDING', (0, 0), (-1, -1), 6),
                        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                    ])
                    tbl.setStyle(tbl_style)
                    story.append(Spacer(1, 4))
                    story.append(tbl)
                    story.append(Spacer(1, 6))
            continue

        # Heading detection
        h_match = re.match(r'^(#{1,6})\s+(.+)$', stripped)
        if h_match:
            level = len(h_match.group(1))
            content = h_match.group(2)
            content = _escape_pdf_xml(content)
            if level == 1:
                story.append(Paragraph(content, title_style))
            elif level == 2:
                story.append(Paragraph(content, h1_style))
            elif level == 3:
                story.append(Paragraph(content, h2_style))
            else:
                story.append(Paragraph(content, h3_style))

            if '影像学发现' in content and level == 3 and comparison_image_bytes is not None:
                try:
                    from io import BytesIO as Bio
                    img_stream = Bio(comparison_image_bytes)
                    img = Image(img_stream, width=5.5*inch, height=2.8*inch)
                    img.hAlign = 'CENTER'
                    story.append(Spacer(1, 6))
                    story.append(img)
                    story.append(Spacer(1, 4))
                except Exception:
                    pass

            i += 1
            continue

        # Numbered list: 1. 2. 3.
        num_match = re.match(r'^(\d+)\.\s+(.+)$', stripped)
        if num_match:
            content = _escape_pdf_xml(num_match.group(2))
            content = _render_bold_pdf(content)
            story.append(Paragraph(f"{num_match.group(1)}. {content}", num_list_style))
            i += 1
            continue

        # Bullet list: - * +
        bullet_match = re.match(r'^[-*+]\s+(.+)$', stripped)
        if bullet_match:
            content = _escape_pdf_xml(bullet_match.group(1))
            content = _render_bold_pdf(content)
            story.append(Paragraph(f"\u2022 {content}", list_style))
            i += 1
            continue

        # Regular paragraph
        content = _escape_pdf_xml(stripped)
        content = _render_bold_pdf(content)
        story.append(Paragraph(content, body_style))
        i += 1

    return story


def _escape_pdf_xml(text):
    """转义XML特殊字符用于reportlab"""
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;')
    text = text.replace('>', '&gt;')
    return text


def _render_bold_pdf(text):
    """将**text**转换为reportlab <b>标签"""
    import re
    return re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)


def report_to_pdf(report_text, patient_info, comparison_image_bytes=None):
    """生成保留完整Markdown内容（含表格）的PDF报告"""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus.tableofcontents import TableOfContents
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer, pagesize=A4,
            leftMargin=0.6*inch, rightMargin=0.6*inch,
            topMargin=0.5*inch, bottomMargin=0.5*inch,
        )
        font_paths = ["C:\\Windows\\Fonts\\msyh.ttc","C:\\Windows\\Fonts\\simsun.ttc","C:\\Windows\\Fonts\\simhei.ttf"]
        chinese_font = None
        for fp in font_paths:
            if os.path.exists(fp):
                try:
                    pdfmetrics.registerFont(TTFont('ChineseFont', fp))
                    chinese_font = 'ChineseFont'
                    break
                except Exception:
                    continue
        if chinese_font is None:
            chinese_font = 'Helvetica'

        story = _md_to_pdf_story(report_text, chinese_font, None, comparison_image_bytes=comparison_image_bytes)

        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    except ImportError:
        return None
    except Exception:
        import traceback
        traceback.print_exc()
        return None


def marked_image_to_bytes(marked_image):
    buffer = io.BytesIO()
    if isinstance(marked_image, Image.Image):
        marked_image.save(buffer, format='JPEG', quality=95)
    else:
        if len(marked_image.shape) == 2:
            img_pil = Image.fromarray(marked_image, 'L')
        else:
            img_pil = Image.fromarray(marked_image)
        img_pil.save(buffer, format='JPEG', quality=95)
    buffer.seek(0)
    return buffer.getvalue()


_MODEL_PRELOAD_STATE = {
    "started": False,
    "done": False,
    "thread": None,
    "model": None,
    "status": "模型未加载",
}
_MODEL_PRELOAD_LOCK = _threading_module.Lock()
_SERVICE_WARMUP_STATE = {
    "started": False,
    "done": False,
    "status": {},
}
_SERVICE_WARMUP_LOCK = _threading_module.Lock()


def _preload_yolo_model_background():
    with _MODEL_PRELOAD_LOCK:
        if _MODEL_PRELOAD_STATE["started"]:
            return
        _MODEL_PRELOAD_STATE["started"] = True
        _MODEL_PRELOAD_STATE["done"] = False

    def _worker():
        model, status = _load_yolo_model_cached()
        with _MODEL_PRELOAD_LOCK:
            _MODEL_PRELOAD_STATE["model"] = model
            _MODEL_PRELOAD_STATE["status"] = status
            _MODEL_PRELOAD_STATE["done"] = True
        print("[Model] 后台预加载完成" if model is not None else f"[Model] 后台预加载失败: {status}", flush=True)

    thread = _threading_module.Thread(target=_worker, name="yolo-preload", daemon=True)
    with _MODEL_PRELOAD_LOCK:
        _MODEL_PRELOAD_STATE["thread"] = thread
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx
        add_script_run_ctx(thread)
    except Exception:
        pass
    thread.start()


def _preload_services_background():
    with _SERVICE_WARMUP_LOCK:
        if _SERVICE_WARMUP_STATE["started"]:
            return
        _SERVICE_WARMUP_STATE["started"] = True

    def _worker():
        status = {"db": False, "lm_studio": False, "kb_ready": bool(_KB_PATHS)}
        try:
            _get_db_ops()
            status["db"] = True
        except Exception as exc:
            status["db_error"] = str(exc)
        try:
            status["lm_studio"] = _check_lm_studio()
        except Exception as exc:
            status["lm_studio_error"] = str(exc)
        with _SERVICE_WARMUP_LOCK:
            _SERVICE_WARMUP_STATE["status"] = status
            _SERVICE_WARMUP_STATE["done"] = True
        print(f"[Service] 后台服务预热完成: {status}", flush=True)

    thread = _threading_module.Thread(target=_worker, name="service-warmup", daemon=True)
    thread.start()


def _sync_preloaded_yolo_to_session():
    if st.session_state.get("yolo_model") is not None:
        return
    with _MODEL_PRELOAD_LOCK:
        if _MODEL_PRELOAD_STATE.get("model") is not None:
            st.session_state.yolo_model = _MODEL_PRELOAD_STATE["model"]
            st.session_state.yolo_status = _MODEL_PRELOAD_STATE["status"]


def _ensure_yolo_model_for_analysis():
    _sync_preloaded_yolo_to_session()
    model = st.session_state.get("yolo_model")
    if model is not None:
        return model
    
    model, status = _load_yolo_model_cached()
    st.session_state.yolo_model = model
    st.session_state.yolo_status = status
    if model is None:
        st.error(status or "检测模型加载失败")
    return model


def _image_to_rgb_array(image_obj):
    if image_obj is None:
        return None
    if isinstance(image_obj, Image.Image):
        arr = np.array(image_obj.convert("RGB"))
    else:
        arr = np.asarray(image_obj)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
    return arr.astype(np.uint8, copy=False)


def _make_comparison_image_bytes(original_image, marked_image):
    orig_rgb = _image_to_rgb_array(original_image)
    marked_rgb = _image_to_rgb_array(marked_image)
    if orig_rgb is None or marked_rgb is None:
        return None
    if original_image is not None and not isinstance(original_image, Image.Image):
        # Runtime detection stores original images in BGR OpenCV format.
        orig_rgb = cv2.cvtColor(np.asarray(original_image), cv2.COLOR_BGR2RGB)
    h = max(orig_rgb.shape[0], marked_rgb.shape[0])
    w = orig_rgb.shape[1] + marked_rgb.shape[1]
    comp = np.zeros((h, w, 3), dtype=np.uint8)
    comp[:orig_rgb.shape[0], :orig_rgb.shape[1]] = orig_rgb
    comp[:marked_rgb.shape[0], orig_rgb.shape[1]:orig_rgb.shape[1] + marked_rgb.shape[1]] = marked_rgb
    return marked_image_to_bytes(Image.fromarray(comp))


def _image_bytes_for_db(image_obj):
    try:
        return marked_image_to_bytes(image_obj)
    except Exception as exc:
        print(f"[History] 图片转码入库失败: {exc}", flush=True)
        return None


def _uploaded_file_to_session_item(uploaded_file):
    try:
        name = getattr(uploaded_file, "name", "uploaded_image.jpg")
        file_type = getattr(uploaded_file, "type", "image/jpeg")
        if hasattr(uploaded_file, "getvalue"):
            data = uploaded_file.getvalue()
        else:
            pos = uploaded_file.tell() if hasattr(uploaded_file, "tell") else None
            data = uploaded_file.read()
            if pos is not None and hasattr(uploaded_file, "seek"):
                uploaded_file.seek(pos)
        if not data:
            return None
        return {"name": name, "type": file_type, "size": len(data), "data": bytes(data)}
    except Exception as exc:
        print(f"[Upload] 缓存上传文件失败: {exc}", flush=True)
        return None


def _cache_uploaded_files_to_session(uploaded_files):
    items = []
    for uploaded_file in list(uploaded_files or []):
        item = _uploaded_file_to_session_item(uploaded_file)
        if item:
            items.append(item)
    if items:
        st.session_state.saved_uploaded_files = items
        print(f"[Upload] 缓存{len(items)}文件二进制到session", flush=True)
    return _restore_uploaded_files_from_session(items)


def _restore_uploaded_files_from_session(items=None):
    restored = []
    for item in list(items if items is not None else st.session_state.get("saved_uploaded_files", [])):
        try:
            if isinstance(item, dict) and item.get("data"):
                bio = io.BytesIO(item["data"])
                bio.name = item.get("name", "uploaded_image.jpg")
                bio.type = item.get("type", "image/jpeg")
                bio.size = item.get("size", len(item["data"]))
                restored.append(bio)
            elif hasattr(item, "read"):
                restored.append(item)
        except Exception as exc:
            print(f"[Upload] 恢复上传缓存失败: {exc}", flush=True)
    return restored


def _rewind_uploaded_file(uploaded_file):
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
    except Exception:
        pass


def _draw_detection_dicts_on_pil(image, detections, conf_threshold=0.0):
    canvas = image.convert("RGB").copy() if isinstance(image, Image.Image) else Image.fromarray(_image_to_rgb_array(image)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        font_small = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        font_small = ImageFont.load_default()
    color_map = {
        "Aortic enlargement": "#ff4444", "Atelectasis": "#ff8800", "Calcification": "#ffff00",
        "Cardiomegaly": "#ff00ff", "Consolidation": "#ff9966", "ILD": "#00ff88",
        "Infiltration": "#88ff00", "Lung Opacity": "#ff6600", "Nodule/Mass": "#ffcc00",
        "Other lesion": "#888888", "Pleural effusion": "#00ffff", "Pleural thickening": "#0088ff",
        "Pneumothorax": "#ff0000", "Pulmonary fibrosis": "#cc44ff",
        "default": "#00aa66"
    }
    w, h = canvas.size
    for idx, det in enumerate(detections or []):
        try:
            conf = float(det.get("confidence", 0) or 0)
            if conf < conf_threshold:
                continue
            bbox = det.get("bbox", [0, 0, 0, 0])
            if isinstance(bbox, str):
                bbox = json.loads(bbox)
            x1, y1, x2, y2 = [int(float(v)) for v in bbox[:4]]
            x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
            y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            class_name = det.get("class") or det.get("class_name") or det.get("name") or "Unknown"
            class_cn = det.get("class_cn") or DISEASE_CN.get(class_name, class_name)
            color = color_map.get(class_name, color_map["default"])
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{class_cn} {conf:.2f}"
            label_y = max(0, y1 - 22)
            text_bbox = draw.textbbox((x1, label_y), label, font=font)
            draw.rectangle(text_bbox, fill=color)
            draw.text((x1 + 5, label_y + 2), label, fill="white", font=font)
            draw.ellipse([x1, y1, min(x1 + 25, w - 1), min(y1 + 25, h - 1)], fill=color)
            draw.text((x1 + 8, y1 + 3), str(det.get("id", idx + 1)), fill="white", font=font_small)
        except Exception:
            continue
    return canvas


def _save_analysis_original_image(img_bgr, uploaded_name, idx):
    try:
        out_dir = _PROJECT_ROOT / "runs" / "streamlit_uploads"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(uploaded_name or f"image_{idx}").stem
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or f"image_{idx}"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = out_dir / f"{timestamp}_{idx}_{stem}.jpg"
        cv2.imwrite(str(out_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return str(out_path)
    except Exception as exc:
        print(f"[History] 保存原始影像失败: {exc}", flush=True)
        return ""


def _history_image_download_bytes(detail, kind):
    blob_key = {
        "original": "original_image_blob",
        "marked": "marked_image_blob",
        "comparison": "comparison_image_blob",
    }.get(kind)
    if blob_key:
        blob = detail.get(blob_key)
        if blob:
            return bytes(blob)
    image_path = str(detail.get("image_path") or "").strip()
    if image_path:
        candidates = [Path(image_path)]
        if not Path(image_path).is_absolute():
            candidates.extend([
                _PROJECT_ROOT / image_path,
                _PROJECT_ROOT / "runs" / "streamlit_uploads" / image_path,
                _PROJECT_ROOT / "runs" / "uploads" / image_path,
            ])
        for path in candidates:
            if path.exists() and path.is_file():
                try:
                    image = Image.open(path).convert("RGB")
                    if kind == "marked":
                        dets = detail.get("detection_results", []) or []
                        marked = _draw_detection_dicts_on_pil(image, dets)
                        return marked_image_to_bytes(marked)
                    if kind == "comparison":
                        dets = detail.get("detection_results", []) or []
                        marked = _draw_detection_dicts_on_pil(image, dets)
                        return _make_comparison_image_bytes(image, marked)
                except Exception:
                    continue
    return None


init_app()


def login_page():
    st.markdown("<div class='login-shell'>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1.05, 1.25, 1.05])
    with col2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="login-brand">
                    <div class="login-logo">CXR</div>
                    <div>
                        <div class="login-title">胸部X线AI辅助诊断系统</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            username = st.text_input("用户名", placeholder="请输入用户名", key="login_username")
            password = st.text_input("密码", placeholder="请输入密码", type="password", key="login_password")
            login_btn = st.button("登录", use_container_width=True, key="login_btn")
            st.divider()
            st.caption("还没有账号？")
            register_btn = st.button("去注册", use_container_width=True, key="goto_register")
        if login_btn:
            if username and password:
                db = _get_db_ops()
                user_id, error = db["login_user"](username, password)
                if user_id:
                    st.session_state.logged_in = True
                    st.session_state.user_id = user_id
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.error(error)
            else:
                st.error("请输入用户名和密码")
        if register_btn:
            st.session_state.show_register = True
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def register_page():
    st.markdown("<div class='login-shell'>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1.05, 1.25, 1.05])
    with col2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="login-brand">
                    <div class="login-logo">CXR</div>
                    <div>
                        <div class="login-title">创建系统账号</div>
                        <div class="login-subtitle">账号用于保存患者分析历史和报告导出记录</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            username = st.text_input("用户名", placeholder="请输入用户名", key="reg_username")
            email = st.text_input("邮箱", placeholder="请输入邮箱", key="reg_email")
            password = st.text_input("密码", placeholder="请输入密码", type="password", key="reg_password")
            confirm = st.text_input("确认密码", placeholder="请再次输入密码", type="password", key="reg_confirm")
            register_btn = st.button("注册", use_container_width=True, key="register_btn")
            st.divider()
            st.caption("已有账号？")
            login_btn = st.button("去登录", use_container_width=True, key="goto_login")
        if register_btn:
            if not (username and email and password and confirm):
                st.error("请填写所有字段")
            elif password != confirm:
                st.error("两次输入的密码不一致")
            else:
                db = _get_db_ops()
                success, msg = db["register_user"](username, email, password)
                if success:
                    st.success(msg)
                    st.session_state.show_register = False
                    st.rerun()
                else:
                    st.error(msg)
        if login_btn:
            st.session_state.show_register = False
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def main_app():
    st.sidebar.title("CXR AI")
    st.sidebar.caption("胸部X线辅助诊断工作台")
    st.sidebar.markdown(f"当前用户：**{st.session_state.username}**")
    st.sidebar.divider()
    logout_btn = st.sidebar.button("退出登录", use_container_width=True)
    if logout_btn:
        st.session_state.logged_in = False
        st.session_state.user_id = None
        st.session_state.username = None
        st.rerun()
    st.sidebar.divider()
    page = st.sidebar.radio("功能导航", ["📤 影像分析", "📋 历史记录", "💬 AI咨询", "ℹ️ 关于系统"])
    if page == "📤 影像分析":
        analysis_page()
    elif page == "📋 历史记录":
        history_page()
    elif page == "💬 AI咨询":
        chat_page()
    else:
        about_page()


def _init_services_background():
    import faiss
    import pickle as pkl
    global _saved_kb_cache
    if _saved_kb_cache is None:
        _saved_kb_cache = {}
    for kb_path in _KB_PATHS:
        idx_f = str(kb_path / "index.faiss")
        chk_f = str(kb_path / "chunks.pkl")
        if os.path.exists(idx_f) and os.path.exists(chk_f):
            cache_key = f"{idx_f}|{chk_f}"
            if cache_key not in _saved_kb_cache:
                try:
                    loaded_idx = faiss.read_index(idx_f)
                    loaded_chunks = pkl.load(open(chk_f, 'rb'))
                    _saved_kb_cache[cache_key] = (loaded_idx, loaded_chunks)
                except Exception as e:
                    print(f"[Init] Failed to load KB {idx_f}: {e}")

def analysis_page():
    st.markdown('<h2 class="main-header">胸部X线病灶检测与报告生成</h2>', unsafe_allow_html=True)
    _sync_preloaded_yolo_to_session()
    if "current_record_id" not in st.session_state:
        st.session_state.current_record_id = None
    if "batch_results" not in st.session_state:
        st.session_state.batch_results = []
    if "saved_uploaded_files" not in st.session_state:
        st.session_state.saved_uploaded_files = []
    if "yolo_model" not in st.session_state:
        st.session_state.yolo_model = None
        st.session_state.yolo_status = "模型未加载"
    if "conf_threshold" not in st.session_state:
        st.session_state.conf_threshold = 0.45
    if "iou_threshold" not in st.session_state:
        st.session_state.iou_threshold = 0.60
    if "cascade_mode" not in st.session_state:
        st.session_state.cascade_mode = True
    if "use_lung_mask" not in st.session_state:
        st.session_state.use_lung_mask = False
    if "detect_imgsz" not in st.session_state:
        st.session_state.detect_imgsz = 1024
    if "detect_augment" not in st.session_state:
        st.session_state.detect_augment = True
    if "cascade_gate_info" not in st.session_state:
        st.session_state.cascade_gate_info = None

    def _save_uploaded_to_session():
        uf = st.session_state.get("file_uploader_widget", None)
        if uf:
            _cache_uploaded_files_to_session(uf)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### 📤 批量上传医学影像")
        st.markdown("支持 JPG、PNG 格式的胸部X线片，可多选上传")
        uploaded_files = st.file_uploader("选择图片文件", type=["jpg", "jpeg", "png"],
                                         accept_multiple_files=True, key="file_uploader_widget",
                                          on_change=_save_uploaded_to_session,
                                          help="请上传清晰的胸部X线影像，支持Ctrl或Shift多选")
        session_uploaded_files = st.session_state.get("saved_uploaded_files", [])
        if uploaded_files:
            uploaded_files = _cache_uploaded_files_to_session(uploaded_files)
        elif session_uploaded_files:
            uploaded_files = _restore_uploaded_files_from_session(session_uploaded_files)
            st.info(f"已恢复之前上传的 {len(uploaded_files)} 张图片。如需更换，请重新上传。")
        else:
            uploaded_files = []

        if uploaded_files:
            num_files = len(uploaded_files)
            st.success(f"已选择 {num_files} 张图片")
            if num_files > 0:
                st.markdown("#### 上传的图片预览：")
                cols_per_row = 3
                for i in range(0, min(num_files, 9), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j in range(cols_per_row):
                        idx = i + j
                        if idx < min(num_files, 9):
                            _rewind_uploaded_file(uploaded_files[idx])
                            img = Image.open(uploaded_files[idx])
                            img_rgb = convert_to_8bit_rgb(img)
                            _rewind_uploaded_file(uploaded_files[idx])
                            with cols[j]:
                                st.image(img_rgb, caption=f"图片 {idx+1}", use_container_width=True)
                if num_files > 9:
                    st.info(f"还有 {num_files-9} 张图片未显示预览")
        else:
            st.info("请先选择胸部X线图片，选择后可直接填写下方患者信息。")

        st.markdown("### 📝 患者信息")
        with st.form("patient_form"):
            name_col, age_col = st.columns(2)
            with name_col:
                patient_name = st.text_input("姓名", placeholder="请输入患者姓名")
            with age_col:
                patient_age = st.text_input("年龄", placeholder="请输入年龄")
            gender = st.radio("性别", ["男", "女"], horizontal=True, index=0)
            symptoms = st.text_area("主要症状", placeholder="如：发热、咳嗽等", height=80)
            duration = st.text_input("症状持续", placeholder="如：3天")
            history = st.text_area("既往病史", placeholder="如：糖尿病等", height=60)
            submit = st.form_submit_button("🔬 开始批量AI分析", width='stretch')
            if submit:
                widget_files = st.session_state.get("file_uploader_widget", None)
                if widget_files:
                    active_uploaded_files = _cache_uploaded_files_to_session(widget_files)
                elif uploaded_files:
                    active_uploaded_files = _restore_uploaded_files_from_session(st.session_state.get("saved_uploaded_files", [])) or list(uploaded_files)
                else:
                    active_uploaded_files = _restore_uploaded_files_from_session()
                num_files = len(active_uploaded_files)
                print(f"[Form] 提交触发, active数量: {num_files}, saved: {len(st.session_state.saved_uploaded_files)}", flush=True)
                if not active_uploaded_files:
                    st.error("未读取到已上传图片，请等待上传完成或重新选择图片。")
                    print("[Form] 未读取到上传图片，跳过检测", flush=True)
                else:
                    _cache_uploaded_files_to_session(active_uploaded_files)
                    active_uploaded_files = _restore_uploaded_files_from_session()
                    model = _ensure_yolo_model_for_analysis()
                    print(f"[DEBUG] yolo_model is None: {model is None}, saved_uploaded_files: {len(st.session_state.get('saved_uploaded_files', []))}", flush=True)
                    if model is None:
                        st.error("检测模型加载失败，请检查模型文件路径或GPU资源。")
                        print(f"[DEBUG] 模型为None，跳过YOLO检测", flush=True)
                    else:
                        yolo_batch_t0 = _time_module.time()
                        print(f"[DEBUG] 开始YOLO检测, num_files={num_files}", flush=True)
                        db = _get_db_ops()
                        print(f"[DEBUG] _get_db_ops完成", flush=True)
                        with st.spinner(f"YOLO检测中 {num_files} 张图片..."):
                            results_list = []
                            cascade_mode_active = st.session_state.get("cascade_mode", True)
                            user_id_for_record = st.session_state.get("user_id")
                            report_jobs_to_start = []
                            for idx, uploaded_file in enumerate(active_uploaded_files):
                                try:
                                    image_t0 = _time_module.time()
                                    _rewind_uploaded_file(uploaded_file)
                                    image = Image.open(uploaded_file)
                                    img_rgb = convert_to_8bit_rgb(image)
                                    _rewind_uploaded_file(uploaded_file)
                                    img_rgb_np = np.array(img_rgb)
                                    img = cv2.cvtColor(img_rgb_np, cv2.COLOR_RGB2BGR)

                                    mask_t0 = _time_module.time()
                                    body_mask = None
                                    img_for_detect = img
                                    if st.session_state.get("use_lung_mask", False):
                                        body_mask = _lung_segmentation_mask(img)
                                        img_masked = img.copy()
                                        img_masked[body_mask == 0] = 0
                                        mask_nonzero = np.count_nonzero(img_masked) / img_masked.size
                                        if mask_nonzero >= 0.05:
                                            img_for_detect = img_masked
                                    print(
                                        f"[Perf] {uploaded_file.name}: decode={mask_t0-image_t0:.3f}s, "
                                        f"mask={_time_module.time()-mask_t0:.3f}s",
                                        flush=True,
                                    )

                                    # ===== 级联推理架构 =====
                                    gate_info = None
                                    if cascade_mode_active:
                                        # Stage 1: 独立YOLO分类门控。只作为异常风险信号，不阻断Stage 2检测。
                                        gate_info = _run_gate_classifier(img_rgb_np)

                                    # Stage 2: YOLO 14类定位检测。即使门控低风险也继续检测，避免漏诊。
                                    detect_t0 = _time_module.time()
                                    results = model(
                                        img_for_detect,
                                        conf=st.session_state.conf_threshold,
                                        iou=st.session_state.iou_threshold,
                                        imgsz=int(st.session_state.get("detect_imgsz", 1024)),
                                        max_det=100,
                                        verbose=False,
                                        device=_YOLO_DEVICE,
                                        augment=bool(st.session_state.get("detect_augment", True)),
                                    )
                                    marked_img, dets = draw_detections_on_image(img_rgb, results)
                                    detect_time = _time_module.time() - detect_t0

                                    print(
                                        f"[YOLO] 检测结果数: {len(dets)}, 图片: {uploaded_file.name}, "
                                        f"detect={detect_time:.3f}s, total={_time_module.time()-image_t0:.3f}s",
                                        flush=True,
                                    )

                                    if body_mask is not None:
                                        dets, removed = _filter_detections_outside_body(dets, body_mask)
                                        if removed > 0:
                                            st.toast(f"已过滤 {removed} 个体外假阳性检测框", icon="🔍")

                                    current_patient_name = patient_name or "未命名患者"
                                    patient_info = {'name':current_patient_name,'age':patient_age,'gender':gender,'symptoms':symptoms,'symptom_duration':duration,'medical_history':history}
                                    if gate_info:
                                        patient_info["gate_info"] = gate_info
                                    saved_image_path = _save_analysis_original_image(img, uploaded_file.name, idx)
                                    original_blob = _image_bytes_for_db(img_rgb)
                                    marked_blob = _image_bytes_for_db(marked_img)
                                    comparison_blob = _make_comparison_image_bytes(img, marked_img)
                                    img_shape = img.shape if hasattr(img, "shape") else (512, 512, 3)
                                    try:
                                        record_id = db["save_analysis_record"](
                                            user_id_for_record,
                                            patient_info.get('name', ''),
                                            patient_info.get('age', ''),
                                            patient_info.get('gender', ''),
                                            patient_info.get('symptoms', ''),
                                            patient_info.get('symptom_duration', ''),
                                            patient_info.get('medical_history', ''),
                                            saved_image_path,
                                            dets,
                                            "",
                                            original_blob,
                                            marked_blob,
                                            comparison_blob,
                                        )
                                    except Exception as db_exc:
                                        print(f"[DB] 检测记录保存失败: {db_exc}", flush=True)
                                        record_id = -1
                                    job_key = f"report-{user_id_for_record}-{record_id}-{idx}-{int(_time_module.time()*1000)}"
                                    report_jobs_to_start.append((job_key, record_id, user_id_for_record, dets, patient_info, img_shape, img_rgb_np))
                                    results_list.append({'idx':idx,'file_name':uploaded_file.name,'original_image':img,'marked_image':marked_img,'detection_results':dets,'medical_report':None,'patient_info':patient_info,'record_id':None,'image_path':saved_image_path,
                                        'original_image_blob': original_blob, 'marked_image_blob': marked_blob,
                                        'comparison_image_blob': comparison_blob, 'cascade_gate_info': gate_info,
                                        'record_id': record_id,
                                        'report_job_key': job_key, 'report_status': 'pending'})
                                except Exception as e2:
                                    print(f"[Form] 图片处理失败: {e2}", flush=True)
                                    continue
                            st.session_state.batch_results = results_list
                            st.session_state.cascade_gate_info = results_list[0].get('cascade_gate_info') if results_list else None
                            st.session_state.reports_pending = True
                            st.session_state.last_patient_info = {'name':patient_name,'age':patient_age,'gender':gender,'symptoms':symptoms,'symptom_duration':duration,'medical_history':history,'num_files':num_files}
                            print(f"[YOLO] 批量检测完成: {len(results_list)}张, 总耗时={_time_module.time()-yolo_batch_t0:.3f}s", flush=True)
                            for job_args in report_jobs_to_start:
                                _start_report_generation_job(*job_args)
                            st.rerun()

    with col2:
        st.markdown("### 📊 分析结果")
        if st.session_state.batch_results and len(st.session_state.batch_results) > 0:
            batch_results = st.session_state.batch_results
            num_results = len(batch_results)
            print(f"[DEBUG] col2: batch_results存在, 共{num_results}条, reports_pending={st.session_state.get('reports_pending')}", flush=True)
            if num_results > 1:
                result_index = st.selectbox(f"选择查看结果 (共 {num_results} 个)", options=range(num_results),
                    format_func=lambda i: f"{batch_results[i]['patient_info']['name']} - {batch_results[i]['file_name']}")
                current_result = batch_results[result_index]
            else:
                current_result = batch_results[0]
            if current_result:
                if current_result['detection_results']:
                    dets = current_result['detection_results']
                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        st.metric("检测到病变", len(dets))
                    with res_col2:
                        if dets:
                            st.metric("最高置信度", f"{max(d['confidence'] for d in dets)*100:.1f}%")
                if current_result.get('marked_image') is not None:
                    img_mode = st.radio("影像显示", ["标注图", "原图", "对比"], horizontal=True, key="img_mode")
                    if img_mode == "标注图":
                        st.image(current_result['marked_image'], caption="AI标注后的影像", use_container_width=True)
                    elif img_mode == "原图" and current_result.get('original_image') is not None:
                        orig_rgb = cv2.cvtColor(current_result['original_image'], cv2.COLOR_BGR2RGB)
                        st.image(orig_rgb, caption="原始影像", use_container_width=True)
                    else:
                        img_col1, img_col2 = st.columns(2)
                        with img_col1:
                            if current_result.get('original_image') is not None:
                                orig_rgb = cv2.cvtColor(current_result['original_image'], cv2.COLOR_BGR2RGB)
                                st.image(orig_rgb, caption="原始影像", use_container_width=True)
                        with img_col2:
                            st.image(current_result['marked_image'], caption="AI标注影像", use_container_width=True)

                img_shape = (512, 512, 3)
                if current_result['original_image'] is not None and hasattr(current_result['original_image'], 'shape'):
                    img_shape = current_result['original_image'].shape

                _sync_report_jobs_to_results()
                if current_result.get('report_status') == "pending":
                    _report_auto_refresh_fragment()
                elif current_result.get('report_status') == "error":
                    job_state = _get_report_job_state(current_result.get('report_job_key')) or {}
                    err = (job_state or {}).get("error")
                    st.warning(f"医学报告生成失败，未生成报告文件。{err or ''}")

                display_medical_report(current_result['detection_results'], current_result['patient_info'], img_shape, current_result.get('medical_report'))
                
                patient_info_for_name = {'name': current_result['patient_info'].get('name', '未命名')}
                report_text = _sanitize_llm_report_text(current_result.get('medical_report'))
                st.markdown("### 📥 下载")
                dl_cols = st.columns(4)
                with dl_cols[0]:
                    if report_text:
                        _comp_bytes = None
                        try:
                            if current_result.get('original_image') is not None and current_result.get('marked_image') is not None:
                                orig_rgb = cv2.cvtColor(current_result['original_image'], cv2.COLOR_BGR2RGB)
                                _marked = current_result['marked_image']
                                if isinstance(_marked, Image.Image):
                                    marked_rgb = np.array(_marked)
                                else:
                                    marked_rgb = _marked.copy()
                                h = max(orig_rgb.shape[0], marked_rgb.shape[0])
                                w = orig_rgb.shape[1] + marked_rgb.shape[1]
                                comp = np.zeros((h, w, 3), dtype=np.uint8)
                                comp[:orig_rgb.shape[0], :orig_rgb.shape[1]] = orig_rgb
                                comp[:marked_rgb.shape[0], orig_rgb.shape[1]:orig_rgb.shape[1]+marked_rgb.shape[1]] = marked_rgb
                                comp_pil = Image.fromarray(comp)
                                buf = io.BytesIO()
                                comp_pil.save(buf, format='JPEG', quality=90)
                                _comp_bytes = buf.getvalue()
                        except Exception:
                            _comp_bytes = None

                        pdf_data = report_to_pdf(report_text, patient_info_for_name, comparison_image_bytes=_comp_bytes)
                        if isinstance(pdf_data, bytes):
                            st.download_button("📑 PDF", data=pdf_data,
                                file_name=f"{generate_report_filename(patient_info_for_name)}_report.pdf", mime="application/pdf", use_container_width=True)
                        else:
                            st.download_button("📑 PDF", data=report_text,
                                file_name=f"{generate_report_filename(patient_info_for_name)}_report.pdf", mime="text/plain", use_container_width=True, disabled=True)
                    else:
                        st.download_button("📑 PDF", data=b"", file_name="report.pdf", mime="application/pdf", use_container_width=True, disabled=True)
                with dl_cols[1]:
                    if report_text:
                        st.download_button("📝 MD", data=report_text,
                            file_name=f"{generate_report_filename(patient_info_for_name)}_report.md", mime="text/markdown", use_container_width=True)
                    else:
                        st.download_button("📝 MD", data="", file_name="report.md", mime="text/markdown", use_container_width=True, disabled=True)
                with dl_cols[2]:
                    if current_result['marked_image'] is not None:
                        img_bytes = marked_image_to_bytes(current_result['marked_image'])
                        st.download_button("🖼️ 标记图", data=img_bytes,
                            file_name=f"{generate_report_filename(patient_info_for_name)}_标注图.jpg", mime="image/jpeg", use_container_width=True)
                with dl_cols[3]:
                    if current_result.get('original_image') is not None and current_result.get('marked_image') is not None:
                        orig_rgb = cv2.cvtColor(current_result['original_image'], cv2.COLOR_BGR2RGB)
                        _marked = current_result['marked_image']
                        if isinstance(_marked, Image.Image):
                            marked_rgb = np.array(_marked)
                        else:
                            marked_rgb = _marked.copy()
                        h = max(orig_rgb.shape[0], marked_rgb.shape[0])
                        w = orig_rgb.shape[1] + marked_rgb.shape[1]
                        comp = np.zeros((h, w, 3), dtype=np.uint8)
                        comp[:orig_rgb.shape[0], :orig_rgb.shape[1]] = orig_rgb
                        comp[:marked_rgb.shape[0], orig_rgb.shape[1]:orig_rgb.shape[1]+marked_rgb.shape[1]] = marked_rgb
                        comp_rgb = Image.fromarray(comp)
                        comp_bytes = marked_image_to_bytes(comp_rgb)
                        st.download_button("🔬 对比图", data=comp_bytes,
                            file_name=f"{generate_report_filename(patient_info_for_name)}_对比图.jpg", mime="image/jpeg", use_container_width=True)
        else:
            st.info("请先上传图片进行分析")


def _history_view_callback(record_id):
    st.session_state.view_record_id = record_id

def _history_close_callback():
    if "view_record_id" in st.session_state:
        del st.session_state.view_record_id

def history_page():
    st.markdown("<h2 class='main-header'>历史分析记录</h2>", unsafe_allow_html=True)
    db = _get_db_ops()
    if "delete_confirm_id" not in st.session_state:
        st.session_state.delete_confirm_id = None
    if "view_record_id" not in st.session_state:
        st.session_state.view_record_id = None
    records = db["get_user_records"](st.session_state.user_id, limit=100)
    if not records:
        st.info("暂无历史记录")
    else:
        st.caption(f"共 {len(records)} 条记录")
        for rec in records:
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([2,2,1,1])
                with c1:
                    st.write(f"**患者：** {rec['patient_name']}")
                    st.write(f"**症状：** {rec['symptoms']}")
                with c2:
                    st.write(f"**年龄：** {rec['patient_age']}")
                    st.write(f"**日期：** {rec['created_at']}")
                with c3:
                    st.button("查看", key=f"view_{rec['id']}", on_click=_history_view_callback, args=(rec['id'],), use_container_width=True)
                with c4:
                    if st.session_state.delete_confirm_id == rec['id']:
                        if st.button("确认删除", key=f"confirm_del_{rec['id']}", type="primary", use_container_width=True):
                            try:
                                ok, msg = db["delete_analysis_record"](rec['id'], st.session_state.user_id)
                                if ok:
                                    st.success(f"已删除记录 {rec['id']}")
                                    if st.session_state.get("view_record_id") == rec['id']:
                                        st.session_state.view_record_id = None
                                else:
                                    st.error(msg)
                            except Exception:
                                st.error("删除失败")
                            st.session_state.delete_confirm_id = None
                            st.rerun()
                        if st.button("取消", key=f"cancel_del_{rec['id']}", use_container_width=True):
                            st.session_state.delete_confirm_id = None
                            st.rerun()
                    else:
                        if st.button("🗑️", key=f"del_{rec['id']}", help="删除此记录", use_container_width=True):
                            st.session_state.delete_confirm_id = rec['id']
                            st.rerun()
        if st.session_state.view_record_id is not None:
            detail = db["get_record_detail"](st.session_state.view_record_id, st.session_state.user_id)
            if detail:
                st.divider()
                st.markdown(f"### 📄 记录详情 #{st.session_state.view_record_id}")
                st.markdown(f"**日期：** {detail.get('created_at', '未知')}")
                info_c1, info_c2, info_c3 = st.columns(3)
                with info_c1:
                    st.markdown(f"**患者：** {detail.get('patient_name', '未知')}")
                with info_c2:
                    st.markdown(f"**年龄：** {detail.get('patient_age', '未知')}")
                with info_c3:
                    st.markdown(f"**性别：** {detail.get('patient_gender', '未知')}")
                if detail.get('symptoms'):
                    st.markdown(f"**症状：** {detail['symptoms']}")
                if detail.get('symptom_duration'):
                    st.markdown(f"**持续时间：** {detail['symptom_duration']}")
                if detail.get('medical_history'):
                    st.markdown(f"**既往病史：** {detail['medical_history']}")

                dets = detail.get('detection_results', [])
                if dets:
                    st.markdown("#### 🔬 检测结果")
                    det_table = []
                    for i, d in enumerate(dets):
                        cn = d.get("class_cn", d.get("class", ""))
                        conf = d.get("confidence", 0)
                        bbox = d.get("bbox", [0,0,0,0])
                        det_table.append({
                            "序号": i+1,
                            "病变类型": cn,
                            "置信度": f"{conf*100:.1f}%",
                            "位置": f"({bbox[0]},{bbox[1]})-({bbox[2]},{bbox[3]})"
                        })
                    st.dataframe(det_table, use_container_width=True, hide_index=True)
                else:
                    st.info("未检测到明显病变")

                st.markdown("#### 📝 分析报告")
                with st.container(border=True):
                    st.markdown(detail.get('report', '无报告内容'))

                st.divider()
                st.markdown("### 📥 下载")
                patient_info_for_name = {'name': detail.get('patient_name', '未命名')}
                h_dl_col1, h_dl_col2, h_dl_col3 = st.columns(3)
                with h_dl_col1:
                    st.download_button("📝 Markdown", data=detail['report'] if detail.get('report') else '',
                        file_name=f"{generate_report_filename(patient_info_for_name)}.md", mime="text/markdown", use_container_width=True)
                with h_dl_col2:
                    if detail.get('report'):
                        try:
                            pdf_bytes = report_to_pdf(detail['report'], patient_info_for_name, None)
                            st.download_button("📕 PDF报告", data=pdf_bytes,
                                file_name=f"{generate_report_filename(patient_info_for_name)}.pdf", mime="application/pdf", use_container_width=True)
                        except Exception:
                            plain_text = markdown_to_text(detail['report'])
                            st.download_button("📄 纯文本", data=plain_text,
                                file_name=f"{generate_report_filename(patient_info_for_name)}.txt", mime="text/plain", use_container_width=True)
                    else:
                        st.download_button("📄 纯文本", data='',
                            file_name=f"{generate_report_filename(patient_info_for_name)}.txt", mime="text/plain", use_container_width=True, disabled=True)
                with h_dl_col3:
                    plain_text = markdown_to_text(detail.get('report', ''))
                    st.download_button("📋 纯文本", data=plain_text,
                        file_name=f"{generate_report_filename(patient_info_for_name)}.txt", mime="text/plain", use_container_width=True)
            if st.button("🔙 关闭详情", key="close_detail", on_click=_history_close_callback, use_container_width=True):
                pass


def _history_close_callback():
    st.session_state.view_record_id = None


def _render_history_detail_card(detail, record_id):
    dets = detail.get('detection_results', [])
    report_text = _sanitize_llm_report_text(detail.get('report', ''))
    max_conf = max((float(d.get("confidence", 0) or 0) for d in dets), default=0.0)
    patient_info_for_name = {'name': detail.get('patient_name', '未命名')}
    symptoms = detail.get('symptoms') or '未填写'
    duration = detail.get('symptom_duration') or '未填写'
    medical_history = detail.get('medical_history') or '未填写'
    close_col1, close_col2 = st.columns([5, 1])
    with close_col2:
        st.button("关闭详情", key="close_detail_head", on_click=_history_close_callback, use_container_width=True)
    st.markdown(
        f"""
        <div class="history-detail-card">
            <div class="history-title-line">
                <strong>记录详情 #{record_id}</strong>
                <span class="history-pill">{detail.get('created_at', '未知时间')}</span>
            </div>
            <span class="history-pill">患者：{detail.get('patient_name', '未知')}</span>
            <span class="history-pill">年龄：{detail.get('patient_age', '未知')}</span>
            <span class="history-pill">性别：{detail.get('patient_gender', '未知')}</span>
            <span class="history-pill">检出：{len(dets)} 处</span>
            <span class="history-pill">最高置信度：{max_conf * 100:.1f}%</span>
            <div style="margin-top:.65rem;color:#4d5b6b;font-size:.92rem;">
                <b>症状：</b>{symptoms}<br>
                <b>持续时间：</b>{duration}<br>
                <b>既往病史：</b>{medical_history}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if dets:
        det_table = []
        for i, d in enumerate(dets):
            cn = d.get("class_cn", d.get("class", ""))
            conf = float(d.get("confidence", 0) or 0)
            bbox = d.get("bbox", [0, 0, 0, 0])
            det_table.append({
                "序号": i + 1,
                "病变类型": cn,
                "置信度": f"{conf * 100:.1f}%",
                "位置": f"({bbox[0]},{bbox[1]})-({bbox[2]},{bbox[3]})",
            })
        st.dataframe(det_table, use_container_width=True, hide_index=True)
    else:
        st.info("未检测到明显病变")

    st.markdown("#### 分析报告")
    with st.container(border=True):
        st.markdown("<div class='history-report-preview'>", unsafe_allow_html=True)
        st.markdown(report_text or "无报告内容")
        st.markdown("</div>", unsafe_allow_html=True)

    h_dl_col1, h_dl_col2, h_dl_col3, h_dl_col4 = st.columns([1, 1, 1, 1])
    with h_dl_col1:
        st.download_button(
            "Markdown",
            data=report_text,
            file_name=f"{generate_report_filename(patient_info_for_name)}.md",
            mime="text/markdown",
            use_container_width=True,
            disabled=not bool(report_text),
        )
    with h_dl_col2:
        if report_text:
            try:
                comparison_bytes = _history_image_download_bytes(detail, "comparison")
                pdf_bytes = report_to_pdf(report_text, patient_info_for_name, comparison_bytes)
                st.download_button(
                    "PDF报告",
                    data=pdf_bytes,
                    file_name=f"{generate_report_filename(patient_info_for_name)}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    disabled=not isinstance(pdf_bytes, bytes),
                )
            except Exception:
                st.download_button(
                    "PDF报告",
                    data="",
                    file_name=f"{generate_report_filename(patient_info_for_name)}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    disabled=True,
                )
        else:
            st.download_button("PDF报告", data="", file_name="empty.pdf", mime="application/pdf", use_container_width=True, disabled=True)
    with h_dl_col3:
        marked_bytes = _history_image_download_bytes(detail, "marked")
        st.download_button(
            "标注图",
            data=marked_bytes or b"",
            file_name=f"{generate_report_filename(patient_info_for_name)}_标注图.jpg",
            mime="image/jpeg",
            use_container_width=True,
            disabled=marked_bytes is None,
        )
    with h_dl_col4:
        comparison_bytes = _history_image_download_bytes(detail, "comparison")
        st.download_button(
            "对比图",
            data=comparison_bytes or b"",
            file_name=f"{generate_report_filename(patient_info_for_name)}_对比图.jpg",
            mime="image/jpeg",
            use_container_width=True,
            disabled=comparison_bytes is None,
        )
    close_col = st.columns([3, 1])[1]
    with close_col:
        st.button("关闭详情", key="close_detail_top", on_click=_history_close_callback, use_container_width=True)


def _render_history_detail_popup(detail, record_id):
    st.markdown(f"### 患者详情 #{record_id}")
    _render_history_detail_card(detail, record_id)


def history_page():
    st.markdown("<h2 class='main-header'>历史分析记录</h2>", unsafe_allow_html=True)
    db = _get_db_ops()
    if "delete_confirm_id" not in st.session_state:
        st.session_state.delete_confirm_id = None
    if "view_record_id" not in st.session_state:
        st.session_state.view_record_id = None
    records = db["get_user_records"](st.session_state.user_id, limit=100)
    if not records:
        st.info("暂无历史记录")
        return

    selected_id = st.session_state.get("view_record_id")
    if selected_id is not None:
        detail = db["get_record_detail"](selected_id, st.session_state.user_id)
        if detail:
            _render_history_detail_popup(detail, selected_id)
        else:
            st.warning("记录详情不存在或无权限查看")
            st.session_state.view_record_id = None

    st.caption(f"共 {len(records)} 条记录")
    for rec in records:
        with st.container(border=True):
            is_selected = st.session_state.get("view_record_id") == rec['id']
            c1, c2, c3, c4 = st.columns([2.3, 1.8, 0.9, 0.85])
            with c1:
                selected_mark = " · 当前查看" if is_selected else ""
                st.markdown(f"**患者：** {rec['patient_name']}{selected_mark}")
                st.caption(f"症状：{rec['symptoms'] or '未填写'}")
            with c2:
                st.markdown(f"**年龄：** {rec['patient_age'] or '未知'}")
                st.caption(f"日期：{rec['created_at']}")
            with c3:
                st.button(
                    "查看",
                    key=f"view_card_{rec['id']}",
                    on_click=_history_view_callback,
                    args=(rec['id'],),
                    use_container_width=True,
                    type="primary" if is_selected else "secondary",
                )
            with c4:
                if st.session_state.delete_confirm_id == rec['id']:
                    if st.button("确认删除", key=f"confirm_card_del_{rec['id']}", type="primary", use_container_width=True):
                        try:
                            ok, msg = db["delete_analysis_record"](rec['id'], st.session_state.user_id)
                            if ok:
                                st.success(f"已删除记录 {rec['id']}")
                                if st.session_state.get("view_record_id") == rec['id']:
                                    st.session_state.view_record_id = None
                            else:
                                st.error(msg)
                        except Exception:
                            st.error("删除失败")
                        st.session_state.delete_confirm_id = None
                        st.rerun()
                    if st.button("取消", key=f"cancel_card_del_{rec['id']}", use_container_width=True):
                        st.session_state.delete_confirm_id = None
                        st.rerun()
                else:
                    if st.button("删除", key=f"del_card_{rec['id']}", help="删除此记录", use_container_width=True):
                        st.session_state.delete_confirm_id = rec['id']
                        st.rerun()


_MEDICAL_KNOWLEDGE = {
    "气胸": {"desc": "气胸是指气体进入胸膜腔造成积气状态", "症状": "突发胸痛、呼吸困难、干咳", "治疗": "少量可保守观察，大量需胸腔闭式引流", "严重程度": "急症，需及时处理"},
    "肺不张": {"desc": "肺不张是肺叶或肺段含气量减少导致的萎陷", "症状": "胸闷、气短、咳嗽", "治疗": "抗感染、支气管镜吸痰、物理治疗", "严重程度": "中等，需查明病因"},
    "胸腔积液": {"desc": "胸腔积液是胸膜腔内液体积聚过多", "症状": "呼吸困难、胸痛、咳嗽", "治疗": "病因治疗，必要时胸腔穿刺抽液", "严重程度": "中等至严重"},
    "肺炎": {"desc": "肺炎是肺实质的急性感染性炎症", "症状": "发热、咳嗽、咳痰、胸痛", "治疗": "抗感染治疗，对症支持", "严重程度": "中等，老年人和免疫力低下者较重"},
    "肺结核": {"desc": "肺结核是由结核分枝杆菌引起的慢性感染", "症状": "午后低热、盗汗、消瘦、咳嗽", "治疗": "规范抗结核治疗6-9个月", "严重程度": "慢性，需长期治疗"},
    "结节": {"desc": "肺结节是直径≤3cm的局灶性圆形致密影", "症状": "通常无症状，体检发现", "治疗": "根据大小和特征随访或手术", "严重程度": "取决于结节性质"},
    "肿块": {"desc": "肺肿块是直径>3cm的圆形或类圆形致密影", "症状": "咳嗽、咯血、胸痛", "治疗": "需排除恶性，多学科会诊", "严重程度": "较重，需尽快明确诊断"},
    "纤维化": {"desc": "肺纤维化是肺组织被纤维结缔组织替代", "症状": "进行性呼吸困难、干咳", "治疗": "抗纤维化药物、氧疗", "严重程度": "慢性进展性"},
    "钙化": {"desc": "肺钙化是肺组织内钙盐沉积", "症状": "通常无症状", "治疗": "多为陈旧性病变，一般无需治疗", "严重程度": "轻微，多为良性"},
    "胸膜增厚": {"desc": "胸膜增厚是胸膜纤维组织增生变厚", "症状": "可无症状，重者胸闷", "治疗": "轻度无需治疗，重度考虑手术", "严重程度": "轻度至中度"},
    "纵隔增宽": {"desc": "纵隔增宽是纵隔影横径超过正常范围", "症状": "可无症状，或压迫症状", "治疗": "需明确病因后针对性治疗", "严重程度": "取决于病因"},
    "心影增大": {"desc": "心影增大提示心脏扩大或心包积液", "症状": "心悸、气短、水肿", "治疗": "针对心脏病因治疗", "严重程度": "中等至严重"},
    "肋骨骨折": {"desc": "肋骨骨折是外力导致肋骨连续性中断", "症状": "胸痛、压痛、深呼吸加重", "治疗": "止痛、固定，多根需手术", "严重程度": "取决于骨折数量和移位"},
    "皮下气肿": {"desc": "皮下气肿是气体进入皮下组织", "症状": "皮肤肿胀、触诊握雪感", "治疗": "多可自行吸收，严重需切开引流", "严重程度": "轻度至中度"},
}


def _generate_medical_chat_response(user_input: str, chat_history: list) -> str:
    import re
    input_lower = user_input.lower()
    keywords_cn = ["气胸", "肺不张", "胸腔积液", "肺炎", "肺结核", "结节", "肿块", "纤维化", "钙化", "胸膜增厚", "纵隔增宽", "心影增大", "肋骨骨折", "皮下气肿"]
    matched = []
    for kw in keywords_cn:
        if kw in user_input:
            matched.append(kw)
    if not matched:
        for kw in ["胸", "肺", "呼吸", "咳嗽", "发热", "痰", "气", "痛"]:
            if kw in user_input:
                matched.append(kw)
                break
    recent_detections = []
    if st.session_state.get("batch_results"):
        for r in st.session_state.batch_results:
            for d in r.get("detection_results", []):
                cn = d.get("class_cn", d.get("class", ""))
                if cn and cn not in recent_detections:
                    recent_detections.append(cn)
    parts = []
    if matched:
        for m in matched:
            if m in _MEDICAL_KNOWLEDGE:
                info = _MEDICAL_KNOWLEDGE[m]
                parts.append(f"**{m}**\n- 说明：{info['desc']}\n- 常见症状：{info['症状']}\n- 治疗原则：{info['治疗']}\n- 严重程度：{info['严重程度']}")
            else:
                parts.append(f"关于「{m}」的问题，建议您咨询专业医生获取详细诊断。")
    if recent_detections:
        det_str = "、".join(recent_detections)
        parts.append(f"根据您最近的影像分析结果，检测到以下异常：{det_str}。建议结合临床进一步评估。")
        for det in recent_detections:
            if det in _MEDICAL_KNOWLEDGE:
                info = _MEDICAL_KNOWLEDGE[det]
                parts.append(f"关于检测到的**{det}**：{info['desc']}，常见症状为{info['症状']}，治疗原则为{info['治疗']}。")
    if not parts:
        general_topics = {
            "症状": "胸部X线检查是呼吸系统疾病最常用的影像学检查方法之一，可以发现肺炎、气胸、胸腔积液等多种病变。",
            "检查": "建议定期进行胸部X线或CT检查，尤其是有长期吸烟史或职业暴露史的人群。",
            "预防": "预防呼吸系统疾病建议：戒烟、避免粉尘和有害气体、适当锻炼、增强免疫力、定期体检。",
            "饮食": "呼吸系统疾病患者建议清淡饮食，多摄入富含维生素和蛋白质的食物，避免辛辣刺激。",
        }
        for topic, resp in general_topics.items():
            if topic in input_lower:
                parts.append(resp)
                break
    if not parts:
        parts.append("感谢您的咨询！我可以回答关于胸部X线影像、呼吸系统疾病、检查注意事项等方面的问题。请具体描述您想了解的内容，例如：气胸是什么？肺炎怎么治疗？")
    parts.append("\n---\n⚠️ **免责声明**：以上信息仅供健康参考，不能替代专业医生的诊断和治疗建议。如有不适，请及时就医。")
    return "\n\n".join(parts)


def chat_page():
    st.markdown("<h2 class='main-header'>医学知识咨询</h2>", unsafe_allow_html=True)
    if st.session_state.get("batch_results"):
        recent_dets = []
        for r in st.session_state.batch_results:
            for d in r.get("detection_results", []):
                cn = d.get("class_cn", d.get("class", ""))
                if cn and cn not in recent_dets:
                    recent_dets.append(cn)
        if recent_dets:
            st.info(f"📋 您最近的检测结果：{'、'.join(recent_dets)}，可直接咨询相关疾病信息")
    st.markdown("### 会话历史")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
                st.markdown(f"<div class='chat-message user-message'><strong>👤 你：</strong><br>{msg['content']}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='chat-message assistant-message'><strong>🤖 AI助手：</strong><br>{msg['content']}</div>", unsafe_allow_html=True)
    st.divider()
    user_input = st.text_area("输入你的问题", placeholder="如：气胸是什么？肺炎怎么治疗？胸腔积液严重吗？", height=80)
    c1, c2 = st.columns([1,1])
    with c1:
        if st.button("发送问题", use_container_width=True):
            if user_input.strip():
                st.session_state.chat_history.append({'role':'user','content':user_input,'timestamp':datetime.now().isoformat()})
                try:
                    with st.spinner("正在调用本地LLM生成回复..."):
                        resp = _generate_llm_chat_response(user_input, st.session_state.chat_history)
                except Exception as e:
                    st.warning(f"LLM咨询暂不可用，已切换到本地医学知识库回复：{e}")
                    resp = _generate_medical_chat_response(user_input, st.session_state.chat_history)
                st.session_state.chat_history.append({'role':'assistant','content':resp,'timestamp':datetime.now().isoformat()})
                if st.session_state.get('logged_in', False):
                    db = _get_db_ops()
                    rid = st.session_state.get('current_record_id')
                    db["save_chat_history"](st.session_state.user_id, rid, 'user', user_input)
                    db["save_chat_history"](st.session_state.user_id, rid, 'assistant', resp)
                st.rerun()
    with c2:
        if st.button("清空对话", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


def about_page():
    st.markdown("<h2 class='main-header'>系统说明</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 📌 系统简介")
    st.markdown(
        "本系统为毕业设计项目，基于深度学习和大语言模型技术实现对胸部X线影像的智能检测与辅助诊断。"
        "采用 **YOLO11-L** 目标检测模型进行14类胸部病变自动识别，"
        "结合 **Qwen3.6-35B-A3B-APEX** 大语言模型与FAISS医学知识库检索增强，生成结构化中文医学影像报告，"
        "为临床提供高效、可溯源的辅助诊断参考。"
    )
    st.markdown("---")
    st.markdown("### 🏗️ 系统架构")
    arch_col1, arch_col2 = st.columns(2)
    with arch_col1:
        st.markdown("**前端层**")
        st.markdown("- Streamlit Web交互界面\n- 用户注册/登录系统\n- 胸部X线影像上传与分析\n- 报告展示与多格式下载")
        st.markdown("**推理层**")
        st.markdown("- YOLO11-L 目标检测(GPU0)\n- Qwen3.6-35B-A3B-APEX 医学报告生成\n- Qwen3-Embedding + FAISS 向量检索\n- qwen3-reranker 精排（可用时启用）")
    with arch_col2:
        st.markdown("**数据层**")
        kb_names = [p.name for p in _KB_PATHS] or ["知识库正在构建/未加载"]
        st.markdown("- SQLite用户/报告数据库\n- 14类别胸部病变数据集\n- PDF医学文献FAISS知识库\n- 当前知识库：" + "、".join(kb_names[:3]))
        st.markdown("**训练层**")
        st.markdown("- Ultralytics YOLO训练框架\n- 医学图像增强与弱类优化\n- 渐进解冻+综合早停策略")
    st.markdown("---")
    st.markdown("### 🔬 核心技术")
    tech_data = [
        ["技术", "说明"],
        ["YOLO11-L检测模型", "14类胸部X线病变检测，支持896/1280分辨率"],
        ["MedicalSimAM", "自注意力机制增强模块，提升小病灶检测"],
        ["MedicalCBAM", "通道+空间注意力模块，增强特征表达"],
        ["ARN-IoU", "宽高比归一化IoU，优化细长病灶定位"],
        ["sqrt_norm_bce", "正负样本极度不平衡下的损失归一化"],
        ["级联门控推理", "先进行高准确率粗分类/门控，再触发详细检测，减少不必要误检"],
        ["渐进解冻", "先冻结backbone精修head，再逐步释放backbone"],
        ["综合早停", "mAP+训练损失+验证损失+过拟合趋势综合判断"],
        ["Qwen3.6-35B-A3B-APEX", "通过LM Studio本地API生成结构化报告与AI咨询回复"],
        ["FAISS RAG", "PDF医学文献切块后向量检索，为报告提供参考依据"],
    ]
    st.table(tech_data)
    st.markdown("---")
    st.markdown("### 🎯 支持的14类病变检测")
    class_data = [
        ["编号", "病变名称", "编号", "病变名称"],
        ["0", "主动脉增宽 Aortic enlargement", "7", "肺阴影 Lung Opacity"],
        ["1", "肺不张 Atelectasis", "8", "结节/肿块 Nodule/Mass"],
        ["2", "钙化 Calcification", "9", "其他病变 Other lesion"],
        ["3", "心脏增大 Cardiomegaly", "10", "胸腔积液 Pleural effusion"],
        ["4", "肺实变 Consolidation", "11", "胸膜增厚 Pleural thickening"],
        ["5", "间质性肺病 ILD", "12", "气胸 Pneumothorax"],
        ["6", "浸润 Infiltration", "13", "肺纤维化 Pulmonary fibrosis"],
    ]
    st.table(class_data)
    st.markdown("---")
    st.markdown("### 💻 运行环境")
    env_col1, env_col2 = st.columns(2)
    with env_col1:
        st.markdown("**硬件**")
        gpu_info = _get_gpu_info()
        if gpu_info["available"]:
            for i, name in enumerate(gpu_info["names"]):
                label = f"GPU{i}" if gpu_info["count"] > 1 else "GPU"
                st.markdown(f"- {label}: {name}\n- CUDA加速推理已启用")
        else:
            st.markdown("- 无可用GPU (CPU模式)")
        st.markdown("**开发框架**")
        try:
            import ultralytics
            yolo_ver = ultralytics.__version__
        except Exception:
            yolo_ver = "latest"
        st.markdown(f"- Python 3.12\n- PyTorch + CUDA\n- Ultralytics {yolo_ver}\n- Streamlit")
    with env_col2:
        st.markdown("**软件**")
        st.markdown("- Windows 10/11\n- CUDA 12.4\n- SQLite数据库")
        st.markdown("**AI模型**")
        st.markdown(f"- YOLO11-L (目标检测)\n- {_LM_STUDIO_MODEL} (医学报告/AI咨询)\n- {_LM_STUDIO_EMBEDDING_MODEL} (知识库嵌入)\n- {_LM_STUDIO_RERANKER_MODEL} (文献重排，可用时启用)\n> 以上语言模型均通过LM Studio API统一调用")
    st.markdown("---")
    st.caption("📌 本系统为毕业设计项目，仅供学术研究与演示，不能替代专业医疗诊断。")


_NAV_PAGES = {
    "analysis": "影像分析",
    "history": "历史记录",
    "chat": "AI咨询",
    "about": "关于系统",
}


def _set_nav_page(page_key: str):
    if page_key in _NAV_PAGES:
        st.session_state.current_page = page_key
        if page_key != "history":
            st.session_state.view_record_id = None
            st.session_state.delete_confirm_id = None


def _set_nav_collapsed(value: bool):
    st.session_state.nav_collapsed = value


def _logout_current_user():
    st.session_state.logged_in = False
    st.session_state.user_id = None
    st.session_state.username = None
    st.session_state.current_page = "analysis"
    st.session_state.nav_collapsed = True


def _render_nav_controls(prefix: str):
    page_key = st.session_state.get("current_page", "analysis")
    for key, label in _NAV_PAGES.items():
        st.button(
            label,
            key=f"{prefix}_nav_{key}",
            on_click=_set_nav_page,
            args=(key,),
            type="primary" if key == page_key else "secondary",
            use_container_width=True,
        )


def _render_expanded_nav():
    st.markdown(
        f"""
        <div class="custom-nav-card">
            <div class="custom-nav-title">CXR AI</div>
            <div class="custom-nav-caption">胸部X线辅助诊断工作台</div>
            <div class="custom-nav-user">当前用户：{st.session_state.username}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_nav_controls("expanded")
    st.markdown("<div class='custom-nav-divider'></div>", unsafe_allow_html=True)
    st.button("收起菜单", key="nav_collapse", on_click=_set_nav_collapsed, args=(True,), use_container_width=True)
    st.button("退出登录", key="nav_logout", on_click=_logout_current_user, use_container_width=True)


def _render_collapsed_nav():
    label = _NAV_PAGES.get(st.session_state.get("current_page", "analysis"), "影像分析")
    st.markdown("<div class='collapsed-nav-action'>", unsafe_allow_html=True)
    st.button("展开", key="nav_expand", on_click=_set_nav_collapsed, args=(False,), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='custom-nav-rail'><div class='custom-nav-rail-label'>{label}</div></div>", unsafe_allow_html=True)


def _render_current_page():
    page_key = st.session_state.get("current_page", "analysis")
    if page_key != "history":
        st.session_state.view_record_id = None
        st.session_state.delete_confirm_id = None
    if page_key == "history":
        history_page()
    elif page_key == "chat":
        chat_page()
    elif page_key == "about":
        about_page()
    else:
        analysis_page()


def main_app():
    if "current_page" not in st.session_state:
        st.session_state.current_page = "analysis"
    if "nav_collapsed" not in st.session_state:
        st.session_state.nav_collapsed = False
    if st.session_state.nav_collapsed:
        nav_col, content_col = st.columns([0.045, 0.955], gap="small")
        with nav_col:
            _render_collapsed_nav()
        with content_col:
            _render_current_page()
        return

    nav_col, content_col = st.columns([0.18, 0.82], gap="medium")
    with nav_col:
        _render_expanded_nav()
    with content_col:
        _render_current_page()


def main():
    if not st.session_state.logged_in:
        if st.session_state.get('show_register'):
            register_page()
        else:
            login_page()
    else:
        main_app()


if __name__ == "__main__":
    main()
