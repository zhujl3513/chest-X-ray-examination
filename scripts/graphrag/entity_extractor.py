"""
实体关系抽取模块: LLM驱动的三元组提取 + 去重对齐
使用Qwen3.5-4B批量读取chunk, 抽取医学术语实体和关系
"""
import json, os, sys, re, time, hashlib, warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

warnings.filterwarnings("ignore")

LLM_PATH = Path(r"E:\Qwen3.5-4B")
CHUNKS_FILE = Path(r"E:\biyesheji\knowledge\graphrag_chunks\all_chunks.jsonl")
OUTPUT_TRIPLES = Path(r"E:\biyesheji\knowledge\graphrag_triples.jsonl")
GPU_DEVICE = "cuda:1"
MAX_NEW_TOKENS = 512
BATCH_CHUNKS = 5
CHUNK_TEXT_LIMIT = 800
MAX_CHUNKS_PER_RUN = 2000
LLM_WORKERS = 1


ENTITY_ALIAS_MAP = {
    "qwen3": "Qwen3", "qwen": "Qwen", "阿里": "阿里巴巴",
    "阿里云": "阿里巴巴", "aliyun": "阿里巴巴",
    "新冠肺炎": "COVID-19", "covid-19": "COVID-19", "covid19": "COVID-19",
    "新型冠状病毒": "COVID-19", "新冠": "COVID-19",
    "ct": "CT", "ct扫描": "CT", "x光": "X线", "x射线": "X线",
    "核磁共振": "MRI", "mri": "MRI",
    "卷积神经网络": "CNN", "cnn": "CNN",
    "transformer": "Transformer",
}


EXTRACTION_PROMPT = """你是一个医学知识图谱构建助手。请从以下文本中提取所有医学相关的实体和关系, 输出为JSON格式的三元组列表。

规则:
1. 实体类型: 疾病(Disease)、症状(Symptom)、检查(Examination)、药物(Drug)、解剖部位(Anatomy)、治疗方法(Treatment)、模型/算法(Model)、数据集(Dataset)、指标(Metric)
2. 关系类型: 导致(causes)、表现为(manifests_as)、诊断用(diagnosed_by)、治疗用(treated_by)、位于(located_in)、属于(subclass_of)、优于(outperforms)、训练自(trained_on)、评估指标(measured_by)
3. 只输出有明确文本依据的三元组, 不要臆造
4. 每个chunk最多提取3个三元组

输出格式:
```json
[
  {"head": "实体名", "head_type": "Disease", "relation": "causes", "tail": "实体名", "tail_type": "Symptom", "evidence": "原文片段"},
  ...
]
```

待提取文本:
{text}

请只输出JSON数组, 不要加其他文字:"""


def _safe_attn_implementation() -> str:
    """检测可用的attention实现, 优先flash_attention_2否则回退sdpa"""
    try:
        import flash_attn
        return "flash_attention_2"
    except ImportError:
        pass
    if hasattr(torch.backends.cuda, "flash_sdp_enabled"):
        return "sdpa"
    return "eager"


def load_llm(device: str = GPU_DEVICE):
    print(f"[LLM] 加载 Qwen3.5-4B → {device}")
    attn = _safe_attn_implementation()
    print(f"[LLM] attention实现: {attn}")

    tokenizer = AutoTokenizer.from_pretrained(str(LLM_PATH), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(LLM_PATH),
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=device,
        attn_implementation=attn,
    )
    model.eval()
    return model, tokenizer


def normalize_entity(name: str) -> str:
    lower = name.strip().lower()
    if lower in ENTITY_ALIAS_MAP:
        return ENTITY_ALIAS_MAP[lower]
    return name.strip()


def extract_triples_batch(model, tokenizer, chunk_texts: List[str]) -> List[dict]:
    """LLM批量抽取: 将多个chunk的截断文本合并为一次调用"""
    snippets = []
    for i, t in enumerate(chunk_texts):
        t = t.strip()
        if len(t) > CHUNK_TEXT_LIMIT:
            t = t[:CHUNK_TEXT_LIMIT]
        snippets.append(f"[Chunk {i+1}]\n{t}")

    combined = "\n\n---\n\n".join(snippets)
    max_input = 3500
    if len(combined) > max_input:
        combined = combined[:max_input]

    prompt = EXTRACTION_PROMPT.replace("{text}", combined)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.1,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    try:
        json_match = re.search(r'\[.*\]', response, re.DOTALL)
        if json_match:
            triples = json.loads(json_match.group())
        else:
            triples = []
    except json.JSONDecodeError:
        triples = []

    cleaned = []
    for t in triples:
        if isinstance(t, dict) and "head" in t and "relation" in t and "tail" in t:
            h = normalize_entity(str(t["head"]))
            tl = normalize_entity(str(t["tail"]))
            if len(h) < 3 or len(tl) < 3 or h == tl:
                continue
            t["head"] = h
            t["tail"] = tl
            cleaned.append(t)
    return cleaned


def run_extraction(limit: int = MAX_CHUNKS_PER_RUN):
    if not CHUNKS_FILE.exists():
        print(f"[错误] chunk文件不存在: {CHUNKS_FILE}")
        return

    chunks = []
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    print(f"[抽取] 处理 {len(chunks)} 个chunk, 每批 {BATCH_CHUNKS} 个")
    model, tokenizer = load_llm()
    all_triples = []
    triple_hash_set = set()

    os.makedirs(OUTPUT_TRIPLES.parent, exist_ok=True)
    with open(OUTPUT_TRIPLES, "w", encoding="utf-8") as f:
        for i in tqdm(range(0, len(chunks), BATCH_CHUNKS), desc="LLM抽取三元组"):
            batch_texts = [c["text"] for c in chunks[i:i + BATCH_CHUNKS]]
            try:
                triples = extract_triples_batch(model, tokenizer, batch_texts)
                for t in triples:
                    hid = hashlib.md5(
                        f"{t['head']}|{t['relation']}|{t['tail']}".encode()
                    ).hexdigest()
                    if hid in triple_hash_set:
                        continue
                    triple_hash_set.add(hid)
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
                    all_triples.append(t)
            except Exception as e:
                tqdm.write(f"[LLM错误] batch {i}: {str(e)[:120]}")
            time.sleep(0.1)

    del model, tokenizer
    torch.cuda.empty_cache()

    print(f"[抽取完成] 去重后三元组: {len(all_triples)} → {OUTPUT_TRIPLES}")
    return all_triples


if __name__ == "__main__":
    run_extraction()