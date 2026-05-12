import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO + NV-Reason-CXR-3B + RAG 推理脚本")
    parser.add_argument("--db-path", default=r"E:\biyesheji\knowledge\medical_rag_faiss_db_bge_zh_v1_5")
    parser.add_argument("--reason-model", default=r"E:\NV-Reason-CXR-3B")
    parser.add_argument("--lora-path", default=r"E:\biyesheji\knowledge\nv_reason_cxr_3b_lora_output\final")
    parser.add_argument("--embedding-model", default=r"E:\bge-base-zh-v1.5")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--gpu-memory-limit-gib", type=int, default=20)
    parser.add_argument("--disable-4bit", action="store_true")
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--rebuild-db", action="store_true")
    parser.add_argument("--rebuild-only", action="store_true", help="Only rebuild the FAISS index without loading the reasoning model.")
    parser.add_argument("--papers-root", default=r"C:\Users\junlin3513\Desktop\论文")
    parser.add_argument("--knowledge-root", default=r"E:\biyesheji\knowledge")
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--min-chunk-length", type=int, default=80)
    parser.add_argument("--image-path", default="")
    parser.add_argument("--symptoms-text", default="发热、咳嗽、气促")
    parser.add_argument("--nv-output-file", default="")
    parser.add_argument("--nv-output-text", default="")
    parser.add_argument("--skip-rag-generation", action="store_true")
    parser.add_argument("--pneumonia-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--user-query", default="", help="Optional user question for pneumonia-scope gating.")
    parser.add_argument("--yolo-json", default="")
    parser.add_argument("--yolo-input-file", default="")
    parser.add_argument("--finding-class", default="肺实变")
    parser.add_argument("--finding-location", default="右肺下叶")
    parser.add_argument("--confidence", type=float, default=0.91)
    return parser.parse_args()


PNEUMONIA_SCOPE_KEYWORDS = [
    "肺炎",
    "肺部感染",
    "胸片",
    "胸部x线",
    "胸部x光",
    "胸部ct",
    "xray",
    "x-ray",
    "cxr",
    "chest",
    "pneumonia",
    "consolidation",
    "infiltrate",
    "opacity",
    "磨玻璃",
    "实变",
    "浸润",
    "高密度影",
    "感染",
    "咳嗽",
    "发热",
    "咳痰",
    "气促",
    "呼吸困难",
    "血氧",
    "crp",
    "pct",
    "白细胞",
    "抗感染",
    "抗生素",
    "医学报告",
    "影像报告",
]

OUT_OF_SCOPE_REFUSAL = (
    "抱歉，本系统仅用于肺炎相关的胸部影像检测、肺炎诊断辅助、风险提示、随访建议和中文医学报告生成。"
    "该问题不属于肺炎相关范围，因此不作回答。"
)


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\x00", " ").splitlines()]
    compact = "\n".join(line for line in lines if line)
    return compact.strip()


def chunk_text(text: str, chunk_size: int, chunk_overlap: int, min_chunk_length: int) -> list[str]:
    clean_text = normalize_text(text)
    if len(clean_text) < min_chunk_length:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean_text):
        end = min(start + chunk_size, len(clean_text))
        chunk = clean_text[start:end].strip()
        if len(chunk) >= min_chunk_length:
            chunks.append(chunk)
        if end >= len(clean_text):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def is_relevant_source_file(path: Path, papers_root: Path, knowledge_root: Path) -> bool:
    if path.suffix.lower() == ".jsonl":
        return True
    relative_base = papers_root if papers_root in path.parents or path == papers_root else knowledge_root
    relative_text = str(path.relative_to(relative_base)).lower()
    include_keywords = [
        "论文笔记",
        "肺炎",
        "胸部",
        "xray",
        "x-ray",
        "ct",
        "chest",
        "cxr",
        "chexpert",
        "mimic",
        "影像",
        "报告生成",
        "医学",
        "数据集",
        "radiology",
        "pneumonia",
        "consolidation",
        "guideline",
        "指南",
    ]
    exclude_keywords = [
        "下载状态",
        "下载进度",
        "实时进度",
        "完成总结",
        "完成报告",
        "下载完成报告",
        "完整报告",
        "资源包",
        "论文清单",
        "快速索引",
        "汇总",
        "工作报告",
        "项目计划",
        "最终完成报告",
        "下载说明",
        "batch_download",
        "download_",
        "统计进度",
    ]
    if any(keyword in relative_text for keyword in exclude_keywords):
        return False
    return any(keyword in relative_text for keyword in include_keywords)


def iter_source_files(papers_root: Path, knowledge_root: Path, db_path: Path) -> list[Path]:
    allowed_suffixes = {".md", ".txt", ".jsonl"}
    skipped_dirs = {
        db_path.resolve(),
        (knowledge_root / "medical_rag_faiss_db").resolve(),
        (knowledge_root / "medical_rag_faiss_db_bge_zh_v1_5").resolve(),
        (knowledge_root / "qwen_lora_output").resolve(),
        (knowledge_root / "qwen35_2b_lora_output").resolve(),
        (knowledge_root / "nv_reason_cxr_3b_lora_output").resolve(),
    }
    paths: list[Path] = []
    for root in (papers_root, knowledge_root):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in allowed_suffixes:
                continue
            resolved = path.resolve()
            if any(skipped_dir == resolved or skipped_dir in resolved.parents for skipped_dir in skipped_dirs):
                continue
            if not is_relevant_source_file(path, papers_root, knowledge_root):
                continue
            paths.append(path)
    return sorted(paths)


def parse_jsonl_records(path: Path) -> list[tuple[str, dict[str, str]]]:
    documents: list[tuple[str, dict[str, str]]] = []
    for line_number, raw_line in enumerate(read_text_file(path).splitlines(), start=1):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        sections = []
        for field_name in (
            "instruction",
            "input",
            "output",
            "title",
            "content",
            "question",
            "answer",
            "think",
            "guideline",
            "treatment",
            "caution",
        ):
            value = str(payload.get(field_name, "")).strip()
            if value:
                sections.append(f"{field_name}: {value}")
        text = "\n".join(sections).strip()
        if text:
            documents.append((text, {"source": str(path), "line": str(line_number), "kind": "jsonl"}))
    return documents


def collect_corpus(args: argparse.Namespace) -> tuple[list[str], list[dict[str, str]]]:
    db_path = Path(args.db_path)
    papers_root = Path(args.papers_root)
    knowledge_root = Path(args.knowledge_root)
    source_files = iter_source_files(papers_root, knowledge_root, db_path)
    texts: list[str] = []
    metadatas: list[dict[str, str]] = []
    for source_file in source_files:
        if source_file.suffix.lower() == ".jsonl":
            records = parse_jsonl_records(source_file)
            for text, metadata in records:
                for chunk_index, chunk in enumerate(
                    chunk_text(text, args.chunk_size, args.chunk_overlap, args.min_chunk_length),
                    start=1,
                ):
                    source_name = Path(metadata["source"]).stem
                    texts.append(f"来源标题：{source_name}\n{chunk}")
                    metadatas.append({**metadata, "chunk": str(chunk_index)})
            continue
        file_text = read_text_file(source_file)
        for chunk_index, chunk in enumerate(
            chunk_text(file_text, args.chunk_size, args.chunk_overlap, args.min_chunk_length),
            start=1,
        ):
            texts.append(f"来源标题：{source_file.stem}\n{chunk}")
            metadatas.append({"source": str(source_file), "chunk": str(chunk_index), "kind": source_file.suffix.lower()})
    return texts, metadatas


def load_yolo_findings(args: argparse.Namespace) -> list[dict[str, object]]:
    if args.yolo_input_file:
        content = Path(args.yolo_input_file).read_text(encoding="utf-8")
        data = json.loads(content)
    elif args.yolo_json:
        data = json.loads(args.yolo_json)
    else:
        data = [{"class": args.finding_class, "location": args.finding_location, "confidence": args.confidence}]
    if isinstance(data, dict):
        data = [data]
    findings: list[dict[str, object]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        findings.append(
            {
                "class": str(item.get("class", "未命名病灶")),
                "location": str(item.get("location", "未标注部位")),
                "confidence": float(item.get("confidence", 0.0)),
            }
        )
    return findings


def is_pneumonia_scope_text(text: str) -> bool:
    normalized = str(text or "").lower()
    return any(keyword.lower() in normalized for keyword in PNEUMONIA_SCOPE_KEYWORDS)


def is_pneumonia_scope(args: argparse.Namespace, findings: list[dict[str, object]]) -> bool:
    if not args.pneumonia_only:
        return True
    scope_text_parts = [
        args.user_query,
        args.symptoms_text,
        args.finding_class,
        args.finding_location,
        args.yolo_json,
        args.nv_output_text,
    ]
    for finding in findings:
        scope_text_parts.extend([str(finding.get("class", "")), str(finding.get("location", ""))])
    return is_pneumonia_scope_text(" ".join(scope_text_parts))


def build_detection_summary(findings: list[dict[str, object]]) -> str:
    if not findings:
        return "未提供 YOLO 检测结果。"
    lines = []
    for idx, item in enumerate(findings, start=1):
        lines.append(
            f"{idx}. 病灶类别：{item['class']}；解剖部位：{item['location']}；置信度：{float(item['confidence']):.2f}"
        )
    return "\n".join(lines)


def load_nv_output(args: argparse.Namespace) -> str:
    if args.nv_output_file:
        return read_text_file(Path(args.nv_output_file)).strip()
    return args.nv_output_text.strip()


def parse_nv_sections(text: str) -> dict[str, str]:
    raw = text.strip()
    patterns = {
        "think": [
            r"<think>([\s\S]*?)</think>",
            r"<thinking>([\s\S]*?)</thinking>",
        ],
        "answer": [
            r"<answer>([\s\S]*?)</answer>",
        ],
    }
    sections: dict[str, str] = {"raw": raw, "think": "", "answer": ""}
    for key, regex_list in patterns.items():
        for pattern in regex_list:
            match = re.search(pattern, raw, flags=re.IGNORECASE)
            if match:
                sections[key] = normalize_text(match.group(1))
                break
    if not sections["answer"]:
        stripped = re.sub(r"</?(think|thinking|answer)>", "", raw, flags=re.IGNORECASE)
        sections["answer"] = normalize_text(stripped)
    return sections


def build_retrieval_query(findings: list[dict[str, object]], symptoms_text: str, nv_sections: dict[str, str]) -> str:
    parts: list[str] = []
    for item in findings:
        finding_class = str(item["class"])
        location = str(item["location"])
        parts.extend([finding_class, location])
        if "实变" in finding_class:
            parts.extend(["肺炎", "consolidation", "airspace opacity", "细菌感染"])
        if "磨玻璃" in finding_class:
            parts.extend(["ground glass opacity", "病毒性肺炎", "间质性炎症"])
        if "渗出" in finding_class or "浸润" in finding_class:
            parts.extend(["肺炎", "infiltrate", "炎症"])
    parts.extend(
        [
            symptoms_text,
            nv_sections.get("think", ""),
            nv_sections.get("answer", ""),
            "成人社区获得性肺炎",
            "胸部X线",
            "胸部CT",
            "影像学表现",
            "鉴别诊断",
            "治疗建议",
            "注意事项",
            "随访建议",
            "最新指南",
        ]
    )
    return " ".join(part for part in parts if str(part).strip())


def resolve_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def build_quantization_config(args: argparse.Namespace, compute_dtype: torch.dtype) -> BitsAndBytesConfig | None:
    if not torch.cuda.is_available() or args.disable_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def resolve_device(device_preference: str | None = None) -> str:
    if device_preference:
        return device_preference
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_embeddings(model_path: Path, device: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=str(model_path),
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


def rebuild_vectorstore(args: argparse.Namespace, embeddings: HuggingFaceEmbeddings) -> None:
    db_path = Path(args.db_path)
    texts, metadatas = collect_corpus(args)
    if not texts:
        raise RuntimeError("没有收集到可用于构建向量库的文本。")
    if db_path.exists():
        shutil.rmtree(db_path)
    db_path.mkdir(parents=True, exist_ok=True)
    print(f"开始重建独立 embedding 向量库，共 {len(texts)} 个文本块...")
    vectorstore = FAISS.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas)
    vectorstore.save_local(str(db_path))
    print(f"新向量库已保存到: {db_path}")


def load_reasoning_model(args: argparse.Namespace) -> tuple[object, object]:
    reason_model = Path(args.reason_model)
    lora_path = Path(args.lora_path)
    compute_dtype = resolve_dtype()
    quantization_config = build_quantization_config(args, compute_dtype)
    if args.gpu_only:
        if not torch.cuda.is_available():
            raise RuntimeError("已启用 --gpu-only，但当前环境未检测到 CUDA。")
        device_map = {"": 0}
        max_memory = {0: f"{args.gpu_memory_limit_gib}GiB"}
    else:
        device_map = "auto" if torch.cuda.is_available() else None
        max_memory = {0: f"{args.gpu_memory_limit_gib}GiB", "cpu": "48GiB"} if torch.cuda.is_available() else None

    processor = AutoProcessor.from_pretrained(str(reason_model), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(reason_model),
        device_map=device_map,
        max_memory=max_memory,
        torch_dtype=compute_dtype,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if lora_path.exists():
        model = PeftModel.from_pretrained(model, str(lora_path))
    model.eval()
    return model, processor


def run_reason_model(
    *,
    model: object,
    processor: object,
    prompt: str,
    image_path: str = "",
    max_new_tokens: int = 768,
) -> str:
    image = None
    user_content: list[dict[str, object]] = []
    if image_path.strip():
        image = Image.open(image_path).convert("RGB")
        user_content.append({"type": "image", "image": image})
    user_content.append({"type": "text", "text": prompt})
    messages = [
        {"role": "system", "content": "你是专业、克制、严谨的胸部影像推理助手。"},
        {"role": "user", "content": user_content},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image] if image is not None else None,
        padding=True,
        return_tensors="pt",
    )
    target_device = getattr(model, "device", None)
    if target_device is not None:
        inputs = {key: value.to(target_device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
        )
    input_length = inputs["input_ids"].shape[1]
    output_ids = generated_ids[:, input_length:]
    return processor.batch_decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def build_nv_reason_prompt(yolo_summary: str, symptoms_text: str) -> str:
    return (
        "你只能处理肺炎相关的胸部影像和中文医学报告任务。"
        "如问题不属于肺炎、胸片/胸部CT、肺部感染影像、肺炎风险评估或肺炎报告生成范围，必须拒答。"
        "请结合胸部影像与临床症状进行专业推理。"
        "先输出 <think>...</think>，写出影像征象、解剖位置、肺炎可能性与鉴别思路；"
        "再输出 <answer>...</answer>，给出结构化中文结论。"
        "\n\n请重点覆盖：毛玻璃影、实变影、浸润影、病灶部位、受累范围、是否支持肺炎。"
        f"\n\nYOLO 检测摘要：\n{yolo_summary}"
        f"\n\n患者症状：\n{symptoms_text.strip() or '未提供'}"
    )


def build_rag_generation_prompt(
    *,
    yolo_summary: str,
    symptoms_text: str,
    nv_sections: dict[str, str],
    retrieved_context: str,
) -> str:
    return (
        "你现在处于 YOLO + NV-Reason-CXR-3B + RAG 的后处理阶段。"
        "系统范围仅限肺炎相关的胸部影像检测、诊断辅助、风险提示、随访建议和中文医学报告生成。"
        "如果用户问题不属于该范围，只能中文拒答，不得回答其他日常医学、用药、营养、生活、非肺炎疾病或闲聊问题。"
        "请在不夸大诊断结论的前提下，把已有推理与检索知识整合为最终答复。"
        "输出必须全程使用中文，不得直接复制英文文献句子；英文文献只能被概括为中文证据。"
        "不得输出英文标题、英文摘要、JSON、bbox字段名或工程调试痕迹。"
        "输出必须使用以下中文小节："
        "影像推理、结构化结论、最新指南补充、治疗建议、注意事项。"
        "若文献证据不足，要明确写“需结合临床/实验室检查进一步确认”。"
        f"\n\nYOLO 检测摘要：\n{yolo_summary}"
        f"\n\n患者症状：\n{symptoms_text.strip() or '未提供'}"
        f"\n\nNV 推理 think：\n{nv_sections.get('think', '未提取到 think 段落')}"
        f"\n\nNV 结构化 answer：\n{nv_sections.get('answer', '未提取到 answer 段落')}"
        f"\n\nRAG 检索知识：\n{retrieved_context or '未检索到补充知识'}"
    )


def main() -> None:
    args = parse_args()
    db_path = Path(args.db_path)
    embedding_model_path = Path(args.embedding_model)
    findings = load_yolo_findings(args)
    yolo_summary = build_detection_summary(findings)
    device = resolve_device()

    print(f"当前设备: {device.upper()}")
    print(f"YOLO 结构化结果:\n{yolo_summary}\n")
    print(f"Embedding 模型: {embedding_model_path}")
    print(f"默认推理模型: {args.reason_model}")

    if not is_pneumonia_scope(args, findings):
        print(OUT_OF_SCOPE_REFUSAL)
        return

    if args.rebuild_only:
        if not args.rebuild_db:
            raise ValueError("--rebuild-only 需要同时指定 --rebuild-db。")
        embeddings = build_embeddings(embedding_model_path, device)
        rebuild_vectorstore(args, embeddings)
        return

    model = None
    processor = None
    nv_raw_output = load_nv_output(args)
    if not nv_raw_output:
        model, processor = load_reasoning_model(args)
        nv_prompt = build_nv_reason_prompt(yolo_summary, args.symptoms_text)
        nv_raw_output = run_reason_model(
            model=model,
            processor=processor,
            prompt=nv_prompt,
            image_path=args.image_path,
            max_new_tokens=args.max_new_tokens,
        )
    nv_sections = parse_nv_sections(nv_raw_output)

    embeddings = build_embeddings(embedding_model_path, device)
    if args.rebuild_db:
        rebuild_vectorstore(args, embeddings)
    if not db_path.exists():
        raise FileNotFoundError(f"未找到向量库: {db_path}")
    vectorstore = FAISS.load_local(str(db_path), embeddings, allow_dangerous_deserialization=True)
    retrieval_query = build_retrieval_query(findings, args.symptoms_text, nv_sections)
    docs = vectorstore.similarity_search(retrieval_query, k=args.top_k)
    context = "\n\n".join(doc.page_content.strip() for doc in docs)

    print("\nNV 原始输出:")
    print(nv_raw_output)
    print("\n检索查询:")
    print(retrieval_query)
    print("\n检索到的文献片段:")
    print(context or "未检索到结果")

    if args.skip_rag_generation:
        return

    if model is None or processor is None:
        model, processor = load_reasoning_model(args)

    rag_prompt = build_rag_generation_prompt(
        yolo_summary=yolo_summary,
        symptoms_text=args.symptoms_text,
        nv_sections=nv_sections,
        retrieved_context=context,
    )
    final_answer = run_reason_model(
        model=model,
        processor=processor,
        prompt=rag_prompt,
        image_path="",
        max_new_tokens=args.max_new_tokens,
    )

    print("\nRAG 增强后的最终建议:")
    print(final_answer)


if __name__ == "__main__":
    main()
