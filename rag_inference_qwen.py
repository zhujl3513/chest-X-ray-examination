import argparse
import json
from pathlib import Path

import faiss
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO + RAG + Qwen 诊断报告推理脚本")
    parser.add_argument("--db-path", default=r"E:\biyesheji\knowledge\medical_rag_faiss_db")
    parser.add_argument("--generator-model", default=r"E:\Qwen3.5-2B")
    parser.add_argument("--lora-path", default=r"E:\biyesheji\knowledge\qwen35_2b_lora_output\final")
    parser.add_argument("--embedding-model", default="")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-limit-gib", type=int, default=7)
    parser.add_argument("--disable-4bit", action="store_true")
    parser.add_argument("--yolo-json", default="")
    parser.add_argument("--yolo-input-file", default="")
    parser.add_argument("--finding-class", default="肺实变")
    parser.add_argument("--finding-location", default="右肺下叶")
    parser.add_argument("--confidence", type=float, default=0.91)
    return parser.parse_args()


def read_config_hidden_size(model_path: Path) -> int | None:
    config_path = model_path / "config.json"
    if not config_path.exists():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and isinstance(text_config.get("hidden_size"), int):
        return int(text_config["hidden_size"])
    if isinstance(config.get("hidden_size"), int):
        return int(config["hidden_size"])
    return None


def read_faiss_dim(db_path: Path) -> int:
    index_path = db_path / "index.faiss"
    return int(faiss.read_index(str(index_path)).d)


def resolve_embedding_model(args: argparse.Namespace, faiss_dim: int) -> tuple[Path, bool]:
    if args.embedding_model:
        return Path(args.embedding_model), False
    candidates = [
        Path(r"E:\bge-base-zh-v1.5"),
        Path(r"E:\m3e-base"),
        Path(r"E:\corom-base"),
        Path(r"E:\nlp_corom_sentence-embedding_chinese-base"),
    ]
    for candidate in candidates:
        if candidate.exists() and read_config_hidden_size(candidate) == faiss_dim:
            return candidate, False
    return Path(r"E:\Qwen3.5-0.8B"), True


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


def build_detection_summary(findings: list[dict[str, object]]) -> str:
    lines = []
    for idx, item in enumerate(findings, start=1):
        lines.append(
            f"{idx}. 病灶类别：{item['class']}；解剖部位：{item['location']}；置信度：{float(item['confidence']):.2f}"
        )
    return "\n".join(lines)


def build_retrieval_query(findings: list[dict[str, object]]) -> str:
    parts = []
    for item in findings:
        parts.append(str(item["class"]))
        parts.append(str(item["location"]))
    parts.extend(["胸部X线", "影像学表现", "鉴别诊断", "随访建议"])
    return " ".join(part for part in parts if part.strip())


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


def main() -> None:
    args = parse_args()
    db_path = Path(args.db_path)
    findings = load_yolo_findings(args)
    yolo_summary = build_detection_summary(findings)
    retrieval_query = build_retrieval_query(findings)
    faiss_dim = read_faiss_dim(db_path)
    embedding_model_path, legacy_fallback = resolve_embedding_model(args, faiss_dim)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"当前设备: {device.upper()}")
    print(f"YOLO 结构化结果:\n{yolo_summary}\n")
    print(f"向量库维度: {faiss_dim}")
    print(f"Embedding 模型: {embedding_model_path}")
    if legacy_fallback:
        print("当前向量库与本地独立 embedding 维度不匹配，已回退到兼容的旧 embedding 模型。")

    embeddings = HuggingFaceEmbeddings(
        model_name=str(embedding_model_path),
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(str(db_path), embeddings, allow_dangerous_deserialization=True)
    docs = vectorstore.similarity_search(retrieval_query, k=args.top_k)
    context = "\n\n".join(doc.page_content.strip() for doc in docs)

    prompt = (
        "你是医学影像辅助诊断助手。请基于结构化检测结果和检索到的文献知识，"
        "生成一份中文初步影像学诊断建议。输出需包含：影像所见、初步判断、鉴别方向、下一步建议。"
        f"\n\n结构化检测结果：\n{yolo_summary}\n\n检索知识：\n{context}"
    )

    generator_model = Path(args.generator_model)
    lora_path = Path(args.lora_path)
    compute_dtype = resolve_dtype()
    quantization_config = build_quantization_config(args, compute_dtype)
    device_map = "auto" if torch.cuda.is_available() else None
    max_memory = None
    if torch.cuda.is_available():
        max_memory = {0: f"{args.gpu_memory_limit_gib}GiB", "cpu": "48GiB"}

    tokenizer = AutoTokenizer.from_pretrained(str(generator_model), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        str(generator_model),
        device_map=device_map,
        max_memory=max_memory,
        torch_dtype=compute_dtype,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if lora_path.exists():
        model = PeftModel.from_pretrained(base_model, str(lora_path))
    else:
        model = base_model
    model.eval()

    messages = [
        {"role": "system", "content": "你是专业、克制、严谨的胸部影像医学助手。"},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt")
    target_device = getattr(model, "device", None)
    if target_device is not None:
        inputs = {key: value.to(target_device) for key, value in inputs.items()}

    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        temperature=0.3,
        top_p=0.9,
        do_sample=False,
        repetition_penalty=1.05,
    )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
    final_answer = response.replace("<|im_end|>", "").strip()

    print("检索查询:")
    print(retrieval_query)
    print("\n检索到的文献片段:")
    print(context)
    print("\n生成的诊断建议:")
    print(final_answer)


if __name__ == "__main__":
    main()
