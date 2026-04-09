import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3.5-2B LoRA 微调脚本")
    parser.add_argument("--model-id", default=r"E:\Qwen3.5-2B")
    parser.add_argument("--data-path", default=r"E:\biyesheji\knowledge\medical_sft_data.jsonl")
    parser.add_argument("--output-dir", default=r"E:\biyesheji\knowledge\qwen35_2b_lora_output")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gpu-memory-limit-gib", type=int, default=7)
    parser.add_argument("--cpu-offload-gib", type=int, default=48)
    parser.add_argument("--resume-mode", choices=["latest", "none"], default="latest")
    parser.add_argument("--disable-4bit", action="store_true")
    return parser.parse_args()


def build_user_message(instruction: str, input_text: str) -> str:
    if input_text.strip():
        return f"{instruction.strip()}\n\n补充信息：\n{input_text.strip()}"
    return instruction.strip()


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


def resolve_resume_checkpoint(output_dir: Path, resume_mode: str) -> str | None:
    if resume_mode == "none" or not output_dir.exists():
        return None
    return get_last_checkpoint(str(output_dir))


def main() -> None:
    args = parse_args()
    model_id = Path(args.model_id)
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    compute_dtype = resolve_dtype()
    quantization_config = build_quantization_config(args, compute_dtype)
    device_map = "auto" if torch.cuda.is_available() else None
    max_memory = None
    if torch.cuda.is_available():
        max_memory = {0: f"{args.gpu_memory_limit_gib}GiB", "cpu": f"{args.cpu_offload_gib}GiB"}

    print(f"基础模型: {model_id}")
    print(f"训练数据: {data_path}")
    print(f"输出目录: {output_dir}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        print(f"当前空闲显存: {free_bytes / 1024 ** 3:.2f} GiB / 总显存: {total_bytes / 1024 ** 3:.2f} GiB")
    print(f"使用 4bit: {quantization_config is not None}")
    print(f"单进程显存上限: {args.gpu_memory_limit_gib} GiB")

    tokenizer = AutoTokenizer.from_pretrained(str(model_id), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        str(model_id),
        device_map=device_map,
        max_memory=max_memory,
        torch_dtype=compute_dtype,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)

    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=str(data_path), split="train")

    def process_func(example: dict[str, str]) -> dict[str, list[int]]:
        user_message = build_user_message(example.get("instruction", ""), example.get("input", ""))
        messages = [
            {"role": "system", "content": "你是一个严谨的中文医疗助手。回答需专业、克制、清晰，不夸大诊断结论。"},
            {"role": "user", "content": user_message},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(
            example.get("output", "").strip(),
            add_special_tokens=False,
            truncation=True,
            max_length=max(args.max_length - len(prompt_ids) - 1, 1),
        )["input_ids"]
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        input_ids = (prompt_ids + answer_ids + [eos_id])[: args.max_length]
        labels = ([-100] * len(prompt_ids) + answer_ids + [eos_id])[: args.max_length]
        attention_mask = [1] * len(input_ids)
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

    tokenized_dataset = dataset.map(process_func, remove_columns=dataset.column_names)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, pad_to_multiple_of=8, return_tensors="pt")

    bf16 = compute_dtype == torch.bfloat16 and torch.cuda.is_available()
    fp16 = compute_dtype == torch.float16 and torch.cuda.is_available()
    optim_name = "paged_adamw_8bit" if quantization_config is not None else "adamw_torch"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=bf16,
        fp16=fp16,
        optim=optim_name,
        report_to="none",
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=collator,
    )

    resume_from_checkpoint = resolve_resume_checkpoint(output_dir, args.resume_mode)
    if resume_from_checkpoint:
        print(f"找到断点，继续训练: {resume_from_checkpoint}")
    else:
        print("未找到可用断点，将从当前配置启动训练。")

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    final_save_path = output_dir / "final"
    trainer.model.save_pretrained(str(final_save_path))
    tokenizer.save_pretrained(str(final_save_path))
    print(f"训练完成，LoRA 已保存到: {final_save_path}")


if __name__ == "__main__":
    main()
