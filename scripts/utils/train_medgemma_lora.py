import argparse
import csv
import json
import os
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image, ImageFile
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint


DEFAULT_MODEL_ID = Path(r"E:\medgemma-1.5-4b-it")
DEFAULT_DATA_PATH = Path(r"C:\Users\46523\Desktop\datasets\medical_report_sft_padchest_nlmcxr_curated_v1.jsonl")
DEFAULT_OUTPUT_DIR = Path(r"E:\biyesheji\knowledge\medgemma_report_lora_output")

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MedGemma chest X-ray report LoRA training")
    parser.add_argument("--model-id", default=str(DEFAULT_MODEL_ID))
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--save-strategy", choices=["steps", "epoch"], default="steps")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--resume-mode", choices=["latest", "none"], default="latest")
    parser.add_argument("--resume-checkpoint", default="")
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--dataloader-prefetch-factor", type=int, default=2)
    parser.add_argument("--disable-persistent-workers", action="store_true")
    parser.add_argument("--disable-pin-memory", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gpu-device", type=int, default=0)
    parser.add_argument("--gpu-memory-limit-gib", type=int, default=16)
    parser.add_argument("--cpu-offload-gib", type=int, default=48)
    parser.add_argument("--disable-4bit", action="store_true")
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--include-vision-lora", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--validate-samples", type=int, default=32)
    parser.add_argument("--skip-image-validation", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-isolate-gpu", action="store_true")
    return parser.parse_args()


def build_user_message(instruction: str, input_text: str, symptoms_text: str) -> str:
    parts = [instruction.strip()]
    if input_text.strip():
        parts.append(f"Metadata:\n{input_text.strip()}")
    if symptoms_text.strip():
        parts.append(f"Symptoms:\n{symptoms_text.strip()}")
    return "\n\n".join(item for item in parts if item)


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


def resolve_resume_checkpoint(output_dir: Path, resume_mode: str, explicit_checkpoint: str) -> str | None:
    if explicit_checkpoint:
        checkpoint_path = Path(explicit_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Explicit resume checkpoint not found: {checkpoint_path}")
        return str(checkpoint_path)
    if resume_mode == "none" or not output_dir.exists():
        return None
    return get_last_checkpoint(str(output_dir))


def validate_medgemma_processor(model: Any, processor: Any) -> None:
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("Processor does not expose tokenizer.")
    actual_id = tokenizer.get_added_vocab().get("<image_soft_token>")
    expected_id = int(getattr(model.config, "image_token_index", -1))
    if actual_id != expected_id:
        raise RuntimeError(
            "Local MedGemma tokenizer is inconsistent with model config: "
            f"<image_soft_token> id={actual_id}, expected image_token_index={expected_id}. "
            "Please re-download the tokenizer files from the official MedGemma release before training."
        )


def discover_target_modules(model: Any, include_vision_lora: bool) -> list[str]:
    target_leaf_names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    selected: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        leaf_name = name.rsplit(".", 1)[-1]
        if leaf_name not in target_leaf_names:
            continue
        if name.startswith("model.language_model.layers."):
            selected.append(name)
            continue
        if include_vision_lora and name.startswith("model.vision_tower.vision_model.encoder.layers."):
            selected.append(name)
    if not selected:
        raise RuntimeError("No target modules discovered for LoRA.")
    return selected


def set_acceleration_flags() -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def count_trainable_parameters(model: Any) -> dict[str, int]:
    trainable = 0
    total = 0
    for param in model.parameters():
        param_count = param.numel()
        total += param_count
        if param.requires_grad:
            trainable += param_count
    return {"trainable_parameters": int(trainable), "total_parameters": int(total)}


def resolve_image_path(path_value: str) -> Path:
    raw_path = str(path_value).strip()
    if not raw_path:
        return Path(raw_path)
    path = Path(raw_path)
    if path.exists():
        return path
    normalized = raw_path.replace("/", os.sep).replace("\\", os.sep)
    drive_candidate = Path(normalized)
    if drive_candidate.exists():
        return drive_candidate
    return path


def validate_dataset_samples(dataset: Any, num_samples: int) -> dict[str, Any]:
    checked = 0
    missing_paths: list[str] = []
    for sample in dataset:
        image_path = resolve_image_path(str(sample.get("image_path", "")))
        checked += 1
        if not image_path.exists():
            missing_paths.append(str(image_path))
        if checked >= num_samples:
            break
    return {
        "checked_samples": checked,
        "missing_count": len(missing_paths),
        "missing_examples": missing_paths[:8],
    }


def cuda_memory_snapshot(device_index: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    device = torch.device(f"cuda:{device_index}")
    props = torch.cuda.get_device_properties(device)
    return {
        "device_index": device_index,
        "device_name": torch.cuda.get_device_name(device),
        "allocated_gib": round(torch.cuda.memory_allocated(device) / 1024**3, 3),
        "reserved_gib": round(torch.cuda.memory_reserved(device) / 1024**3, 3),
        "max_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3),
        "max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 3),
        "total_gib": round(props.total_memory / 1024**3, 3),
    }


def configure_cuda_visibility(args: argparse.Namespace) -> int:
    """Return the local CUDA index used inside this process.

    By default we isolate the requested physical GPU with CUDA_VISIBLE_DEVICES.
    This prevents Trainer/Accelerate from silently wrapping the model across
    both cards or moving parts of the graph back to physical GPU0.
    """
    if not args.no_isolate_gpu and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_device)
        return 0
    return args.gpu_device


def detect_model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


class SingleDeviceVisionTrainer(Trainer):
    def __init__(self, *args: Any, target_device: torch.device | None = None, **kwargs: Any) -> None:
        self._target_device = target_device
        super().__init__(*args, **kwargs)

    def _prepare_input(self, data: Any) -> Any:
        if self._target_device is None:
            return super()._prepare_input(data)
        if isinstance(data, torch.Tensor):
            kwargs = {"device": self._target_device}
            if data.is_floating_point():
                kwargs["dtype"] = data.dtype
            return data.to(**kwargs)
        if isinstance(data, dict):
            return type(data)({key: self._prepare_input(value) for key, value in data.items()})
        if isinstance(data, (list, tuple)):
            return type(data)(self._prepare_input(value) for value in data)
        return data

    def _wrap_model(self, model: Any, training: bool = True, dataloader: Any = None) -> Any:
        return model


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return normalize_scalar(value)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def normalize_scalar(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu().item())
        return str(value.detach().cpu().tolist())
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


class TrainingFileLoggerCallback(TrainerCallback):
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.jsonl_path = output_dir / "trainer_log_history.jsonl"
        self.epoch_csv_path = output_dir / "epoch_metrics.csv"
        self.epoch_fieldnames = [
            "timestamp",
            "epoch",
            "global_step",
            "loss",
            "learning_rate",
            "grad_norm",
            "train_loss",
            "train_runtime",
            "train_samples_per_second",
            "train_steps_per_second",
        ]

    def _build_log_record(self, state: Any, logs: dict[str, Any]) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "global_step": int(getattr(state, "global_step", 0)),
            "epoch": float(state.epoch) if getattr(state, "epoch", None) is not None else None,
        }
        for key, value in logs.items():
            record[key] = normalize_scalar(value)
        return record

    def _write_epoch_csv_row(self, row: dict[str, Any]) -> None:
        file_exists = self.epoch_csv_path.exists()
        with self.epoch_csv_path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.epoch_fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow({name: row.get(name) for name in self.epoch_fieldnames})

    def on_log(self, args: TrainingArguments, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs:
            return
        append_jsonl(self.jsonl_path, self._build_log_record(state, logs))

    def on_epoch_end(self, args: TrainingArguments, state: Any, control: Any, **kwargs: Any) -> None:
        latest_log = {}
        for item in reversed(getattr(state, "log_history", [])):
            if isinstance(item, dict):
                latest_log = item
                break
        row = self._build_log_record(state, latest_log)
        self._write_epoch_csv_row(row)


class MultimodalCollator:
    def __init__(self, processor: Any, max_length: int) -> None:
        self.processor = processor
        self.max_length = max_length
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Processor does not expose tokenizer.")
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def _build_messages(self, example: dict[str, Any], image: Image.Image) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        user_message = build_user_message(
            str(example.get("instruction", "")),
            str(example.get("input", "")),
            str(example.get("symptoms", "")),
        )
        user_content: list[dict[str, Any]] = [
            {"type": "image", "image": image},
            {"type": "text", "text": user_message},
        ]
        system_prompt = (
            "你是一名严谨的中文胸部X线医学报告助手。"
            "请生成完整、详细、正式且忠实于影像证据的中文医学综合报告，"
            "需要包含影像所见、印象、病情深度剖析、鉴别诊断提示、风险提示、局限性、临床路径建议和总结。"
            "不得编造未被影像或输入信息支持的确定诊断、病原体或治疗方案。"
        )
        full_messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": list(user_content)},
            {"role": "assistant", "content": [{"type": "text", "text": str(example.get("output", "")).strip()}]},
        ]
        prompt_messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]
        return prompt_messages, full_messages

    def _truncate_sequence_fields(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if "input_ids" not in batch:
            return batch
        seq_length = int(batch["input_ids"].shape[1])
        if seq_length <= self.max_length:
            return batch
        truncated = dict(batch)
        for key, value in batch.items():
            if hasattr(value, "dim") and value.dim() == 2 and value.shape[1] == seq_length:
                truncated[key] = value[:, : self.max_length]
        return truncated

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images: list[Image.Image] = []
        prompt_texts: list[str] = []
        full_texts: list[str] = []
        for feature in features:
            image_path = resolve_image_path(str(feature.get("image_path", "")))
            if not image_path.exists():
                raise FileNotFoundError(f"Training image not found: {image_path}")
            with Image.open(image_path) as image_handle:
                image = image_handle.convert("RGB")
            prompt_messages, full_messages = self._build_messages(feature, image)
            prompt_texts.append(self.processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True))
            full_texts.append(self.processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False))
            images.append(image)
        image_batches = [[image] for image in images]

        prompt_batch = self.processor(
            text=prompt_texts,
            images=image_batches,
            padding=True,
            return_tensors="pt",
        )
        full_batch = self.processor(
            text=full_texts,
            images=image_batches,
            padding=True,
            return_tensors="pt",
        )
        prompt_batch = self._truncate_sequence_fields(prompt_batch)
        full_batch = self._truncate_sequence_fields(full_batch)
        labels = full_batch["input_ids"].clone()
        for index in range(labels.shape[0]):
            prompt_len = int(prompt_batch["attention_mask"][index].sum().item())
            labels[index, :prompt_len] = -100
        labels[full_batch["attention_mask"] == 0] = -100
        labels[labels == self.pad_token_id] = -100
        batch = dict(full_batch)
        batch["labels"] = labels
        return batch


def main() -> None:
    args = parse_args()
    local_gpu_device = configure_cuda_visibility(args)
    set_acceleration_flags()
    if torch.cuda.is_available():
        if local_gpu_device < 0 or local_gpu_device >= torch.cuda.device_count():
            raise ValueError(
                f"Resolved local CUDA device {local_gpu_device} is invalid; available visible CUDA devices: {torch.cuda.device_count()}"
            )
        torch.cuda.set_device(local_gpu_device)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model_id = Path(args.model_id)
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    compute_dtype = resolve_dtype()
    quantization_config = build_quantization_config(args, compute_dtype)
    device_map = None
    max_memory = None
    if args.gpu_only:
        if not torch.cuda.is_available():
            raise RuntimeError("--gpu-only was set but CUDA is not available.")
        device_map = {"": local_gpu_device}
        max_memory = {local_gpu_device: f"{args.gpu_memory_limit_gib}GiB"}
    elif torch.cuda.is_available():
        device_map = "auto"
        max_memory = {local_gpu_device: f"{args.gpu_memory_limit_gib}GiB", "cpu": f"{args.cpu_offload_gib}GiB"}

    processor = AutoProcessor.from_pretrained(str(model_id), local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_id),
        local_files_only=True,
        trust_remote_code=True,
        dtype=compute_dtype,
        device_map=device_map,
        max_memory=max_memory,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
    )
    print(json.dumps({"cuda_after_model_load": cuda_memory_snapshot(local_gpu_device)}, ensure_ascii=False))
    validate_medgemma_processor(model, processor)
    model.config.use_cache = False

    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    target_modules = discover_target_modules(model, include_vision_lora=args.include_vision_lora)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset("json", data_files=str(data_path), split="train")
    if args.limit_samples and args.limit_samples > 0:
        dataset = dataset.select(range(min(int(args.limit_samples), len(dataset))))
    if args.smoke_test and args.max_steps < 1:
        args.max_steps = 1
    if args.smoke_test and not args.limit_samples:
        dataset = dataset.select(range(min(8, len(dataset))))
    if not args.skip_image_validation:
        validation_report = validate_dataset_samples(dataset, min(max(args.validate_samples, 1), len(dataset)))
        print(json.dumps({"dataset_image_validation": validation_report}, ensure_ascii=False, indent=2))
        if validation_report["missing_count"] > 0:
            raise FileNotFoundError(
                "Training dataset contains image paths that are not reachable on this machine. "
                f"First missing examples: {validation_report['missing_examples']}"
            )
    collator = MultimodalCollator(processor=processor, max_length=args.max_length)

    bf16 = compute_dtype == torch.bfloat16 and torch.cuda.is_available()
    fp16 = compute_dtype == torch.float16 and torch.cuda.is_available()
    optim_name = "paged_adamw_8bit" if quantization_config is not None else "adamw_torch"
    save_strategy = "epoch" if args.save_every_epoch else args.save_strategy
    dataloader_num_workers = max(int(args.dataloader_num_workers), 0)
    use_pin_memory = torch.cuda.is_available() and not args.disable_pin_memory
    use_persistent_workers = dataloader_num_workers > 0 and not args.disable_persistent_workers
    prefetch_factor = max(int(args.dataloader_prefetch_factor), 2) if dataloader_num_workers > 0 else None

    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_id": str(model_id),
        "data_path": str(data_path),
        "output_dir": str(output_dir),
        "dataset_size": len(dataset),
        "gpu_device_physical": args.gpu_device,
        "gpu_device_local": local_gpu_device,
        "max_memory": max_memory,
        "compute_dtype": str(compute_dtype),
        "quantization": "4bit" if quantization_config is not None else "none",
        "save_strategy": save_strategy,
        "args": vars(args),
        "parameter_stats": count_trainable_parameters(model),
        "target_module_count": len(target_modules),
        "target_modules_preview": target_modules[:24],
    }
    write_json(output_dir / "run_config.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy=save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=bf16,
        fp16=fp16,
        optim=optim_name,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=dataloader_num_workers,
        dataloader_prefetch_factor=prefetch_factor,
        dataloader_pin_memory=use_pin_memory,
        dataloader_persistent_workers=use_persistent_workers,
        remove_unused_columns=False,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        seed=args.seed,
        data_seed=args.seed,
    )

    model_device = detect_model_device(model)
    trainer = SingleDeviceVisionTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        target_device=model_device,
    )
    trainer.is_model_parallel = True
    trainer.args._n_gpu = 1
    trainer.add_callback(TrainingFileLoggerCallback(output_dir))

    resume_from_checkpoint = resolve_resume_checkpoint(output_dir, args.resume_mode, args.resume_checkpoint)
    if resume_from_checkpoint:
        print(f"Resuming from checkpoint: {resume_from_checkpoint}")
    else:
        print("Starting training from current configuration.")

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    print(json.dumps({"cuda_after_train": cuda_memory_snapshot(local_gpu_device)}, ensure_ascii=False))
    trainer.save_state()

    train_metrics = {key: normalize_scalar(value) for key, value in train_result.metrics.items()}
    write_json(
        output_dir / "train_result_metrics.json",
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "resume_from_checkpoint": resume_from_checkpoint,
            "metrics": train_metrics,
            "final_global_step": int(trainer.state.global_step),
            "final_epoch": float(trainer.state.epoch) if trainer.state.epoch is not None else None,
        },
    )
    if hasattr(trainer.state, "to_dict"):
        trainer_state_payload = trainer.state.to_dict()
    else:
        trainer_state_payload = to_jsonable(trainer.state)
    write_json(output_dir / "trainer_state_snapshot.json", trainer_state_payload)

    final_save_path = output_dir / "final"
    trainer.model.save_pretrained(str(final_save_path))
    processor.save_pretrained(str(final_save_path))
    print(f"Training complete. LoRA saved to: {final_save_path}")
    print(f"JSONL log: {output_dir / 'trainer_log_history.jsonl'}")
    print(f"Epoch CSV: {output_dir / 'epoch_metrics.csv'}")


if __name__ == "__main__":
    main()
