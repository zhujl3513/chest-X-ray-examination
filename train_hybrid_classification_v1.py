from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from torch import Tensor
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

yaml: Any = importlib.import_module("yaml")
PROJECT_ROOT = Path(__file__).resolve().parent
MEMORY_PATH = PROJECT_ROOT / "记忆.md"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _configure_console_output() -> None:
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def _write_csv_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _hash_config(config: dict[str, Any]) -> str:
    raw = json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _format_duration(seconds: float | None) -> str | None:
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return None
    total_seconds = int(round(float(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _emit_batch_progress(
    *,
    phase: str,
    epoch: int,
    total_epochs: int,
    batch_index: int,
    total_batches: int,
    batch_loss: float,
    processed_samples: int,
    total_samples: int,
    start_time: float,
) -> None:
    elapsed_seconds = max(time.perf_counter() - start_time, 1e-9)
    samples_per_second = processed_samples / elapsed_seconds
    batches_per_second = batch_index / elapsed_seconds
    remaining_batches = max(total_batches - batch_index, 0)
    eta_seconds = remaining_batches / batches_per_second if batches_per_second > 0 else None
    progress = processed_samples / max(total_samples, 1)
    print(
        json.dumps(
            {
                "stage": "hybrid_batch_progress",
                "phase": phase,
                "epoch": epoch,
                "epochs": total_epochs,
                "batch": batch_index,
                "batches": total_batches,
                "batch_loss": round(float(batch_loss), 6),
                "processed_samples": int(processed_samples),
                "total_samples": int(total_samples),
                "progress": round(progress, 6),
                "samples_per_second": round(samples_per_second, 2),
                "elapsed": _format_duration(elapsed_seconds),
                "eta": _format_duration(eta_seconds),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def _memory_template() -> str:
    return """# 训练记忆

## 使用约定
- 每次运行训练前，先读取本文件，再开始新的实验。
- 每次训练开始和结束后，都要把关键信息写回这里。
- 每次训练记录同步保存到本地 git 仓库，只跟踪文本记录，不跟踪大体积权重文件。

## 当前状态
- 项目目录：E:\\biyesheji
- 数据集：E:\\biyesheji\\datasets\\yolo_detection_dataset_v1\\data.yaml
- 当前基座模型：E:\\biyesheji\\models\\yolo26\\yolo26l.pt
- 历史 runs 已丢失，当前改为从预训练基座重新训练并保留可追溯记录。

## 已完成工作
- 重建 train_yolo_detection_v1.py
- 修复控制台 UTF-8 与 ASCII 进度条
- 加入训练 manifest 与 summary 记录
- 重新建立 E:\\biyesheji\\runs 目录

## 训练记录
"""


def _ensure_memory_file() -> None:
    if not MEMORY_PATH.exists():
        _write_text(MEMORY_PATH, _memory_template())


def _read_memory_text() -> str:
    _ensure_memory_file()
    text = MEMORY_PATH.read_text(encoding="utf-8")
    print(
        json.dumps(
            {
                "stage": "load_memory",
                "memory_file": str(MEMORY_PATH),
                "memory_chars": len(text),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return text


def _append_memory_entry(
    *,
    config: dict[str, Any],
    stage: str,
    save_dir: Path,
    summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    _ensure_memory_file()
    lines = [
        f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {stage}",
        f"- run_name: {config['name']}",
        f"- save_dir: {save_dir}",
        f"- mode: {config['mode']}",
        f"- arch: resnet50+eca+vit_b16",
        f"- data_yaml: {config['data_yaml']}",
        f"- epochs/imgsz/batch: {config['epochs']} / {config['imgsz']} / {config['batch']}",
        f"- lr0/weight_decay: {config['lr0']} / {config['weight_decay']}",
        f"- threshold: {config['threshold']}",
    ]
    if summary is not None:
        lines.append(f"- selection_score: {summary.get('selection_score')}")
        lines.append(f"- val_macro_f1: {summary.get('val_macro_f1')}")
        lines.append(f"- val_macro_auc: {summary.get('val_macro_auc')}")
        lines.append(f"- test_macro_f1: {summary.get('test_macro_f1')}")
        lines.append(f"- best_path: {summary.get('best_path')}")
    if error:
        lines.append(f"- error: {error}")
    with MEMORY_PATH.open("a", encoding="utf-8") as file:
        file.write("\n" + "\n".join(lines) + "\n")


def _run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"git {' '.join(args)} failed")
    return result


def _ensure_local_git_repo(project_root: Path) -> None:
    if not (project_root / ".git").exists():
        _run_git(["init"], cwd=project_root)
    _run_git(["config", "user.name", "biyesheji-local"], cwd=project_root)
    _run_git(["config", "user.email", "local@biyesheji.local"], cwd=project_root)


def _git_commit_training_record(*, config: dict[str, Any], save_dir: Path, stage: str) -> None:
    _ensure_local_git_repo(PROJECT_ROOT)
    tracked_paths = [
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / "train_hybrid_classification_v1.py",
        MEMORY_PATH,
        save_dir / "config_snapshot.json",
        save_dir / "classical_model_summary.json",
        save_dir / "experiment_manifest.json",
        save_dir / "experiment_summary.json",
        save_dir / "history.csv",
        save_dir / "label_metrics.json",
    ]
    existing_paths = [path for path in tracked_paths if path.exists()]
    if not existing_paths:
        return
    rel_paths = [str(path.relative_to(PROJECT_ROOT)) for path in existing_paths]
    _run_git(["add", "-f", "--", *rel_paths], cwd=PROJECT_ROOT)
    status = _run_git(["status", "--short", "--", *rel_paths], cwd=PROJECT_ROOT, check=False)
    if not status.stdout.strip():
        return
    _run_git(["commit", "-m", f"train-record: {config['name']} {stage}"], cwd=PROJECT_ROOT)


def _str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.lower() in {"1", "true", "yes", "y", "on"}


def _parse_csv_list(raw: str | None) -> list[str]:
    if raw is None:
        return []
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return [item for item in values if item.lower() not in {"none", "off", "false"}]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _resolve_device(target: str) -> torch.device:
    if target == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(target)


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"配置文件格式错误: {path}")
    return payload


def _resolve_split_dir(root: Path, split_value: str) -> Path:
    split_path = Path(split_value)
    return split_path if split_path.is_absolute() else root / split_path


def _resolve_label_dir(image_dir: Path) -> Path:
    parts = list(image_dir.parts)
    if "images" in parts:
        index = parts.index("images")
        return Path(*parts[:index], "labels", *parts[index + 1 :])
    return image_dir.parent / "labels" / image_dir.name


def _load_detection_spec(data_yaml: Path) -> dict[str, Any]:
    payload = _read_yaml(data_yaml)
    dataset_root = Path(payload["path"])
    names = payload.get("names", [])
    if isinstance(names, dict):
        ordered = [name for _, name in sorted((int(key), value) for key, value in names.items())]
    else:
        ordered = list(names)
    splits = {}
    for split_name in ("train", "val", "test"):
        split_value = payload.get(split_name)
        if not split_value:
            continue
        image_dir = _resolve_split_dir(dataset_root, str(split_value))
        if image_dir.suffix.lower() == ".txt":
            raise ValueError(f"当前脚本暂不支持 txt 列表形式的 split: {image_dir}")
        label_dir = _resolve_label_dir(image_dir)
        splits[split_name] = {"images": image_dir, "labels": label_dir}
    return {
        "data_yaml": str(data_yaml),
        "dataset_root": str(dataset_root),
        "class_names": ordered,
        "num_classes": len(ordered),
        "splits": splits,
    }


@dataclass
class SampleRecord:
    image_path: Path
    label_path: Path


class YoloDetectionAsMultilabelDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        image_dir: Path,
        label_dir: Path,
        class_names: list[str],
        transform: transforms.Compose,
        limit: int | None = None,
    ) -> None:
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.transform = transform
        self.samples = self._collect_samples(limit)
        self.targets = [self._load_target(sample.label_path) for sample in self.samples]

    def _collect_samples(self, limit: int | None) -> list[SampleRecord]:
        image_paths = sorted(path for path in self.image_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        if limit is not None:
            image_paths = image_paths[:limit]
        samples: list[SampleRecord] = []
        for image_path in image_paths:
            label_path = self.label_dir / image_path.relative_to(self.image_dir)
            label_path = label_path.with_suffix(".txt")
            samples.append(SampleRecord(image_path=image_path, label_path=label_path))
        if not samples:
            raise FileNotFoundError(f"未在 {self.image_dir} 中找到可用图像")
        return samples

    def _load_target(self, label_path: Path) -> Tensor:
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        if not label_path.exists():
            return target
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for line in lines:
            parts = line.split()
            try:
                class_index = int(float(parts[0]))
            except Exception:
                continue
            if 0 <= class_index < self.num_classes:
                target[class_index] = 1.0
        return target

    def positive_counts(self) -> Tensor:
        stacked = torch.stack(self.targets, dim=0)
        return stacked.sum(dim=0)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        return self.transform(image), self.targets[index].clone()


def _build_train_transform(imgsz: int) -> transforms.Compose:
    resize_size = max(imgsz + 32, int(imgsz * 1.1))
    return transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.RandomResizedCrop(imgsz, scale=(0.88, 1.0)),
            transforms.RandomHorizontalFlip(p=0.1),
            transforms.RandomRotation(degrees=4),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _build_eval_transform(imgsz: int) -> transforms.Compose:
    resize_size = max(imgsz + 32, int(imgsz * 1.1))
    return transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _resolve_weights(enum_name: str, pretrained: bool) -> Any | None:
    if not pretrained:
        return None
    enum = getattr(models, enum_name, None)
    if enum is None:
        return None
    return getattr(enum, "DEFAULT", None)


class ECABlock(nn.Module):
    def __init__(self, channels: int, gamma: int = 2, bias: int = 1) -> None:
        super().__init__()
        kernel_size = int(abs((np.log2(channels) + bias) / gamma))
        kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        kernel_size = max(3, kernel_size)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.activation = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.activation(y.transpose(-1, -2).unsqueeze(-1))
        return x * y.expand_as(x)


class ResNet50ECAEncoder(nn.Module):
    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        weights = _resolve_weights("ResNet50_Weights", pretrained)
        try:
            backbone = models.resnet50(weights=weights)
            self.using_pretrained = weights is not None
        except Exception:
            backbone = models.resnet50(weights=None)
            self.using_pretrained = False
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.eca = ECABlock(2048)
        self.pool = backbone.avgpool
        self.out_dim = backbone.fc.in_features

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.eca(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class HybridTeacherModel(nn.Module):
    def __init__(self, num_classes: int, imgsz: int, dropout: float, pretrained: bool) -> None:
        super().__init__()
        self.resnet = ResNet50ECAEncoder(pretrained=pretrained)
        vit_weights = _resolve_weights("ViT_B_16_Weights", pretrained)
        try:
            self.vit = models.vit_b_16(weights=vit_weights, image_size=imgsz)
            self.using_pretrained_vit = vit_weights is not None
        except Exception:
            self.vit = models.vit_b_16(weights=None, image_size=imgsz)
            self.using_pretrained_vit = False
        self.vit_dim = 768
        self.vit.heads = nn.Identity()
        fusion_dim = self.resnet.out_dim + self.vit_dim
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def encode_features(self, x: Tensor) -> Tensor:
        resnet_features = self.resnet(x)
        vit_features = self.vit(x)
        return torch.cat([resnet_features, vit_features], dim=1)

    def forward_head(self, features: Tensor) -> Tensor:
        return self.fusion(features)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_head(self.encode_features(x))


class LightweightStudentModel(nn.Module):
    def __init__(self, num_classes: int, dropout: float, pretrained: bool) -> None:
        super().__init__()
        weights = _resolve_weights("MobileNet_V3_Large_Weights", pretrained)
        try:
            backbone = models.mobilenet_v3_large(weights=weights)
            self.using_pretrained = weights is not None
        except Exception:
            backbone = models.mobilenet_v3_large(weights=None)
            self.using_pretrained = False
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(960),
            nn.Linear(960, 256),
            nn.Hardswish(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def _safe_mean(values: list[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def _compute_multilabel_metrics_from_probabilities(
    probabilities: np.ndarray,
    truth: np.ndarray,
    threshold: float,
    class_names: list[str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    predictions = (probabilities >= threshold).astype(np.int32)
    metrics: dict[str, float] = {
        "label_accuracy": float((predictions == truth).mean()),
        "exact_match": float(np.all(predictions == truth, axis=1).mean()),
        "macro_f1": float(f1_score(truth, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(truth, predictions, average="micro", zero_division=0)),
    }
    auc_values: list[float] = []
    ap_values: list[float] = []
    label_metrics: dict[str, dict[str, float]] = {}
    for class_index, class_name in enumerate(class_names):
        y_true = truth[:, class_index]
        y_score = probabilities[:, class_index]
        y_pred = predictions[:, class_index]
        class_result = {
            "positive_ratio": float(y_true.mean()),
            "label_accuracy": float((y_true == y_pred).mean()),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }
        if len(np.unique(y_true)) > 1:
            class_result["auc"] = float(roc_auc_score(y_true, y_score))
            class_result["average_precision"] = float(average_precision_score(y_true, y_score))
            auc_values.append(class_result["auc"])
            ap_values.append(class_result["average_precision"])
        label_metrics[class_name] = class_result
    metrics["macro_auc"] = _safe_mean(auc_values)
    metrics["mAP"] = _safe_mean(ap_values)
    metrics["selection_score"] = float(
        0.45 * metrics["mAP"] + 0.35 * metrics["macro_auc"] + 0.20 * metrics["macro_f1"]
    )
    return metrics, label_metrics


def _compute_multilabel_metrics(
    logits: Tensor,
    targets: Tensor,
    threshold: float,
    class_names: list[str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    probabilities = torch.sigmoid(logits).cpu().numpy()
    truth = targets.cpu().numpy().astype(np.int32)
    return _compute_multilabel_metrics_from_probabilities(probabilities, truth, threshold, class_names)


def _build_loss(train_dataset: YoloDetectionAsMultilabelDataset, device: torch.device) -> nn.Module:
    positives = train_dataset.positive_counts()
    negatives = max(1, len(train_dataset)) - positives
    pos_weight = torch.clamp(negatives / torch.clamp(positives, min=1.0), min=1.0, max=20.0).to(device)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def _run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    phase: str,
    epoch: int,
    total_epochs: int,
    progress_interval: int,
) -> tuple[float, Tensor, Tensor]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    logits_list: list[Tensor] = []
    targets_list: list[Tensor] = []
    processed_samples = 0
    total_batches = len(loader)
    total_samples = len(loader.dataset)
    start_time = time.perf_counter()
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.item()) * images.size(0)
        processed_samples += images.size(0)
        logits_list.append(logits.detach().cpu())
        targets_list.append(targets.detach().cpu())
        if progress_interval > 0 and (batch_index % progress_interval == 0 or batch_index == total_batches):
            _emit_batch_progress(
                phase=phase,
                epoch=epoch,
                total_epochs=total_epochs,
                batch_index=batch_index,
                total_batches=total_batches,
                batch_loss=float(loss.item()),
                processed_samples=processed_samples,
                total_samples=total_samples,
                start_time=start_time,
            )
    merged_logits = torch.cat(logits_list, dim=0)
    merged_targets = torch.cat(targets_list, dim=0)
    return total_loss / len(loader.dataset), merged_logits, merged_targets


def _run_distill_epoch(
    *,
    teacher: nn.Module,
    student: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    temperature: float,
    alpha: float,
    phase: str,
    epoch: int,
    total_epochs: int,
    progress_interval: int,
) -> tuple[float, Tensor, Tensor]:
    is_train = optimizer is not None
    teacher.eval()
    student.train(is_train)
    total_loss = 0.0
    logits_list: list[Tensor] = []
    targets_list: list[Tensor] = []
    processed_samples = 0
    total_batches = len(loader)
    total_samples = len(loader.dataset)
    start_time = time.perf_counter()
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.no_grad():
            teacher_logits = teacher(images)
        with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            student_logits = student(images)
            hard_loss = criterion(student_logits, targets)
            soft_targets = torch.sigmoid(teacher_logits / temperature)
            soft_loss = F.binary_cross_entropy_with_logits(student_logits / temperature, soft_targets)
            loss = alpha * hard_loss + (1.0 - alpha) * soft_loss * (temperature**2)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.item()) * images.size(0)
        processed_samples += images.size(0)
        logits_list.append(student_logits.detach().cpu())
        targets_list.append(targets.detach().cpu())
        if progress_interval > 0 and (batch_index % progress_interval == 0 or batch_index == total_batches):
            _emit_batch_progress(
                phase=phase,
                epoch=epoch,
                total_epochs=total_epochs,
                batch_index=batch_index,
                total_batches=total_batches,
                batch_loss=float(loss.item()),
                processed_samples=processed_samples,
                total_samples=total_samples,
                start_time=start_time,
            )
    merged_logits = torch.cat(logits_list, dim=0)
    merged_targets = torch.cat(targets_list, dim=0)
    return total_loss / len(loader.dataset), merged_logits, merged_targets


def _build_dataloaders(config: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    train_dataset = YoloDetectionAsMultilabelDataset(
        image_dir=Path(spec["splits"]["train"]["images"]),
        label_dir=Path(spec["splits"]["train"]["labels"]),
        class_names=spec["class_names"],
        transform=_build_train_transform(config["imgsz"]),
        limit=config["num_samples"],
    )
    train_eval_dataset = YoloDetectionAsMultilabelDataset(
        image_dir=Path(spec["splits"]["train"]["images"]),
        label_dir=Path(spec["splits"]["train"]["labels"]),
        class_names=spec["class_names"],
        transform=_build_eval_transform(config["imgsz"]),
        limit=config["num_samples"],
    )
    val_dataset = YoloDetectionAsMultilabelDataset(
        image_dir=Path(spec["splits"]["val"]["images"]),
        label_dir=Path(spec["splits"]["val"]["labels"]),
        class_names=spec["class_names"],
        transform=_build_eval_transform(config["imgsz"]),
        limit=config["num_samples"],
    )
    test_dataset = YoloDetectionAsMultilabelDataset(
        image_dir=Path(spec["splits"]["test"]["images"]),
        label_dir=Path(spec["splits"]["test"]["labels"]),
        class_names=spec["class_names"],
        transform=_build_eval_transform(config["imgsz"]),
        limit=config["num_samples"],
    )
    pin_memory = config["device"] != "cpu"
    return {
        "train_dataset": train_dataset,
        "train_eval_dataset": train_eval_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_loader": DataLoader(
            train_dataset,
            batch_size=config["batch"],
            shuffle=True,
            num_workers=config["workers"],
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "train_eval_loader": DataLoader(
            train_eval_dataset,
            batch_size=config["batch"],
            shuffle=False,
            num_workers=config["workers"],
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "val_loader": DataLoader(
            val_dataset,
            batch_size=config["batch"],
            shuffle=False,
            num_workers=config["workers"],
            pin_memory=pin_memory,
            drop_last=False,
        ),
        "test_loader": DataLoader(
            test_dataset,
            batch_size=config["batch"],
            shuffle=False,
            num_workers=config["workers"],
            pin_memory=pin_memory,
            drop_last=False,
        ),
    }


def _save_checkpoint(
    *,
    path: Path,
    model: nn.Module,
    config: dict[str, Any],
    class_names: list[str],
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "mode": config["mode"],
            "class_names": class_names,
            "imgsz": config["imgsz"],
            "threshold": config["threshold"],
            "metrics": metrics,
        },
        path,
    )


def _load_teacher_checkpoint(path: Path, num_classes: int, imgsz: int, dropout: float, device: torch.device) -> nn.Module:
    model = HybridTeacherModel(num_classes=num_classes, imgsz=imgsz, dropout=dropout, pretrained=False)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


def _extract_teacher_features(
    model: HybridTeacherModel,
    loader: DataLoader[tuple[Tensor, Tensor]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    features_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    with torch.no_grad():
        for images, targets in loader:
            features = model.encode_features(images.to(device, non_blocking=True))
            features_list.append(features.detach().cpu().numpy())
            targets_list.append(targets.numpy().astype(np.int32))
    return np.concatenate(features_list, axis=0), np.concatenate(targets_list, axis=0)


def _positive_probability_from_binary_proba(proba: Any, classes: Any) -> np.ndarray:
    array = np.asarray(proba)
    class_array = np.asarray(classes)
    if array.ndim == 1:
        array = array[:, None]
    if array.shape[1] == 1:
        positive_value = float(class_array[0]) if class_array.size else 0.0
        return np.full(array.shape[0], positive_value, dtype=np.float32)
    positive_indices = np.where(class_array == 1)[0]
    if len(positive_indices) == 0:
        return np.zeros(array.shape[0], dtype=np.float32)
    return array[:, int(positive_indices[0])].astype(np.float32)


def _predict_sklearn_probabilities(estimator: Any, features: np.ndarray, num_classes: int) -> np.ndarray:
    probabilities = estimator.predict_proba(features)
    if isinstance(probabilities, list):
        outputs: list[np.ndarray] = []
        classes_list = getattr(estimator, "classes_", [np.array([0, 1])] * len(probabilities))
        for index, proba in enumerate(probabilities):
            classes = classes_list[index] if isinstance(classes_list, list) else classes_list
            outputs.append(_positive_probability_from_binary_proba(proba, classes))
        return np.stack(outputs, axis=1)
    array = np.asarray(probabilities)
    classes = getattr(estimator, "classes_", np.array([0, 1]))
    if num_classes == 1:
        return _positive_probability_from_binary_proba(array, classes)[:, None]
    if array.ndim == 3:
        return array[:, :, 1].astype(np.float32)
    return array.astype(np.float32)


def _build_classical_estimators(config: dict[str, Any]) -> dict[str, Any]:
    estimators: dict[str, Any] = {}
    requested = {name.lower() for name in config["classical_models"]}
    if "decision_tree" in requested:
        estimators["decision_tree"] = DecisionTreeClassifier(
            criterion="gini",
            max_depth=config["tree_max_depth"],
            min_samples_leaf=2,
            random_state=config["seed"],
        )
    if "random_forest" in requested:
        estimators["random_forest"] = RandomForestClassifier(
            n_estimators=config["random_forest_estimators"],
            criterion="gini",
            max_depth=config["tree_max_depth"],
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=config["seed"],
        )
    if "extra_trees" in requested:
        estimators["extra_trees"] = ExtraTreesClassifier(
            n_estimators=config["extra_trees_estimators"],
            criterion="gini",
            max_depth=config["tree_max_depth"],
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=config["seed"],
        )
    return estimators


def _run_classical_benchmarks(
    *,
    model: HybridTeacherModel,
    train_loader: DataLoader[tuple[Tensor, Tensor]],
    val_loader: DataLoader[tuple[Tensor, Tensor]],
    test_loader: DataLoader[tuple[Tensor, Tensor]],
    device: torch.device,
    threshold: float,
    class_names: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    train_features, train_targets = _extract_teacher_features(model, train_loader, device)
    val_features, val_targets = _extract_teacher_features(model, val_loader, device)
    test_features, test_targets = _extract_teacher_features(model, test_loader, device)
    estimators = _build_classical_estimators(config)
    candidates: dict[str, Any] = {}
    best_name: str | None = None
    best_score = float("-inf")
    for name, estimator in estimators.items():
        estimator.fit(train_features, train_targets)
        val_probabilities = _predict_sklearn_probabilities(estimator, val_features, len(class_names))
        test_probabilities = _predict_sklearn_probabilities(estimator, test_features, len(class_names))
        val_metrics, _ = _compute_multilabel_metrics_from_probabilities(
            val_probabilities, val_targets, threshold, class_names
        )
        test_metrics, _ = _compute_multilabel_metrics_from_probabilities(
            test_probabilities, test_targets, threshold, class_names
        )
        candidates[name] = {
            "val_metrics": {key: round(value, 6) for key, value in val_metrics.items()},
            "test_metrics": {key: round(value, 6) for key, value in test_metrics.items()},
            "feature_dim": int(train_features.shape[1]),
            "train_samples": int(train_features.shape[0]),
        }
        if val_metrics["selection_score"] > best_score:
            best_score = val_metrics["selection_score"]
            best_name = name
    best_candidate = candidates.get(best_name, {}) if best_name else {}
    return {
        "candidates": candidates,
        "best_classical_model": best_name,
        "best_classical_val_selection_score": best_candidate.get("val_metrics", {}).get("selection_score"),
        "best_classical_test_macro_f1": best_candidate.get("test_metrics", {}).get("macro_f1"),
    }


def _prepare_config(args: argparse.Namespace) -> dict[str, Any]:
    name = args.name or f"hybrid_cls_{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir = Path(args.project) / name
    payload = {
        "mode": args.mode,
        "name": name,
        "project": str(Path(args.project)),
        "save_dir": str(save_dir),
        "data_yaml": str(Path(args.data_yaml)),
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "imgsz": int(args.imgsz),
        "workers": int(args.workers),
        "lr0": float(args.lr0),
        "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout),
        "patience": int(args.patience),
        "threshold": float(args.threshold),
        "device": args.device,
        "seed": int(args.seed),
        "amp": bool(args.amp),
        "pretrained": bool(args.pretrained),
        "num_samples": int(args.num_samples) if args.num_samples is not None else None,
        "teacher_checkpoint": str(Path(args.teacher_checkpoint)) if args.teacher_checkpoint else None,
        "temperature": float(args.temperature),
        "alpha": float(args.alpha),
        "progress_interval": max(0, int(args.progress_interval)),
        "classical_models": _parse_csv_list(args.classical_models),
        "tree_max_depth": int(args.tree_max_depth),
        "random_forest_estimators": int(args.random_forest_estimators),
        "extra_trees_estimators": int(args.extra_trees_estimators),
        "dry_run": bool(args.dry_run),
    }
    payload["config_hash"] = _hash_config(payload)
    return payload


def _build_manifest(config: dict[str, Any], spec: dict[str, Any], train_bundle: dict[str, Any], model: nn.Module) -> dict[str, Any]:
    manifest = {
        "mode": config["mode"],
        "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": config["config_hash"],
        "name": config["name"],
        "save_dir": config["save_dir"],
        "data_yaml": config["data_yaml"],
        "dataset_root": spec["dataset_root"],
        "num_classes": spec["num_classes"],
        "class_names": spec["class_names"],
        "split_sizes": {
            "train": len(train_bundle["train_dataset"]),
            "val": len(train_bundle["val_dataset"]),
            "test": len(train_bundle["test_dataset"]),
        },
        "hyperparameters": {
            key: config[key]
            for key in (
                "epochs",
                "batch",
                "imgsz",
                "workers",
                "lr0",
                "weight_decay",
                "dropout",
                "patience",
                "threshold",
                "temperature",
                "alpha",
                "progress_interval",
                "classical_models",
                "tree_max_depth",
                "random_forest_estimators",
                "extra_trees_estimators",
                "amp",
                "pretrained",
                "num_samples",
            )
        },
        "architecture": "resnet50+eca+vit_b16" if config["mode"] == "teacher" else "mobilenet_v3_large_distilled",
        "device": config["device"],
        "pretrained_status": {
            "teacher_resnet": getattr(model, "resnet", None) is not None and getattr(model.resnet, "using_pretrained", False)
            if hasattr(model, "resnet")
            else None,
            "teacher_vit": getattr(model, "using_pretrained_vit", None),
            "student": getattr(model, "using_pretrained", None),
        },
    }
    return manifest


def _dry_run_forward(model: nn.Module, loader: DataLoader[tuple[Tensor, Tensor]], device: torch.device) -> dict[str, Any]:
    images, targets = next(iter(loader))
    model.eval()
    with torch.no_grad():
        logits = model(images.to(device))
    return {
        "batch_shape": list(images.shape),
        "target_shape": list(targets.shape),
        "logit_shape": list(logits.shape),
    }


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    _configure_console_output()
    _seed_everything(config["seed"])
    device = _resolve_device(config["device"])
    config["device"] = str(device)
    data_yaml = Path(config["data_yaml"])
    spec = _load_detection_spec(data_yaml)
    if not {"train", "val", "test"}.issubset(spec["splits"].keys()):
        raise ValueError("data.yaml 需要同时包含 train/val/test 三个 split")
    train_bundle = _build_dataloaders(config, spec)
    if config["mode"] == "teacher":
        model: nn.Module = HybridTeacherModel(
            num_classes=spec["num_classes"],
            imgsz=config["imgsz"],
            dropout=config["dropout"],
            pretrained=config["pretrained"],
        )
        teacher = None
    else:
        if not config["teacher_checkpoint"]:
            raise ValueError("distill 模式必须提供 teacher_checkpoint")
        teacher = _load_teacher_checkpoint(
            path=Path(config["teacher_checkpoint"]),
            num_classes=spec["num_classes"],
            imgsz=config["imgsz"],
            dropout=config["dropout"],
            device=device,
        )
        model = LightweightStudentModel(
            num_classes=spec["num_classes"],
            dropout=config["dropout"],
            pretrained=config["pretrained"],
        )
    model = model.to(device)
    save_dir = Path(config["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    manifest = _build_manifest(config, spec, train_bundle, model)
    _write_json(save_dir / "config_snapshot.json", config)
    _write_json(save_dir / "experiment_manifest.json", manifest)
    if config["dry_run"]:
        dry_run_info = _dry_run_forward(model, train_bundle["train_loader"], device)
        summary = {
            "mode": config["mode"],
            "status": "dry_run_completed",
            "name": config["name"],
            "save_dir": str(save_dir),
            "dry_run_info": dry_run_info,
        }
        _write_json(save_dir / "experiment_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary
    _read_memory_text()
    _append_memory_entry(config=config, stage=f"hybrid_{config['mode']}_started", save_dir=save_dir)
    _git_commit_training_record(config=config, save_dir=save_dir, stage="started")
    criterion = _build_loss(train_bundle["train_dataset"], device)
    optimizer = AdamW(model.parameters(), lr=config["lr0"], weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, config["epochs"]))
    scaler = GradScaler(device="cuda", enabled=config["amp"] and device.type == "cuda")
    best_selection_score = float("-inf")
    best_epoch = 0
    patience_counter = 0
    best_checkpoint_name = "best_teacher.pt" if config["mode"] == "teacher" else "best_student.pt"
    best_checkpoint_path = save_dir / "weights" / best_checkpoint_name
    last_label_metrics: dict[str, dict[str, float]] = {}
    for epoch in range(1, config["epochs"] + 1):
        if teacher is None:
            train_loss, train_logits, train_targets = _run_epoch(
                model=model,
                loader=train_bundle["train_loader"],
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=config["amp"],
                phase="train",
                epoch=epoch,
                total_epochs=config["epochs"],
                progress_interval=config["progress_interval"],
            )
        else:
            train_loss, train_logits, train_targets = _run_distill_epoch(
                teacher=teacher,
                student=model,
                loader=train_bundle["train_loader"],
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=config["amp"],
                temperature=config["temperature"],
                alpha=config["alpha"],
                phase="train",
                epoch=epoch,
                total_epochs=config["epochs"],
                progress_interval=config["progress_interval"],
            )
        if teacher is None:
            val_loss, val_logits, val_targets = _run_epoch(
                model=model,
                loader=train_bundle["val_loader"],
                criterion=criterion,
                optimizer=None,
                scaler=scaler,
                device=device,
                use_amp=config["amp"],
                phase="val",
                epoch=epoch,
                total_epochs=config["epochs"],
                progress_interval=config["progress_interval"],
            )
        else:
            val_loss, val_logits, val_targets = _run_distill_epoch(
                teacher=teacher,
                student=model,
                loader=train_bundle["val_loader"],
                criterion=criterion,
                optimizer=None,
                scaler=scaler,
                device=device,
                use_amp=config["amp"],
                temperature=config["temperature"],
                alpha=config["alpha"],
                phase="val",
                epoch=epoch,
                total_epochs=config["epochs"],
                progress_interval=config["progress_interval"],
            )
        train_metrics, _ = _compute_multilabel_metrics(
            train_logits,
            train_targets,
            threshold=config["threshold"],
            class_names=spec["class_names"],
        )
        val_metrics, label_metrics = _compute_multilabel_metrics(
            val_logits,
            val_targets,
            threshold=config["threshold"],
            class_names=spec["class_names"],
        )
        last_label_metrics = label_metrics
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_label_accuracy": round(train_metrics["label_accuracy"], 6),
            "train_macro_f1": round(train_metrics["macro_f1"], 6),
            "val_label_accuracy": round(val_metrics["label_accuracy"], 6),
            "val_exact_match": round(val_metrics["exact_match"], 6),
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "val_micro_f1": round(val_metrics["micro_f1"], 6),
            "val_macro_auc": round(val_metrics["macro_auc"], 6),
            "val_mAP": round(val_metrics["mAP"], 6),
            "selection_score": round(val_metrics["selection_score"], 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 10),
        }
        _write_csv_row(save_dir / "history.csv", row)
        print(json.dumps({"epoch": epoch, **row}, ensure_ascii=False), flush=True)
        scheduler.step()
        if val_metrics["selection_score"] > best_selection_score:
            best_selection_score = val_metrics["selection_score"]
            best_epoch = epoch
            patience_counter = 0
            _save_checkpoint(
                path=best_checkpoint_path,
                model=model,
                config=config,
                class_names=spec["class_names"],
                metrics=val_metrics,
            )
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                break
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if teacher is None:
        test_loss, test_logits, test_targets = _run_epoch(
            model=model,
            loader=train_bundle["test_loader"],
            criterion=criterion,
            optimizer=None,
            scaler=scaler,
            device=device,
            use_amp=config["amp"],
            phase="test",
            epoch=best_epoch,
            total_epochs=config["epochs"],
            progress_interval=config["progress_interval"],
        )
    else:
        test_loss, test_logits, test_targets = _run_distill_epoch(
            teacher=teacher,
            student=model,
            loader=train_bundle["test_loader"],
            criterion=criterion,
            optimizer=None,
            scaler=scaler,
            device=device,
            use_amp=config["amp"],
            temperature=config["temperature"],
            alpha=config["alpha"],
            phase="test",
            epoch=best_epoch,
            total_epochs=config["epochs"],
            progress_interval=config["progress_interval"],
        )
    test_metrics, test_label_metrics = _compute_multilabel_metrics(
        test_logits,
        test_targets,
        threshold=config["threshold"],
        class_names=spec["class_names"],
    )
    classical_summary: dict[str, Any] | None = None
    if teacher is None and config["classical_models"]:
        classical_summary = _run_classical_benchmarks(
            model=model,
            train_loader=train_bundle["train_eval_loader"],
            val_loader=train_bundle["val_loader"],
            test_loader=train_bundle["test_loader"],
            device=device,
            threshold=config["threshold"],
            class_names=spec["class_names"],
            config=config,
        )
        _write_json(save_dir / "classical_model_summary.json", classical_summary)
    _write_json(save_dir / "label_metrics.json", {"val": last_label_metrics, "test": test_label_metrics})
    best_overall_family = "deep_teacher"
    best_overall_name = "resnet50_eca_vit_b16"
    best_overall_score = best_selection_score
    if classical_summary is not None:
        classical_score = classical_summary.get("best_classical_val_selection_score")
        if classical_score is not None and classical_score > best_overall_score:
            best_overall_family = "classical_ml"
            best_overall_name = classical_summary["best_classical_model"]
            best_overall_score = classical_score
    summary = {
        "mode": config["mode"],
        "finished_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": config["config_hash"],
        "run_name": config["name"],
        "save_dir": str(save_dir),
        "architecture": manifest["architecture"],
        "best_epoch": best_epoch,
        "best_path": str(best_checkpoint_path),
        "selection_score": round(best_selection_score, 6),
        "val_label_accuracy": round(checkpoint["metrics"]["label_accuracy"], 6),
        "val_exact_match": round(checkpoint["metrics"]["exact_match"], 6),
        "val_macro_f1": round(checkpoint["metrics"]["macro_f1"], 6),
        "val_micro_f1": round(checkpoint["metrics"]["micro_f1"], 6),
        "val_macro_auc": round(checkpoint["metrics"]["macro_auc"], 6),
        "val_mAP": round(checkpoint["metrics"]["mAP"], 6),
        "test_loss": round(test_loss, 6),
        "test_label_accuracy": round(test_metrics["label_accuracy"], 6),
        "test_exact_match": round(test_metrics["exact_match"], 6),
        "test_macro_f1": round(test_metrics["macro_f1"], 6),
        "test_micro_f1": round(test_metrics["micro_f1"], 6),
        "test_macro_auc": round(test_metrics["macro_auc"], 6),
        "test_mAP": round(test_metrics["mAP"], 6),
        "classical_best_model": classical_summary["best_classical_model"] if classical_summary is not None else None,
        "classical_best_val_selection_score": classical_summary["best_classical_val_selection_score"]
        if classical_summary is not None
        else None,
        "classical_best_test_macro_f1": classical_summary["best_classical_test_macro_f1"]
        if classical_summary is not None
        else None,
        "overall_best_model_family": best_overall_family,
        "overall_best_model_name": best_overall_name,
        "overall_best_val_selection_score": round(float(best_overall_score), 6),
    }
    _write_json(save_dir / "experiment_summary.json", summary)
    _append_memory_entry(config=config, stage=f"hybrid_{config['mode']}_completed", save_dir=save_dir, summary=summary)
    _git_commit_training_record(config=config, save_dir=save_dir, stage="completed")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("teacher", "distill"), default="teacher")
    parser.add_argument("--data-yaml", default=str(PROJECT_ROOT / "datasets" / "yolo_detection_dataset_v1" / "data.yaml"))
    parser.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "classify" / "hybrid"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr0", type=float, default=3e-4)
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", type=_str2bool, default=True)
    parser.add_argument("--pretrained", type=_str2bool, default=True)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--teacher-checkpoint", default=None)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--progress-interval", type=int, default=100)
    parser.add_argument("--classical-models", default="decision_tree,random_forest,extra_trees")
    parser.add_argument("--tree-max-depth", type=int, default=24)
    parser.add_argument("--random-forest-estimators", type=int, default=400)
    parser.add_argument("--extra-trees-estimators", type=int, default=400)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = _prepare_config(args)
    try:
        run_experiment(config)
    except Exception as exc:
        if not config["dry_run"]:
            save_dir = Path(config["save_dir"])
            failure_summary = {
                "mode": config["mode"],
                "failed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
                "config_hash": config["config_hash"],
                "run_name": config["name"],
                "save_dir": str(save_dir),
                "error": str(exc),
            }
            _write_json(save_dir / "experiment_summary.json", failure_summary)
            _append_memory_entry(
                config=config,
                stage=f"hybrid_{config['mode']}_failed",
                save_dir=save_dir,
                error=str(exc),
            )
            _git_commit_training_record(config=config, save_dir=save_dir, stage="failed")
        raise


if __name__ == "__main__":
    main()
