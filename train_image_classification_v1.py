from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import Tensor
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


PROJECT_ROOT = Path(__file__).resolve().parent
MEMORY_PATH = PROJECT_ROOT / "记忆.md"
RUNS_ROOT = PROJECT_ROOT / "runs" / "classify" / "image"


def _configure_console_output() -> None:
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _hash_config(config: dict[str, Any]) -> str:
    raw = json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _read_memory_text() -> str:
    if not MEMORY_PATH.exists():
        return ""
    return MEMORY_PATH.read_text(encoding="utf-8")


def _append_memory_entry(config: dict[str, Any], stage: str, summary: dict[str, Any] | None = None) -> None:
    lines = [
        f"### {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | image_classification_{stage}",
        f"- run_name: {config['name']}",
        f"- save_dir: {config['save_dir']}",
        f"- iteration_label: {config['iteration_label']}",
        f"- data_root: {config['data_root']}",
        f"- epochs/imgsz/batch: {config['epochs']} / {config['imgsz']} / {config['batch']}",
        f"- lr0/weight_decay: {config['lr0']} / {config['weight_decay']}",
        f"- arch: {config['arch']}",
        f"- device: {config['device']}",
    ]
    if config.get("resume"):
        lines.append(f"- resume_checkpoint: {config.get('resolved_resume_checkpoint')}")
    if config.get("parent_run_name"):
        lines.append(f"- parent_run_name: {config['parent_run_name']}")
    if summary is not None:
        lines.append(f"- best_val_accuracy: {summary.get('best_val_accuracy')}")
        lines.append(f"- test_accuracy: {summary.get('test_accuracy')}")
        lines.append(f"- best_checkpoint: {summary.get('best_checkpoint')}")
    existing = _read_memory_text()
    prefix = "" if not existing or existing.endswith("\n") else "\n"
    with MEMORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(prefix + "\n".join(lines) + "\n")


def _resolve_device(target: str) -> torch.device:
    if target == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(target)


def _build_transforms(imgsz: int) -> tuple[transforms.Compose, transforms.Compose]:
    resize_size = max(imgsz + 32, int(imgsz * 1.1))
    train_transform = transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.RandomResizedCrop(imgsz, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.2),
            transforms.RandomRotation(degrees=5),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.CenterCrop(imgsz),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def _build_dataloaders(config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    train_transform, eval_transform = _build_transforms(config["imgsz"])
    train_dir = Path(config["data_root"]) / "train"
    val_dir = Path(config["data_root"]) / "val"
    test_dir = Path(config["data_root"]) / "test"
    train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=eval_transform)
    test_dataset = datasets.ImageFolder(str(test_dir), transform=eval_transform)
    class_names = list(train_dataset.classes)
    pin_memory = config["device"].startswith("cuda")
    train_targets = np.array(train_dataset.targets)
    class_sample_counts = np.bincount(train_targets, minlength=len(class_names))
    weights = len(train_targets) / np.maximum(class_sample_counts, 1)
    sample_weights = weights[train_targets]
    sample_weights_tensor = torch.as_tensor(sample_weights, dtype=torch.double)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights_tensor, len(sample_weights_tensor), replacement=True)
    bundle = {
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_loader": DataLoader(
            train_dataset,
            batch_size=config["batch"],
            sampler=sampler,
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
        "class_counts": class_sample_counts.tolist(),
    }
    return bundle, class_names


def _build_model(config: dict[str, Any], num_classes: int) -> nn.Module:
    if config["arch"] == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if config["pretrained"] else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=config["dropout"]), nn.Linear(in_features, num_classes))
        return model
    if config["arch"] == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if config["pretrained"] else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=config["dropout"]), nn.Linear(in_features, num_classes))
        return model
    raise ValueError(f"未知 arch: {config['arch']}")


def _run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    predictions: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        if is_train and optimizer is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.item()) * images.size(0)
        predictions.append(logits.argmax(dim=1).detach().cpu().numpy())
        targets_list.append(targets.detach().cpu().numpy())
    stacked_predictions = np.concatenate(predictions, axis=0)
    stacked_targets = np.concatenate(targets_list, axis=0)
    average_loss = total_loss / max(1, len(loader.dataset))
    return average_loss, stacked_predictions, stacked_targets


def _compute_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }


def _append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "train_accuracy",
        "train_macro_f1",
        "val_accuracy",
        "val_macro_f1",
        "lr",
    ]
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _resolve_resume_checkpoint(config: dict[str, Any]) -> Path | None:
    if not config.get("resume"):
        return None
    explicit_path = str(config.get("resume_checkpoint") or "").strip()
    checkpoint_path = Path(explicit_path) if explicit_path else Path(config["save_dir"]) / "weights" / "last.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"未找到可续训的分类 checkpoint: {checkpoint_path}")
    return checkpoint_path


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    _configure_console_output()
    _seed_everything(config["seed"])
    device = _resolve_device(config["device"])
    config["device"] = str(device)
    save_dir = Path(config["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    config["resolved_resume_checkpoint"] = str(_resolve_resume_checkpoint(config)) if config.get("resume") else None
    dataloaders, class_names = _build_dataloaders(config)
    print(
        json.dumps(
            {
                "stage": "startup",
                "run_name": config["name"],
                "device": config["device"],
                "data_root": config["data_root"],
                "class_names": class_names,
                "split_sizes": {
                    "train": len(dataloaders["train_dataset"]),
                    "val": len(dataloaders["val_dataset"]),
                    "test": len(dataloaders["test_dataset"]),
                },
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    resume_checkpoint = None
    if config.get("resume"):
        resume_checkpoint = torch.load(config["resolved_resume_checkpoint"], map_location=device)
        checkpoint_class_names = list(resume_checkpoint.get("class_names", []))
        if checkpoint_class_names and checkpoint_class_names != class_names:
            raise ValueError("续训 checkpoint 的类别顺序与当前数据集不一致，无法安全续训。")
    model = _build_model(config, num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    optimizer = AdamW(model.parameters(), lr=config["lr0"], weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, config["epochs"]))
    scaler = GradScaler(device="cuda", enabled=config["amp"] and device.type == "cuda")
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler_state = resume_checkpoint.get("scheduler_state_dict")
        if scheduler_state:
            scheduler.load_state_dict(scheduler_state)
        scaler_state = resume_checkpoint.get("scaler_state_dict")
        if scaler_state:
            scaler.load_state_dict(scaler_state)
    manifest = {
        "mode": "image_classification_train",
        "created_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": config["config_hash"],
        "name": config["name"],
        "save_dir": config["save_dir"],
        "data_root": config["data_root"],
        "iteration_label": config["iteration_label"],
        "parent_run_name": config["parent_run_name"],
        "class_names": class_names,
        "split_sizes": {
            "train": len(dataloaders["train_dataset"]),
            "val": len(dataloaders["val_dataset"]),
            "test": len(dataloaders["test_dataset"]),
        },
        "class_counts": dataloaders["class_counts"],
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
                "label_smoothing",
                "arch",
                "amp",
                "pretrained",
                "resume",
            )
        },
        "device": config["device"],
        "resume_checkpoint": config["resolved_resume_checkpoint"],
    }
    _write_json(save_dir / "config_snapshot.json", config)
    _write_json(save_dir / "experiment_manifest.json", manifest)
    _append_memory_entry(config, "started")

    best_val_accuracy = float("-inf")
    best_val_macro_f1 = float("-inf")
    patience_counter = 0
    start_epoch = 1
    best_checkpoint_path = save_dir / "weights" / "best.pt"
    last_checkpoint_path = save_dir / "weights" / "last.pt"
    history_path = save_dir / "history.csv"
    if resume_checkpoint is not None:
        best_val_accuracy = float(resume_checkpoint.get("best_val_accuracy", best_val_accuracy))
        best_val_macro_f1 = float(resume_checkpoint.get("best_val_macro_f1", best_val_macro_f1))
        patience_counter = int(resume_checkpoint.get("patience_counter", 0))
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
    for epoch in range(start_epoch, config["epochs"] + 1):
        train_loss, train_predictions, train_targets = _run_epoch(
            model=model,
            loader=dataloaders["train_loader"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=config["amp"],
        )
        val_loss, val_predictions, val_targets = _run_epoch(
            model=model,
            loader=dataloaders["val_loader"],
            criterion=criterion,
            optimizer=None,
            scaler=scaler,
            device=device,
            use_amp=config["amp"],
        )
        scheduler.step()
        train_metrics = _compute_metrics(train_predictions, train_targets)
        val_metrics = _compute_metrics(val_predictions, val_targets)
        _append_history(
            history_path,
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_accuracy": round(train_metrics["accuracy"], 6),
                "train_macro_f1": round(train_metrics["macro_f1"], 6),
                "val_accuracy": round(val_metrics["accuracy"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 10),
            },
        )
        improved = (
            val_metrics["accuracy"] > best_val_accuracy
            or (
                abs(val_metrics["accuracy"] - best_val_accuracy) < 1e-9
                and val_metrics["macro_f1"] > best_val_macro_f1
            )
        )
        if improved:
            best_val_accuracy = val_metrics["accuracy"]
            best_val_macro_f1 = val_metrics["macro_f1"]
            patience_counter = 0
            best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "arch": config["arch"],
                    "imgsz": config["imgsz"],
                },
                best_checkpoint_path,
            )
            _write_json(
                save_dir / "checkpoint_summary.json",
                {
                    "best_epoch": epoch,
                    "best_val_accuracy": best_val_accuracy,
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_checkpoint": str(best_checkpoint_path),
                    "val_confusion_matrix": val_metrics["confusion_matrix"],
                },
            )
        else:
            patience_counter += 1
        last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_accuracy": best_val_accuracy,
                "best_val_macro_f1": best_val_macro_f1,
                "patience_counter": patience_counter,
                "class_names": class_names,
                "arch": config["arch"],
                "imgsz": config["imgsz"],
            },
            last_checkpoint_path,
        )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "train_accuracy": round(train_metrics["accuracy"], 6),
                    "val_accuracy": round(val_metrics["accuracy"], 6),
                    "val_macro_f1": round(val_metrics["macro_f1"], 6),
                    "best_val_accuracy": round(best_val_accuracy, 6),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if patience_counter >= config["patience"]:
            break

    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_predictions, test_targets = _run_epoch(
        model=model,
        loader=dataloaders["test_loader"],
        criterion=criterion,
        optimizer=None,
        scaler=scaler,
        device=device,
        use_amp=config["amp"],
    )
    test_metrics = _compute_metrics(test_predictions, test_targets)
    summary = {
        "mode": "image_classification_train",
        "completed_at": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "config_hash": config["config_hash"],
        "name": config["name"],
        "save_dir": str(save_dir),
        "data_root": config["data_root"],
        "best_val_accuracy": best_val_accuracy,
        "best_val_macro_f1": best_val_macro_f1,
        "test_loss": test_loss,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_confusion_matrix": test_metrics["confusion_matrix"],
        "best_checkpoint": str(best_checkpoint_path),
        "target_reached_95": bool(best_val_accuracy >= 0.95),
    }
    _write_json(save_dir / "experiment_summary.json", summary)
    _append_memory_entry(config, "completed", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--project", default=str(RUNS_ROOT))
    parser.add_argument("--name", default=None)
    parser.add_argument("--iteration-label", dest="iteration_label", default="classification_v1")
    parser.add_argument("--parent-run-name", dest="parent_run_name", default=None)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) // 2))
    parser.add_argument("--lr0", type=float, default=3e-4)
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--label-smoothing", dest="label_smoothing", type=float, default=0.05)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--arch", default="resnet50", choices=["resnet50", "efficientnet_b0"])
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--resume-checkpoint", dest="resume_checkpoint", default=None)
    args = parser.parse_args()
    name = args.name or f"image_cls_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    config = {
        "name": name,
        "save_dir": str(Path(args.project) / name),
        "data_root": str(Path(args.data_root)),
        "project": str(Path(args.project)),
        "iteration_label": args.iteration_label,
        "parent_run_name": args.parent_run_name,
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "imgsz": int(args.imgsz),
        "workers": int(args.workers),
        "lr0": float(args.lr0),
        "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout),
        "patience": int(args.patience),
        "label_smoothing": float(args.label_smoothing),
        "device": args.device,
        "seed": int(args.seed),
        "amp": bool(args.amp),
        "pretrained": bool(args.pretrained),
        "arch": args.arch,
        "resume": bool(args.resume),
        "resume_checkpoint": args.resume_checkpoint,
    }
    config["config_hash"] = _hash_config(config)
    run_experiment(config)


if __name__ == "__main__":
    main()
