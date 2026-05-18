from __future__ import annotations

from pathlib import Path
import json

import yaml


ROOT = Path(r"E:\biyesheji")
TRAIN_LINES_DIR = ROOT / "configs" / "train_lines"
SINGLECLASS_SPLIT_DIR = ROOT / "configs" / "data_splits" / "curriculum_singleclass_20260430"
OUT_RUN_SCRIPT = ROOT / "scripts" / "run_gpu1_rfdetr_singleclass_onebyone_20260430.ps1"

BASE_CHECKPOINT = (
    ROOT
    / "runs"
    / "detect_rf_detr"
    / "gpu1_rfdetr_curriculum_stage1_anchor_strong_res832_ep30_bs2_ckpt1"
    / "checkpoint_best_total.pth"
)


CLASSES_BY_WEAKNESS = [
    "Other lesion",
    "Atelectasis",
    "Pleural thickening",
    "Calcification",
    "Pulmonary fibrosis",
    "Nodule/Mass",
    "Consolidation",
    "Lung Opacity",
    "Pleural effusion",
    "Infiltration",
    "Pneumothorax",
    "ILD",
    "Aortic enlargement",
    "Cardiomegaly",
]


def slug(name: str) -> str:
    return name.lower().replace("/", "_").replace(" ", "_")


def split_yaml_for_class(class_name: str) -> Path:
    class_slug = slug(class_name)
    matches = sorted(SINGLECLASS_SPLIT_DIR.glob(f"data_rebalanced_t700_r3_singleclass_*_{class_slug}.yaml"))
    if not matches:
        raise FileNotFoundError(f"Missing single-class split YAML for {class_name}: {class_slug}")
    return matches[0]


def class_strength(class_name: str) -> str:
    if class_name in {"Other lesion", "Atelectasis", "Pleural thickening", "Calcification"}:
        return "rare_hard"
    if class_name in {"Pulmonary fibrosis", "Nodule/Mass", "Consolidation", "Pneumothorax"}:
        return "weak_medium"
    if class_name in {"Lung Opacity", "Pleural effusion", "Infiltration", "ILD"}:
        return "recall_medium"
    return "anchor_high"


def training_profile(class_name: str) -> dict:
    strength = class_strength(class_name)
    if strength == "rare_hard":
        return {
            "epochs": 56,
            "resolution": 832,
            "batch_size": 1,
            "grad_accum_steps": 8,
            "lr": 4.0e-5,
            "lr_encoder": 4.0e-6,
            "target_image_repeat_factor": 7,
            "small_box_repeat_factor": 9,
            "max_repeat_factor": 9,
        }
    if strength == "weak_medium":
        return {
            "epochs": 48,
            "resolution": 832,
            "batch_size": 1,
            "grad_accum_steps": 8,
            "lr": 3.5e-5,
            "lr_encoder": 3.5e-6,
            "target_image_repeat_factor": 6,
            "small_box_repeat_factor": 8,
            "max_repeat_factor": 8,
        }
    if strength == "recall_medium":
        return {
            "epochs": 42,
            "resolution": 832,
            "batch_size": 2,
            "grad_accum_steps": 4,
            "lr": 3.0e-5,
            "lr_encoder": 3.0e-6,
            "target_image_repeat_factor": 5,
            "small_box_repeat_factor": 6,
            "max_repeat_factor": 6,
        }
    return {
        "epochs": 36,
        "resolution": 832,
        "batch_size": 2,
        "grad_accum_steps": 4,
        "lr": 2.5e-5,
        "lr_encoder": 2.5e-6,
        "target_image_repeat_factor": 3,
        "small_box_repeat_factor": 4,
        "max_repeat_factor": 4,
    }


def dump_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)


def main() -> None:
    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing base checkpoint: {BASE_CHECKPOINT}")

    outputs: list[dict] = []
    for index, class_name in enumerate(CLASSES_BY_WEAKNESS, start=1):
        class_slug = slug(class_name)
        profile = training_profile(class_name)
        run_name = f"gpu1_rfdetr_singleclass_20260430_{index:02d}_{class_slug}_res{profile['resolution']}_recall_r1"
        split_yaml = split_yaml_for_class(class_name)
        prepared_dir = ROOT / "runs" / "detect_rf_detr" / "prepared_singleclass_gpu1_20260430" / f"{index:02d}_{class_slug}"
        cfg_path = TRAIN_LINES_DIR / f"{run_name}.yaml"

        cfg = {
            "task": "detect",
            "framework": "rf-detr",
            "model": str(BASE_CHECKPOINT),
            "pretrained_weights": str(BASE_CHECKPOINT),
            "pretrain_weights": str(BASE_CHECKPOINT),
            "model_init_resolution": 832,
            "model_init_patch_size": 16,
            "model_init_positional_encoding_size": 52,
            "model_class": "RFDETRLarge",
            "data": str(split_yaml),
            "source_data_yaml": str(split_yaml),
            "project": str(ROOT / "runs" / "detect_rf_detr"),
            "name": run_name,
            "iteration_label": run_name,
            "device": "cuda",
            "epochs": profile["epochs"],
            "batch": profile["batch_size"],
            "batch_size": profile["batch_size"],
            "grad_accum_steps": profile["grad_accum_steps"],
            "workers": 1,
            "num_workers": 1,
            "persistent_workers": False,
            "prefetch_factor": 1,
            "resolution": profile["resolution"],
            "imgsz": profile["resolution"],
            "lr0": profile["lr"],
            "lr": profile["lr"],
            "lr_encoder": profile["lr_encoder"],
            "weight_decay": 1.0e-4,
            "use_ema": True,
            "gradient_checkpointing": True,
            "checkpoint_interval": 5,
            "save_period": 5,
            "early_stopping": False,
            "resume": False,
            "refresh_prepared_data": False,
            "image_link_mode": "hardlink",
            "prepared_dataset_dir": str(prepared_dir),
            "target_class_names": class_name,
            "target_image_repeat_factor": profile["target_image_repeat_factor"],
            "small_box_repeat_factor": profile["small_box_repeat_factor"],
            "small_box_area_ratio_threshold": 0.02,
            "max_repeat_factor": profile["max_repeat_factor"],
            "include_npy_images": False,
            "save": True,
            "save_train_images": False,
            "train_image_save_mode": "hardlink",
            "tensorboard": False,
            "wandb": False,
            "progress_interval": 200,
            "subset_train_images": 0,
            "subset_valid_images": 0,
            "subset_test_images": 0,
            "subset_positive_fraction": 0.82,
            "subset_seed": 42,
            "target_metric_map50_95": 0.3,
            "target_recall": 0.7,
        }
        dump_yaml(cfg_path, cfg)
        outputs.append(
            {
                "index": index,
                "class_name": class_name,
                "run_name": run_name,
                "config": str(cfg_path),
                "prepared_dataset_dir": str(prepared_dir),
                "data": str(split_yaml),
                "profile": profile,
            }
        )

    manifest_path = TRAIN_LINES_DIR / "gpu1_rfdetr_singleclass_20260430_manifest.json"
    manifest_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    script_lines = [
        '$ErrorActionPreference = "Stop"',
        "Set-StrictMode -Version Latest",
        "",
        'Set-Location -Path "E:\\biyesheji"',
        '$env:CUDA_VISIBLE_DEVICES = "1"',
        '$env:PYTHONPATH = "$PWD\\ultralytics"',
        "",
        '$py = ".\\venv\\Scripts\\python.exe"',
        '$train = ".\\train_rf_detr_detection_v1.py"',
        "",
        "$configs = @(",
    ]
    for item in outputs:
        script_lines.append(f'    "{item["config"]}"')
    script_lines.extend(
        [
            ")",
            "",
            "foreach ($cfg in $configs) {",
            '    Write-Host "Starting RF-DETR single-class training: $cfg"',
            "    & $py -u $train --config-yaml $cfg",
            "}",
            "",
            'Write-Host "GPU1 RF-DETR single-class pipeline completed."',
            "",
        ]
    )
    OUT_RUN_SCRIPT.write_text("\n".join(script_lines), encoding="utf-8")

    print(json.dumps({"generated": len(outputs), "manifest": str(manifest_path), "runner": str(OUT_RUN_SCRIPT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
