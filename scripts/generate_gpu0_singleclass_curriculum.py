from __future__ import annotations

import json
from pathlib import Path
import yaml
from collections import defaultdict


ROOT = Path(r"E:\biyesheji")
SOURCE_YAML = Path(
    r"C:\Users\46523\Desktop\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60_clscover_p384_bg800.yaml"
)
AUDIT_JSON = ROOT / "configs" / "data_splits" / "curriculum_replay_20260429" / "source_audit.json"

OUT_SPLIT_DIR = ROOT / "configs" / "data_splits" / "curriculum_singleclass_20260430"
OUT_TRAINLINE_DIR = ROOT / "configs" / "train_lines"
OUT_SCRIPT = ROOT / "scripts" / "run_curriculum_gpu0_singleclass_resume.ps1"


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _dump_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def _repeat_by_count(image_count: int) -> int:
    if image_count <= 220:
        return 4
    if image_count <= 450:
        return 3
    if image_count <= 800:
        return 2
    return 1


def main() -> None:
    source_data = _load_yaml(SOURCE_YAML)
    with AUDIT_JSON.open("r", encoding="utf-8") as f:
        audit = json.load(f)

    train_info = audit["splits"]["train"]
    class_rows = sorted(train_info["per_class"], key=lambda x: int(x["image_count"]))
    class_names = [str(x) for x in source_data["names"]]

    source_train = Path(source_data["train"])
    source_rows = [line.strip() for line in source_train.read_text(encoding="utf-8").splitlines() if line.strip()]
    class_to_rows: dict[str, list[str]] = defaultdict(list)

    def image_to_label_path(image_path: str) -> Path:
        p = Path(image_path)
        parts = list(p.parts)
        if "images" in parts:
            idx = parts.index("images")
            parts[idx] = "labels"
            lp = Path(*parts).with_suffix(".txt")
            return lp
        return p.with_suffix(".txt")

    name_to_id = {name: idx for idx, name in enumerate(class_names)}
    for row_path in source_rows:
        lp = image_to_label_path(row_path)
        if not lp.exists():
            continue
        try:
            lines = [x.strip() for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        except Exception:
            continue
        seen_ids: set[int] = set()
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            try:
                cid = int(float(parts[0]))
            except Exception:
                continue
            seen_ids.add(cid)
        for cid in seen_ids:
            if 0 <= cid < len(class_names):
                class_to_rows[class_names[cid]].append(row_path)

    OUT_SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    split_outputs: list[dict] = []
    trainline_outputs: list[dict] = []

    for i, row in enumerate(class_rows, start=1):
        cls_name = str(row["class_name"])
        cls_slug = cls_name.lower().replace("/", "_").replace(" ", "_")
        repeat = _repeat_by_count(int(row["image_count"]))

        split_train_txt = OUT_SPLIT_DIR / f"data_rebalanced_t700_r3_singleclass_{i:02d}_{cls_slug}_train.txt"
        split_yaml = OUT_SPLIT_DIR / f"data_rebalanced_t700_r3_singleclass_{i:02d}_{cls_slug}.yaml"

        target_rows = class_to_rows.get(cls_name, [])
        # Full replay + target amplification (single-class incremental learning)
        stage_rows = list(source_rows)
        for _ in range(max(0, repeat - 1)):
            stage_rows.extend(target_rows)
        split_train_txt.write_text("\n".join(stage_rows) + "\n", encoding="utf-8")

        data_yaml = {
            "path": source_data["path"],
            "train": str(split_train_txt),
            "val": source_data["val"],
            "test": source_data["test"],
            "roi_crop": True,
            "roi_crop_prob": 1.0,
            "roi_crop_margin": 0.08,
            "roi_min_area_ratio": 0.35,
            "nc": len(class_names),
            "names": class_names,
            "curriculum_replay": {
                "source_yaml": str(SOURCE_YAML),
                "stage_index": i,
                "stage_name": f"singleclass_{i:02d}_{cls_slug}",
                "targets": [cls_name],
                "target_repeat": repeat,
                "replay_source": "source_rows",
                "background_extra": 120,
                "note": "Single-class incremental stage. Keep full labels and replay all source rows.",
            },
        }
        _dump_yaml(split_yaml, data_yaml)
        split_outputs.append(
            {
                "stage_index": i,
                "class_name": cls_name,
                "class_image_count": int(row["image_count"]),
                "target_repeat": repeat,
                "target_rows": len(target_rows),
                "stage_rows": len(stage_rows),
                "yaml": str(split_yaml),
                "train_txt": str(split_train_txt),
            }
        )

        prev_ckpt = (
            r"E:\biyesheji\models\yolov11\yolo11l.pt"
            if i == 1
            else rf"E:\biyesheji\models\curriculum_singleclass_stage{i-1:02d}_best_gpu0.pt"
        )
        out_ckpt = rf"E:\biyesheji\models\curriculum_singleclass_stage{i:02d}_best_gpu0.pt"
        save_dir = (
            rf"E:\biyesheji\runs\detect\curriculum_singleclass_t700_r3_bg60_clscover_p384_bg800_"
            rf"yolo11l_stage{i:02d}_{cls_slug}_cache_disk"
        )
        iteration_label = f"curriculum_singleclass_stage{i:02d}_{cls_slug}_cache_disk"

        epochs = 42 if repeat >= 3 else 36
        batch = 6 if repeat >= 3 else 7
        lr0 = 9.0e-05 if repeat >= 3 else 7.0e-05
        patch_prob = 0.14 if repeat >= 3 else 0.08

        train_cfg = {
            "save_dir": save_dir,
            "iteration_label": iteration_label,
            "model": prev_ckpt,
            "fallback_model": prev_ckpt,
            "model_cfg": r"E:\biyesheji\configs\models\yolo11l_medical_stable_r4_best_full_fixed.yaml",
            "pretrained_weights": prev_ckpt,
            "data": str(split_yaml),
            "device": "0",
            "workers": 9,
            "cache": "disk",
            "prefetch_factor": 4,
            "pin_memory": True,
            "persistent_workers": True,
            "ram_cache_max_workers": 1,
            "imgsz": 896,
            "batch": batch,
            "epochs": epochs,
            "patience": 16,
            "optimizer": "AdamW",
            "cos_lr": True,
            "close_mosaic": 8,
            "amp": True,
            "seed": 42,
            "lr0": lr0,
            "lrf": 0.10,
            "weight_decay": 0.0010,
            "warmup_epochs": 2.0,
            "warmup_momentum": 0.85,
            "warmup_bias_lr": 0.03,
            "box": 7.6,
            "cls": 0.65,
            "dfl": 1.50,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.02,
            "scale": 0.12,
            "shear": 0.0,
            "perspective": 0.0,
            "flipud": 0.0,
            "fliplr": 0.10,
            "mosaic": 0.10,
            "mixup": 0.0,
            "cutmix": 0.0,
            "copy_paste": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "to_gray_prob": 1.0,
            "clahe_prob": 0.10,
            "brightness_contrast_prob": 0.08,
            "gamma_prob": 0.06,
            "gauss_noise_prob": 0.01,
            "image_compression_prob": 0.0,
            "focal_gamma": 0.0,
            "focal_alpha": 0.25,
            "roi_crop": True,
            "roi_crop_prob": 0.30,
            "roi_crop_margin": 0.08,
            "roi_min_area_ratio": 0.36,
            "patch_crop": True,
            "patch_crop_prob": patch_prob,
            "patch_crop_min_scale": 0.20,
            "patch_crop_max_scale": 0.62,
            "patch_crop_jitter": 0.03,
            "patch_crop_focus_small": True,
            "ciou_top_weight": 1.2,
            "ciou_bottom_weight": 1.0,
            "ciou_left_weight": 1.05,
            "ciou_right_weight": 1.05,
            "dice_loss_gain": 0.05,
            "enable_dcnv2": False,
            "val": True,
            "save": True,
            "save_period": 1,
            "plots": True,
            "save_json": True,
            "exist_ok": True,
            "deterministic": False,
            "resume": False,
            "final_eval": True,
            "final_eval_splits": ["val", "test"],
            "eval_conf": 0.001,
            "eval_iou": 0.6,
            "eval_imgsz": 896,
            "eval_batch": 6,
            "eval_tta": True,
        }

        train_yaml = OUT_TRAINLINE_DIR / (
            f"gpu0_curriculum_singleclass_t700_r3_bg60_clscover_p384_bg800_stage{i:02d}_{cls_slug}_cache_disk.yaml"
        )
        _dump_yaml(train_yaml, train_cfg)
        trainline_outputs.append(
            {
                "stage_index": i,
                "class_name": cls_name,
                "config": str(train_yaml),
                "save_dir": save_dir,
                "model_out": out_ckpt,
            }
        )

    manifest = {
        "source_yaml": str(SOURCE_YAML),
        "description": "GPU0 single-class incremental curriculum (14 stages, full-label replay).",
        "stages": split_outputs,
        "train_lines": trainline_outputs,
    }
    (OUT_SPLIT_DIR / "singleclass_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    script_lines = [
        '$ErrorActionPreference = "Stop"',
        "Set-StrictMode -Version Latest",
        "",
        'Set-Location -Path "E:\\biyesheji"',
        '$env:CUDA_VISIBLE_DEVICES = "0"',
        '$env:PYTHONPATH = "$PWD\\ultralytics"',
        "",
        '$py = ".\\venv\\Scripts\\python.exe"',
        '$train = ".\\train_yolo_detection_v1.py"',
        "",
        "function Run-Stage {",
        "  param([string]$ConfigPath, [string]$TargetModel)",
        "  $saveDirLine = Get-Content -LiteralPath $ConfigPath | Where-Object { $_ -match '^\\s*save_dir\\s*:\\s*' } | Select-Object -First 1",
        "  if (-not $saveDirLine) { throw \"save_dir missing in ${ConfigPath}\" }",
        '  $saveDir = $saveDirLine.Split(":", 2)[1].Trim()',
        '  $last = Join-Path $saveDir "weights\\last.pt"',
        "  if (Test-Path $last) {",
        "    & $py -u $train --config-yaml $ConfigPath --resume --resume-checkpoint $last",
        "  } else {",
        "    & $py -u $train --config-yaml $ConfigPath",
        "  }",
        '  $best = Join-Path $saveDir "weights\\best.pt"',
        "  if (-not (Test-Path $best)) { throw \"Missing YOLO best checkpoint: ${best}\" }",
        "  Copy-Item -Force $best $TargetModel",
        "}",
        "",
    ]
    for row in trainline_outputs:
        stage = int(row["stage_index"])
        cfg_rel = (
            ".\\configs\\train_lines\\"
            + Path(str(row["config"])).name
        )
        out_model = str(row["model_out"])
        script_lines.append(f'if (-not (Test-Path "{out_model}")) {{')
        script_lines.append(f'  Run-Stage -ConfigPath "{cfg_rel}" -TargetModel "{out_model}"')
        script_lines.append("} else {")
        script_lines.append(f'  Write-Host "Skip stage{stage:02d}: already has {out_model}"')
        script_lines.append("}")
        script_lines.append("")

    script_lines.append('Write-Host "GPU0 single-class curriculum resume pipeline completed."')
    OUT_SCRIPT.write_text("\n".join(script_lines) + "\n", encoding="utf-8")

    print(f"Generated {len(split_outputs)} single-class stages.")
    print(f"Split dir: {OUT_SPLIT_DIR}")
    print(f"Train script: {OUT_SCRIPT}")


if __name__ == "__main__":
    main()
