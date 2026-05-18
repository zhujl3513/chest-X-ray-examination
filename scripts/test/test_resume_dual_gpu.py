import sys, json, os, re
sys.path.insert(0, "E:\\biyesheji\\ultralytics")
os.chdir("E:\\biyesheji")

from pathlib import Path

def test_yolo_resume():
    print("=" * 60)
    print("TEST 1: YOLO v2 weak_class_refine Round2 --resume")
    print("=" * 60)

    from train_yolo_detection_v1 import (
        _discover_actual_run_dir,
        _resolve_resume_checkpoint,
        _restore_resume_results_csv,
    )

    project = "E:\\biyesheji\\runs\\detect"
    name = "yolo11l_weak_class_refine_v2_896_20260518_r1"
    discovered = _discover_actual_run_dir(project, name)
    print(f"[1] Discovered: {discovered.name}")
    save_dir = discovered

    prepared = {
        "resume_checkpoint": None,
        "model": str(save_dir / "weights" / "last.pt"),
        "name": discovered.name,
        "project": project,
        "epochs": 56,
    }
    resume_ckpt = _resolve_resume_checkpoint(prepared)
    is_last = resume_ckpt.name.lower() == "last.pt"
    same_dir = resume_ckpt.parent.parent.name == discovered.name
    ultralytics_resume = is_last and same_dir
    print(f"[2] Checkpoint: {resume_ckpt.name} (ultralytics_resume={ultralytics_resume})")

    results_source, epoch_offset = _restore_resume_results_csv(save_dir, backup_dir=None)
    print(f"[3] Results source: {results_source}, offset: {epoch_offset}")
    print(f"    Will resume from epoch: {epoch_offset + 1}")

    remaining = 56 - epoch_offset
    print(f"[4] Remaining epochs: {remaining} / 56 total")
    print(f"    Status: {'READY' if remaining > 0 else 'ALL DONE'}")

    return epoch_offset, remaining > 0


def test_rfdetr_resume():
    print("\n" + "=" * 60)
    print("TEST 2: RF-DETR Polish resume (FIXED)")
    print("=" * 60)

    import yaml
    run_dir = Path(r"E:\biyesheji\runs\detect_rf_detr\gpu0_rfdetr_m2detr_polish_960_20260517_r1")
    cfg_path = Path(r"E:\biyesheji\configs\train_lines\gpu0_rfdetr_m2detr_polish_960_20260517_r1.yaml")

    with open(cfg_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    resume_enabled = cfg.get("resume", False)
    print(f"[1] resume={resume_enabled}")

    ckpt_files = sorted(run_dir.glob("checkpoint_*.ckpt"), key=lambda p: int(re.search(r"checkpoint_(\d+)\.ckpt", p.name).group(1)) if re.search(r"checkpoint_(\d+)\.ckpt", p.name) else -1)
    print(f"[2] .ckpt files ({len(ckpt_files)}): {[p.name for p in ckpt_files]}")

    last_ckpt = ckpt_files[-1] if ckpt_files else None
    crash_safe = list(run_dir.glob("crash_safe_*.ckpt"))
    print(f"[3] crash_safe files: {len(crash_safe)}")

    checkpoint_epoch_pth = list(run_dir.glob("checkpoint_epoch_*.pth"))
    print(f"[4] checkpoint_epoch_*.pth: {len(checkpoint_epoch_pth)}")

    metrics = run_dir / "metrics.csv"
    if metrics.exists():
        with open(metrics) as f:
            lines = f.readlines()
        last_data = [l for l in lines[1:] if l.strip()]
        last_row = last_data[-1] if last_data else ""
        last_epoch = last_data[0].split(',')[0] if last_data else "?"
        print(f"[5] metrics.csv: {len(last_data)} rows, last epoch={last_epoch}")
    else:
        print(f"[5] metrics.csv: MISSING")

    heartbeat = run_dir / "train_heartbeat.json"
    if heartbeat.exists():
        try:
            with open(heartbeat) as f:
                hb = json.load(f)
            print(f"[6] Heartbeat: epoch={hb.get('epoch')}, step={hb.get('step')}, lr={hb.get('lr')}")
            print(f"    GPU max memory: {hb.get('gpu_max_memory_mib')} MiB")
        except (json.JSONDecodeError, Exception) as e:
            print(f"[6] Heartbeat: ERROR ({e})")

    print()
    if resume_enabled and last_ckpt:
        epoch = int(re.search(r"checkpoint_(\d+)\.ckpt", last_ckpt.name).group(1))
        print(f"[VERDICT] resume=true + checkpoint_{epoch}.ckpt → 将从epoch {epoch+1}续训")
    elif resume_enabled and not last_ckpt:
        print(f"[VERDICT] resume=true + 无.ckpt → epoch0重启")
    else:
        print(f"[VERDICT] resume=false → epoch0 全新训练")

    return True


def main():
    yolo_offset, yolo_ready = test_yolo_resume()
    test_rfdetr_resume()

    print("\n" + "=" * 60)
    print("FINAL VERDICT")
    print("=" * 60)
    print(f"GPU1 YOLO v2: 从epoch {yolo_offset + 1}续训 ({56 - yolo_offset}轮剩余)")
    print(f"GPU0 RF-DETR: 详见上方测试结果")

if __name__ == "__main__":
    main()