import yaml, os, glob, sys
from pathlib import Path

SEVEN_CLASS_DIR = Path(r"E:\biyesheji\runs\detect")
REFINE_CFG = Path(r"E:\biyesheji\configs\train_lines\yolo11l_weak_class_refine_v1_896_20260517_r1.yaml")
REFINE_V2_CFG = Path(r"E:\biyesheji\configs\train_lines\yolo11l_weak_class_refine_v2_896_20260517_r1.yaml")
EVAL_SCRIPT = Path(r"E:\biyesheji\eval_7class_per_class.py")

def discover_seven_class_best_pt():
    dirs = sorted(SEVEN_CLASS_DIR.glob("yolo11l_seven_class_thickening_896_20260517_r*"))
    for d in dirs:
        summary = d / "experiment_summary.json"
        best_pt = d / "weights" / "best.pt"
        if summary.exists() and best_pt.exists():
            return str(best_pt), str(d.name)
    return None, None

def update_config(cfg_path, best_pt_path, run_dir_name):
    if not cfg_path.exists():
        print(f"ERROR: {cfg_path} not found")
        return False
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    if best_pt_path:
        cfg["model"] = best_pt_path
        cfg["pretrained_weights"] = best_pt_path
        cfg["parent_checkpoint"] = best_pt_path
        cfg["parent_run_name"] = run_dir_name
        print(f"  model -> {best_pt_path}")
        print(f"  parent_run_name -> {run_dir_name}")

    with open(cfg_path, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    return True

print("=" * 60)
print("7-Class Refine Setup")
print("=" * 60)

best_pt, run_dir = discover_seven_class_best_pt()

if best_pt is None:
    print("WARNING: 7-class training not yet completed!")
    print(f"Looking in: {SEVEN_CLASS_DIR}")
    print("Waiting for training to finish...")
    print("Run this script again after training completes.")
    sys.exit(1)

print(f"Found parent: {run_dir}")
print(f"Best.pt: {best_pt}")
print(f"Updating refine configs...")
update_config(REFINE_CFG, best_pt, run_dir)
update_config(REFINE_V2_CFG, best_pt, run_dir)

print(f"\nEval script: {EVAL_SCRIPT}")
print(f"Refine config: {REFINE_CFG}")
print(f"\nReady! Run:")
print(f"  python E:\\biyesheji\\eval_7class_per_class.py  (check baseline)")
print(f"  python E:\\biyesheji\\train_yolo_detection_v1.py --config-yaml {REFINE_CFG}")