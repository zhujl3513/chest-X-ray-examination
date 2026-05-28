"""Find missed detection images and prepare for hard example mining."""
import os

# Find the 3 missed images
targets = [
    "vinbig_1589e6e4c853cfbea7520260ea458a83.jpg",
    "vinbig_a9141690efddf683c82a9d90af347ab1.jpg",
    "rsna_83276a98-f22a-46fd-ad83-93e37b1e8749.jpg",
]

datasets_root = r"E:\biyesheji\datasets"
for t in targets:
    for root, dirs, files in os.walk(datasets_root):
        if t in files:
            full = os.path.join(root, t)
            rel = os.path.relpath(full, r"E:\biyesheji")
            print(f"FOUND: {rel}")
            break
    else:
        print(f"NOT FOUND: {t}")

# Check what dataset format the current pipeline uses
print("\n=== 当前训练数据集检查 ===")
config = r"E:\biyesheji\configs\train_lines\pipeline_s5_multitask_breakthrough_896_20260525_r1.yaml"
if os.path.exists(config):
    import yaml
    with open(config) as f:
        cfg = yaml.safe_load(f)
    for k in ["data_yaml", "data_dir", "model", "nc", "names", "dataset"]:
        if k in cfg:
            print(f"  {k}: {cfg[k]}")
    # Check parent model
    if "parent_checkpoint" in cfg:
        print(f"  parent_checkpoint: {cfg['parent_checkpoint']}")
    
print("\n=== 检查所有可能的测试/验证集目录 ===")
for d in os.listdir(datasets_root):
    full = os.path.join(datasets_root, d)
    if os.path.isdir(full) and ("test" in d.lower() or "14class" in d.lower() or "combined" in d.lower()):
        dirs = [sd for sd in os.listdir(full) if "test" in sd.lower()]
        print(f"  {d}: test dirs = {dirs}")
        for subd in dirs:
            subfull = os.path.join(full, subd)
            if os.path.isdir(subfull):
                jpg_count = len([f for f in os.listdir(subfull) if f.lower().endswith(('.jpg','.jpeg','.png'))])
                print(f"    {subd}: {jpg_count} images")