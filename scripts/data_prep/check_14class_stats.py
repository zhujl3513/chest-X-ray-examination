import yaml
from collections import defaultdict
from pathlib import Path

src = Path(r"C:\Users\46523\Desktop\datasets\yolo_combined_dataset_v1")
with open(src / "data.yaml") as f:
    cfg = yaml.safe_load(f)

names = cfg["names"]
counts = defaultdict(lambda: defaultdict(int))

for split in ["train", "val", "test"]:
    lbl_dir = src / "labels" / split
    if not lbl_dir.exists():
        continue
    for lbl_file in lbl_dir.glob("*.txt"):
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    counts[cls_id][split] += 1

print("=== 14-class dataset class distribution ===")
print(f"{'ID':<4} {'Class':<25} {'train':>8} {'val':>8} {'test':>8} {'total':>8} {'Status':>15}")
print("-" * 85)
used = {12, 1, 8, 3}
for cls_id in sorted(counts.keys()):
    c = counts[cls_id]
    total = c["train"] + c["val"] + c["test"]
    status = "IN USE" if cls_id in used else "AVAILABLE"
    print(f"{cls_id:<4} {names[cls_id]:<25} {c['train']:>8} {c['val']:>8} {c['test']:>8} {total:>8} {status:>15}")