import csv, json
from pathlib import Path

models = [
    ("pipeline_s3_14class_transfer_896_20260522_r12", "S3_transfer"),
    ("pipeline_s4_14class_unfreeze_896_20260522_r12", "S4_unfreeze_r12"),
    ("pipeline_s4_14class_unfreeze_896_20260522_r22", "S4_unfreeze_r22"),
    ("yolo11l_14class_combined_scratch_896_20260519_r23", "scratch"),
]
base = Path("E:/biyesheji/runs/detect")
for name, label in models:
    p = base / name / "results.csv"
    if not p.exists():
        print(f"{label}: NO results.csv")
        continue
    rows = list(csv.DictReader(p.read_text().splitlines()))
    best = max(rows, key=lambda r: float(r.get("metrics/mAP50-95(B)", 0) or 0))
    rl = rows[-1]
    print(f"{label} (epochs={len(rows)}):")
    e1m50 = rows[0].get('metrics/mAP50(B)','?')
    e1m5095 = rows[0].get('metrics/mAP50-95(B)','?')
    bm50 = best.get('metrics/mAP50(B)','?')
    bm5095 = best.get('metrics/mAP50-95(B)','?')
    lm50 = rl.get('metrics/mAP50(B)','?')
    lm5095 = rl.get('metrics/mAP50-95(B)','?')
    print(f"  E1({e1m50}) mAP50-95({e1m5095})")
    print(f"  Best(E{best['epoch']}) mAP50({bm50}) mAP50-95({bm5095})")
    print(f"  Last(E{rl['epoch']}) mAP50({lm50}) mAP50-95({lm5095})")
    print()