import sys
sys.path.insert(0, "E:\\biyesheji\\ultralytics")
from ultralytics import YOLO

# Evaluate Round3
model3 = YOLO(r"E:\biyesheji\runs\detect\yolo11l_weak_class_refine_v3_896_20260518_r12\weights\best.pt")
names = ["Pneumothorax","Atelectasis","Nodule/Mass","Cardiomegaly","Consolidation","Pleural effusion","Pleural thickening"]
r1 = [0.3725,0.3783,0.2231,0.5810,0.0891,0.1844,0.0705]

print("=" * 70)
print("ALL ROUNDS PER-CLASS COMPARISON (test mAP50-95)")
print("=" * 70)
print(f'{"Class":<22s} {"7cls-base":>8s} {"R1":>8s} {"R2_fail":>8s} {"R3":>8s}  Target')
print("-" * 70)

results3 = model3.val(data=r"C:\Users\46523\Desktop\datasets\yolo_seven_class_v1\data.yaml",
                    split="test", imgsz=896, batch=4, device="0", verbose=False, workers=0,
                    plots=False, save_json=False)

parent_vals = [0.3849,0.3598,0.1838,0.5556,0.0572,0.0992,0.0381]
r2_vals = [0.1496,0.1631,0.1539,0.4741,0.0673,0.1035,0.0473]

all_ok = True
weak_remaining = []
for i in range(7):
    n = names[i]
    pv = parent_vals[i]
    r1v = r1[i]
    r2v = r2_vals[i]
    r3v = results3.box.ap[i]
    best = max(pv, r1v, r2v, r3v)
    ok = best >= 0.3
    flag = "OK" if ok else "BELOW"
    if not ok:
        all_ok = False
        weak_remaining.append((n, best, pv, r1v, r3v))
    print(f"{n:<22s} {pv:>8.4f} {r1v:>8.4f} {r2v:>8.4f} {r3v:>8.4f}  {flag}")
print("-" * 70)

print(f"\nRound3 overall: val={0.1910:.4f} test={results3.box.map:.4f}")
print(f"Round3 model_source: base_pretrained (从零YOLO11-L, 未用Round1父权重!)")

if all_ok:
    print("\nALL 7 CLASSES REACHED 0.3! (using best result across rounds)")
else:
    print(f"\n{len(weak_remaining)} classes still BELOW 0.3 even across all rounds:")
    for n, best, pv, r1v, r3v in sorted(weak_remaining, key=lambda x: x[1]):
        print(f"  {n}: best={best:.4f} (parent={pv:.4f} R1={r1v:.4f} R3={r3v:.4f})")