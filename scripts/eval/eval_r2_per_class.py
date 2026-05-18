import sys
sys.path.insert(0, "E:\\biyesheji\\ultralytics")
from ultralytics import YOLO

model = YOLO(r"E:\biyesheji\runs\detect\yolo11l_weak_class_refine_v2_896_20260518_r12\weights\best.pt")
names = ["Pneumothorax","Atelectasis","Nodule/Mass","Cardiomegaly","Consolidation","Pleural effusion","Pleural thickening"]

r1 = [0.3725,0.3783,0.2231,0.5810,0.0891,0.1844,0.0705]

print("=" * 70)
print("Round2 vs Round1 PER-CLASS COMPARISON (test)")
print("=" * 70)
header = f'{"Class":<22s} {"Round1":>8s} {"Round2":>8s} {"Delta":>8s}  Status'
print(header)
print("-" * 70)

results = model.val(data=r"C:\Users\46523\Desktop\datasets\yolo_seven_class_v1\data.yaml",
                    split="test", imgsz=896, batch=4, device="0", verbose=False, workers=0,
                    plots=False, save_json=False)

weak = []
for i in range(min(len(results.box.ap), 7)):
    n = names[i]
    r2 = results.box.ap[i]
    d = r2 - r1[i]
    ok = r2 >= 0.3
    flag = "OK" if ok else "BELOW"
    if not ok:
        weak.append((n, r2))
    print(f"{n:<22s} {r1[i]:>8.4f} {r2:>8.4f} {d:>+8.4f}  {flag}")
print("-" * 70)
if weak:
    print(f"WEAK CLASSES (mAP50-95 < 0.3): {len(weak)}")
    for n, ap in sorted(weak, key=lambda x: x[1]):
        print(f"  {n}: {ap:.4f}")
else:
    print("ALL CLASSES PASS (>= 0.3)!")

print()
print(f"Overall test: Round1=0.2727 vs Round2={results.box.map:.4f}")
print(f"Overall val:  Round1=0.2926 vs Round2={results.box.map if results.box.map else '?'}")