import sys
sys.path.insert(0, "E:\\biyesheji\\ultralytics")
from ultralytics import YOLO

model_path = r"E:\biyesheji\runs\detect\yolo11l_weak_class_refine_v1_896_20260517_r12\weights\best.pt"
data_path = r"C:\Users\46523\Desktop\datasets\yolo_seven_class_v1\data.yaml"

model = YOLO(model_path)
names = ["Pneumothorax", "Atelectasis", "Nodule/Mass", "Cardiomegaly", "Consolidation", "Pleural effusion", "Pleural thickening"]

print("=" * 70)
print("PER-CLASS EVALUATION: weak_class_refine best.pt on 7-class")
print("=" * 70)

for split in ["val", "test"]:
    print(f"\n--- {split.upper()} ---")
    results = model.val(data=data_path, split=split, imgsz=896, batch=4, device="0", verbose=False, workers=0, plots=False, save_json=False)
    if results is not None:
        print(f"Overall: mAP50={results.box.map50:.4f}  mAP50-95={results.box.map:.4f}  P={results.box.mp:.4f}  R={results.box.mr:.4f}")
        print(f"{'Class':<22s} {'mAP50':>8s} {'mAP50-95':>10s} {'P':>8s} {'R':>8s}  Status")
        print("-" * 70)
        weak = []
        for i in range(min(len(results.box.ap), 7)):
            n = names[i] if i < len(names) else f"cls{i}"
            ap = results.box.ap[i]
            ok = ap >= 0.3
            flag = "OK" if ok else "BELOW 0.3"
            if not ok:
                weak.append((n, ap))
            print(f"{n:<22s} {results.box.ap50[i]:>8.4f} {ap:>10.4f} {results.box.p[i]:>8.4f} {results.box.r[i]:>8.4f}  {flag}")
        print("-" * 70)
        if weak:
            print(f"WEAK CLASSES (mAP50-95 < 0.3): {len(weak)} classes")
            for n, ap in sorted(weak, key=lambda x: x[1]):
                print(f"  {n}: {ap:.4f}")
        else:
            print("ALL CLASSES PASS (>= 0.3)!")