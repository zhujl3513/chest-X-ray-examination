import sys
sys.path.insert(0, "E:\\biyesheji\\ultralytics")
from ultralytics import YOLO

model_path = r"E:\biyesheji\runs\detect\yolo11l_seven_class_thickening_896_20260517_r12\weights\best.pt"
data_path = r"C:\Users\46523\Desktop\datasets\yolo_seven_class_v1\data.yaml"

model = YOLO(model_path)
names = ["Pneumothorax", "Atelectasis", "Nodule/Mass", "Cardiomegaly", "Consolidation", "Pleural effusion", "Pleural thickening"]

print("=" * 70)
print("PER-CLASS EVALUATION: PARENT 7-class baseline best.pt")
print("=" * 70)

for split in ["test"]:
    print(f"\n--- {split.upper()} ---")
    results = model.val(data=data_path, split=split, imgsz=896, batch=4, device="0", verbose=False, workers=0, plots=False, save_json=False)
    if results is not None:
        print(f"Overall: mAP50={results.box.map50:.4f}  mAP50-95={results.box.map:.4f}  P={results.box.mp:.4f}  R={results.box.mr:.4f}")
        print(f"{'Class':<22s} {'mAP50-95':>10s}  Status")
        print("-" * 50)
        for i in range(min(len(results.box.ap), 7)):
            n = names[i]
            ap = results.box.ap[i]
            ok = ap >= 0.3
            flag = "OK" if ok else "BELOW"
            print(f"{n:<22s} {ap:>10.4f}  {flag}")