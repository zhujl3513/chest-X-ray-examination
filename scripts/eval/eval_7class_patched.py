import sys, os
sys.path.insert(0, "E:\\biyesheji\\ultralytics")
os.chdir("E:\\biyesheji")

def main():
    from train_yolo_detection_v1 import (
        _patch_ultralytics_detection_loss,
        _patch_ultralytics_custom_modules,
    )
    _patch_ultralytics_detection_loss()
    _patch_ultralytics_custom_modules(enable_custom_arch=True)

    from ultralytics import YOLO

    model_path = "E:\\biyesheji\\runs\\detect\\yolo11l_seven_class_thickening_896_20260517_r12\\weights\\best.pt"
    data_path = "C:\\Users\\46523\\Desktop\\datasets\\yolo_seven_class_v1\\data.yaml"

    model = YOLO(model_path)
    names = ["Pneumothorax", "Atelectasis", "Nodule/Mass", "Cardiomegaly", "Consolidation", "Pleural effusion", "Pleural thickening"]

    with open("eval_7class_output.txt", "w") as f:
        for split in ["test"]:
            f.write(f"\n=== {split.upper()} ===\n")
            results = model.val(
                data=data_path, split=split, imgsz=896, batch=2,
                device="0", verbose=False, workers=0,
                plots=False, save_json=False, save_hybrid=False
            )
            if results is not None:
                f.write(f"mAP50={results.box.map50:.4f} mAP50-95={results.box.map:.4f} P={results.box.mp:.4f} R={results.box.mr:.4f}\n")
                for i in range(min(len(results.box.ap50), 7)):
                    n = names[i] if i < len(names) else f"cls{i}"
                    ok = results.box.ap[i] >= 0.3
                    flag = " [OK>=0.3]" if ok else " [BELOW 0.3]"
                    f.write(f"  {n}: mAP50={results.box.ap50[i]:.4f} mAP50-95={results.box.ap[i]:.4f} P={results.box.p[i]:.4f} R={results.box.r[i]:.4f}{flag}\n")
                weak = [names[i] for i in range(min(len(results.box.ap), 7)) if results.box.ap[i] < 0.3]
                f.write(f"\n  WEAK (<0.3): {weak if weak else 'NONE - ALL GOOD!'}\n")

    with open("eval_7class_output.txt") as f:
        print(f.read())

if __name__ == "__main__":
    main()