import sys, io
sys.path.insert(0, "E:\\biyesheji\\ultralytics")

def main():
    from ultralytics import YOLO

    model_path = "E:\\biyesheji\\runs\\detect\\yolo11l_six_class_effusion_896_20260517_r12\\weights\\best.pt"
    data_path = "C:\\Users\\46523\\Desktop\\datasets\\yolo_six_class_pneumo_atelec_nodule_cardio_consol_effusion_v1\\data.yaml"

    model = YOLO(model_path)
    names = ["Pneumothorax", "Atelectasis", "Nodule/Mass", "Cardiomegaly", "Consolidation", "Pleural effusion"]

    with open("eval_6class_output.txt", "w") as f:
        for split in ["val", "test"]:
            f.write(f"\n=== {split.upper()} ===\n")
            results = model.val(
                data=data_path, split=split, imgsz=896, batch=2,
                device="0", verbose=False, workers=0,
                plots=False, save_json=False, save_hybrid=False
            )
            if results is not None:
                f.write(f"mAP50={results.box.map50:.4f} mAP50-95={results.box.map:.4f} P={results.box.mp:.4f} R={results.box.mr:.4f}\n")
                for i in range(min(len(results.box.ap50), 6)):
                    n = names[i] if i < len(names) else f"cls{i}"
                    f.write(f"  {n}: mAP50={results.box.ap50[i]:.4f} mAP50-95={results.box.ap[i]:.4f} P={results.box.p[i]:.4f} R={results.box.r[i]:.4f}\n")

    print("Results written to eval_6class_output.txt")
    with open("eval_6class_output.txt") as f:
        print(f.read())

if __name__ == "__main__":
    main()