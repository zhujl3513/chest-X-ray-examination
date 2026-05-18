import sys
sys.path.insert(0, "E:\\biyesheji\\ultralytics")

def main():
    from ultralytics import YOLO

    model_path = "E:\\biyesheji\\runs\\detect\\yolo11l_two_class_pneumo_atelec_896_20260516_r12\\weights\\best.pt"
    data_path = "C:\\Users\\46523\\Desktop\\datasets\\yolo_two_class_pneumo_atelec_v1\\data.yaml"

    print("Loading model...", flush=True)
    model = YOLO(model_path)
    print("Model loaded.", flush=True)
    names = ["Pneumothorax", "Atelectasis"]

    for split in ["val", "test"]:
        print(f"\n=== EVALUATING: {split.upper()} ===", flush=True)
        try:
            results = model.val(
                data=data_path, split=split, imgsz=896, batch=2,
                device="0", verbose=True, workers=0,
                plots=False, save_json=False, save_hybrid=False
            )
            if results is not None:
                ap50 = results.box.ap50
                ap5095 = results.box.ap
                p = results.box.p
                r = results.box.r
                print(f"\n[{split}] mAP50={results.box.map50:.4f} mAP50-95={results.box.map:.4f} P={results.box.mp:.4f} R={results.box.mr:.4f}")
                for i in range(min(len(ap50), 2)):
                    n = names[i] if i < len(names) else f"cls{i}"
                    print(f"  {n}: mAP50={ap50[i]:.4f} mAP50-95={ap5095[i]:.4f} P={p[i]:.4f} R={r[i]:.4f}")
                results = results
        except Exception as e:
            print(f"ERROR on {split}: {e}", flush=True)
            import traceback
            traceback.print_exc()

    print("\nDONE", flush=True)

if __name__ == "__main__":
    main()
