import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, "E:\\biyesheji\\ultralytics")
    from ultralytics import YOLO

    data_yaml = r"C:\Users\46523\Desktop\datasets\yolo_seven_class_v1\data.yaml"

    rounds = {
        "v1(Round1_best)": "E:\\biyesheji\\runs\\detect\\yolo11l_weak_class_refine_v1_896_20260517_r12\\weights\\best.pt",
        "v2(Round2_disaster)": "E:\\biyesheji\\runs\\detect\\yolo11l_weak_class_refine_v2_896_20260518_r12\\weights\\best.pt",
        "v3(Round3_wrongParent)": "E:\\biyesheji\\runs\\detect\\yolo11l_weak_class_refine_v3_896_20260518_r12\\weights\\best.pt",
    }

    results_summary = {}

    for name, pt_path in rounds.items():
        if not Path(pt_path).exists():
            print(f"[SKIP] {name}: {pt_path} not found")
            continue
        model = YOLO(pt_path)
        metrics = model.val(data=data_yaml, split="test", verbose=False, plots=False)

        ap50 = metrics.box.ap50
        ap = metrics.box.ap
        names = metrics.names

        per_class = {}
        for i, cls_name in names.items():
            per_class[cls_name] = {
                "mAP50": round(float(ap50[i]), 4),
                "mAP50-95": round(float(ap[i]), 4),
            }

        summary = {
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "per_class": per_class,
        }
        results_summary[name] = summary
        print(f"\n=== {name} ===")
        print(f"  mAP50={summary['mAP50']}, mAP50-95={summary['mAP50-95']}")
        for cls_name, vals in per_class.items():
            status = "✓" if vals["mAP50-95"] >= 0.3 else "✗"
            print(f"  {status} {cls_name}: mAP50={vals['mAP50']}, mAP50-95={vals['mAP50-95']}")

    target = 0.3
    r1_per_class = results_summary.get("v1(Round1_best)", {}).get("per_class", {})
    print(f"\n=== 7类达标统计 (Round1, target mAP50-95 >= {target}) ===")
    met = 0
    for cls_name, vals in r1_per_class.items():
        if vals["mAP50-95"] >= target:
            met += 1
            print(f"  ✓ {cls_name}: {vals['mAP50-95']} 达标")
        else:
            gap = round(target - vals["mAP50-95"], 4)
            print(f"  ✗ {cls_name}: {vals['mAP50-95']} 未达标 (差 {gap})")
    print(f"  达标: {met}/7")

    out_path = Path("E:/biyesheji/eval_three_rounds_per_class.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: {out_path}")