"""Deep comparison of pipeline_s3 vs pipeline_s5."""
import json, os

for name, path in [("S3_R12", r"E:\biyesheji\runs\detect\pipeline_s3_14class_transfer_896_20260522_r12"),
                   ("S5_R12", r"E:\biyesheji\runs\detect\pipeline_s5_multitask_breakthrough_896_20260525_r12")]:
    print(f"=== {name} ===")
    
    # Evaluation summary
    eval_file = os.path.join(path, "evaluation_summary.json")
    with open(eval_file) as f:
        eval_data = json.load(f)
    
    # Print all scalar values
    for section in eval_data:
        if isinstance(eval_data[section], dict):
            for k, v in eval_data[section].items():
                if isinstance(v, (int, float)):
                    print(f"  {section}/{k}: {v:.6f}")
                elif isinstance(v, dict):
                    print(f"  {section}/{k}: {len(v)} classes")
                    for cname, cmet in sorted(v.items()):
                        if isinstance(cmet, dict):
                            m50 = cmet.get("mAP50", cmet.get("ap50", "?"))
                            m5095 = cmet.get("mAP50-95", cmet.get("ap50-95", "?"))
                            if isinstance(m50, (int, float)):
                                print(f"    {cname}: AP50={m50:.4f}, AP50-95={m5095:.4f}")
                            else:
                                print(f"    {cname}: {cmet}")
    
    # Experiment summary
    exp_file = os.path.join(path, "experiment_summary.json")
    with open(exp_file) as f:
        exp_data = json.load(f)
    print(f"  training_metric: {exp_data.get('metric', '?')}")
    print(f"  parent: {os.path.basename(exp_data.get('parent_checkpoint', '?'))}")
    print(f"  nc: {exp_data.get('nc', '?')}")
    print(f"  imgsz: {exp_data.get('imgsz', '?')}")
    if "data" in exp_data:
        print(f"  data_yaml: {exp_data['data']}")
    print()

# Also check the model YAML configs for architecture differences
print("=== S3 Config ===")
s3_config = r"E:\biyesheji\configs\train_lines\pipeline_s3_14class_refine1_896_20260522.yaml"
if os.path.exists(s3_config):
    import yaml
    with open(s3_config) as f:
        cfg = yaml.safe_load(f)
    for k in ["model", "model_file", "nc", "parent_checkpoint", "freeze", "imgsz"]:
        if k in cfg:
            print(f"  {k}: {cfg[k]}")

print("\n=== S5 Config ===")
s5_config = r"E:\biyesheji\configs\train_lines\pipeline_s5_multitask_breakthrough_896_20260525_r1.yaml"
if os.path.exists(s5_config):
    import yaml
    with open(s5_config) as f:
        cfg = yaml.safe_load(f)
    for k in ["model", "model_file", "nc", "parent_checkpoint", "freeze", "imgsz"]:
        if k in cfg:
            print(f"  {k}: {cfg[k]}")