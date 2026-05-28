import yaml, os, sys

files = [
    'E:/biyesheji/configs/models/yolo11x_14class_standard.yaml',
    'E:/biyesheji/configs/train_lines/pipeline_s6_1280_qboost_20260525_r1.yaml',
]
all_ok = True
for f in files:
    try:
        data = yaml.safe_load(open(f, encoding='utf-8'))
        print(f"OK: {os.path.basename(f)} ({len(data)} keys)")
    except Exception as e:
        print(f"FAIL: {f}: {e}")
        all_ok = False

print("\nSmartEarlyStopping check:")
from train_yolo_detection_v1 import SmartEarlyStopping
import inspect
for attr in ['min_acceptable_metric', 'catastrophic_epochs']:
    print(f"  {attr}: in __init__ params: {attr in inspect.signature(SmartEarlyStopping.__init__).parameters}")
sys.exit(0 if all_ok else 1)