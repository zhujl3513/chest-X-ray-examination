import sys
sys.path.insert(0, r'E:\biyesheji\ultralytics')
from ultralytics import YOLO

model = YOLO(r'E:\biyesheji\runs\detect\yolo11l_7class_weakboost_from_refine_896_20260520_r12\weights\best.pt')
results = model.val(
    data=r'C:\Users\46523\Desktop\datasets\yolo_seven_class_weakboost_v1\data.yaml',
    split='test', imgsz=896, batch=8, workers=0, plots=False, verbose=False
)

names = {0:'Pneumothorax',1:'Atelectasis',2:'Nodule/Mass',3:'Cardiomegaly',4:'Consolidation',5:'Pleural effusion',6:'Pleural thickening'}

print('=== Per-Class mAP50-95 ===')
box = results.box
if hasattr(box, 'ap50') and box.ap50 is not None:
    for cls_id, cls_name in names.items():
        ap50 = box.ap50[cls_id]
        ap = box.ap[cls_id] if cls_id < len(box.ap) else 0
        status = 'OK' if ap >= 0.3 else ('NEAR' if ap >= 0.2 else 'WEAK')
        print(f'  [{status}] {cls_name}: mAP50={ap50:.4f}, mAP50-95={ap:.4f}')

# Also try ap_class_index format
ap_dict = {}
if hasattr(results, 'ap_class_index') and results.ap_class_index is not None:
    for i, cls_id in enumerate(results.ap_class_index):
        if i < len(box.ap):
            ap_dict[int(cls_id)] = float(box.ap[i])

if ap_dict:
    print('\n=== From ap_class_index ===')
    for cls_id, cls_name in names.items():
        if cls_id in ap_dict:
            ap = ap_dict[cls_id]
            status = 'OK' if ap >= 0.3 else ('NEAR' if ap >= 0.2 else 'WEAK')
            print(f'  [{status}] {cls_name}: mAP50-95={ap:.4f}')

print(f'\nOverall test mAP50-95: {results.results_dict.get("metrics/mAP50-95(B)", 0):.4f}')
print(f'mAP50: {results.results_dict.get("metrics/mAP50(B)", 0):.4f}')
print(f'Precision: {results.results_dict.get("metrics/precision(B)", 0):.4f}')
print(f'Recall: {results.results_dict.get("metrics/recall(B)", 0):.4f}')