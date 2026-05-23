import sys, os, cv2, numpy as np
sys.path.insert(0, r'E:\biyesheji\ultralytics')
sys.path.insert(0, r'E:\biyesheji')
from scripts.utils.app_streamlit import _lung_segmentation_mask, _filter_detections_outside_body
from PIL import Image

src = r'E:\biyesheji\runs\detect_rf_detr\gpu0_rfdetr_m2detr_polish_960_20260517_r1\saved_train_images\source'
files = [f for f in os.listdir(src) if f.endswith(('.png','.jpg','.jpeg'))][:5]

for fn in files:
    path = os.path.join(src, fn)
    img_bgr = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    mask = _lung_segmentation_mask(img_bgr)
    nonzero = cv2.countNonZero(mask)
    total = mask.shape[0] * mask.shape[1]
    ratio = nonzero / total * 100
    print(f"{fn}: body={ratio:.1f}%  background={100-ratio:.1f}%  mask_size={mask.shape}")
print("DONE")