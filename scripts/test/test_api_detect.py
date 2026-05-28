import requests, os, json
f = os.path.join(r'E:\biyesheji\runs\detect_rf_detr\gpu0_rfdetr_m2detr_polish_960_20260517_r1\saved_train_images\source', '000001_chestx_00000032_037.jpg')
with open(f, 'rb') as fh:
    r = requests.post('http://localhost:8502/detect', files={'file': (os.path.basename(f), fh, 'image/jpeg')}, timeout=60)
d = r.json()
print(json.dumps(d, indent=2, ensure_ascii=False)[:1500])
print("STATUS:", r.status_code)