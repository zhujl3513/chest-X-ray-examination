import os, json

base = 'E:/biyesheji/runs/detect'
results = []
for d in os.listdir(base):
    p = os.path.join(base, d)
    ep = os.path.join(p, 'evaluation_summary.json')
    if os.path.isdir(p) and os.path.exists(ep):
        try:
            data = json.load(open(ep, encoding='utf-8'))
            test_m = (data.get('test') or {}).get('metric', 0)
            val_m = (data.get('val') or {}).get('metric', 0)
            results.append((d, test_m, val_m))
        except:
            pass

results.sort(key=lambda x: -x[1])
for name, test_map, val_map in results[:30]:
    print(f"test={test_map:.4f}  val={val_map:.4f}  |  {name}")