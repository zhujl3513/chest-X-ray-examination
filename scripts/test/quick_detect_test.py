import urllib.request, json, random, os, time
valid_dir = 'E:/biyesheji/datasets/rf_detr_full14_recallclean_u7k_large20260428_from_r12_r14_subset_t600_v200_te200_p0_75_s4285/valid'
files = [f for f in os.listdir(valid_dir) if f.endswith('.jpg')]
img_path = valid_dir + '/' + random.choice(files)
print(f'Test image: {os.path.basename(img_path)}')

with open(img_path, 'rb') as f: img_data = f.read()
boundary = '----testboundary123'
body = f'--{boundary}\r\nContent-Disposition: form-data; name="images"; filename="{os.path.basename(img_path)}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode() + img_data + f'\r\n--{boundary}--\r\n'.encode()
req = urllib.request.Request('http://172.22.127.93:8527/detect', data=body)
req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')

t0 = time.time()
print('Sending (timeout=600s)...')
try:
    resp = urllib.request.urlopen(req, timeout=600)
    elapsed = time.time() - t0
    result = json.loads(resp.read().decode())
    print(f'OK! elapsed={elapsed:.1f}s | detections={result["detection_count"]} | chars={result["total_chars"]}')
    print(f'architecture: {result.get("architecture","N/A")}')
    report = result.get('report_markdown', '')
    lines = report.split('\n')
    sections = [l for l in lines if l.strip().startswith('## ')]
    print(f'Sections: {len(sections)} -> {[s.strip()[:40] for s in sections]}')
    # Count section contents
    for s in sections:
        print(f'  {s.strip()}')
    print(f'\n--- Full Report ({len(report)} chars) ---')
    print(report[:2000])
    print('...')
    print(report[-500:])
except Exception as e:
    print(f'FAIL: {e}')
    elapsed = time.time() - t0
    print(f'Elapsed: {elapsed:.1f}s')