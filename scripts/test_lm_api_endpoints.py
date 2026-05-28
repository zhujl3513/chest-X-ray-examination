import urllib.request, urllib.parse, json, time

base = 'http://localhost:1234'
auth_hdr = {'Authorization': 'Bearer sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY'}

# Test 1: Get detailed model list
try:
    req = urllib.request.Request(f'{base}/api/v0/models')
    for k, v in auth_hdr.items():
        req.add_header(k, v)
    resp = urllib.request.urlopen(req, timeout=10)
    data = json.loads(resp.read().decode())
    print('=== /api/v0/models ===')
    items = data.get('data', data) if isinstance(data, dict) else data
    for item in items:
        if isinstance(item, dict):
            mid = item.get('id', '?')
            st = item.get('state', item.get('instance', {}).get('state', 'unknown'))
            print(f'  {mid}: state={st}')
except Exception as e:
    print(f'/api/v0/models FAILED: {e}')

# Test 2: Model detail
for model_id in ['qwen3.6-35b-a3b-apex', 'qwen3-reranker-4b-llama_cpp', 'qwen3-vl-4b-thinking@q4_k_m']:
    try:
        url = f'{base}/api/v0/models/{urllib.parse.quote(model_id, safe="")}'
        req = urllib.request.Request(url)
        for k, v in auth_hdr.items():
            req.add_header(k, v)
        resp = urllib.request.urlopen(req, timeout=10)
        data = json.loads(resp.read().decode())
        print(f'\n=== GET {model_id} ===')
        if isinstance(data, dict):
            for k in ['id', 'state', 'loaded', 'gpu_offload', 'context_length', 'gpu_layers']:
                if k in data:
                    print(f'  {k}={data[k]}')
    except Exception as e:
        print(f'  GET {model_id} FAILED: {e}')

# Test 3: Try unload then load
print('\n=== Test unload/load cycle ===')
model_to_test = 'qwen3-reranker-4b-llama_cpp'

# Unload
try:
    url = f'{base}/api/v0/models/{urllib.parse.quote(model_to_test, safe="")}/unload'
    req = urllib.request.Request(url, method='POST', data=b'{}')
    for k, v in auth_hdr.items():
        req.add_header(k, v)
    req.add_header('Content-Type', 'application/json')
    resp = urllib.request.urlopen(req, timeout=30)
    print(f'UNLOAD {model_to_test}: status={resp.status}')
except Exception as e:
    print(f'UNLOAD FAILED: {e}')

time.sleep(1)

# Load
try:
    url = f'{base}/api/v0/models/{urllib.parse.quote(model_to_test, safe="")}/load'
    req = urllib.request.Request(url, method='POST', data=b'{}')
    for k, v in auth_hdr.items():
        req.add_header(k, v)
    req.add_header('Content-Type', 'application/json')
    resp = urllib.request.urlopen(req, timeout=30)
    print(f'LOAD {model_to_test}: status={resp.status}')
except Exception as e:
    print(f'LOAD FAILED: {e}')