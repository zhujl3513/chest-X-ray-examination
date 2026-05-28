"""Quick test of LM Studio embedding API speed for different batch sizes."""
import requests
import time

url = "http://localhost:1234/v1/embeddings"
headers = {"Authorization": "Bearer sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY", "Content-Type": "application/json"}
model = "text-embedding-qwen3-embedding-8b"

# Test 1: single text
print("=== 测试1: 单条文本 ===")
payload = {"model": model, "input": ["胸部X光片显示肺部有阴影，需要进一步检查"]}
t0 = time.time()
resp = requests.post(url, json=payload, headers=headers, timeout=60)
t1 = time.time()
data = resp.json()
dim = len(data["data"][0]["embedding"])
print(f"  耗时: {t1-t0:.1f}s, 维度: {dim}")

# Test 2: batch 32
print("=== 测试2: batch=32 ===")
texts = ["胸部X线检查发现异常" for _ in range(32)]
payload = {"model": model, "input": texts}
t0 = time.time()
resp = requests.post(url, json=payload, headers=headers, timeout=120)
t1 = time.time()
data = resp.json()
cnt = len(data["data"])
rate32 = 32 / (t1 - t0) if (t1 - t0) > 0 else 0
print(f"  耗时: {t1-t0:.1f}s, 返回: {cnt}条, 速率: {rate32:.1f}条/s")

# Test 3: batch 128
print("=== 测试3: batch=128 ===")
texts = ["胸部X线检查发现异常" for _ in range(128)]
payload = {"model": model, "input": texts}
t0 = time.time()
resp = requests.post(url, json=payload, headers=headers, timeout=180)
t1 = time.time()
data = resp.json()
cnt = len(data["data"])
rate128 = 128 / (t1 - t0) if (t1 - t0) > 0 else 0
print(f"  耗时: {t1-t0:.1f}s, 返回: {cnt}条, 速率: {rate128:.1f}条/s")

# Test 4: batch 256 (if 128 was fast enough)
print("=== 测试4: batch=256 ===")
texts = ["胸部X线检查发现异常" for _ in range(256)]
payload = {"model": model, "input": texts}
t0 = time.time()
resp = requests.post(url, json=payload, headers=headers, timeout=300)
t1 = time.time()
data = resp.json()
cnt = len(data["data"])
rate256 = 256 / (t1 - t0) if (t1 - t0) > 0 else 0
print(f"  耗时: {t1-t0:.1f}s, 返回: {cnt}条, 速率: {rate256:.1f}条/s")

# Summary
total = 747643
print(f"\n=== 预估 (总chunk数: 747643) ===")
for name, rate in [("batch=32", rate32), ("batch=128", rate128), ("batch=256", rate256)]:
    if rate > 0:
        est_sec = total / rate
        print(f"  {name}: {est_sec/60:.0f}分钟 ({est_sec/3600:.1f}小时)")